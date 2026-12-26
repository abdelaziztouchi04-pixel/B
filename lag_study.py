"""دراسة ورقية: هل يتأخر ETH (السوق الفوري وسوق Polymarket لخمس دقائق) عن BTC؟ قراءة بيانات عامة فقط، بلا أي تداول."""
import gzip, json, os, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
import data_feed as feed

DAYS = int(os.environ.get("DAYS") or 30)
BUDGET_S = float(os.environ.get("BUDGET_MIN") or 300) * 60
FEE_FLAT = float(os.environ.get("FEE") or 0.05)      # 5% من المبلغ المدفوع
FEE_RATE = 0.07                                     # صيغة وثائق Polymarket للكريبتو: rate × p × (1-p) لكل سهم
W = 5                                               # نافذة قياس القفزة (ثوانٍ)
THRESHOLDS = (3, 5, 8)                              # قفزة BTC بنقاط الأساس
DELAYS = (1, 2, 3, 5, 10)                           # ثوانٍ بين الإشارة والشراء
CACHE, OUT, START = "lag_cache", "lag_results", time.time()

def trades_of(t0):
    """(t0, سجل سوق ETH) أو (t0, None) عند خطأ مؤقت فيُعاد لاحقًا"""
    try:
        ev = feed._json(f"{feed.GAMMA}eth-updown-5m-{t0}", tries=3)
        if not ev:
            return t0, {"win": None, "tr": []}
        m = ev[0]["markets"][0]
        outs = json.loads(m["outcomes"])
        px = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
        win = outs[int(np.argmax(px))] if px and max(px) > 0.99 else None
        side = dict(zip(map(str, json.loads(m["clobTokenIds"])), outs))
        tr, cursor = [], None
        for _ in range(100):
            url = f"https://data-api.polymarket.com/v2/trades?condition={m['conditionId']}&limit=1000"
            j = feed._json(url + (f"&cursor={cursor}" if cursor else ""), tries=4)
            for t in j.get("data") or []:
                dt, d, p = int(t["timestamp"]) - t0, side.get(str(t["token_id"])), float(t["price"])
                if d is None or not -30 <= dt < 300:
                    continue
                if t["side"].upper() == "SELL":          # بيع طرف = سعر شراء الطرف الآخر
                    d, p = ("Down" if d == "Up" else "Up"), 1 - p
                tr.append([dt, d, round(p, 4), round(float(t.get("size") or 0), 2)])
            cursor = (j.get("pagination") or {}).get("next_cursor")
            if not cursor:
                break
        return t0, {"win": win, "tr": sorted(tr, key=lambda x: x[0])}
    except Exception:
        return t0, None

def load_day(day):
    """أسعار الثانية لـ BTC وETH وأسواق ETH ليوم واحد، مع حفظ مؤقت"""
    a = int(day.timestamp()); b = a + 86400
    pf, mf = f"{CACHE}/px_{day:%F}.npz", f"{CACHE}/mk_{day:%F}.json.gz"
    if os.path.exists(pf):
        z = np.load(pf); btc, eth = z["btc"], z["eth"]
    else:
        ix = pd.date_range(day, periods=86400, freq="1s")
        btc, eth = (feed.seconds(a, b, s)["Close"].reindex(ix).ffill(limit=5).to_numpy() for s in ("BTCUSDT", "ETHUSDT"))
        np.savez_compressed(pf, btc=btc, eth=eth)
    mk = {}
    if os.path.exists(mf):
        with gzip.open(mf, "rt") as f:
            mk = json.load(f)
    todo = [t for t in range(a, b, 300) if str(t) not in mk]
    with ThreadPoolExecutor(8) as ex:
        for k in range(0, len(todo), 32):
            if time.time() - START > BUDGET_S:
                break
            for t0, rec in ex.map(trades_of, todo[k:k + 32]):
                if rec is not None:
                    mk[str(t0)] = rec
    with gzip.open(mf, "wt") as f:
        json.dump(mk, f)
    return a, btc, eth, mk

def signals(a, btc, eth, thr):
    """أول إشارة في كل سوق: BTC قفز وETH تحرك أقل من نصف القفزة"""
    lb, le = np.log(btc) * 1e4, np.log(eth) * 1e4
    mb, me = np.full(len(lb), np.nan), np.full(len(le), np.nan)
    mb[W:], me[W:] = lb[W:] - lb[:-W], le[W:] - le[:-W]
    cond = (np.abs(mb) >= thr) & (me * np.sign(mb) < 0.5 * np.abs(mb))
    off = np.arange(len(lb)) % 300
    cond &= (off >= 10) & (off <= 240)
    seen = set()
    for s in np.flatnonzero(cond):
        if s // 300 not in seen:
            seen.add(s // 300)
            yield int(s), (1 if mb[s] > 0 else -1), float(abs(mb[s]))

def study(a, btc, eth, mk, day, rows, spot, lags):
    le = np.log(eth) * 1e4
    for thr in THRESHOLDS:
        for s, sign, size in signals(a, btc, eth, thr):
            for k in (1, 2, 3, 5, 10, 30):
                if s + k < 86400 and np.isfinite(le[s + k] - le[s]):
                    spot.append((thr, k, sign * (le[s + k] - le[s]), size))
            t0 = a + s // 300 * 300
            rec = mk.get(str(t0))
            if not rec or not rec["win"]:
                continue
            d = "Up" if sign > 0 else "Down"
            T = a + s + 1 - t0                            # لحظة اتخاذ القرار داخل السوق
            tr = [x for x in rec["tr"] if x[1] == d]
            pre = [x[2] for x in tr if T - 10 <= x[0] < T][-3:]
            if pre:
                p0 = float(np.median(pre))
                react = next((x[0] - T for x in tr if T <= x[0] <= T + 30 and x[2] >= p0 + 0.02), None)
                lags.append((thr, react))
            for delay in DELAYS:
                hit = next((x for x in tr if T + delay <= x[0] <= T + delay + 5 and x[0] < 285), None)
                if hit is None or not 0.01 <= hit[2] <= 0.99:
                    continue
                p, won = hit[2], float(rec["win"] == d)
                rows.append({"day": f"{day:%F}", "market": t0, "thr": thr, "delay": delay, "dir": d, "price": p,
                             "usd": p * hit[3], "won": won, "gross": won / p - 1,
                             "net_flat": won / (p * (1 + FEE_FLAT)) - 1,
                             "net_official": won / (p * (1 + FEE_RATE * (1 - p))) - 1})

def streak(won):
    best = cur = 0
    for w in won:
        cur = 0 if w else cur + 1
        best = max(best, cur)
    return best

def stats(g):
    n = len(g)
    m, se = g.net_flat.mean(), g.net_flat.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return {"صفقات": n, "نسبة الفوز": f"{g.won.mean():.1%}", "متوسط السعر": f"{g.price.mean():.3f}",
            "صافي/1$ قبل الرسوم": f"{g.gross.mean():+.3f}", f"صافي/1$ برسوم {FEE_FLAT:.0%}": f"{m:+.3f}",
            "مجال 95%": f"{m - 1.96 * se:+.3f} … {m + 1.96 * se:+.3f}" if n > 1 else "—",
            "صافي/1$ برسوم الوثائق": f"{g.net_official.mean():+.3f}", "الإجمالي بـ1$ للصفقة": f"{g.net_flat.sum():+.1f}$",
            "أطول سلسلة خسارة": streak(g.won), "وسيط حجم الصفقة المقتبسة": f"{g.usd.median():.0f}$"}

def table(rows):
    if not rows:
        return "لا توجد بيانات كافية."
    h = list(rows[0])
    return "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h)] +
                     ["| " + " | ".join(str(r[c]) for c in h) + " |" for r in rows])

def main():
    os.makedirs(CACHE, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    end = pd.Timestamp.now(tz="UTC").floor("D")              # أيام كاملة فقط
    days = pd.date_range(end=end - pd.Timedelta(days=1), periods=DAYS, freq="D")
    rows, spot, lags, corr, have, done_days = [], [], [], [], 0, 0
    for day in days:
        if time.time() - START > BUDGET_S:
            break
        a, btc, eth, mk = load_day(day)
        done_days += 1
        have += sum(1 for v in mk.values() if v["win"] and v["tr"])
        rb, re = pd.Series(np.log(btc)).diff(), pd.Series(np.log(eth)).diff()
        corr.append([rb.corr(re.shift(-k)) for k in range(0, 11)])
        study(a, btc, eth, mk, day, rows, spot, lags)
        print(f"{day:%F}: أسواق محفوظة {len(mk)}/288", flush=True)

    out = [f"# دراسة تأخر ETH — {done_days} من {DAYS} يومًا (UTC)",
           f"أسواق ETH صالحة (فيها صفقات ونتيجة): **{have}** من {DAYS * 288}."]
    if done_days < DAYS or have < 0.9 * DAYS * 288:
        out.append("> ⚠️ التغطية ناقصة. أعد تشغيل الـ workflow ليكمل من حيث توقف، ولا تعتمد على النتائج قبل ذلك.")
    c = np.nanmean(corr, axis=0)
    out += ["\n## 1) السوق الفوري: ارتباط حركة BTC الآن بحركة ETH بعد k ثانية",
            table([{"k (ثوانٍ)": k, "الارتباط": f"{v:.3f}"} for k, v in enumerate(c)]),
            "\n## 2) بعد قفزة BTC: كم يتحرك ETH الفوري في الاتجاه نفسه (bps)"]
    sp = pd.DataFrame(spot, columns=["thr", "k", "move", "size"])
    out.append(table([{"قفزة BTC ≥": thr, "بعد (ثوانٍ)": k, "إشارات": len(g), "متوسط حركة ETH": f"{g.move.mean():+.2f}",
                       "نسبة التحرك في الاتجاه": f"{(g.move > 0).mean():.1%}", "متوسط قفزة BTC": f"{g['size'].mean():.1f}"}
                      for (thr, k), g in sp.groupby(["thr", "k"])]))
    out.append("\n## 3) مدة تأخر سعر Polymarket (حتى يرتفع سعر الاتجاه سنتين، خلال 30 ثانية)")
    lg = pd.DataFrame(lags, columns=["thr", "react"])
    res = []
    for thr, g in lg.groupby("thr"):
        r = g.react.dropna()
        q = (lambda v: f"{r.quantile(v):.0f} ث") if len(r) else (lambda v: "—")
        res.append({"قفزة BTC ≥": thr, "إشارات": len(g), "تحرك السعر": f"{len(r) / len(g):.1%}",
                    "الوسيط": q(.5), "75% خلال": q(.75), "90% خلال": q(.9), "تحرك في الثانية 0–1": f"{(r <= 1).sum() / len(g):.1%}"})
    out.append(table(res))
    tr = pd.DataFrame(rows)
    out.append("\n## 4) صفقة ورقية: شراء اتجاه القفزة في ETH والانتظار حتى الإغلاق (صفقة واحدة لكل سوق)")
    if len(tr):
        out.append(table([{"قفزة ≥": t, "تأخير الشراء (ث)": d, **stats(g)} for (t, d), g in tr.groupby(["thr", "delay"])]))
        cut = days[int(DAYS * 2 / 3)].strftime("%F")
        train, test = tr[tr.day < cut], tr[tr.day >= cut]
        cand = [(g.net_flat.mean(), k) for k, g in train.groupby(["thr", "delay"]) if len(g) >= 100]
        out.append(f"\n## 5) الاختبار الصادق: نختار أفضل إعداد من الأيام قبل {cut}، ثم نحكم عليه بما بعدها")
        if cand and len(test):
            _, (t, d) = max(cand)
            pick = lambda x: x[(x.thr == t) & (x.delay == d)]
            out.append(table([{"الفترة": n, "قفزة ≥": t, "تأخير": d, **stats(pick(x))}
                              for n, x in (("اختيار", train), ("اختبار", test)) if len(pick(x))]))
            best = pick(tr)
            out.append("\n## 6) الإعداد المختار يومًا بيوم")
            out.append(table([{"اليوم": k, "صفقات": len(g), "فوز": f"{g.won.mean():.0%}", "صافي بـ1$": f"{g.net_flat.sum():+.2f}$"}
                              for k, g in best.groupby("day")]))
        else:
            out.append("البيانات لا تكفي بعد (يلزم 100 صفقة على الأقل في فترة الاختيار).")
        tr.to_csv(f"{OUT}/paper_trades.csv", index=False)
    else:
        out.append("لم تتكوّن أي صفقة ورقية.")
    out.append("\n## كيف تقرأ النتائج وحدودها\n"
               "- الفرصة لها معنى فقط إذا كان **مجال 95% كله فوق الصفر** في سطر **الاختبار**.\n"
               "- الأسعار من صفقات منفذة سابقًا، لا من دفتر الأوامر: لا يثبت ذلك أنك كنت ستحصل على السعر أو الكمية.\n"
               "- توقيت الصفقات بدقة ثانية واحدة وقد يتأخر عن لحظة المطابقة، فيبدو التأخر أكبر من حقيقته. أجزاء الثانية لا تُقاس من هذا التاريخ.\n"
               "- جدول 4 يجرب 15 إعدادًا، وأفضلها قد يربح بالصدفة؛ لذلك الحكم من جدول 5.")
    text = "\n".join(out)
    open(f"{OUT}/report.md", "w", encoding="utf-8").write(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8").write(text)
    print(text)

if __name__ == "__main__":
    main()
