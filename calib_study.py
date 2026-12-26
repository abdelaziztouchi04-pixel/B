"""دراسة ورقية: هل يفوز الطرف بنسبة تساوي سعره؟ (أسواق ETH لخمس دقائق على Polymarket). قراءة فقط."""
import os, time
import numpy as np, pandas as pd
import lag_study as L

EDGES = np.array([.05, .15, .25, .35, .45, .55, .65, .75, .85, .95])
NAMES = [f"{a:.2f}–{b:.2f}" for a, b in zip(EDGES[:-1], EDGES[1:])]
MIN_N, OUT = 100, "calib_results"

def observations(day, mk):
    """لكل سوق ودقيقة وطرف: أول صفقة في تلك الدقيقة (اختيار بالوقت لا بالسعر ولا بالنتيجة)"""
    for t0, rec in mk.items():
        if not rec["win"]:
            continue
        seen = set()
        for dt, d, p, _ in rec["tr"]:
            if not 0 <= dt < 300 or (dt // 60, d) in seen:
                continue
            seen.add((dt // 60, d))
            if EDGES[0] <= p < EDGES[-1]:
                won = float(rec["win"] == d)
                yield {"day": f"{day:%F}", "market": int(t0), "minute": dt // 60 + 1,
                       "bucket": NAMES[int(np.searchsorted(EDGES, p, "right")) - 1], "price": p, "won": won,
                       "net_flat": won / (p * (1 + L.FEE_FLAT)) - 1,
                       "net_official": won / (p * (1 + L.FEE_RATE * (1 - p))) - 1}

def stats(g):
    n = len(g)
    m, se = g.net_flat.mean(), g.net_flat.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return {"عدد": n, "السعر المدفوع": f"{g.price.mean():.3f}", "نسبة الفوز": f"{g.won.mean():.3f}",
            "الفرق": f"{g.won.mean() - g.price.mean():+.3f}", f"صافي/1$ برسوم {L.FEE_FLAT:.0%}": f"{m:+.3f}",
            "مجال 95%": f"{m - 1.96 * se:+.3f} … {m + 1.96 * se:+.3f}" if n > 1 else "—",
            "صافي/1$ برسوم الوثائق": f"{g.net_official.mean():+.3f}"}

def main():
    os.makedirs(L.CACHE, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    end = pd.Timestamp.now(tz="UTC").floor("D")
    days = pd.date_range(end=end - pd.Timedelta(days=1), periods=L.DAYS, freq="D")
    rows, done, have = [], 0, 0
    for day in days:
        if time.time() - L.START > L.BUDGET_S:
            break
        _, _, _, mk = L.load_day(day)
        done += 1
        have += sum(1 for v in mk.values() if v["win"] and v["tr"])
        rows += observations(day, mk)
        print(f"{day:%F}: أسواق محفوظة {len(mk)}/288", flush=True)

    out = [f"# هل السعر عادل؟ — {done} من {L.DAYS} يومًا", f"أسواق صالحة: **{have}** من {L.DAYS * 288}."]
    if have < 0.9 * L.DAYS * 288:
        out.append("> ⚠️ التغطية ناقصة، أعد التشغيل ليكمل.")
    df = pd.DataFrame(rows)
    if len(df):
        out.append("\n## 1) حسب السعر (كل الدقائق)")
        out.append(L.table([{"السعر": b, **stats(g)} for b, g in df.groupby("bucket")]))
        out.append("\n## 2) حسب الدقيقة والسعر")
        out.append(L.table([{"الدقيقة": m, "السعر": b, **stats(g)} for (m, b), g in df.groupby(["minute", "bucket"])]))
        cut = days[int(L.DAYS * 2 / 3)].strftime("%F")
        train, test = df[df.day < cut], df[df.day >= cut]
        cand = sorted(((g.net_flat.mean(), k) for k, g in train.groupby(["minute", "bucket"]) if len(g) >= MIN_N), reverse=True)[:3]
        out.append(f"\n## 3) الاختبار الصادق: أفضل 3 خانات قبل {cut}، محكومًا عليها بما بعدها")
        res = []
        for _, (m, b) in cand:
            for name, x in (("اختيار", train), ("اختبار", test)):
                g = x[(x.minute == m) & (x.bucket == b)]
                if len(g):
                    res.append({"الدقيقة": m, "السعر": b, "الفترة": name, **stats(g)})
        out.append(L.table(res))
        df.to_csv(f"{OUT}/observations.csv", index=False)
    else:
        out.append("لا توجد بيانات.")
    out.append("\n## القراءة\n- يُعتد بالخانة فقط إذا كان مجال 95% في سطر **الاختبار** كله فوق الصفر.\n"
               "- جدول 2 فيه 45 خانة، فبعضها يبدو رابحًا بالصدفة.\n"
               "- الأسعار من صفقات منفذة لا من دفتر الأوامر، فلا تضمن أنك كنت ستشتري بها.")
    text = "\n".join(out)
    open(f"{OUT}/report.md", "w", encoding="utf-8").write(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8").write(text)
    print(text)

if __name__ == "__main__":
    main()
