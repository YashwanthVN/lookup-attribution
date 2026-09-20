"""G1c: daily news coverage + gap detection (heuristic: day count < 30% of the centered 29-day median).
Run: uv run python experiments/g1c_news_coverage.py"""
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from lookup.common.runlog import RunLogger

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
log = RunLogger("g1c_news_coverage", {"gap_frac": 0.3, "window": 29}, cfg["seed"])
files = sorted(glob.glob("data/raw/news/gkg_20*.parquet"))
d = pd.concat([pd.read_parquet(f, columns=["url", "date"]) for f in files]).drop_duplicates("url")
daily = d["date"].dt.normalize().value_counts().sort_index()
daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max(), freq="D"), fill_value=0)
med = daily.rolling(29, center=True, min_periods=15).median()
gap = daily < 0.3 * med
runs = (gap != gap.shift()).cumsum()
ranges = [(g.index[0].date(), g.index[-1].date(), int(daily[g.index].sum()))
          for _, g in gap.groupby(runs) if g.iloc[0]]
pd.DataFrame({"count": daily, "median29": med, "gap": gap}).to_csv("data/interim/news_gap_days.csv", index_label="date")
log.metric("days", len(daily))
log.metric("gap_days", int(gap.sum()))
log.metric("articles", int(daily.sum()))
log.log("gap_ranges", ranges=[(str(a), str(b), n) for a, b, n in ranges])
print(f"files={len(files)} days={len(daily)} articles={int(daily.sum())} gap_days={int(gap.sum())}")
for a, b, n in ranges:
    print(f"  GAP {a} -> {b}  ({n} articles in range)")

fig, ax = plt.subplots(figsize=(11, 3.5))
ax.plot(daily.index, daily.values, lw=0.5, color="lightgray")
ax.plot(daily.index, daily.rolling(7, center=True, min_periods=1).mean(), lw=1.2)
for a, b, _ in ranges:
    ax.axvspan(pd.Timestamp(a), pd.Timestamp(b) + pd.Timedelta(days=1), color="red", alpha=0.3)
ax.set_title("Alias-matched articles per day (red = suspected gap)")
plt.tight_layout()
plt.savefig("results/figures/g1c_news_daily.png", dpi=200)