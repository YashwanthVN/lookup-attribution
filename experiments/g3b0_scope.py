"""G3b-0 scope + coverage funnel (no labels used).
primary = keep AND NOT restricted. For each stage, share of ELIGIBLE events (non-cluster-day, non-gap-day)
with >=1 link for that company dated within [t-w, t], w in {1, 3}.
Run: uv run python experiments/g3b0_scope.py"""
import pandas as pd
import yaml

from lookup.common.runlog import RunLogger

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
log = RunLogger("g3b0_scope", {"windows_days": [1, 3], "cluster_thresh": 30}, cfg["seed"])
L = pd.read_parquet("data/processed/news_linked.parquet", columns=["isin", "date", "in_title", "keep", "restricted"])
L["date"] = L["date"].dt.normalize()
L["primary"] = L["keep"] & ~L["restricted"]
print(f"kept links={int(L['keep'].sum())}  primary={int(L['primary'].sum())} "
      f"({L['primary'].sum() / max(L['keep'].sum(), 1):.1%} of kept)")
log.metric("kept_links", int(L["keep"].sum()))
log.metric("primary_links", int(L["primary"].sum()))

ev = pd.read_csv("data/processed/events.csv", parse_dates=["date"])
gaps = pd.read_csv("data/interim/news_gap_days.csv", parse_dates=["date"])
per_day = ev.groupby("date").size()
excl = set(gaps.loc[gaps["gap"], "date"]) | set(per_day.index[per_day >= 30])
ev = ev[~ev["date"].isin(excl)].copy()

stages = {"any_candidate": L, "title_mention": L[L["in_title"]], "kept": L[L["keep"]], "primary": L[L["primary"]]}
for name, d in stages.items():
    keyset = set(zip(d["isin"], d["date"]))
    for w in (1, 3):
        offs = [pd.Timedelta(days=k) for k in range(w + 1)]
        ev[f"{name}_w{w}"] = [any((i, t - o) in keyset for o in offs) for i, t in zip(ev["isin"], ev["date"])]

print("\nCoverage funnel (share of eligible events; count in brackets)")
for s in ("train", "dev", "test"):
    g = ev[ev["split"] == s]
    print(f"\n{s}: eligible events = {len(g)}")
    for name in stages:
        cells = []
        for w in (1, 3):
            c = g[f"{name}_w{w}"]
            log.metric(f"coverage.{s}.{name}.w{w}", c.mean(), n=len(g))
            cells.append(f"w={w}d: {c.mean():5.1%} ({int(c.sum())})")
        print(f"  {name:14s} " + "   ".join(cells))