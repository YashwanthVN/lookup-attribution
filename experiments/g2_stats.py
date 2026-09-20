"""G2c: exact dataset stats for sizing G3 (logged for the paper)."""
import pandas as pd
import yaml

from lookup.common.runlog import RunLogger

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
log = RunLogger("g2_stats", {"note": "sizing stats"}, cfg["seed"])

prof = pd.read_parquet("data/processed/profiles.parquet")
ok = prof.dropna(subset=["industry"])
sizes = ok.groupby("industry").size()
gs = ok["industry"].map(sizes)
stats = {
    "companies": len(prof),
    "missing_industry": len(prof) - len(ok),
    "n_industries": len(sizes),
    "singleton_industries": int((sizes == 1).sum()),
    "evaluable_companies": int((gs >= 2).sum()),
    "median_group_size": float(sizes.median()),
    "max_group_size": int(sizes.max()),
    "frac_companies_in_groups_ge10": float((gs >= 10).mean()),
    "profiles_with_summary": int(prof["summary"].notna().sum()),
}
ev = pd.read_csv("data/processed/events.csv", parse_dates=["date"])
per_day = ev.groupby(["split", "date"]).size().rename("n").reset_index()
for s, g in per_day.groupby("split"):
    stats[f"{s}_days_with_events"] = len(g)
    stats[f"{s}_max_events_one_day"] = int(g["n"].max())
    stats[f"{s}_frac_events_on_days_ge30"] = float(g.loc[g["n"] >= 30, "n"].sum() / g["n"].sum())
for k, v in stats.items():
    log.metric(k, v)
    print(f"{k}: {v}")
print(per_day.sort_values("n", ascending=False).head(8).to_string(index=False))