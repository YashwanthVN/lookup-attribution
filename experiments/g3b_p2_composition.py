"""Quantifies WHY P2 separates systems: for each system, what fraction of its own top-3 picks are 'own'
(the target company's own news) vs 'nbr' (a same-industry-neighbor distractor)? Explains the P1/P2
n_pos discrepancy: P1's top-3 is nearly the SAME small set for every system (pool coverage complete);
P2's top-3 is a DIFFERENT subset per system, drawn from a much larger own+neighbor pool.
Run: uv run python experiments/g3b_p2_composition.py"""
import pandas as pd
import yaml

from lookup.common.runlog import RunLogger

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
log = RunLogger("g3b_p2_composition", {}, cfg["seed"])

rankings = pd.read_parquet("data/processed/g3b_rankings.parquet")
r = rankings[(rankings["split"] == "test") & (rankings["pool"] == "P2") & (rankings["rank"] <= 3)]
comp = r.groupby("system")["kind"].value_counts(normalize=True).unstack(fill_value=0)
comp["n_picks"] = r.groupby("system").size()
print("Composition of each system's own top-3 picks, P2 (own vs neighbor share):")
print(comp.round(3).to_string())
for sysname, row in comp.iterrows():
    log.metric(f"{sysname}.own_share", float(row.get("own", 0.0)))
    log.metric(f"{sysname}.nbr_share", float(row.get("nbr", 0.0)))
comp.round(4).reset_index().to_csv("results/tables/g3b_p2_composition.csv", index=False)
print("\nWrote results/tables/g3b_p2_composition.csv")