"""Quantifies WHY P2 separates systems: for each system, what fraction of its own top-3 picks are 'own'
(the target company's own news) vs 'nbr' (a same-industry-neighbor distractor)? Explains the P1/P2
n_pos discrepancy: P1's top-3 is nearly the SAME small set for every system (pool coverage complete);
P2's top-3 is a DIFFERENT subset per system, drawn from a much larger own+neighbor pool.
Descriptive composition pools 3 picks/event as if independent; the bootstrap below is the formal version,
resampling over EVENTS (not picks), consistent with every other CI reported in this project.
Run: uv run python experiments/g3b_p2_composition.py"""
import numpy as np
import pandas as pd
import yaml

from lookup.common.runlog import RunLogger

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
log = RunLogger("g3b_p2_composition", {}, cfg["seed"])

rankings = pd.read_parquet("data/processed/g3b_rankings.parquet")
r = rankings[(rankings["split"] == "test") & (rankings["pool"] == "P2") & (rankings["rank"] <= 3)]

comp = r.groupby("system")["kind"].value_counts(normalize=True).unstack(fill_value=0)
comp["n_picks"] = r.groupby("system").size()
print("Composition of each system's own top-3 picks, P2 (own vs neighbor share, picks pooled -- descriptive only):")
print(comp.round(3).to_string())
for sysname, row in comp.iterrows():
    log.metric(f"{sysname}.own_share", float(row.get("own", 0.0)))
    log.metric(f"{sysname}.nbr_share", float(row.get("nbr", 0.0)))
comp.round(4).reset_index().to_csv("results/tables/g3b_p2_composition.csv", index=False)

# --- formal version: bootstrap over EVENTS, not picks ---
ev_comp = r.groupby(["event_id", "system"])["kind"].apply(lambda s: (s == "own").mean()).reset_index(name="own_share")
rng = np.random.default_rng(cfg["seed"])
n_boot = cfg["peers"]["n_boot"]
boot_rows = []
for sysname, g in ev_comp.groupby("system"):
    vals = g["own_share"].to_numpy()
    boots = rng.choice(vals, size=(n_boot, len(vals)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    boot_rows.append({"system": sysname, "own_share_mean": float(vals.mean()), "lo": float(lo), "hi": float(hi),
                      "n_events": len(vals)})
    log.metric(f"{sysname}.own_share_boot_mean", float(vals.mean()), lo=float(lo), hi=float(hi))
boot_df = pd.DataFrame(boot_rows).sort_values("own_share_mean", ascending=False)
print("\nEvent-level bootstrapped own_share (95% CI, resampled over events):")
print(boot_df.round(3).to_string(index=False))
print("\nsystem pairs with OVERLAPPING CIs (not distinguishable at this resolution):")
for a in boot_df.itertuples():
    for b in boot_df.itertuples():
        if a.system < b.system and not (a.hi < b.lo or b.hi < a.lo):
            print(f"  {a.system} vs {b.system}")
boot_df.to_csv("results/tables/g3b_p2_composition_ci.csv", index=False)
print("\nWrote results/tables/g3b_p2_composition.csv and g3b_p2_composition_ci.csv")