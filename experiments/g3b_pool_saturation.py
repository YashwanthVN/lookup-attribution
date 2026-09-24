"""Diagnoses whether the P1 pool is saturated with relevant items (which would explain a high random
baseline and compress the gap between rankers). Reads what g3b_score.py already wrote -- no new judging,
no new labels, just re-reading n_pos from results/tables/g3b_event_metrics.csv.
Run: uv run python experiments/g3b_pool_saturation.py"""
from pathlib import Path
import pandas as pd

Path("results/tables").mkdir(parents=True, exist_ok=True)

m = pd.read_csv("results/tables/g3b_event_metrics.csv")
one_sys = m[m["system"] == "bm25"]

print(f"events: {len(one_sys)}")
print("\nn_pos distribution (relevant items among the up-to-3 scored, per event):")
dist = one_sys["n_pos"].value_counts().sort_index().rename("events").reset_index()
dist.columns = ["n_pos", "events"]
dist["share"] = dist["events"] / len(one_sys)
print(dist.to_string(index=False))

# 1. Save the distribution table
dist.to_csv("results/tables/g3b_pool_saturation_dist.csv", index=False)

print(f"\nmean n_pos: {one_sys['n_pos'].mean():.2f}")
print(f"events with n_pos == 0: {(one_sys['n_pos'] == 0).sum()} ({(one_sys['n_pos'] == 0).mean():.1%})")
print(f"events with n_pos >= 2: {(one_sys['n_pos'] >= 2).sum()} ({(one_sys['n_pos'] >= 2).mean():.1%})")

ev = pd.read_parquet("data/processed/g3b_events.parquet")
ev = ev[ev["split"] == "test"][["event_id", "n_own"]]
j = one_sys.merge(ev, on="event_id", how="left")

# 2. Save the saturation by n_own breakdown table
sat_by_n_own = j.groupby("n_own")["n_pos"].agg(["count", "mean"]).reset_index()
sat_by_n_own.to_csv("results/tables/g3b_pool_saturation.csv", index=False)

print("\npool coverage: n_pos vs n_own")
print(sat_by_n_own.to_string(index=False))