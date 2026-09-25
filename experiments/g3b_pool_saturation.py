"""Diagnoses whether the P1 pool is saturated with relevant items (which would explain a high random
baseline and compress the gap between rankers). Reads what g3b_score.py already wrote -- no new judging,
no new labels, just re-reading n_pos from results/tables/g3b_event_metrics_P1.csv.
Run: uv run python experiments/g3b_pool_saturation.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from lookup.common.runlog import RunLogger

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
log = RunLogger("g3b_pool_saturation", {"reference_system": "bm25"}, cfg["seed"])

m = pd.read_csv("results/tables/g3b_event_metrics_P1.csv")
one_sys = m[m["system"] == "bm25"]  # relevance is the same regardless of system when pool coverage is
                                    # complete (true for almost every event here, since most have <=3
                                    # own candidates and pool_depth=3 covers all of them for every system)
print(f"events: {len(one_sys)}")

dist = one_sys["n_pos"].value_counts().sort_index()
print("\nn_pos distribution (relevant items among the up-to-3 scored, per event):")
print(dist.to_string())
zero_frac = float((one_sys["n_pos"] == 0).mean())
ge2_frac = float((one_sys["n_pos"] >= 2).mean())
mean_npos = float(one_sys["n_pos"].mean())
print(f"\nmean n_pos: {mean_npos:.2f}")
print(f"events with n_pos == 0 (unwinnable for every system): {(one_sys['n_pos'] == 0).sum()} ({zero_frac:.1%})")
print(f"events with n_pos >= 2 out of <=3 (near-trivial for ANY ranker): {(one_sys['n_pos'] >= 2).sum()} ({ge2_frac:.1%})")
log.metric("n_events", len(one_sys))
log.metric("mean_n_pos", mean_npos)
log.metric("frac_n_pos_zero", zero_frac)
log.metric("frac_n_pos_ge2", ge2_frac)

ev = pd.read_parquet("data/processed/g3b_events.parquet")
ev = ev[ev["split"] == "test"][["event_id", "n_own"]]
j = one_sys.merge(ev, on="event_id", how="left")
by_nown = j.groupby("n_own")["n_pos"].agg(["count", "mean"]).reset_index()
print("\npool coverage: n_pos vs n_own")
print(by_nown.to_string(index=False))

by_nown.to_csv("results/tables/g3b_pool_saturation.csv", index=False)
dist.rename_axis("n_pos").reset_index(name="events").to_csv(
    "results/tables/g3b_pool_saturation_dist.csv", index=False)

fig, axs = plt.subplots(1, 2, figsize=(11, 4))
axs[0].bar(dist.index.astype(str), dist.values)
axs[0].set_xlabel("n_pos (relevant items in a <=3 pool)")
axs[0].set_ylabel("events")
axs[0].set_title(f"P1 pool saturation (n={len(one_sys)} test events)")
axs[1].bar(by_nown["n_own"].astype(str), by_nown["mean"])
axs[1].axhline(3, ls="--", c="gray", lw=1)
axs[1].set_xlabel("n_own (candidates available before pool_depth cap)")
axs[1].set_ylabel("mean n_pos (of <=3 scored)")
axs[1].set_title("Relevant items scored, by candidate-pool size")
plt.tight_layout()
plt.savefig("results/figures/g3b_pool_saturation.png", dpi=200)
print("\nWrote results/tables/g3b_pool_saturation.csv, g3b_pool_saturation_dist.csv, "
     "and results/figures/g3b_pool_saturation.png")