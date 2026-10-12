"""G8: evidence for the `attention` condition (TEST events only): top-3 P2 candidates ranked by the seed-averaged trained attention
weights of the hidden-8 checkpoints (the same rankings G7 scored, averaged over seeds into ONE ranking per event).
Run after the G6 test evaluation is recorded: uv run python experiments/g8_evidence_attention.py"""
import subprocess

import numpy as np
import pandas as pd
import torch
import yaml

from lookup.common.runlog import RunLogger
from lookup.data.manifest import update_manifest
from lookup.explain.evidence import condition_evidence
from lookup.models.narrative_eval import verify_checkpoints
from lookup.models.narrative_g7 import collect_attention_weights, rankings_from_weights

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
tc, K = cfg["g6_train"], cfg["g8"]["k"]
log = RunLogger("g8_evidence_attention", {"k": K, "hidden": tc["hidden"]}, cfg["seed"])


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, encoding="utf-8")


for tag in ("g6-train", "g6-test"):
    if git("rev-parse", "-q", "--verify", f"refs/tags/{tag}").returncode != 0:
        raise SystemExit(f"gate FAILED: tag {tag} not found.")
if git("status", "--porcelain", "--", "experiments/g8_evidence_attention.py", "src/lookup/models/narrative_g7.py").stdout.strip():
    raise SystemExit("gate FAILED: uncommitted changes in the code that builds attention evidence.")
runs_all = pd.read_csv("results/tables/g6_train_runs.csv")
runs = runs_all[runs_all["final"] & (runs_all["system"] == "attention") & (runs_all["hidden"] == tc["hidden"])]
bad = verify_checkpoints(runs)
if bad or len(runs) != len(tc["seeds"]):
    raise SystemExit("gate FAILED: checkpoints missing or tampered: " + "; ".join(bad))

ds = torch.load("data/processed/g6_dataset.pt", weights_only=False)
records, metas = ds["data"]["test"], ds["meta"]["test"]
del ds
w = collect_attention_weights(runs, records)                                  # {(hidden, seed): [per-event arrays]}
mean_w = [np.mean([w[(tc["hidden"], s)][i] for s in tc["seeds"]], axis=0) for i in range(len(metas))]
rankings = rankings_from_weights(mean_w, metas, "attention")
pool = pd.read_parquet("data/processed/g3b_pool.parquet")
ev = pd.read_parquet("data/processed/g8_events.parquet")
evid = condition_evidence(rankings, pool, {"attention": "attention"}, K)
test_ids = set(ev.loc[ev["split"] == "test", "event_id"])
if set(evid["event_id"]) != test_ids:
    raise SystemExit("gate FAILED: attention evidence events differ from the test events.")
pool_size = pool.drop_duplicates(["event_id", "link_isin", "url"]).groupby("event_id").size()
if any(n != min(K, int(pool_size[e])) for e, n in evid.groupby("event_id").size().items()):
    raise SystemExit("gate FAILED: some events do not have min(k, pool size) attention evidence items.")
print(f"gate passed: {len(test_ids)} test events x up to {K} attention-ranked evidence items; own share {float((evid['kind'] == 'own').mean()):.3f}")
log.metric("own_share", float((evid["kind"] == "own").mean()))
evid.to_parquet("data/processed/g8_evidence_attention.parquet", index=False)
update_manifest("data/manifest.json", {"data/processed/g8_evidence_attention.parquet": {
    "source": "derived: G8 top-3 P2 evidence for the attention condition (test only, seed-averaged hidden-8 weights)",
    "retrieved": pd.Timestamp.today().date().isoformat()}})
print("Wrote data/processed/g8_evidence_attention.parquet")