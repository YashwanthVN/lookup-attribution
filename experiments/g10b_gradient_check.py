"""G10b (EXPLORATORY, not pre-registered): is the attention-vs-gradient-saliency agreement mechanical?

  uv run python experiments/g10b_gradient_check.py --rehearse   # DEV records, writes nothing
  uv run python experiments/g10b_gradient_check.py              # TEST records (requires tag g6-test + committed code)

Uses the final attention checkpoints of G6 (hidden 8 and 16, 5 seeds), the train-mean item vector (as in G10), and
reports per event: Spearman(w, sal), the shuffled-h null, the log-spread ratio, and occlusion |delta logit| agreement.
Output is labeled exploratory; nothing here changes any pre-registered result."""
import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from lookup.common.runlog import RunLogger
from lookup.models.narrative_g10 import mean_item_vector
from lookup.models.narrative_g10b import decompose_event, event_rank_stats, occlusion_abs_deltas, summarize_checkpoints
from lookup.models.narrative_train import load_checkpoint_narrative

ap = argparse.ArgumentParser()
ap.add_argument("--rehearse", action="store_true")
args = ap.parse_args()
REHEARSE, N_PERM = args.rehearse, 200
CODE = ["experiments/g10b_gradient_check.py", "src/lookup/models/narrative_g10b.py"]


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, encoding="utf-8")


cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
tc, nb, seed = cfg["g6_train"], cfg["peers"]["n_boot"], cfg["seed"]
runs_all = pd.read_csv("results/tables/g6_train_runs.csv")
runs = runs_all[runs_all["final"] & (runs_all["system"] == "attention")]
if len(runs) != 2 * len(tc["seeds"]):
    raise SystemExit(f"expected {2 * len(tc['seeds'])} final attention runs, found {len(runs)}")
if not REHEARSE:
    if git("rev-parse", "-q", "--verify", "refs/tags/g6-test").returncode != 0:
        raise SystemExit("gate FAILED: tag g6-test not found.")
    if git("status", "--porcelain", "--", *CODE).stdout.strip():
        raise SystemExit("gate FAILED: uncommitted changes in G10b code.")
    if Path("results/tables/g10b_summary.csv").exists():
        raise SystemExit("g10b_summary.csv exists; re-running needs a logged note.")

ds = torch.load("data/processed/g6_dataset.pt", weights_only=False)
train = ds["data"]["train"]
split = "dev" if REHEARSE else "test"
records = ds["data"][split]
if REHEARSE:
    ds["data"].pop("test", None)
del ds
mean_vec = mean_item_vector([e["items"].numpy() for e in train])
log = RunLogger("g10b_rehearse" if REHEARSE else "g10b", {"split": split, "n_perm": N_PERM, "exploratory": True}, seed)
print(f"G10b on {split}: {len(records)} events, {len(runs)} checkpoints")

rows, rng = [], np.random.default_rng(seed)
for r in runs.itertuples():
    model, _ = load_checkpoint_narrative(r.ckpt)
    for pos, e in enumerate(records):
        if e["items"].shape[0] < 3:
            continue
        w, sal = decompose_event(model, e["q"], e["items"])
        occ = occlusion_abs_deltas(model, e["q"], e["items"], mean_vec)
        rows.append({"event_pos": pos, "event_id": e["event_id"], "hidden": int(r.hidden), "seed": int(r.seed),
                     **event_rank_stats(w, sal, occ, N_PERM, rng)})
    print(f"  h{r.hidden} seed {r.seed} done")

per = pd.DataFrame(rows)
summ = pd.DataFrame(summarize_checkpoints(rows, nb, seed))
pd.set_option("display.width", 200)
print("\n=== G10b (exploratory) ===")
print(summ.round(3).to_string(index=False))
print("\nReading guide: rho_obs close to rho_null => agreement is carried by the spread of attention itself (mechanical);"
      " spread_ratio >> 1 => same. rho_occ_att_minus_sal > 0 (CI excl. 0) => attention tracks actual occlusion effect better than gradient saliency.")
if REHEARSE:
    print("\nRehearsal finished; nothing written.")
else:
    per.to_csv("results/tables/g10b_per_event.csv", index=False)
    summ.to_csv("results/tables/g10b_summary.csv", index=False)
    print("\nWrote results/tables/g10b_per_event.csv and g10b_summary.csv")