"""G6 training: attention model + mean-pool + random-attention baselines, 5 seeds, primary width (and the
pre-declared sensitivity width), on TRAIN with early stopping on DEV. TEST IS NEVER READ HERE (its records are
dropped unread right after loading); a separate one-shot script evaluates test after these weights are saved.

Gates (nothing trains / nothing is written if any fails):
  1. the G6 training configuration is locked: PROTOCOL section present, g6_train block complete, git tag g6-config
     exists, and the working-tree g6_train block is IDENTICAL to the tagged one;
  2. dataset counts equal results/tables/g6_pool_summary.csv (train/dev);
  3. each trained model's dev balanced accuracy, recomputed from the returned weights, equals fit()'s best (for the
     deterministic models), and each saved checkpoint reloads to the identical dev score;
  4. a full run is refused if results/tables/g6_train_runs.csv already exists (one a-priori run, no re-rolls).
Convergence rule (pre-registered): if ANY run's best epoch is the last evaluated epoch, ALL runs are repeated once with
the epoch budget doubled; the doubled run is the FINAL one (see PROTOCOL clarification), both are reported.

  uv run python experiments/g6_train.py --smoke     # wiring check: 20 epochs, seed 0, primary width, no tables
  uv run python experiments/g6_train.py             # the real run"""
import argparse
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from lookup.common.runlog import RunLogger
from lookup.models.narrative import balanced_accuracy, majority_class_predict
from lookup.models.narrative_train import SYSTEMS, convergence_triggered, lock_problems, run_one, summarize

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true", help="wiring check only: 20 epochs, first seed, primary width")
args = ap.parse_args()
SMOKE = args.smoke


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, encoding="utf-8")


cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
problems = lock_problems(Path("PROTOCOL.md").read_text(encoding="utf-8"), cfg)
if problems:
    raise SystemExit("gate 1 FAILED (config not locked):\n  " + "\n  ".join(problems))
tc = cfg["g6_train"]
if git("rev-parse", "-q", "--verify", "refs/tags/g6-config").returncode != 0:
    raise SystemExit("gate 1 FAILED: git tag g6-config not found. Commit PROTOCOL.md + configs/base.yaml and tag it first.")
shown = git("show", "g6-config:configs/base.yaml")
if shown.returncode != 0 or yaml.safe_load(shown.stdout).get("g6_train") != tc:
    raise SystemExit("gate 1 FAILED: the g6_train block in configs/base.yaml differs from the one tagged g6-config. "
                     "Changing a locked hyperparameter is a protocol Deviation, not an edit.")
print(f"gate 1 passed: G6 training configuration is locked (tag g6-config); {'SMOKE run' if SMOKE else 'full run'}")

if not SMOKE and Path("results/tables/g6_train_runs.csv").exists():
    raise SystemExit("gate 4 FAILED: results/tables/g6_train_runs.csv already exists. The protocol allows ONE a-priori "
                     "full run; re-running after seeing dev scores needs a logged Deviation (delete the file only then).")

ds = torch.load("data/processed/g6_dataset.pt", weights_only=False)
train, dev, dev_meta = ds["data"]["train"], ds["data"]["dev"], ds["meta"]["dev"]
del ds                                                    # TEST records are dropped unread
summ = pd.read_csv("results/tables/g6_pool_summary.csv").set_index("split")
if (len(train), len(dev)) != (int(summ.loc["train", "eligible"]), int(summ.loc["dev", "eligible"])):
    raise SystemExit(f"gate 2 FAILED: dataset has {len(train)}/{len(dev)} train/dev events, "
                     f"g6_pool_summary.csv says {summ.loc['train', 'eligible']}/{summ.loc['dev', 'eligible']}")
print(f"gate 2 passed: {len(train)} train / {len(dev)} dev events; item_dim {train[0]['items'].shape[1]}, q_dim {train[0]['q'].shape[0]}")

y_tr, y_dev = np.array([e["label"] for e in train]), np.array([e["label"] for e in dev])
maj_bal = balanced_accuracy(y_dev, majority_class_predict(y_tr, len(dev)))
print(f"majority-class dev balanced accuracy: {maj_bal:.3f} (constant predictor; train positive rate {y_tr.mean():.3f})")

seeds = tc["seeds"][:1] if SMOKE else tc["seeds"]
widths = [tc["hidden"]] if SMOKE else [tc["hidden"], tc["sensitivity_hidden"]]
ckpt_dir = Path("results/checkpoints/g6_smoke" if SMOKE else "results/checkpoints/g6")
log = RunLogger("g6_train_smoke" if SMOKE else "g6_train", {**tc, "smoke": SMOKE}, cfg["seed"])
log.metric("majority_dev_balanced_accuracy", float(maj_bal))


def run_stage(epochs):
    rows = []
    for hidden in widths:
        for system in SYSTEMS:
            for seed in seeds:
                t0 = time.time()
                r = run_one(system, hidden, seed, train, dev, tc, epochs, ckpt_dir, dev_meta)
                rows.append(r)
                log.metric(f"{system}.h{hidden}.s{seed}.e{epochs}.dev_bal_acc", r["dev_bal_acc"], epoch=r["best_epoch"])
                print(f"[{epochs:>3d} ep] {system:<17s} h{hidden:<2d} seed {seed}: best epoch {r['best_epoch']:>3d}  "
                      f"dev bal-acc {r['dev_bal_acc']:.3f}  pred-pos {r['dev_pred_pos_rate']:.2f}  ({time.time() - t0:.0f}s)")
    return pd.DataFrame(rows)


epochs1 = 20 if SMOKE else tc["epochs"]
runs = run_stage(epochs1)
final_epochs = epochs1
hit = convergence_triggered(runs)
log.log("convergence", triggered=bool(len(hit)), n_runs_hit=int(len(hit)), epochs=epochs1)
if len(hit):
    print(f"\nCONVERGENCE RULE: {len(hit)} run(s) had their best epoch at the budget edge "
          f"({', '.join(f'{r.system}/h{r.hidden}/s{r.seed}' for r in hit.itertuples())}).")
    if not SMOKE:
        print(f"Re-running ALL runs once with the budget doubled to {2 * tc['epochs']} epochs (pre-registered).")
        runs = pd.concat([runs, run_stage(2 * tc["epochs"])], ignore_index=True)
        final_epochs = 2 * tc["epochs"]
else:
    print("\nconvergence rule: not triggered (no run's best epoch was at the budget edge).")

runs["final"] = runs["epochs_budget"] == final_epochs
summary = summarize(runs)
pd.set_option("display.width", 230)
print("\n=== Dev summary (selected on dev => optimistic; majority baseline = %.3f) ===" % maj_bal)
print(summary[["epochs_budget", "system", "hidden", "n", "dev_bal_mean", "dev_bal_min", "dev_bal_max",
               "best_epoch_mean", "n_hit_budget", "dev_pred_pos_rate_mean"]].round(3).to_string(index=False))
att = summary[summary["system"] == "attention"]
print("\nattention mass on OWN items (dev, descriptive) vs own share of items (uniform attention would equal it):")
print(att[["epochs_budget", "hidden", "dev_own_attention_mass_mean", "dev_own_item_share_mean"]].round(3).to_string(index=False))
degenerate = runs[(runs["dev_pred_pos_rate"] <= 0.0) | (runs["dev_pred_pos_rate"] >= 1.0)]
if len(degenerate):
    print(f"\nNOTE: {len(degenerate)} run(s) predict a single class on dev (balanced accuracy 0.5): "
          f"{', '.join(f'{r.system}/h{r.hidden}/s{r.seed}' for r in degenerate.itertuples())}")

if SMOKE:
    print("\nSMOKE run finished: wiring OK. Nothing written to results/tables. Smoke numbers are meaningless (20 epochs).")
else:
    runs.to_csv("results/tables/g6_train_runs.csv", index=False)
    summary.to_csv("results/tables/g6_train_summary.csv", index=False)
    print(f"\nWrote results/tables/g6_train_runs.csv (per-run, with checkpoint sha256) and g6_train_summary.csv. "
          f"FINAL runs = epoch budget {final_epochs}. Checkpoints in {ckpt_dir}/ are gitignored; their sha256 is in the table.")
