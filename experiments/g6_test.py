"""G6 one-shot TEST evaluation (primary G6 result). Run ONCE, after training is frozen (tag g6-train).

  uv run python experiments/g6_test.py --rehearse   # full pipeline on the DEV split (no test record is loaded; nothing written)
  uv run python experiments/g6_test.py              # the real, one-shot test evaluation

Gates (nothing is evaluated or written if any fails):
  1. G6 training configuration locked (PROTOCOL section, complete g6_train block, tag g6-config, block identical to the tag);
  2. training outputs unchanged since tag g6-train (g6_train_runs.csv / g6_train_summary.csv identical to the tagged versions);
  3. all final checkpoints exist and match the sha256 recorded at training time; run count = systems x widths x seeds;
  4. every checkpoint, reloaded here, reproduces its recorded DEV balanced accuracy (checkpoint + dataset + eval wiring);
  5. split sizes / class balance equal results/tables/g6_pool_summary.csv;
  6. REAL run only: the evaluation code is committed (clean tree) and no g6_test_results.csv exists yet (one shot).
Statistics exactly as locked in PROTOCOL.md: per system, seed-mean balanced accuracy; 95% percentile bootstrap over EVENTS
(shared resamples across seeds and systems); paired contrasts on the same resamples. Majority class (train majority) = 0.5."""
import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from lookup.common.runlog import RunLogger
from lookup.models.narrative_eval import analyze, collect_predictions, default_contrasts, verify_checkpoints
from lookup.models.narrative_train import SYSTEMS, dev_balanced, load_checkpoint_narrative, lock_problems

ap = argparse.ArgumentParser()
ap.add_argument("--rehearse", action="store_true", help="run the whole pipeline on DEV; never loads test; writes nothing")
args = ap.parse_args()
REHEARSE = args.rehearse
SPLIT = "dev" if REHEARSE else "test"
CODE = ["experiments/g6_test.py", "src/lookup/models/narrative_eval.py", "src/lookup/models/narrative_train.py",
        "src/lookup/models/narrative.py"]


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, encoding="utf-8")


cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
problems = lock_problems(Path("PROTOCOL.md").read_text(encoding="utf-8"), cfg)
if problems:
    raise SystemExit("gate 1 FAILED:\n  " + "\n  ".join(problems))
tc = cfg["g6_train"]
shown = git("show", "g6-config:configs/base.yaml")
if shown.returncode != 0 or yaml.safe_load(shown.stdout).get("g6_train") != tc:
    raise SystemExit("gate 1 FAILED: g6_train differs from (or tag g6-config is missing for) the locked configuration.")
print("gate 1 passed: training configuration locked (tag g6-config)")

if git("rev-parse", "-q", "--verify", "refs/tags/g6-train").returncode != 0:
    raise SystemExit("gate 2 FAILED: tag g6-train not found.")
if git("diff", "--quiet", "g6-train", "--", "results/tables/g6_train_runs.csv", "results/tables/g6_train_summary.csv").returncode != 0:
    raise SystemExit("gate 2 FAILED: training tables differ from the versions tagged g6-train.")
print("gate 2 passed: training tables identical to tag g6-train")

runs_all = pd.read_csv("results/tables/g6_train_runs.csv")
runs = runs_all[runs_all["final"]].copy()
widths = [tc["hidden"], tc["sensitivity_hidden"]]
expected_runs = len(SYSTEMS) * len(widths) * len(tc["seeds"])
if len(runs) != expected_runs or set(runs["seed"]) != set(tc["seeds"]) or set(runs["hidden"]) != set(widths):
    raise SystemExit(f"gate 3 FAILED: expected {expected_runs} final runs over seeds {tc['seeds']} and widths {widths}, "
                     f"found {len(runs)}")
bad = verify_checkpoints(runs)
if bad:
    raise SystemExit("gate 3 FAILED:\n  " + "\n  ".join(bad))
print(f"gate 3 passed: {len(runs)} final checkpoints present and match their recorded sha256")

if not REHEARSE:
    if Path("results/tables/g6_test_results.csv").exists():
        raise SystemExit("gate 6 FAILED: results/tables/g6_test_results.csv exists. The test set is evaluated ONCE.")
    dirty = git("status", "--porcelain", "--", *CODE).stdout.strip()
    if dirty:
        raise SystemExit("gate 6 FAILED: evaluation code has uncommitted changes (commit it first, so the test run is "
                         "reproducible from a clean tree):\n" + dirty)

ds = torch.load("data/processed/g6_dataset.pt", weights_only=False)
train, dev = ds["data"]["train"], ds["data"]["dev"]
records, metas = ds["data"][SPLIT], ds["meta"][SPLIT]
if REHEARSE:
    ds["data"].pop("test", None)
    ds["meta"].pop("test", None)
del ds
summ = pd.read_csv("results/tables/g6_pool_summary.csv").set_index("split")
for sp, recs in (("dev", dev), (SPLIT, records)):
    pos = float(np.mean([e["label"] for e in recs]))
    if len(recs) != int(summ.loc[sp, "eligible"]) or abs(pos - float(summ.loc[sp, "pos_rate_eligible"])) > 1e-9:
        raise SystemExit(f"gate 5 FAILED: {sp} has {len(recs)} events / pos rate {pos:.4f}, "
                         f"g6_pool_summary.csv says {summ.loc[sp, 'eligible']} / {summ.loc[sp, 'pos_rate_eligible']:.4f}")
print(f"gate 5 passed: split sizes and class balance match g6_pool_summary.csv (evaluating: {SPLIT}, {len(records)} events)")

for r in runs.itertuples():
    model, ck = load_checkpoint_narrative(r.ckpt)
    got = dev_balanced(model, dev, ck["eval_seed"])[0]
    if abs(got - r.dev_bal_acc) > 1e-9:
        raise SystemExit(f"gate 4 FAILED: {r.ckpt} reproduces dev balanced accuracy {got!r}, training recorded {r.dev_bal_acc!r}")
print(f"gate 4 passed: all {len(runs)} checkpoints reproduce their recorded dev balanced accuracy")

# ---- evaluation ----
y = np.array([e["label"] for e in records])
preds, probs, own = collect_predictions(runs, records, metas)
maj = int(round(float(np.mean([e["label"] for e in train]))))
preds[("majority", 0)] = np.full((1, len(y)), float(maj))
results, contrasts, per_run = analyze(y, preds, tc["n_boot"], cfg["seed"], default_contrasts(*widths))

seeds_sorted = sorted(tc["seeds"])
per_run["seed"] = [seeds_sorted[r] if s != "majority" else -1 for s, r in zip(per_run["system"], per_run["row"])]
share = float(np.mean([float(np.mean(m["kind"] == "own")) for m in metas]))
results["own_attention_mass"] = [float(np.mean(own[(s, h)])) if (s, h) in own else np.nan
                                 for s, h in zip(results["system"], results["hidden"])]
results["own_item_share"] = [share if s == "attention" else np.nan for s in results["system"]]

pd.set_option("display.width", 230)
tag = "REHEARSAL ON DEV (not test; dev is also the early-stopping set, so these are optimistic)" if REHEARSE else "TEST (one-shot)"
print(f"\n=== {tag}: seed-mean balanced accuracy, 95% bootstrap CI over {len(y)} events ({tc['n_boot']} resamples) ===")
print(results[["system", "hidden", "bal_acc", "ci_lo", "ci_hi", "seed_min", "seed_max", "accuracy", "tpr", "tnr",
               "pred_pos_rate"]].round(3).to_string(index=False))
print("\n=== Paired contrasts (same resamples) ===")
print(contrasts[["contrast", "role", "diff", "ci_lo", "ci_hi", "frac_boot_gt0"]].round(3).to_string(index=False))
print(f"\nattention mass on OWN items vs own share of items ({SPLIT}, descriptive): "
      + ", ".join(f"h{h}: {np.mean(v):.3f}" for (s, h), v in sorted(own.items())) + f"  (uniform = {share:.3f})")

if REHEARSE:
    print("\nREHEARSAL finished: pipeline works end to end on dev. Nothing was written and no test record was loaded.")
else:
    log = RunLogger("g6_test", {**tc, "split": "test"}, cfg["seed"])
    for r in results.itertuples():
        log.metric(f"test.{r.system}.h{r.hidden}.bal_acc", r.bal_acc, ci_lo=r.ci_lo, ci_hi=r.ci_hi)
    for r in contrasts.itertuples():
        log.metric(f"test.contrast.{r.contrast}", r.diff, ci_lo=r.ci_lo, ci_hi=r.ci_hi, role=r.role)
    results.to_csv("results/tables/g6_test_results.csv", index=False)
    contrasts.to_csv("results/tables/g6_test_contrasts.csv", index=False)
    per_run.to_csv("results/tables/g6_test_per_run.csv", index=False)
    wide = pd.DataFrame({"event_id": [e["event_id"] for e in records], "label": y})
    for (s, h), P in sorted(probs.items()):
        for row, sd in enumerate(seeds_sorted):
            wide[f"p_{s}_h{h}_s{sd}"] = P[row]
    wide.to_csv("results/tables/g6_test_predictions.csv", index=False)
    print("\nWrote results/tables/g6_test_results.csv, g6_test_contrasts.csv, g6_test_per_run.csv, g6_test_predictions.csv. "
          "The test set has now been evaluated once; do not change the configuration, code or checkpoints and re-run.")