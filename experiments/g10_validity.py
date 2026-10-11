"""G10: attribution validity of the trained attention (definitions pinned in PROTOCOL.md "G10 definitions").

  uv run python experiments/g10_validity.py --rehearse   # Check 1 on DEV with the trained models; Check 2 with RANDOM weights; writes nothing
  uv run python experiments/g10_validity.py              # the real run on TEST (after the G6 test evaluation is recorded)

Check 1 (functional): Fidelity+ / Fidelity- at K=1 (primary) and K=2 (secondary) for three rankings -- trained attention,
  input-gradient L2 saliency, random (20 draws/event/seed) -- using mean substitution (train-item mean vector) and re-running
  the model; K_eff = min(K, n) (keep) / min(K, n-1) (mask). Balanced accuracy, seed-mean, event-level paired bootstrap.
Check 2 (alignment): AUC of attention weight predicting the judge's relevance over the judged TEST pairs, versus bm25/dense/
  cross_encoder scores (pooled = primary, within-event = secondary). The judged pairs are the BASELINES' top-3 picks (selection).
Gates (nothing is reported if any fails): G6 recorded + training outputs/checkpoints intact + code committed + no earlier G10 run
  (real); the full-pool predictions of every checkpoint reproduce g6_test_predictions.csv EXACTLY (real) / the recorded dev
  balanced accuracy (rehearsal); all judged pairs have baseline scores and attention weights."""
import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from lookup.common.runlog import RunLogger
from lookup.models.narrative_eval import bal_acc, verify_checkpoints
from lookup.models.narrative_g7 import collect_attention_weights, random_weights
from lookup.models.narrative_g10 import (alignment_auc, alignment_tables, analyze_fidelity, build_alignment_frame, fidelity_run,
                                         mean_item_vector, rank_agreement)
from lookup.models.narrative_train import load_checkpoint_narrative

ap = argparse.ArgumentParser()
ap.add_argument("--rehearse", action="store_true", help="Check 1 on DEV (trained models), Check 2 with random weights; writes nothing")
args = ap.parse_args()
REHEARSE = args.rehearse
K_LIST, DRAWS = (1, 2), 20
CODE = ["experiments/g10_validity.py", "src/lookup/models/narrative_g10.py", "src/lookup/models/narrative_eval.py",
        "src/lookup/models/narrative_train.py", "src/lookup/models/narrative_g7.py"]
BASELINES = ["bm25", "dense", "cross_encoder", "recency", "random"]


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, encoding="utf-8")


cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
tc, nb, seed = cfg["g6_train"], cfg["peers"]["n_boot"], cfg["seed"]
widths, seeds = [tc["hidden"], tc["sensitivity_hidden"]], sorted(tc["seeds"])
runs_all = pd.read_csv("results/tables/g6_train_runs.csv")
runs = runs_all[runs_all["final"] & (runs_all["system"] == "attention")].copy()
if len(runs) != len(widths) * len(seeds):
    raise SystemExit(f"expected {len(widths) * len(seeds)} final attention runs, found {len(runs)}")

if not REHEARSE:
    for tag in ("g6-train", "g6-test"):
        if git("rev-parse", "-q", "--verify", f"refs/tags/{tag}").returncode != 0:
            raise SystemExit(f"gate FAILED: tag {tag} not found (G10 runs after the G6 test evaluation is recorded).")
    if git("diff", "--quiet", "g6-train", "--", "results/tables/g6_train_runs.csv").returncode != 0:
        raise SystemExit("gate FAILED: g6_train_runs.csv differs from tag g6-train.")
    bad = verify_checkpoints(runs)
    if bad:
        raise SystemExit("gate FAILED:\n  " + "\n  ".join(bad))
    if git("status", "--porcelain", "--", *CODE).stdout.strip():
        raise SystemExit("gate FAILED: uncommitted changes in G10 code (commit first so the run is reproducible).")
    if Path("results/tables/g10_fidelity_summary.csv").exists():
        raise SystemExit("gate FAILED: g10_fidelity_summary.csv exists; G10 is one pre-registered analysis (re-run needs a logged Deviation).")
    print("gate passed: G6 recorded, training outputs/checkpoints intact, code committed, no earlier G10 run")

ds = torch.load("data/processed/g6_dataset.pt", weights_only=False)
train = ds["data"]["train"]
split = "dev" if REHEARSE else "test"
records, metas_eval = ds["data"][split], ds["meta"][split]
test_metas = ds["meta"]["test"]
test_records = None if REHEARSE else ds["data"]["test"]
if REHEARSE:
    ds["data"].pop("test", None)                                            # rehearsal never touches test RECORDS
del ds
y = np.array([e["label"] for e in records])
mean_vec = mean_item_vector([e["items"].numpy() for e in train])
print(f"mean item vector from {sum(e['items'].shape[0] for e in train)} train items (dim {len(mean_vec)}); "
      f"Check 1 on {split}: {len(records)} events")

# ================= Check 1 =================
fid_summ, fid_con, kk, agree = [], [], [], []
for h in widths:
    per_seed = []
    for s in seeds:
        r = runs[(runs["hidden"] == h) & (runs["seed"] == s)].iloc[0]
        model, _ = load_checkpoint_narrative(r.ckpt)
        out = fidelity_run(model, records, mean_vec, np.random.default_rng(10_000 + 100 * h + s), K_LIST, DRAWS)
        if REHEARSE:
            ok = abs(bal_acc(y, out["full"]) - r.dev_bal_acc) <= 1e-9
            what = f"recorded dev balanced accuracy {r.dev_bal_acc!r}"
        else:
            pred = pd.read_csv("results/tables/g6_test_predictions.csv")
            ok = (pred["event_id"].tolist() == [e["event_id"] for e in records]) and \
                 np.array_equal((pred[f"p_attention_h{h}_s{s}"].to_numpy() > 0.5).astype(float), out["full"])
            what = "g6_test_predictions.csv"
        if not ok:
            raise SystemExit(f"gate FAILED: full-pool predictions of attention h{h} seed {s} do not reproduce {what}.")
        per_seed.append(out)
        print(f"  h{h} seed {s}: full-pool predictions reproduce {'dev score' if REHEARSE else 'G6 test predictions'}")
    P = {"full": np.vstack([o["full"] for o in per_seed])}
    for K in K_LIST:
        for mode in ("keep", "mask"):
            for src in ("attention", "saliency"):
                P[(src, mode, K)] = np.vstack([o[(src, mode, K)] for o in per_seed])
            P[("random", mode, K)] = np.vstack([o[("random", mode, K)] for o in per_seed])
    summ, con = analyze_fidelity(y, P, nb, seed, K_LIST, hidden=h, primary_hidden=tc["hidden"])
    fid_summ.append(summ)
    fid_con.append(con)
    ra = [rank_agreement(o["_att"], o["_sal"]) for o in per_seed]
    agree.append({"hidden": h, **{k: float(np.mean([r_[k] for r_ in ra])) for k in ra[0]}})
    for (mode, K), arr in per_seed[0]["_keff"].items():
        kk.append({"hidden": h, "mode": mode, "K": K, "events_with_k_eff_below_K": int((arr < K).sum()), "events": len(arr)})
fid_summ, fid_con = pd.concat(fid_summ, ignore_index=True), pd.concat(fid_con, ignore_index=True)
agree, kk = pd.DataFrame(agree), pd.DataFrame(kk)

pd.set_option("display.width", 230)
print(f"\n=== Check 1 ({split}; seed-mean balanced accuracy, 95% event bootstrap) ===")
print(fid_summ[["hidden", "K", "source", "bal_keep", "keep_lo", "keep_hi", "bal_mask", "mask_lo", "mask_hi", "gap_plus", "gap_minus"]]
      .round(3).to_string(index=False))
print("\nContrasts (positive gap = the ranking is functionally load-bearing; PRIMARY = attention vs random, h8, K=1):")
for r in fid_con.sort_values(["hidden", "K"]).itertuples():
    if r.hidden == tc["hidden"]:
        print(f"  [{r.role:9s}] K={r.K} {r.contrast:42s} {r.diff:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]")
print("\nattention vs saliency rank agreement (descriptive, events with >=3 items):")
print(agree.round(3).to_string(index=False))
print("\nK_eff bookkeeping (events where fewer than K items could be kept/masked):")
print(kk.to_string(index=False))

# ================= Check 2 =================
jr = pd.read_parquet("data/processed/g3b_judge_test_results.parquet")
jr = jr[jr["ok"]]
rk = pd.read_parquet("data/processed/g3b_rankings.parquet")
rk2 = rk[(rk["split"] == "test") & (rk["pool"] == "P2")]
if REHEARSE:
    weights = {(h, s): random_weights(test_metas, 100 + s) for h in widths for s in seeds}
else:
    weights = collect_attention_weights(runs, test_records)
df, groups = build_alignment_frame(jr, rk2, test_metas, weights, BASELINES)
print(f"\n=== Check 2: {len(df)} judged TEST pairs, relevant rate {df['y'].mean():.3f}"
      f"{' (REHEARSAL: attention weights are RANDOM)' if REHEARSE else ''} ===")
res = alignment_auc(df, groups, nb, seed)
refs = ["bm25", "dense", "cross_encoder"]
a_summ, a_con = alignment_tables(res, refs, f"attention_h{tc['hidden']}")
_, a_con16 = alignment_tables(res, refs, f"attention_h{tc['sensitivity_hidden']}")
_, a_conxn = alignment_tables(res, refs, f"attention_h{tc['hidden']}_xn")
a_con = pd.concat([a_con.assign(role="primary"), a_con16.assign(role="sensitivity"), a_conxn.assign(role="sensitivity (weight x n_items)")],
                  ignore_index=True)
print(a_summ.pivot(index="system", columns="kind", values="auc").round(3).to_string())
print("\nAUC differences (attention - baseline), PRIMARY = pooled, h8:")
for r in a_con.itertuples():
    if r.role == "primary":
        print(f"  [{r.kind:6s}] {r.contrast:36s} {r.diff:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]")
print("\nCAVEAT: the judged pairs are the baselines' own top-3 picks, so baseline AUCs are measured on pairs they selected "
      "(e.g. the 'random' system can fall below 0.5); attention was not part of the pool.")

if REHEARSE:
    print("\nREHEARSAL finished: pipeline works end to end (Check 1 on dev with trained models; Check 2 with RANDOM weights). Nothing written.")
else:
    log = RunLogger("g10_validity", {"K": list(K_LIST), "draws": DRAWS, "n_boot": nb, "widths": widths}, seed)
    for r in fid_con.itertuples():
        log.metric(f"check1.h{r.hidden}.K{r.K}.{r.contrast}", r.diff, lo=r.lo, hi=r.hi, role=r.role)
    for r in a_con.itertuples():
        log.metric(f"check2.{r.kind}.{r.contrast}", r.diff, lo=r.lo, hi=r.hi, role=r.role)
    fid_summ.to_csv("results/tables/g10_fidelity_summary.csv", index=False)
    fid_con.to_csv("results/tables/g10_fidelity_contrasts.csv", index=False)
    agree.to_csv("results/tables/g10_rank_agreement.csv", index=False)
    kk.to_csv("results/tables/g10_k_effective.csv", index=False)
    a_summ.to_csv("results/tables/g10_alignment_auc.csv", index=False)
    a_con.to_csv("results/tables/g10_alignment_contrasts.csv", index=False)
    print("\nWrote results/tables/g10_*.csv")