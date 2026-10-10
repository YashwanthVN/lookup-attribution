"""G7 (retrieval reuse): rank each TEST event's candidates by the trained attention weights and score them with the EXISTING
G3b machinery (event_metrics / summarize / paired_diff_events) against the EXISTING judged labels. No new judging.

  uv run python experiments/g7_attention_retrieval.py --rehearse   # random weights instead of trained ones; writes nothing
  uv run python experiments/g7_attention_retrieval.py              # real run (after the G6 test evaluation is recorded)

Gates (nothing is reported if any fails):
  1. REAL run: tags g6-train and g6-test exist, G6 test results are recorded, training tables unchanged, checkpoints match
     their sha256, evaluation code committed (clean tree);
  2. the existing baselines, recomputed here from g3b_rankings + judged labels, reproduce results/tables/g3b_summary_P1/P2.csv
     EXACTLY (same labels, same machinery);
  3. the dataset's test events are exactly the judged events; per (event, pool) the attention candidates equal the baselines'.
Systems: attention_h8 (primary), attention_h16 (sensitivity), plus random_unpooled = seeded random weights scored under the
SAME rules as attention (a floor for systems that were not part of the judging pool). Per-event metrics are averaged over the 5
seeds, then bootstrapped over events (2000 resamples, seed 42) exactly like every other retrieval number in this project."""
import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from lookup.common.runlog import RunLogger
from lookup.eval.judged_retrieval import event_metrics, paired_diff_events, summarize
from lookup.models.narrative_eval import verify_checkpoints
from lookup.models.narrative_g7 import (candidate_set_issues, collect_attention_weights, condense, judged_coverage,
                                        judged_keys, own_share_per_event, random_weights, rankings_from_weights, seed_mean,
                                        seed_spread)

ap = argparse.ArgumentParser()
ap.add_argument("--rehearse", action="store_true", help="random weights instead of trained ones; writes nothing")
args = ap.parse_args()
REHEARSE = args.rehearse
CODE = ["experiments/g7_attention_retrieval.py", "src/lookup/models/narrative_g7.py", "src/lookup/eval/judged_retrieval.py"]
COLS = ["ndcg@3", "mrr", "hit@1"]
BASELINES = ["cross_encoder", "dense", "bm25", "recency", "random", "random_unpooled"]
PRIMARY = {("attention_h8", "cross_encoder", "ndcg@3"), ("attention_h8", "dense", "ndcg@3")}


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, encoding="utf-8")


cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
tc, nb, seed = cfg["g6_train"], cfg["peers"]["n_boot"], cfg["seed"]
widths = [tc["hidden"], tc["sensitivity_hidden"]]
runs_all = pd.read_csv("results/tables/g6_train_runs.csv")
runs = runs_all[runs_all["final"] & (runs_all["system"] == "attention")].copy()

if not REHEARSE:
    for tag in ("g6-train", "g6-test"):
        if git("rev-parse", "-q", "--verify", f"refs/tags/{tag}").returncode != 0:
            raise SystemExit(f"gate 1 FAILED: tag {tag} not found (G7 runs after the G6 test evaluation is recorded).")
    if not Path("results/tables/g6_test_results.csv").exists():
        raise SystemExit("gate 1 FAILED: results/tables/g6_test_results.csv missing.")
    if git("diff", "--quiet", "g6-train", "--", "results/tables/g6_train_runs.csv").returncode != 0:
        raise SystemExit("gate 1 FAILED: g6_train_runs.csv differs from tag g6-train.")
    bad = verify_checkpoints(runs)
    if bad:
        raise SystemExit("gate 1 FAILED:\n  " + "\n  ".join(bad))
    dirty = git("status", "--porcelain", "--", *CODE).stdout.strip()
    if dirty:
        raise SystemExit("gate 1 FAILED: uncommitted changes in G7 code:\n" + dirty)
    print("gate 1 passed: G6 recorded, training outputs and checkpoints intact, code committed")
if len(runs) != len(widths) * len(tc["seeds"]):
    raise SystemExit(f"expected {len(widths) * len(tc['seeds'])} final attention runs, found {len(runs)}")

# ---- existing G3b labels and rankings, exactly as g3b_score.py builds them ----
jr = pd.read_parquet("data/processed/g3b_judge_test_results.parquet")
jr = jr[jr["ok"]]
relevance = {(r.event_id, r.link_isin, r.url): int(r.relevant) for r in jr.itertuples()}
judged_events = set(jr["event_id"])
base = pd.read_parquet("data/processed/g3b_rankings.parquet")
base = base[(base["split"] == "test") & base["event_id"].isin(judged_events)]
for pool in ("P1", "P2"):                                              # gate 2: baselines reproduce the reported G3b tables
    ref = pd.read_csv(f"results/tables/g3b_summary_{pool}.csv")
    now = summarize(event_metrics(base, relevance, pool=pool, k=3), COLS, nb, seed)
    m = ref.merge(now, on=["system", "metric"], suffixes=("_ref", "_now"))
    diff = max(float((m[f"{c}_ref"] - m[f"{c}_now"]).abs().max()) for c in ("mean", "lo", "hi"))
    if len(m) != len(ref) or diff > 1e-9:
        raise SystemExit(f"gate 2 FAILED: recomputed {pool} baselines differ from g3b_summary_{pool}.csv (max diff {diff:.2e}).")
print("gate 2 passed: baselines reproduce g3b_summary_P1.csv and g3b_summary_P2.csv exactly")

# ---- trained (or rehearsal) weights -> rankings ----
ds = torch.load("data/processed/g6_dataset.pt", weights_only=False)
records, metas = ds["data"]["test"], ds["meta"]["test"]
del ds
if {m["event_id"] for m in metas} != judged_events or len(metas) != len(judged_events):
    raise SystemExit("gate 3 FAILED: dataset test events are not exactly the judged events.")
frames = []
if REHEARSE:
    for h in widths:
        for s in tc["seeds"]:
            frames.append(rankings_from_weights(random_weights(metas, 100 + s), metas, f"attention_h{h}_s{s}"))
else:
    for (h, s), ws in sorted(collect_attention_weights(runs, records).items()):
        frames.append(rankings_from_weights(ws, metas, f"attention_h{h}_s{s}"))
for s in tc["seeds"]:
    frames.append(rankings_from_weights(random_weights(metas, 7000 + s), metas, f"random_unpooled_s{s}"))
new = pd.concat(frames, ignore_index=True)
issues = candidate_set_issues(new[new["system"] == new["system"].iloc[0]], base)
if issues:
    raise SystemExit("gate 3 FAILED: candidate sets differ from the G3b pools:\n  " + "\n  ".join(issues))
print(f"gate 3 passed: {len(metas)} judged test events; candidate sets equal the G3b P1/P2 pools\n")

judged = judged_keys(relevance)
cov = judged_coverage(new[new["system"].isin(["attention_h8_s0", "random_unpooled_s0"])], judged, 3)
pd.set_option("display.width", 230)
print("=== Pooling coverage: share of top-3 picks that the judge actually labelled (baselines are 1.0 by construction) ===")
print(cov.round(3).to_string(index=False))


def role(a, b, col):
    return "primary" if (a, b, col) in PRIMARY else ("secondary" if a == "attention_h8" else "sensitivity")


def paired_table(comb, pool):
    rows = []
    for a in (f"attention_h{w}" for w in widths):
        for b in BASELINES:
            for col in COLS:
                d, lo, hi = paired_diff_events(comb, a, b, col, nb, seed)
                rows.append({"pool": pool, "A": a, "B": b, "metric": col, "diff": d, "lo": lo, "hi": hi, "role": role(a, b, col)})
    return pd.DataFrame(rows)


out = {}
for pool in ("P2", "P1"):
    mm = event_metrics(pd.concat([base, new], ignore_index=True), relevance, pool=pool, k=3)
    is_new = mm["system"].str.startswith(("attention_", "random_unpooled"))
    mm_base, mm_new = mm[~is_new], seed_mean(mm[is_new])
    comb = pd.concat([mm_base, mm_new], ignore_index=True)
    summ = pd.concat([summarize(mm_base, COLS, nb, seed), summarize(mm_new, COLS, nb, seed)], ignore_index=True)
    paired = paired_table(comb, pool)
    spread = seed_spread(mm[is_new], COLS)
    out[pool] = (summ, paired, spread)
    print(f"\n=== Pool {pool}: mean [95% CI] over {mm['event_id'].nunique()} events ===")
    print(summ.assign(v=summ.apply(lambda r: f"{r['mean']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]", axis=1))
          .pivot(index="system", columns="metric", values="v").to_string())
    print(f"\nPaired differences, pool {pool} (attention - baseline), PRIMARY first:")
    for r in paired.sort_values("role", key=lambda s: s.map({"primary": 0, "secondary": 1, "sensitivity": 2})).itertuples():
        if r.A == "attention_h8" and (pool == "P2" or r.role == "primary"):
            print(f"  [{r.role:9s}] {r.A} - {r.B:16s} {r.metric:7s} {r.diff:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]")

# ---- sensitivity: condensed lists (drop never-judged candidates, re-rank) for the two unpooled system families ----
mmc = event_metrics(pd.concat([base, condense(new, judged)], ignore_index=True), relevance, pool="P2", k=3)
isn = mmc["system"].str.startswith(("attention_", "random_unpooled"))
comb_c = pd.concat([mmc[~isn], seed_mean(mmc[isn])], ignore_index=True)
paired_c = paired_table(comb_c, "P2-condensed")
print("\n=== SENSITIVITY (condensed lists: unjudged candidates dropped, then re-ranked), P2, attention_h8 - baseline ===")
for r in paired_c[paired_c["A"] == "attention_h8"].itertuples():
    if r.metric == "ndcg@3":
        print(f"  {r.A} - {r.B:16s} {r.metric:7s} {r.diff:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]")

# ---- descriptive: how much of the top-3 is the target company's own news? ----
osh = own_share_per_event(new, "P2", 3)
osm = seed_mean(osh.assign(n_pos=0))
comp = summarize(osm[["event_id", "system", "own_share"]], ["own_share"], nb, seed)
print("\n=== Own-company share of the top-3 (P2), mean [95% CI] over events ===")
print(comp.assign(v=comp.apply(lambda r: f"{r['mean']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]", axis=1))[["system", "v"]].to_string(index=False))
ref_comp = Path("results/tables/g3b_p2_composition_ci.csv")
if ref_comp.exists():
    print("existing systems (g3b_p2_composition_ci.csv):")
    print(pd.read_csv(ref_comp)[["system", "own_share_mean", "lo", "hi"]].round(3).to_string(index=False))

if REHEARSE:
    print("\nREHEARSAL finished: pipeline works end to end with RANDOM weights (numbers are meaningless). Nothing written.")
else:
    log = RunLogger("g7_attention_retrieval", {"widths": widths, "n_boot": nb, "k": 3}, seed)
    for pool, (summ, paired, spread) in out.items():
        summ.to_csv(f"results/tables/g7_summary_{pool}.csv", index=False)
        paired.to_csv(f"results/tables/g7_paired_{pool}.csv", index=False)
        spread.to_csv(f"results/tables/g7_seed_spread_{pool}.csv", index=False)
        for r in paired.itertuples():
            log.metric(f"paired.{pool}.{r.A}-{r.B}.{r.metric}", r.diff, lo=r.lo, hi=r.hi, role=r.role)
    paired_c.to_csv("results/tables/g7_condensed_paired_P2.csv", index=False)
    cov.to_csv("results/tables/g7_pooling_coverage.csv", index=False)
    comp.to_csv("results/tables/g7_own_share_P2.csv", index=False)
    print("\nWrote results/tables/g7_*.csv")