"""G3b: score the human audit against the judge (agreement/kappa), then compute retrieval metrics for BOTH
P1 (own candidates) and P2 (own + same-industry-neighbor distractors) using the judge's TEST labels.
Refuses to report ANY metrics if kappa < 0.6 (pre-registered gate) -- the gate covers both pools, since
both are scored from the same judged labels. Run: uv run python experiments/g3b_score.py"""
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import cohen_kappa_score

from lookup.common.runlog import RunLogger
from lookup.eval.judged_retrieval import event_metrics, paired_diff_events, summarize

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
jc = cfg["judge"]
log = RunLogger("g3b_score", {"kappa_gate": jc["kappa_gate"]}, cfg["seed"])

audit = pd.read_csv("data/interim/g3b_human_audit_sheet_labeled.csv", encoding="utf-8-sig", dtype=str).fillna("")
key = pd.read_csv("data/interim/g3b_human_audit_key.csv")
audit["pair_id"] = audit["pair_id"].astype(int)
audit["your_label"] = audit["your_label"].str.strip()
m = audit.merge(key, on="pair_id")
m = m[m["your_label"].isin(["0", "1"])].copy()
m["your_label"] = m["your_label"].astype(int)
agree = float((m["your_label"] == m["judge_label"]).mean())
kappa = float(cohen_kappa_score(m["your_label"], m["judge_label"])) if len(m) >= 20 else float("nan")
print(f"Human-vs-judge agreement: n={len(m)}  raw agreement={agree:.3f}  Cohen kappa={kappa:.3f}")
log.metric("agreement", agree, n=len(m))
log.metric("kappa", kappa, n=len(m))
if np.isnan(kappa) or kappa < jc["kappa_gate"]:
    raise SystemExit(f"GATE FAILED: kappa {kappa:.3f} < {jc['kappa_gate']}. Per pre-registration, judge labels "
                     f"are NOT used for reported metrics. Revise the prompt (dev phase only, new Deviation) "
                     f"and re-judge, or report agreement/kappa as the result.")
print("Gate passed: proceeding to compute retrieval metrics from judge labels.\n")

jr = pd.read_parquet("data/processed/g3b_judge_test_results.parquet")
jr = jr[jr["ok"]]
relevance = {(r.event_id, r.link_isin, r.url): int(r.relevant) for r in jr.itertuples()}
rankings = pd.read_parquet("data/processed/g3b_rankings.parquet")
rankings = rankings[rankings["split"] == "test"]
judged_events = set(jr["event_id"])
rankings = rankings[rankings["event_id"].isin(judged_events)]

pairs = [("cross_encoder", "bm25"), ("cross_encoder", "recency"), ("bm25", "recency"), ("dense", "bm25")]
cols = ["ndcg@3", "mrr", "hit@1"]
for pool in ("P1", "P2"):
    mm = event_metrics(rankings, relevance, pool=pool, k=jc["pool_depth"])
    summ = summarize(mm, cols, cfg["peers"]["n_boot"], cfg["seed"])
    summ.to_csv(f"results/tables/g3b_summary_{pool}.csv", index=False)
    mm.to_csv(f"results/tables/g3b_event_metrics_{pool}.csv", index=False)
    print(f"=== Pool {pool}: events scored = {mm['event_id'].nunique()} (of {len(judged_events)} judged) ===")
    print(summ.assign(v=summ.apply(lambda r: f"{r['mean']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]", axis=1))
         .pivot(index="system", columns="metric", values="v").to_string())

    prow = []
    print(f"\nPaired differences, pool {pool} (A - B), bootstrap over events, 95% CI")
    for a, b in pairs:
        for col in cols:
            mean, lo, hi = paired_diff_events(mm, a, b, col, cfg["peers"]["n_boot"], cfg["seed"])
            prow.append({"A": a, "B": b, "metric": col, "diff": mean, "lo": lo, "hi": hi})
            log.metric(f"paired.{pool}.{a}-{b}.{col}", mean, lo=lo, hi=hi)
            print(f"  {a} - {b}  {col:8s} {mean:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    pd.DataFrame(prow).to_csv(f"results/tables/g3b_paired_{pool}.csv", index=False)
    print()