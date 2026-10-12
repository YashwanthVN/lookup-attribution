"""G9 scoring (TEST): human-audit gate first, then the pre-registered metrics. Refuses to report anything if Cohen's kappa between your
blind labels and the judge is below the gate. Co-primary metrics: mean unsupported-or-contradicted factual sentences per event and mean
supported factual sentences per event (abstentions count 0). PRIMARY contrast: cross_encoder minus ungrounded_forced; the rest secondary.
Paired bootstrap over events (existing machinery, 2000 resamples, seed 42). Failed generations/judgments are excluded and counted.
Run: uv run python experiments/g8_score.py"""
import numpy as np
import pandas as pd
import yaml

from lookup.common.runlog import RunLogger
from lookup.explain.frozen import CONDITIONS, load_frozen
from lookup.explain.score import METRICS, abstention_by_relevance, audit_report, event_frame, paired_contrast, summarize_metrics

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
gc, jc, nb, seed = cfg["g8"], cfg["judge"], cfg["peers"]["n_boot"], cfg["seed"]
load_frozen(gc)
log = RunLogger("g8_score", {"kappa_gate": jc["kappa_gate"], "n_boot": nb}, seed)

# ---------------- gate: human audit vs judge ----------------
sheet = pd.read_csv("data/interim/g8_audit_sheet_labeled.csv", encoding="utf-8-sig", dtype=str).fillna("")
key = pd.read_csv("data/interim/g8_audit_key.csv")
sheet["audit_id"] = sheet["audit_id"].astype(int)
m = sheet.merge(key, on="audit_id")
if not m["your_label"].str.strip().isin(["0", "1"]).all():
    raise SystemExit(f"{int((~m['your_label'].str.strip().isin(['0', '1'])).sum())} audit rows are unlabeled or not 0/1; label all {len(m)} first.")
rep = audit_report(m["your_label"].str.strip().astype(int), m["judge_binary"])
pd.DataFrame([rep]).to_csv("results/tables/g9_audit.csv", index=False)
print(f"Human-vs-judge audit: n={rep['n']}  agreement={rep['agreement']:.3f}  Cohen kappa={rep['kappa']:.3f}")
print(f"  when the judge says SUPPORTED   (n={rep['judge_supported_n']}): human agrees {rep['human_agrees_when_judge_supported']:.3f}")
print(f"  when the judge says UNSUPPORTED (n={rep['judge_unsupported_n']}): human agrees {rep['human_agrees_when_judge_unsupported']:.3f}")
for k in ("agreement", "kappa", "human_agrees_when_judge_supported", "human_agrees_when_judge_unsupported"):
    log.metric(f"audit.{k}", float(rep[k]), n=int(rep["n"]))
if np.isnan(rep["kappa"]) or rep["kappa"] < jc["kappa_gate"]:
    raise SystemExit(f"GATE FAILED: kappa {rep['kappa']:.3f} < {jc['kappa_gate']}. Per the pre-registration the judge labels are NOT used for "
                     f"reported metrics. Revise the judge prompt on DEV only (logged Deviation), re-judge, re-audit -- or report agreement as the result.")
print("Gate passed: proceeding to the pre-registered metrics.\n")

# ---------------- metrics ----------------
gen = pd.read_parquet("data/processed/g8_gen_test.parquet")
judge = pd.read_parquet("data/processed/g8_judge_test.parquet")
evid = pd.concat([pd.read_parquet("data/processed/g8_evidence.parquet"), pd.read_parquet("data/processed/g8_evidence_attention.parquet")])
evid = evid[evid["split"] == "test"]
jr = pd.read_parquet("data/processed/g3b_judge_test_results.parquet")
jr = jr[jr["ok"]]
relevance = {(r.event_id, r.link_isin, r.url): int(r.relevant) for r in jr.itertuples()}
rel_cite = {(r.event_id, r.condition, int(r.rank)): relevance.get((r.event_id, r.link_isin, r.url), 0) for r in evid.itertuples()}

frame = event_frame(gen, judge, rel_cite)
expected = gen["event_id"].nunique()
counts = frame.groupby("condition").agg(events=("event_id", "nunique"), failed_generation=("failed", "sum"), abstained=("abstain", "sum"),
                                        judge_failed=("supported", lambda s: 0)).reset_index()
ans = gen[gen["ok"].astype(bool) & ~gen["abstain"].fillna(True).astype(bool)].groupby("condition").size().rename("answered")
judged = judge.groupby("condition")[["event_id"]].nunique().rename(columns={"event_id": "judged"})
counts = counts.drop(columns="judge_failed").merge(ans, on="condition", how="left").merge(judged, on="condition", how="left").fillna(0)
counts["judge_failed"] = counts["answered"] - counts["judged"]
pd.set_option("display.width", 220)
print(f"=== Counts ({expected} test events per condition) ===")
print(counts.to_string(index=False))

summ = summarize_metrics(frame, METRICS, nb, seed)
piv = summ.assign(v=summ.apply(lambda r: f"{r['mean']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]", axis=1)).pivot(index="condition", columns="metric", values="v")
print("\n=== Mean over events [95% bootstrap CI] ===")
print(piv.reindex([c for c in CONDITIONS if c in piv.index])[[m for m in METRICS if m in piv.columns]].to_string())

rows = []
for b in ["ungrounded_forced", "ungrounded", "bm25", "random", "attention"]:
    for col in ["unsupported_or_contradicted", "supported", "relevant_supported", "abstain"]:
        r = paired_contrast(frame, "cross_encoder", b, col, nb, seed)
        if r is None:
            continue
        d, lo, hi, n = r
        role = "primary" if b == "ungrounded_forced" and col in ("unsupported_or_contradicted", "supported") else "secondary"
        rows.append({"A": "cross_encoder", "B": b, "metric": col, "diff": d, "lo": lo, "hi": hi, "n_events": n, "role": role})
        log.metric(f"paired.cross_encoder-{b}.{col}", d, lo=lo, hi=hi, role=role, n=n)
paired = pd.DataFrame(rows)
print("\n=== Paired contrasts (cross_encoder - B), PRIMARY first ===")
for r in paired.sort_values("role", key=lambda s: s.map({"primary": 0, "secondary": 1})).itertuples():
    print(f"  [{r.role:9s}] cross_encoder - {r.B:17s} {r.metric:28s} {r.diff:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]  (n={r.n_events})")

grounded = evid[evid["condition"].isin(["random", "bm25", "cross_encoder", "attention"])]
abst = abstention_by_relevance(gen, grounded, relevance)
print("\n=== Abstention vs whether the evidence shown contained a G3b-relevant item ===")
print(abst.round(3).to_string(index=False))

frame.to_csv("results/tables/g9_event_metrics.csv", index=False)
summ.to_csv("results/tables/g9_summary.csv", index=False)
paired.to_csv("results/tables/g9_paired.csv", index=False)
abst.to_csv("results/tables/g9_abstention_by_relevance.csv", index=False)
counts.to_csv("results/tables/g9_counts.csv", index=False)
print("\nWrote results/tables/g9_*.csv")