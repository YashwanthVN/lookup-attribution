"""Compiles the current headline numbers from all completed goals into ONE durable, git-tracked reference
for paper-writing: results/paper/paper_numbers.md (human-readable) and results/paper/paper_numbers.json
(machine-readable). Safe to re-run at any milestone -- it OVERWRITES both files; git history is the record
of what changed and when (same pattern as data/splits.json / data/judge_prompt.json). Only reads existing
results/tables/*.csv -- never recomputes or hand-types a number.
Run: uv run python experiments/paper_snapshot.py"""
import json
import subprocess
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
OUT = Path("results/paper")
(OUT / "figures").mkdir(parents=True, exist_ok=True)


def git_sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def read_csv(path):
    p = Path(path)
    return pd.read_csv(p) if p.exists() else None


def _fmt(v):
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines)


sections = {}

ev_path = Path("data/processed/events.csv")
if ev_path.exists():
    ev = pd.read_csv(ev_path, parse_dates=["date"])
    gaps = read_csv("data/interim/news_gap_days.csv")
    excl = set()
    if gaps is not None:
        gaps["date"] = pd.to_datetime(gaps["date"])
        excl |= set(gaps.loc[gaps["gap"], "date"])
    per_day = ev.groupby("date").size()
    excl |= set(per_day.index[per_day >= 30])
    sections["G2_events"] = (
        ev.groupby("split").size().rename("events").to_frame()
          .join(ev[~ev["date"].isin(excl)].groupby("split").size().rename("eligible_events"))
          .reset_index()
    )

g3a = read_csv("results/tables/g3a_summary.csv")
if g3a is not None:
    sections["G3a_peer_id_baselines_test"] = g3a[(g3a["subset"] == "test") &
        g3a["metric"].isin(["hit@10", "ndcg@10", "mrr", "rprec"])]

g4 = read_csv("results/tables/g4_graph_stats.csv")
if g4 is not None:
    sections["G4_graph_stats"] = g4

g5 = read_csv("results/tables/g5_summary.csv")
if g5 is not None:
    sections["G5_structural_test"] = g5[(g5["subset"] == "test") &
        g5["metric"].isin(["hit@10", "ndcg@10", "mrr", "rprec"])]
g5p = read_csv("results/tables/g5_paired.csv")
if g5p is not None:
    sections["G5_paired_diffs"] = g5p

g3b0 = read_csv("results/tables/g3b0_audit_v2.csv")
if g3b0 is not None:
    sections["G3b0_linking_audit_v2"] = g3b0

sat = read_csv("results/tables/g3b_pool_saturation.csv")
if sat is not None:
    sections["G3b_pool_saturation_by_n_own"] = sat
sat_dist = read_csv("results/tables/g3b_pool_saturation_dist.csv")
if sat_dist is not None:
    sections["G3b_pool_saturation_dist"] = sat_dist

for pool in ("P1", "P2"):
    g3b = read_csv(f"results/tables/g3b_summary_{pool}.csv")
    if g3b is not None:
        sections[f"G3b_retrieval_test_{pool}"] = g3b
    g3bp = read_csv(f"results/tables/g3b_paired_{pool}.csv")
    if g3bp is not None:
        sections[f"G3b_paired_diffs_{pool}"] = g3bp

p2_comp = read_csv("results/tables/g3b_p2_composition.csv")
if p2_comp is not None:
    sections["G3b_p2_top3_composition"] = p2_comp
    
p2_comp_ci = read_csv("results/tables/g3b_p2_composition_ci.csv")
if p2_comp_ci is not None:
    sections["G3b_p2_top3_composition_ci"] = p2_comp_ci

g6_pool = read_csv("results/tables/g6_pool_summary.csv")
if g6_pool is not None:
    sections["G6_pool_summary"] = g6_pool

g6_qtr = read_csv("results/tables/g6_events_by_quarter.csv")
if g6_qtr is not None:
    sections["G6_events_by_quarter"] = g6_qtr

g6_ds = read_csv("results/tables/g6_dataset_summary.csv")
if g6_ds is not None:
    sections["G6_dataset_summary"] = g6_ds

g6_train_sum = read_csv("results/tables/g6_train_summary.csv")
if g6_train_sum is not None:
    sections["G6_train_summary_dev"] = g6_train_sum

g6_test = read_csv("results/tables/g6_test_results.csv")
if g6_test is not None:
    sections["G6_test_results"] = g6_test

g6_contrasts = read_csv("results/tables/g6_test_contrasts.csv")
if g6_contrasts is not None:
    sections["G6_test_contrasts"] = g6_contrasts
    
for pool in ("P1", "P2"):
    g7_s = read_csv(f"results/tables/g7_summary_{pool}.csv")
    if g7_s is not None:
        sections[f"G7_retrieval_test_{pool}"] = g7_s
    g7_p = read_csv(f"results/tables/g7_paired_{pool}.csv")
    if g7_p is not None:
        sections[f"G7_paired_diffs_{pool}"] = g7_p

g7_cond = read_csv("results/tables/g7_condensed_paired_P2.csv")
if g7_cond is not None:
    sections["G7_condensed_paired_P2"] = g7_cond

g7_cov = read_csv("results/tables/g7_pooling_coverage.csv")
if g7_cov is not None:
    sections["G7_pooling_coverage"] = g7_cov

g7_own = read_csv("results/tables/g7_own_share_P2.csv")
if g7_own is not None:
    sections["G7_own_share_P2"] = g7_own
    
g10_fid_sum = read_csv("results/tables/g10_fidelity_summary.csv")
if g10_fid_sum is not None:
    sections["G10_fidelity_summary"] = g10_fid_sum

g10_fid_con = read_csv("results/tables/g10_fidelity_contrasts.csv")
if g10_fid_con is not None:
    sections["G10_fidelity_contrasts"] = g10_fid_con

g10_agree = read_csv("results/tables/g10_rank_agreement.csv")
if g10_agree is not None:
    sections["G10_rank_agreement"] = g10_agree

g10_auc = read_csv("results/tables/g10_alignment_auc.csv")
if g10_auc is not None:
    sections["G10_alignment_auc"] = g10_auc

g10_auc_con = read_csv("results/tables/g10_alignment_contrasts.csv")
if g10_auc_con is not None:
    sections["G10_alignment_contrasts"] = g10_auc_con

for name in ("audit", "summary", "paired", "abstention_by_relevance", "counts"):
    t = read_csv(f"results/tables/g9_{name}.csv")
    if t is not None:
        sections[f"G9_{name}"] = t

for name in ("direction", "direction_cases", "direction_sensitivity"):
    t = read_csv(f"results/tables/g9_{name}.csv")
    if t is not None:
        sections[f"G9_{name}"] = t

meta = {"generated": date.today().isoformat(), "git_sha": git_sha(), "seed": cfg["seed"]}
payload = {"meta": meta, "sections": {k: v.to_dict(orient="records") for k, v in sections.items()}}
(OUT / "paper_numbers.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

md = [f"# Paper reference numbers\n\nGenerated {meta['generated']} from commit `{meta['git_sha'][:12]}` "
     f"(seed {meta['seed']}). Regenerate with `experiments/paper_snapshot.py`; do not hand-edit.\n"]
for name, df in sections.items():
    md.append(f"## {name}\n\n{df_to_md(df)}\n")
(OUT / "paper_numbers.md").write_text("\n".join(md), encoding="utf-8")

for fig in Path("results/figures").glob("*.png"):
    (OUT / "figures" / fig.name).write_bytes(fig.read_bytes())

print(f"Wrote {len(sections)} section(s) to {OUT}/paper_numbers.md and .json")
print("Sections found:", list(sections.keys()))