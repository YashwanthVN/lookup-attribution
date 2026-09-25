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