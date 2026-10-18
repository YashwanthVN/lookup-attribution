"""G9 supplement: score the direction-consistency audit. Compares each blind valence label with the sign of the abnormal return.
Descriptive (n is small): shares with Wilson 95% CIs, the conflict rate among decisive explanations, and the pre-registered product-risk
flag. Prints every conflicting and mixed case for error analysis. Run: uv run python experiments/g8_direction_score.py"""
import pandas as pd
import yaml

from lookup.common.runlog import RunLogger
from lookup.explain.direction import CATEGORIES, VALENCES, classify, risk_flag, summarize_direction

RISK_THRESHOLD = 0.20            # pre-registered in PROTOCOL.md: flag if the Wilson UPPER bound of the decisive conflict rate exceeds this
cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
log = RunLogger("g8_direction_score", {"risk_threshold": RISK_THRESHOLD}, cfg["seed"])
sheet = pd.read_csv("data/interim/g8_direction_sheet_labeled.csv", encoding="utf-8-sig", dtype=str).fillna("")
key = pd.read_csv("data/interim/g8_direction_key.csv")
sheet["audit_id"] = sheet["audit_id"].astype(int)
m = sheet.merge(key, on="audit_id")
lab = m["your_valence"].str.strip().str.lower()
bad = ~lab.isin(VALENCES)
if bad.any():
    raise SystemExit(f"{int(bad.sum())} rows have a missing/invalid 'your_valence' (allowed: 1, -1, 0, n): audit_ids {m.loc[bad, 'audit_id'].tolist()}")
m["category"] = [classify(v, s) for v, s in zip(lab, m["move_sign"])]
s = summarize_direction(m)
print(f"Direction consistency of {m['condition'].iloc[0]} explanations (n={s['n']}; labels given blind to the move)")
for c in CATEGORIES:
    print(f"  {c:12s} {s[f'{c}_n']:3d}  {s[f'{c}_share']:.3f} [{s[f'{c}_lo']:.3f}, {s[f'{c}_hi']:.3f}]")
print(f"  decisive (consistent + conflicting): {s['decisive_n']};  conflict rate among decisive: "
      f"{s['conflict_rate_decisive']:.3f} [{s['conflict_rate_decisive_lo']:.3f}, {s['conflict_rate_decisive_hi']:.3f}]")
flag = risk_flag(s, RISK_THRESHOLD)
print(f"  PRODUCT-RISK FLAG (upper bound > {RISK_THRESHOLD}): {'RAISED -- direction consistency is an open risk' if flag else 'not raised at this sample size'}")
if (m["knew_move"].str.strip().str.lower() == "y").any():
    k = m[m["knew_move"].str.strip().str.lower() != "y"]
    print(f"  sensitivity: excluding {int((m['knew_move'].str.strip().str.lower() == 'y').sum())} rows where the labeller remembered the move -> "
          f"{summarize_direction(k)['conflicting_n']} conflicting of {len(k)}")
for k_, v_ in s.items():
    if isinstance(v_, (int, float)) and v_ == v_:
        log.metric(f"direction.{k_}", float(v_))
cases = m[m["category"].isin(["conflicting", "mixed"])]
print(f"\n=== {len(cases)} conflicting/mixed explanations for error analysis ===")
for r in cases.itertuples():
    print(f"\n[{r.category}] {r.company} {r.date}  move {r.ar_pct:+.1f}%  (your valence {r.your_valence})\n  {r.explanation}\n  cites: {r.cited_headlines}")
pd.DataFrame([s]).to_csv("results/tables/g9_direction.csv", index=False)
m[["audit_id", "event_id", "condition", "move_sign", "ar_pct", "your_valence", "category", "knew_move"]].to_csv("results/tables/g9_direction_cases.csv", index=False)
print("\nWrote results/tables/g9_direction.csv and g9_direction_cases.csv")