"""G3b: sample 100 random TEST pairs, blind to the judge's label, for you to label by hand.
Run: uv run python experiments/g3b_human_audit.py"""
import pandas as pd
import yaml

from lookup.common.runlog import RunLogger

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
jc = cfg["judge"]
log = RunLogger("g3b_human_audit", {"n": jc["audit_n"]}, cfg["seed"])
df = pd.read_parquet("data/processed/g3b_judge_test_results.parquet")
df = df[df["ok"]].sample(n=min(jc["audit_n"], df["ok"].sum()), random_state=cfg["seed"]).reset_index(drop=True)

sheet = df[["pair_id", "target_company", "title", "domain", "hours_before_open"]].copy()
sheet["your_label"] = ""
sheet = sheet.sample(frac=1, random_state=cfg["seed"] + 1).reset_index(drop=True)   # re-shuffle: pair_id order != judge order
sheet.to_csv("data/interim/g3b_human_audit_sheet.csv", index=False, encoding="utf-8-sig")
df[["pair_id", "relevant"]].rename(columns={"relevant": "judge_label"}).to_csv(
    "data/interim/g3b_human_audit_key.csv", index=False)
log.metric("n_sampled", len(df))
print(f"Wrote {len(sheet)} rows to data/interim/g3b_human_audit_sheet.csv (judge label hidden). "
      "Label 'your_label' as 1 or 0 using the SAME rule the judge was given (relevant to explaining the move), "
      "save as g3b_human_audit_sheet_labeled.csv, then run g3b_score.py.")