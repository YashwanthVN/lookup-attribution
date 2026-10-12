"""G9: draw the blind human-audit sample: 100 random judged TEST factual sentences (pooled over conditions), shown WITHOUT the condition
and WITHOUT the judge's label, together with the event's full reference pool. You label each 1 (supported) or 0 (not supported).
Run: uv run python experiments/g8_audit_sample.py"""
import json

import pandas as pd
import yaml

from lookup.common.runlog import RunLogger
from lookup.explain.frozen import load_frozen

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
jc, gc = cfg["judge"], cfg["g8"]
load_frozen(gc)
log = RunLogger("g8_audit_sample", {"n": jc["audit_n"]}, cfg["seed"])
judge = pd.read_parquet("data/processed/g8_judge_test.parquet")
ev = pd.read_parquet("data/processed/g8_events.parquet").set_index("event_id")
pool = pd.read_parquet("data/processed/g3b_pool.parquet").drop_duplicates(["event_id", "link_isin", "url"])
pool_text = pool.groupby("event_id")["title"].apply(lambda s: " || ".join(t or "" for t in s))
fact = judge[judge["type"] == "factual_claim"].reset_index(drop=True)
samp = fact.sample(n=min(jc["audit_n"], len(fact)), random_state=cfg["seed"]).reset_index(drop=True)
samp["audit_id"] = range(len(samp))
samp["judge_binary"] = samp["support"].isin(["supported_by_cited", "supported_by_other_pool"]).astype(int)
sheet = pd.DataFrame({"audit_id": samp["audit_id"], "company": samp["company"], "date": [ev.loc[e, "date"] for e in samp["event_id"]],
                      "move_pct": [round(100 * float(ev.loc[e, "ar"]), 1) for e in samp["event_id"]], "sentence": samp["text"],
                      "cited_headlines": [" ; ".join(json.loads(c)) or "none" for c in samp["cite_titles"]],
                      "reference_pool": [pool_text[e] for e in samp["event_id"]], "your_label": ""})
sheet = sheet.sample(frac=1, random_state=cfg["seed"] + 1).reset_index(drop=True)          # re-shuffle: audit_id order != sample order
sheet.to_csv("data/interim/g8_audit_sheet.csv", index=False, encoding="utf-8-sig")
samp[["audit_id", "event_id", "condition", "support", "judge_binary"]].to_csv("data/interim/g8_audit_key.csv", index=False)
log.metric("n_sampled", len(samp))
log.metric("judge_supported_share", float(samp["judge_binary"].mean()))
print(f"Wrote {len(sheet)} rows to data/interim/g8_audit_sheet.csv (condition and judge label hidden; key in g8_audit_key.csv).\n"
      "Label 'your_label' 1 if the sentence's claim -- ALL its specifics -- is stated by at least one headline in reference_pool "
      "(or 'cited_headlines'), else 0. Use ONLY those headlines, no outside knowledge, assume they are accurate.\n"
      "Save as data/interim/g8_audit_sheet_labeled.csv, then run g8_score.py.")