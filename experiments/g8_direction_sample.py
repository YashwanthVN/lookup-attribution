"""G9 supplement: draw the blind DIRECTION-CONSISTENCY audit sample -- random answered TEST explanations of one condition (default
cross_encoder; 40). The sheet shows the explanation and the headlines it cites but NOT the move: you label what the news content implies
for the company (1 favourable, -1 unfavourable, 0 mixed, n no clear valence); the comparison with the actual move is done afterwards by
code (g8_direction_score.py). Run: uv run python experiments/g8_direction_sample.py [--n 40] [--condition cross_encoder]"""
import argparse
import json

import numpy as np
import pandas as pd
import yaml

from lookup.common.runlog import RunLogger
from lookup.explain.judge import items_from_generations

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
gc = cfg["g8"]
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=40)
ap.add_argument("--condition", default="cross_encoder")
args = ap.parse_args()
log = RunLogger("g8_direction_sample", {"n": args.n, "condition": args.condition}, cfg["seed"])

gen = pd.read_parquet("data/processed/g8_gen_test.parquet")
ev = pd.read_parquet("data/processed/g8_events.parquet")
evid = pd.concat([pd.read_parquet("data/processed/g8_evidence.parquet"), pd.read_parquet("data/processed/g8_evidence_attention.parquet")])
pool = pd.read_parquet("data/processed/g3b_pool.parquet")
cand = gen[(gen["condition"] == args.condition) & gen["ok"].astype(bool) & ~gen["abstain"].fillna(True).astype(bool)]
samp = cand.sample(n=min(args.n, len(cand)), random_state=gc["seed"])
items = items_from_generations(samp, evid, pool[pool["event_id"].isin(set(samp["event_id"]))], ev)
by_event = {it["event_id"]: it for it in items}
evi = ev.set_index("event_id")
rows, keys = [], []
for i, eid in enumerate(samp["event_id"]):
    it = by_event[eid]
    expl = " || ".join(f"S{n + 1}: {s['text']}" for n, s in enumerate(it["sentences"]))
    cites = " || ".join(f"S{n + 1}: " + (" ; ".join(s["cite_titles"]) or "none") for n, s in enumerate(it["sentences"]))
    rows.append({"audit_id": i, "company": it["company"], "date": pd.Timestamp(it["date"]).date(), "explanation": expl,
                 "cited_headlines": cites, "your_valence": "", "knew_move": ""})
    keys.append({"audit_id": i, "event_id": eid, "condition": args.condition, "move_sign": int(np.sign(evi.loc[eid, "ar"])),
                 "ar_pct": round(100 * float(evi.loc[eid, "ar"]), 2)})
sheet = pd.DataFrame(rows).sample(frac=1, random_state=gc["seed"] + 1).reset_index(drop=True)
sheet.to_csv("data/interim/g8_direction_sheet.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(keys).to_csv("data/interim/g8_direction_key.csv", index=False)
log.metric("n_sampled", len(sheet))
log.metric("share_positive_moves", float(np.mean([k["move_sign"] > 0 for k in keys])))
print(f"Wrote {len(sheet)} explanations to data/interim/g8_direction_sheet.csv (the move is NOT shown; key in g8_direction_key.csv).\n"
      "For each row fill 'your_valence' with the direction the NEWS CONTENT implies for the company:\n"
      "   1  = favourable (results beat/growth, wins, upgrades, regulatory relief ...)\n"
      "  -1  = unfavourable (misses, probes, downgrades, losses, penalties ...)\n"
      "   0  = mixed (both favourable and unfavourable content)\n"
      "   n  = no clear valence (scheduled events, neutral announcements, generic notes)\n"
      "Ignore any wording about the share price itself; judge what the underlying news implies for the company. Do NOT look up the actual\n"
      "move. If you happen to remember it, put 'y' in 'knew_move'. Save as data/interim/g8_direction_sheet_labeled.csv, then run g8_direction_score.py.")