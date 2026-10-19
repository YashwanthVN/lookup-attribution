"""G9 supplement: sensitivity of the direction-consistency audit to a REVIEWER's re-reading of the labels. The primary result stays the
author's original blind labels (pre-registered). The review file lists rows where a reviewer would label differently, with a reason and
whether the reviewer had already seen the move; scenarios: (1) primary, (2) review rows the reviewer was blind to the move for,
(3) all review rows. NOT an independent second rating (the reviewer saw the author's labels).
Run: uv run python experiments/g8_direction_sensitivity.py [--review results/audit/g8_direction_review.csv]"""
import argparse

import pandas as pd

from lookup.explain.direction import CATEGORIES, classify, risk_flag, summarize_direction

ap = argparse.ArgumentParser()
ap.add_argument("--review", default="results/audit/g8_direction_review.csv")
ap.add_argument("--sheet", default="data/interim/g8_direction_sheet_labeled.csv")
ap.add_argument("--key", default="data/interim/g8_direction_key.csv")
args = ap.parse_args()
sheet = pd.read_csv(args.sheet, encoding="utf-8-sig", dtype=str).fillna("")
sheet["audit_id"] = sheet["audit_id"].astype(int)
key = pd.read_csv(args.key)
rev = pd.read_csv(args.review, dtype={"review_valence": str})
m = sheet.merge(key, on="audit_id")
m["valence"] = m["your_valence"].str.strip().str.lower()
r = rev.set_index("audit_id")


def scenario(name, mask_fn):
    v = m["valence"].copy()
    for aid, row in r.iterrows():
        if mask_fn(row):
            v[m["audit_id"] == aid] = str(row["review_valence"]).strip().lower()
    cat = [classify(x, s) for x, s in zip(v, m["move_sign"])]
    s = summarize_direction(pd.DataFrame({"category": cat}))
    s.update({"scenario": name, "rows_changed": int((v != m["valence"]).sum()), "risk_flag_0.20": risk_flag(s, 0.20)})
    return s


rows = [scenario("primary (author labels)", lambda x: False),
        scenario("review rows, reviewer BLIND to the move", lambda x: x["saw_move"] == "n"),
        scenario("all review rows", lambda x: True)]
out = pd.DataFrame(rows)
pd.set_option("display.width", 220)
cols = ["scenario", "rows_changed"] + [f"{c}_n" for c in CATEGORIES] + ["decisive_n", "conflict_rate_decisive", "conflict_rate_decisive_lo",
                                                                          "conflict_rate_decisive_hi", "risk_flag_0.20"]
print(out[cols].round(3).to_string(index=False))
out.to_csv("results/tables/g9_direction_sensitivity.csv", index=False)
print("\nWrote results/tables/g9_direction_sensitivity.csv (the primary result remains the author's labels)")
