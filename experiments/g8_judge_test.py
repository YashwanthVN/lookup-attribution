"""G9 phase 2 (TEST): judge every answered test explanation against its event's FULL candidate pool, blind to the condition, with the
frozen judge prompt and model. Abstentions need no judging. RESUMABLE (state saved after every batch); failed items are excluded
downstream and may be retried ONCE with --retry-failed. Run: uv run python experiments/g8_judge_test.py [--retry-failed]"""
import argparse
import json
import os
import subprocess

import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv
from google import genai

from lookup.common.runlog import RunLogger
from lookup.explain.frozen import load_frozen
from lookup.explain.judge import items_from_generations, judge_explanations, judge_hash

load_dotenv()
cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
gc, jc = cfg["g8"], cfg["judge"]
ap = argparse.ArgumentParser()
ap.add_argument("--retry-failed", action="store_true")
ap.add_argument("--max-calls", type=int, default=None, help="stop after this many API requests (stay under the daily quota)")
args = ap.parse_args()
load_frozen(gc)
dirty = subprocess.run(["git", "status", "--porcelain", "--", "src/lookup/explain", "experiments/g8_judge_test.py"],
                       capture_output=True, text=True, encoding="utf-8").stdout.strip()
if dirty:
    raise SystemExit("gate FAILED: uncommitted changes in the judging code:\n" + dirty)
log = RunLogger("g8_judge_test", {**gc, "judge_hash": judge_hash()}, cfg["seed"])
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

gen = pd.read_parquet("data/processed/g8_gen_test.parquet")
ev = pd.read_parquet("data/processed/g8_events.parquet")
evid = pd.concat([pd.read_parquet("data/processed/g8_evidence.parquet"), pd.read_parquet("data/processed/g8_evidence_attention.parquet")])
pool = pd.read_parquet("data/processed/g3b_pool.parquet")
pool = pool[pool["event_id"].isin(set(gen["event_id"]))]
items = items_from_generations(gen, evid, pool, ev)

sent_path, stat_path = "data/processed/g8_judge_test.parquet", "data/processed/g8_judge_test_status.parquet"
sent = pd.read_parquet(sent_path) if os.path.exists(sent_path) else pd.DataFrame()
stat = pd.read_parquet(stat_path) if os.path.exists(stat_path) else pd.DataFrame(columns=["event_id", "condition", "ok", "rounds", "error"])
state = {(r.event_id, r.condition): (bool(r.ok), int(r.rounds)) for r in stat.itertuples()}
todo = []
for it in items:
    ok, rounds = state.get((it["event_id"], it["condition"]), (None, 0))
    if ok is None or (args.retry_failed and not ok and rounds < 2):
        todo.append((it, rounds + 1))
order = np.random.default_rng(gc["seed"]).permutation(len(todo))                  # mixes conditions/events inside each batch
todo = [todo[i] for i in order]
B = gc["judge_batch"]
print(f"{len(todo)} answered explanations to judge with {gc['judge_model']} (judge hash {judge_hash()}) in {-(-len(todo) // B)} batches; "
      f"{len(stat)} already on disk")
rows, srows = sent.to_dict("records") if len(sent) else [], stat.to_dict("records")
stopped = None
for b in range(0, len(todo), B):
    if args.max_calls is not None and b // B >= args.max_calls:
        stopped = f"--max-calls {args.max_calls} reached"
        break
    batch = todo[b:b + B]
    res = judge_explanations(client, gc["judge_model"], [t[0] for t in batch], retries=jc["retries"], sleep_s=jc["sleep_s"],
                             rate_limit_base_s=jc["rate_limit_base_s"], min_interval_s=jc["min_interval_s"])
    if any(r["rate_limited"] for r in res):
        stopped = "API quota exhausted (HTTP 429); this batch was NOT recorded as failed"
        break
    for (it, rounds), r in zip(batch, res):
        srows = [x for x in srows if not (x["event_id"] == it["event_id"] and x["condition"] == it["condition"])]
        srows.append({"event_id": it["event_id"], "condition": it["condition"], "ok": bool(r["ok"]), "rounds": rounds,
                      "error": None if r["ok"] else str(r["error"])[:300]})
        if not r["ok"]:
            log.log("judge_failed", event_id=it["event_id"], condition=it["condition"], error=str(r["error"])[:200])
            continue
        rows = [x for x in rows if not (x["event_id"] == it["event_id"] and x["condition"] == it["condition"])]
        for s, j in zip(it["sentences"], r["sentences"]):
            rows.append({"event_id": it["event_id"], "condition": it["condition"], "company": it["company"], "sentence": j["sentence"],
                         "text": s["text"], "cites": json.dumps(s["cites"]), "cite_titles": json.dumps(s["cite_titles"]), "type": j["type"],
                         "support": j["support"], "reason": j["reason"], "judge_hash": judge_hash()})
    pd.DataFrame(rows).to_parquet(sent_path, index=False)
    pd.DataFrame(srows).to_parquet(stat_path, index=False)
    print(f"  {min(b + B, len(todo))}/{len(todo)} saved")
if stopped:
    print(f"\nSTOPPED EARLY: {stopped}. Progress is saved; run the same command again after the quota resets (midnight Pacific time).")
df, st = pd.DataFrame(rows), pd.DataFrame(srows)
print(f"\nexplanations judged ok: {int(st['ok'].sum())}/{len(st)}; failed: {int((~st['ok']).sum())}; sentences labelled: {len(df)}")
if len(df):
    print(df[df["type"] == "factual_claim"].groupby("condition")["support"].value_counts().unstack(fill_value=0).to_string())