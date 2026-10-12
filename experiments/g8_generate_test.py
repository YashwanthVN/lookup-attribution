"""G8 phase 2 (TEST): generate explanations for ALL 130 judged test events under the six frozen conditions. Refuses to run unless the
frozen settings match data/g8_prompts.json and the generation code is committed. RESUMABLE: results are saved every 10 calls and a
re-run skips finished (event, condition) pairs. Failed pairs are excluded downstream and may be retried ONCE with --retry-failed.
Run: uv run python experiments/g8_generate_test.py [--retry-failed]"""
import argparse
import json
import os
import subprocess

import pandas as pd
import yaml
from dotenv import load_dotenv
from google import genai

from lookup.common.runlog import RunLogger
from lookup.explain.frozen import CONDITIONS, load_frozen
from lookup.explain.generate import generate_explanation
from lookup.explain.prompt import build_prompt, prompt_hash

load_dotenv()
cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
gc, jc = cfg["g8"], cfg["judge"]
ap = argparse.ArgumentParser()
ap.add_argument("--retry-failed", action="store_true")
ap.add_argument("--max-calls", type=int, default=None, help="stop after this many API calls (stay under the daily quota)")
args = ap.parse_args()
load_frozen(gc)
dirty = subprocess.run(["git", "status", "--porcelain", "--", "src/lookup/explain", "experiments/g8_generate_test.py"],
                       capture_output=True, text=True, encoding="utf-8").stdout.strip()
if dirty:
    raise SystemExit("gate FAILED: uncommitted changes in the generation code:\n" + dirty)
log = RunLogger("g8_generate_test", {**gc, "prompt_hash": prompt_hash()}, cfg["seed"])
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

ev = pd.read_parquet("data/processed/g8_events.parquet")
ev = ev[ev["split"] == "test"].sort_values("date")
evid = pd.concat([pd.read_parquet("data/processed/g8_evidence.parquet"), pd.read_parquet("data/processed/g8_evidence_attention.parquet")])
evid = evid[evid["split"] == "test"]
if len(ev) != 130 or set(evid["condition"]) != set(CONDITIONS) - {"ungrounded", "ungrounded_forced"}:
    raise SystemExit(f"gate FAILED: expected 130 test events and evidence for random/bm25/cross_encoder/attention; got {len(ev)} / {sorted(set(evid['condition']))}")

out = "data/processed/g8_gen_test.parquet"
done = pd.read_parquet(out) if os.path.exists(out) else pd.DataFrame(columns=["event_id", "condition", "ok", "rounds"])
state = {(r.event_id, r.condition): (bool(r.ok), int(r.rounds)) for r in done.itertuples()}
rows = done.to_dict("records")
todo = []
for e in ev.itertuples():
    for cond in CONDITIONS:
        ok, rounds = state.get((e.event_id, cond), (None, 0))
        if ok is None or (args.retry_failed and not ok and rounds < 2):
            todo.append((e, cond, rounds + 1))
print(f"{len(todo)} (event, condition) generations to run with {gc['gen_model']} (prompt hash {prompt_hash()}); {len(done)} already on disk")
stopped = None
for n, (e, cond, rounds) in enumerate(todo, 1):
    if args.max_calls is not None and n > args.max_calls:
        stopped = f"--max-calls {args.max_calls} reached"
        break
    ungrounded = cond.startswith("ungrounded")
    ev_list = None if ungrounded else evid[(evid["event_id"] == e.event_id) & (evid["condition"] == cond)].sort_values("rank").to_dict("records")
    prompt = build_prompt(e.company, e.date, e.ar, ev_list, forced=(cond == "ungrounded_forced"))
    r = generate_explanation(client, gc["gen_model"], prompt, 0 if ev_list is None else len(ev_list), retries=jc["retries"], sleep_s=jc["sleep_s"],
                             rate_limit_base_s=jc["rate_limit_base_s"], min_interval_s=jc["min_interval_s"], forced=(cond == "ungrounded_forced"))
    if not r["ok"] and r["rate_limited"]:
        stopped = "API quota exhausted (HTTP 429); this pair was NOT recorded as a failure"
        break
    rows = [x for x in rows if not (x["event_id"] == e.event_id and x["condition"] == cond)]
    rows.append({"event_id": e.event_id, "condition": cond, "company": e.company, "date": e.date, "ar": e.ar,
                 "n_evidence": 0 if ev_list is None else len(ev_list), "ok": bool(r["ok"]), "abstain": r["abstain"],
                 "explanation": json.dumps(r["sentences"]), "raw": r["raw"], "attempts": int(r["attempts"]), "error": r["error"],
                 "rounds": rounds, "prompt_hash": prompt_hash()})
    log.log("generated", event_id=e.event_id, condition=cond, ok=bool(r["ok"]), abstain=r["abstain"], rounds=rounds)
    pd.DataFrame(rows).to_parquet(out, index=False)                    # save after EVERY call: a paid-for call is never lost
    if n % 10 == 0:
        print(f"  {n}/{len(todo)} saved")
if stopped:
    print(f"\nSTOPPED EARLY: {stopped}. Progress is saved; run the same command again after the daily quota resets (midnight Pacific time).")
df = pd.DataFrame(rows)
df.to_parquet(out, index=False)
summ = df.groupby("condition").agg(n=("ok", "size"), ok=("ok", "sum"), abstain_rate=("abstain", lambda s: float(pd.Series(s).dropna().astype(float).mean())))
print("\n", summ.to_string())
print(f"failed pairs: {int((~df['ok'].astype(bool)).sum())} (excluded downstream; run again with --retry-failed to retry them once)")