"""G8 phase 1 (DEV only): develop the generator prompt by READING real outputs. Generates explanations for a seeded sample of DEV
events under five conditions (ungrounded, ungrounded_forced, random, bm25, cross_encoder) and prints them with the evidence each
grounded condition was given. Touches no test event. Review the printed samples, then run g8_judge_dev.py.
Run: uv run python experiments/g8_generate_dev.py [--n 15]"""
import argparse
import json
import os

import pandas as pd
import yaml
from dotenv import load_dotenv
from google import genai

from lookup.common.runlog import RunLogger
from lookup.explain.generate import generate_explanation
from lookup.explain.prompt import PROMPT_VERSION, build_prompt, prompt_hash

load_dotenv()
cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
gc, jc = cfg["g8"], cfg["judge"]
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=gc["dev_events"])
args = ap.parse_args()
log = RunLogger("g8_generate_dev", {**gc, "n": args.n, "prompt_hash": prompt_hash()}, cfg["seed"])
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

ev = pd.read_parquet("data/processed/g8_events.parquet")
evid = pd.read_parquet("data/processed/g8_evidence.parquet")
dev = ev[ev["split"] == "dev"].sample(n=min(args.n, int((ev["split"] == "dev").sum())), random_state=gc["seed"]).sort_values("date")
conds = ["ungrounded", "ungrounded_forced", "random", "bm25", "cross_encoder"]
print(f"Generating for {len(dev)} DEV events x {len(conds)} conditions = {len(dev) * len(conds)} calls with {gc['gen_model']} "
      f"(prompt hash {prompt_hash()}, version {PROMPT_VERSION})...")
rows = []
for e in dev.itertuples():
    for cond in conds:
        ungrounded = cond.startswith("ungrounded")
        items = None if ungrounded else evid[(evid["event_id"] == e.event_id) & (evid["condition"] == cond)].sort_values("rank")
        ev_list = None if ungrounded else items.to_dict("records")
        prompt = build_prompt(e.company, e.date, e.ar, ev_list, forced=(cond == "ungrounded_forced"))
        r = generate_explanation(client, gc["gen_model"], prompt, 0 if ev_list is None else len(ev_list), retries=jc["retries"],
                                 sleep_s=jc["sleep_s"], rate_limit_base_s=jc["rate_limit_base_s"], min_interval_s=jc["min_interval_s"],
                                 forced=(cond == "ungrounded_forced"))
        rows.append({"event_id": e.event_id, "condition": cond, "company": e.company, "date": e.date, "ar": e.ar,
                     "n_evidence": 0 if ev_list is None else len(ev_list), "ok": r["ok"], "abstain": r["abstain"],
                     "explanation": json.dumps(r["sentences"]), "raw": r["raw"], "attempts": r["attempts"], "error": r["error"],
                     "prompt_hash": prompt_hash()})
        log.log("generated", event_id=e.event_id, condition=cond, ok=bool(r["ok"]), abstain=r["abstain"], attempts=int(r["attempts"]))
    print(f"  {len({x['event_id'] for x in rows})}/{len(dev)} events")

df = pd.DataFrame(rows)
df.to_parquet("data/interim/g8_gen_dev.parquet", index=False)
okd = df[df["ok"]]
print(f"\nok={df['ok'].mean():.1%}  (failed: {int((~df['ok']).sum())})")
summ = okd.assign(n_sent=okd["explanation"].map(lambda s: len(json.loads(s))),
                  inv=okd["explanation"].map(lambda s: sum(x["n_invalid_cites"] for x in json.loads(s)))) \
    .groupby("condition").agg(n=("event_id", "size"), abstain_rate=("abstain", "mean"), sentences=("n_sent", "mean"), invalid_cites=("inv", "sum"))
print(summ.round(3).to_string())
for cond, r in summ.iterrows():
    log.metric(f"dev.{cond}.abstain_rate", float(r["abstain_rate"]), n=int(r["n"]))

print("\n=== Samples for manual review (every grounded condition's evidence is shown) ===")
for eid in list(dict.fromkeys(df["event_id"]))[:8]:
    g = df[df["event_id"] == eid]
    print(f"\n{g.iloc[0]['company']}  {pd.Timestamp(g.iloc[0]['date']).date()}  move {100 * g.iloc[0]['ar']:+.1f}%")
    for cond in conds:
        if not cond.startswith("ungrounded"):
            for it in evid[(evid["event_id"] == eid) & (evid["condition"] == cond)].sort_values("rank").itertuples():
                print(f"   evidence {cond:13s}[{it.rank}] ({it.kind}) {it.title!r}")
    for r in g.itertuples():
        body = "ABSTAIN" if r.abstain else " | ".join(f"{s['text']} {s['cites']}" for s in json.loads(r.explanation))
        print(f"   [{r.condition:17s}] {body if r.ok else 'FAILED: ' + str(r.error)}")