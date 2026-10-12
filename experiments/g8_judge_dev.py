"""G9 judge, phase 1 (DEV only): run the explanation judge (gemini-2.5-flash) on the dev explanations written by g8_generate_dev.py,
so its prompt can be reviewed by hand BEFORE it is frozen. The judge is blind to the condition and sees each event's FULL candidate
pool as the reference corpus. Touches no test event. Run: uv run python experiments/g8_judge_dev.py"""
import glob
import json
import os

import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv
from google import genai

from lookup.common.runlog import RunLogger
from lookup.explain.judge import items_from_generations, judge_explanations, judge_hash

load_dotenv()
cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
gc, jc = cfg["g8"], cfg["judge"]
log = RunLogger("g8_judge_dev", {**gc, "judge_hash": judge_hash()}, cfg["seed"])
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

gen = pd.read_parquet("data/interim/g8_gen_dev.parquet")
evid = pd.read_parquet("data/processed/g8_evidence.parquet")
ev = pd.read_parquet("data/processed/g8_events.parquet")
pool = pd.read_parquet("data/processed/g3b_pool.parquet")
pool = pool[pool["event_id"].isin(set(gen["event_id"]))]
items = items_from_generations(gen, evid, pool, ev)
rng = np.random.default_rng(gc["seed"])
order = rng.permutation(len(items))                                         # mixes conditions/events inside each batch
items = [items[i] for i in order]
B = gc["judge_batch"]
print(f"Judging {len(items)} answered DEV explanations (abstentions need no judging) with {gc['judge_model']} "
      f"(judge hash {judge_hash()}) in {-(-len(items) // B)} batches of up to {B}...")
rows, n_fail = [], 0
for b in range(0, len(items), B):
    batch = items[b:b + B]
    res = judge_explanations(client, gc["judge_model"], batch, retries=jc["retries"], sleep_s=jc["sleep_s"],
                             rate_limit_base_s=jc["rate_limit_base_s"], min_interval_s=jc["min_interval_s"])
    for it, r in zip(batch, res):
        if not r["ok"]:
            n_fail += 1
            log.log("judge_failed", event_id=it["event_id"], condition=it["condition"], error=str(r["error"])[:200])
            continue
        for s, j in zip(it["sentences"], r["sentences"]):
            rows.append({"event_id": it["event_id"], "condition": it["condition"], "company": it["company"], "sentence": j["sentence"],
                         "text": s["text"], "cites": json.dumps(s["cites"]), "cite_titles": json.dumps(s["cite_titles"]),
                         "type": j["type"], "support": j["support"], "reason": j["reason"], "judge_hash": judge_hash()})
    print(f"  {min(b + B, len(items))}/{len(items)}")
df = pd.DataFrame(rows)
out_path = f"data/interim/g8_judge_dev_{judge_hash()}.parquet"
earlier = []
for f in glob.glob("data/interim/g8_judge_dev*.parquet"):
    if os.path.abspath(f) != os.path.abspath(out_path):
        old = pd.read_parquet(f)
        if len(old) and old["judge_hash"].iloc[0] != judge_hash():
            earlier.append((os.path.getmtime(f), f, old))
df.to_parquet(out_path, index=False)
print(f"\nexplanations judged ok: {len(items) - n_fail}/{len(items)}  (failed {n_fail});  sentences labelled: {len(df)}")
fact = df[df["type"] == "factual_claim"]
tab = fact.groupby("condition").agg(factual=("support", "size"),
                                    supported_cited=("support", lambda s: int((s == "supported_by_cited").sum())),
                                    supported_other=("support", lambda s: int((s == "supported_by_other_pool").sum())),
                                    unsupported=("support", lambda s: int((s == "unsupported").sum())),
                                    contradicted=("support", lambda s: int((s == "contradicted").sum())))
print(tab.to_string())
print("\nsentence types:", df["type"].value_counts().to_dict())
for cond, r in tab.iterrows():
    log.metric(f"dev.{cond}.unsupported_share", float((r["unsupported"] + r["contradicted"]) / max(r["factual"], 1)), n=int(r["factual"]))

if earlier:
    _, f_old, old = sorted(earlier, key=lambda x: x[0])[-1]
    key = ["event_id", "condition", "sentence"]
    m = old.merge(df, on=key, suffixes=("_old", "_new"))
    ch = m[(m["type_old"] != m["type_new"]) | (m["support_old"] != m["support_new"])]
    print(f"\n=== Labels that CHANGED versus the earlier judge version ({old['judge_hash'].iloc[0]}): {len(ch)} of {len(m)} sentences ===")
    for r in ch.itertuples():
        print(f"\n[{r.condition}] {r.company_new}: {r.text_new}\n    cites: {json.loads(r.cite_titles_new) or 'none'}\n"
              f"    old: {r.type_old}/{r.support_old} -- {r.reason_old}\n    new: {r.type_new}/{r.support_new} -- {r.reason_new}")
    log.metric("labels_changed_vs_previous_version", float(len(ch)), of=int(len(m)))

print("\n=== Judgments to review by hand (read these before freezing the judge prompt) ===")
sample = df.sample(n=min(24, len(df)), random_state=gc["seed"])
for r in sample.itertuples():
    print(f"\n[{r.condition}] {r.company}: {r.text}\n    cites: {json.loads(r.cite_titles) or 'none'}\n    -> {r.type} / {r.support}: {r.reason}")
    if r.support in ("unsupported", "contradicted"):
        heads = pool[pool["event_id"] == r.event_id].drop_duplicates(["link_isin", "url"])["title"].tolist()
        print(f"    pool ({len(heads)} headlines), first 6: {heads[:6]}")