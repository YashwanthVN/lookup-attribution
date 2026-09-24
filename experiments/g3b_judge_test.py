"""G3b judge, phase 2 (TEST): refuses to run unless the prompt hash matches data/judge_prompt.json
(freeze it with --freeze after reviewing the dev phase). Uses BATCHED requests (jc['batch_size'] pairs per
call) to stay well under the model's RPD/RPM budget. Run: uv run python experiments/g3b_judge_test.py [--freeze]"""
import argparse
import json
import os
from pathlib import Path

import pandas as pd
import yaml
from dotenv import load_dotenv
from google import genai

from lookup.common.runlog import RunLogger
from lookup.judge.batch import chunks
from lookup.judge.client import judge_batch
from lookup.judge.prompt import PROMPT_VERSION, prompt_hash

load_dotenv()
cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
jc = cfg["judge"]
ap = argparse.ArgumentParser()
ap.add_argument("--freeze", action="store_true")
args = ap.parse_args()

fp = Path("data/judge_prompt.json")
h = prompt_hash()
if args.freeze:
    if fp.exists():
        raise SystemExit(f"{fp} already exists. To change the prompt, log a Deviation in PROTOCOL.md, "
                         f"then delete it manually and re-freeze.")
    fp.write_text(json.dumps({"hash": h, "version": PROMPT_VERSION, "model": jc["model"],
                              "batch_size": jc["batch_size"]}, indent=2))
    print(f"Froze prompt hash {h} (version {PROMPT_VERSION}) -> {fp}. Commit this file.")
    raise SystemExit(0)
if not fp.exists():
    raise SystemExit("No frozen prompt found. Review the dev-phase output, then run with --freeze first.")
frozen = json.loads(fp.read_text())
if frozen["hash"] != h:
    raise SystemExit(f"PROMPT CHANGED since freezing (frozen {frozen['hash']}, current {h}). "
                     f"This must be logged as a PROTOCOL.md Deviation before proceeding.")
if frozen.get("batch_size") != jc["batch_size"]:
    raise SystemExit(f"batch_size changed since freezing ({frozen.get('batch_size')} -> {jc['batch_size']}); "
                     f"this changes what the model sees per call and must be logged as a Deviation too.")

log = RunLogger("g3b_judge_test", {**jc, "prompt_hash": h}, cfg["seed"])
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
pairs = pd.read_parquet("data/processed/g3b_pairs.parquet")
test = pairs[pairs["split"] == "test"].reset_index(drop=True)
n_batches = -(-len(test) // jc["batch_size"])
print(f"Judging ALL {len(test)} TEST pairs with {jc['model']} (frozen prompt {h}) "
      f"in {n_batches} batches of up to {jc['batch_size']}...")
out = []
for batch in chunks(test.to_dict("records"), jc["batch_size"]):
    results = judge_batch(client, jc["model"], batch, retries=jc["retries"], sleep_s=jc["sleep_s"],
                          rate_limit_base_s=jc["rate_limit_base_s"], min_interval_s=jc["min_interval_s"])
    for row, r in zip(batch, results):
        out.append({**row, **r})
        log.log("judged", pair_id=int(row["pair_id"]), **{k: v for k, v in r.items() if k != "raw"})
    print(f"  {len(out)}/{len(test)}  batch {len(out) // jc['batch_size']}/{n_batches}")
df = pd.DataFrame(out)
df.to_parquet("data/processed/g3b_judge_test_results.parquet", index=False)
fails = int((~df["ok"]).sum())
print(f"done. ok={df['ok'].mean():.1%}  failed={fails}  relevant rate (ok rows)={df.loc[df['ok'], 'relevant'].mean():.1%}")
if fails:
    print("WARNING: failed judgments exist; they are excluded downstream and logged. Consider re-running for those pair_ids only.")