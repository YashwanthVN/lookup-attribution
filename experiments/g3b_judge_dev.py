"""G3b judge, phase 1 (DEV only): run the BATCHED judge on dev pairs so the prompt can be reviewed/tuned by
hand. Prints a sample for manual inspection. Does NOT touch test pairs. Run: uv run python experiments/g3b_judge_dev.py"""
import os

import pandas as pd
import yaml
from dotenv import load_dotenv
from google import genai

from lookup.common.runlog import RunLogger
from lookup.judge.batch import chunks
from lookup.judge.client import judge_batch

load_dotenv()
cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
jc = cfg["judge"]
log = RunLogger("g3b_judge_dev", jc, cfg["seed"])
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

pairs = pd.read_parquet("data/processed/g3b_pairs.parquet")
dev = pairs[pairs["split"] == "dev"].sample(n=min(jc["dev_sample"], (pairs["split"] == "dev").sum()),
                                            random_state=cfg["seed"]).reset_index(drop=True)
n_batches = -(-len(dev) // jc["batch_size"])
print(f"Judging {len(dev)} DEV pairs with {jc['model']} in {n_batches} batches of up to {jc['batch_size']}...")
out = []
for batch in chunks(dev.to_dict("records"), jc["batch_size"]):
    results = judge_batch(client, jc["model"], batch, retries=jc["retries"], sleep_s=jc["sleep_s"],
                          rate_limit_base_s=jc["rate_limit_base_s"], min_interval_s=jc["min_interval_s"])
    for row, r in zip(batch, results):
        out.append({**row, **r})
        log.log("judged", pair_id=int(row["pair_id"]), **{k: v for k, v in r.items() if k != "raw"})
    print(f"  {len(out)}/{len(dev)}")

df = pd.DataFrame(out)
df.to_parquet("data/interim/g3b_judge_dev_results.parquet", index=False)
print(f"\nok={df['ok'].mean():.1%}  relevant rate (ok rows)={df.loc[df['ok'], 'relevant'].mean():.1%}")
print("\nSample judgments for manual review (read these before freezing the prompt):")
for _, r in df.sample(min(10, len(df)), random_state=1).iterrows():
    print(f"  [{r['relevant']}] {r['target_company']!r} <- {r['title']!r}  ({r['domain']}, "
          f"{r['hours_before_open']:.1f}h before open)\n      reason: {r['reason']}")