"""Diagnose WHY judge calls failed, from the results already saved by g3b_judge_dev.py or g3b_judge_test.py.
Run: uv run python experiments/g3b_debug_judge.py --file data/interim/g3b_judge_dev_results.parquet"""
import argparse
from collections import Counter

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--file", default="data/interim/g3b_judge_dev_results.parquet")
args = ap.parse_args()

df = pd.read_parquet(args.file)
print(f"rows={len(df)}  ok={df['ok'].mean():.1%}")
fail = df[~df["ok"]]
print(f"\nfailed={len(fail)}")
if "error" in fail.columns and len(fail):
    # bucket by exception TYPE (text before the first colon), so e.g. all 429s group together
    buckets = Counter(str(e).split(":")[0] if isinstance(e, str) else "unknown" for e in fail["error"])
    print("failure reasons:")
    for k, v in buckets.most_common():
        print(f"  {k}: {v}")
    print("\nfull text of up to 5 distinct errors:")
    for e in list(dict.fromkeys(fail["error"]))[:5]:
        print(f"  {e!r}")
if "attempts" in df.columns:
    print("\nattempts distribution (ok vs failed):")
    print(df.groupby("ok")["attempts"].describe()[["mean", "min", "max"]].to_string())