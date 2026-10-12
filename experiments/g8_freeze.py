"""Freeze (or verify) the G8/G9 settings after dev review: generator prompt hash, judge prompt hash, models, k, judge batch size.
  uv run python experiments/g8_freeze.py --freeze     # once, then commit data/g8_prompts.json
  uv run python experiments/g8_freeze.py              # verify the current code/config still match the frozen file"""
import argparse
import json

import yaml

from lookup.explain.frozen import freeze, load_frozen

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
ap = argparse.ArgumentParser()
ap.add_argument("--freeze", action="store_true")
args = ap.parse_args()
if args.freeze:
    print(json.dumps(freeze(cfg["g8"]), indent=2))
    print("\nFroze. Commit data/g8_prompts.json now; every test-phase script refuses to run if any of this drifts.")
else:
    load_frozen(cfg["g8"])
    print("OK: generator prompt, judge prompt, models, k and judge batch size match data/g8_prompts.json")