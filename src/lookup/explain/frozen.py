"""Frozen-prompt gate for G8/G9 (same pattern as data/judge_prompt.json in G3b): the generator prompt, judge prompt, models, k and
judge batch size are written once to data/g8_prompts.json after dev review; every test-phase script refuses to run if anything drifts."""
import json
from pathlib import Path

from lookup.explain.judge import judge_hash
from lookup.explain.prompt import prompt_hash

CONDITIONS = ["ungrounded", "ungrounded_forced", "random", "bm25", "cross_encoder", "attention"]


def current_state(gc: dict) -> dict:
    return {"generator_hash": prompt_hash(), "judge_hash": judge_hash(), "gen_model": gc["gen_model"], "judge_model": gc["judge_model"],
            "k": gc["k"], "judge_batch": gc["judge_batch"], "conditions": CONDITIONS}


def freeze(gc: dict, path="data/g8_prompts.json"):
    p = Path(path)
    if p.exists():
        raise SystemExit(f"{p} already exists. To change a prompt, log a Deviation in PROTOCOL.md, delete it manually and re-freeze.")
    p.write_text(json.dumps(current_state(gc), indent=2), encoding="utf-8")
    return json.loads(p.read_text(encoding="utf-8"))


def load_frozen(gc: dict, path="data/g8_prompts.json") -> dict:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"No frozen prompts at {p}. Review the dev output, then run experiments/g8_freeze.py --freeze first.")
    frozen, now = json.loads(p.read_text(encoding="utf-8")), current_state(gc)
    diff = {k: (frozen.get(k), now[k]) for k in now if frozen.get(k) != now[k]}
    if diff:
        raise SystemExit(f"FROZEN SETTINGS CHANGED since freezing: {diff}. This must be logged as a PROTOCOL.md Deviation before proceeding.")
    return frozen