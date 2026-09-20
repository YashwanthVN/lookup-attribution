"""G1: GDELT headline collector (rolling ~3-month API window; headlines only).
Run daily: uv run python experiments/g1_collect_news.py --days 2"""
import argparse
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

from lookup.common.runlog import RunLogger
from lookup.data.manifest import update_manifest
from lookup.data.news_gdelt import fetch_articles
from lookup.data.universe import load_universe

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
ap = argparse.ArgumentParser()
ap.add_argument("--days", type=int, default=2)
ap.add_argument("--limit", type=int, default=cfg["universe"]["n_companies"])
args = ap.parse_args()

now = datetime.now(timezone.utc)
start = now - timedelta(days=args.days)
uni = load_universe(cfg["universe"]["csv"], args.limit)
log = RunLogger("g1_collect_news", {**cfg["news"], "days": args.days, "limit": args.limit}, cfg["seed"])
out = Path("data/raw/news")
out.mkdir(parents=True, exist_ok=True)
fp = out / f"gdelt_{now:%Y%m%d_%H%M}.jsonl"

total = capped_n = 0
notes = Counter()
streak = 0
with open(fp, "w", encoding="utf-8") as f:
    for i, r in uni.iterrows():
        arts, note = fetch_articles(r["query_name"], start, now,
                                    cfg["news"]["max_records"], cfg["news"]["sleep_s"])
        notes[note.split(":")[0]] += 1
        streak = streak + 1 if note == "http_429" else 0
        if streak >= 5:
            log.log("aborted", reason="429_streak")
            print("ABORT: 5 consecutive HTTP 429s. Not hammering GDELT.")
            break
        capped = len(arts) >= cfg["news"]["max_records"]
        total += len(arts)
        capped_n += int(capped)
        log.log("company", isin=r["isin"], query=r["query_name"], n=len(arts), capped=capped, note=note)
        for a in arts:
            f.write(json.dumps({"isin": r["isin"], "symbol": r["symbol"], "query": r["query_name"],
                                "fetched_at": now.isoformat(), **a}, ensure_ascii=False) + "\n")
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(uni)}  articles so far: {total}")

bad = sum(v for k, v in notes.items() if k not in ("ok", "no_results"))
log.metric("articles_total", total)
log.metric("companies_capped", capped_n)
log.log("notes", **dict(notes))
print(dict(notes))
if bad:
    print(f"WARNING: {bad}/{len(uni)} requests errored; see results/logs")
if total:
    update_manifest("data/manifest.json", {str(fp).replace("\\", "/"): {
        "source": "GDELT DOC 2.0 API (headlines/URLs only; name-string entity linking, noisy)",
        "retrieved": now.date().isoformat()}})
print(f"wrote {fp}  articles={total}  capped_companies={capped_n}")