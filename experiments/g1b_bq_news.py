"""G1b: GDELT GKG headlines via BigQuery (public dataset; sandbox-safe).
  uv run python experiments/g1b_bq_news.py --probe --dry-run
  uv run python experiments/g1b_bq_news.py --probe
  uv run python experiments/g1b_bq_news.py --start 2026-01 --end 2026-09 --dry-run
  uv run python experiments/g1b_bq_news.py --start 2026-01 --end 2026-09 --max-gb 60
`--end` is exclusive (2026-09 => through Aug 31). Existing month files are skipped unless --force."""
import argparse
import os
from datetime import date, timedelta
from pathlib import Path
import yaml
from dotenv import load_dotenv
from google.cloud import bigquery
from lookup.common.runlog import RunLogger
from lookup.data.aliases import build_aliases
from lookup.data.manifest import update_manifest
from lookup.data.news_bq import clean_frame, month_ranges, run_query
from lookup.data.universe import load_universe

load_dotenv()
cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
ap = argparse.ArgumentParser()
ap.add_argument("--start")
ap.add_argument("--end")
ap.add_argument("--max-gb", type=float, default=60.0)
ap.add_argument("--dry-run", action="store_true")
ap.add_argument("--probe", action="store_true")
ap.add_argument("--force", action="store_true")
args = ap.parse_args()

project = os.environ.get("GCP_PROJECT")
if not project:
    raise SystemExit("Set GCP_PROJECT=<your-project-id> in .env")

client = bigquery.Client(project=project)
uni = load_universe(cfg["universe"]["csv"], cfg["universe"]["n_companies"])
alias_df = build_aliases(uni, "configs/aliases_manual.csv")
aliases = sorted(alias_df["alias"].unique())
Path("data/interim").mkdir(parents=True, exist_ok=True)
alias_df.to_csv("data/interim/aliases.csv", index=False)

if args.probe:
    d0 = date.today() - timedelta(days=3)
    ranges = [(d0.isoformat(), (d0 + timedelta(days=1)).isoformat(), f"probe_{d0}")]
elif args.start and args.end:
    ranges = list(month_ranges(args.start, args.end))
else:
    raise SystemExit("Give --probe, or --start YYYY-MM --end YYYY-MM")

log = RunLogger("g1b_bq_news", {"ranges": [r[2] for r in ranges], "max_gb": args.max_gb,
                                "dry_run": args.dry_run, "probe": args.probe,
                                "n_aliases": len(aliases)}, cfg["seed"])
out_dir = Path("data/raw/news")
out_dir.mkdir(parents=True, exist_ok=True)
total_gb = 0.0

for s, e, tag in ranges:
    if args.dry_run:
        _, nbytes = run_query(client, s, e, aliases, args.max_gb, True)
        gb = nbytes / 1e9
        total_gb += gb
        log.log("dry_run", tag=tag, gb=gb)
        print(f"{tag}: would process {gb:.1f} GB")
        continue

    out = Path("data/interim/gkg_probe.parquet") if args.probe else out_dir / f"gkg_{tag}.parquet"
    if out.exists() and not args.force and not args.probe:
        print(f"skip {tag} (exists)")
        continue

    raw, nbytes = run_query(client, s, e, aliases, args.max_gb, False)
    df = clean_frame(raw)
    gb = nbytes / 1e9
    total_gb += gb
    title_frac = float(df["title"].notna().mean()) if len(df) else 0.0
    log.log("month", tag=tag, rows=len(df), gb=gb, title_frac=title_frac)
    df.to_parquet(out, index=False)
    print(f"{tag}: rows={len(df)}  processed={gb:.1f} GB  title_coverage={title_frac:.2f}")

    if args.probe:
        print(df["domain"].value_counts().head(15))
        print(df[["date", "domain", "title"]].head(10).to_string())
    else:
        update_manifest("data/manifest.json", {str(out).replace("\\", "/"): {
            "source": "GDELT GKG 2.0 via BigQuery public dataset gdelt-bq.gdeltv2.gkg_partitioned "
                      "(titles+URLs only; exact organization-name match; research use, do not redistribute)",
            "retrieved": date.today().isoformat()}})

log.metric("total_gb_processed", total_gb)
print(f"total processed: {total_gb:.1f} GB")
