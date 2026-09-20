"""G1: universe + price panel + resolution stats. Run: uv run python experiments/g1_build_data.py [--limit N]"""
import argparse
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from lookup.common.runlog import RunLogger
from lookup.common.seed import set_seed
from lookup.data.manifest import update_manifest
from lookup.data.prices import make_fetcher
from lookup.data.resolve import resolve
from lookup.data.universe import load_universe

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=cfg["universe"]["n_companies"])
args = ap.parse_args()

set_seed(cfg["seed"])
end = cfg["prices"]["end"] or date.today().isoformat()
log = RunLogger("g1_build_data", {**cfg, "limit": args.limit, "end_resolved": end}, cfg["seed"])

uni = load_universe(cfg["universe"]["csv"], args.limit)
fetch = make_fetcher(cfg["prices"]["start"], end)

frames, rows = [], []
for i, r in uni.iterrows():
    res = resolve(r["symbol"], fetch)
    rows.append({"isin": r["isin"], "symbol": r["symbol"], "ticker": res.ticker,
                 "stage": res.stage, "n_days": 0 if res.df is None else len(res.df)})
    log.log("resolution", **rows[-1])
    if res.df is not None:
        d = res.df.reset_index()
        d["isin"], d["ticker"] = r["isin"], res.ticker
        frames.append(d)
    if (i + 1) % 25 == 0:
        print(f"{i + 1}/{len(uni)}")

idx = None
for t in (cfg["prices"]["market_index"], cfg["prices"]["fallback_index"]):
    df = fetch(t)
    if len(df) > 0:
        idx = df.reset_index()
        idx["ticker"] = t
        log.log("market_index", ticker=t, n_days=len(df))
        break
assert idx is not None, "No market index found; edit prices.market_index in configs/base.yaml"

res_df = pd.DataFrame(rows)
prices = pd.concat(frames, ignore_index=True)
Path("data/processed").mkdir(parents=True, exist_ok=True)
uni.merge(res_df[["isin", "ticker", "stage"]], on="isin", how="left").to_csv(
    "data/processed/universe.csv", index=False)
prices.to_parquet("data/processed/prices.parquet", index=False)
idx.to_parquet("data/processed/market_index.parquet", index=False)

counts = res_df["stage"].value_counts().to_dict()
for k, v in counts.items():
    log.metric(f"resolution_{k}", v)
log.metric("coverage", (res_df["stage"] != "failed").mean())
log.metric("median_days", res_df.loc[res_df.n_days > 0, "n_days"].median())
print("resolution:", counts)

ax = uni["industry"].value_counts().sort_values().plot.barh(figsize=(7, 6))
ax.set_xlabel("companies")
ax.set_title(f"Universe by NSE industry (n={len(uni)})")
plt.tight_layout()
plt.savefig("results/figures/g1_industry_counts.png", dpi=200)

today = date.today().isoformat()
yf_note = "Yahoo Finance via yfinance (unofficial; personal/research use only, NOT licensed for commercial use)"
update_manifest("data/manifest.json", {
    "data/processed/prices.parquet": {"source": yf_note, "retrieved": today},
    "data/processed/market_index.parquet": {"source": yf_note, "retrieved": today},
    "data/processed/universe.csv": {"source": "NSE Indices Nifty 500 constituents CSV", "retrieved": today},
})