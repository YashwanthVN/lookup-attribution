"""G2a: Yahoo profiles -> gold peer groups. Run: uv run python experiments/g2_profiles.py"""
import json
import time
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml
import yfinance as yf

from lookup.common.runlog import RunLogger
from lookup.data.manifest import update_manifest

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
uni = pd.read_csv("data/processed/universe.csv").dropna(subset=["ticker"]).reset_index(drop=True)
cache = Path("data/interim/profiles.jsonl")
cache.parent.mkdir(parents=True, exist_ok=True)
lines = cache.read_text(encoding="utf-8").splitlines() if cache.exists() else []
done = {json.loads(x)["isin"] for x in lines if x.strip()}
log = RunLogger("g2_profiles", {"n_universe": len(uni), "cached": len(done)}, cfg["seed"])


def get_info(t, retries=3):
    for a in range(retries):
        try:
            info = yf.Ticker(t).info
            if info and (info.get("industry") or info.get("longBusinessSummary")):
                return info
        except Exception:
            pass
        time.sleep(2 * (a + 1))
    return {}


with open(cache, "a", encoding="utf-8") as f:
    for i, r in uni.iterrows():
        if r["isin"] in done:
            continue
        info = get_info(r["ticker"])
        rec = {"isin": r["isin"], "ticker": r["ticker"], "industry": info.get("industry"),
               "sector": info.get("sector"), "market_cap": info.get("marketCap"),
               "summary": info.get("longBusinessSummary")}
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        log.log("profile", isin=r["isin"], ok=bool(rec["industry"]))
        time.sleep(0.5)
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(uni)}")

prof = pd.DataFrame([json.loads(x) for x in cache.read_text(encoding="utf-8").splitlines() if x.strip()])
prof = prof.drop_duplicates("isin", keep="last").merge(
    uni[["isin", "symbol", "name", "industry"]].rename(columns={"industry": "nse_industry"}), on="isin")
ok = prof.dropna(subset=["industry"]).copy()
ok["group_size"] = ok.groupby("industry")["isin"].transform("size")
pairs = ok[["isin", "industry"]].merge(
    ok[["isin", "industry"]].rename(columns={"isin": "peer_isin"}), on="industry")
pairs = pairs[pairs["isin"] != pairs["peer_isin"]]

prof.to_parquet("data/processed/profiles.parquet", index=False)
pairs.to_csv("data/processed/peers_gold.csv", index=False)

log.metric("profiles_with_industry", len(ok))
log.metric("profiles_missing_industry", len(prof) - len(ok))
log.metric("n_yahoo_industries", ok["industry"].nunique())
log.metric("evaluable_frac", (ok["group_size"] >= 2).mean())
log.metric("median_group_size", ok.groupby("industry").size().median())
log.metric("yahoo_industry_nested_in_nse_frac",
           (ok.groupby("industry")["nse_industry"].nunique() == 1).mean())
print(ok.groupby("industry").size().describe())

ok.groupby("industry").size().plot.hist(bins=range(1, 40), figsize=(6, 4))
plt.xlabel("companies per Yahoo industry")
plt.title("Gold peer-group sizes")
plt.tight_layout()
plt.savefig("results/figures/g2_peer_group_sizes.png", dpi=200)

note = "Yahoo Finance via yfinance (unofficial; dev only, NOT licensed for commercial use)"
today = date.today().isoformat()
update_manifest("data/manifest.json", {
    "data/processed/profiles.parquet": {"source": note, "retrieved": today},
    "data/processed/peers_gold.csv": {"source": "derived: same Yahoo industry", "retrieved": today}})