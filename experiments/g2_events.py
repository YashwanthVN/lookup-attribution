"""G2b: abnormal returns, event flags, temporal splits, frozen test hash.
Dry run: uv run python experiments/g2_events.py     Freeze: ... --freeze"""
import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from lookup.common.runlog import RunLogger
from lookup.data.manifest import update_manifest
from lookup.eval.events import abnormal_returns

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
ev = cfg["events"]
ap = argparse.ArgumentParser()
ap.add_argument("--freeze", action="store_true")
ap.add_argument("--refreeze", action="store_true")
args = ap.parse_args()

log = RunLogger("g2_events", {**ev, "freeze": args.freeze, "refreeze": args.refreeze}, cfg["seed"])
prices = pd.read_parquet("data/processed/prices.parquet")
mkt = pd.read_parquet("data/processed/market_index.parquet")

ar = abnormal_returns(prices, mkt, ev["window"], ev["gap"], ev["min_periods"])
ar["date"] = pd.to_datetime(ar["date"])
ar["event"] = ar["z"].abs() >= ev["z_thresh"]
te, de, xe = (pd.Timestamp(ev[k]) for k in ("train_end", "dev_end", "test_end"))
ar["split"] = "none"
ar.loc[ar["date"] <= te, "split"] = "train"
ar.loc[(ar["date"] > te) & (ar["date"] <= de), "split"] = "dev"
ar.loc[(ar["date"] > de) & (ar["date"] <= xe), "split"] = "test"
ar["id"] = ar["isin"] + "|" + ar["date"].dt.strftime("%Y-%m-%d")

events = ar[ar["event"] & (ar["split"] != "none")]
summ = ar[ar["split"] != "none"].groupby("split").agg(obs=("z", "size"), events=("event", "sum"))
summ["event_rate"] = summ["events"] / summ["obs"]
for s, row in summ.iterrows():
    log.metric(f"{s}_events", row["events"])
    log.metric(f"{s}_event_rate", row["event_rate"])
print(summ)

test_ids = sorted(events.loc[events["split"] == "test", "id"])
h = hashlib.sha256("\n".join(test_ids).encode()).hexdigest()
log.metric("test_events", len(test_ids))
log.log("test_hash", sha256=h)

sp = Path("data/splits.json")
frozen = sp.exists()
if frozen:
    old = json.loads(sp.read_text(encoding="utf-8"))
    if old["test_hash"] == h:
        print("Frozen test set verified (hash matches).")
    elif not args.refreeze:
        raise SystemExit("FROZEN test set differs from data/splits.json. Investigate; "
                         "--refreeze requires a PROTOCOL Deviation entry.")
if (args.freeze and not frozen) or args.refreeze:
    sp.write_text(json.dumps({"params": ev, "test_hash": h, "n_test_events": len(test_ids),
                              "frozen_on": date.today().isoformat()}, indent=2), encoding="utf-8")
    print("Wrote data/splits.json -> commit it.")
elif not frozen:
    print("DRY RUN: nothing frozen. Re-run with --freeze once splits are final.")

ar.to_parquet("data/processed/abnormal_returns.parquet", index=False)
events.to_csv("data/processed/events.csv", index=False)

fig, axs = plt.subplots(1, 2, figsize=(11, 4))
axs[0].hist(ar["z"].clip(-10, 10), bins=120)
for x in (-ev["z_thresh"], ev["z_thresh"]):
    axs[0].axvline(x, c="r", ls="--")
axs[0].set_title("Abnormal-return z-scores (clipped at ±10)")
axs[0].set_xlabel("z")
q = (events.assign(q=events["date"].dt.to_period("Q").astype(str))
     .groupby(["q", "split"]).size().unstack(fill_value=0))
q.plot.bar(stacked=True, ax=axs[1])
axs[1].set_title("Events per quarter")
plt.tight_layout()
plt.savefig("results/figures/g2_events.png", dpi=200)

today = date.today().isoformat()
update_manifest("data/manifest.json", {
    "data/processed/abnormal_returns.parquet": {"source": "derived from prices (Yahoo, dev only)", "retrieved": today},
    "data/processed/events.csv": {"source": "derived: |z| threshold events", "retrieved": today}})