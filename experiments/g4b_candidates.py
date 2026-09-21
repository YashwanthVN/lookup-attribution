"""G4b: how many candidate news items does an event actually have? (no labels used)
own  = primary links about the target company in the TTL window before open_t
pool = own + links about its kNN neighbours (text + correlation edges valid at t)
Attention over fewer than 2 candidates is trivial (a softmax over one item is 1.0).
Run: uv run python experiments/g4b_candidates.py"""
import numpy as np
import pandas as pd
import yaml

from lookup.common.runlog import RunLogger
from lookup.graph.build import load_store

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
gc = cfg["graph"]
log = RunLogger("g4b_candidates", gc, cfg["seed"])
store, prof = load_store(cfg)

ev = pd.read_csv("data/processed/events.csv", parse_dates=["date"])
gaps = pd.read_csv("data/interim/news_gap_days.csv", parse_dates=["date"])
per_day = ev.groupby("date").size()
excl = set(gaps.loc[gaps["gap"], "date"]) | set(per_day.index[per_day >= 30])
ev = ev[~ev["date"].isin(excl)].copy()
ev["ci"] = ev["isin"].map(store.idx)
ev = ev.dropna(subset=["ci"])

ts, td, _ = store.text_edges
text_nb = {i: td[ts == i] for i in range(store.n)}
ttl = pd.Timedelta(days=gc["news_ttl_days"])
own, pool, own_night = [], [], []
for ci, t in zip(ev["ci"].astype(int), ev["date"]):
    start, end = store.overnight_window(t)
    asof = end
    cs, cd, _ = store.corr_edges(t)
    nb = np.union1d(text_nb[ci], cd[cs == ci])
    o = store.count_news(ci, asof - ttl, asof)
    own.append(o)
    pool.append(o + sum(store.count_news(j, asof - ttl, asof) for j in nb))
    own_night.append(store.count_news(ci, start, asof))
ev["own"], ev["pool"], ev["own_night"] = own, pool, own_night

print("Share of eligible events by number of candidate news items (TTL window, pre-open only)")
for sp in ("train", "dev", "test"):
    g = ev[ev["split"] == sp]
    row = {
        "own>=1": (g["own"] >= 1).mean(), "own>=2": (g["own"] >= 2).mean(),
        "pool>=1": (g["pool"] >= 1).mean(), "pool>=2": (g["pool"] >= 2).mean(),
        "own_night>=1": (g["own_night"] >= 1).mean(),
    }
    for k, v in row.items():
        log.metric(f"{sp}.{k}", v, n=len(g))
    log.metric(f"{sp}.pool_median", float(g["pool"].median()), n=len(g))
    log.metric(f"{sp}.n_own_ge2", int((g["own"] >= 2).sum()), n=len(g))
    print(f"\n{sp}: n={len(g)}   median own={g['own'].median():.0f}  median pool={g['pool'].median():.0f}")
    print("  " + "   ".join(f"{k}: {v:.1%}" for k, v in row.items()))
    print(f"  events with >=2 OWN candidates: {int((g['own'] >= 2).sum())}   with pool>=2: {int((g['pool'] >= 2).sum())}")