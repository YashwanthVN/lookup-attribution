"""G3b step 1: candidate pools for the retrieval benchmark. No models, no labels, no outcomes.
own = primary-corpus links about the target company, timestamped in (open_t - W, open_t]
nbr = links about its kNN neighbours (text + correlation edges valid at t) in the same window (distractors)
W* = the shortest window in (overnight, 72h, 7d) with >= MIN_EVENTS test events having >= 2 own candidates,
     else 7d (pre-registered rule). Run: uv run python experiments/g3b_pool.py"""
import numpy as np
import pandas as pd
import yaml

from lookup.common.runlog import RunLogger
from lookup.data.manifest import update_manifest
from lookup.graph.build import load_store

MIN_EVENTS = 100
cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
log = RunLogger("g3b_pool", {"min_events": MIN_EVENTS, "windows": ["overnight", "h72", "d7"]}, cfg["seed"])
store, prof = load_store(cfg, with_news=False)

L = pd.read_parquet("data/processed/news_linked.parquet",
                    columns=["url", "isin", "title", "domain", "tone", "date", "keep", "restricted"])
L = L[L["keep"] & ~L["restricted"]].copy()
L["ts"] = pd.to_datetime(L["date"])
L = L.sort_values("ts", kind="stable").reset_index(drop=True)
L["ts_ns"] = L["ts"].astype("datetime64[ns]").astype("int64")
by_co = {isin: (g["ts_ns"].to_numpy(), g.index.to_numpy()) for isin, g in L.groupby("isin")}


def ns(x):
    return int(pd.Timestamp(x).as_unit("ns").value)


def links_in(isin, start, end):
    if isin not in by_co:
        return np.zeros(0, dtype=np.int64)
    ts, ix = by_co[isin]
    return ix[np.searchsorted(ts, ns(start), "right"):np.searchsorted(ts, ns(end), "right")]


ev = pd.read_csv("data/processed/events.csv", parse_dates=["date"])
gaps = pd.read_csv("data/interim/news_gap_days.csv", parse_dates=["date"])
per_day = ev.groupby("date").size()
excl = set(gaps.loc[gaps["gap"], "date"]) | set(per_day.index[per_day >= 30])
ev = ev[~ev["date"].isin(excl) & ev["split"].isin(["dev", "test"])].copy()
ev = ev[ev["isin"].isin(store.idx)].reset_index(drop=True)
ev["ci"] = ev["isin"].map(store.idx).astype(int)

ts_, td_, _ = store.text_edges
text_nb = {i: td_[ts_ == i] for i in range(store.n)}
nb_of = []
for ci, t in zip(ev["ci"], ev["date"]):
    cs, cd, _ = store.corr_edges(t)
    nb_of.append(np.union1d(text_nb[ci], cd[cs == ci]))
ev["nbrs"] = nb_of
WINDOWS = ("overnight", "h72", "d7")


def window(t, name):
    start, end = store.overnight_window(t)
    return {"overnight": (start, end), "h72": (end - pd.Timedelta(hours=72), end),
            "d7": (end - pd.Timedelta(days=7), end)}[name], end


for w in WINDOWS:
    ev[f"own_{w}"] = [len(links_in(store.isins[ci], *window(t, w)[0])) for ci, t in zip(ev["ci"], ev["date"])]

print("Own-company candidates per event, by window (eligible events; primary corpus)")
counts = {}
for sp in ("dev", "test"):
    g = ev[ev["split"] == sp]
    for w in WINDOWS:
        c = g[f"own_{w}"]
        counts[(sp, w)] = int((c >= 2).sum())
        print(f"  {sp:4s} {w:9s} events={len(g):5d}  own>=1: {int((c >= 1).sum()):4d}  own>=2: {int((c >= 2).sum()):4d}"
              f"  own>=3: {int((c >= 3).sum()):4d}  median(own | own>=1)={c[c >= 1].median() if (c >= 1).any() else float('nan'):.0f}")
        log.metric(f"{sp}.{w}.own_ge1", int((c >= 1).sum()))
        log.metric(f"{sp}.{w}.own_ge2", int((c >= 2).sum()))
w_star = next((w for w in WINDOWS if counts[("test", w)] >= MIN_EVENTS), "d7")
print(f"\nPre-registered rule -> W* = {w_star}  (test events with >=2 own candidates: {counts[('test', w_star)]}, "
      f"dev: {counts[('dev', w_star)]})")
log.log("w_star", w=w_star, n_test=counts[("test", w_star)], n_dev=counts[("dev", w_star)])

rows, events = [], []
for _, r in ev[ev[f"own_{w_star}"] >= 2].iterrows():
    (start, end), open_t = window(r["date"], w_star)
    eid = f"{r['isin']}|{r['date']:%Y-%m-%d}"
    own = links_in(r["isin"], start, end)
    nbr_ix = [(j, ix) for j in r["nbrs"] for ix in links_in(store.isins[j], start, end)]
    events.append({"event_id": eid, "split": r["split"], "isin": r["isin"], "date": r["date"], "window": w_star,
                   "n_own": len(own), "n_nbr": len(nbr_ix)})
    for ix in own:
        rows.append((eid, r["split"], "own", store.isins[r["ci"]], ix, open_t))
    for j, ix in nbr_ix:
        rows.append((eid, r["split"], "nbr", store.isins[j], ix, open_t))
pool = pd.DataFrame(rows, columns=["event_id", "split", "kind", "link_isin", "ix", "open_ts"])
pool = pool.join(L[["url", "title", "domain", "tone", "ts"]], on="ix").drop(columns="ix")
pool["hours_before_open"] = (pool["open_ts"] - pool["ts"]).dt.total_seconds() / 3600
ev_out = pd.DataFrame(events)
pool.to_parquet("data/processed/g3b_pool.parquet", index=False)
ev_out.to_parquet("data/processed/g3b_events.parquet", index=False)
update_manifest("data/manifest.json", {
    "data/processed/g3b_pool.parquet": {"source": f"derived: G3b candidate pool, window {w_star}", "retrieved": pd.Timestamp.today().date().isoformat()},
    "data/processed/g3b_events.parquet": {"source": "derived: G3b eval events", "retrieved": pd.Timestamp.today().date().isoformat()}})
for sp in ("dev", "test"):
    e = ev_out[ev_out["split"] == sp]
    print(f"{sp}: events={len(e)}  median own={e['n_own'].median():.0f}  median nbr={e['n_nbr'].median():.0f}")
    log.metric(f"{sp}.events", len(e))
print(f"pool rows: {len(pool)}  (own {int((pool['kind'] == 'own').sum())}, nbr {int((pool['kind'] == 'nbr').sum())})")
print("NOTE: the pool file contains no outcome information (no returns, z-scores or directions).")