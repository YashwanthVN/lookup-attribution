"""Candidate-pool construction shared by G6 (all splits). Mirrors experiments/g3b_pool.py's own/nbr logic
EXACTLY (same half-open window, same neighbour definition, same eligibility rule) -- the G6 build script
verifies this on real data by reproducing the already-frozen G3b dev/test pools before writing anything.

own = primary-corpus links about the target company, timestamped in (open_t - W, open_t]
nbr = links about its kNN neighbours (text edges + correlation edges valid at t) in the same window
Everything here is knowable before day t's open; the ONLY outcome information is the sign label, attached
separately via attach_sign_labels()."""
import numpy as np
import pandas as pd

WINDOWS = ("overnight", "h72", "d7")


def _ns(x) -> int:
    return int(pd.Timestamp(x).as_unit("ns").value)


def window_bounds(store, t, name):
    """Returns ((start, end), open_ts). Window is half-open: (start, end]."""
    start, end = store.overnight_window(t)
    bounds = {"overnight": (start, end), "h72": (end - pd.Timedelta(hours=72), end),
              "d7": (end - pd.Timedelta(days=7), end)}
    return bounds[name], end


class LinkIndex:
    """Per-company sorted timestamp index over the primary news corpus (already filtered to keep & ~restricted)."""

    def __init__(self, L: pd.DataFrame):
        L = L.copy()
        L["ts"] = pd.to_datetime(L["date"]) if "ts" not in L.columns else pd.to_datetime(L["ts"])
        L = L.sort_values("ts", kind="stable").reset_index(drop=True)
        L["ts_ns"] = L["ts"].astype("datetime64[ns]").astype("int64")
        self.L = L
        self._by_co = {isin: (g["ts_ns"].to_numpy(), g.index.to_numpy()) for isin, g in L.groupby("isin")}

    def links_in(self, isin, start, end) -> np.ndarray:
        """Row indices into self.L for links of `isin` with start < ts <= end."""
        if isin not in self._by_co:
            return np.zeros(0, dtype=np.int64)
        ts, ix = self._by_co[isin]
        return ix[np.searchsorted(ts, _ns(start), "right"):np.searchsorted(ts, _ns(end), "right")]


def excluded_days(ev_all: pd.DataFrame, gaps: pd.DataFrame | None, cluster_thresh: int = 30) -> set:
    """Cluster days (>= cluster_thresh events, counted over ALL events in every split) and news-gap days."""
    per_day = ev_all.groupby("date").size()
    excl = set(per_day.index[per_day >= cluster_thresh])
    if gaps is not None:
        excl |= set(gaps.loc[gaps["gap"], "date"])
    return excl


def attach_sign_labels(ev: pd.DataFrame, ar_df: pd.DataFrame) -> pd.DataFrame:
    """label = 1 if the day's abnormal return is positive. Source of truth is abnormal_returns.parquet; any
    ar/z already present in `ev` is dropped, then cross-checked against the joined value (they must agree).
    Fails loudly on a missing match, a duplicate key, a NaN, or an exactly-zero ar (impossible for an event
    with |z| >= threshold, so it would mean the inputs drifted out of sync)."""
    keep = ["date", "isin", "ar"] + (["z"] if "z" in ar_df.columns else [])
    a = ar_df[keep].copy()
    a["date"] = pd.to_datetime(a["date"])
    if a.duplicated(["date", "isin"]).any():
        raise SystemExit("abnormal_returns has duplicate (date, isin) rows; cannot join labels unambiguously.")
    prior = ev["ar"].to_numpy() if "ar" in ev.columns else None
    base = ev.drop(columns=[c for c in ("ar", "z") if c in ev.columns])
    out = base.merge(a, on=["date", "isin"], how="left", validate="one_to_one")
    if out["ar"].isna().any():
        raise SystemExit(f"{int(out['ar'].isna().sum())} of {len(out)} events have no (or NaN) abnormal return in "
                         f"abnormal_returns.parquet (joined on isin+date): the two files have drifted out of sync.")
    if prior is not None and not np.allclose(prior, out["ar"].to_numpy(), atol=1e-12, equal_nan=False):
        raise SystemExit("events.csv 'ar' disagrees with abnormal_returns.parquet 'ar': files out of sync.")
    if (out["ar"] == 0).any():
        raise SystemExit(f"{int((out['ar'] == 0).sum())} events have ar exactly 0 (no defined sign); impossible "
                         f"for |z| >= threshold events, so the inputs are inconsistent.")
    out["label"] = (out["ar"] > 0).astype(int)
    return out


def build_pools(store, index: LinkIndex, ev: pd.DataFrame, window: str = "h72", min_own: int = 2):
    """ev needs columns isin, date, split (already day-excluded and restricted to companies in the store).
    Returns (events_df, pool_df). Events with fewer than `min_own` own candidates are not eligible."""
    ts_, td_, _ = store.text_edges
    text_nb = {i: td_[ts_ == i] for i in range(store.n)}
    rows, events = [], []
    for r in ev.itertuples(index=False):
        ci = store.idx[r.isin]
        (start, end), open_t = window_bounds(store, r.date, window)
        own = index.links_in(r.isin, start, end)
        if len(own) < min_own:
            continue
        cs, cd, _ = store.corr_edges(r.date)
        nbrs = np.union1d(text_nb[ci], cd[cs == ci])
        nbrs = nbrs[nbrs != ci]                      # defensive: a company is never its own neighbour
        nbr_ix = [(j, ix) for j in nbrs for ix in index.links_in(store.isins[j], start, end)]
        eid = f"{r.isin}|{r.date:%Y-%m-%d}"
        events.append({"event_id": eid, "split": r.split, "isin": r.isin, "date": r.date, "window": window,
                       "n_own": len(own), "n_nbr": len(nbr_ix)})
        rows += [(eid, r.split, "own", r.isin, ix, open_t) for ix in own]
        rows += [(eid, r.split, "nbr", store.isins[j], ix, open_t) for j, ix in nbr_ix]
    pool = pd.DataFrame(rows, columns=["event_id", "split", "kind", "link_isin", "ix", "open_ts"])
    pool = pool.join(index.L[["url", "title", "domain", "tone", "ts"]], on="ix").drop(columns="ix")
    pool["open_ts"], pool["ts"] = pd.to_datetime(pool["open_ts"]), pd.to_datetime(pool["ts"])   # also for the empty case
    pool["hours_before_open"] = (pool["open_ts"] - pool["ts"]).dt.total_seconds() / 3600
    return pd.DataFrame(events), pool


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((c - h) / d), float((c + h) / d)


def class_balance(events: pd.DataFrame, tol_pts: float = 10.0) -> pd.DataFrame:
    """Per split: counts, positive rate with Wilson CI, deviation from 50/50 in percentage points, and BOTH
    readings of the pre-registered tolerance (absolute 10 points; relative 10% of 50% = 5 points)."""
    rows = []
    for sp, g in events.groupby("split"):
        n, pos = len(g), int(g["label"].sum())
        p = pos / n
        lo, hi = wilson(pos, n)
        dev = abs(p - 0.5) * 100
        rows.append({"split": sp, "n": n, "positive": pos, "negative": n - pos, "pos_rate": p, "ci_lo": lo,
                     "ci_hi": hi, "dev_pts": dev, "exceeds_10pt": dev > tol_pts, "exceeds_5pt": dev > tol_pts / 2,
                     "majority_class_acc": max(p, 1 - p)})
    return pd.DataFrame(rows)


def compare_to_g3b(ev6, pool6, ev3, pool3, splits=("dev", "test")) -> list[str]:
    """Empty list = this build reproduces the frozen G3b dev/test events AND pools exactly."""
    issues = []
    key = ["event_id", "kind", "link_isin", "url"]
    for sp in splits:
        a, b = set(ev6.loc[ev6["split"] == sp, "event_id"]), set(ev3.loc[ev3["split"] == sp, "event_id"])
        if a != b:
            issues.append(f"{sp}: event sets differ (only in G6: {len(a - b)}, only in G3b: {len(b - a)})")
        ka = set(pool6.loc[pool6["split"] == sp, key].itertuples(index=False, name=None))
        kb = set(pool3.loc[pool3["split"] == sp, key].itertuples(index=False, name=None))
        if ka != kb:
            issues.append(f"{sp}: pool rows differ (only in G6: {len(ka - kb)}, only in G3b: {len(kb - ka)})")
        if len(pool6[pool6["split"] == sp]) != len(pool3[pool3["split"] == sp]):
            issues.append(f"{sp}: pool row COUNTS differ (duplicate handling drifted)")
        m = ev6[ev6["split"] == sp].merge(ev3[ev3["split"] == sp], on="event_id", suffixes=("_6", "_3"))
        for c in ("n_own", "n_nbr"):
            if (m[f"{c}_6"] != m[f"{c}_3"]).any():
                issues.append(f"{sp}: {c} differs for {(m[f'{c}_6'] != m[f'{c}_3']).sum()} shared events")
    return issues


def url_overlap(pool: pd.DataFrame, earlier: str, later: str) -> float:
    """Share of `later`-split pool rows whose (link_isin, url) also appears in the `earlier` split's pools."""
    a = set(pool.loc[pool["split"] == earlier, ["link_isin", "url"]].itertuples(index=False, name=None))
    b = list(pool.loc[pool["split"] == later, ["link_isin", "url"]].itertuples(index=False, name=None))
    return float(np.mean([x in a for x in b])) if b else float("nan")