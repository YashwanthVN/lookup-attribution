"""Temporal graph store. Everything a snapshot at day t contains is computable BEFORE day t's market open:
price features use closes strictly before t; correlation edges are refreshed monthly from returns strictly
before the refresh date; news is limited to (open_t - TTL, open_t]. Industry labels are never used."""
import warnings

import numpy as np
import pandas as pd

from lookup.graph.timeutil import open_ts, preopen_window


def _ns(x) -> int:
    return int(pd.Timestamp(x).as_unit("ns").value)


def knn_edges(S: np.ndarray, k: int):
    """Top-k out-neighbours per row (self excluded, NaN/-inf skipped). Returns (src, dst, weight)."""
    S = np.array(S, dtype=float)
    np.fill_diagonal(S, -np.inf)
    S[np.isnan(S)] = -np.inf
    k = min(k, S.shape[0] - 1)
    order = np.argsort(-S, axis=1, kind="stable")[:, :k]
    w = np.take_along_axis(S, order, 1).reshape(-1)
    ok = np.isfinite(w)
    src = np.repeat(np.arange(S.shape[0]), k)[ok]
    return src.astype(np.int64), order.reshape(-1)[ok].astype(np.int64), w[ok]


class TemporalGraphStore:
    def __init__(self, isins, x_text, close, volume, links, news_emb, cfg):
        """links: DataFrame[news_row, isin, ts (UTC), tone]; news_emb: (m, d) aligned with news_row."""
        self.isins = list(isins)
        self.n = len(self.isins)
        self.idx = {k: i for i, k in enumerate(self.isins)}
        self.cfg = cfg
        close = close.reindex(columns=self.isins).sort_index()
        volume = volume.reindex(index=close.index, columns=self.isins)
        self.dates = pd.DatetimeIndex(close.index).normalize()
        self._C = close.to_numpy(float)
        self._V = volume.to_numpy(float)
        R = np.vstack([np.full((1, self.n), np.nan), self._C[1:] / self._C[:-1] - 1])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self._R = R
            self._RES = R - np.nanmean(R, axis=1, keepdims=True)        # remove the daily cross-sectional mean
        self.x_text = np.asarray(x_text, dtype=np.float32)
        self.text_edges = knn_edges(self.x_text @ self.x_text.T, cfg["text_knn"])
        first = pd.Series(np.arange(len(self.dates)), index=self.dates).groupby(self.dates.to_period("M")).min()
        self.refresh_positions = first[first >= cfg["corr_min_periods"] + 1].to_numpy()
        self._corr_cache = {}

        L = links.copy()
        L["ci"] = L["isin"].map(self.idx)
        L = L.dropna(subset=["ci"]).sort_values("ts", kind="stable").reset_index(drop=True)
        self._ln_ts = L["ts"].astype("datetime64[ns]").astype("int64").to_numpy()
        self._ln_ci = L["ci"].astype(np.int64).to_numpy()
        self._ln_row = L["news_row"].astype(np.int64).to_numpy()
        self._ln_tone = L["tone"].astype(np.float32).to_numpy()
        self.news_emb = np.asarray(news_emb, dtype=np.float32)
        self._co_ts = {int(c): g.to_numpy() for c, g in pd.Series(self._ln_ts).groupby(self._ln_ci)}

    # ---- point-in-time company features (closes strictly before t) ----
    def price_features(self, t) -> np.ndarray:
        pos = int(self.dates.searchsorted(pd.Timestamp(t).normalize(), side="left"))
        n = self.n
        if pos < 3:
            return np.zeros((n, 6), dtype=np.float32)
        C, V, R = self._C[:pos], self._V[:pos], self._R[:pos]
        cols = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for k in (5, 20, 60):
                cols.append(C[-1] / C[-1 - k] - 1 if pos - 1 - k >= 0 else np.full(n, np.nan))
            for k in (20, 60):
                cols.append(np.nanstd(R[max(1, pos - k):], axis=0))
            cols.append(np.log1p(np.nanmean((C * V)[max(0, pos - 20):], axis=0)))
            F = np.stack(cols, axis=1)
            z = (F - np.nanmean(F, axis=0)) / (np.nanstd(F, axis=0) + 1e-9)
        return np.nan_to_num(np.clip(z, -5, 5), nan=0.0).astype(np.float32)

    # ---- monthly-refreshed correlation edges (returns strictly before the refresh date) ----
    def corr_edges(self, t):
        pos = int(self.dates.searchsorted(pd.Timestamp(t).normalize(), side="left"))
        j = int(np.searchsorted(self.refresh_positions, pos, side="right")) - 1
        if j < 0:
            e = np.zeros(0, dtype=np.int64)
            return e, e, np.zeros(0)
        r = int(self.refresh_positions[j])
        if r not in self._corr_cache:
            lo = max(1, r - self.cfg["corr_window"])
            C = pd.DataFrame(self._RES[lo:r]).corr(method="spearman", min_periods=self.cfg["corr_min_periods"]).to_numpy()
            self._corr_cache[r] = knn_edges(C, self.cfg["corr_knn"])
        return self._corr_cache[r]

    # ---- news ----
    def overnight_window(self, t):
        return preopen_window(t, self.dates)

    def count_news(self, ci: int, start, end) -> int:
        a = self._co_ts.get(int(ci))
        if a is None:
            return 0
        return int(np.searchsorted(a, _ns(end), "right") - np.searchsorted(a, _ns(start), "right"))

    def count_all(self, start, end) -> int:
        return int(np.searchsorted(self._ln_ts, _ns(end), "right") - np.searchsorted(self._ln_ts, _ns(start), "right"))

    def snapshot(self, t) -> dict:
        t = pd.Timestamp(t).normalize()
        asof = open_ts(t)
        lo = int(np.searchsorted(self._ln_ts, _ns(asof - pd.Timedelta(days=self.cfg["news_ttl_days"])), "right"))
        hi = int(np.searchsorted(self._ln_ts, _ns(asof), "right"))
        rows = self._ln_row[lo:hi]
        uniq, inv = np.unique(rows, return_inverse=True)
        return {
            "t": t, "asof": asof, "x_text": self.x_text, "x_price": self.price_features(t),
            "edges": {"similar_text": self.text_edges, "corr": self.corr_edges(t)},
            "news_x": self.news_emb[uniq], "news_local": inv.astype(np.int64),
            "news_company": self._ln_ci[lo:hi], "news_ts": self._ln_ts[lo:hi],
            "news_age_h": ((_ns(asof) - self._ln_ts[lo:hi]) / 3.6e12).astype(np.float32),
            "news_tone": self._ln_tone[lo:hi],
        }


def to_pyg(snap: dict):
    """Snapshot -> torch_geometric HeteroData. Raw hours/tone are NOT normalised here (do it in the model)."""
    import torch
    from torch_geometric.data import HeteroData
    d = HeteroData()
    d["company"].x = torch.tensor(np.concatenate([snap["x_text"], snap["x_price"]], axis=1), dtype=torch.float32)
    for name, (s, t_, w) in snap["edges"].items():
        d["company", name, "company"].edge_index = torch.tensor(np.stack([s, t_]), dtype=torch.long)
        d["company", name, "company"].edge_attr = torch.tensor(w, dtype=torch.float32).unsqueeze(1)
    d["news"].x = torch.tensor(snap["news_x"], dtype=torch.float32)
    d["news", "about", "company"].edge_index = torch.tensor(np.stack([snap["news_local"], snap["news_company"]]), dtype=torch.long)
    d["news", "about", "company"].edge_attr = torch.tensor(np.stack([snap["news_age_h"], snap["news_tone"]], axis=1), dtype=torch.float32)
    return d