import numpy as np
import pandas as pd
import pytest

from lookup.graph.store import TemporalGraphStore, knn_edges, to_pyg
from lookup.graph.timeutil import CLOSE, OPEN, preopen_window

CFG = {"text_knn": 3, "corr_knn": 3, "corr_min_periods": 60, "corr_window": 120, "news_ttl_days": 7}
DATES = pd.bdate_range("2023-01-02", periods=400)
ISINS = [f"I{i}" for i in range(8)]


def _prices(seed=0):
    rng = np.random.default_rng(seed)
    close = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, .01, (len(DATES), 8)), axis=0), index=DATES, columns=ISINS)
    vol = pd.DataFrame(rng.integers(1000, 5000, close.shape).astype(float), index=DATES, columns=ISINS)
    return close, vol


def _store(close=None, vol=None, links=None, seed=0):
    rng = np.random.default_rng(seed)
    c, v = _prices(seed)
    close = c if close is None else close
    vol = v if vol is None else vol
    x = rng.normal(size=(8, 6))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    if links is None:
        links = pd.DataFrame({"news_row": [0], "isin": ["I0"], "ts": [pd.Timestamp("2023-06-01 05:00")], "tone": [0.0]})
    return TemporalGraphStore(ISINS, x, close, vol, links, rng.normal(size=(50, 4)), CFG)


def test_preopen_window_spans_weekend_and_excludes_same_day():
    mon = pd.Timestamp("2023-03-06")
    start, end = preopen_window(mon, DATES)
    assert start == pd.Timestamp("2023-03-03") + CLOSE and end == mon + OPEN


def test_price_features_ignore_day_t_and_later():
    close, vol = _prices()
    t = DATES[300]
    a = _store(close, vol).price_features(t)
    c2, v2 = close.copy(), vol.copy()
    c2.iloc[300:] *= 7.0            # perturb day t itself and the future
    v2.iloc[300:] *= 7.0
    b = _store(c2, v2).price_features(t)
    assert np.allclose(a, b)
    c3 = close.copy()
    c3.iloc[299] *= 1.5             # perturb the last known close -> features must change
    assert not np.allclose(a, _store(c3, vol).price_features(t))


def test_corr_edges_use_only_returns_before_refresh_date():
    close, vol = _prices()
    s1 = _store(close, vol)
    t = DATES[350]
    pos = 350
    r = int(s1.refresh_positions[np.searchsorted(s1.refresh_positions, pos, side="right") - 1])
    e1 = s1.corr_edges(t)
    c2 = close.copy()
    c2.iloc[r:] = np.random.default_rng(9).normal(100, 5, c2.iloc[r:].shape)   # rewrite everything from refresh date on
    e2 = _store(c2, vol).corr_edges(t)
    assert all(np.array_equal(x, y) for x, y in zip(e1, e2))
    c3 = close.copy()
    c3.iloc[r - 100:r] = np.random.default_rng(7).normal(100, 5, c3.iloc[r - 100:r].shape)  # rewrite the past window
    e3 = _store(c3, vol).corr_edges(t)
    assert not all(np.array_equal(x, y) for x, y in zip(e1, e3))


def test_news_snapshot_window_and_ttl():
    t = DATES[200]
    asof = t.normalize() + OPEN
    ts = [asof + pd.Timedelta(seconds=1),          # after open  -> excluded
          asof,                                    # exactly at open -> included
          asof - pd.Timedelta(days=6),             # inside TTL -> included
          asof - pd.Timedelta(days=8)]             # expired -> excluded
    links = pd.DataFrame({"news_row": [0, 1, 2, 3], "isin": ["I0"] * 4, "ts": ts, "tone": [0.1, 0.2, 0.3, 0.4]})
    snap = _store(links=links).snapshot(t)
    assert np.allclose(sorted(snap["news_tone"]), [0.2, 0.3], atol=1e-6)
    assert (snap["news_age_h"] >= 0).all()


def test_overnight_counts_include_weekend_exclude_intraday():
    mon = pd.Timestamp("2023-03-06")
    ts = [pd.Timestamp("2023-03-04 08:00"),        # Saturday -> counted
          pd.Timestamp("2023-03-03 09:00"),        # Friday, before close -> not counted
          pd.Timestamp("2023-03-03 11:00"),        # Friday, after close  -> counted
          pd.Timestamp("2023-03-06 05:00")]        # Monday after open    -> not counted
    links = pd.DataFrame({"news_row": range(4), "isin": ["I0"] * 4, "ts": ts, "tone": 0.0})
    s = _store(links=links)
    start, end = s.overnight_window(mon)
    assert s.count_news(0, start, end) == 2


def test_knn_edges_no_self_loops_and_degree():
    S = np.random.default_rng(0).random((8, 8))
    s, d, w = knn_edges(S, 3)
    assert not (s == d).any() and np.bincount(s, minlength=8).tolist() == [3] * 8
    S2 = S.copy()
    S2[0, 1:] = np.nan
    assert (knn_edges(S2, 3)[0] == 0).sum() == 0     # a row with no valid scores yields no edges


def test_to_pyg_shapes():
    pytest.importorskip("torch_geometric")
    snap = _store().snapshot(DATES[300])
    d = to_pyg(snap)
    assert d["company"].x.shape == (8, 6 + 6)
    assert d["news", "about", "company"].edge_index.shape[0] == 2