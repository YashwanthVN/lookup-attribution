import numpy as np
import pandas as pd
import pytest

from lookup.graph.pools import (LinkIndex, attach_sign_labels, build_pools, class_balance, compare_to_g3b,
                                excluded_days, url_overlap, window_bounds, wilson)
from lookup.graph.timeutil import OPEN, preopen_window

DATES = pd.bdate_range("2024-01-01", periods=40)
ISINS = ["A", "B", "C", "D"]
T = pd.Timestamp("2024-01-10")            # a Wednesday
OPEN_T = T + OPEN


class FakeStore:
    """Only the attributes build_pools/window_bounds actually use."""

    def __init__(self, text_pairs=(), corr_pairs=()):
        self.isins = list(ISINS)
        self.n = len(ISINS)
        self.idx = {k: i for i, k in enumerate(self.isins)}
        self.dates = DATES
        s, d = (zip(*text_pairs) if text_pairs else ((), ()))
        self.text_edges = (np.array(s, dtype=np.int64), np.array(d, dtype=np.int64), np.ones(len(s)))
        self._corr = corr_pairs

    def corr_edges(self, t):
        s, d = (zip(*self._corr) if self._corr else ((), ()))
        return np.array(s, dtype=np.int64), np.array(d, dtype=np.int64), np.ones(len(s))

    def overnight_window(self, t):
        return preopen_window(t, self.dates)


def _L(rows):
    df = pd.DataFrame(rows, columns=["isin", "date"])
    df["url"] = [f"u{i}" for i in range(len(df))]
    df["title"], df["domain"], df["tone"] = "t", "d.com", 0.0
    return df


def _ev(isin="A", split="train", date=T):
    return pd.DataFrame({"isin": [isin], "date": [date], "split": [split]})


def test_window_is_half_open_and_exactly_72h():
    store = FakeStore()
    (start, end), open_t = window_bounds(store, T, "h72")
    assert end == open_t == OPEN_T and end - start == pd.Timedelta(hours=72)
    idx = LinkIndex(_L([("A", start), ("A", start + pd.Timedelta(seconds=1)), ("A", end),
                       ("A", end + pd.Timedelta(seconds=1))]))
    got = idx.L.loc[idx.links_in("A", start, end), "url"].tolist()
    assert len(got) == 2                                   # start excluded, end included, post-open excluded


def test_pool_membership_and_no_post_open_leakage():
    store = FakeStore(text_pairs=[(0, 1)])                 # A's neighbour = B
    h = pd.Timedelta(hours=1)
    L = _L([("A", OPEN_T - 5 * h), ("A", OPEN_T - 30 * h),      # own, inside h72
            ("A", OPEN_T + h),                                   # own but AFTER open -> excluded
            ("A", OPEN_T - 100 * h),                             # own but older than 72h -> excluded
            ("B", OPEN_T - 2 * h),                               # neighbour -> nbr
            ("C", OPEN_T - 2 * h)])                              # not a neighbour -> absent
    ev6, pool = build_pools(store, LinkIndex(L), _ev())
    assert len(ev6) == 1 and ev6.loc[0, "n_own"] == 2 and ev6.loc[0, "n_nbr"] == 1
    assert (pool["kind"] == "own").sum() == 2 and (pool["kind"] == "nbr").sum() == 1
    assert set(pool["link_isin"]) == {"A", "B"}
    assert (pool["hours_before_open"] >= 0).all() and (pool["hours_before_open"] < 72).all()
    assert pool.loc[pool["kind"] == "own", "link_isin"].eq("A").all()


def test_min_own_filter_drops_single_candidate_events():
    store = FakeStore()
    L = _L([("A", OPEN_T - pd.Timedelta(hours=3))])
    ev6, pool = build_pools(store, LinkIndex(L), _ev())
    assert ev6.empty and pool.empty
    ev6b, _ = build_pools(store, LinkIndex(L), _ev(), min_own=1)
    assert len(ev6b) == 1


def test_correlation_neighbours_are_included_and_self_loops_are_not():
    store = FakeStore(text_pairs=[(0, 0)], corr_pairs=[(0, 2)])     # injected self-loop + corr neighbour C
    h = pd.Timedelta(hours=1)
    L = _L([("A", OPEN_T - 2 * h), ("A", OPEN_T - 3 * h), ("C", OPEN_T - 4 * h)])
    _, pool = build_pools(store, LinkIndex(L), _ev())
    nbr = pool[pool["kind"] == "nbr"]
    assert set(nbr["link_isin"]) == {"C"}                   # C via correlation edge; A never its own neighbour


def test_excluded_days_cluster_and_gap():
    d1, d2 = pd.Timestamp("2024-01-05"), pd.Timestamp("2024-01-08")
    ev_all = pd.DataFrame({"date": [d1] * 30 + [d2] * 2, "isin": "A"})
    gaps = pd.DataFrame({"date": [pd.Timestamp("2024-01-09"), pd.Timestamp("2024-01-10")], "gap": [True, False]})
    excl = excluded_days(ev_all, gaps, cluster_thresh=30)
    assert excl == {d1, pd.Timestamp("2024-01-09")}
    assert excluded_days(ev_all, None, 30) == {d1}


def _ar(vals):
    return pd.DataFrame({"date": [T + pd.Timedelta(days=i) for i in range(len(vals))],
                         "isin": "A", "ar": vals, "z": [3.0] * len(vals)})


def _events(n):
    return pd.DataFrame({"date": [T + pd.Timedelta(days=i) for i in range(n)], "isin": "A", "split": "train"})


def test_labels_sign_and_order_preserved():
    out = attach_sign_labels(_events(3), _ar([0.05, -0.04, 0.03]))
    assert out["label"].tolist() == [1, 0, 1] and out["date"].is_monotonic_increasing


def test_labels_tolerate_existing_ar_column_if_consistent_and_reject_if_not():
    ev = _events(2).assign(ar=[0.05, -0.04], z=[9.9, 9.9])        # real events.csv already carries ar and z
    out = attach_sign_labels(ev, _ar([0.05, -0.04]))
    assert out["label"].tolist() == [1, 0] and (out["z"] == 3.0).all()   # z now from abnormal_returns
    with pytest.raises(SystemExit):
        attach_sign_labels(ev.assign(ar=[0.05, 0.04]), _ar([0.05, -0.04]))


def test_labels_fail_loudly_on_drift():
    with pytest.raises(SystemExit):
        attach_sign_labels(_events(3), _ar([0.05, -0.04]))               # third event has no match
    with pytest.raises(SystemExit):
        attach_sign_labels(_events(2), _ar([0.05, 0.0]))                 # exactly zero -> undefined sign
    dup = pd.concat([_ar([0.05, -0.04]), _ar([0.05, -0.04])])
    with pytest.raises(SystemExit):
        attach_sign_labels(_events(2), dup)


def test_wilson_and_class_balance_flags():
    lo, hi = wilson(8, 10)
    assert abs(lo - 0.49) < 0.005 and abs(hi - 0.943) < 0.005
    ev = pd.DataFrame({"split": ["train"] * 100 + ["dev"] * 100,
                       "label": [1] * 58 + [0] * 42 + [1] * 70 + [0] * 30})
    cb = class_balance(ev).set_index("split")
    assert abs(cb.loc["train", "dev_pts"] - 8) < 1e-9
    assert not cb.loc["train", "exceeds_10pt"] and cb.loc["train", "exceeds_5pt"]
    assert cb.loc["dev", "exceeds_10pt"] and abs(cb.loc["dev", "majority_class_acc"] - 0.70) < 1e-9


def _g3b_pair():
    ev = pd.DataFrame({"event_id": ["e1", "e2"], "split": ["dev", "test"], "n_own": [2, 3], "n_nbr": [1, 0]})
    pool = pd.DataFrame({"event_id": ["e1", "e1", "e1", "e2"], "split": ["dev"] * 3 + ["test"],
                         "kind": ["own", "own", "nbr", "own"], "link_isin": ["A", "A", "B", "C"],
                         "url": ["u1", "u2", "u3", "u4"]})
    return ev, pool


def test_compare_to_g3b_detects_every_kind_of_drift():
    ev, pool = _g3b_pair()
    assert compare_to_g3b(ev, pool, ev, pool) == []
    assert compare_to_g3b(ev, pool.iloc[1:], ev, pool)                                  # dropped a pool row
    assert compare_to_g3b(ev.iloc[:1], pool, ev, pool)                                  # missing event
    assert compare_to_g3b(ev.assign(n_nbr=[2, 0]), pool, ev, pool)                      # count drift
    assert compare_to_g3b(ev, pd.concat([pool, pool.iloc[[0]]]), ev, pool)              # duplicate row


def test_url_overlap():
    pool = pd.DataFrame({"split": ["train", "train", "dev", "dev", "dev"], "link_isin": "A",
                         "url": ["x", "y", "x", "z", "w"]})
    assert abs(url_overlap(pool, "train", "dev") - 1 / 3) < 1e-9
    assert np.isnan(url_overlap(pool, "train", "test"))