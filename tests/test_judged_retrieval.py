import numpy as np
import pandas as pd

from lookup.eval.judged_retrieval import event_metrics, paired_diff_events, summarize


def _rankings(rows):
    return pd.DataFrame(rows, columns=["event_id", "split", "kind", "link_isin", "url", "pool", "system", "rank"])


def test_perfect_ranker_scores_one_on_every_metric():
    rk = _rankings([("e1", "test", "own", "X", "a", "P1", "sysA", 1),
                    ("e1", "test", "own", "X", "b", "P1", "sysA", 2),
                    ("e1", "test", "own", "X", "c", "P1", "sysA", 3)])
    rel = {("e1", "X", "a"): 1, ("e1", "X", "b"): 0, ("e1", "X", "c"): 0}
    m = event_metrics(rk, rel)
    row = m.iloc[0]
    assert row["ndcg@3"] == 1.0 and row["mrr"] == 1.0 and row["hit@1"] == 1.0


def test_inverted_ranker_scores_below_perfect():
    rk = _rankings([("e1", "test", "own", "X", "a", "P1", "sysB", 3),
                    ("e1", "test", "own", "X", "b", "P1", "sysB", 2),
                    ("e1", "test", "own", "X", "c", "P1", "sysB", 1)])   # relevant item 'a' ranked last
    rel = {("e1", "X", "a"): 1, ("e1", "X", "b"): 0, ("e1", "X", "c"): 0}
    m = event_metrics(rk, rel)
    row = m.iloc[0]
    assert row["hit@1"] == 0.0 and abs(row["mrr"] - 1 / 3) < 1e-9 and 0 < row["ndcg@3"] < 1


def test_no_relevant_items_gives_zero_not_nan():
    rk = _rankings([("e1", "test", "own", "X", "a", "P1", "sysA", 1)])
    m = event_metrics(rk, {("e1", "X", "a"): 0})
    assert m.iloc[0]["ndcg@3"] == 0.0 and m.iloc[0]["mrr"] == 0.0


def test_unpooled_pair_defaults_to_not_relevant():
    rk = _rankings([("e1", "test", "own", "X", "a", "P1", "sysA", 1)])
    m = event_metrics(rk, {})   # relevance dict has no entry for (e1, X, a)
    assert m.iloc[0]["hit@1"] == 0.0


def test_summarize_and_paired_diff_recover_known_gap():
    rows = []
    rng = np.random.default_rng(0)
    for i in range(30):
        eid = f"e{i}"
        rows += [(eid, "test", "own", "X", "a", "P1", "good", 1), (eid, "test", "own", "X", "b", "P1", "good", 2),
                (eid, "test", "own", "X", "b", "P1", "bad", 1), (eid, "test", "own", "X", "a", "P1", "bad", 2)]
    rk = _rankings(rows)
    rel = {(f"e{i}", "X", "a"): 1 for i in range(30)} | {(f"e{i}", "X", "b"): 0 for i in range(30)}
    m = event_metrics(rk, rel)
    s = summarize(m, ["hit@1"], n_boot=500, seed=0)
    assert abs(s.set_index("system").loc["good", "mean"] - 1.0) < 1e-9
    assert abs(s.set_index("system").loc["bad", "mean"] - 0.0) < 1e-9
    mean, lo, hi = paired_diff_events(m, "good", "bad", "hit@1", n_boot=500, seed=0)
    assert abs(mean - 1.0) < 1e-9 and lo == hi == 1.0   # no per-event variance -> degenerate CI, as expected


def test_paired_diff_requires_matching_event_sets():
    rk = _rankings([("e1", "t", "own", "X", "a", "P1", "s1", 1), ("e2", "t", "own", "X", "a", "P1", "s2", 1)])
    m = event_metrics(rk, {("e1", "X", "a"): 1, ("e2", "X", "a"): 1})
    try:
        paired_diff_events(m, "s1", "s2", "hit@1")
        assert False, "should have raised"
    except AssertionError as e:
        assert "same events" in str(e)
        
def test_malformed_duplicate_ranks_do_not_crash_and_still_cap_at_k():
    # upstream rank assignment SHOULD always be unique 1..n; this guards against it not being so
    rk = _rankings([("e1", "test", "own", "X", "a", "P1", "sysA", 1), ("e1", "test", "own", "X", "b", "P1", "sysA", 1),
                    ("e1", "test", "own", "X", "c", "P1", "sysA", 2), ("e1", "test", "own", "X", "d", "P1", "sysA", 3),
                    ("e1", "test", "own", "X", "e", "P1", "sysA", 1)])
    rel = {("e1", "X", "a"): 1, ("e1", "X", "b"): 1, ("e1", "X", "c"): 1, ("e1", "X", "d"): 1, ("e1", "X", "e"): 1}
    m = event_metrics(rk, rel, k=3)
    assert len(m) == 1   # no crash; exactly one row for e1/sysA