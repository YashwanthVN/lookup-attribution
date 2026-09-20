import numpy as np
import pandas as pd

from lookup.baselines.peers import rrf, s_bm25, s_nse, s_random, s_retcorr
from lookup.eval.peers import evaluate, peer_split, per_target_metrics, rank_order


def test_metrics_hand_computed():
    gold = np.array([False, True, False, True, False])
    m = per_target_metrics(np.argsort(-np.array([0.1, 0.9, 0.5, 0.8, 0.2])), gold)   # rel = T T F F F
    assert m["hit@5"] == 1 and m["mrr"] == 1 and m["rprec"] == 1 and abs(m["ndcg@5"] - 1) < 1e-9
    m2 = per_target_metrics(np.array([0, 1, 2, 3, 4]), gold)                          # rel = F T F T F
    assert abs(m2["mrr"] - 0.5) < 1e-9 and abs(m2["rprec"] - 0.5) < 1e-9
    assert abs(m2["ndcg@5"] - (1 / np.log2(3) + 1 / np.log2(5)) / (1 + 1 / np.log2(3))) < 1e-9


def test_ties_are_random_not_index_ordered():
    s = np.zeros(50)
    assert not np.array_equal(rank_order(s, np.random.default_rng(0)), rank_order(s, np.random.default_rng(1)))


def test_oracle_scores_one_and_singletons_skipped():
    groups = np.array(["a", "a", "b", "b", "b", "c"])       # 'c' is a singleton
    S = (groups[:, None] == groups[None, :]).astype(float)
    df = evaluate(S, groups)
    assert len(df) == 5
    assert (df[["hit@5", "ndcg@5", "mrr", "rprec"]] == 1).all().all()


def test_random_is_far_below_oracle():
    groups = np.repeat(np.arange(40), 5)                     # 200 companies, groups of 5
    df = evaluate(s_random(200), groups)
    assert df["hit@10"].mean() < 0.3 and df["rprec"].mean() < 0.1


def test_bm25_prefers_shared_vocabulary_and_shape():
    texts = ["electric vehicles battery cells manufacturing", "battery cells for electric vehicles",
             "retail banking loans deposits", "banking deposits and loans for retail customers"]
    S = s_bm25(texts)
    assert S.shape == (4, 4)
    assert S[0, 1] > S[0, 2] and S[2, 3] > S[2, 0]


def test_retcorr_uses_train_window_only_and_ranks_comovers():
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2023-01-02", periods=400)
    f = rng.normal(size=400)
    x = {"A": f + rng.normal(scale=.3, size=400), "B": f + rng.normal(scale=.3, size=400), "C": rng.normal(size=400)}
    ar = pd.concat([pd.DataFrame({"date": dates, "isin": k, "ar": v}) for k, v in x.items()])
    C = s_retcorr(ar, ["A", "B", "C"], pd.Timestamp("2024-06-30"), min_periods=100)
    assert C[0, 1] > C[0, 2]
    C_short = s_retcorr(ar, ["A", "B", "C"], pd.Timestamp("2023-01-31"), min_periods=100)
    assert (C_short == -1).all()                            # too little train data -> NaN -> -1


def test_rrf_shape_and_peer_split_deterministic():
    M = np.random.default_rng(0).random((6, 6))
    assert rrf([M, M.T]).shape == (6, 6)
    ids = [f"INE{i:09d}" for i in range(500)]
    sp = [peer_split(i) for i in ids]
    assert sp == [peer_split(i) for i in ids] and 0.12 < sp.count("test") / 500 < 0.28
    assert s_nse(np.array(["x", "y", "x"]))[0, 2] == 1