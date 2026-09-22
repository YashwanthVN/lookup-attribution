import numpy as np
import pandas as pd

from lookup.eval.retrieval import bm25_scores, pool_pairs, rank_desc


def test_bm25_prefers_documents_sharing_query_terms():
    q = ["tata motors electric vehicles"] * 3
    d = ["Tata Motors launches new electric vehicles", "Infosys wins cloud deal", "Vehicles recalled by regulator"]
    s = bm25_scores(q, d)
    assert s[0] > s[2] > s[1] == 0.0


def test_rank_desc_orders_within_group_and_breaks_ties_randomly():
    df = pd.DataFrame({"g": ["a"] * 4 + ["b"] * 3, "s": [3.0, 1.0, 2.0, 0.0, 5.0, 5.0, 1.0]})
    r = rank_desc(df, "g", "s")
    assert r.tolist()[:4] == [1, 3, 2, 4] and sorted(r.tolist()[4:]) == [1, 2, 3] and r[6] == 3
    tied = pd.DataFrame({"g": ["a"] * 50, "s": 0.0})
    assert not np.array_equal(rank_desc(tied, "g", "s", 0).to_numpy(), rank_desc(tied, "g", "s", 1).to_numpy())
    assert sorted(rank_desc(tied, "g", "s", 0).tolist()) == list(range(1, 51))


def test_pool_pairs_is_union_of_top_depth_and_blind():
    rk = pd.DataFrame({"event_id": ["e"] * 6, "split": "test", "kind": "own", "link_isin": "X",
                       "url": list("abcdef"), "system": ["s1"] * 3 + ["s2"] * 3, "rank": [1, 2, 3, 1, 2, 3]})
    rk.loc[[2, 5], "url"] = ["c", "a"]                       # s1 ranks a,b,c ; s2 ranks d,e,a
    p = pool_pairs(rk, depth=2)
    assert sorted(p["url"]) == ["a", "b", "d", "e"] and "system" not in p.columns