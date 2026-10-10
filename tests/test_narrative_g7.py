import numpy as np
import pandas as pd
import pytest

from lookup.eval.judged_retrieval import event_metrics
from lookup.models.narrative_g7 import (_rank_desc, candidate_set_issues, condense, judged_coverage, judged_keys,
                                        own_share_per_event, random_weights, rankings_from_weights, seed_mean, seed_spread)


def meta(eid, kinds, tag=None):
    n = len(kinds)
    return {"event_id": eid, "kind": np.array(kinds, dtype=object), "link_isin": np.array(["A" if k == "own" else "B" for k in kinds], dtype=object),
            "url": np.array([f"{eid}-u{i}" for i in range(n)], dtype=object)}


def test_rank_desc_descending_with_deterministic_tiebreak():
    w = np.array([0.1, 0.5, 0.5, 0.2])
    assert _rank_desc(w, np.arange(4)).tolist() == [4, 1, 2, 3]              # tie between items 1 and 2 -> lower index first


def test_rankings_schema_p1_is_own_only_and_reranked_from_same_weights():
    m = meta("e1", ["own", "nbr", "own", "nbr", "own"])
    w = [np.array([0.2, 0.9, 0.5, 0.1, 0.3])]
    r = rankings_from_weights(w, [m], "attention_h8_s0")
    assert list(r.columns) == ["event_id", "split", "kind", "link_isin", "url", "pool", "system", "score", "rank"]
    p2, p1 = r[r.pool == "P2"].sort_values("rank"), r[r.pool == "P1"].sort_values("rank")
    assert p2["url"].tolist() == ["e1-u1", "e1-u2", "e1-u4", "e1-u0", "e1-u3"] and p2["rank"].tolist() == [1, 2, 3, 4, 5]
    assert p1["url"].tolist() == ["e1-u2", "e1-u4", "e1-u0"] and (p1["kind"] == "own").all() and p1["rank"].tolist() == [1, 2, 3]
    assert (r["system"] == "attention_h8_s0").all() and (r["split"] == "test").all()


def test_rankings_reject_misaligned_weights():
    with pytest.raises(ValueError):
        rankings_from_weights([np.ones(3)], [meta("e1", ["own", "own"])], "x")


def test_candidate_set_issues_detects_missing_extra_and_swapped_items():
    ms = [meta("e1", ["own", "own", "nbr"]), meta("e2", ["own", "own"])]
    att = rankings_from_weights([np.arange(3.0), np.arange(2.0)], ms, "att")
    base = rankings_from_weights([np.arange(3.0), np.arange(2.0)], ms, "bm25")
    assert candidate_set_issues(att, base) == []
    assert candidate_set_issues(att[att.url != "e1-u2"], base)                      # an item dropped
    swapped = att.copy()
    swapped.loc[swapped.url == "e2-u0", "url"] = "other"
    assert candidate_set_issues(swapped, base)
    assert candidate_set_issues(att[att.event_id != "e2"], base)                    # an event missing


def test_judged_coverage_by_pool_and_kind():
    m = meta("e1", ["own", "own", "nbr", "nbr"])
    r = rankings_from_weights([np.array([0.9, 0.8, 0.7, 0.6])], [m], "att")
    judged = {("e1", "A", "e1-u0"), ("e1", "B", "e1-u2")}                           # u0 own judged; u2 nbr judged; u1 own, u3 nbr not
    cov = judged_coverage(r, judged, k=3).set_index("pool")
    assert cov.loc["P2", "judged_share"] == pytest.approx(2 / 3)                    # top3 = u0,u1,u2 -> u0,u2 judged
    assert cov.loc["P2", "judged_share_own"] == pytest.approx(0.5) and cov.loc["P2", "judged_share_nbr"] == pytest.approx(1.0)
    assert cov.loc["P1", "judged_share"] == pytest.approx(0.5)                      # own top = u0,u1


def test_condense_drops_unjudged_and_reranks_contiguously():
    m = meta("e1", ["own", "own", "nbr", "nbr"])
    r = rankings_from_weights([np.array([0.9, 0.8, 0.7, 0.6])], [m], "att")
    judged = {("e1", "B", "e1-u2"), ("e1", "A", "e1-u1")}
    c = condense(r[r.pool == "P2"], judged).sort_values("rank")
    assert c["url"].tolist() == ["e1-u1", "e1-u2"] and c["rank"].tolist() == [1, 2]


def test_event_metrics_unjudged_counts_as_not_relevant_hand_computed():
    m = meta("e1", ["own", "own", "own", "nbr"])
    rel = {("e1", "A", "e1-u1"): 1}                                                 # only u1 is relevant
    top_rel = rankings_from_weights([np.array([0.1, 0.9, 0.2, 0.3])], [m], "good")  # u1 first
    miss = rankings_from_weights([np.array([0.9, 0.1, 0.8, 0.7])], [m], "bad")      # u1 ranked last of the top... rank 4 -> outside top3
    mm = event_metrics(pd.concat([top_rel, miss]), rel, pool="P2", k=3).set_index("system")
    assert mm.loc["good", "ndcg@3"] == pytest.approx(1.0) and mm.loc["good", "hit@1"] == 1.0
    assert mm.loc["bad", "ndcg@3"] == 0.0 and mm.loc["bad", "mrr"] == 0.0


def test_seed_mean_and_spread():
    mm = pd.DataFrame({"event_id": ["e1", "e2"] * 2, "system": ["a_h8_s0"] * 2 + ["a_h8_s1"] * 2,
                       "ndcg@3": [1.0, 0.0, 0.0, 0.0], "mrr": [1.0, 0.5, 0.5, 0.5], "hit@1": [1.0, 0.0, 0.0, 0.0], "n_pos": [1, 1, 1, 1]})
    sm = seed_mean(mm).set_index("event_id")
    assert (sm["system"] == "a_h8").all() and sm.loc["e1", "ndcg@3"] == 0.5 and sm.loc["e2", "mrr"] == 0.5
    sp = seed_spread(mm, ["ndcg@3"])
    assert sp[("ndcg@3", "min")].iloc[0] == 0.0 and sp[("ndcg@3", "max")].iloc[0] == 0.5


def test_own_share_per_event_and_random_weights_reproducible():
    m = meta("e1", ["own", "nbr", "own", "nbr"])
    r = rankings_from_weights([np.array([0.9, 0.8, 0.7, 0.1])], [m], "att")          # top3 = own,nbr,own
    assert own_share_per_event(r).iloc[0]["own_share"] == pytest.approx(2 / 3)
    a, b = random_weights([m], 5), random_weights([m], 5)
    assert np.array_equal(a[0], b[0]) and not np.array_equal(a[0], random_weights([m], 6)[0])


def test_judged_keys():
    assert judged_keys({("e", "A", "u"): 1}) == {("e", "A", "u")}


def test_collect_attention_weights_alignment(tmp_path):
    torch = pytest.importorskip("torch")
    from lookup.models.narrative_g7 import collect_attention_weights
    from lookup.models.narrative_train import run_one

    def toy(n, seed):
        r = np.random.default_rng(seed)
        out = []
        for i in range(n):
            lab = int(r.random() < 0.5)
            items = r.normal(size=(5, 6)).astype(np.float32)
            items[0, 0] = 3.0 if lab else -3.0
            out.append({"q": torch.tensor(r.normal(scale=0.1, size=3).astype(np.float32)), "items": torch.tensor(items),
                        "label": lab, "event_id": f"e{seed}_{i}"})
        return out

    tc = {"dropout": 0.0, "lr": 0.05, "wd": 0.0, "epochs": 20, "eval_every": 5, "patience": 3}
    train, dev = toy(40, 1), toy(20, 2)
    runs = pd.DataFrame([run_one("attention", 4, s, train, dev, tc, 20, tmp_path) for s in (0, 1)])
    ws = collect_attention_weights(runs, dev)
    assert set(ws) == {(4, 0), (4, 1)} and len(ws[(4, 0)]) == 20
    assert all(abs(w.sum() - 1) < 1e-6 and len(w) == 5 for w in ws[(4, 1)])