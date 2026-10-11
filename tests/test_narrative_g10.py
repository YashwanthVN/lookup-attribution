import numpy as np
import pandas as pd
import pytest

from lookup.models.narrative_g10 import (alignment_auc, alignment_tables, analyze_fidelity, auc_mw, indices_to_mask,
                                         k_effective, mean_item_vector, random_choices, rank_agreement, top_k)


def test_k_effective_keeps_at_least_one_item_when_masking():
    assert k_effective(5, 1, "keep") == 1 and k_effective(5, 2, "mask") == 2
    assert k_effective(2, 2, "keep") == 2 and k_effective(2, 2, "mask") == 1       # mask never removes every item
    assert k_effective(1, 1, "keep") == 1 and k_effective(1, 1, "mask") == 0


def test_top_k_descending_with_index_tiebreak():
    assert top_k([0.1, 0.5, 0.5, 0.2], 2).tolist() == [1, 2]
    assert top_k([0.1, 0.5, 0.5, 0.2], 3).tolist() == [1, 2, 3]


def test_indices_to_mask_keep_vs_mask():
    assert indices_to_mask(5, np.array([1, 3]), "mask").tolist() == [1, 3]
    assert indices_to_mask(5, np.array([1, 3]), "keep").tolist() == [0, 2, 4]
    assert indices_to_mask(3, np.array([0, 1, 2]), "keep").tolist() == []           # keep-all masks nothing


def test_random_choices_shape_distinct_and_reproducible():
    a = random_choices(6, 2, 20, np.random.default_rng(1))
    b = random_choices(6, 2, 20, np.random.default_rng(1))
    assert a.shape == (20, 2) and np.array_equal(a, b)
    assert all(len(set(r)) == 2 for r in a) and a.min() >= 0 and a.max() < 6
    assert random_choices(4, 0, 5, np.random.default_rng(0)).shape == (5, 0)


def test_mean_item_vector_is_mean_over_all_train_items():
    items = [np.array([[1.0, 0.0], [3.0, 2.0]]), np.array([[5.0, 4.0]])]
    assert np.allclose(mean_item_vector(items), [3.0, 2.0]) and mean_item_vector(items).dtype == np.float32


def test_rank_agreement_identical_reversed_and_skips_small_events():
    att = [np.array([0.5, 0.3, 0.2]), np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.9, 0.1])]
    r = rank_agreement(att, att)
    assert r["n_events"] == 2 and r["spearman_mean"] == pytest.approx(1.0) and r["top1_agreement"] == 1.0
    rev = rank_agreement(att, [-a for a in att])
    assert rev["spearman_mean"] == pytest.approx(-1.0) and rev["top1_agreement"] == 0.0
    assert r["top1_chance"] == pytest.approx((1 / 3 + 1 / 4) / 2)


def _world(n=130, seed=0, S=5, draws=20):
    rng = np.random.default_rng(seed)
    y = np.array([1] * (n // 2) + [0] * (n - n // 2))
    right = lambda p: np.where(rng.random(n) < p, y, 1 - y).astype(float)
    P = {"full": np.vstack([right(0.8) for _ in range(S)])}
    for K in (1, 2):
        P[("attention", "keep", K)] = np.vstack([right(0.8) for _ in range(S)])               # keeps what matters
        P[("saliency", "keep", K)] = np.vstack([right(0.8) for _ in range(S)])
        P[("random", "keep", K)] = np.vstack([right(0.5) for _ in range(S * draws)])           # random keep loses it
        P[("attention", "mask", K)] = np.vstack([right(0.5) for _ in range(S)])               # masking top-K destroys it
        P[("saliency", "mask", K)] = np.vstack([right(0.5) for _ in range(S)])
        P[("random", "mask", K)] = np.vstack([right(0.8) for _ in range(S * draws)])           # random mask barely hurts
    return y, P


def test_analyze_fidelity_signs_roles_and_ci():
    y, P = _world()
    summ, con = analyze_fidelity(y, P, 400, 3, hidden=8, primary_hidden=8)
    c = con.set_index(["contrast", "K"])
    for src in ("attention", "saliency"):
        assert c.loc[(f"{src}: Fidelity+ gap vs random", 1), "diff"] > 0.15 and c.loc[(f"{src}: Fidelity+ gap vs random", 1), "lo"] > 0
        assert c.loc[(f"{src}: Fidelity- gap vs random", 1), "diff"] > 0.15 and c.loc[(f"{src}: Fidelity- gap vs random", 1), "lo"] > 0
    prim = con[con["role"] == "primary"]
    assert set(prim["contrast"]) == {"attention: Fidelity+ gap vs random", "attention: Fidelity- gap vs random"} and set(prim["K"]) == {1}
    assert (con[con["K"] == 2]["role"] == "secondary").all()
    s = summ.set_index(["K", "source"])
    assert s.loc[(1, "attention"), "gap_plus"] == pytest.approx(s.loc[(1, "attention"), "bal_keep"] - s.loc[(1, "random"), "bal_keep"])
    assert s.loc[(1, "attention"), "gap_minus"] == pytest.approx(s.loc[(1, "random"), "bal_mask"] - s.loc[(1, "attention"), "bal_mask"])
    assert summ[summ["source"] == "full"]["bal_keep"].iloc[0] == pytest.approx(0.8, abs=0.06)


def test_analyze_fidelity_non_primary_width_is_sensitivity_only():
    y, P = _world()
    _, con = analyze_fidelity(y, P, 100, 3, hidden=16, primary_hidden=8)
    assert (con["role"] == "sensitivity").all()


def test_analyze_fidelity_identical_sources_give_exactly_zero_contrast():
    y, P = _world()
    for K in (1, 2):
        P[("saliency", "keep", K)] = P[("attention", "keep", K)].copy()
        P[("saliency", "mask", K)] = P[("attention", "mask", K)].copy()
    _, con = analyze_fidelity(y, P, 200, 1)
    c = con[con["contrast"].str.startswith("attention - saliency")]
    assert (c["diff"] == 0).all() and (c["lo"] == 0).all() and (c["hi"] == 0).all()


def test_auc_mw_hand_computed_ties_and_degenerate():
    assert auc_mw([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == pytest.approx(0.75)
    assert auc_mw([1, 1, 1, 1], [0, 1, 0, 1]) == pytest.approx(0.5)                   # all tied
    assert np.isnan(auc_mw([1, 2], [1, 1]))


def _pairs(n_ev=40, per=6, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_ev):
        y = (rng.random(per) < 0.5).astype(int)
        y[0], y[1] = 1, 0                                                              # both classes in every event
        rows.append(pd.DataFrame({"event_id": f"e{e}", "y": y, "att_s0": y + rng.normal(0, 0.7, per), "att_s1": y + rng.normal(0, 0.7, per),
                                  "noise": rng.normal(size=per)}))
    return pd.concat(rows, ignore_index=True)


def test_alignment_auc_informative_vs_noise_and_seed_mean():
    df = _pairs()
    res = alignment_auc(df, {"attention": ["att_s0", "att_s1"], "noise": ["noise"]}, 150, 2)
    direct = np.mean([auc_mw(df["att_s0"], df["y"]), auc_mw(df["att_s1"], df["y"])])
    assert res["point_pooled"]["attention"] == pytest.approx(direct)
    assert res["point_pooled"]["attention"] > 0.75 and abs(res["point_pooled"]["noise"] - 0.5) < 0.12
    summ, con = alignment_tables(res, ["noise"], "attention")
    assert set(summ["kind"]) == {"pooled", "within"} and set(con["kind"]) == {"pooled", "within"}
    c = con[con["kind"] == "pooled"].iloc[0]
    assert c["diff"] > 0.2 and c["lo"] > 0 and c["frac_boot_gt0"] > 0.95
    s = summ[(summ["kind"] == "pooled") & (summ["system"] == "attention")].iloc[0]
    assert s["lo"] < s["auc"] < s["hi"]


# ---------------- torch glue (auto-skipped where torch is absent) ----------------
def _tiny():
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    class Quad(nn.Module):
        """logit = sum_i (items_i . v)^2 -> d logit / d item_i = 2 (items_i . v) v, so ||grad_i|| is proportional to |items_i . v|."""

        def __init__(self, v):
            super().__init__()
            self.v = torch.tensor(v)

        def forward(self, q, items):
            z = items @ self.v
            return (z ** 2).sum() - 1.0, torch.softmax(z.abs(), dim=0)

    return torch, Quad


def test_saliency_scores_match_hand_computed_gradient_norms():
    torch, Quad = _tiny()
    from lookup.models.narrative_g10 import saliency_scores
    v = np.array([1.0, 2.0], dtype=np.float32)
    items = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-3.0, 0.5]])
    s = saliency_scores(Quad(v), torch.zeros(1), items)
    z = items.numpy() @ v
    assert np.allclose(s, 2 * np.abs(z) * np.linalg.norm(v), atol=1e-5)


def test_fidelity_run_invariants_and_shapes():
    torch, Quad = _tiny()
    from lookup.models.narrative_g10 import fidelity_run
    rng_np = np.random.default_rng(0)
    recs = [{"q": torch.zeros(1), "items": torch.tensor(rng_np.normal(size=(n, 2)).astype(np.float32)), "label": 1, "event_id": f"e{i}"}
            for i, n in enumerate([2, 3, 5, 2, 4])]
    model = Quad(np.array([1.0, -1.0], dtype=np.float32))
    out = fidelity_run(model, recs, np.zeros(2, dtype=np.float32), np.random.default_rng(1), K_list=(1, 2), draws=7)
    assert out["full"].shape == (5,) and out[("random", "mask", 2)].shape == (7, 5) and out[("attention", "keep", 1)].shape == (5,)
    assert out["_keff"][("mask", 2)].tolist() == [1, 2, 2, 1, 2] and out["_keff"][("keep", 2)].tolist() == [2, 2, 2, 2, 2]
    for i in (0, 3):                                                                   # n=2 events: keep-top-2 masks nothing -> equals full
        assert out[("attention", "keep", 2)][i] == out["full"][i] and out[("saliency", "keep", 2)][i] == out["full"][i]
        assert (out[("random", "keep", 2)][:, i] == out["full"][i]).all()
    assert len(out["_att"]) == 5 and all(abs(w.sum() - 1) < 1e-6 for w in out["_att"])


def test_build_alignment_frame_joins_labels_scores_and_weights_and_fails_loudly():
    from lookup.models.narrative_g10 import build_alignment_frame
    metas = [{"event_id": "e1", "link_isin": np.array(["A", "A", "B"], dtype=object), "url": np.array(["u0", "u1", "u2"], dtype=object)},
             {"event_id": "e2", "link_isin": np.array(["A", "B"], dtype=object), "url": np.array(["v0", "v1"], dtype=object)}]
    judge = pd.DataFrame({"event_id": ["e1", "e1", "e2"], "link_isin": ["A", "B", "A"], "url": ["u0", "u2", "v0"], "relevant": [1, 0, 1]})
    rk = pd.concat([pd.DataFrame({"event_id": [m["event_id"]] * len(m["url"]), "link_isin": m["link_isin"], "url": m["url"], "system": b,
                                  "score": np.arange(len(m["url"]), dtype=float), "pool": "P2"}) for m in metas for b in ("bm25", "dense")])
    w = {(8, 0): [np.array([0.2, 0.3, 0.5]), np.array([0.6, 0.4])]}
    df, groups = build_alignment_frame(judge, rk, metas, w, ["bm25", "dense"])
    assert len(df) == 3 and df["y"].tolist() == [1, 0, 1]
    assert df["att_h8_s0"].tolist() == [0.2, 0.5, 0.6] and df["attxn_h8_s0"].tolist() == pytest.approx([0.6, 1.5, 1.2])
    assert groups["attention_h8"] == ["att_h8_s0"] and groups["bm25"] == ["bm25"] and groups["attention_h8_xn"] == ["attxn_h8_s0"]
    with pytest.raises(ValueError):
        build_alignment_frame(judge, rk[rk["url"] != "u2"], metas, w, ["bm25", "dense"])         # a judged pair has no baseline score
    with pytest.raises(ValueError):
        build_alignment_frame(judge.assign(url=["u0", "zzz", "v0"]), rk, metas, w, ["bm25", "dense"])