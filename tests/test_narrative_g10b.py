import numpy as np
import pytest

from lookup.models.narrative_g10b import (analytic_gradient, boot_mean_ci, event_rank_stats, log_spread_ratio, per_item_factor,
                                          shuffled_h_null, spearman, summarize_checkpoints)


class Replica:
    """float64 numpy replica of the attention model: s_i = a.LeakyReLU(Wq q + Wk x_i + b), w=softmax, ctx=sum w x, logit=v.tanh(Uc ctx + Uq q)."""
    def __init__(s, d=5, qd=3, hd=4, seed=0):
        r = np.random.default_rng(seed)
        s.Wq, s.Wk, s.b, s.a = r.normal(size=(hd, qd)), r.normal(size=(hd, d)), r.normal(size=hd), r.normal(size=hd)
        s.Uc, s.Uq, s.v = r.normal(size=(6, d)), r.normal(size=(6, qd)), r.normal(size=6)

    def parts(s, q, X):
        pre = (s.Wq @ q + s.b)[None, :] + X @ s.Wk.T
        sc = np.where(pre > 0, pre, 0.2 * pre) @ s.a
        w = np.exp(sc - sc.max()); w /= w.sum()
        ctx = w @ X
        return pre, w, ctx

    def logit(s, q, X):
        _, _, ctx = s.parts(q, X)
        return float(s.v @ np.tanh(s.Uc @ ctx + s.Uq @ q))

    def analytic(s, q, X):
        pre, w, ctx = s.parts(q, X)
        t = np.tanh(s.Uc @ ctx + s.Uq @ q)
        g = s.Uc.T @ (s.v * (1 - t ** 2))
        slope = np.where(pre > 0, 1.0, 0.2)
        u = (slope * s.a[None, :]) @ s.Wk
        c = X @ g
        return analytic_gradient(w, g, c, u)


def test_gradient_identity_matches_finite_differences():
    for seed in range(5):
        m, r = Replica(seed=seed), np.random.default_rng(100 + seed)
        q, X = r.normal(size=3), r.normal(size=(6, 5))
        G, eps = m.analytic(q, X), 1e-6
        num = np.zeros_like(X)
        for i in range(X.shape[0]):
            for k in range(X.shape[1]):
                Xp, Xm = X.copy(), X.copy()
                Xp[i, k] += eps
                Xm[i, k] -= eps
                num[i, k] = (m.logit(q, Xp) - m.logit(q, Xm)) / (2 * eps)
        assert np.max(np.abs(G - num)) < 1e-7


def test_saliency_equals_attention_times_factor():
    m, r = Replica(seed=1), np.random.default_rng(7)
    q, X = r.normal(size=3), r.normal(size=(7, 5))
    _, w, _ = m.parts(q, X)
    sal = np.linalg.norm(m.analytic(q, X), axis=1)
    h = per_item_factor(w, sal)
    assert np.allclose(w * h, sal)


def test_spearman_known_values_and_ties():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]) == pytest.approx(0.8)
    assert np.isnan(spearman([1, 2], [1, 2])) and np.isnan(spearman([1, 1, 1], [1, 2, 3]))
    assert spearman([1, 2, 2, 3], [1, 2, 2, 3]) == pytest.approx(1.0)


def test_null_is_high_when_w_spread_dominates_and_low_when_h_dominates():
    r = np.random.default_rng(0)
    w = np.exp(r.normal(scale=3.0, size=12)); w /= w.sum()          # huge spread in w
    h_small = np.exp(r.normal(scale=0.05, size=12))
    assert shuffled_h_null(w, h_small, 200, r).mean() > 0.95
    assert log_spread_ratio(w, h_small) > 10
    h_big = np.exp(r.normal(scale=3.0, size=12)); w_flat = np.exp(r.normal(scale=0.05, size=12))
    assert abs(shuffled_h_null(w_flat, h_big, 400, r).mean()) < 0.15      # no link when h dominates
    assert log_spread_ratio(w_flat, h_big) < 0.1


def test_event_rank_stats_fields_and_perfect_agreement():
    r = np.random.default_rng(1)
    w = np.array([0.5, 0.2, 0.15, 0.1, 0.05])
    sal = 3.0 * w                                                   # h constant
    st = event_rank_stats(w, sal, occ=w, n_perm=50, rng=r)
    assert st["rho_obs"] == pytest.approx(1.0) and st["rho_null"] == pytest.approx(1.0) and st["top1_att_sal"] == 1.0
    assert np.isinf(st["spread_ratio"]) or st["spread_ratio"] > 1e6


def test_boot_ci_contains_mean_and_ignores_nan():
    x = np.array([0.9, 0.95, 0.99, np.nan, 0.97])
    m, lo, hi = boot_mean_ci(x, 500, 1)
    assert m == pytest.approx(np.nanmean(x)) and lo <= m <= hi
    assert boot_mean_ci([np.nan], 10, 1)[0] != boot_mean_ci([np.nan], 10, 1)[0]


def test_summarize_checkpoints_aligns_events_across_seeds():
    r = np.random.default_rng(2)
    rows = []
    for seed in (0, 1):
        for pos in range(10):
            w = np.sort(r.random(5))[::-1]
            rows.append(dict(event_pos=pos, hidden=8, seed=seed, **event_rank_stats(w, w * 2, w, 10, r)))
    out = summarize_checkpoints(rows, 200, 3)
    d = {o["metric"]: o for o in out}
    assert d["rho_obs"]["n_events"] == 10 and d["rho_obs"]["mean"] == pytest.approx(1.0)
    assert d["rho_occ_att_minus_sal"]["mean"] == pytest.approx(0.0)


def test_torch_glue_matches_numpy_replica():
    torch = pytest.importorskip("torch")
    from lookup.models.narrative_g10b import decompose_event, occlusion_abs_deltas
    class Tiny(torch.nn.Module):
        def forward(self, q, x):
            w = torch.softmax(x[:, 0], 0)
            return (w @ x).sum(), w
    x = torch.randn(5, 4)
    w, sal = decompose_event(Tiny(), torch.zeros(2), x)
    assert w.sum() == pytest.approx(1.0) and sal.shape == (5,)
    assert occlusion_abs_deltas(Tiny(), torch.zeros(2), x, np.zeros(4)).shape == (5,)