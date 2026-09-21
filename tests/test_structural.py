import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from lookup.eval.peers import evaluate
from lookup.models.structural import StructEncoder, fit, supcon_loss, to_tensors

CFG = {"hidden": 16, "out_dim": 16, "dropout": 0.0, "lr": 0.01, "wd": 0.0, "tau": 0.1,
       "epochs": 120, "eval_every": 10, "patience": 20}


def _toy(seed=0, k=12, per=5, d=10, noise=0.0, deg=3):
    """k groups of `per` companies; features = group centroid + noise; each node has `deg` in-neighbours,
    a share `noise` of them drawn at random instead of from its own group."""
    rng = np.random.default_rng(seed)
    n = k * per
    groups = np.repeat(np.arange(k), per)
    feat = rng.normal(size=(k, d))[groups] + 0.7 * rng.normal(size=(n, d))
    src = np.repeat(np.arange(n), deg)
    dst = np.array([rng.integers(n) if rng.random() < noise
                    else rng.choice(np.flatnonzero((groups == groups[i]) & (np.arange(n) != i))) for i in src])
    ei = np.stack([dst, src])
    ea = rng.normal(size=(ei.shape[1], 3)).astype(np.float32)
    idx = np.arange(n) % per
    return feat, ei, ea, groups, np.flatnonzero(idx <= 2), np.flatnonzero(idx == 3), np.flatnonzero(idx == 4)


def _dev(feat, ei, ea, groups, tr, dv, te, use_graph, residual, seed=0):
    x, e, a, codes = to_tensors(feat, ei, ea, groups)
    mask = np.ones(len(groups), bool)
    mask[te] = False
    return fit(x, e, a, codes, tr, dv, groups, mask, use_graph, seed, CFG, residual)


def test_encoder_shapes_unit_norm_all_modes():
    feat, ei, ea, groups, *_ = _toy()
    x, e, a, codes = to_tensors(feat, ei, ea, groups)
    for use_graph, residual in ((False, False), (True, False), (True, True)):
        Z = StructEncoder(x.shape[1], 16, 16, 3, use_graph, 0.0, residual)(x, e, a)
        assert Z.shape == (len(feat), 16)
        assert torch.allclose(Z.norm(dim=1), torch.ones(len(feat)), atol=1e-5)


def test_supcon_prefers_aligned_embeddings():
    groups = np.repeat(np.arange(6), 4)
    codes = torch.tensor(groups)
    idx = torch.arange(len(groups))
    aligned = torch.nn.functional.normalize(torch.eye(6)[codes] + 0.01 * torch.randn(len(groups), 6), dim=1)
    random = torch.nn.functional.normalize(torch.randn(len(groups), 6), dim=1)
    assert supcon_loss(aligned, codes, idx) < supcon_loss(random, codes, idx)


def test_every_system_learns_when_features_and_graph_are_informative():
    # references on this toy: random ~0.09, raw-feature cosine ~0.82
    data = _toy(noise=0.0)
    for use_graph, residual in ((False, False), (True, False), (True, True)):
        Z, dev, ep = _dev(*data, use_graph, residual)
        assert dev > 0.8 and Z.shape[0] == len(data[3])


def test_skip_connections_make_the_graph_model_robust_to_noisy_edges():
    # documented finding: plain mean-aggregation NNConv collapses on a mostly-random graph when trained on few nodes
    data = _toy(noise=0.6)
    plain = np.mean([_dev(*data, True, False, s)[1] for s in range(3)])
    skip = np.mean([_dev(*data, True, True, s)[1] for s in range(3)])
    assert skip > plain + 0.1


def test_test_labels_never_influence_training_or_model_selection():
    feat, ei, ea, groups, tr, dv, te = _toy(noise=0.3)
    for residual in (False, True):
        Z1, d1, _ = _dev(feat, ei, ea, groups, tr, dv, te, True, residual, 3)
        g2 = groups.copy()
        g2[te] = np.random.default_rng(5).permutation(g2[te])          # scramble TEST labels only
        Z2, d2, _ = _dev(feat, ei, ea, g2, tr, dv, te, True, residual, 3)
        assert np.allclose(Z1, Z2, atol=1e-5) and d1 == d2