import tempfile
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")

from lookup.models.structural import fit, load_checkpoint, to_tensors

CFG = {"hidden": 16, "out_dim": 16, "dropout": 0.0, "lr": 0.01, "wd": 0.0, "tau": 0.1,
       "epochs": 150, "eval_every": 10, "patience": 5}


def _toy(seed=0, k=12, per=5, d=10):
    rng = np.random.default_rng(seed)
    n = k * per
    groups = np.repeat(np.arange(k), per)
    feat = rng.normal(size=(k, d))[groups] + 0.7 * rng.normal(size=(n, d))
    src = np.repeat(np.arange(n), 3)
    dst = np.array([rng.choice(np.flatnonzero((groups == groups[i]) & (np.arange(n) != i))) for i in src])
    ei = np.stack([dst, src])
    ea = rng.normal(size=(ei.shape[1], 3)).astype(np.float32)
    idx = np.arange(n) % per
    return feat, ei, ea, groups, np.flatnonzero(idx <= 2), np.flatnonzero(idx == 3), np.flatnonzero(idx == 4)


def _args():
    feat, ei, ea, groups, tr, dv, te = _toy()
    x, e, a, codes = to_tensors(feat, ei, ea, groups)
    mask = np.ones(len(groups), bool)
    mask[te] = False
    return x, e, a, codes, tr, dv, groups, mask


def test_return_model_flag_does_not_perturb_training():
    args = _args()
    Z1, dev1, ep1 = fit(*args, True, 7, CFG, residual=True, return_model=False)
    Z2, dev2, ep2, model = fit(*args, True, 7, CFG, residual=True, return_model=True)
    assert dev1 == dev2 and ep1 == ep2
    assert np.allclose(Z1, Z2)


def test_returned_model_reproduces_best_Z_exactly_not_the_final_epoch():
    x, e, a, codes, tr, dv, groups, mask = _args()
    Z, dev, ep, model = fit(x, e, a, codes, tr, dv, groups, mask, True, 7, CFG, residual=True, return_model=True)
    with torch.no_grad():
        out = model(x, e, a).numpy()
    assert np.allclose(out, Z, atol=1e-6)
    assert ep <= CFG["epochs"]


def test_determinism_same_seed_reproduces_identical_result():
    args = _args()
    Z1, dev1, ep1 = fit(*args, True, 3, CFG, residual=True)
    Z2, dev2, ep2 = fit(*args, True, 3, CFG, residual=True)
    assert dev1 == dev2 and ep1 == ep2 and np.allclose(Z1, Z2)


def test_checkpoint_roundtrip_through_disk():
    x, e, a, codes, tr, dv, groups, mask = _args()
    Z, dev, ep, model = fit(x, e, a, codes, tr, dv, groups, mask, True, 5, CFG, residual=True, return_model=True)
    arch = dict(in_dim=x.shape[1], hidden=CFG["hidden"], out_dim=CFG["out_dim"], edge_dim=a.shape[1],
                use_graph=True, dropout=CFG["dropout"], residual=True)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "ckpt.pt"
        torch.save({"state_dict": model.state_dict(), "arch": arch, "best_epoch": ep,
                    "best_dev_ndcg10": dev, "seed": 5}, path)
        reloaded, ckpt = load_checkpoint(path)
        with torch.no_grad():
            out = reloaded(x, e, a).numpy()
        assert np.allclose(out, Z, atol=1e-6)
        assert ckpt["best_epoch"] == ep and ckpt["seed"] == 5