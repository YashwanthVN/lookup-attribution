import hashlib

import numpy as np
import pandas as pd
import pytest

from lookup.models.narrative_eval import (analyze, bal_acc, boot_balanced, bootstrap_indices, default_contrasts,
                                          percentile_ci, verify_checkpoints)


def test_bal_acc_hand_computed_and_nan_when_one_class():
    y = np.array([1, 1, 1, 1, 0, 0])
    assert bal_acc(y, np.array([1, 1, 1, 0, 0, 1])) == pytest.approx(0.5 * (0.75 + 0.5))
    assert bal_acc(y, np.ones(6)) == 0.5                                   # constant predictor is always 0.5
    assert np.isnan(bal_acc(np.ones(4), np.ones(4)))


def test_bootstrap_indices_deterministic_shape_and_range():
    a, b = bootstrap_indices(30, 40, 7), bootstrap_indices(30, 40, 7)
    assert a.shape == (40, 30) and np.array_equal(a, b) and a.min() >= 0 and a.max() < 30
    assert not np.array_equal(a, bootstrap_indices(30, 40, 8))


def test_boot_balanced_equals_naive_per_resample_seed_mean():
    rng = np.random.default_rng(0)
    n, S, B = 25, 3, 60
    y = (rng.random(n) < 0.5).astype(int)
    P = (rng.random((S, n)) < 0.5).astype(float)
    idx = bootstrap_indices(n, B, 1)
    fast = boot_balanced(P, y, idx)
    naive = np.array([np.mean([bal_acc(y[i], P[s][i]) for s in range(S)]) for i in idx])
    assert np.allclose(fast, naive, equal_nan=True)


def test_boot_balanced_nan_only_when_a_class_is_missing():
    y = np.array([1, 0, 0, 0])
    idx = np.array([[0, 0, 0, 0], [0, 1, 2, 3]])                          # first resample has only positives
    out = boot_balanced(np.array([[1.0, 0, 0, 0]]), y, idx)
    assert np.isnan(out[0]) and out[1] == 1.0


def test_percentile_ci_ignores_nan():
    lo, hi = percentile_ci(np.array([np.nan] + list(range(101))))
    assert lo == pytest.approx(2.5) and hi == pytest.approx(97.5)


def _world(n=130, seed=0):
    rng = np.random.default_rng(seed)
    y = np.array([1] * (n // 2) + [0] * (n - n // 2))
    good = np.vstack([np.where(rng.random(n) < 0.80, y, 1 - y) for _ in range(5)]).astype(float)   # ~80% right
    coin = (rng.random((5, n)) < 0.5).astype(float)
    return y, {("attention", 8): good, ("mean_pool", 8): coin, ("random_attention", 8): coin.copy(),
               ("majority", 0): np.ones((1, n))}


def test_analyze_majority_is_exactly_half_with_degenerate_ci_and_contrast_signs():
    y, preds = _world()
    res, con, per = analyze(y, preds, 500, 3, default_contrasts(8, 16))
    maj = res[res["system"] == "majority"].iloc[0]
    assert maj["bal_acc"] == 0.5 and maj["ci_lo"] == 0.5 and maj["ci_hi"] == 0.5
    att = res[res["system"] == "attention"].iloc[0]
    assert 0.70 < att["bal_acc"] < 0.90 and att["ci_lo"] < att["bal_acc"] < att["ci_hi"] and att["n_seeds"] == 5
    c = con.set_index("contrast")
    assert c.loc["attention - mean_pool (h8)", "ci_lo"] > 0 and c.loc["attention - mean_pool (h8)", "role"] == "primary"
    assert c.loc["attention - majority (h8)", "diff"] == pytest.approx(att["bal_acc"] - 0.5)
    assert len(con) == 3                                                  # h16 contrasts skipped: no h16 predictions given
    assert len(per) == 5 * 3 + 1


def test_analyze_identical_systems_have_zero_contrast_with_ci_at_zero():
    y, preds = _world()
    preds[("mean_pool", 8)] = preds[("random_attention", 8)].copy()
    _, con, _ = analyze(y, preds, 300, 1, [("a-b", ("mean_pool", 8), ("random_attention", 8), "secondary")])
    r = con.iloc[0]
    assert r["diff"] == 0 and r["ci_lo"] == 0 and r["ci_hi"] == 0 and r["frac_boot_eq0"] == 1.0


def test_analyze_point_estimate_is_mean_of_per_seed_balanced_accuracy():
    y, preds = _world(60, 2)
    res, _, per = analyze(y, preds, 100, 0, [])
    att = res[res["system"] == "attention"].iloc[0]
    assert att["bal_acc"] == pytest.approx(per[per["system"] == "attention"]["bal_acc"].mean())
    assert att["seed_min"] <= att["bal_acc"] <= att["seed_max"]


def test_analyze_uses_one_shared_resample_for_all_systems():
    y, preds = _world(40, 3)
    _, con, _ = analyze(y, preds, 400, 5, [("self", ("attention", 8), ("attention", 8), "x")])
    assert con.iloc[0]["ci_lo"] == 0 and con.iloc[0]["ci_hi"] == 0       # only true if the same draw hits both sides


def test_default_contrasts_roles():
    roles = {n: r for n, _, _, r in default_contrasts(8, 16)}
    assert roles["attention - mean_pool (h8)"] == "primary" and roles["attention - mean_pool (h16)"] == "sensitivity"
    assert len(roles) == 6


def test_verify_checkpoints_detects_missing_and_tampered(tmp_path):
    f = tmp_path / "a.pt"
    f.write_bytes(b"weights")
    sha = hashlib.sha256(b"weights").hexdigest()[:16]
    ok = pd.DataFrame({"ckpt": [str(f)], "sha256": [sha]})
    assert verify_checkpoints(ok) == []
    assert any("mismatch" in i for i in verify_checkpoints(ok.assign(sha256="0" * 16)))
    assert any("missing" in i for i in verify_checkpoints(ok.assign(ckpt=str(tmp_path / "nope.pt"))))
    f.write_bytes(b"tampered")
    assert any("mismatch" in i for i in verify_checkpoints(ok))


def test_collect_predictions_matches_dev_balanced_from_training(tmp_path):
    torch = pytest.importorskip("torch")
    from lookup.models.narrative_eval import collect_predictions
    from lookup.models.narrative_train import dev_balanced, load_checkpoint_narrative, run_one
    rng = np.random.default_rng(0)

    def toy(n, seed):
        r = np.random.default_rng(seed)
        out = []
        for i in range(n):
            lab = int(r.random() < 0.5)
            items = r.normal(size=(4, 6)).astype(np.float32)
            items[0, 0] = 3.0 if lab else -3.0
            out.append({"q": torch.tensor(r.normal(scale=0.1, size=3).astype(np.float32)), "items": torch.tensor(items),
                        "label": lab, "event_id": f"e{seed}_{i}"})
        return out

    tc = {"dropout": 0.0, "lr": 0.05, "wd": 0.0, "epochs": 30, "eval_every": 5, "patience": 4}
    train, dev = toy(50, 1), toy(30, 2)
    rows = [run_one(s, 4, sd, train, dev, tc, 30, tmp_path) for s in ("attention", "mean_pool") for sd in (0, 1)]
    runs = pd.DataFrame(rows)
    preds, probs, _ = collect_predictions(runs, dev)
    y = np.array([e["label"] for e in dev])
    assert preds[("attention", 4)].shape == (2, 30)
    for r in runs.itertuples():
        row = sorted(runs[(runs.system == r.system)]["seed"]).index(r.seed)
        assert bal_acc(y, preds[(r.system, 4)][row]) == pytest.approx(r.dev_bal_acc, abs=1e-9)