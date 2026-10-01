import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from lookup.models.narrative import (MeanPoolBaseline, NarrativeAttention, RandomAttentionBaseline,
                                     balanced_accuracy, fit_narrative, majority_class_predict,
                                     pos_weight_from_labels)

CFG = {"lr": 0.05, "wd": 0.0, "epochs": 200, "eval_every": 5, "patience": 8}


def test_narrative_attention_weights_are_a_valid_distribution():
    torch.manual_seed(0)
    m = NarrativeAttention(in_dim=5, q_dim=4, hidden=8)
    q = torch.randn(4)
    items = torch.randn(6, 5)
    logit, w = m(q, items)
    assert w.shape == (6,)
    assert torch.allclose(w.sum(), torch.tensor(1.0), atol=1e-6)
    assert (w >= 0).all()
    assert logit.shape == ()


def test_mean_pool_is_exactly_uniform_and_matches_manual_mean():
    torch.manual_seed(0)
    m = MeanPoolBaseline(in_dim=5, hidden=8)
    items = torch.randn(7, 5)
    logit, w = m(torch.zeros(1), items)
    assert torch.allclose(w, torch.full((7,), 1 / 7))
    with torch.no_grad():
        expected = m.head(items.mean(dim=0)).squeeze(-1)
    assert torch.allclose(logit, expected)


def test_random_attention_sums_to_one_and_is_not_fixed_across_calls():
    torch.manual_seed(1)
    m = RandomAttentionBaseline(in_dim=5, hidden=8)
    items = torch.randn(6, 5)
    _, w1 = m(torch.zeros(1), items)
    _, w2 = m(torch.zeros(1), items)
    assert torch.allclose(w1.sum(), torch.tensor(1.0), atol=1e-6)
    assert not torch.allclose(w1, w2)               # fresh draw every call, not memorized


def test_random_attention_reproducible_given_fixed_outer_seed():
    def run():
        torch.manual_seed(3)
        m = RandomAttentionBaseline(in_dim=4, hidden=6)
        items = torch.randn(5, 4)
        return m(torch.zeros(1), items)[1]
    assert torch.allclose(run(), run())


def test_balanced_accuracy_hand_computed_and_skew_immune():
    y = np.array([1, 1, 1, 1, 0])
    assert balanced_accuracy(y, np.array([1, 1, 1, 1, 0])) == 1.0
    assert balanced_accuracy(y, np.array([1, 1, 1, 0, 1])) == pytest.approx(0.5 * (0.75 + 0.0))
    # majority-class predictor: ALWAYS 0.5 regardless of how skewed y is, unlike raw accuracy
    y_skewed = np.array([1] * 95 + [0] * 5)
    assert balanced_accuracy(y_skewed, np.ones(100)) == 0.5
    y_skewed2 = np.array([1] * 5 + [0] * 95)
    assert balanced_accuracy(y_skewed2, np.zeros(100)) == 0.5
    assert np.isnan(balanced_accuracy(np.array([]), np.array([])))


def test_majority_class_predict():
    assert (majority_class_predict(np.array([1, 1, 1, 0]), 5) == 1).all()
    assert (majority_class_predict(np.array([1, 0, 0, 0]), 3) == 0).all()


def test_pos_weight_matches_manual_ratio_and_handles_zero_positives():
    assert pos_weight_from_labels(np.array([1, 1, 0, 0, 0, 0])) == pytest.approx(4 / 2)
    assert pos_weight_from_labels(np.array([0, 0, 0])) == 1.0


def _diagnostic_event(rng, label, emb_dim=6, n_noise=11):
    """One diagnostic item whose embed[0] encodes the label, plus pure-noise distractors, in random order."""
    diag = np.zeros(emb_dim + 1, dtype=np.float32)
    diag[0] = 3.0 if label == 1 else -3.0
    diag[1:] = rng.normal(scale=0.1, size=emb_dim)
    noise = rng.normal(scale=1.0, size=(n_noise, emb_dim + 1)).astype(np.float32)
    items = np.vstack([diag[None, :], noise])
    perm = rng.permutation(len(items))
    diag_pos = int(np.flatnonzero(perm == 0)[0])
    return items[perm], diag_pos


def _make_dataset(seed, n, q_dim=3):
    rng = np.random.default_rng(seed)
    out, diag_positions = [], []
    for i in range(n):
        label = int(rng.random() < 0.5)
        items, dp = _diagnostic_event(rng, label)
        q = rng.normal(scale=0.1, size=q_dim).astype(np.float32)
        out.append({"q": torch.tensor(q), "items": torch.tensor(items), "label": label})
        diag_positions.append(dp)
    return out, diag_positions


def test_trained_attention_beats_mean_pool_and_random_on_informative_synthetic_data():
    train, _ = _make_dataset(0, 120)
    dev, _ = _make_dataset(1, 40)
    test, test_diag = _make_dataset(2, 60)

    _, _, att = fit_narrative(NarrativeAttention, dict(in_dim=7, q_dim=3, hidden=8), train, dev, 0, CFG,
                              return_model=True)
    _, _, mp = fit_narrative(MeanPoolBaseline, dict(in_dim=7, hidden=8), train, dev, 0, CFG, return_model=True)
    _, _, rd = fit_narrative(RandomAttentionBaseline, dict(in_dim=7, hidden=8), train, dev, 0, CFG,
                             return_model=True)

    def test_bal_acc(model):
        with torch.no_grad():
            preds = np.array([float(torch.sigmoid(model(e["q"], e["items"])[0]) > 0.5) for e in test])
        return balanced_accuracy(np.array([e["label"] for e in test]), preds)

    acc_att, acc_mp, acc_rd = test_bal_acc(att), test_bal_acc(mp), test_bal_acc(rd)
    assert acc_att > 0.85                     # learns the task well
    assert acc_att > acc_mp + 0.1              # beats mean-pool (which CAN see the diagnostic item too,
                                               # but only by uniform-averaging it in with noise)
    assert acc_att > acc_rd + 0.1

    # and it actually attends to the diagnostic item more than chance would predict
    with torch.no_grad():
        picks = [int(torch.argmax(att(e["q"], e["items"])[1])) for e in test]
    hit_rate = np.mean([p == d for p, d in zip(picks, test_diag)])
    assert hit_rate > 0.35                     # chance = 1/12 ~= 0.083; observed ~0.48 on this fixture


def test_return_model_reproduces_best_dev_epoch_not_final():
    train, _ = _make_dataset(5, 60)
    dev, _ = _make_dataset(6, 20)
    best, ep, model = fit_narrative(NarrativeAttention, dict(in_dim=7, q_dim=3, hidden=8), train, dev, 7, CFG,
                                    return_model=True)
    model.eval()
    with torch.no_grad():
        preds = np.array([float(torch.sigmoid(model(e["q"], e["items"])[0]) > 0.5) for e in dev])
    recomputed = balanced_accuracy(np.array([e["label"] for e in dev]), preds)
    assert recomputed == pytest.approx(best, abs=1e-9)


def test_fit_is_deterministic_given_same_seed_across_genuinely_separate_calls():
    # regression test: an earlier version took an already-constructed model and was NOT deterministic here,
    # because the model's random init depended on uncontrolled global RNG state at construction time.
    train, _ = _make_dataset(9, 40)
    dev, _ = _make_dataset(10, 15)
    kwargs = dict(in_dim=7, q_dim=3, hidden=6)
    r1 = fit_narrative(NarrativeAttention, kwargs, train, dev, 4, CFG)
    _burn = fit_narrative(NarrativeAttention, dict(in_dim=7, q_dim=3, hidden=9), train, dev, 99, CFG)  # advance global RNG
    r2 = fit_narrative(NarrativeAttention, kwargs, train, dev, 4, CFG)
    assert r1 == r2


def test_fit_is_deterministic_for_every_model_class():
    train, _ = _make_dataset(11, 30)
    dev, _ = _make_dataset(12, 10)
    for cls, kwargs in ((NarrativeAttention, dict(in_dim=7, q_dim=3, hidden=6)),
                        (MeanPoolBaseline, dict(in_dim=7, hidden=6)),
                        (RandomAttentionBaseline, dict(in_dim=7, hidden=6))):
        r1 = fit_narrative(cls, kwargs, train, dev, 2, CFG)
        r2 = fit_narrative(cls, kwargs, train, dev, 2, CFG)
        assert r1 == r2, f"{cls.__name__} not deterministic"