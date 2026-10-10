import inspect

import numpy as np
import pandas as pd
import pytest

from lookup.models.narrative_train import (EVAL_SEED_BASE, REQUIRED_KEYS, SYSTEMS, convergence_triggered,
                                           last_eval_epoch, lock_problems, summarize)

TC = {"seeds": [0, 1], "hidden": 8, "sensitivity_hidden": 16, "dropout": 0.0, "lr": 0.01, "wd": 0.001,
      "epochs": 300, "eval_every": 5, "patience": 10, "n_boot": 2000}


# ---------------- pure logic ----------------
def test_lock_problems_detects_missing_section_block_and_keys():
    ok = "text\n## G6 training configuration (fixed ...)\n"
    assert lock_problems(ok, {"g6_train": TC}) == []
    assert any("section" in i for i in lock_problems("no section", {"g6_train": TC}))
    assert any("no g6_train" in i for i in lock_problems(ok, {}))
    bad = {k: v for k, v in TC.items() if k != "lr"}
    assert any("lr" in i for i in lock_problems(ok, {"g6_train": bad}))
    assert set(REQUIRED_KEYS) <= set(TC)


def test_last_eval_epoch():
    assert last_eval_epoch(300, 5) == 300 and last_eval_epoch(302, 5) == 300 and last_eval_epoch(7, 5) == 5


def _runs(best_epochs, budget=300, systems=("attention",) * 3):
    rows = []
    for i, (be, s) in enumerate(zip(best_epochs, systems)):
        rows.append({"system": s, "hidden": 8, "seed": i, "epochs_budget": budget, "best_epoch": be,
                     "hit_budget": be == last_eval_epoch(budget, 5), "dev_bal_acc": 0.5 + 0.01 * i,
                     "dev_pred_pos_rate": 0.5, "dev_own_attention_mass": np.nan, "dev_own_item_share": np.nan})
    return pd.DataFrame(rows)


def test_convergence_rule_flags_runs_whose_best_epoch_is_the_budget_edge():
    assert convergence_triggered(_runs([40, 120, 85])).empty
    hit = convergence_triggered(_runs([40, 300, 85]))
    assert len(hit) == 1 and hit.iloc[0]["seed"] == 1
    assert convergence_triggered(_runs([40, 295, 85])).empty              # one eval short of the edge is not a hit


def test_convergence_rule_applies_to_every_system_not_just_attention():
    runs = _runs([40, 300, 85], systems=("attention", "random_attention", "mean_pool"))
    assert convergence_triggered(runs).iloc[0]["system"] == "random_attention"


def test_summarize_groups_by_budget_system_and_width():
    a = _runs([40, 120, 85])
    b = _runs([50, 60, 70], budget=600).assign(system="mean_pool")
    s = summarize(pd.concat([a, b], ignore_index=True))
    assert len(s) == 2
    row = s[(s["system"] == "attention") & (s["epochs_budget"] == 300)].iloc[0]
    assert row["n"] == 3 and row["dev_bal_mean"] == pytest.approx(0.51) and row["dev_bal_min"] == pytest.approx(0.5)
    assert row["best_epoch_mean"] == pytest.approx((40 + 120 + 85) / 3) and row["n_hit_budget"] == 0


def test_systems_and_eval_seed_constants():
    assert SYSTEMS == ("attention", "mean_pool", "random_attention") and EVAL_SEED_BASE == 1000


# ---------------- torch glue (auto-skipped where torch is absent) ----------------
def _toy(n=40, seed=0, d=6, q=3):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(seed)
    recs, metas = [], []
    for i in range(n):
        label = int(rng.random() < 0.5)
        k = int(rng.integers(3, 7))
        items = rng.normal(size=(k, d)).astype(np.float32)
        items[0, 0] = 3.0 if label else -3.0                       # item 0 is diagnostic
        recs.append({"q": torch.tensor(rng.normal(scale=0.1, size=q).astype(np.float32)),
                     "items": torch.tensor(items), "label": label, "event_id": f"e{i}"})
        kind = np.array(["own"] * 2 + ["nbr"] * (k - 2), dtype=object)
        metas.append({"event_id": f"e{i}", "kind": kind})
    return recs, metas


TC_FAST = dict(TC, epochs=40, eval_every=5, patience=4, lr=0.05)


def test_run_one_reproduces_best_dev_score_saves_and_reloads(tmp_path):
    from lookup.models.narrative_train import load_checkpoint_narrative, dev_balanced, run_one, sha256_file
    train, _ = _toy(60, 1)
    dev, dev_meta = _toy(30, 2)
    for system in SYSTEMS:
        r = run_one(system, 4, 0, train, dev, TC_FAST, 40, tmp_path, dev_meta)
        assert (tmp_path / f"{system}_h4_s0_e40.pt").exists()
        assert sha256_file(r["ckpt"])[:16] == r["sha256"]
        assert r["n_train"] == 60 and r["n_dev"] == 30
        if system != "random_attention":
            assert r["dev_bal_acc"] == pytest.approx(r["best_dev_bal_acc_fit"], abs=1e-9)
        model, ck = load_checkpoint_narrative(r["ckpt"])
        assert dev_balanced(model, dev, ck["eval_seed"])[0] == pytest.approx(r["dev_bal_acc"], abs=1e-12)
        assert (r["dev_own_attention_mass"] == r["dev_own_attention_mass"]) == (system == "attention")   # nan unless attention


def test_run_one_is_deterministic_across_separate_calls(tmp_path):
    from lookup.models.narrative_train import run_one
    train, _ = _toy(50, 3)
    dev, _ = _toy(25, 4)
    a = run_one("attention", 4, 2, train, dev, TC_FAST, 40, tmp_path / "a")
    b = run_one("attention", 4, 2, train, dev, TC_FAST, 40, tmp_path / "b")
    assert a["sha256"] == b["sha256"] and a["best_epoch"] == b["best_epoch"]


def test_run_one_has_no_way_to_receive_test_records():
    from lookup.models.narrative_train import run_one
    assert not any("test" in p for p in inspect.signature(run_one).parameters)


def test_own_attention_mass_hand_computed_and_requires_alignment():
    torch = pytest.importorskip("torch")
    from lookup.models.narrative import NarrativeAttention
    from lookup.models.narrative_train import own_attention_mass
    m = NarrativeAttention(in_dim=6, q_dim=3, hidden=4)
    with torch.no_grad():                                        # zero scorer => uniform attention
        m.Wq.weight.zero_()
        m.Wk.weight.zero_()
    recs, metas = _toy(10, 5)
    mass, share = own_attention_mass(m, recs, metas)
    assert mass == pytest.approx(share, abs=1e-6)                # uniform attention puts exactly the own share on own
    bad = [dict(metas[0], event_id="other")] + metas[1:]
    with pytest.raises(ValueError):
        own_attention_mass(m, recs, bad)


def test_predict_proba_random_attention_reproducible_per_eval_seed():
    pytest.importorskip("torch")
    from lookup.models.narrative_train import build_system, predict_proba
    recs, _ = _toy(8, 6)
    cls, kw = build_system("random_attention", 4, 6, 3, 0.0)
    m = cls(**kw)
    a, b, c = (predict_proba(m, recs, s) for s in (1001, 1001, 1002))
    assert np.array_equal(a, b) and not np.array_equal(a, c)
