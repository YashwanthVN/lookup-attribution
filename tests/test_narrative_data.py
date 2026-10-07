import numpy as np
import pandas as pd
import pytest

from lookup.models.narrative_data import (EDGE_TYPES, HOURS_MAX, assemble, event_queries, hours_stats, item_matrix,
                                          snapshot_inputs, to_torch, validate)

D = 4          # fake embedding width
OPEN = pd.Timedelta(hours=3, minutes=45)


def make_world(seed=0, n_per_split=6):
    """Synthetic events + pool + embeddings with the exact column schema g6_events/g6_pool have."""
    rng = np.random.default_rng(seed)
    ev_rows, pool_rows, urls = [], [], {}
    day = pd.Timestamp("2023-03-01")
    for sp, off in (("train", 0), ("dev", 400), ("test", 800)):
        for i in range(n_per_split):
            date = day + pd.Timedelta(days=off + i)
            isin = f"CO{i % 3}"
            n_own, n_nbr = int(rng.integers(2, 4)), int(rng.integers(0, 4))
            eid = f"{isin}|{date:%Y-%m-%d}"
            ev_rows.append({"event_id": eid, "split": sp, "isin": isin, "date": date, "n_own": n_own,
                            "n_nbr": n_nbr, "ar": float(rng.normal()), "label": int(rng.random() < 0.6)})
            open_ts = date + OPEN
            for kind, n in (("own", n_own), ("nbr", n_nbr)):
                for _ in range(n):
                    u = f"u{len(urls)}"
                    urls[u] = len(urls)
                    h = float(rng.uniform(0.5, 71.5))
                    pool_rows.append({"event_id": eid, "split": sp, "kind": kind,
                                      "link_isin": isin if kind == "own" else "NB", "url": u,
                                      "hours_before_open": h, "ts": open_ts - pd.Timedelta(hours=h), "open_ts": open_ts})
    emb = rng.normal(size=(len(urls), D)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return pd.DataFrame(ev_rows), pd.DataFrame(pool_rows), urls, emb


def build(ev, pool, urls, emb):
    mu, sd = hours_stats(pool)
    X = item_matrix(pool, urls, emb, mu, sd)
    Q = np.random.default_rng(1).normal(size=(len(ev), 5)).astype(np.float32)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    data, meta = assemble(ev, pool, Q, X)
    return data, meta, Q, X, (mu, sd)


# ---------- G5 input encoding must match what the frozen encoder was trained on ----------
def test_snapshot_inputs_matches_g5_encoding():
    rng = np.random.default_rng(0)
    n = 6
    snap = {"x_text": rng.normal(size=(n, 3)).astype(np.float32), "x_price": rng.normal(size=(n, 2)).astype(np.float32),
            "edges": {"similar_text": (np.array([0, 1]), np.array([2, 3]), np.array([0.9, 0.8])),
                      "corr": (np.array([4]), np.array([5]), np.array([0.5]))}}
    feat, ei, ea = snapshot_inputs(snap)
    assert feat.shape == (n, 5) and np.allclose(feat.mean(0), 0, atol=1e-5)
    assert ei.tolist() == [[2, 3, 5], [0, 1, 4]]                  # edges reversed: (dst -> src), text first, then corr
    assert ea.shape == (3, 3) and ea.dtype == np.float32
    assert ea[:, 0].tolist() == [1, 1, 0] and ea[:, 1].tolist() == [0, 0, 1]
    assert np.allclose(ea[:, 2], [0.9, 0.8, 0.5])
    assert EDGE_TYPES == ("similar_text", "corr")


def test_snapshot_inputs_handles_a_snapshot_with_no_corr_edges():
    e = np.zeros(0, dtype=np.int64)
    snap = {"x_text": np.ones((4, 2), np.float32), "x_price": np.zeros((4, 1), np.float32),
            "edges": {"similar_text": (np.array([0]), np.array([1]), np.array([0.7])), "corr": (e, e, np.zeros(0))}}
    _, ei, ea = snapshot_inputs(snap)
    assert ei.shape == (2, 1) and ea.shape == (1, 3)


# ---------- per-event-date queries ----------
class FakeStore:
    n = 5
    idx = {f"CO{i}": i for i in range(5)}

    def __init__(self):
        self.calls = []

    def snapshot(self, t):
        self.calls.append(pd.Timestamp(t))
        return {"t": pd.Timestamp(t)}


def test_event_queries_one_pass_per_unique_date_and_correct_company_row():
    store = FakeStore()
    d1, d2 = pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-03")
    ev = pd.DataFrame({"isin": ["CO1", "CO3", "CO1", "CO0"], "date": [d1, d1, d2, d2]})

    def forward(snap):                       # row c encodes (company index, day number) so rows are checkable
        day = snap["t"].toordinal()
        return np.array([[c, day, 0.0] for c in range(5)], dtype=np.float32)

    Q, n_snap = event_queries(forward, store, ev)
    assert n_snap == 2 and sorted(store.calls) == [d1, d2]
    assert Q.tolist() == [[1, d1.toordinal(), 0], [3, d1.toordinal(), 0], [1, d2.toordinal(), 0], [0, d2.toordinal(), 0]]


def test_event_queries_rejects_wrong_row_count():
    ev = pd.DataFrame({"isin": ["CO1"], "date": [pd.Timestamp("2024-01-02")]})
    with pytest.raises(ValueError):
        event_queries(lambda s: np.zeros((3, 2)), FakeStore(), ev)


# ---------- items / normalization / forbidden features ----------
def test_hours_stats_use_train_rows_only():
    ev, pool, urls, emb = make_world()
    mu, sd = hours_stats(pool)
    pool2 = pool.copy()
    pool2.loc[pool2["split"] != "train", "hours_before_open"] += 50.0          # perturb dev/test only
    assert hours_stats(pool2) == (mu, sd)
    pool3 = pool.copy()
    pool3.loc[pool3["split"] == "train", "hours_before_open"] += 5.0           # perturb train -> stats must move
    assert hours_stats(pool3)[0] == pytest.approx(mu + 5.0)


def test_item_matrix_layout_and_values():
    ev, pool, urls, emb = make_world()
    mu, sd = hours_stats(pool)
    X = item_matrix(pool, urls, emb, mu, sd)
    assert X.shape == (len(pool), D + 1) and X.dtype == np.float32
    r = 3
    assert np.allclose(X[r, :D], emb[urls[pool.loc[r, "url"]]])
    assert X[r, D] == pytest.approx((pool.loc[r, "hours_before_open"] - mu) / sd, abs=1e-5)


def test_item_matrix_is_blind_to_kind_tone_domain():
    ev, pool, urls, emb = make_world()
    mu, sd = hours_stats(pool)
    base = item_matrix(pool, urls, emb, mu, sd)
    shuffled = pool.copy()
    shuffled["kind"] = np.random.default_rng(5).permutation(shuffled["kind"].to_numpy())
    shuffled["tone"], shuffled["domain"] = 99.0, "x.com"
    assert np.array_equal(base, item_matrix(shuffled, urls, emb, mu, sd))
    assert np.array_equal(base, item_matrix(pool.drop(columns=["kind"]), urls, emb, mu, sd))   # works without it at all


def test_item_matrix_fails_loudly_on_missing_embedding():
    ev, pool, urls, emb = make_world()
    broken = {k: v for k, v in urls.items() if k != pool.loc[0, "url"]}
    with pytest.raises(ValueError):
        item_matrix(pool, broken, emb, 0.0, 1.0)


# ---------- assembly ----------
def test_assemble_structure_alignment_and_no_kind_in_model_inputs():
    ev, pool, urls, emb = make_world()
    data, meta, Q, X, _ = build(ev, pool, urls, emb)
    assert {s: len(v) for s, v in data.items()} == {"train": 6, "dev": 6, "test": 6}
    for sp in data:
        for e, m in zip(data[sp], meta[sp]):
            assert set(e) == {"q", "items", "label", "event_id"}                   # no kind, no url, nothing else
            assert e["event_id"] == m["event_id"]
            assert e["items"].shape == (len(m["kind"]), D + 1) and len(m["url"]) == len(m["link_isin"]) == len(m["kind"])
            row = ev.set_index("event_id").loc[e["event_id"]]
            assert e["label"] == row["label"]
            assert (m["kind"] == "own").sum() == row["n_own"] and (m["kind"] == "nbr").sum() == row["n_nbr"]
            ix = pool.index[pool["event_id"] == e["event_id"]].to_numpy()
            assert np.array_equal(e["items"], X[ix]) and list(m["url"]) == pool.loc[ix, "url"].tolist()
            assert np.array_equal(e["q"], Q[ev.index[ev["event_id"] == e["event_id"]][0]])
    assert [e["event_id"] for e in data["train"]] == sorted(
        [e["event_id"] for e in data["train"]], key=lambda i: (ev.set_index("event_id").loc[i, "date"], i))


def test_assemble_rejects_event_without_pool_and_orphan_pool_rows():
    ev, pool, urls, emb = make_world()
    mu, sd = hours_stats(pool)
    X = item_matrix(pool, urls, emb, mu, sd)
    Q = np.zeros((len(ev), 5), np.float32)
    with pytest.raises(ValueError):
        assemble(ev, pool[pool["event_id"] != ev.loc[0, "event_id"]].reset_index(drop=True), Q,
                 X[pool["event_id"].to_numpy() != ev.loc[0, "event_id"]])
    with pytest.raises(ValueError):
        assemble(ev.iloc[1:], pool, Q[1:], X)


# ---------- validation gate (mutation tests: each corruption must be caught) ----------
def test_validate_clean_dataset_passes():
    ev, pool, urls, emb = make_world()
    data, meta, *_ = build(ev, pool, urls, emb)
    assert validate(ev, pool, data, meta, {"train": 6, "dev": 6, "test": 6}) == []


EXPECT = {"count": "expected", "label": "label", "nan_items": "non-finite items", "q_norm": "unit-norm",
          "n_items": "items, events says", "kind_meta": "own/nbr counts", "missing_event": "missing from the dataset",
          "hours_neg": "outside [0, 72]", "post_open": "AFTER the event day's open", "bad_norm": "not standardized"}


@pytest.mark.parametrize("mutate", list(EXPECT))
def test_validate_catches_every_corruption_with_the_right_message(mutate):
    ev, pool, urls, emb = make_world()
    data, meta, Q, X, (mu, sd) = build(ev, pool, urls, emb)
    expected = {"train": 6, "dev": 6, "test": 6}
    if mutate == "count":
        expected["dev"] = 7
    elif mutate == "label":
        data["test"][0]["label"] = 1 - data["test"][0]["label"]
    elif mutate == "nan_items":
        data["dev"][0]["items"][0, 0] = np.nan
    elif mutate == "q_norm":
        data["train"][0]["q"] = data["train"][0]["q"] * 2
    elif mutate == "n_items":
        data["train"][1]["items"] = data["train"][1]["items"][:-1]
    elif mutate == "kind_meta":
        k = meta["test"][0]["kind"].copy()
        k[0] = "nbr" if k[0] == "own" else "own"
        meta["test"][0]["kind"] = k
    elif mutate == "missing_event":
        data["dev"].pop()
        meta["dev"].pop()
        expected["dev"] = 5
    elif mutate == "hours_neg":
        pool = pool.copy()
        pool.loc[0, "hours_before_open"] = -1.0
    elif mutate == "post_open":
        pool = pool.copy()
        pool.loc[0, "ts"] = pool.loc[0, "open_ts"] + pd.Timedelta(minutes=1)
    elif mutate == "bad_norm":                       # normalization fit on the WRONG rows (offset mean) instead of train only
        data, meta = assemble(ev, pool, Q, item_matrix(pool, urls, emb, mu + 3.0, sd))
    issues = validate(ev, pool, data, meta, expected)
    assert any(EXPECT[mutate] in i for i in issues), f"'{mutate}' not caught as expected; got {issues}"


def test_validate_catches_normalization_fit_on_all_splits():
    ev, pool, urls, emb = make_world()
    ev2, pool2 = ev.copy(), pool.copy()
    pool2.loc[pool2["split"] != "train", "hours_before_open"] = 70.0          # dev/test differ strongly from train
    mu_all, sd_all = pool2["hours_before_open"].mean(), pool2["hours_before_open"].std()
    Q = np.vstack([np.eye(5, dtype=np.float32)[0]] * len(ev2))
    data, meta = assemble(ev2, pool2, Q, item_matrix(pool2, urls, emb, mu_all, sd_all))
    assert any("not standardized" in i for i in validate(ev2, pool2, data, meta))
    mu_tr, sd_tr = hours_stats(pool2)
    data, meta = assemble(ev2, pool2, Q, item_matrix(pool2, urls, emb, mu_tr, sd_tr))
    assert validate(ev2, pool2, data, meta) == []


# ---------- torch-dependent pieces (skipped automatically where torch is absent) ----------
def test_to_torch_format_matches_what_fit_narrative_expects():
    torch = pytest.importorskip("torch")
    ev, pool, urls, emb = make_world()
    data, *_ = build(ev, pool, urls, emb)
    t = to_torch(data)
    e = t["train"][0]
    assert isinstance(e["q"], torch.Tensor) and e["q"].dtype == torch.float32 and e["q"].ndim == 1
    assert e["items"].dtype == torch.float32 and e["items"].shape[1] == D + 1 and e["label"] in (0, 1)


def test_query_matrix_is_deterministic_eval_mode_and_gradient_free():
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from lookup.models.narrative_data import query_matrix

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.lin, self.drop = nn.Linear(5, 4), nn.Dropout(0.5)

        def forward(self, x, ei, ea):
            return nn.functional.normalize(self.drop(self.lin(x)), dim=-1)

    rng = np.random.default_rng(0)
    snap = {"x_text": rng.normal(size=(6, 3)).astype(np.float32), "x_price": rng.normal(size=(6, 2)).astype(np.float32),
            "edges": {"similar_text": (np.array([0]), np.array([1]), np.array([0.5])),
                      "corr": (np.array([2]), np.array([3]), np.array([0.4]))}}
    m = Tiny()
    m.train()                                              # query_matrix must switch it to eval itself
    a, b = query_matrix(m, snap), query_matrix(m, snap)
    assert np.array_equal(a, b) and a.shape == (6, 4) and not m.training
    assert np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-5)


def test_logged_checkpoint_sha_reads_log_and_refuses_to_guess(tmp_path):
    import json
    from lookup.models.narrative_data import logged_checkpoint_sha
    meta = {"type": "meta", "experiment": "g5b_checkpoint"}
    ck = lambda s: {"type": "checkpoint", "sha256": s, "size_kb": 204.3}
    d = tmp_path / "logs"
    d.mkdir()
    (d / "a.jsonl").write_text(json.dumps(meta) + "\r\n" + json.dumps({"type": "metric", "name": "reproduction_match", "value": 0.0}) + "\r\n")
    (d / "b.jsonl").write_text(json.dumps(meta) + "\r\n" + json.dumps(ck("abc123")) + "\r\n")
    (d / "c.jsonl").write_text(json.dumps(meta) + "\r\n" + json.dumps(ck("abc123")) + "\r\n")
    pat = str(d / "*.jsonl")
    assert logged_checkpoint_sha(pat) == "abc123"                          # failed run (no record) is ignored
    (d / "d.jsonl").write_text(json.dumps(ck("zzz999")) + "\r\n")
    with pytest.raises(ValueError):
        logged_checkpoint_sha(pat)                                         # two different values -> ambiguous
    with pytest.raises(ValueError):
        logged_checkpoint_sha(str(tmp_path / "nothing" / "*.jsonl"))       # none -> refuses