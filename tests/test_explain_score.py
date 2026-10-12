import json

import numpy as np
import pandas as pd
import pytest

from lookup.explain.frozen import CONDITIONS, current_state, freeze, load_frozen
from lookup.explain.score import (abstention_by_relevance, audit_report, cohen_kappa_binary, event_frame, paired_contrast,
                                  summarize_metrics)

GC = {"gen_model": "g", "judge_model": "j", "k": 3, "judge_batch": 5}


def test_freeze_roundtrip_refuses_overwrite_and_detects_drift(tmp_path, monkeypatch):
    p = tmp_path / "f.json"
    with pytest.raises(SystemExit):
        load_frozen(GC, p)                                                       # nothing frozen yet
    freeze(GC, p)
    assert load_frozen(GC, p)["conditions"] == CONDITIONS
    with pytest.raises(SystemExit):
        freeze(GC, p)                                                            # never silently re-freeze
    with pytest.raises(SystemExit):
        load_frozen({**GC, "judge_model": "other"}, p)                           # model drift
    import lookup.explain.prompt as pr
    monkeypatch.setattr(pr, "GROUNDED_RULES", pr.GROUNDED_RULES + " x")
    with pytest.raises(SystemExit):
        load_frozen(GC, p)                                                       # generator prompt drift


def _sent(text, cites=(), inv=0):
    return {"text": text, "cites": list(cites), "n_invalid_cites": inv}


def _gen(rows):
    return pd.DataFrame([{"event_id": e, "condition": c, "ok": ok, "abstain": ab, "explanation": json.dumps(s)} for e, c, ok, ab, s in rows])


def _judge(rows):
    return pd.DataFrame([{"event_id": e, "condition": c, "sentence": i, "type": t, "support": s, "cites": json.dumps(ci)}
                         for e, c, i, t, s, ci in rows])


def test_event_frame_counts_abstention_failure_and_judge_failure():
    gen = _gen([("e1", "ce", True, False, [_sent("a", [1]), _sent("b", [2], 1), _sent("c")]),
                ("e2", "ce", True, True, []),
                ("e3", "ce", False, None, []),
                ("e4", "ce", True, False, [_sent("x", [1])])])                    # e4 answered but never judged
    judge = _judge([("e1", "ce", 1, "factual_claim", "supported_by_cited", [1]), ("e1", "ce", 2, "factual_claim", "supported_by_other_pool", [2]),
                    ("e1", "ce", 3, "factual_claim", "unsupported", [])])
    rel = {("e1", "ce", 1): 1, ("e1", "ce", 2): 0}
    f = event_frame(gen, judge, rel).set_index("event_id")
    r = f.loc["e1"]
    assert (r["factual"], r["supported"], r["unsupported_or_contradicted"], r["cited_sentences"], r["supported_by_cited"]) == (3, 2, 1, 2, 1)
    assert r["unsupported_share"] == pytest.approx(1 / 3) and r["citation_precision"] == pytest.approx(0.5) and r["relevant_supported"] == 1
    assert r["invalid_cites"] == 1 and r["abstain"] == 0 and r["sentences"] == 3
    a = f.loc["e2"]
    assert a["abstain"] == 1 and a["supported"] == 0 and a["unsupported_or_contradicted"] == 0 and np.isnan(a["unsupported_share"])
    d = f.loc["e3"]
    assert d["failed"] == 1 and np.isnan(d["abstain"]) and np.isnan(d["supported"])
    j = f.loc["e4"]
    assert j["abstain"] == 0 and np.isnan(j["supported"]) and np.isnan(j["unsupported_or_contradicted"]) and j["sentences"] == 1


def test_relevant_supported_requires_supported_by_cited_and_a_relevant_cited_item():
    gen = _gen([("e1", "ce", True, False, [_sent("a", [1]), _sent("b", [1]), _sent("c", [2])])])
    judge = _judge([("e1", "ce", 1, "factual_claim", "supported_by_cited", [1]), ("e1", "ce", 2, "factual_claim", "supported_by_other_pool", [1]),
                    ("e1", "ce", 3, "factual_claim", "supported_by_cited", [2])])
    f = event_frame(gen, judge, {("e1", "ce", 1): 1, ("e1", "ce", 2): 0}).iloc[0]
    assert f["relevant_supported"] == 1                                              # only S1: cited AND cited item relevant


def _frame():
    rng = np.random.default_rng(0)
    ev = [f"e{i}" for i in range(60)]
    rows = []
    for e in ev:
        rows.append({"event_id": e, "condition": "ce", "failed": 0, "abstain": 0.0, "unsupported_or_contradicted": 0.0 + (rng.random() < 0.05), "supported": 2.0})
        rows.append({"event_id": e, "condition": "forced", "failed": 0, "abstain": 0.0, "unsupported_or_contradicted": 2.5 + rng.random(), "supported": 0.2})
    f = pd.DataFrame(rows)
    f.loc[(f.condition == "forced") & (f.event_id.isin(["e0", "e1"])), ["failed", "unsupported_or_contradicted", "supported"]] = [1, np.nan, np.nan]
    return f


def test_paired_contrast_uses_common_events_and_has_right_sign():
    d, lo, hi, n = paired_contrast(_frame(), "ce", "forced", "unsupported_or_contradicted", 400, 1)
    assert n == 58 and d < -2.0 and hi < 0                                          # grounded has far fewer unsupported sentences
    d2, lo2, hi2, _ = paired_contrast(_frame(), "ce", "forced", "supported", 400, 1)
    assert d2 > 1.5 and lo2 > 0
    assert paired_contrast(_frame(), "ce", "nonexistent", "supported", 10, 1) is None


def test_summarize_metrics_drops_nan_and_reports_counts():
    s = summarize_metrics(_frame(), ["supported"], 200, 3).set_index("condition")
    assert s.loc["forced", "n_events"] == 58 and s.loc["forced", "n_failed"] == 2 and s.loc["ce", "mean"] == pytest.approx(2.0)
    assert s.loc["ce", "lo"] <= 2.0 <= s.loc["ce", "hi"]


def test_abstention_by_relevance_hand_computed():
    gen = pd.DataFrame({"event_id": ["a", "b", "c", "d"], "condition": ["ce"] * 4, "ok": [True] * 4, "abstain": [True, False, True, True]})
    evid = pd.DataFrame({"event_id": ["a", "b", "c", "d"], "condition": ["ce"] * 4, "link_isin": ["X"] * 4, "url": ["u"] * 4})
    rel = {("a", "X", "u"): 1, ("b", "X", "u"): 1}                                    # a, b have a relevant item; c, d do not
    t = abstention_by_relevance(gen, evid, rel).set_index("evidence_has_relevant")
    assert t.loc[True, "events"] == 2 and t.loc[True, "abstained"] == 1 and t.loc[False, "abstained"] == 2 and t.loc[False, "abstain_rate"] == 1.0


def test_kappa_and_audit_report():
    assert cohen_kappa_binary([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)
    assert cohen_kappa_binary([1, 1, 0, 0], [0, 0, 1, 1]) == pytest.approx(-1.0)
    h = np.array([1, 1, 1, 0, 0, 0, 0, 1])
    j = np.array([1, 1, 0, 0, 0, 1, 0, 1])
    r = audit_report(h, j)
    assert r["n"] == 8 and r["agreement"] == pytest.approx(6 / 8) and r["judge_supported_n"] == 4 and r["judge_unsupported_n"] == 4
    assert r["human_agrees_when_judge_supported"] == pytest.approx(3 / 4) and r["human_agrees_when_judge_unsupported"] == pytest.approx(3 / 4)
    from sklearn.metrics import cohen_kappa_score
    assert r["kappa"] == pytest.approx(cohen_kappa_score(h, j))