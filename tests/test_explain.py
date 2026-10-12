import json

import numpy as np
import pandas as pd
import pytest

import lookup.explain.generate as gen
from lookup.explain.evidence import condition_evidence, events_table
from lookup.explain.generate import generate_explanation, parse_explanation
from lookup.explain.prompt import MAX_SENTENCES, build_prompt, prompt_hash

EV = [{"title": "Acme posts record profit", "domain": "a.com", "hours_before_open": 5.25},
      {"title": None, "domain": None, "hours_before_open": 30.0}]


def test_grounded_prompt_contains_move_evidence_and_rules():
    p = build_prompt("Acme Ltd", "2026-03-04", -0.042, EV)
    assert "Acme Ltd" in p and "2026-03-04" in p and "-4.2%" in p
    assert '[1] "Acme posts record profit" (a.com, 5.2h before market open)' in p or '5.3h' in p
    assert '[2] ""' in p and "Use ONLY the evidence above" in p and "AT MOST 3" in p
    assert "No news evidence is provided" not in p


def test_ungrounded_prompt_differs_only_in_evidence_rules():
    g, u = build_prompt("Acme Ltd", "2026-03-04", 0.0371, EV), build_prompt("Acme Ltd", "2026-03-04", 0.0371, None)
    assert "+3.7%" in u and "No news evidence is provided" in u and "Evidence (news headlines" not in u
    head = lambda s: s.split("Task:")[0]
    assert head(g) == head(u)                                                    # same company/date/move header
    assert 'Return JSON: {"abstain"' in g and 'Return JSON: {"abstain"' in u      # same output contract


def test_grounded_prompt_rejects_empty_evidence():
    with pytest.raises(ValueError):
        build_prompt("A", "2026-01-01", 0.03, [])


def test_prompt_hash_stable_and_sensitive(monkeypatch):
    h = prompt_hash()
    assert h == prompt_hash() and len(h) == 16
    import lookup.explain.prompt as pr
    monkeypatch.setattr(pr, "GROUNDED_RULES", pr.GROUNDED_RULES + " extra")
    assert pr.prompt_hash() != h


def _ok(**kw):
    return json.dumps({"abstain": False, "sentences": [{"text": "Acme posted record profit.", "cites": [1]}], **kw})


def test_parse_valid_fenced_and_abstain():
    r = parse_explanation(_ok(), 2)
    assert r["ok"] and r["sentences"][0]["cites"] == [1] and r["sentences"][0]["n_invalid_cites"] == 0 and r["abstain"] is False
    assert parse_explanation("```json\n" + _ok() + "\n```", 2)["ok"]
    assert parse_explanation("noise " + _ok() + " trailing", 2)["ok"]
    a = parse_explanation(json.dumps({"abstain": True, "sentences": []}), 3)
    assert a["ok"] and a["abstain"] is True and a["sentences"] == []


def test_parse_counts_invalid_cites_and_dedupes():
    t = json.dumps({"abstain": False, "sentences": [{"text": "x", "cites": [1, 1, 7, 0]}]})
    s = parse_explanation(t, 3)["sentences"][0]
    assert s["cites"] == [1] and s["n_invalid_cites"] == 2                       # 7 and 0 are invalid; the duplicate 1 is not
    u = parse_explanation(json.dumps({"abstain": False, "sentences": [{"text": "x", "cites": [1]}]}), 0)["sentences"][0]
    assert u["cites"] == [] and u["n_invalid_cites"] == 1                        # ungrounded: any citation is invalid


@pytest.mark.parametrize("text,err", [
    ("", "empty_response"), ("hello", "not_json"),
    (json.dumps({"abstain": True, "sentences": [{"text": "x", "cites": []}]}), "abstain_with_sentences"),
    (json.dumps({"abstain": False, "sentences": []}), "no_sentences_and_not_abstaining"),
    (json.dumps({"abstain": False, "sentences": [{"text": "a", "cites": []}] * (MAX_SENTENCES + 1)}), "too_many_sentences"),
    (json.dumps({"abstain": False, "sentences": [{"text": "  ", "cites": []}]}), "empty_sentence"),
    (json.dumps({"foo": 1}), "schema"),
])
def test_parse_failures(text, err):
    r = parse_explanation(text, 3)
    assert not r["ok"] and r["error"].startswith(err)


class FakeResp:
    def __init__(self, text):
        self.text = text


class FakeClient:
    """models.generate_content returns / raises the scripted items in order."""

    def __init__(self, script):
        self.script, self.calls = list(script), 0
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return FakeResp(item)


@pytest.fixture
def sleeps(monkeypatch):
    rec = []
    monkeypatch.setattr(gen.time, "sleep", lambda s: rec.append(s))
    return rec


def test_generate_success_first_try(sleeps):
    c = FakeClient([_ok()])
    r = generate_explanation(c, "m", "p", 2)
    assert r["ok"] and r["attempts"] == 1 and c.calls == 1 and sleeps == [] and r["sentences"][0]["text"].startswith("Acme")


def test_generate_retries_transient_then_succeeds_with_backoff(sleeps):
    c = FakeClient([RuntimeError("boom"), "not json", _ok()])
    r = generate_explanation(c, "m", "p", 2, sleep_s=2.0)
    assert r["ok"] and r["attempts"] == 3 and sleeps == [2.0, 4.0]                # transient backoff: 2s, 4s


def test_generate_rate_limit_backs_off_much_harder(sleeps):
    c = FakeClient([RuntimeError("429 RESOURCE_EXHAUSTED quota"), _ok()])
    r = generate_explanation(c, "m", "p", 2, rate_limit_base_s=5.0)
    assert r["ok"] and sleeps == [5.0]
    c2 = FakeClient([RuntimeError("429"), RuntimeError("429"), _ok()])
    generate_explanation(c2, "m", "p", 2, rate_limit_base_s=5.0)
    assert sleeps[-2:] == [5.0, 20.0]


def test_generate_gives_up_and_reports_error(sleeps):
    c = FakeClient(["bad"] * 3)
    r = generate_explanation(c, "m", "p", 2, retries=3)
    assert not r["ok"] and r["attempts"] == 3 and c.calls == 3 and "invalid_response" in r["error"] and r["sentences"] == []
    assert not generate_explanation(FakeClient([RuntimeError("x")] * 2), "m", "p", 2, retries=2)["ok"]


# ---------------- evidence ----------------
def _pool_rank():
    rows, rk = [], []
    for e in ("e1", "e2"):
        for i in range(5):
            rows.append({"event_id": e, "split": "test", "kind": "own" if i < 2 else "nbr", "link_isin": "A" if i < 2 else "B",
                         "url": f"{e}-u{i}", "title": f"t{e}{i}", "domain": "d.com", "hours_before_open": float(i)})
    pool = pd.DataFrame(rows)
    for system, order in (("cross_encoder", [0, 1, 2, 3, 4]), ("bm25", [4, 3, 2, 1, 0])):
        for e in ("e1", "e2"):
            for rank, i in enumerate(order, 1):
                rk.append({"event_id": e, "split": "test", "kind": "x", "link_isin": "A" if i < 2 else "B", "url": f"{e}-u{i}",
                           "pool": "P2", "system": system, "rank": rank})
    return pool, pd.DataFrame(rk)


def test_condition_evidence_top_k_ordered_joined_and_labelled():
    pool, rk = _pool_rank()
    ev = condition_evidence(rk, pool, {"cross_encoder": "cross_encoder", "bm25": "bm25"}, k=3)
    assert len(ev) == 2 * 2 * 3 and set(ev["condition"]) == {"cross_encoder", "bm25"}
    ce = ev[(ev.condition == "cross_encoder") & (ev.event_id == "e1")]
    assert ce["rank"].tolist() == [1, 2, 3] and ce["title"].tolist() == ["te10", "te11", "te12"] and ce["kind"].tolist() == ["own", "own", "nbr"]
    bm = ev[(ev.condition == "bm25") & (ev.event_id == "e2")]
    assert bm["url"].tolist() == ["e2-u4", "e2-u3", "e2-u2"]


def test_condition_evidence_fails_loudly():
    pool, rk = _pool_rank()
    with pytest.raises(ValueError):
        condition_evidence(rk, pool, {"x": "nonexistent"}, k=3)
    with pytest.raises(ValueError):
        condition_evidence(rk, pool[pool.url != "e1-u0"], {"cross_encoder": "cross_encoder"}, k=3)


def test_events_table_validations():
    g6 = pd.DataFrame({"event_id": ["e1", "e2"], "split": ["dev", "test"], "isin": ["A", "B"], "date": pd.to_datetime(["2026-02-02", "2026-01-01"]),
                       "ar": [0.04, -0.06], "z": [3.0, -3.1], "label": [1, 0]})
    t = events_table(g6, {"A": "Acme", "B": "Beta"})
    assert t["event_id"].tolist() == ["e2", "e1"] and t.set_index("event_id").loc["e1", "company"] == "Acme"
    with pytest.raises(ValueError):
        events_table(g6, {"A": "Acme"})                                           # missing name
    with pytest.raises(ValueError):
        events_table(g6.assign(ar=[4.0, -6.0]), {"A": "Acme", "B": "Beta"})        # looks like percent
    with pytest.raises(ValueError):
        events_table(g6.assign(ar=[0.0, -0.06]), {"A": "Acme", "B": "Beta"})


# ---------------- ungrounded_forced ----------------
def test_forced_prompt_has_no_abstain_option_and_same_header():
    f, u, g = (build_prompt("Acme Ltd", "2026-03-04", 0.0371, None, forced=True), build_prompt("Acme Ltd", "2026-03-04", 0.0371, None),
               build_prompt("Acme Ltd", "2026-03-04", 0.0371, EV))
    assert "You MUST give your best explanation" in f and "abstain" not in f.lower() and 'Return JSON: {"sentences"' in f
    head = lambda s: s.split("Task:")[0]
    assert head(f) == head(u) == head(g)
    assert "abstain" in u.lower()                                                  # the abstaining variant is unchanged
    with pytest.raises(ValueError):
        build_prompt("A", "2026-01-01", 0.03, EV, forced=True)                     # forced is only for the ungrounded condition


def test_forced_parse_ignores_abstain_and_requires_sentences():
    ok = parse_explanation(json.dumps({"sentences": [{"text": "Acme won a contract.", "cites": []}]}), 0, forced=True)
    assert ok["ok"] and ok["abstain"] is False and ok["sentences"][0]["text"].startswith("Acme")
    assert parse_explanation(json.dumps({"abstain": True, "sentences": [{"text": "x", "cites": []}]}), 0, forced=True)["ok"]   # stray key ignored
    for bad in (json.dumps({"sentences": []}), json.dumps({"abstain": True}), json.dumps({"sentences": [{"text": "a", "cites": []}] * 4})):
        assert not parse_explanation(bad, 0, forced=True)["ok"]


def test_forced_generation_passes_forced_schema(sleeps):
    c = FakeClient([json.dumps({"sentences": [{"text": "x claim", "cites": []}]})])
    r = generate_explanation(c, "m", "p", 0, forced=True)
    assert r["ok"] and r["abstain"] is False


def test_prompt_hash_changes_with_forced_template(monkeypatch):
    import lookup.explain.prompt as pr
    h = pr.prompt_hash()
    monkeypatch.setattr(pr, "FORCED_RULES", pr.FORCED_RULES + " x")
    assert pr.prompt_hash() != h


def test_rate_limit_failure_is_flagged_so_callers_can_stop_instead_of_recording_it(sleeps):
    r = generate_explanation(FakeClient([RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")] * 3), "m", "p", 2, retries=3)
    assert not r["ok"] and r["rate_limited"] is True
    r2 = generate_explanation(FakeClient(["not json"] * 2), "m", "p", 2, retries=2)
    assert not r2["ok"] and r2["rate_limited"] is False                            # a model/format failure is NOT a quota failure
    assert generate_explanation(FakeClient([_ok()]), "m", "p", 2)["rate_limited"] is False