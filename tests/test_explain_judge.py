import json

import pytest

import lookup.explain.judge as jd
from lookup.explain.judge import (HEADER, build_item_text, build_judge_prompt, judge_explanations, judge_hash, parse_judge_batch)

ITEM = {"company": "Acme Ltd", "date": "2026-03-04", "ar": -0.042,
        "pool": [{"title": "Acme posts record profit", "hours_before_open": 5.25}, {"title": None, "hours_before_open": 30.0}],
        "sentences": [{"text": "Acme posted record profit.", "cite_titles": ["Acme posts record profit"]},
                      {"text": "Margins widened.", "cite_titles": []}]}


def test_item_text_has_move_pool_numbered_sentences_and_cites():
    t = build_item_text(3, ITEM)
    assert t.startswith("[3] Company: Acme Ltd") and "Date (IST): 2026-03-04" in t and "Observed move: -4.2%" in t
    assert '- "Acme posts record profit" (5.2h before open)' in t or "5.3h" in t
    assert 'S1: Acme posted record profit. | cites: "Acme posts record profit"' in t and "S2: Margins widened. | cites: none" in t


def test_prompt_assembles_header_and_all_items_with_local_ids():
    p = build_judge_prompt([ITEM, ITEM])
    assert p.startswith(HEADER) and "[0] Company" in p and "[1] Company" in p
    assert "Do NOT use outside knowledge" in p and "EXACTLY ONE entry per item id" in p
    assert "Be strict:" in p and "ALL of its specifics" in p and "Do not infer" in p and "itself connects the price move" in p


def test_judge_hash_stable_and_sensitive(monkeypatch):
    h = judge_hash()
    assert h == judge_hash() and len(h) == 16
    monkeypatch.setattr(jd, "HEADER", jd.HEADER + " x")
    assert jd.judge_hash() != h


def _resp(items):
    return json.dumps({"items": items})


def _s(n, t="factual_claim", sup="supported_by_cited", reason="ok"):
    return {"sentence": n, "type": t, "support": sup, "reason": reason}


def test_parse_valid_fenced_and_enum_coercion():
    txt = _resp([{"id": 0, "sentences": [_s(1), _s(2, "non_factual", "unsupported")]}])
    r = parse_judge_batch("```json\n" + txt + "\n```", {0: 2})
    assert r[0][0]["support"] == "supported_by_cited" and r[0][1]["type"] == "non_factual" and r[0][1]["support"] == "not_applicable"
    assert parse_judge_batch("blah " + txt, {0: 2})[0] is not None


def test_parse_items_must_be_complete_and_valid_else_none():
    good = {"id": 0, "sentences": [_s(1)]}
    missing_sentence = {"id": 1, "sentences": [_s(1)]}                                       # expects 2 sentences
    bad_enum = {"id": 2, "sentences": [_s(1, sup="maybe")]}
    bad_type = {"id": 3, "sentences": [_s(1, t="opinion")]}
    dup = {"id": 4, "sentences": [_s(1), _s(1)]}
    r = parse_judge_batch(_resp([good, missing_sentence, bad_enum, bad_type, dup]), {0: 1, 1: 2, 2: 1, 3: 1, 4: 2})
    assert r[0] is not None and all(r[i] is None for i in (1, 2, 3, 4))
    assert parse_judge_batch(_resp([good]), {0: 1, 9: 1})[9] is None                          # an id the judge skipped
    assert parse_judge_batch(_resp([{"id": 7, "sentences": [_s(1)]}]), {0: 1}) == {0: None}   # an id nobody asked for is ignored


@pytest.mark.parametrize("text", ["", "not json", json.dumps({"foo": 1}), json.dumps({"items": "x"})])
def test_parse_garbage_never_raises(text):
    assert parse_judge_batch(text, {0: 1}) == {0: None}


class FakeResp:
    def __init__(self, text):
        self.text = text


class FakeClient:
    def __init__(self, script):
        self.script, self.calls = list(script), 0
        self.models = self

    def generate_content(self, model, contents, config):
        self.calls += 1
        it = self.script.pop(0)
        if isinstance(it, Exception):
            raise it
        return FakeResp(it)


@pytest.fixture
def sleeps(monkeypatch):
    rec = []
    monkeypatch.setattr(jd.time, "sleep", lambda s: rec.append(s))
    return rec


def test_judge_batch_success_partial_and_retry(sleeps):
    two = [ITEM, ITEM]
    full = _resp([{"id": 0, "sentences": [_s(1), _s(2)]}, {"id": 1, "sentences": [_s(1), _s(2, "factual_claim", "unsupported")]}])
    out = judge_explanations(FakeClient([full]), "m", two)
    assert [o["ok"] for o in out] == [True, True] and out[1]["sentences"][1]["support"] == "unsupported"
    part = _resp([{"id": 0, "sentences": [_s(1), _s(2)]}])                                     # item 1 missing: reported failed, no retry
    c = FakeClient([part])
    out = judge_explanations(c, "m", two)
    assert [o["ok"] for o in out] == [True, False] and out[1]["error"] and c.calls == 1
    c2 = FakeClient([RuntimeError("429 quota"), "garbage", full])
    out = judge_explanations(c2, "m", two, rate_limit_base_s=5.0, sleep_s=2.0)
    assert all(o["ok"] for o in out) and out[0]["attempts"] == 3 and sleeps[:2] == [5.0, 4.0]
    assert not any(o["ok"] for o in judge_explanations(FakeClient(["bad"] * 2), "m", two, retries=2))


def test_items_from_generations_resolves_cites_uses_full_pool_and_skips_abstentions():
    import pandas as pd
    from lookup.explain.judge import items_from_generations
    events = pd.DataFrame({"event_id": ["e1"], "company": ["Acme"], "date": pd.to_datetime(["2026-03-04"]), "ar": [0.05]})
    pool = pd.DataFrame({"event_id": ["e1"] * 4, "link_isin": ["A", "A", "B", "B"], "url": ["u0", "u1", "u2", "u2"],
                         "title": ["t0", "t1", "t2", "t2"], "hours_before_open": [1.0, 2.0, 3.0, 3.0]})            # u2 duplicated
    evid = pd.DataFrame({"event_id": ["e1", "e1"], "condition": ["cross_encoder"] * 2, "rank": [1, 2], "title": ["t1", "t0"]})
    sents = [{"text": "claim A", "cites": [2], "n_invalid_cites": 0}, {"text": "claim B", "cites": [], "n_invalid_cites": 0}]
    gen = pd.DataFrame({"event_id": ["e1"] * 4, "condition": ["cross_encoder", "random", "ungrounded", "bm25"],
                        "ok": [True, True, True, False], "abstain": [False, True, False, None],
                        "explanation": [json.dumps(sents), "[]", json.dumps(sents[1:]), "[]"]})
    items = items_from_generations(gen, evid, pool, events)
    assert [i["condition"] for i in items] == ["cross_encoder", "ungrounded"]                                       # abstained and failed rows skipped
    ce = items[0]
    assert ce["pool"] == [{"title": "t0", "hours_before_open": 1.0}, {"title": "t1", "hours_before_open": 2.0}, {"title": "t2", "hours_before_open": 3.0}]
    assert ce["sentences"][0]["cite_titles"] == ["t0"] and ce["sentences"][1]["cite_titles"] == [] and ce["ar"] == 0.05
    assert "cross_encoder" not in build_judge_prompt([ce]) and "condition" not in build_judge_prompt([ce]).lower().split("items:")[1]


def test_judge_flags_rate_limit_failures(sleeps):
    out = judge_explanations(FakeClient([RuntimeError("429 quota")] * 2), "m", [ITEM], retries=2)
    assert out[0]["ok"] is False and out[0]["rate_limited"] is True
    out2 = judge_explanations(FakeClient(["garbage"] * 2), "m", [ITEM], retries=2)
    assert out2[0]["rate_limited"] is False