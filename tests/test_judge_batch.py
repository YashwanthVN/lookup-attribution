import pandas as pd

import lookup.judge.client as client_mod
from lookup.judge.batch import chunks
from lookup.judge.client import judge_batch
from lookup.judge.prompt import PROMPT_VERSION, build_batch_prompt, prompt_hash
from lookup.judge.parse import parse_batch_judgment


def _row(company, title, domain="d.com", hours=5.0, date="2026-03-04"):
    return {"target_company": company, "title": title, "domain": domain,
           "hours_before_open": hours, "date": pd.Timestamp(date), "pair_id": 0}


class _FakeResp:
    def __init__(self, text):
        self.text = text


def _fake_client(gen):
    return type("C", (), {"models": type("M", (), {"generate_content": staticmethod(gen)})()})()


def test_chunks_splits_correctly_including_remainder():
    assert list(chunks(range(7), 3)) == [[0, 1, 2], [3, 4, 5], [6]]
    assert list(chunks([], 3)) == []


def test_build_batch_prompt_deterministic_and_no_outcome_leak():
    items = [{"id": 0, "company": "Tata Motors", "date": "2026-03-04", "title": "Q3 profit jumps",
             "domain": "livemint.com", "hours_before_open": 5.2}]
    p1, p2 = build_batch_prompt(items), build_batch_prompt(items)
    assert p1 == p2
    for leak in ("z-score", "abnormal return", "% move", "direction", "up 8", "down 8"):
        assert leak not in p1.lower()


def test_prompt_hash_stable_and_independent_of_filled_batch():
    build_batch_prompt([{"id": 0, "company": "A", "date": "2026-01-01", "title": "x",
                        "domain": "d.com", "hours_before_open": 1.0}])
    h1 = prompt_hash()
    build_batch_prompt([{"id": 0, "company": "B", "date": "2026-01-02", "title": "y",
                        "domain": "e.com", "hours_before_open": 2.0}])
    assert prompt_hash() == h1                     # hash reflects the template, not any filled batch
    assert isinstance(PROMPT_VERSION, int)


def test_parse_full_batch():
    text = '{"judgments": [{"id": 0, "relevant": 1, "reason": "a"}, {"id": 1, "relevant": 0, "reason": "b"}]}'
    assert parse_batch_judgment(text, [0, 1]) == {0: {"relevant": 1, "reason": "a"}, 1: {"relevant": 0, "reason": "b"}}


def test_parse_missing_id_maps_to_none_others_unaffected():
    text = '{"judgments": [{"id": 0, "relevant": 1, "reason": "a"}]}'   # id 1 never returned
    out = parse_batch_judgment(text, [0, 1])
    assert out[0] == {"relevant": 1, "reason": "a"} and out[1] is None


def test_parse_out_of_range_value_on_one_item_does_not_lose_the_rest():
    # id 1 has relevant=5 (out of {0,1}); this item is still schema-VALID (an int), so it hits the
    # primary path and is individually rejected, without invalidating id 0.
    text = '{"judgments": [{"id": 0, "relevant": 1, "reason": "a"}, {"id": 1, "relevant": 5, "reason": "bad"}]}'
    out = parse_batch_judgment(text, [0, 1])
    assert out[0] == {"relevant": 1, "reason": "a"} and out[1] is None


def test_parse_fallback_salvages_item_missing_optional_reason():
    # id 1 is missing the required "reason" field -> invalidates the whole list[ItemJudgment] validation
    # under strict pydantic; the lenient per-item fallback still salvages BOTH items (id and relevant are
    # what matter for scoring; a missing reason just defaults to "").
    text = '{"judgments": [{"id": 0, "relevant": 1, "reason": "a"}, {"id": 1, "relevant": 0}]}'
    out = parse_batch_judgment(text, [0, 1])
    assert out[0] == {"relevant": 1, "reason": "a"} and out[1] == {"relevant": 0, "reason": ""}


def test_parse_fallback_drops_item_with_genuinely_unusable_id_or_relevant():
    # id 1's "relevant" field is a non-numeric string -> unsalvageable even in the lenient fallback
    text = '{"judgments": [{"id": 0, "relevant": 1, "reason": "a"}, {"id": 1, "relevant": "maybe"}]}'
    out = parse_batch_judgment(text, [0, 1])
    assert out[0] == {"relevant": 1, "reason": "a"} and out[1] is None


def test_parse_totally_malformed_text_all_none():
    assert parse_batch_judgment("not json", [0, 1, 2]) == {0: None, 1: None, 2: None}


def test_parse_ignores_unexpected_ids():
    assert parse_batch_judgment('{"judgments": [{"id": 99, "relevant": 1, "reason": "a"}]}', [0]) == {0: None}


def test_judge_batch_happy_path_one_call_for_whole_batch():
    calls = []

    def gen(**kw):
        calls.append(kw)
        return _FakeResp('{"judgments": [{"id": 0, "relevant": 1, "reason": "a"}, '
                        '{"id": 1, "relevant": 0, "reason": "b"}]}')

    out = judge_batch(_fake_client(gen), "m", [_row("A", "t1"), _row("B", "t2")], min_interval_s=0.0)
    assert len(calls) == 1                          # ONE request judged BOTH pairs
    assert [r["ok"] for r in out] == [True, True]
    assert [r["relevant"] for r in out] == [1, 0]


def test_judge_batch_partial_success_does_not_retry(monkeypatch):
    slept = []
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: slept.append(s))
    calls = []

    def gen(**kw):
        calls.append(kw)
        return _FakeResp('{"judgments": [{"id": 0, "relevant": 1, "reason": "a"}]}')   # id 1 missing

    out = judge_batch(_fake_client(gen), "m", [_row("A", "t1"), _row("B", "t2")], retries=5, min_interval_s=0.0)
    assert len(calls) == 1 and not slept             # accepted partial batch, did NOT retry the whole thing
    assert out[0]["ok"] and not out[1]["ok"]
    assert out[1]["error"] == "missing_from_batch_response"


def test_judge_batch_retries_transient_error_then_succeeds(monkeypatch):
    slept = []
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: slept.append(s))
    calls = [0]

    def gen(**kw):
        calls[0] += 1
        if calls[0] == 1:
            raise RuntimeError("transient network blip")
        return _FakeResp('{"judgments": [{"id": 0, "relevant": 1, "reason": "a"}]}')

    out = judge_batch(_fake_client(gen), "m", [_row("A", "t1")], retries=3, sleep_s=2.0, min_interval_s=0.0)
    assert calls[0] == 2 and out[0]["ok"]
    assert slept == [2.0]                            # transient backoff schedule (attempt 0 -> 2.0s)


def test_judge_batch_rate_limit_backs_off_harder(monkeypatch):
    slept = []
    monkeypatch.setattr(client_mod.time, "sleep", lambda s: slept.append(s))

    def gen(**kw):
        raise RuntimeError("429 RESOURCE_EXHAUSTED")

    out = judge_batch(_fake_client(gen), "m", [_row("A", "t1")], retries=3, sleep_s=2.0,
                      rate_limit_base_s=5.0, min_interval_s=0.0)
    assert not out[0]["ok"] and "429" in out[0]["error"]
    assert slept == [5.0, 20.0]                       # rate-limit backoff schedule, not the transient one