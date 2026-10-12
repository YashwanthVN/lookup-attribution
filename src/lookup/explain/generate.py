"""One generation call with strict validation, retry/backoff and a raw-response record (mirrors lookup.judge.client).
The parser never raises. Retry/backoff logic is unit-tested offline with a fake client."""
import json
import re
import time

from lookup.explain.prompt import MAX_SENTENCES, Explanation, ForcedExplanation
from lookup.judge.client import is_rate_limit, next_sleep

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)
_last_call_t = [0.0]


def parse_explanation(text, n_evidence: int, forced: bool = False) -> dict:
    """-> {ok, abstain, sentences:[{text, cites, n_invalid_cites}], error}. Cites must be evidence numbers 1..n_evidence (duplicates
    removed, out-of-range ones dropped and COUNTED -- an invalid citation is a measurable defect, not a parse failure). Failures:
    unparseable JSON, abstain together with sentences, no sentences without abstaining, more than MAX_SENTENCES, empty text."""
    bad = lambda e: {"ok": False, "abstain": None, "sentences": [], "error": e}
    if not isinstance(text, str) or not text.strip():
        return bad("empty_response")
    cleaned = _FENCE.sub("", text.strip())
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not m:
            return bad("not_json")
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return bad("not_json")
    try:
        if forced:                                         # no abstain field exists in this condition
            f = ForcedExplanation.model_validate({"sentences": obj.get("sentences") if isinstance(obj, dict) else None})
            exp = Explanation(abstain=False, sentences=f.sentences)
        else:
            exp = Explanation.model_validate(obj)
    except Exception as e:  # noqa: BLE001
        return bad(f"schema: {str(e)[:120]}")
    if exp.abstain and exp.sentences:
        return bad("abstain_with_sentences")
    if not exp.abstain and not exp.sentences:
        return bad("no_sentences_and_not_abstaining")
    if len(exp.sentences) > MAX_SENTENCES:
        return bad("too_many_sentences")
    sents = []
    for s in exp.sentences:
        if not s.text.strip():
            return bad("empty_sentence")
        valid = sorted({c for c in s.cites if 1 <= c <= n_evidence})
        sents.append({"text": s.text.strip(), "cites": valid, "n_invalid_cites": len(set(s.cites)) - len(valid)})
    return {"ok": True, "abstain": bool(exp.abstain), "sentences": sents, "error": None}


def _config(forced: bool = False):
    from google.genai import types
    return types.GenerateContentConfig(
        temperature=0,
        response_mime_type="application/json",
        response_schema=ForcedExplanation if forced else Explanation,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )


def generate_explanation(client, model: str, prompt: str, n_evidence: int, retries: int = 5, sleep_s: float = 2.0,
                         rate_limit_base_s: float = 5.0, min_interval_s: float = 0.0, forced: bool = False) -> dict:
    """-> {ok, abstain, sentences, raw, attempts, error}."""
    last_err, raw, parsed, attempt = None, None, None, 0
    for attempt in range(retries):
        if min_interval_s > 0:
            wait = min_interval_s - (time.monotonic() - _last_call_t[0])
            if wait > 0:
                time.sleep(wait)
        try:
            _last_call_t[0] = time.monotonic()
            resp = client.models.generate_content(model=model, contents=prompt, config=_config(forced))
            raw = getattr(resp, "text", None)
            parsed = parse_explanation(raw, n_evidence, forced)
            if parsed["ok"]:
                break
            last_err = f"invalid_response: {parsed['error']}"
        except Exception as e:  # noqa: BLE001 - external API: log and retry rather than crash a long run
            last_err = f"{type(e).__name__}: {e}"
        if attempt < retries - 1:
            time.sleep(next_sleep(attempt, is_rate_limit(last_err), sleep_s, rate_limit_base_s))
    if parsed is not None and parsed["ok"]:
        return {"ok": True, "abstain": parsed["abstain"], "sentences": parsed["sentences"], "raw": raw,
                "attempts": attempt + 1, "error": None, "rate_limited": False}
    return {"ok": False, "abstain": None, "sentences": [], "raw": raw, "attempts": attempt + 1, "error": last_err,
            "rate_limited": is_rate_limit(last_err)}