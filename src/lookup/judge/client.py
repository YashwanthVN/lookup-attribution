"""Thin Gemini wrapper: ONE request judges a whole batch of pairs, with retry/backoff, rate limiting, and
a raw-response record for auditability. The retry/backoff LOGIC and the batch-aggregation logic below are
unit-tested offline with a fake client; the real network call is exercised for real by the experiment
scripts."""
import time

from google.genai import types

from lookup.judge.parse import parse_batch_judgment
from lookup.judge.prompt import BatchJudgeResponse, build_batch_prompt

_last_call_t = [0.0]


def is_rate_limit(err: str | None) -> bool:
    e = (err or "").lower()
    return "429" in e or "resource_exhausted" in e or "rate limit" in e or "quota" in e


def next_sleep(attempt: int, rate_limited: bool, base_s: float, rate_limit_base_s: float) -> float:
    """Exponential backoff; rate-limit errors back off much harder than transient ones
    (e.g. base_s=2 -> 2,4,6s for transient; rate_limit_base_s=5 -> 5,20,80s for 429s)."""
    return rate_limit_base_s * (4 ** attempt) if rate_limited else base_s * (attempt + 1)


def _config():
    return types.GenerateContentConfig(
        temperature=0,
        response_mime_type="application/json",
        response_schema=BatchJudgeResponse,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )


def judge_batch(client, model: str, rows: list, retries: int = 5, sleep_s: float = 2.0,
                rate_limit_base_s: float = 5.0, min_interval_s: float = 0.0) -> list[dict]:
    """rows: list of row-likes (dict or pandas Series) each with target_company, date, title, domain,
    hours_before_open. Returns one result dict per row, SAME order as `rows`, each with
    ok/relevant/reason/raw/attempts/error.

    Design choice: if a response parses with SOME but not all ids present, we do NOT retry the whole
    batch -- at temperature=0 a retry is unlikely to recover the missing ones, and retrying burns RPM
    budget for no expected gain. The missing items are reported as failed (error="missing_from_batch_response")
    and can be re-run in a smaller follow-up batch if needed."""
    items = [{"id": i, "company": r["target_company"], "date": r["date"].strftime("%Y-%m-%d"),
             "title": r["title"] or "", "domain": r["domain"] or "",
             "hours_before_open": float(r["hours_before_open"])} for i, r in enumerate(rows)]
    prompt = build_batch_prompt(items)
    expected = list(range(len(rows)))
    last_err, raw_text, parsed, attempt = None, None, {}, 0
    for attempt in range(retries):
        if min_interval_s > 0:
            wait = min_interval_s - (time.monotonic() - _last_call_t[0])
            if wait > 0:
                time.sleep(wait)
        try:
            _last_call_t[0] = time.monotonic()
            resp = client.models.generate_content(model=model, contents=prompt, config=_config())
            raw_text = getattr(resp, "text", None)
            parsed = parse_batch_judgment(raw_text, expected)
            if any(v is not None for v in parsed.values()):
                break                      # at least partial success -> stop; report per-item below
            last_err = f"unparseable_response: {str(raw_text)[:200]!r}"
        except Exception as e:  # noqa: BLE001 - external API, log and retry rather than crash a long run
            last_err = f"{type(e).__name__}: {e}"
        if attempt < retries - 1:
            time.sleep(next_sleep(attempt, is_rate_limit(last_err), sleep_s, rate_limit_base_s))

    out = []
    for i, r in enumerate(rows):
        v = parsed.get(i)
        if v is not None:
            out.append({**v, "raw": raw_text, "ok": True, "attempts": attempt + 1, "error": None})
        else:
            out.append({"relevant": None, "reason": None, "raw": raw_text, "ok": False,
                       "attempts": attempt + 1, "error": last_err or "missing_from_batch_response"})
    return out