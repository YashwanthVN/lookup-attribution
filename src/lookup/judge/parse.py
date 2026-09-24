"""Parses and validates a BATCHED judge response. Never raises -> returns a dict keyed by the batch-local
id, with an entry for every expected id (missing/malformed ones mapped to None), so a single bad item in an
otherwise-good batch of `batch_size` doesn't cost the rest."""
import json
import re

from lookup.judge.prompt import BatchJudgeResponse

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_batch_judgment(text: str, expected_ids: list[int]) -> dict[int, dict | None]:
    out: dict[int, dict | None] = {i: None for i in expected_ids}
    if not isinstance(text, str) or not text.strip():
        return out
    cleaned = _FENCE.sub("", text.strip())
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not m:
            return out
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return out
    try:
        parsed = BatchJudgeResponse.model_validate(obj)
    except Exception:  # noqa: BLE001 - one broken item invalidates strict list validation for the WHOLE
                       # batch under pydantic; fall back to lenient per-item salvage rather than lose it all
        judgments = obj.get("judgments") if isinstance(obj, dict) else None
        if not isinstance(judgments, list):
            return out
        for raw in judgments:
            if not isinstance(raw, dict) or "id" not in raw:
                continue
            try:
                iid, rel = int(raw["id"]), int(raw["relevant"])
            except (TypeError, ValueError, KeyError):
                continue
            if iid in out and rel in (0, 1):
                out[iid] = {"relevant": rel, "reason": str(raw.get("reason", ""))[:500]}
        return out
    for item in parsed.judgments:
        if item.id in out and item.relevant in (0, 1):
            out[item.id] = {"relevant": item.relevant, "reason": item.reason[:500]}
    return out