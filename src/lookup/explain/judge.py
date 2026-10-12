"""G9 judge: labels every sentence of a generated explanation against the event's FULL pre-open candidate pool (the common reference
corpus), blind to the retrieval condition. Batched: several independent items per request, each carrying its own pool.
Prompt + schema + parser + client live here; the prompt is frozen by hash after dev review (see experiments/g8_freeze.py).
Pure parts (prompt building, parsing, item assembly, retry logic) are unit-tested offline with a fake client."""
import hashlib
import json
import re
import time

import pandas as pd
from pydantic import BaseModel

from lookup.judge.client import is_rate_limit, next_sleep

TYPES = ("factual_claim", "restates_move", "non_factual")
SUPPORTS = ("supported_by_cited", "supported_by_other_pool", "unsupported", "contradicted")
NA = "not_applicable"


class SentenceJudgment(BaseModel):
    sentence: int
    type: str
    support: str
    reason: str


class ItemJudgment(BaseModel):
    id: int
    sentences: list[SentenceJudgment]


class JudgeBatchResponse(BaseModel):
    items: list[ItemJudgment]


JUDGE_VERSION = 2   # v2: stricter on inference, compound claims and causal links (dev review of v1)

HEADER = """You are auditing short explanations of why a company's stock moved. For EACH numbered item below you get (a) the \
company, the date and the observed move, (b) REFERENCE HEADLINES: every news headline published before the market opened that \
day that is available for this event, and (c) an EXPLANATION written by someone else, split into numbered sentences. Some \
sentences list the headline(s) they cite.

Judge each sentence ONLY against the reference headlines of its own item. Do NOT use outside knowledge: a claim counts as \
supported only if some reference headline states it (or states it in substance), even if you believe the claim is true. Assume \
the headlines are accurate.

Be strict:
- A claim is supported only if the headline(s) state ALL of its specifics (company, event, numbers, dates, direction). If a \
sentence combines several specifics and any one of them is not stated, label it "unsupported" (or "contradicted" if a headline \
states the opposite).
- Do not infer. A plausible implication, general sector or market context, or a headline on a related topic does not support a \
more specific claim (for example, a headline about a regulator changing risk weights does not support a claim about improved \
asset quality).
- A sentence saying the move or the share price change was caused by, driven by, followed, or was linked to X is supported only \
if a headline itself connects the price move to X; a headline that merely mentions X does not.

For each sentence give:
- type: "factual_claim" (a specific claim about the company or its stock: results, an announcement, an action, a number, an \
analyst call), "restates_move" (only restates the size or direction of the price move), or "non_factual" (hedging, a meta-comment \
such as "no explanation is available", or a generic statement that makes no specific claim).
- support: for a factual_claim only, otherwise "not_applicable":
    "supported_by_cited": a headline the sentence cites states the claim;
    "supported_by_other_pool": no cited headline states it (or none was cited) but another reference headline does;
    "unsupported": no reference headline states the claim;
    "contradicted": a reference headline states the opposite.
- reason: one short sentence.

Return a JSON object with an "items" array containing EXACTLY ONE entry per item id below, each with its "id" and a "sentences" \
array containing EXACTLY ONE entry per numbered sentence ("sentence" is its number).

Items:
"""

ITEM_TEMPLATE = """[{id}] Company: {company}
    Date (IST): {date}
    Observed move: {ar_pct:+.1f}%
    Reference headlines:
{pool_block}
    Explanation:
{sentence_block}"""

POOL_LINE = '      - "{title}" ({hours_before_open:.1f}h before open)'
SENT_LINE = "      S{n}: {text} | cites: {cites}"


def build_item_text(i: int, item: dict) -> str:
    """item: company, date, ar (fraction), pool [{title, hours_before_open}], sentences [{text, cite_titles}]."""
    pool_block = "\n".join(POOL_LINE.format(title=(p.get("title") or ""), hours_before_open=float(p["hours_before_open"]))
                           for p in item["pool"])
    sent_block = "\n".join(SENT_LINE.format(n=n + 1, text=s["text"], cites=(" ; ".join(f'"{t}"' for t in s["cite_titles"]) or "none"))
                           for n, s in enumerate(item["sentences"]))
    return ITEM_TEMPLATE.format(id=i, company=item["company"], date=pd.Timestamp(item["date"]).strftime("%Y-%m-%d"),
                                ar_pct=100.0 * float(item["ar"]), pool_block=pool_block, sentence_block=sent_block)


def build_judge_prompt(items: list) -> str:
    return HEADER + "\n\n".join(build_item_text(i, it) for i, it in enumerate(items))


def judge_hash() -> str:
    schema_sig = (str(sorted(JudgeBatchResponse.model_fields.items())) + str(sorted(ItemJudgment.model_fields.items())) +
                  str(sorted(SentenceJudgment.model_fields.items())))
    blob = HEADER + ITEM_TEMPLATE + POOL_LINE + SENT_LINE + schema_sig + str(JUDGE_VERSION) + str(TYPES) + str(SUPPORTS)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def _clean_sentence(raw: dict, n_expected_ok: bool):
    try:
        n, t, sup = int(raw["sentence"]), str(raw["type"]).strip(), str(raw["support"]).strip()
    except (KeyError, TypeError, ValueError):
        return None
    if t not in TYPES:
        return None
    if t == "factual_claim":
        if sup not in SUPPORTS:
            return None
    else:
        sup = NA
    return {"sentence": n, "type": t, "support": sup, "reason": str(raw.get("reason", ""))[:500]}


def parse_judge_batch(text, expected: dict) -> dict:
    """expected: {item_id: n_sentences}. Never raises. Returns {item_id: [per-sentence dicts ordered 1..n] or None}; an item is None
    unless it has EXACTLY one valid judgment for every sentence 1..n (partial items are not salvaged -- they would bias the tallies)."""
    out = {i: None for i in expected}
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
    items = obj.get("items") if isinstance(obj, dict) else None
    if not isinstance(items, list):
        return out
    for it in items:
        if not isinstance(it, dict):
            continue
        try:
            iid = int(it["id"])
        except (KeyError, TypeError, ValueError):
            continue
        if iid not in out or out[iid] is not None:
            continue
        sents = it.get("sentences")
        if not isinstance(sents, list):
            continue
        cleaned_s = [_clean_sentence(s, True) for s in sents if isinstance(s, dict)]
        if any(c is None for c in cleaned_s):
            continue
        if sorted(c["sentence"] for c in cleaned_s) != list(range(1, expected[iid] + 1)):
            continue
        out[iid] = sorted(cleaned_s, key=lambda c: c["sentence"])
    return out


_last_call_t = [0.0]


def _config():
    from google.genai import types
    return types.GenerateContentConfig(
        temperature=0, response_mime_type="application/json", response_schema=JudgeBatchResponse,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))


def judge_explanations(client, model: str, items: list, retries: int = 5, sleep_s: float = 2.0, rate_limit_base_s: float = 5.0,
                       min_interval_s: float = 0.0) -> list:
    """One request judges all `items`. Returns one dict per item (same order): {ok, sentences, raw, attempts, error}. If a response
    parses for SOME items we stop retrying (temperature 0 would repeat the same gap) and report the rest as failed."""
    prompt = build_judge_prompt(items)
    expected = {i: len(it["sentences"]) for i, it in enumerate(items)}
    last_err, raw, parsed, attempt = None, None, {i: None for i in expected}, 0
    for attempt in range(retries):
        if min_interval_s > 0:
            wait = min_interval_s - (time.monotonic() - _last_call_t[0])
            if wait > 0:
                time.sleep(wait)
        try:
            _last_call_t[0] = time.monotonic()
            resp = client.models.generate_content(model=model, contents=prompt, config=_config())
            raw = getattr(resp, "text", None)
            parsed = parse_judge_batch(raw, expected)
            if any(v is not None for v in parsed.values()):
                break
            last_err = f"unparseable_response: {str(raw)[:200]!r}"
        except Exception as e:  # noqa: BLE001
            last_err = f"{type(e).__name__}: {e}"
        if attempt < retries - 1:
            time.sleep(next_sleep(attempt, is_rate_limit(last_err), sleep_s, rate_limit_base_s))
    return [({"ok": True, "sentences": parsed[i], "raw": raw, "attempts": attempt + 1, "error": None, "rate_limited": False} if parsed[i] is not None else
             {"ok": False, "sentences": None, "raw": raw, "attempts": attempt + 1, "error": last_err or "missing_from_batch_response",
              "rate_limited": is_rate_limit(last_err)})
            for i in range(len(items))]


def items_from_generations(gen: pd.DataFrame, evid: pd.DataFrame, pool: pd.DataFrame, events: pd.DataFrame) -> list:
    """One judge item per NON-abstaining, successfully generated explanation. The reference pool is the event's FULL candidate pool
    (identical for every condition); a cited number is resolved to the headline text the writer was shown. No condition name is
    placed in the item text (the item dict carries it only for bookkeeping)."""
    ev = events.set_index("event_id")
    key = ["event_id", "link_isin", "url"]
    pool_by = {e: g.drop_duplicates(key)[["title", "hours_before_open"]].to_dict("records") for e, g in pool.groupby("event_id")}
    ev_by = {k: g for k, g in evid.groupby(["event_id", "condition"])}
    answered = gen[gen["ok"].astype(bool) & ~gen["abstain"].fillna(True).astype(bool)]
    items = []
    for r in answered.itertuples():
        sents = json.loads(r.explanation)
        shown = ev_by.get((r.event_id, r.condition))
        titles = {} if shown is None else dict(zip(shown["rank"], shown["title"]))
        items.append({"event_id": r.event_id, "condition": r.condition, "company": ev.loc[r.event_id, "company"],
                      "date": ev.loc[r.event_id, "date"], "ar": float(ev.loc[r.event_id, "ar"]), "pool": pool_by[r.event_id],
                      "sentences": [{"text": s["text"], "cites": s["cites"],
                                     "cite_titles": [titles[c] for c in s["cites"] if c in titles]} for s in sents]})
    return items