"""Deterministic BATCHED judge prompt: several (company, headline) pairs judged in one request, to cut
API call count roughly `batch_size`-fold. Frozen after dev-phase development, hash-checked before test
judging."""
import hashlib

from pydantic import BaseModel


class ItemJudgment(BaseModel):
    id: int
    relevant: int   # 0 or 1
    reason: str


class BatchJudgeResponse(BaseModel):
    judgments: list[ItemJudgment]


HEADER = """You are judging, for EACH numbered item below, whether a news headline explains why a specific \
company's stock moved.

For each item, judge only relevance to explaining THAT item's price move. Do not judge writing quality, \
importance, or whether you'd expect it to move the stock a lot vs a little.
- relevant=1: the headline is about that company's own business (an event, result, action, or number \
specific to it) and is the kind of news that could plausibly explain a price move for it that day.
- relevant=0: the headline is not about that company (wrong company, unrelated sector news, market-wide \
news naming it only as one of many, opinion/listicle content), or reports something with no plausible link \
to a same-day price move.

Return a JSON object with a "judgments" array containing EXACTLY ONE entry per item id below (do not skip \
any, do not invent new ids), each with the item's id, relevant (0 or 1), and a brief reason.

Items:
"""

ITEM_TEMPLATE = """[{id}] Company: {company}
    Move date (IST): {date}
    Headline: "{title}"
    Source: {domain}, published {hours_before_open:.1f}h before market open."""

PROMPT_VERSION = 3  # v3: batched (multiple pairs per request) instead of one pair per request


def build_batch_prompt(items: list[dict]) -> str:
    """items: list of dicts with keys id, company, date, title, domain, hours_before_open (id is the
    batch-LOCAL index 0..len(items)-1, not the global pair_id)."""
    body = "\n\n".join(ITEM_TEMPLATE.format(**it) for it in items)
    return HEADER + body


def prompt_hash() -> str:
    """Hash of the fixed HEADER/ITEM_TEMPLATE/schema/version -- NOT of any filled batch. Recorded in
    data/judge_prompt.json after the dev phase; test judging refuses to run if this drifts without a
    logged Deviation."""
    schema_sig = (str(sorted(BatchJudgeResponse.model_fields.items())) +
                 str(sorted(ItemJudgment.model_fields.items())))
    return hashlib.sha256((HEADER + ITEM_TEMPLATE + schema_sig + str(PROMPT_VERSION)).encode()).hexdigest()[:16]