"""G8 generator prompt: a short evidence-grounded explanation of a known same-day move (<= 3 sentences, cited, abstention allowed).
Two variants that differ ONLY in their evidence rules: GROUNDED (evidence headlines provided, outside knowledge forbidden) and
UNGROUNDED (no evidence; the model may use its own knowledge only for a specific, verifiable claim, else must abstain).
Frozen after dev-phase review; test generation refuses to run if prompt_hash() drifts (see experiments/g8_generate_test.py)."""
import hashlib

import pandas as pd
from pydantic import BaseModel


class Sentence(BaseModel):
    text: str
    cites: list[int] = []


class Explanation(BaseModel):
    abstain: bool
    sentences: list[Sentence]


PROMPT_VERSION = 1
MAX_SENTENCES = 3

COMMON_HEAD = """You are a financial news analyst writing a short, factual note.

Company: {company}
Date (IST): {date}
Observed move: an abnormal (market-adjusted) return of {ar_pct:+.1f}% on that day.

Task: explain in AT MOST 3 short sentences why the stock moved that day.
"""

GROUNDED_RULES = """
Evidence (news headlines published BEFORE the market opened that day):
{evidence}

Rules:
1. Use ONLY the evidence above. Each sentence must make exactly one factual claim that the evidence directly states, \
and must cite the evidence number(s) that state it in its "cites" list, e.g. [1] or [1, 3].
2. Do NOT use outside knowledge about the company, its results or that date, and do NOT speculate about causes the \
evidence does not state.
3. If the evidence does not plausibly explain the move (it concerns other companies, is generic market news, or says \
nothing about this company's own business), do NOT invent an explanation: set "abstain" to true and return an empty \
"sentences" list.
4. Do not restate the size or direction of the move as a claim.
"""

UNGROUNDED_RULES = """
No news evidence is provided.

Rules:
1. You may use your own knowledge, but each sentence must make exactly one specific, verifiable factual claim about \
{company} that you are confident is true for that date (an event, result, announcement or number). Leave "cites" empty.
2. If you cannot name a specific, verifiable reason, do NOT guess or give generic reasons: set "abstain" to true and \
return an empty "sentences" list.
3. Do not restate the size or direction of the move as a claim.
"""

OUTPUT = """
Return JSON: {"abstain": <true|false>, "sentences": [{"text": "...", "cites": [<evidence numbers>]}]}"""

EVIDENCE_TEMPLATE = '[{i}] "{title}" ({domain}, {hours_before_open:.1f}h before market open)'


def build_prompt(company: str, date, ar: float, evidence=None) -> str:
    """evidence=None -> UNGROUNDED variant; otherwise a non-empty list of dicts with title/domain/hours_before_open
    (GROUNDED variant, numbered 1..n in the given order). `ar` is the abnormal return as a FRACTION (0.042 = +4.2%)."""
    head = COMMON_HEAD.format(company=company, date=pd.Timestamp(date).strftime("%Y-%m-%d"), ar_pct=100.0 * float(ar))
    if evidence is None:
        return head + UNGROUNDED_RULES.format(company=company) + OUTPUT
    if len(evidence) == 0:
        raise ValueError("grounded prompt needs at least one evidence item")
    block = "\n".join(EVIDENCE_TEMPLATE.format(i=i + 1, title=(e.get("title") or ""), domain=(e.get("domain") or ""),
                                               hours_before_open=float(e["hours_before_open"])) for i, e in enumerate(evidence))
    return head + GROUNDED_RULES.format(evidence=block) + OUTPUT


def prompt_hash() -> str:
    """Hash of every fixed template + schema + version (NOT of any filled prompt)."""
    schema_sig = str(sorted(Explanation.model_fields.items())) + str(sorted(Sentence.model_fields.items()))
    blob = COMMON_HEAD + GROUNDED_RULES + UNGROUNDED_RULES + OUTPUT + EVIDENCE_TEMPLATE + schema_sig + str(PROMPT_VERSION) + str(MAX_SENTENCES)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]