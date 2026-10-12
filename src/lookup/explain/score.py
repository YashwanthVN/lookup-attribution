"""G9 scoring: per-(event, condition) metrics from generations + judge labels, paired event-level bootstrap contrasts, abstention vs
G3b-judged relevance, and the human-audit statistics. Pure pandas/numpy (unit-tested offline)."""
import json

import numpy as np
import pandas as pd

from lookup.eval.judged_retrieval import _ci, paired_diff_events
from lookup.graph.pools import wilson

JUDGE_COLS = ["factual", "supported", "unsupported_or_contradicted", "unsupported_share", "cited_sentences", "supported_by_cited",
              "citation_precision", "relevant_supported"]
METRICS = ["unsupported_or_contradicted", "supported", "relevant_supported", "abstain", "unsupported_share", "citation_precision",
           "invalid_cites", "sentences"]


def event_frame(gen: pd.DataFrame, judge: pd.DataFrame, rel_cite: dict) -> pd.DataFrame:
    """One row per (event_id, condition). Failed generations: failed=1 and every metric NaN (excluded, counted). Abstentions: abstain=1,
    all counts 0 (the pre-registered convention). Answered explanations whose judging failed: judge-derived metrics NaN.
    rel_cite: {(event_id, condition, cite_number): 0/1} = whether the shown evidence item was judged relevant in G3b."""
    jg = {k: g for k, g in judge.groupby(["event_id", "condition"])}
    rows = []
    for r in gen.itertuples():
        row = {"event_id": r.event_id, "condition": r.condition, "failed": 0, "abstain": np.nan, "sentences": np.nan,
               "invalid_cites": np.nan, **{c: np.nan for c in JUDGE_COLS}}
        if not r.ok:
            row["failed"] = 1
            rows.append(row)
            continue
        sents = json.loads(r.explanation)
        row["abstain"] = float(bool(r.abstain))
        row["sentences"] = float(len(sents))
        row["invalid_cites"] = float(sum(s.get("n_invalid_cites", 0) for s in sents))
        if r.abstain:
            row.update({c: 0.0 for c in JUDGE_COLS if c not in ("unsupported_share", "citation_precision")})
            rows.append(row)
            continue
        g = jg.get((r.event_id, r.condition))
        if g is not None:
            f = g[g["type"] == "factual_claim"]
            sup = f["support"].isin(["supported_by_cited", "supported_by_other_pool"])
            cited = f[f["cites"].map(lambda c: len(json.loads(c)) > 0)]
            sbc = f["support"] == "supported_by_cited"
            rel = [bool(s == "supported_by_cited" and any(rel_cite.get((r.event_id, r.condition, c), 0) == 1 for c in json.loads(cs)))
                   for s, cs in zip(f["support"], f["cites"])]
            row.update({"factual": float(len(f)), "supported": float(sup.sum()),
                        "unsupported_or_contradicted": float(f["support"].isin(["unsupported", "contradicted"]).sum()),
                        "unsupported_share": float((~sup).sum() / len(f)) if len(f) else np.nan,
                        "cited_sentences": float(len(cited)), "supported_by_cited": float(sbc.sum()),
                        "citation_precision": float((cited["support"] == "supported_by_cited").mean()) if len(cited) else np.nan,
                        "relevant_supported": float(sum(rel))})
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_metrics(frame: pd.DataFrame, metrics, n_boot: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for cond, g in frame.groupby("condition"):
        for m in metrics:
            v = g[m].dropna().to_numpy(float)
            if len(v) == 0:
                continue
            mean, lo, hi = _ci(v, n_boot, rng)
            rows.append({"condition": cond, "metric": m, "mean": mean, "lo": lo, "hi": hi, "n_events": len(v),
                         "n_failed": int(g["failed"].sum())})
    return pd.DataFrame(rows)


def paired_contrast(frame: pd.DataFrame, a: str, b: str, col: str, n_boot: int, seed: int):
    """a - b on the events where BOTH conditions have a value; returns (diff, lo, hi, n_events) or None."""
    A = frame[frame["condition"] == a].set_index("event_id")[col].dropna()
    B = frame[frame["condition"] == b].set_index("event_id")[col].dropna()
    common = A.index.intersection(B.index)
    if len(common) == 0:
        return None
    m = pd.DataFrame({"event_id": list(common) * 2, "system": [a] * len(common) + [b] * len(common),
                      col: list(A.loc[common]) + list(B.loc[common])})
    d, lo, hi = paired_diff_events(m, a, b, col, n_boot, seed)
    return d, lo, hi, len(common)


def abstention_by_relevance(gen: pd.DataFrame, evid: pd.DataFrame, relevance: dict) -> pd.DataFrame:
    """Per grounded condition: abstention rate on events whose shown evidence contains >= 1 G3b-relevant item vs none."""
    shown = evid.assign(rel=[relevance.get((e, i, u), 0) for e, i, u in zip(evid["event_id"], evid["link_isin"], evid["url"])])
    has = shown.groupby(["event_id", "condition"])["rel"].max().rename("has_relevant").reset_index()
    g = gen[gen["ok"].astype(bool)].merge(has, on=["event_id", "condition"], how="inner")
    g["abstain"] = g["abstain"].astype(float)
    rows = []
    for (cond, hr), d in g.groupby(["condition", "has_relevant"]):
        k, n = int(d["abstain"].sum()), len(d)
        lo, hi = wilson(k, n)
        rows.append({"condition": cond, "evidence_has_relevant": bool(hr), "events": n, "abstained": k, "abstain_rate": k / n, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def cohen_kappa_binary(a, b) -> float:
    a, b = np.asarray(a).astype(int), np.asarray(b).astype(int)
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return float("nan") if pe == 1.0 else (po - pe) / (1 - pe)


def audit_report(human, judge) -> dict:
    """human, judge: binary arrays (1 = supported by the reference headlines, 0 = unsupported/contradicted)."""
    h, j = np.asarray(human).astype(int), np.asarray(judge).astype(int)
    return {"n": len(h), "agreement": float((h == j).mean()), "kappa": cohen_kappa_binary(h, j),
            "human_pos_rate": float(h.mean()), "judge_pos_rate": float(j.mean()),
            "judge_supported_n": int((j == 1).sum()), "human_agrees_when_judge_supported": float(h[j == 1].mean()) if (j == 1).any() else float("nan"),
            "judge_unsupported_n": int((j == 0).sum()), "human_agrees_when_judge_unsupported": float((1 - h[j == 0]).mean()) if (j == 0).any() else float("nan")}