"""Direction-consistency audit (G9 supplement): does the CONTENT of a grounded explanation point the same way as the actual move?
A human labels each explanation's valence for the company BLIND to the move (1 favourable, -1 unfavourable, 0 mixed, n no clear
valence); the label is then compared with the sign of the abnormal return programmatically. Pure numpy/pandas, unit-tested offline."""
import numpy as np
import pandas as pd

from lookup.graph.pools import wilson

VALENCES = {"1", "-1", "0", "n"}
CATEGORIES = ("consistent", "conflicting", "mixed", "neutral")


def classify(valence: str, sign: int) -> str:
    """valence in {'1','-1','0','n'}; sign = +1 / -1 (sign of the abnormal return)."""
    v = str(valence).strip().lower()
    if v not in VALENCES:
        raise ValueError(f"invalid valence {valence!r}")
    if v == "n":
        return "neutral"
    if v == "0":
        return "mixed"
    return "consistent" if int(v) == int(sign) else "conflicting"


def summarize_direction(df: pd.DataFrame) -> dict:
    """df needs a `category` column. Returns counts/shares with Wilson 95% CIs over ALL labelled explanations, plus the conflict rate
    among DECISIVE explanations (consistent + conflicting)."""
    n = len(df)
    out = {"n": n}
    for c in CATEGORIES:
        k = int((df["category"] == c).sum())
        lo, hi = wilson(k, n)
        out.update({f"{c}_n": k, f"{c}_share": k / n if n else float("nan"), f"{c}_lo": lo, f"{c}_hi": hi})
    dec = out["consistent_n"] + out["conflicting_n"]
    lo, hi = wilson(out["conflicting_n"], dec)
    out.update({"decisive_n": dec, "conflict_rate_decisive": out["conflicting_n"] / dec if dec else float("nan"),
                "conflict_rate_decisive_lo": lo, "conflict_rate_decisive_hi": hi})
    return out


def risk_flag(summary: dict, threshold: float) -> bool:
    """Pre-registered product-risk flag: True if the Wilson UPPER bound of the decisive conflict rate exceeds `threshold`."""
    hi = summary["conflict_rate_decisive_hi"]
    return bool(not np.isnan(hi) and hi > threshold)