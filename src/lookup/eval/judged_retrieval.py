"""Metrics for the G3b retrieval benchmark, given system rankings + judged relevance labels.
Pairs never presented to the judge (outside every system's top-`pool_depth`) are treated as NOT relevant
(standard pooling assumption) -- this is conservative for every system equally, since the pool is the union."""
import numpy as np
import pandas as pd


def event_metrics(rankings: pd.DataFrame, relevance: dict, pool: str = "P1", k: int = 3) -> pd.DataFrame:
    """rankings: columns event_id, split, kind, link_isin, url, pool, system, rank.
    relevance: {(event_id, link_isin, url): 0/1}, missing key => 0 (unpooled = not relevant).
    Returns one row per (event_id, system): ndcg@k, mrr, hit@1, n_relevant_in_pool."""
    r = rankings[(rankings["pool"] == pool) & (rankings["rank"] <= k)].copy()
    r["rel"] = [relevance.get((e, i, u), 0) for e, i, u in zip(r["event_id"], r["link_isin"], r["url"])]
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    rows = []
    for (eid, sys), g in r.groupby(["event_id", "system"]):
        g = g.sort_values("rank").head(k) 
        rel = g["rel"].to_numpy()
        idcg = np.sort(rel)[::-1][:k] @ disc[: min(k, len(rel))] if rel.sum() > 0 else 0.0
        ndcg = float((rel * disc[: len(rel)]).sum() / idcg) if idcg > 0 else 0.0
        first = np.flatnonzero(rel)
        mrr = float(1.0 / (first[0] + 1)) if len(first) else 0.0
        rows.append({"event_id": eid, "system": sys, "ndcg@3": ndcg, "mrr": mrr,
                     "hit@1": float(rel[0] == 1) if len(rel) else 0.0, "n_pos": int(rel.sum())})
    return pd.DataFrame(rows)


def _ci(v: np.ndarray, n_boot: int, rng: np.random.Generator):
    boots = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def summarize(m: pd.DataFrame, cols, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Mean over events, bootstrapped over events."""
    rng = np.random.default_rng(seed)
    rows = []
    for sys, g in m.groupby("system"):
        for c in cols:
            mean, lo, hi = _ci(g[c].to_numpy(), n_boot, rng)
            rows.append({"system": sys, "metric": c, "mean": mean, "lo": lo, "hi": hi, "n_events": len(g)})
    return pd.DataFrame(rows)


def paired_diff_events(m: pd.DataFrame, a: str, b: str, col: str, n_boot: int = 2000, seed: int = 0):
    """Paired difference a-b on the SAME events, bootstrapped over events. Requires both systems scored
    on identical event sets (asserts this)."""
    A = m[m["system"] == a].set_index("event_id")[col]
    B = m[m["system"] == b].set_index("event_id")[col]
    assert set(A.index) == set(B.index), "systems must be scored on the same events"
    d = (A - B.reindex(A.index)).to_numpy()
    return _ci(d, n_boot, np.random.default_rng(seed))