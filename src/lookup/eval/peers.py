import hashlib

import numpy as np
import pandas as pd


def peer_split(isin: str) -> str:
    """Deterministic company-level split (60/20/20) for later trained models."""
    h = int(hashlib.sha256(isin.encode()).hexdigest(), 16) % 10
    return "train" if h < 6 else "dev" if h < 8 else "test"


def rank_order(scores: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Indices by descending score; ties broken randomly (never by index order)."""
    return np.lexsort((rng.random(len(scores)), -scores))


def per_target_metrics(order: np.ndarray, gold: np.ndarray, ks=(5, 10)) -> dict:
    """order: candidate indices best-first (self excluded); gold: bool mask over candidates."""
    rel = gold[order].astype(float)
    n_gold = int(gold.sum())
    out = {}
    for k in ks:
        r = rel[:k]
        disc = 1.0 / np.log2(np.arange(2, k + 2))
        idcg = disc[: min(k, n_gold)].sum()
        out[f"hit@{k}"] = float(r.any())
        out[f"ndcg@{k}"] = float((r * disc[: len(r)]).sum() / idcg) if idcg > 0 else 0.0
    first = np.flatnonzero(rel)
    out["mrr"] = float(1.0 / (first[0] + 1)) if len(first) else 0.0
    out["rprec"] = float(rel[:n_gold].sum() / n_gold)
    return out


def evaluate(S: np.ndarray, groups: np.ndarray, seeds=(0, 1, 2, 3, 4), ks=(5, 10),
             targets=None, cand_mask=None) -> pd.DataFrame:
    """S[i, j] = score of candidate j for target i. Gold = same group. Singletons skipped.
    targets: optional indices to evaluate (default all). cand_mask: optional bool array restricting the
    CANDIDATE pool (e.g. exclude test companies when validating on dev). Targets with no gold peer in the
    pool are skipped. Metrics averaged over tie-breaking seeds."""
    S = np.nan_to_num(np.asarray(S, dtype=float), nan=-1e9)
    n = len(groups)
    sizes = pd.Series(groups).map(pd.Series(groups).value_counts()).to_numpy()
    rows = []
    for i in (range(n) if targets is None else targets):
        if sizes[i] < 2:
            continue
        cand = np.delete(np.arange(n), i)
        if cand_mask is not None:
            cand = cand[np.asarray(cand_mask)[cand]]
        gold = groups[cand] == groups[i]
        if gold.sum() == 0:
            continue
        acc = None
        for sd in seeds:
            rng = np.random.default_rng(sd * 100003 + i)
            m = per_target_metrics(rank_order(S[i, cand], rng), gold, ks)
            acc = m if acc is None else {k: acc[k] + m[k] for k in m}
        row = {k: v / len(seeds) for k, v in acc.items()}
        row.update(idx=i, group_size=int(sizes[i]))
        rows.append(row)
    cols = [f"{m}@{k}" for k in ks for m in ("hit", "ndcg")] + ["mrr", "rprec", "idx", "group_size"]
    return pd.DataFrame(rows, columns=cols) if not rows else pd.DataFrame(rows)


def _ci(v: np.ndarray, n_boot: int, rng: np.random.Generator):
    boots = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def summarize(df: pd.DataFrame, cols, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Macro = mean over industries (bootstrap over industries); micro = mean over companies."""
    rng = np.random.default_rng(seed)
    per_ind = df.groupby("industry")[list(cols)].mean()
    rows = []
    for c in cols:
        ma = _ci(per_ind[c].to_numpy(), n_boot, rng)
        mi = _ci(df[c].to_numpy(), n_boot, rng)
        rows.append({"metric": c, "macro": ma[0], "macro_lo": ma[1], "macro_hi": ma[2],
                     "micro": mi[0], "micro_lo": mi[1], "micro_hi": mi[2]})
    return pd.DataFrame(rows)


def paired_diff(a: pd.DataFrame, b: pd.DataFrame, col: str, n_boot: int = 2000, seed: int = 0):
    """Macro (per-industry) paired difference a - b on the SAME targets; bootstrap over industries.
    Returns (mean, lo, hi)."""
    ma = a.groupby("industry")[col].mean()
    mb = b.groupby("industry")[col].mean()
    d = (ma - mb.reindex(ma.index)).dropna().to_numpy()
    return _ci(d, n_boot, np.random.default_rng(seed))


def homophily_chance_and_ceiling(groups: np.ndarray, k: int):
    """For kNN graphs with out-degree k: expected same-group share under RANDOM edges, and the maximum
    achievable share given group sizes (a company in a group of size g can have at most g-1 same-group
    neighbours)."""
    g = pd.Series(groups)
    sizes = g.map(g.value_counts()).to_numpy()
    chance = float(((sizes - 1) / (len(g) - 1)).mean())
    ceiling = float((np.minimum(k, sizes - 1) / k).mean())
    return chance, ceiling