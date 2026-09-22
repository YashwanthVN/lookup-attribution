"""Rankers' building blocks for the G3b retrieval benchmark (no outcome data is ever used here)."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer


def bm25_scores(queries: list[str], docs: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    """Row i = BM25 score of docs[i] for queries[i] (binary query terms). IDF/length stats from the unique docs."""
    uniq = list(dict.fromkeys(docs))
    cv = CountVectorizer(stop_words="english", lowercase=True, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
    D = cv.fit_transform(uniq).astype(float).tocsr()
    n = D.shape[0]
    dl = np.asarray(D.sum(axis=1)).ravel()
    avg = max(float(dl.mean()), 1e-9)
    dft = np.asarray((D > 0).sum(axis=0)).ravel()
    idf = np.log(1 + (n - dft + 0.5) / (dft + 0.5))
    row_idx = np.repeat(np.arange(n), np.diff(D.indptr))
    W = D.copy()
    W.data = idf[D.indices] * D.data * (k1 + 1) / (D.data + k1 * (1 - b + b * dl[row_idx] / avg))
    di = {d: i for i, d in enumerate(uniq)}
    Wrows = W[[di[d] for d in docs]]
    Q = (cv.transform(queries) > 0).astype(float)
    return np.asarray(Wrows.multiply(Q).sum(axis=1)).ravel()


def rank_desc(df: pd.DataFrame, group_col: str, score_col: str, seed: int = 0) -> pd.Series:
    """1-based rank of each row within its group by descending score; ties broken randomly (never by row order)."""
    n = len(df)
    codes = pd.factorize(df[group_col])[0]
    tb = np.random.default_rng(seed).random(n)
    order = np.lexsort((tb, -df[score_col].to_numpy(dtype=float), codes))
    g = codes[order]
    start = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
    grp_start = np.repeat(start, np.diff(np.r_[start, n]))
    ranks = np.empty(n, dtype=int)
    ranks[order] = np.arange(n) - grp_start + 1
    return pd.Series(ranks, index=df.index)


def pool_pairs(rankings: pd.DataFrame, depth: int) -> pd.DataFrame:
    """Union over systems of the top-`depth` (event, headline) pairs, per pool. No system identity is kept."""
    top = rankings[rankings["rank"] <= depth]
    return (top[["event_id", "split", "kind", "link_isin", "url"]].drop_duplicates()
            .reset_index(drop=True))