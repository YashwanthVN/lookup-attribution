import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer


def s_random(n: int) -> np.ndarray:
    """All-equal scores: evaluate() breaks ties randomly per seed => uniformly random ranking."""
    return np.zeros((n, n))


def s_nse(labels: np.ndarray) -> np.ndarray:
    """Same NSE macro-industry = 1 else 0 (heavy ties, broken randomly)."""
    return (labels[:, None] == labels[None, :]).astype(float)


def s_bm25(texts: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    """Okapi BM25 with each document as the query (binary query terms). Default hyperparameters."""
    cv = CountVectorizer(stop_words="english", lowercase=True, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
    D = cv.fit_transform(texts).astype(float).tocsr()
    n = D.shape[0]
    dl = np.asarray(D.sum(axis=1)).ravel()
    df_t = np.asarray((D > 0).sum(axis=0)).ravel()
    idf = np.log(1 + (n - df_t + 0.5) / (df_t + 0.5))
    row_idx = np.repeat(np.arange(n), np.diff(D.indptr))
    W = D.copy()
    W.data = idf[D.indices] * D.data * (k1 + 1) / (D.data + k1 * (1 - b + b * dl[row_idx] / dl.mean()))
    Q = (D > 0).astype(float)
    return (Q @ W.T).toarray()


def s_dense(texts: list[str], model_name: str) -> np.ndarray:
    """Cosine similarity of sentence embeddings (CPU; inputs truncated to the model's max length)."""
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(model_name, device="cpu")
    E = m.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
    return E @ E.T


def s_retcorr(ar: pd.DataFrame, isins: list[str], train_end: pd.Timestamp, min_periods: int = 120) -> np.ndarray:
    """Spearman correlation of market-adjusted returns, TRAIN window only (no test-period leakage)."""
    w = ar[ar["date"] <= train_end].pivot(index="date", columns="isin", values="ar").reindex(columns=isins)
    C = w.corr(method="spearman", min_periods=min_periods).to_numpy()
    return np.nan_to_num(C, nan=-1.0)


def rrf(mats: list[np.ndarray], k: int = 60) -> np.ndarray:
    """Reciprocal-rank fusion of several score matrices (self excluded from ranking)."""
    out = np.zeros_like(mats[0], dtype=float)
    for M in mats:
        M = np.array(M, dtype=float)
        np.fill_diagonal(M, -np.inf)
        ranks = (-M).argsort(axis=1).argsort(axis=1)
        out += 1.0 / (k + ranks + 1)
    return out