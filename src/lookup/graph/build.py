"""Shared loader: builds the TemporalGraphStore from the processed data files."""
from pathlib import Path

import numpy as np
import pandas as pd

from lookup.graph.store import TemporalGraphStore


def embed_cached(path, keys, texts, model):
    p = Path(path)
    if p.exists():
        z = np.load(p, allow_pickle=True)
        if list(z["keys"]) == list(keys):
            return z["emb"]
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer(model, device="cpu").encode(
        texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True).astype(np.float32)
    np.savez(p, keys=np.array(keys, dtype=object), emb=emb)
    return emb


def load_store(cfg, with_news: bool = True):
    """Returns (store, prof). prof rows are in the store's company order."""
    gc = cfg["graph"]
    prof = pd.read_parquet("data/processed/profiles.parquet").dropna(subset=["industry", "summary"])
    prices = pd.read_parquet("data/processed/prices.parquet", columns=["date", "isin", "close", "volume"])
    prices["date"] = pd.to_datetime(prices["date"])
    prof = prof[prof["isin"].isin(set(prices["isin"]))].reset_index(drop=True)
    isins = prof["isin"].tolist()
    close = prices.pivot(index="date", columns="isin", values="close")
    volume = prices.pivot(index="date", columns="isin", values="volume")
    x_text = embed_cached("data/processed/company_text_emb.npz", isins, prof["summary"].tolist(), gc["embed_model"])
    if with_news:
        L = pd.read_parquet("data/processed/news_linked.parquet",
                            columns=["url", "isin", "title", "tone", "date", "keep", "restricted"])
        L = L[L["keep"] & ~L["restricted"]] if gc["news_scope"] == "primary" else L[L["keep"]]
        urls = L.drop_duplicates("url")[["url", "title"]].reset_index(drop=True)
        news_emb = embed_cached("data/processed/news_title_emb.npz", urls["url"].tolist(),
                                urls["title"].fillna("").tolist(), gc["embed_model"])
        row = {u: i for i, u in enumerate(urls["url"])}
        links = pd.DataFrame({"news_row": L["url"].map(row).to_numpy(), "isin": L["isin"].to_numpy(),
                              "ts": pd.to_datetime(L["date"]).to_numpy(), "tone": L["tone"].fillna(0).to_numpy()})
    else:
        news_emb = np.zeros((0, x_text.shape[1]), dtype=np.float32)
        links = pd.DataFrame({"news_row": np.array([], dtype=np.int64), "isin": np.array([], dtype=object),
                              "ts": pd.to_datetime([]), "tone": np.array([], dtype=float)})
    return TemporalGraphStore(isins, x_text, close, volume, links, news_emb, gc), prof