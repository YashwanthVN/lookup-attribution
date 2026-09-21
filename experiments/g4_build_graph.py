"""G4: build the temporal graph store, log graph statistics, and recompute news coverage under the
leakage-safe overnight window. Run: uv run python experiments/g4_build_graph.py"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from lookup.common.runlog import RunLogger
from lookup.graph.store import TemporalGraphStore, to_pyg

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
gc = cfg["graph"]
log = RunLogger("g4_build_graph", gc, cfg["seed"])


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


prof = pd.read_parquet("data/processed/profiles.parquet").dropna(subset=["summary"])
prices = pd.read_parquet("data/processed/prices.parquet", columns=["date", "isin", "close", "volume"])
prices["date"] = pd.to_datetime(prices["date"])
prof = prof[prof["isin"].isin(set(prices["isin"]))].reset_index(drop=True)
isins = prof["isin"].tolist()
close = prices.pivot(index="date", columns="isin", values="close")
volume = prices.pivot(index="date", columns="isin", values="volume")

x_text = embed_cached("data/processed/company_text_emb.npz", isins, prof["summary"].tolist(), gc["embed_model"])

L = pd.read_parquet("data/processed/news_linked.parquet",
                    columns=["url", "isin", "title", "tone", "date", "keep", "restricted"])
L = L[L["keep"] & ~L["restricted"]] if gc["news_scope"] == "primary" else L[L["keep"]]
urls = L.drop_duplicates("url")[["url", "title"]].reset_index(drop=True)
news_emb = embed_cached("data/processed/news_title_emb.npz", urls["url"].tolist(),
                        urls["title"].fillna("").tolist(), gc["embed_model"])
row = {u: i for i, u in enumerate(urls["url"])}
links = pd.DataFrame({"news_row": L["url"].map(row).to_numpy(), "isin": L["isin"].to_numpy(),
                      "ts": pd.to_datetime(L["date"]).to_numpy(), "tone": L["tone"].fillna(0).to_numpy()})

store = TemporalGraphStore(isins, x_text, close, volume, links, news_emb, gc)
ind = prof["industry"].to_numpy()          # gold label: used ONLY for the descriptive homophily statistics below
stats = {"companies": store.n, "news_articles": len(urls), "news_links": len(links)}
s, d, w = store.text_edges
stats["text_edges"] = len(s)
stats["text_edge_gold_homophily"] = float((ind[s] == ind[d]).mean())

t0 = time.time()
rows = []
for r in store.refresh_positions:
    cs, cd, cw = store.corr_edges(store.dates[r])
    rows.append({"refresh": store.dates[r], "edges": len(cs), "homophily": float((ind[cs] == ind[cd]).mean()) if len(cs) else np.nan})
ref = pd.DataFrame(rows)
stats["corr_refreshes"] = len(ref)
stats["corr_edges_median"] = float(ref["edges"].median())
stats["corr_edge_gold_homophily_mean"] = float(ref["homophily"].mean())
print(f"corr edges for {len(ref)} refreshes in {time.time() - t0:.0f}s")

ev = pd.read_csv("data/processed/events.csv", parse_dates=["date"])
gaps = pd.read_csv("data/interim/news_gap_days.csv", parse_dates=["date"])
per_day = ev.groupby("date").size()
excl = set(gaps.loc[gaps["gap"], "date"]) | set(per_day.index[per_day >= 30])
ev = ev[~ev["date"].isin(excl)].copy()
ev["ci"] = ev["isin"].map(store.idx)
ev = ev.dropna(subset=["ci"])
over, three = [], []
for ci, t in zip(ev["ci"].astype(int), ev["date"]):
    a, b = store.overnight_window(t)
    over.append(store.count_news(ci, a, b) > 0)
    three.append(store.count_news(ci, b - pd.Timedelta(hours=72), b) > 0)
ev["overnight"], ev["pre3d"] = over, three
print("\nLeakage-safe coverage of eligible events (primary news; same-day intraday news excluded)")
for sp in ("train", "dev", "test"):
    g = ev[ev["split"] == sp]
    for col, lab in (("overnight", "overnight window"), ("pre3d", "72h pre-open")):
        stats[f"cov_{sp}_{col}"] = float(g[col].mean())
        stats[f"n_{sp}_{col}"] = int(g[col].sum())
    print(f"  {sp}: n={len(g)}  overnight={g['overnight'].mean():.1%} ({int(g['overnight'].sum())})"
          f"   72h pre-open={g['pre3d'].mean():.1%} ({int(g['pre3d'].sum())})")

uniq_days = pd.Series(ev["date"].unique()).sample(min(400, ev["date"].nunique()), random_state=cfg["seed"])
nn = [store.count_all(store.overnight_window(t)[1] - pd.Timedelta(days=gc["news_ttl_days"]), store.overnight_window(t)[1]) for t in uniq_days]
stats["news_links_per_snapshot_median"] = float(np.median(nn))
stats["news_links_per_snapshot_p90"] = float(np.percentile(nn, 90))

t_demo = ev.loc[ev["split"] == "test", "date"].iloc[0] if (ev["split"] == "test").any() else ev["date"].iloc[0]
snap = store.snapshot(t_demo)
print(f"\nsnapshot {t_demo.date()}: companies={len(snap['x_text'])} x_price={snap['x_price'].shape} "
      f"text_edges={len(snap['edges']['similar_text'][0])} corr_edges={len(snap['edges']['corr'][0])} "
      f"news_nodes={len(snap['news_x'])} news_links={len(snap['news_company'])}")
try:
    print(to_pyg(snap))
except ImportError:
    print("torch_geometric not installed -> skipped to_pyg (run: uv add torch-geometric)")

for k, v in stats.items():
    log.metric(k, v)
pd.Series(stats).to_csv("results/tables/g4_graph_stats.csv", header=["value"])
print("\n" + pd.Series(stats).to_string())

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(ref["refresh"], ref["homophily"], marker="o", ms=3)
ax[0].axhline(stats["text_edge_gold_homophily"], ls="--", c="gray", label="text-kNN edges")
ax[0].set_title("Share of kNN edges joining same-Yahoo-industry companies\n(descriptive only; labels never used to build edges)")
ax[0].legend()
ax[1].hist(nn, bins=30)
ax[1].set_title(f"News links per snapshot (TTL {gc['news_ttl_days']}d, pre-open only)")
plt.tight_layout()
plt.savefig("results/figures/g4_graph.png", dpi=200)