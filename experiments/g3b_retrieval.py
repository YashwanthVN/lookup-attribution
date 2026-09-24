"""G3b step 2: run the rankers on the pre-registered pools; write rankings and the BLIND pooled judging pairs.
This script never reads returns, z-scores or directions. Run: uv run python experiments/g3b_retrieval.py"""
import numpy as np
import pandas as pd
import yaml

from lookup.common.runlog import RunLogger
from lookup.data.manifest import update_manifest
from lookup.data.universe import clean_name
from lookup.eval.retrieval import bm25_scores, pool_pairs, rank_desc

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
bc = cfg["g3b"]
log = RunLogger("g3b_retrieval", bc, cfg["seed"])
pool = pd.read_parquet("data/processed/g3b_pool.parquet")
ev = pd.read_parquet("data/processed/g3b_events.parquet")
prof = pd.read_parquet("data/processed/profiles.parquet", columns=["isin", "name", "summary"]).set_index("isin")

name = prof["name"].map(clean_name)
query_of = {i: f"{name[i]}. {str(prof.loc[i, 'summary'])[:bc['query_chars']]}" for i in prof.index}
pool = pool.merge(ev[["event_id", "isin"]].rename(columns={"isin": "target_isin"}), on="event_id")
pool["query"] = pool["target_isin"].map(query_of)
pool = pool.reset_index(drop=True)
print(f"events={pool['event_id'].nunique()}  candidate rows={len(pool)}  (own {int((pool['kind'] == 'own').sum())}, "
      f"nbr {int((pool['kind'] == 'nbr').sum())})")

scores = pd.DataFrame(index=pool.index)
rng = np.random.default_rng(bc["seed"])
scores["random"] = rng.random(len(pool))
scores["recency"] = -pool["hours_before_open"].to_numpy()
scores["bm25"] = bm25_scores(pool["query"].tolist(), pool["title"].fillna("").tolist())

from sentence_transformers import CrossEncoder, SentenceTransformer  # noqa: E402

enc = SentenceTransformer(bc["embed_model"], device="cpu")
titles = pool["title"].fillna("").tolist()
uq = list(dict.fromkeys(titles))
ut = dict(zip(uq, enc.encode(uq, batch_size=64, normalize_embeddings=True, show_progress_bar=True)))
queries = list(dict.fromkeys(pool["query"]))
uqv = dict(zip(queries, enc.encode(queries, batch_size=64, normalize_embeddings=True)))
scores["dense"] = [float(np.dot(uqv[q], ut[t])) for q, t in zip(pool["query"], titles)]
ce = CrossEncoder(bc["cross_model"], device="cpu", max_length=256)
scores["cross_encoder"] = ce.predict(list(zip(pool["query"], titles)), batch_size=64, show_progress_bar=True)

SYSTEMS = ["random", "recency", "bm25", "dense", "cross_encoder"]
long = []
for pool_name, sub in (("P1", pool[pool["kind"] == "own"]), ("P2", pool)):
    for k, sysname in enumerate(SYSTEMS):
        d = sub[["event_id", "split", "kind", "link_isin", "url"]].copy()
        d["pool"], d["system"] = pool_name, sysname
        d["score"] = scores.loc[sub.index, sysname].to_numpy()
        d["rank"] = rank_desc(d, "event_id", "score", seed=bc["seed"] + k).to_numpy()
        long.append(d)
rankings = pd.concat(long, ignore_index=True)
rankings.to_parquet("data/processed/g3b_rankings.parquet", index=False)

pairs_src = {p: pool_pairs(rankings[rankings["pool"] == p], bc["pool_depth"]) for p in ("P1", "P2")}
pairs = pd.concat(pairs_src.values()).drop_duplicates().reset_index(drop=True)
meta = pool.drop_duplicates(["event_id", "url", "link_isin"])[
    ["event_id", "url", "link_isin", "target_isin", "title", "domain", "hours_before_open", "open_ts"]]
pairs = pairs.merge(meta, on=["event_id", "url", "link_isin"], how="left")
pairs["date"] = pairs["open_ts"]
pairs["target_company"] = pairs["target_isin"].map(name)
pairs["link_company"] = pairs["link_isin"].map(name)
pairs["in_P1"] = pairs["kind"] == "own"
pairs = pairs.sample(frac=1, random_state=bc["seed"]).reset_index(drop=True)       # blind ordering
pairs.insert(0, "pair_id", np.arange(len(pairs)))
pairs.to_parquet("data/processed/g3b_pairs.parquet", index=False)
update_manifest("data/manifest.json", {
    "data/processed/g3b_rankings.parquet": {"source": "derived: G3b system rankings (no outcomes)", "retrieved": pd.Timestamp.today().date().isoformat()},
    "data/processed/g3b_pairs.parquet": {"source": "derived: G3b blind pooled judging pairs (no outcomes, no system identity)", "retrieved": pd.Timestamp.today().date().isoformat()}})

print("\nPooled pairs to judge (top-%d per system, union):" % bc["pool_depth"])
own_all = pool[pool["kind"] == "own"].groupby("split").size()
for sp in ("dev", "test"):
    p1 = pairs[(pairs["split"] == sp) & pairs["in_P1"]]
    p2 = pairs[(pairs["split"] == sp) & ~pairs["in_P1"]]
    frac = len(p1) / max(int(own_all.get(sp, 0)), 1)
    print(f"  {sp}: P1 pairs={len(p1)} ({frac:.0%} of all own candidates)   P2 (neighbour) pairs={len(p2)}")
    log.metric(f"{sp}.p1_pairs", len(p1))
    log.metric(f"{sp}.p2_pairs", len(p2))
    log.metric(f"{sp}.p1_share_of_own", frac)
print("\nNOTE: no returns / z-scores / directions were read; the pairs file carries no system identity.")