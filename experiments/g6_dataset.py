"""G6 dataset assembly: g6_events/g6_pool -> {"q","items","label"} records for fit_narrative.

  q      frozen G5 nnconv_res embedding (checkpoint results/checkpoints/g5_nnconv_res_seed0.pt), forward-passed
         on G4's snapshot(t) at EACH EVENT'S OWN DATE t (one pass per unique date; snapshots use closes < t)
  items  [MiniLM title embedding ; hours_before_open standardized with TRAIN-ONLY mean/std]. Nothing else.
         `kind` (own/nbr) is NOT a model input; it is stored separately in `meta` for G7/G10 evaluation only.

Safety gates (nothing is written if any fails):
  1. the checkpoint file's sha256 equals the one the verified g5b_checkpoint run logged;
  2. the loaded checkpoint, forwarded on its own snapshot with the G5 input encoding, reproduces the logged
     G5 dev nDCG@10 (proves checkpoint loading AND the input-encoding code reproduce the frozen encoder);
  3. every pool headline has a cached title embedding AND the cached title equals the pool's title;
  4. per-split event counts equal results/tables/g6_pool_summary.csv; labels/counts/leakage/normalization
     checks in narrative_data.validate() are clean.
Run: uv run python experiments/g6_dataset.py"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from lookup.common.runlog import RunLogger
from lookup.data.manifest import update_manifest
from lookup.eval.peers import evaluate, peer_split
from lookup.graph.build import load_store
from lookup.models.narrative_data import (SPLITS, assemble, event_queries, hours_stats, item_matrix,
                                          logged_checkpoint_sha, query_matrix, to_torch, validate)
from lookup.models.structural import load_checkpoint

CKPT = Path("results/checkpoints/g5_nnconv_res_seed0.pt")
TITLE_CACHE = Path("data/processed/news_title_emb.npz")

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
gc, graph_cfg = cfg["g6"], cfg["graph"]
log = RunLogger("g6_dataset", {**gc, "checkpoint": str(CKPT)}, cfg["seed"])
store, prof = load_store(cfg, with_news=False)

# ---- gate 1: checkpoint identity ----
sha = hashlib.sha256(CKPT.read_bytes()).hexdigest()[:16]
sha_logged = logged_checkpoint_sha()
if sha != sha_logged:
    raise SystemExit(f"checkpoint sha256 {sha} != the {sha_logged} logged by the verified g5b_checkpoint run. "
                     f"Re-run experiments/g5b_checkpoint.py (it re-verifies reproduction) before continuing.")
print(f"gate 1 passed: checkpoint sha256 {sha} matches the verified g5b run's log")

# ---- gate 2: the loaded checkpoint + our input encoding reproduce G5's own logged dev score ----
model, ckpt = load_checkpoint(CKPT)
isins, groups = prof["isin"].tolist(), prof["industry"].to_numpy()
split = np.array([peer_split(i) for i in isins])
dev_idx, dev_mask = np.flatnonzero(split == "dev"), split != "test"
Zref = query_matrix(model, store.snapshot(pd.Timestamp(ckpt["snapshot_date"])))
df = evaluate(Zref @ Zref.T, groups, seeds=(0,), ks=(10,), targets=dev_idx, cand_mask=dev_mask)
dev_ndcg = float(df["ndcg@10"].mean())
if abs(dev_ndcg - ckpt["best_dev_ndcg10"]) > 1e-6:
    raise SystemExit(f"gate 2 FAILED: forwarding the checkpoint on its own snapshot gives dev nDCG@10 {dev_ndcg!r}, "
                     f"but G5 logged {ckpt['best_dev_ndcg10']!r}. The input encoding or checkpoint loading differs "
                     f"from G5 -- NOTHING WRITTEN.")
print(f"gate 2 passed: dev nDCG@10 {dev_ndcg!r} reproduced from the checkpoint (snapshot {ckpt['snapshot_date']})")
log.metric("g5_dev_ndcg10_reproduced", dev_ndcg)

# ---- inputs ----
ev = pd.read_parquet("data/processed/g6_events.parquet")
pool = pd.read_parquet("data/processed/g6_pool.parquet").reset_index(drop=True)
ev["date"] = pd.to_datetime(ev["date"])
summ = pd.read_csv("results/tables/g6_pool_summary.csv").set_index("split")
expected = {sp: int(summ.loc[sp, "eligible"]) for sp in SPLITS}      # from the logged table, not typed by hand
print(f"events {len(ev)} / pool rows {len(pool)}; expected per split from g6_pool_summary.csv: {expected}")

# ---- gate 3: title embeddings (READ-ONLY use of G4's cache; never recomputed or overwritten here) ----
L = pd.read_parquet("data/processed/news_linked.parquet", columns=["url", "title", "keep", "restricted"])
L = L[L["keep"] & ~L["restricted"]] if graph_cfg["news_scope"] == "primary" else L[L["keep"]]
urls = L.drop_duplicates("url")[["url", "title"]].reset_index(drop=True)
z = np.load(TITLE_CACHE, allow_pickle=True)
if list(z["keys"]) != urls["url"].tolist():
    raise SystemExit(f"{TITLE_CACHE} keys do not match the primary-corpus URL list rebuilt from news_linked.parquet; "
                     f"refusing to use a stale/different embedding cache (and refusing to overwrite it).")
emb = z["emb"]
url_to_row = {u: i for i, u in enumerate(urls["url"])}
embedded_title = pool["url"].map(dict(zip(urls["url"], urls["title"].fillna(""))))
n_bad = int((embedded_title.isna() | (embedded_title != pool["title"].fillna(""))).sum())
if n_bad:
    raise SystemExit(f"gate 3 FAILED: {n_bad} pool rows have no cached embedding or a different title than the one "
                     f"that was embedded. NOTHING WRITTEN.")
print(f"gate 3 passed: all {len(pool)} pool rows map to a cached MiniLM embedding of the same title (dim {emb.shape[1]})")

# ---- build ----
Q, n_snap = event_queries(lambda snap: query_matrix(model, snap), store, ev)
mu, sd = hours_stats(pool)                                           # TRAIN rows only
X = item_matrix(pool, url_to_row, emb, mu, sd)
data, meta = assemble(ev, pool, Q, X)
print(f"queries: {n_snap} snapshots for {len(ev)} events; hours_before_open train mean {mu:.3f}h std {sd:.3f}h")

# ---- gate 4: structural validation ----
issues = validate(ev, pool, data, meta, expected)
if issues:
    raise SystemExit("gate 4 FAILED -- NOTHING WRITTEN:\n  " + "\n  ".join(issues[:25]))
print("gate 4 passed: counts, labels, own/nbr bookkeeping, no post-open headlines, train-only normalization")

# ---- descriptive summary (all numbers from this run) ----
rows = []
for sp in SPLITS:
    d = data[sp]
    n_items = np.array([e["items"].shape[0] for e in d])
    rows.append({"split": sp, "events": len(d), "items_total": int(n_items.sum()), "items_median": float(np.median(n_items)),
                 "items_max": int(n_items.max()), "item_dim": int(d[0]["items"].shape[1]), "q_dim": int(d[0]["q"].shape[0]),
                 "pos_rate": float(np.mean([e["label"] for e in d]))})
out = pd.DataFrame(rows)
print("\n=== Dataset ===")
print(out.round(3).to_string(index=False))
for r in rows:
    for k, v in r.items():
        if k != "split":
            log.metric(f"{r['split']}.{k}", float(v))

evq = ev.reset_index(drop=True)
same, diff = [], []
rng = np.random.default_rng(0)
for _, g in evq.groupby("isin"):
    ix = g.index.to_numpy()
    if len(ix) >= 2:
        S = Q[ix] @ Q[ix].T
        same.append(S[np.triu_indices(len(ix), 1)].mean())
a, b = rng.integers(0, len(evq), 5000), rng.integers(0, len(evq), 5000)
ok = evq["isin"].to_numpy()[a] != evq["isin"].to_numpy()[b]
diff = (Q[a[ok]] * Q[b[ok]]).sum(1)
print(f"\nquery-embedding cosine: same company at different event dates {np.mean(same):.3f}  |  "
      f"different companies {diff.mean():.3f}  (same~1 => the structural query is nearly static over time)")
log.metric("q_cos_same_company", float(np.mean(same)))
log.metric("q_cos_diff_company", float(diff.mean()))

# ---- write ----
Path("results/tables").mkdir(parents=True, exist_ok=True)
out.to_csv("results/tables/g6_dataset_summary.csv", index=False)
torch.save({"data": to_torch(data), "meta": meta,
            "norm": {"hours_mean": mu, "hours_std": sd},
            "provenance": {"checkpoint_sha256": sha, "snapshot_date": ckpt["snapshot_date"], "window": gc["window"],
                           "embed_model": graph_cfg["embed_model"], "item_features": "title_emb + hours_z (no kind/tone/domain)",
                           "n_snapshots": n_snap, "counts": expected}},
           "data/processed/g6_dataset.pt")
update_manifest("data/manifest.json", {"data/processed/g6_dataset.pt": {
    "source": "derived: G6 model-ready records (frozen G5 queries per event date + MiniLM items)",
    "retrieved": pd.Timestamp.today().date().isoformat()}})
print("\nWrote data/processed/g6_dataset.pt (gitignored, regenerable), results/tables/g6_dataset_summary.csv")