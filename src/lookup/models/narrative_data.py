"""G6 dataset assembly: turns the frozen G6 pools (g6_events/g6_pool) into the {"q", "items", "label"} records
that lookup.models.narrative.fit_narrative consumes. Everything numeric lives in numpy here (torch is imported
lazily, only where a model forward pass or tensor conversion is needed), so the wiring is testable without it.

PRE-REGISTERED INPUT RULES (enforced and tested here):
  q      = frozen G5 nnconv_res embedding of the event's company, forward-passed on snapshot(t) for the EVENT'S OWN
           date t (never one static snapshot). Snapshot features use closes strictly before t (G4 guarantee).
  items  = [MiniLM title embedding ; hours_before_open standardized with TRAIN-ONLY mean/std]. NOTHING ELSE.
           In particular `kind` (own/nbr), tone and domain are never model inputs.
  `kind`, url and link_isin travel in a SEPARATE `meta` structure, index-aligned with the items, for later
  EVALUATION (G7/G10) only."""
import numpy as np
import pandas as pd

SPLITS = ("train", "dev", "test")
EDGE_TYPES = ("similar_text", "corr")
HOURS_MAX = 72.0                      # frozen h72 window


def snapshot_inputs(snap: dict):
    """Snapshot -> (feat, edge_index, edge_attr), built EXACTLY as experiments/g5b_checkpoint.py (and
    g5_structural.py) build the G5 encoder's inputs: per-snapshot standardized [x_text | x_price], edges
    reversed (dst->src), edge_attr = [is_text, is_corr, weight]. Do not 'improve' this: the frozen G5 weights
    were trained on exactly this encoding."""
    feat = np.concatenate([snap["x_text"], snap["x_price"]], axis=1)
    feat = (feat - feat.mean(0)) / (feat.std(0) + 1e-6)
    src, dst, attr = [], [], []
    for j, name in enumerate(EDGE_TYPES):
        s, d, w = snap["edges"][name]
        src.append(d)
        dst.append(s)
        a = np.zeros((len(s), 3), np.float32)
        a[:, j], a[:, 2] = 1.0, w
        attr.append(a)
    return feat, np.stack([np.concatenate(src), np.concatenate(dst)]), np.concatenate(attr)


def query_matrix(model, snap: dict) -> np.ndarray:
    """Frozen-encoder forward pass on one snapshot -> (n_companies, out_dim), L2-normalized rows."""
    import torch
    feat, ei, ea = snapshot_inputs(snap)
    model.eval()
    with torch.no_grad():
        Z = model(torch.tensor(feat, dtype=torch.float32), torch.tensor(ei, dtype=torch.long),
                  torch.tensor(ea, dtype=torch.float32))
    return Z.numpy()


def event_queries(forward, store, events: pd.DataFrame):
    """One forward pass per UNIQUE event date (snapshot at that date), then each event takes its own
    company's row. `forward(snap) -> (n_companies, d)`. Returns (Q (n_events, d) float32, n_snapshots)."""
    events = events.reset_index(drop=True)
    isin_ix = np.array([store.idx[i] for i in events["isin"]], dtype=np.int64)
    Q, n_snap = None, 0
    for t, pos in events.groupby("date").indices.items():
        Z = np.asarray(forward(store.snapshot(t)))
        n_snap += 1
        if Z.shape[0] != store.n:
            raise ValueError(f"forward() returned {Z.shape[0]} rows for a {store.n}-company store")
        if Q is None:
            Q = np.zeros((len(events), Z.shape[1]), dtype=np.float32)
        Q[pos] = Z[isin_ix[pos]]
    if Q is None:
        raise ValueError("no events")
    return Q, n_snap


def hours_stats(pool: pd.DataFrame, fit_split: str = "train"):
    """mean/std of hours_before_open over TRAIN pool rows only (ddof=0). Never sees dev/test rows."""
    h = pool.loc[pool["split"] == fit_split, "hours_before_open"].to_numpy(float)
    if len(h) == 0:
        raise ValueError(f"no '{fit_split}' pool rows to fit normalization on")
    mu, sd = float(h.mean()), float(h.std())
    if sd < 1e-9:
        raise ValueError("hours_before_open has ~zero variance in the fit split")
    return mu, sd


def item_matrix(pool: pd.DataFrame, url_to_row: dict, emb: np.ndarray, mu: float, sd: float) -> np.ndarray:
    """(n_pool_rows, d+1) float32 = [title embedding ; standardized hours]. Reads ONLY the `url` and
    `hours_before_open` columns of the pool -- `kind`, tone, domain are structurally unreachable here."""
    rows = pool["url"].map(url_to_row)
    if rows.isna().any():
        raise ValueError(f"{int(rows.isna().sum())} pool rows have no title embedding (url not in the embedding cache)")
    E = np.asarray(emb)[rows.to_numpy(dtype=np.int64)].astype(np.float32)
    h = ((pool["hours_before_open"].to_numpy(float) - mu) / sd).astype(np.float32)[:, None]
    return np.concatenate([E, h], axis=1)


def assemble(events: pd.DataFrame, pool: pd.DataFrame, Q: np.ndarray, X: np.ndarray):
    """Returns (data, meta), both {split: [per-event record]} in (date, event_id) order.
    data record: {"q", "items", "label", "event_id"}  -- model-facing; contains NO `kind`.
    meta record: {"event_id", "kind", "url", "link_isin", "hours_before_open"} -- evaluation-only, index-aligned
    with that event's items."""
    events, pool = events.reset_index(drop=True), pool.reset_index(drop=True)
    if len(Q) != len(events) or len(X) != len(pool):
        raise ValueError("Q/X lengths do not match events/pool")
    by_event = pool.groupby("event_id", sort=False).indices
    ev_ids = set(events["event_id"])
    if ev_ids - set(by_event):
        raise ValueError(f"{len(ev_ids - set(by_event))} events have no pool rows")
    if set(by_event) - ev_ids:
        raise ValueError(f"{len(set(by_event) - ev_ids)} pool events are not in the events table")
    kind, url, link = pool["kind"].to_numpy(), pool["url"].to_numpy(), pool["link_isin"].to_numpy()
    hrs = pool["hours_before_open"].to_numpy(float)
    data = {s: [] for s in SPLITS}
    meta = {s: [] for s in SPLITS}
    for k in events.sort_values(["date", "event_id"], kind="stable").index:
        r = events.loc[k]
        ix = by_event[r["event_id"]]
        data[r["split"]].append({"q": Q[k].astype(np.float32), "items": X[ix].astype(np.float32),
                                 "label": int(r["label"]), "event_id": r["event_id"]})
        meta[r["split"]].append({"event_id": r["event_id"], "kind": kind[ix].copy(), "url": url[ix].copy(),
                                 "link_isin": link[ix].copy(), "hours_before_open": hrs[ix].copy()})
    return data, meta


def validate(events, pool, data, meta, expected_counts=None) -> list:
    """Returns a list of problems (empty = clean). The build script refuses to write anything unless empty."""
    issues = []
    if events["event_id"].duplicated().any():
        issues.append("duplicate event_id in events")
    ev = events.drop_duplicates("event_id").set_index("event_id")
    seen = set()
    for sp in SPLITS:
        d, m = data.get(sp, []), meta.get(sp, [])
        if len(d) != len(m):
            issues.append(f"{sp}: data/meta length differ ({len(d)} vs {len(m)})")
        if expected_counts is not None and len(d) != int(expected_counts.get(sp, -1)):
            issues.append(f"{sp}: {len(d)} events, expected {expected_counts.get(sp)}")
        for e, mm in zip(d, m):
            eid = e["event_id"]
            if mm["event_id"] != eid:
                issues.append(f"{sp}: data/meta misaligned at {eid}")
                continue
            if eid not in ev.index:
                issues.append(f"{sp}: {eid} not in events")
                continue
            r = ev.loc[eid]
            seen.add(eid)
            if r["split"] != sp:
                issues.append(f"{eid}: stored under {sp} but events says {r['split']}")
            if e["label"] not in (0, 1) or e["label"] != int(r["label"]):
                issues.append(f"{eid}: label {e['label']} != events label {r['label']}")
            if not np.isfinite(e["q"]).all():
                issues.append(f"{eid}: non-finite q")
            elif abs(float(np.linalg.norm(e["q"])) - 1.0) > 1e-3:
                issues.append(f"{eid}: q is not unit-norm ({np.linalg.norm(e['q']):.4f})")
            if not np.isfinite(e["items"]).all():
                issues.append(f"{eid}: non-finite items")
            if e["items"].shape[0] != int(r["n_own"]) + int(r["n_nbr"]):
                issues.append(f"{eid}: {e['items'].shape[0]} items, events says {int(r['n_own']) + int(r['n_nbr'])}")
            k = mm["kind"]
            if int((k == "own").sum()) != int(r["n_own"]) or int((k == "nbr").sum()) != int(r["n_nbr"]):
                issues.append(f"{eid}: own/nbr counts in meta disagree with events")
    if seen != set(events["event_id"]):
        issues.append(f"{len(set(events['event_id']) - seen)} events missing from the dataset")
    h = pool["hours_before_open"]
    if (h < 0).any() or (h > HOURS_MAX).any():
        issues.append("hours_before_open outside [0, 72] (window/leakage problem)")
    if (pool["ts"] > pool["open_ts"]).any():
        issues.append("pool contains a headline timestamped AFTER the event day's open (leakage)")
    tr = [e["items"][:, -1] for e in data.get("train", [])]
    if tr:
        z = np.concatenate(tr).astype(np.float64)
        if abs(z.mean()) > 1e-4 or abs(z.std() - 1.0) > 1e-4:
            issues.append(f"train hours column is not standardized (mean {z.mean():.2e}, std {z.std():.4f}): "
                          f"normalization was not fit on exactly the train rows")
    return issues


def to_torch(data: dict) -> dict:
    """numpy records -> torch records in the exact format fit_narrative expects."""
    import torch
    return {sp: [{"q": torch.tensor(e["q"], dtype=torch.float32), "items": torch.tensor(e["items"], dtype=torch.float32),
                  "label": e["label"], "event_id": e["event_id"]} for e in recs] for sp, recs in data.items()}


def logged_checkpoint_sha(pattern: str = "results/logs/g5b_checkpoint/*.jsonl") -> str:
    """The sha256 prefix the verified g5b_checkpoint run logged for the checkpoint it saved. Refuses to guess:
    zero records, or more than one DIFFERENT value, is an error (a run that failed reproduction logs none)."""
    import glob
    import json
    found = set()
    for fp in glob.glob(pattern):
        with open(fp, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    if rec.get("type") == "checkpoint":
                        found.add(rec["sha256"])
    if len(found) != 1:
        raise ValueError(f"expected exactly one logged checkpoint sha256 under {pattern}, found {sorted(found)}")
    return found.pop()