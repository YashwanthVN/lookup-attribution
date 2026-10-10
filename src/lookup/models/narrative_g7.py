"""G7 (retrieval reuse): turn trained attention weights into rankings in the EXACT schema of g3b_rankings.parquet so the
existing event_metrics()/summarize()/paired_diff_events() machinery scores them against the existing G3b judged labels.
Pure numpy/pandas except collect_attention_weights() (loads checkpoints, forwards the TEST records).

`kind` is read here for EVALUATION only (pool P1 = own candidates; composition diagnostics); it is never a model input."""
import numpy as np
import pandas as pd

RANK_COLS = ["event_id", "split", "kind", "link_isin", "url", "pool", "system", "score", "rank"]


def _rank_desc(w: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """1-based ranks of items `idx` by descending weight; ties broken by original item order (deterministic)."""
    order = np.lexsort((idx, -w[idx]))
    r = np.empty(len(idx), dtype=int)
    r[order] = np.arange(1, len(idx) + 1)
    return r


def rankings_from_weights(weights, metas, system: str, split: str = "test") -> pd.DataFrame:
    """weights: per-event 1-D arrays aligned with metas[i]['url'/'link_isin'/'kind']. Returns long rankings for pool P2
    (all candidates) and P1 (own candidates only, re-ranked among themselves from the SAME weights)."""
    frames = []
    for w, m in zip(weights, metas):
        w = np.asarray(w, dtype=float)
        n = len(m["url"])
        if len(w) != n:
            raise ValueError(f"{m['event_id']}: {len(w)} weights for {n} candidates")
        kind = np.asarray(m["kind"])
        base = pd.DataFrame({"event_id": m["event_id"], "split": split, "kind": kind, "link_isin": np.asarray(m["link_isin"]),
                             "url": np.asarray(m["url"]), "system": system, "score": w})
        p2 = base.assign(pool="P2", rank=_rank_desc(w, np.arange(n)))
        own = np.flatnonzero(kind == "own")
        p1 = base.iloc[own].assign(pool="P1", rank=_rank_desc(w, own))
        frames += [p1, p2]
    return pd.concat(frames, ignore_index=True)[RANK_COLS]


def random_weights(metas, seed: int):
    """REHEARSAL ONLY: seeded random 'attention' with the right shapes (no trained model involved)."""
    rng = np.random.default_rng(seed)
    return [rng.random(len(m["url"])) for m in metas]


def _sets(df: pd.DataFrame) -> dict:
    return {k: frozenset(zip(g["link_isin"], g["url"])) for k, g in df.groupby(["event_id", "pool"])}


def candidate_set_issues(att: pd.DataFrame, base: pd.DataFrame) -> list:
    """Per (event, pool) the attention candidates must be EXACTLY the baselines' candidates (same pool, same items)."""
    issues = []
    a = _sets(att)
    b = _sets(base[base["system"] == base["system"].iloc[0]])
    if set(a) != set(b):
        issues.append(f"(event, pool) sets differ: only attention {len(set(a) - set(b))}, only baseline {len(set(b) - set(a))}")
    for k in set(a) & set(b):
        if a[k] != b[k]:
            issues.append(f"candidate set differs for {k}")
            if len(issues) > 5:
                break
    return issues


def judged_keys(relevance: dict) -> set:
    return set(relevance.keys())


def judged_coverage(rankings: pd.DataFrame, judged: set, k: int = 3) -> pd.DataFrame:
    """Share of each system's top-k picks that the judge actually labelled (pooling coverage), by pool and kind."""
    r = rankings[rankings["rank"] <= k].copy()
    r["judged"] = [(e, i, u) in judged for e, i, u in zip(r["event_id"], r["link_isin"], r["url"])]
    out = r.groupby(["pool", "system"])["judged"].mean().rename("judged_share").reset_index()
    by_kind = r.groupby(["pool", "system", "kind"])["judged"].mean().unstack("kind").add_prefix("judged_share_").reset_index()
    return out.merge(by_kind, on=["pool", "system"], how="left")


def condense(rankings: pd.DataFrame, judged: set) -> pd.DataFrame:
    """SENSITIVITY: drop never-judged candidates and re-rank the rest 1..m (condensed lists). Gives a ranking credit for
    judged items only; baselines' top-3 are all judged by construction, so this matters for the new system only."""
    r = rankings.copy()
    r = r[[(e, i, u) in judged for e, i, u in zip(r["event_id"], r["link_isin"], r["url"])]].copy()
    r = r.sort_values(["event_id", "pool", "system", "rank"], kind="stable")
    r["rank"] = r.groupby(["event_id", "pool", "system"]).cumcount() + 1
    return r.reset_index(drop=True)


def seed_mean(mm: pd.DataFrame, pattern_sep: str = "_s") -> pd.DataFrame:
    """event_metrics output for systems named '<base>_s<seed>' -> one row per (event, base) = mean over seeds."""
    d = mm.copy()
    d["base"] = d["system"].str.rsplit(pattern_sep, n=1).str[0]
    num = [c for c in d.columns if c not in ("event_id", "system", "base")]
    out = d.groupby(["event_id", "base"])[num].mean().reset_index().rename(columns={"base": "system"})
    return out


def seed_spread(mm: pd.DataFrame, cols, pattern_sep: str = "_s") -> pd.DataFrame:
    """Per base system: min/max over seeds of the event-mean of each metric (seed-to-seed spread, reported separately)."""
    d = mm.copy()
    d["base"] = d["system"].str.rsplit(pattern_sep, n=1).str[0]
    per_seed = d.groupby(["base", "system"])[list(cols)].mean().reset_index()
    return per_seed.groupby("base")[list(cols)].agg(["min", "max"]).reset_index()


def own_share_per_event(rankings: pd.DataFrame, pool: str = "P2", k: int = 3) -> pd.DataFrame:
    """Share of each event's top-k picks that are 'own' (descriptive composition, as in g3b_p2_composition)."""
    r = rankings[(rankings["pool"] == pool) & (rankings["rank"] <= k)]
    return r.groupby(["event_id", "system"])["kind"].apply(lambda s: float((s == "own").mean())).reset_index(name="own_share")


def collect_attention_weights(runs: pd.DataFrame, records):
    """{(hidden, seed): [per-event weight arrays]} from the final attention checkpoints, forward on `records`."""
    import torch
    from lookup.models.narrative_train import load_checkpoint_narrative
    out = {}
    for r in runs[runs["system"] == "attention"].itertuples():
        model, _ = load_checkpoint_narrative(r.ckpt)
        ws = []
        with torch.no_grad():
            for e in records:
                _, w = model(e["q"], e["items"])
                ws.append(w.numpy().astype(float))
        out[(int(r.hidden), int(r.seed))] = ws
    return out