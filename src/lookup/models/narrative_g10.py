"""G10 (attribution validity): counterfactual masking (Check 1) and alignment AUC (Check 2).

Definitions are those pinned in PROTOCOL.md ("G10 definitions"):
  * mean substitution: a masked item's FULL feature vector is replaced by the mean item vector over TRAIN items;
    the model is re-run on the modified item set (attention is recomputed; item count is unchanged);
  * rankings for "top-K": trained attention weight, input-gradient saliency (L2 norm over feature dims of
    d logit / d item_i on the unmodified input), or random (20 draws per event per seed);
  * Fidelity+ keeps the top-K (K_eff = min(K, n)); Fidelity- masks the top-K (K_eff = min(K, n-1), so >= 1 item remains);
  * metric: balanced accuracy at threshold 0.5, seed-mean, event-level paired bootstrap with SHARED resamples;
  * gaps (positive = the ranking is functionally load-bearing):
        Fidelity+ gap = bal(keep top-K) - bal(keep random-K);   Fidelity- gap = bal(mask random-K) - bal(mask top-K).
Statistics are numpy/pandas and unit-tested without torch; the torch glue only runs a model forward/backward."""
import numpy as np
import pandas as pd

from lookup.models.narrative_eval import bal_acc, boot_balanced, bootstrap_indices, percentile_ci

SOURCES = ("attention", "saliency")


# ---------------- selection helpers (pure) ----------------
def k_effective(n: int, K: int, mode: str) -> int:
    """keep: min(K, n); mask: min(K, n - 1) so at least one original item remains."""
    return min(K, n) if mode == "keep" else min(K, n - 1)


def top_k(scores, k: int) -> np.ndarray:
    """Indices of the k largest scores; ties broken by lower index (deterministic)."""
    scores = np.asarray(scores, dtype=float)
    return np.lexsort((np.arange(len(scores)), -scores))[:k]


def indices_to_mask(n: int, chosen: np.ndarray, mode: str) -> np.ndarray:
    """keep -> mask everything EXCEPT chosen; mask -> mask exactly chosen."""
    chosen = np.asarray(chosen, dtype=int)
    return np.setdiff1d(np.arange(n), chosen) if mode == "keep" else chosen


def random_choices(n: int, k: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    return np.vstack([rng.choice(n, size=k, replace=False) for _ in range(draws)]) if k > 0 else np.zeros((draws, 0), dtype=int)


def mean_item_vector(train_items) -> np.ndarray:
    """Mean over ALL train items (rows of every train event's item matrix)."""
    return np.concatenate([np.asarray(x, dtype=np.float64) for x in train_items]).mean(axis=0).astype(np.float32)


def rank_agreement(att, sal) -> dict:
    """Descriptive attention-vs-saliency agreement over events with >= 3 items: mean Spearman correlation, top-1 agreement
    rate, and the chance level of top-1 agreement (mean 1/n)."""
    sp, top1, chance = [], [], []
    for a, s in zip(att, sal):
        if len(a) < 3:
            continue
        ra, rs = pd.Series(a).rank().to_numpy(), pd.Series(s).rank().to_numpy()
        sp.append(float(np.corrcoef(ra, rs)[0, 1]) if ra.std() > 0 and rs.std() > 0 else np.nan)
        top1.append(float(top_k(a, 1)[0] == top_k(s, 1)[0]))
        chance.append(1.0 / len(a))
    return {"n_events": len(top1), "spearman_mean": float(np.nanmean(sp)), "top1_agreement": float(np.mean(top1)),
            "top1_chance": float(np.mean(chance))}


# ---------------- Check 1 analysis (pure) ----------------
def analyze_fidelity(y, P: dict, B: int, seed: int, K_list=(1, 2), hidden: int = 8, primary_hidden: int = 8):
    """P: {'full': (S, n), (source, mode, K): (rows, n)} for source in attention/saliency/random (0/1 predictions).
    Returns (summary, contrasts) DataFrames. All bootstrap vectors use the SAME event resamples.
    Roles: attention-vs-random at the primary width and K=1 is PRIMARY; every other K / saliency / attention-vs-saliency
    contrast is SECONDARY; any non-primary width is SENSITIVITY."""
    y = np.asarray(y)
    idx = bootstrap_indices(len(y), B, seed)
    boot = {k: boot_balanced(np.asarray(v, dtype=float), y, idx) for k, v in P.items()}
    point = {k: float(np.mean([bal_acc(y, row) for row in np.asarray(v, dtype=float)])) for k, v in P.items()}
    lo, hi = percentile_ci(boot["full"])
    rows = [{"hidden": hidden, "K": 0, "source": "full", "bal_keep": point["full"], "keep_lo": lo, "keep_hi": hi,
             "bal_mask": np.nan, "mask_lo": np.nan, "mask_hi": np.nan, "gap_plus": np.nan, "gap_minus": np.nan}]
    con = []

    def add(name, K, role, d, vec):
        lo_, hi_ = percentile_ci(vec)
        con.append({"hidden": hidden, "K": K, "contrast": name, "role": role, "diff": float(d), "lo": lo_, "hi": hi_,
                    "frac_boot_gt0": float(np.nanmean(vec > 0)), "n_boot": B})

    def role(K, is_attention_vs_random):
        if hidden != primary_hidden:
            return "sensitivity"
        return "primary" if (K == 1 and is_attention_vs_random) else "secondary"

    for K in K_list:
        gp, gm = {}, {}
        for src in SOURCES:
            gp[src] = (point[(src, "keep", K)] - point[("random", "keep", K)], boot[(src, "keep", K)] - boot[("random", "keep", K)])
            gm[src] = (point[("random", "mask", K)] - point[(src, "mask", K)], boot[("random", "mask", K)] - boot[(src, "mask", K)])
        for src in SOURCES + ("random",):
            kl, kh = percentile_ci(boot[(src, "keep", K)])
            ml, mh = percentile_ci(boot[(src, "mask", K)])
            rows.append({"hidden": hidden, "K": K, "source": src, "bal_keep": point[(src, "keep", K)], "keep_lo": kl, "keep_hi": kh,
                         "bal_mask": point[(src, "mask", K)], "mask_lo": ml, "mask_hi": mh,
                         "gap_plus": gp[src][0] if src in gp else np.nan, "gap_minus": gm[src][0] if src in gm else np.nan})
        for src in SOURCES:
            add(f"{src}: Fidelity+ gap vs random", K, role(K, src == "attention"), *gp[src])
            add(f"{src}: Fidelity- gap vs random", K, role(K, src == "attention"), *gm[src])
        add("attention - saliency: Fidelity+ gap", K, role(K, False), gp["attention"][0] - gp["saliency"][0], gp["attention"][1] - gp["saliency"][1])
        add("attention - saliency: Fidelity- gap", K, role(K, False), gm["attention"][0] - gm["saliency"][0], gm["attention"][1] - gm["saliency"][1])
    return pd.DataFrame(rows), pd.DataFrame(con)


# ---------------- Check 2 (pure) ----------------
def auc_mw(scores, labels) -> float:
    """Mann-Whitney AUC with average ranks for ties; NaN if one class is absent."""
    s, y = np.asarray(scores, dtype=float), np.asarray(labels)
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(s).rank(method="average").to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def alignment_auc(df: pd.DataFrame, groups: dict, B: int, seed: int):
    """df: judged pairs with columns event_id, y and one score column per run/system. groups: {system: [score columns]}
    (several columns = several seeds; the system AUC is their mean). Returns (summary, paired-vs-first-system helper data).
    Pooled AUC is the pre-registered primary; the within-event mean AUC is secondary. Event-level bootstrap, shared resamples."""
    ev_ids = df["event_id"].unique()
    rows_of = {e: np.flatnonzero((df["event_id"] == e).to_numpy()) for e in ev_ids}
    y = df["y"].to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ev_ids), size=(B, len(ev_ids)))
    cols = {c: df[c].to_numpy(float) for cs in groups.values() for c in cs}
    point_pooled = {s: float(np.mean([auc_mw(df[c], y) for c in cs])) for s, cs in groups.items()}
    # per-event AUC (events with both classes)
    per_ev = {s: {e: [auc_mw(df[c].to_numpy()[rows_of[e]], y[rows_of[e]]) for c in cs] for e in ev_ids} for s, cs in groups.items()}
    valid = [e for e in ev_ids if 0 < y[rows_of[e]].sum() < len(rows_of[e])]
    point_within = {s: float(np.mean([np.mean(per_ev[s][e]) for e in valid])) for s in groups}
    boot_pooled = {s: np.zeros(B) for s in groups}
    boot_within = {s: np.zeros(B) for s in groups}
    vset = set(valid)
    valid_mask = np.array([e in vset for e in ev_ids])
    within_mat = {s: np.array([np.mean(per_ev[s][e]) for e in ev_ids]) for s in groups}
    for b in range(B):
        rows = np.concatenate([rows_of[ev_ids[i]] for i in draws[b]])
        yb = y[rows]
        for s, cs in groups.items():
            boot_pooled[s][b] = np.mean([auc_mw(cols[c][rows], yb) for c in cs])
            m = valid_mask[draws[b]]
            boot_within[s][b] = np.nanmean(within_mat[s][draws[b]][m]) if m.any() else np.nan
    return {"point_pooled": point_pooled, "point_within": point_within, "boot_pooled": boot_pooled, "boot_within": boot_within}


def alignment_tables(res: dict, systems_ref: list, attention_name: str):
    """Summary per system + paired (attention - reference) contrasts, for pooled (primary) and within-event (secondary)."""
    summ, con = [], []
    for kind in ("pooled", "within"):
        pt, bt = res[f"point_{kind}"], res[f"boot_{kind}"]
        for s in pt:
            lo, hi = percentile_ci(bt[s])
            summ.append({"kind": kind, "system": s, "auc": pt[s], "lo": lo, "hi": hi})
        for ref in systems_ref:
            d = bt[attention_name] - bt[ref]
            lo, hi = percentile_ci(d)
            con.append({"kind": kind, "contrast": f"{attention_name} - {ref}", "diff": pt[attention_name] - pt[ref], "lo": lo, "hi": hi,
                        "frac_boot_gt0": float(np.nanmean(d > 0))})
    return pd.DataFrame(summ), pd.DataFrame(con)


# ---------------- torch glue ----------------
def saliency_scores(model, q, items) -> np.ndarray:
    """L2 norm over feature dims of d logit / d item_i, on the unmodified input."""
    import torch
    model.eval()
    x = items.detach().clone().requires_grad_(True)
    logit, _ = model(q, x)
    (g,) = torch.autograd.grad(logit, x)
    return g.detach().norm(dim=1).numpy().astype(float)


def _predict(model, q, x) -> float:
    import torch
    with torch.no_grad():
        return float(float(torch.sigmoid(model(q, x)[0])) > 0.5)


def _replace(items, idx, mean_vec):
    import torch
    x = items.detach().clone()
    if len(idx):
        x[torch.as_tensor(np.asarray(idx, dtype=np.int64))] = mean_vec
    return x


def fidelity_run(model, records, mean_vec, rng, K_list=(1, 2), draws: int = 20):
    """One model, all events. Returns dict of predictions (see analyze_fidelity), per-event attention/saliency vectors and
    the K_eff bookkeeping."""
    import torch
    mv = torch.as_tensor(np.asarray(mean_vec, dtype=np.float32))
    model.eval()
    n_ev = len(records)
    out = {"full": np.zeros(n_ev)}
    for K in K_list:
        for mode in ("keep", "mask"):
            for src in SOURCES:
                out[(src, mode, K)] = np.zeros(n_ev)
            out[("random", mode, K)] = np.zeros((draws, n_ev))
    atts, sals, keff = [], [], {(m, K): np.zeros(n_ev, dtype=int) for K in K_list for m in ("keep", "mask")}
    for i, e in enumerate(records):
        q, items = e["q"], e["items"]
        n = items.shape[0]
        with torch.no_grad():
            _, w = model(q, items)
        w = w.numpy().astype(float)
        s = saliency_scores(model, q, items)
        atts.append(w)
        sals.append(s)
        out["full"][i] = _predict(model, q, items)
        for K in K_list:
            for mode in ("keep", "mask"):
                k = k_effective(n, K, mode)
                keff[(mode, K)][i] = k
                for src, sc in (("attention", w), ("saliency", s)):
                    out[(src, mode, K)][i] = _predict(model, q, _replace(items, indices_to_mask(n, top_k(sc, k), mode), mv))
                for d, ch in enumerate(random_choices(n, k, draws, rng)):
                    out[("random", mode, K)][d, i] = _predict(model, q, _replace(items, indices_to_mask(n, ch, mode), mv))
    out["_att"], out["_sal"], out["_keff"] = atts, sals, keff
    return out


# ---------------- Check 2 data assembly (pure) ----------------
def build_alignment_frame(judge_ok: pd.DataFrame, rankings_p2: pd.DataFrame, metas, weights: dict, baselines):
    """Judged TEST pairs with the judge label (y), every baseline's P2 score, and the attention weight of each trained run.
    weights: {(hidden, seed): [per-event 1-D arrays aligned with metas]}. Returns (df, groups) for alignment_auc().
    Raises if any judged pair lacks a baseline score or an attention weight (the candidate sets must coincide)."""
    key = ["event_id", "link_isin", "url"]
    df = judge_ok[key + ["relevant"]].rename(columns={"relevant": "y"}).drop_duplicates(key).reset_index(drop=True)
    sc = rankings_p2.pivot_table(index=key, columns="system", values="score", aggfunc="first").reset_index()
    df = df.merge(sc[key + list(baselines)], on=key, how="left")
    if df[list(baselines)].isna().any().any():
        raise ValueError("some judged pairs have no baseline score in the P2 rankings")
    n_items = {m["event_id"]: len(m["url"]) for m in metas}
    df["n_items"] = df["event_id"].map(n_items)
    groups = {b: [b] for b in baselines}
    for (h, s), ws in sorted(weights.items()):
        long = pd.DataFrame({"event_id": np.concatenate([[m["event_id"]] * len(m["url"]) for m in metas]),
                             "link_isin": np.concatenate([np.asarray(m["link_isin"]) for m in metas]),
                             "url": np.concatenate([np.asarray(m["url"]) for m in metas]),
                             f"att_h{h}_s{s}": np.concatenate([np.asarray(w, dtype=float) for w in ws])})
        df = df.merge(long, on=key, how="left")
        if df[f"att_h{h}_s{s}"].isna().any():
            raise ValueError(f"some judged pairs have no attention weight (hidden {h}, seed {s})")
        df[f"attxn_h{h}_s{s}"] = df[f"att_h{h}_s{s}"] * df["n_items"]
        groups.setdefault(f"attention_h{h}", []).append(f"att_h{h}_s{s}")
        groups.setdefault(f"attention_h{h}_xn", []).append(f"attxn_h{h}_s{s}")
    return df, groups