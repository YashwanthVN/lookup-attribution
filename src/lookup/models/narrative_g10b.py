"""G10b (EXPLORATORY diagnostic, not pre-registered): is the attention-vs-gradient-saliency agreement found in G10 mechanical?

Identity (derived in the docstring of `analytic_gradient`, verified by finite differences in tests): for
    ctx = sum_j w_j x_j,  w = softmax(s),  s_i = a . LeakyReLU(Wq q + Wk x_i),  logit = f(ctx, q)
the input gradient is   d logit / d x_i = w_i * ( g + (c_i - cbar) * u_i ),
    g = d logit/d ctx,  c_i = x_i . g,  cbar = sum_j w_j c_j,  u_i = Wk^T (slope_i * a)   (slope = 1 if pre-act > 0 else 0.2).
So the L2 saliency is  sal_i = w_i * h_i  with  h_i = || g + (c_i - cbar) u_i ||  (a per-item factor).
Rank agreement between w and sal is then mechanical to the extent that spread of log w across items dominates spread of log h.

The statistics below need only (w, sal) per event, so they are black-box (h_i = sal_i / w_i) and need no model internals:
  1. observed per-event Spearman(w, sal);
  2. null: Spearman(w, w * h_perm) with h permuted within the event (keeps w and the marginal of h, destroys any item-specific link);
  3. log-spread ratio std(log w) / std(log h) per event (>1: attention dominates the ordering);
  4. occlusion: |delta logit| when item i is replaced by the train-mean vector; Spearman against w and against sal.
Numpy/pandas only except the two torch glue functions at the bottom."""
import numpy as np

EPS = 1e-12


def _rank(x) -> np.ndarray:
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x), dtype=float)
    xs = x[order]                                   # average ranks for ties
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def spearman(a, b) -> float:
    """Spearman rho with average ranks; NaN if n < 3 or either input is constant."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) != len(b):
        raise ValueError("length mismatch")
    if len(a) < 3:
        return float("nan")
    ra, rb = _rank(a) - _rank(a).mean(), _rank(b) - _rank(b).mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float("nan") if d < EPS else float((ra * rb).sum() / d)


def per_item_factor(w, sal) -> np.ndarray:
    """h_i = sal_i / w_i."""
    w, sal = np.asarray(w, float), np.asarray(sal, float)
    return sal / np.maximum(w, EPS)


def analytic_gradient(w, g, c, u) -> np.ndarray:
    """(n, d) matrix of d logit / d x_i = w_i (g + (c_i - cbar) u_i).
    Derivation: d ctx / d x_i = w_i I + sum_j x_j dw_j/dx_i, dw_j/ds_i = w_j (delta_ji - w_i), ds_i/dx_i = u_i, hence
    sum_j x_j dw_j/ds_i = w_i (x_i - xbar) and, contracting with g, the (c_i - cbar) factor."""
    w, c = np.asarray(w, float), np.asarray(c, float)
    cbar = float((w * c).sum())
    return w[:, None] * (np.asarray(g, float)[None, :] + (c - cbar)[:, None] * np.asarray(u, float))


def shuffled_h_null(w, h, n_perm: int, rng: np.random.Generator) -> np.ndarray:
    """Spearman(w, w * h_perm) over n_perm within-event permutations of h. NaN-free array of length n_perm (or NaNs if n<3)."""
    w, h = np.asarray(w, float), np.asarray(h, float)
    return np.array([spearman(w, w * rng.permutation(h)) for _ in range(n_perm)])


def log_spread_ratio(w, h) -> float:
    """std(log w) / std(log h) over the items of one event (ddof=0); inf if h is constant, NaN if both are."""
    lw, lh = np.log(np.maximum(np.asarray(w, float), EPS)), np.log(np.maximum(np.asarray(h, float), EPS))
    sw, sh = lw.std(), lh.std()
    if sh < EPS:
        return float("nan") if sw < EPS else float("inf")
    return float(sw / sh)


def event_rank_stats(w, sal, occ, n_perm: int, rng: np.random.Generator) -> dict:
    """Everything for one event (one model). occ = |delta logit| under mean-vector occlusion of each item."""
    w, sal, occ = (np.asarray(v, float) for v in (w, sal, occ))
    h = per_item_factor(w, sal)
    null = shuffled_h_null(w, h, n_perm, rng)
    return {"n": len(w), "rho_obs": spearman(w, sal), "rho_null": float(np.nanmean(null)) if len(null) and not np.isnan(null).all() else float("nan"),
            "spread_ratio": log_spread_ratio(w, h),
            "rho_occ_att": spearman(occ, w), "rho_occ_sal": spearman(occ, sal),
            "top1_att_sal": float(np.argmax(w) == np.argmax(sal)), "top1_att_occ": float(np.argmax(w) == np.argmax(occ)),
            "top1_sal_occ": float(np.argmax(sal) == np.argmax(occ))}


def boot_mean_ci(x, B: int, seed: int, alpha: float = 0.05):
    """(mean, lo, hi) percentile-bootstrap over the finite entries of x (events)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(B, len(x)))].mean(axis=1)
    return float(x.mean()), float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def summarize_checkpoints(rows, B: int, seed: int):
    """rows: list of dicts from event_rank_stats plus 'hidden' and 'seed' keys. Returns a list of summary dicts per
    (hidden, metric): seed-averaged per-event values (events aligned across seeds), then a bootstrap over events."""
    import pandas as pd
    df = pd.DataFrame(rows)
    metrics = ["rho_obs", "rho_null", "spread_ratio", "rho_occ_att", "rho_occ_sal", "top1_att_sal", "top1_att_occ", "top1_sal_occ"]
    out = []
    for h, g in df.groupby("hidden"):
        per_ev = g.replace([np.inf, -np.inf], np.nan).groupby("event_pos")[metrics].mean()
        for m in metrics:
            mean, lo, hi = boot_mean_ci(per_ev[m].to_numpy(), B, seed)
            out.append({"hidden": h, "metric": m, "mean": mean, "lo": lo, "hi": hi, "n_events": int(per_ev[m].notna().sum())})
        d = (per_ev["rho_occ_att"] - per_ev["rho_occ_sal"]).to_numpy()
        mean, lo, hi = boot_mean_ci(d, B, seed)
        out.append({"hidden": h, "metric": "rho_occ_att_minus_sal", "mean": mean, "lo": lo, "hi": hi, "n_events": int(np.isfinite(d).sum())})
    return out


# ---------------- torch glue ----------------
def decompose_event(model, q, items):
    """(w, sal) from the unmodified model: attention weights and L2 input-gradient saliency (same definition as G10)."""
    import torch
    model.eval()
    x = items.detach().clone().requires_grad_(True)
    logit, w = model(q, x)
    (gr,) = torch.autograd.grad(logit, x)
    return w.detach().numpy().astype(float), gr.detach().norm(dim=1).numpy().astype(float)


def occlusion_abs_deltas(model, q, items, mean_vec) -> np.ndarray:
    """|logit(full) - logit(item i replaced by mean_vec)| for each i (one forward pass per item)."""
    import torch
    mv = torch.as_tensor(np.asarray(mean_vec, dtype=np.float32))
    model.eval()
    with torch.no_grad():
        base = float(model(q, items)[0])
        out = np.zeros(items.shape[0])
        for i in range(items.shape[0]):
            x = items.clone()
            x[i] = mv
            out[i] = abs(base - float(model(q, x)[0]))
    return out