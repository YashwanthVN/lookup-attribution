"""G6 one-shot evaluation helpers: event-level bootstrap of seed-mean balanced accuracy, paired contrasts, checkpoint
integrity. Everything statistical is plain numpy/pandas (unit-tested without torch); only collect_predictions() touches
torch, and it only loads saved checkpoints and runs them forward on whatever records it is handed.

Statistics exactly as locked in PROTOCOL.md ("G6 training configuration"): per system, the seed-mean balanced accuracy;
95% percentile-bootstrap CI over EVENTS; each resample draws events ONCE and applies the same draw to every seed's
predictions (and to every system), then averages over seeds; paired contrasts use the SAME resamples."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def bal_acc(y, pred) -> float:
    y, pred = np.asarray(y), np.asarray(pred)
    pos, neg = (y == 1), (y == 0)
    if not pos.any() or not neg.any():
        return float("nan")
    return float(0.5 * (pred[pos].mean() + (1 - pred[neg]).mean()))


def bootstrap_indices(n: int, B: int, seed: int) -> np.ndarray:
    """(B, n) event indices drawn with replacement; one draw shared by every system and seed."""
    return np.random.default_rng(seed).integers(0, n, size=(B, n))


def boot_balanced(preds: np.ndarray, y: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """preds (S, n) in {0,1} (one row per seed); y (n,); idx (B, n) -> (B,) seed-mean balanced accuracy per resample.
    A resample lacking either class is NaN (it depends only on y, so it is NaN for every system alike)."""
    preds, y = np.asarray(preds, dtype=float), np.asarray(y, dtype=float)
    yb = y[idx]                                                    # (B, n)
    pos, neg = yb.sum(1), (1 - yb).sum(1)
    bad = (pos == 0) | (neg == 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        per_seed = []
        for s in range(preds.shape[0]):
            pb = preds[s][idx]                                     # (B, n)
            tpr = (pb * yb).sum(1) / pos
            tnr = ((1 - pb) * (1 - yb)).sum(1) / neg
            per_seed.append(0.5 * (tpr + tnr))
    out = np.mean(per_seed, axis=0)
    out[bad] = np.nan
    return out


def percentile_ci(x, alpha: float = 0.05):
    lo, hi = np.nanpercentile(x, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def default_contrasts(primary_hidden: int, sens_hidden: int):
    """(name, a_key, b_key, role). Keys are (system, hidden); majority is ('majority', 0)."""
    out = []
    for h, role_main, role_sec in ((primary_hidden, "primary", "secondary"), (sens_hidden, "sensitivity", "sensitivity")):
        out.append((f"attention - mean_pool (h{h})", ("attention", h), ("mean_pool", h), role_main))
        out.append((f"attention - random_attention (h{h})", ("attention", h), ("random_attention", h), role_sec))
        out.append((f"attention - majority (h{h})", ("attention", h), ("majority", 0), role_sec))
    return out


def analyze(y, preds: dict, B: int, seed: int, contrasts):
    """preds: {(system, hidden): (S, n) array of 0/1 predictions, rows ordered by seed}.
    Returns (results, contrasts_df, per_run) DataFrames."""
    y = np.asarray(y)
    idx = bootstrap_indices(len(y), B, seed)
    boots, res_rows, run_rows = {}, [], []
    for key, P in preds.items():
        P = np.asarray(P, dtype=float)
        boots[key] = boot_balanced(P, y, idx)
        per = [bal_acc(y, P[s]) for s in range(P.shape[0])]
        lo, hi = percentile_ci(boots[key])
        res_rows.append({"system": key[0], "hidden": key[1], "n_seeds": P.shape[0], "bal_acc": float(np.mean(per)),
                         "ci_lo": lo, "ci_hi": hi, "seed_min": float(np.min(per)), "seed_max": float(np.max(per)),
                         "accuracy": float(np.mean([(P[s] == y).mean() for s in range(P.shape[0])])),
                         "tpr": float(np.mean([P[s][y == 1].mean() for s in range(P.shape[0])])),
                         "tnr": float(np.mean([(1 - P[s][y == 0]).mean() for s in range(P.shape[0])])),
                         "pred_pos_rate": float(P.mean()), "n_boot": B, "n_boot_nan": int(np.isnan(boots[key]).sum())})
        for s in range(P.shape[0]):
            run_rows.append({"system": key[0], "hidden": key[1], "row": s, "bal_acc": per[s],
                             "accuracy": float((P[s] == y).mean()), "pred_pos_rate": float(P[s].mean())})
    point = {(r["system"], r["hidden"]): r["bal_acc"] for r in res_rows}
    con_rows = []
    for name, a, b, role in contrasts:
        if a not in boots or b not in boots:
            continue
        d = boots[a] - boots[b]
        lo, hi = percentile_ci(d)
        con_rows.append({"contrast": name, "role": role, "diff": float(point[a] - point[b]), "ci_lo": lo, "ci_hi": hi,
                         "frac_boot_gt0": float(np.nanmean(d > 0)), "frac_boot_eq0": float(np.nanmean(d == 0)),
                         "n_boot": B})
    return pd.DataFrame(res_rows), pd.DataFrame(con_rows), pd.DataFrame(run_rows)


def verify_checkpoints(runs: pd.DataFrame) -> list:
    """Every final run's checkpoint file must exist and match the sha256 prefix recorded at training time."""
    issues = []
    for r in runs.itertuples():
        p = Path(r.ckpt)
        if not p.exists():
            issues.append(f"missing checkpoint {r.ckpt}")
        elif hashlib.sha256(p.read_bytes()).hexdigest()[:16] != r.sha256:
            issues.append(f"sha256 mismatch for {r.ckpt}")
    return issues


def collect_predictions(runs: pd.DataFrame, records, metas=None):
    """Forward every final checkpoint on `records`. Returns (preds, probs, own_mass):
    preds/probs {(system, hidden): (S, n)} ordered by seed; own_mass {(system, hidden): [per-seed mean own attention]}."""
    from lookup.models.narrative_train import load_checkpoint_narrative, own_attention_mass, predict_proba
    preds, probs, own = {}, {}, {}
    for (system, hidden), g in runs.groupby(["system", "hidden"]):
        P, masses = [], []
        for r in g.sort_values("seed").itertuples():
            model, ck = load_checkpoint_narrative(r.ckpt)
            P.append(predict_proba(model, records, ck["eval_seed"]))
            if system == "attention" and metas is not None:
                masses.append(own_attention_mass(model, records, metas)[0])
        probs[(system, int(hidden))] = np.vstack(P)
        preds[(system, int(hidden))] = (np.vstack(P) > 0.5).astype(float)
        if masses:
            own[(system, int(hidden))] = masses
    return preds, probs, own