"""G6 training orchestration helpers (used by experiments/g6_train.py and the later one-shot test script).

Design rule: everything that decides WHAT is trained or HOW results are judged (config lock check, convergence
rule, summaries) is plain numpy/pandas and unit-tested without torch; the torch glue is thin and reuses the
already-tested lookup.models.narrative classes and fit_narrative. Nothing here ever receives test records:
run_one() takes only train and dev."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

SYSTEMS = ("attention", "mean_pool", "random_attention")
REQUIRED_KEYS = ("seeds", "hidden", "sensitivity_hidden", "dropout", "lr", "wd", "epochs", "eval_every",
                 "patience", "n_boot")
EVAL_SEED_BASE = 1000          # random-attention draws its weights at evaluation time; seed = 1000 + training seed


# ---------------- pure logic (tested without torch) ----------------
def lock_problems(protocol_text: str, cfg: dict) -> list:
    """Empty list = the G6 training configuration is locked (PROTOCOL section + complete g6_train block)."""
    issues = []
    if "## G6 training configuration" not in protocol_text:
        issues.append("PROTOCOL.md has no '## G6 training configuration' section")
    tc = cfg.get("g6_train")
    if not isinstance(tc, dict):
        issues.append("configs/base.yaml has no g6_train block")
    else:
        missing = [k for k in REQUIRED_KEYS if k not in tc]
        if missing:
            issues.append(f"g6_train is missing keys: {missing}")
    return issues


def last_eval_epoch(epochs: int, eval_every: int) -> int:
    """The last epoch at which fit_narrative evaluates dev (and so the latest possible 'best epoch')."""
    return (epochs // eval_every) * eval_every


def convergence_triggered(runs: pd.DataFrame) -> pd.DataFrame:
    """Pre-registered convergence rule: any run whose best epoch is the last evaluated epoch did not converge
    within the budget. Returns those runs (empty frame = rule not triggered). Applies to ALL runs, every system
    and width, exactly as pre-registered."""
    return runs[runs["hit_budget"].astype(bool)]


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Per (epoch budget, system, width) over seeds. Dev scores are selected-on-dev, hence optimistic."""
    g = runs.groupby(["epochs_budget", "system", "hidden"])
    return g.agg(n=("seed", "size"), dev_bal_mean=("dev_bal_acc", "mean"), dev_bal_min=("dev_bal_acc", "min"),
                 dev_bal_max=("dev_bal_acc", "max"), best_epoch_mean=("best_epoch", "mean"),
                 n_hit_budget=("hit_budget", "sum"), dev_pred_pos_rate_mean=("dev_pred_pos_rate", "mean"),
                 dev_own_attention_mass_mean=("dev_own_attention_mass", "mean"),
                 dev_own_item_share_mean=("dev_own_item_share", "mean")).reset_index()


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------- torch glue ----------------
def _classes():
    from lookup.models.narrative import MeanPoolBaseline, NarrativeAttention, RandomAttentionBaseline
    return {"attention": NarrativeAttention, "mean_pool": MeanPoolBaseline, "random_attention": RandomAttentionBaseline}


def build_system(system: str, hidden: int, in_dim: int, q_dim: int, dropout: float):
    """-> (model_cls, kwargs) exactly as fit_narrative expects."""
    if system not in SYSTEMS:
        raise ValueError(f"unknown system {system!r}")
    kwargs = dict(in_dim=in_dim, hidden=hidden, dropout=dropout)
    if system == "attention":
        kwargs["q_dim"] = q_dim
    return _classes()[system], kwargs


def predict_proba(model, events, eval_seed=None) -> np.ndarray:
    """P(positive) per event, in order. eval_seed fixes the RNG so random-attention is reproducible."""
    import torch
    model.eval()
    if eval_seed is not None:
        torch.manual_seed(eval_seed)
    with torch.no_grad():
        return np.array([float(torch.sigmoid(model(e["q"], e["items"])[0])) for e in events])


def dev_balanced(model, events, eval_seed=None):
    """(balanced accuracy at threshold 0.5, share predicted positive)."""
    from lookup.models.narrative import balanced_accuracy
    pred = (predict_proba(model, events, eval_seed) > 0.5).astype(float)
    y = np.array([e["label"] for e in events])
    return balanced_accuracy(y, pred), float(pred.mean())


def save_checkpoint(path, model, system, kwargs, seed, best_epoch, best_dev, epochs_budget, eval_seed, cfg_fit):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "system": system, "kwargs": kwargs, "seed": seed,
                "best_epoch": best_epoch, "best_dev_bal_acc": best_dev, "epochs_budget": epochs_budget,
                "eval_seed": eval_seed, "cfg_fit": cfg_fit}, path)
    return sha256_file(path)[:16]


def load_checkpoint_narrative(path):
    """-> (model in eval mode, checkpoint dict)."""
    import torch
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = _classes()[ckpt["system"]](**ckpt["kwargs"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def own_attention_mass(model, events, metas):
    """DESCRIPTIVE, EVALUATION-ONLY (reads `kind`, which is never a model input): mean over events of the total
    attention weight placed on 'own' items, and the mean own-share of items (what uniform attention would give)."""
    import torch
    model.eval()
    mass, share = [], []
    with torch.no_grad():
        for e, m in zip(events, metas):
            if e["event_id"] != m["event_id"]:
                raise ValueError(f"events/meta misaligned at {e['event_id']}")
            _, w = model(e["q"], e["items"])
            own = torch.tensor(np.asarray(m["kind"] == "own", dtype=bool))
            mass.append(float(w[own].sum()))
            share.append(float(own.float().mean()))
    return float(np.mean(mass)), float(np.mean(share))


def run_one(system, hidden, seed, train, dev, tc, epochs, ckpt_dir, dev_meta=None):
    """Train ONE (system, width, seed) on TRAIN, early-stop on DEV, save best-dev-epoch weights. No test access."""
    from lookup.models.narrative import fit_narrative
    in_dim, q_dim = train[0]["items"].shape[1], train[0]["q"].shape[0]
    cls, kwargs = build_system(system, hidden, in_dim, q_dim, tc["dropout"])
    cfg_fit = {"lr": tc["lr"], "wd": tc["wd"], "epochs": epochs, "eval_every": tc["eval_every"],
               "patience": tc["patience"]}
    best, best_ep, model = fit_narrative(cls, kwargs, train, dev, seed, cfg_fit, return_model=True)
    eval_seed = EVAL_SEED_BASE + seed
    dev_bal, dev_pos = dev_balanced(model, dev, eval_seed)
    if system != "random_attention" and abs(dev_bal - best) > 1e-9:
        raise RuntimeError(f"{system} h{hidden} s{seed}: returned model's dev balanced accuracy {dev_bal!r} != "
                           f"fit()'s best {best!r} (weights not restored to the best epoch?)")
    path = Path(ckpt_dir) / f"{system}_h{hidden}_s{seed}_e{epochs}.pt"
    sha = save_checkpoint(path, model, system, kwargs, seed, best_ep, best, epochs, eval_seed, cfg_fit)
    reloaded, _ = load_checkpoint_narrative(path)
    b2, _ = dev_balanced(reloaded, dev, eval_seed)
    if abs(b2 - dev_bal) > 1e-12:
        raise RuntimeError(f"{path}: reloaded checkpoint does not reproduce the in-memory dev score")
    own_mass = own_share = float("nan")
    if system == "attention" and dev_meta is not None:
        own_mass, own_share = own_attention_mass(model, dev, dev_meta)
    return {"system": system, "hidden": hidden, "seed": seed, "epochs_budget": epochs, "best_epoch": best_ep,
            "last_eval_epoch": last_eval_epoch(epochs, tc["eval_every"]),
            "hit_budget": best_ep == last_eval_epoch(epochs, tc["eval_every"]),
            "best_dev_bal_acc_fit": best, "dev_bal_acc": dev_bal, "dev_pred_pos_rate": dev_pos,
            "dev_own_attention_mass": own_mass, "dev_own_item_share": own_share,
            "n_train": len(train), "n_dev": len(dev), "sha256": sha, "ckpt": str(path)}
