"""Narrative stream (G6): GATv2-style attention over a company's candidate news pool, predicting the SIGN of
the day's abnormal return GIVEN a known event. Text and structural encoders are FROZEN (reused from G4/G5);
only the attention scorer + classification head are trained here. Full-batch (one optimizer step per epoch,
gradient accumulated over ALL train events), matching G5's fit() convention -- N~275 train events makes
minibatch SGD unnecessary complexity, and variable pool sizes per event make padded batching unnecessary too.

FORBIDDEN input (pre-registration, enforced by the dataset-assembly script, NOT by this module): candidate
own/nbr pool membership. This module is feature-agnostic; it only ever sees whatever `items` tensor it is
given, so the forbidden-feature discipline lives in the caller that builds `items`, not here."""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class NarrativeAttention(nn.Module):
    """score_i = a^T LeakyReLU(W_q q_c + W_k x_i); softmax over the event's candidates -> attention-weighted
    sum -> MLP -> logit. in_dim = candidate feature dim; q_dim = company query-embedding dim."""

    def __init__(self, in_dim: int, q_dim: int, hidden: int = 16, dropout: float = 0.0):
        super().__init__()
        self.Wq = nn.Linear(q_dim, hidden, bias=False)
        self.Wk = nn.Linear(in_dim, hidden, bias=False)
        self.a = nn.Linear(hidden, 1, bias=False)
        self.leaky = nn.LeakyReLU(0.2)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def attend(self, q: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        """q: (q_dim,)  items: (n, in_dim) -> softmax-normalized weights (n,)."""
        e = self.a(self.leaky(self.Wq(q).unsqueeze(0) + self.Wk(items))).squeeze(-1)
        return F.softmax(e, dim=0)

    def forward(self, q: torch.Tensor, items: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (logit (scalar tensor), attention weights (n,))."""
        w = self.drop(self.attend(q, items))
        ctx = (w.unsqueeze(-1) * items).sum(dim=0)
        return self.head(ctx).squeeze(-1), w


class MeanPoolBaseline(nn.Module):
    """Identical head to NarrativeAttention, but UNIFORM (not learned) weighting -- isolates whether the
    attention MECHANISM specifically adds value, holding everything else (features, head, training) fixed."""

    def __init__(self, in_dim: int, hidden: int = 16, dropout: float = 0.0):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, q, items):
        n = items.shape[0]
        w = torch.full((n,), 1.0 / n, dtype=items.dtype)
        return self.head(items.mean(dim=0)).squeeze(-1), w


class RandomAttentionBaseline(nn.Module):
    """Identical head, but weights are RANDOM (drawn fresh from the ambient torch RNG on every forward call,
    never trained) -- isolates whether the WEIGHTS specifically carry information, vs. attention-shaped
    aggregation being useful for any reason at all. Reproducible given a fixed outer torch.manual_seed."""

    def __init__(self, in_dim: int, hidden: int = 16, dropout: float = 0.0):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, q, items):
        n = items.shape[0]
        with torch.no_grad():
            w = F.softmax(torch.randn(n, dtype=items.dtype), dim=0)
        return self.head((w.unsqueeze(-1) * items).sum(dim=0)).squeeze(-1), w


def majority_class_predict(train_labels: np.ndarray, n: int) -> np.ndarray:
    """Trivial baseline: predict the train-set majority class for every one of `n` items."""
    maj = int(round(float(np.mean(train_labels))))
    return np.full(n, maj)


def pos_weight_from_labels(labels: np.ndarray) -> float:
    """BCEWithLogitsLoss pos_weight = n_negative / n_positive (standard class-weighting convention)."""
    n_pos, n_neg = int((labels == 1).sum()), int((labels == 0).sum())
    return n_neg / n_pos if n_pos > 0 else 1.0


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """0.5*(TPR + TNR). Immune to class skew -- a constant predictor always scores exactly 0.5, regardless
    of how imbalanced y_true is, which is why this (not raw accuracy) is primary given G6's triggered
    balance rule."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    parts = []
    if (y_true == 1).any():
        parts.append(float(y_pred[y_true == 1].mean()))
    if (y_true == 0).any():
        parts.append(float(1 - y_pred[y_true == 0].mean()))
    return float(np.mean(parts)) if parts else float("nan")


def fit_narrative(model_cls, model_kwargs: dict, events: list[dict], dev_events: list[dict], seed: int,
                  cfg: dict, return_model: bool = False):
    """Builds model_cls(**model_kwargs) INTERNALLY, immediately after seeding -- NOT given an already-
    constructed model -- so a fixed seed controls BOTH weight initialization and training, exactly like
    lookup.models.structural.fit. (An earlier version took a live model instance; that made determinism
    depend on the CALLER having seeded before construction too, which a test caught failing in practice.)

    events/dev_events: list of {"q": tensor(q_dim,), "items": tensor(n_i, in_dim), "label": 0 or 1}.
    ONE optimizer step per epoch, loss accumulated (mean) over ALL train events -- full-batch, matching
    G5's fit() convention. Early stopping on DEV balanced accuracy (threshold 0.5 on sigmoid(logit)).
    Returns (best_dev_bal_acc, best_epoch), or (..., model) if return_model=True -- with the model's weights
    restored to the BEST epoch, not the final one (same discipline as lookup.models.structural.fit)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model_cls(**model_kwargs)
    labels = np.array([e["label"] for e in events])
    pw = torch.tensor(pos_weight_from_labels(labels), dtype=torch.float32)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    best, best_ep, bad, best_state = -1.0, 0, 0, None
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        opt.zero_grad()
        losses = [crit(model(e["q"], e["items"])[0], torch.tensor(float(e["label"]))) for e in events]
        torch.stack(losses).mean().backward()
        opt.step()
        if ep % cfg["eval_every"] == 0:
            model.eval()
            with torch.no_grad():
                preds = np.array([float(torch.sigmoid(model(e["q"], e["items"])[0]) > 0.5) for e in dev_events])
            bal = balanced_accuracy(np.array([e["label"] for e in dev_events]), preds)
            if bal > best:
                best, best_ep, bad = bal, ep, 0
                if return_model:
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= cfg["patience"]:
                    break
    if return_model:
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        return best, best_ep, model
    return best, best_ep