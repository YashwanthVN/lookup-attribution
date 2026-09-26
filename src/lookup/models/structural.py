"""Structural stream: NNConv (edge-conditioned) encoder trained with a supervised-contrastive loss on TRAIN
companies only. Also a no-graph MLP with the same objective to isolate the graph's contribution."""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import NNConv

from lookup.eval.peers import evaluate


class StructEncoder(nn.Module):
    def __init__(self, in_dim, hidden=32, out_dim=32, edge_dim=3, use_graph=True, dropout=0.2, residual=False):
        super().__init__()
        self.use_graph = use_graph
        self.residual = residual and use_graph
        self.inp = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
        if use_graph:
            self.c1 = NNConv(hidden, hidden, nn.Sequential(
                nn.Linear(edge_dim, 16), nn.ReLU(), nn.Linear(16, hidden * hidden)), aggr="mean")
            self.c2 = NNConv(hidden, out_dim, nn.Sequential(
                nn.Linear(edge_dim, 16), nn.ReLU(), nn.Linear(16, hidden * out_dim)), aggr="mean")
            self.drop = nn.Dropout(dropout)
            if self.residual:
                self.proj = nn.Linear(hidden, out_dim)
        else:
            self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))

    def forward(self, x, edge_index, edge_attr):
        h = self.inp(x)
        if self.use_graph:
            h1 = self.drop(F.relu(self.c1(h, edge_index, edge_attr)))
            if self.residual:      # skip connections: messages refine, rather than replace, the node's own features
                h1 = h1 + h
                h = self.proj(h1) + self.c2(h1, edge_index, edge_attr)
            else:
                h = self.c2(h1, edge_index, edge_attr)
        else:
            h = self.out(h)
        return F.normalize(h, dim=-1)


def supcon_loss(Z, codes, train_idx, tau: float = 0.1):
    """Supervised contrastive loss over TRAIN companies only (labels of other companies are never touched)."""
    z, g = Z[train_idx], codes[train_idx]
    sim = (z @ z.T) / tau
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)
    pos = (g[:, None] == g[None, :]) & ~eye
    has = pos.any(dim=1)
    if not bool(has.any()):
        return sim.sum() * 0.0
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    per = -(logp * pos.float()).sum(dim=1) / pos.sum(dim=1).clamp(min=1)
    return per[has].mean()


def to_tensors(feat, edge_index, edge_attr, groups):
    codes = pd.factorize(groups)[0]
    return (torch.tensor(feat, dtype=torch.float32), torch.tensor(edge_index, dtype=torch.long),
            torch.tensor(edge_attr, dtype=torch.float32), torch.tensor(codes, dtype=torch.long))


def fit(x, edge_index, edge_attr, codes, train_idx, dev_idx, groups_np, dev_cand_mask, use_graph, seed, cfg,
        residual=False, return_model=False):
    """Full-batch training. Early stopping on DEV micro nDCG@10 with candidates restricted to dev_cand_mask
    (test companies excluded, so test labels never influence model selection). Returns (Z, dev_score, epoch),
    or (Z, dev_score, epoch, model) if return_model=True.

    IMPORTANT: training continues `patience` more evaluations PAST the best epoch before stopping, so the
    live end-of-loop model does NOT match best_Z. When return_model=True, the returned model's weights are
    explicitly restored to the BEST-DEV-EPOCH state (a clone taken exactly when best_Z was captured), so
    model(x, edge_index, edge_attr) reproduces best_Z exactly. This is what lets a later goal checkpoint the
    exact model that produced an already-reported result, rather than a later, overfit one.
    When return_model=False, no state-cloning happens at all -- behavior is unchanged from before this flag
    existed, so every prior caller and test is unaffected."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = StructEncoder(x.shape[1], cfg["hidden"], cfg["out_dim"], edge_attr.shape[1], use_graph, cfg["dropout"], residual)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    tr = torch.as_tensor(np.asarray(train_idx), dtype=torch.long)
    best, best_Z, best_ep, bad, best_state = -1.0, None, 0, 0, None
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        opt.zero_grad()
        loss = supcon_loss(model(x, edge_index, edge_attr), codes, tr, cfg["tau"])
        loss.backward()
        opt.step()
        if ep % cfg["eval_every"] == 0:
            model.eval()
            with torch.no_grad():
                Z = model(x, edge_index, edge_attr).numpy()
            df = evaluate(Z @ Z.T, groups_np, seeds=(0,), ks=(10,), targets=dev_idx, cand_mask=dev_cand_mask)
            m = float(df["ndcg@10"].mean()) if len(df) else -1.0
            if m > best:
                best, best_Z, best_ep, bad = m, Z, ep, 0
                if return_model:
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= cfg["patience"]:
                    break
    if best_Z is None:
        model.eval()
        with torch.no_grad():
            best_Z = model(x, edge_index, edge_attr).numpy()
        best_ep = cfg["epochs"]
        if return_model:
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if return_model:
        model.load_state_dict(best_state)
        model.eval()
        return best_Z, best, best_ep, model
    return best_Z, best, best_ep


def load_checkpoint(path):
    """Loads a checkpoint written by a caller as torch.save({"state_dict": model.state_dict(),
    "arch": {...}, ...}, path) -- arch must contain in_dim/hidden/out_dim/edge_dim/use_graph/dropout/residual,
    exactly the constructor args StructEncoder needs. Returns (model, ckpt) with model in eval mode."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    a = ckpt["arch"]
    model = StructEncoder(a["in_dim"], a["hidden"], a["out_dim"], a["edge_dim"], a["use_graph"], a["dropout"], a["residual"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt