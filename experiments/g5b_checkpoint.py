"""G6 prerequisite: re-fit G5's nnconv_res encoder ONE more time, seed 0, IDENTICAL data/hyperparameters to
the already-reported G5 run, and persist the checkpoint at its best-dev-epoch weights (not the final epoch)
so G6 can forward-pass it on arbitrary snapshot dates. Seed 0 is used because it is the first seed in the
pre-registered seed list -- chosen now, before any G6 result exists, to avoid any appearance of picking a
favorable seed after the fact.

Verifies the re-fit reproduces the ORIGINAL g5_structural.py run's own logged result (read directly from
results/logs/g5_structural/*.jsonl -- the full-precision value g5_structural.py itself computed and logged,
NOT a hand-transcribed constant reconstructed from a rounded console printout, which is a real mistake that
happened once already: the console only ever showed "0.508" via .3f formatting, hiding that the true value
was 0.5079146382). Refuses to run at all if that log can't be found unambiguously, and refuses to save
silently on a genuine mismatch. Run: uv run python experiments/g5b_checkpoint.py"""
import glob
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from lookup.common.runlog import RunLogger
from lookup.eval.peers import evaluate, peer_split
from lookup.graph.build import load_store
from lookup.models.structural import fit, to_tensors

SYSTEM, SEED = "nnconv_res", 0
TOL = 1e-6  # full-batch CPU training with a fixed seed should be exactly reproducible, not approximately


def load_original_g5_metric(system: str, seed: int, glob_pattern: str = "results/logs/g5_structural/*.jsonl"):
    """Reads the EXACT full-precision value g5_structural.py logged for {system}.seed{seed}.dev_ndcg10,
    directly from its own run log -- never a value typed in by hand. Refuses to guess if zero or multiple
    DIFFERENT values are found (e.g. from re-running g5_structural.py more than once)."""
    name = f"{system}.seed{seed}.dev_ndcg10"
    found = []
    for fp in glob.glob(glob_pattern):
        with open(fp, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("type") == "metric" and rec.get("name") == name:
                    found.append((fp, rec["value"], rec.get("epoch")))
    if not found:
        raise SystemExit(f"No logged metric '{name}' found under {glob_pattern}. Cannot verify reproduction "
                         f"without the original G5 run's log -- do not fabricate an expected value.")
    values = {round(v, 12) for _, v, _ in found}
    epochs = {e for _, _, e in found}
    if len(values) > 1 or len(epochs) > 1:
        raise SystemExit(f"Multiple DIFFERENT logged values found for '{name}': {found}. "
                         f"Ambiguous -- resolve by hand which run is authoritative before proceeding.")
    _, value, epoch = found[0]
    return value, epoch


EXPECTED_DEV_NDCG10, EXPECTED_BEST_EPOCH = load_original_g5_metric(SYSTEM, SEED)
print(f"Ground truth loaded from g5_structural's own log: dev_ndcg10={EXPECTED_DEV_NDCG10!r}, "
     f"epoch={EXPECTED_BEST_EPOCH} (this is the full-precision value; the console only ever showed "
     f"a 3dp-rounded version of it)")

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
sc, pc = cfg["struct"], cfg["peers"]
log = RunLogger("g5b_checkpoint", {**sc, "train_end": cfg["events"]["train_end"], "seed_used": SEED}, cfg["seed"])

# ---- IDENTICAL setup to experiments/g5_structural.py -- do not let this drift from that file ----
store, prof = load_store(cfg, with_news=False)
groups = prof["industry"].to_numpy()
isins = prof["isin"].tolist()
split = np.array([peer_split(i) for i in isins])
train_idx, dev_idx, test_idx = (np.flatnonzero(split == s) for s in ("train", "dev", "test"))

train_end = pd.Timestamp(cfg["events"]["train_end"])
t_ref = store.dates[int(store.dates.searchsorted(train_end, side="right"))]
snap = store.snapshot(t_ref)

feat = np.concatenate([snap["x_text"], snap["x_price"]], axis=1)
feat = (feat - feat.mean(0)) / (feat.std(0) + 1e-6)

src, dst, attr = [], [], []
for j, name in enumerate(("similar_text", "corr")):
    s, d, w = snap["edges"][name]
    src.append(d)
    dst.append(s)
    a = np.zeros((len(s), 3), np.float32)
    a[:, j], a[:, 2] = 1.0, w
    attr.append(a)

edge_index = np.stack([np.concatenate(src), np.concatenate(dst)])
edge_attr = np.concatenate(attr)

x, ei, ea, codes = to_tensors(feat, edge_index, edge_attr, groups)
dev_mask = split != "test"

print(
    f"snapshot {t_ref.date()}: features={feat.shape} edges={edge_index.shape[1]}  "
    f"companies: train={len(train_idx)} dev={len(dev_idx)} test={len(test_idx)}"
)

# ---- re-fit nnconv_res, seed 0, checkpointed ----
Z, dev_score, ep, model = fit(
    x, ei, ea, codes, train_idx, dev_idx, groups, dev_mask, True, SEED, sc,
    residual=True, return_model=True
)

df = evaluate(Z @ Z.T, groups, seeds=(0,), ks=(10,))
df["peer_split"] = split[df["idx"].to_numpy()]
df["industry"] = groups[df["idx"].to_numpy()]

t = df[df["peer_split"] == "test"]
test_macro = float(t.groupby("industry")["ndcg@10"].mean().mean())

print(f"\nre-fit result: best epoch {ep}, dev nDCG@10 (micro) {dev_score!r}, test nDCG@10 (macro) {test_macro:.6f}")
log.metric("dev_ndcg10_micro", dev_score, epoch=ep)
log.metric("test_ndcg10_macro", test_macro)

ep_match = ep == EXPECTED_BEST_EPOCH
dev_match = abs(dev_score - EXPECTED_DEV_NDCG10) < TOL

print("\nreproduction check vs the ORIGINAL g5_structural.py run's own logged result:")
print(f"  best_epoch:    got {ep}    expected {EXPECTED_BEST_EPOCH}    {'MATCH' if ep_match else 'MISMATCH'}")
print(f"  dev_ndcg10:    got {dev_score!r}    expected {EXPECTED_DEV_NDCG10!r}    "
     f"{'MATCH' if dev_match else 'MISMATCH'}")
log.metric("reproduction_match", float(ep_match and dev_match))

if not (ep_match and dev_match):
    raise SystemExit(
        "REPRODUCTION MISMATCH: this re-fit does NOT match g5_structural.py's own logged seed-0 result. "
        "Something has drifted (data, config, or code) since that run. NOT saving a checkpoint -- "
        "investigate before proceeding to G6."
    )

print("\nReproduction verified against the original run's own log. Saving checkpoint.")
arch = dict(
    in_dim=x.shape[1],
    hidden=sc["hidden"],
    out_dim=sc["out_dim"],
    edge_dim=ea.shape[1],
    use_graph=True,
    dropout=sc["dropout"],
    residual=True,
)
out_dir = Path("results/checkpoints")
out_dir.mkdir(parents=True, exist_ok=True)
ckpt_path = out_dir / "g5_nnconv_res_seed0.pt"

torch.save(
    {
        "state_dict": model.state_dict(),
        "arch": arch,
        "best_epoch": ep,
        "best_dev_ndcg10": dev_score,
        "test_ndcg10_macro": test_macro,
        "seed": SEED,
        "cfg": sc,
        "snapshot_date": str(t_ref.date()),
    },
    ckpt_path,
)

sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()[:16]
size_kb = ckpt_path.stat().st_size / 1024
print(f"Wrote {ckpt_path} ({size_kb:.1f} KB, sha256 {sha})")
log.log("checkpoint", path=str(ckpt_path), sha256=sha, size_kb=size_kb)

print(
    "\nNOTE: this file is under checkpoints/ (gitignored) -- it is not committed, since it is exactly "
    "reproducible by re-running this script (seed fixed, full-batch, CPU-deterministic)."
)