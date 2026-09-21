"""G5: structural stream (NNConv) vs no-graph MLP vs the G3a baselines on peer identification.
Trains on TRAIN companies only; early stopping on DEV companies (candidates exclude test companies);
TEST companies are evaluated once. Run: uv run python experiments/g5_structural.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from lookup.common.runlog import RunLogger
from lookup.eval.peers import evaluate, homophily_chance_and_ceiling, paired_diff, peer_split, summarize
from lookup.graph.build import load_store
from lookup.models.structural import fit, to_tensors

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
sc, pc = cfg["struct"], cfg["peers"]
log = RunLogger("g5_structural", {**sc, "train_end": cfg["events"]["train_end"]}, cfg["seed"])

store, prof = load_store(cfg, with_news=False)
groups = prof["industry"].to_numpy()
isins = prof["isin"].tolist()
split = np.array([peer_split(i) for i in isins])
train_idx, dev_idx, test_idx = (np.flatnonzero(split == s) for s in ("train", "dev", "test"))
print(f"companies: train={len(train_idx)} dev={len(dev_idx)} test={len(test_idx)}")

# every input is knowable at the end of the TRAIN window (no dev/test-period prices, no labels)
train_end = pd.Timestamp(cfg["events"]["train_end"])
t_ref = store.dates[int(store.dates.searchsorted(train_end, side="right"))]
snap = store.snapshot(t_ref)
feat = np.concatenate([snap["x_text"], snap["x_price"]], axis=1)
feat = (feat - feat.mean(0)) / (feat.std(0) + 1e-6)
src, dst, attr = [], [], []
for j, name in enumerate(("similar_text", "corr")):
    s, d, w = snap["edges"][name]
    src.append(d)                       # messages flow neighbour -> node
    dst.append(s)
    a = np.zeros((len(s), 3), np.float32)
    a[:, j], a[:, 2] = 1.0, w
    attr.append(a)
edge_index = np.stack([np.concatenate(src), np.concatenate(dst)])
edge_attr = np.concatenate(attr)
x, ei, ea, codes = to_tensors(feat, edge_index, edge_attr, groups)
print(f"snapshot {t_ref.date()}: features={feat.shape} edges={edge_index.shape[1]}")

chance, ceiling = homophily_chance_and_ceiling(groups, 10)
print(f"\nkNN-edge same-industry share (k=10): random-edge chance={chance:.3f}  achievable ceiling={ceiling:.3f}")
for name in ("similar_text", "corr"):
    s, d, _ = snap["edges"][name]
    h = float((groups[s] == groups[d]).mean())
    print(f"  {name}: {h:.3f}")
    log.metric(f"homophily.{name}", h)
log.metric("homophily.chance", chance)
log.metric("homophily.ceiling", ceiling)

ks = tuple(pc["ks"])
cols = [f"{m}@{k}" for k in ks for m in ("hit", "ndcg")] + ["mrr", "rprec"]
dev_mask = split != "test"
per_target, summ, seed_rows = {}, [], []
for system, use_graph, residual in (("mlp", False, False), ("nnconv", True, False), ("nnconv_res", True, True)):
    dfs = []
    for sd in sc["seeds"]:
        Z, dev_score, ep = fit(x, ei, ea, codes, train_idx, dev_idx, groups, dev_mask, use_graph, sd, sc, residual)
        df = evaluate(Z @ Z.T, groups, seeds=(0,), ks=ks)
        df["peer_split"] = split[df["idx"].to_numpy()]
        df["industry"] = groups[df["idx"].to_numpy()]
        t = df[df["peer_split"] == "test"]
        test_macro = float(t.groupby("industry")["ndcg@10"].mean().mean())
        seed_rows.append({"system": system, "seed": sd, "epoch": ep, "dev_ndcg10_micro": dev_score, "test_ndcg10_macro": test_macro})
        log.metric(f"{system}.seed{sd}.dev_ndcg10", dev_score, epoch=ep)
        log.metric(f"{system}.seed{sd}.test_ndcg10_macro", test_macro)
        print(f"  {system} seed {sd}: best epoch {ep}, dev nDCG@10 (micro) {dev_score:.3f}, test nDCG@10 (macro) {test_macro:.3f}")
        dfs.append(df)
    avg = pd.concat(dfs).groupby("idx", as_index=False).mean(numeric_only=True)
    avg["isin"] = [isins[i] for i in avg["idx"]]
    avg["industry"] = groups[avg["idx"].to_numpy()]
    avg["peer_split"] = split[avg["idx"].to_numpy()]
    avg["system"] = system
    per_target[system] = avg
    for subset, d in (("all", avg), ("test", avg[avg["peer_split"] == "test"])):
        sm = summarize(d, cols, pc["n_boot"], cfg["seed"])
        sm["system"], sm["subset"], sm["n_targets"] = system, subset, len(d)
        summ.append(sm)
        for _, r in sm.iterrows():
            log.metric(f"{system}.{subset}.{r['metric']}.macro", r["macro"], lo=r["macro_lo"], hi=r["macro_hi"], n=len(d))
summ = pd.concat(summ, ignore_index=True)
seeds_df = pd.DataFrame(seed_rows)
print("\nSeed spread of test macro nDCG@10:")
print(seeds_df.groupby("system")["test_ndcg10_macro"].agg(["mean", "std", "min", "max"]).round(3).to_string())

g3a = pd.read_csv("results/tables/g3a_summary.csv")
g3a_pt = pd.read_csv("results/tables/g3a_per_target.csv")
n_test = int(len(per_target["mlp"].query("peer_split == 'test'")))
n_g3a = int(g3a[(g3a["subset"] == "test")]["n_targets"].iloc[0])
if n_test != n_g3a:
    print(f"WARNING: test target counts differ (G5 {n_test} vs G3a {n_g3a}); comparison is not like-for-like")
allsum = pd.concat([g3a, summ], ignore_index=True)
t = allsum[(allsum["subset"] == "test") & allsum["metric"].isin(["hit@10", "ndcg@10", "mrr", "rprec"])]
t = t.assign(v=t.apply(lambda r: f"{r['macro']:.3f} [{r['macro_lo']:.3f}, {r['macro_hi']:.3f}]", axis=1))
print(f"\nTEST-company targets (n={n_test}), macro over industries, 95% bootstrap CI")
print(t.pivot(index="system", columns="metric", values="v").to_string())

base = {s: g3a_pt[(g3a_pt["system"] == s) & (g3a_pt["peer_split"] == "test")] for s in g3a_pt["system"].unique()}
mine = {s: d[d["peer_split"] == "test"] for s, d in per_target.items()}
pairs = [("nnconv_res", "mlp", "primary", mine["nnconv_res"], mine["mlp"]),
         ("nnconv_res", "bm25", "primary", mine["nnconv_res"], base["bm25"]),
         ("nnconv", "mlp", "secondary", mine["nnconv"], mine["mlp"]),
         ("nnconv_res", "nnconv", "secondary", mine["nnconv_res"], mine["nnconv"]),
         ("mlp", "bm25", "secondary", mine["mlp"], base["bm25"])]
prow = []
print("\nPaired macro differences on the same TEST targets (A - B), 95% bootstrap CI over industries")
for a_name, b_name, kind, A, B in pairs:
    for m in ("ndcg@10", "hit@10", "mrr"):
        mean, lo, hi = paired_diff(A, B, m, pc["n_boot"], cfg["seed"])
        prow.append({"A": a_name, "B": b_name, "kind": kind, "metric": m, "diff": mean, "lo": lo, "hi": hi})
        log.metric(f"paired.{a_name}-{b_name}.{m}", mean, lo=lo, hi=hi)
        print(f"  [{kind:9s}] {a_name} - {b_name}  {m:8s} {mean:+.3f} [{lo:+.3f}, {hi:+.3f}]")

pd.DataFrame(prow).to_csv("results/tables/g5_paired.csv", index=False)
seeds_df.to_csv("results/tables/g5_seeds.csv", index=False)
summ.to_csv("results/tables/g5_summary.csv", index=False)
pd.concat(per_target.values(), ignore_index=True).to_csv("results/tables/g5_per_target.csv", index=False)

nd = allsum[(allsum["subset"] == "test") & (allsum["metric"] == "ndcg@10")].sort_values("macro")
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.barh(nd["system"], nd["macro"], xerr=[nd["macro"] - nd["macro_lo"], nd["macro_hi"] - nd["macro"]], capsize=3)
ax.set_xlim(0, 1)
ax.set_title(f"Peer-ID nDCG@10, test-company targets (n={n_test}), 95% CI")
plt.tight_layout()
plt.savefig("results/figures/g5_peer_id.png", dpi=200)