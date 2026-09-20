"""G3a: peer-identification baselines vs gold (same Yahoo industry). No news needed.
Run: uv run python experiments/g3a_peers.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from lookup.baselines.peers import rrf, s_bm25, s_dense, s_nse, s_random, s_retcorr
from lookup.common.runlog import RunLogger
from lookup.common.seed import set_seed
from lookup.eval.peers import evaluate, peer_split, summarize

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
pc = cfg["peers"]
set_seed(cfg["seed"])
log = RunLogger("g3a_peers", {**pc, "train_end": cfg["events"]["train_end"]}, cfg["seed"])

prof = (pd.read_parquet("data/processed/profiles.parquet")
        .dropna(subset=["industry", "summary"]).reset_index(drop=True))
ar = pd.read_parquet("data/processed/abnormal_returns.parquet", columns=["date", "isin", "ar"])
ar["date"] = pd.to_datetime(ar["date"])
n = len(prof)
groups = prof["industry"].to_numpy()
texts = prof["summary"].tolist()
isins = prof["isin"].tolist()
prof["peer_split"] = [peer_split(i) for i in isins]
log.log("peer_split_counts", **prof["peer_split"].value_counts().to_dict())

S = {
    "random": s_random(n),
    "nse_industry": s_nse(prof["nse_industry"].to_numpy()),
    "bm25": s_bm25(texts),
    "dense": s_dense(texts, pc["dense_model"]),
    "return_corr": s_retcorr(ar, isins, pd.Timestamp(cfg["events"]["train_end"]), pc["corr_min_periods"]),
}
S["hybrid_rrf"] = rrf([S["bm25"], S["dense"], S["return_corr"]])

ks = tuple(pc["ks"])
cols = [f"{m}@{k}" for k in ks for m in ("hit", "ndcg")] + ["mrr", "rprec"]
per_target, summ, strata = [], [], []
for name, M in S.items():
    df = evaluate(M, groups, tuple(pc["seeds"]), ks)
    idx = df["idx"].to_numpy()
    df["isin"] = [isins[i] for i in idx]
    df["industry"] = groups[idx]
    df["peer_split"] = prof["peer_split"].to_numpy()[idx]
    df["stratum"] = pd.cut(df["group_size"], [1, 3, 9, 10_000], labels=["2-3", "4-9", "10+"]).astype(str)
    df["system"] = name
    for subset, d in (("all", df), ("test", df[df["peer_split"] == "test"])):
        sm = summarize(d, cols, pc["n_boot"], cfg["seed"])
        sm["system"], sm["subset"], sm["n_targets"] = name, subset, len(d)
        summ.append(sm)
        for _, r in sm.iterrows():
            log.metric(f"{name}.{subset}.{r['metric']}.macro", r["macro"], lo=r["macro_lo"], hi=r["macro_hi"], n=len(d))
            log.metric(f"{name}.{subset}.{r['metric']}.micro", r["micro"], lo=r["micro_lo"], hi=r["micro_hi"], n=len(d))
    st = df.groupby("stratum")[cols].mean().reset_index()
    st["n_targets"] = df.groupby("stratum").size().reindex(st["stratum"]).to_numpy()
    st["system"] = name
    strata.append(st)
    per_target.append(df)
    log.log("per_target", system=name,
            rows=df[["isin", "industry", "group_size", "peer_split"] + cols].round(6).to_dict("records"))

summ = pd.concat(summ, ignore_index=True)
pd.concat(strata, ignore_index=True).to_csv("results/tables/g3a_strata.csv", index=False)
pd.concat(per_target, ignore_index=True).to_csv("results/tables/g3a_per_target.csv", index=False)
summ.to_csv("results/tables/g3a_summary.csv", index=False)

show = summ[(summ["subset"] == "all") & summ["metric"].isin(["hit@10", "ndcg@10", "mrr", "rprec"])]
tbl = show.assign(v=show.apply(lambda r: f"{r['macro']:.3f} [{r['macro_lo']:.3f}, {r['macro_hi']:.3f}]", axis=1))
print(tbl.pivot(index="system", columns="metric", values="v").to_string())
print("\nBy group-size stratum (nDCG@10, company-weighted):")
print(pd.concat(strata).pivot(index="system", columns="stratum", values="ndcg@10").round(3).to_string())

nd = summ[(summ["subset"] == "all") & (summ["metric"] == "ndcg@10")].sort_values("macro")
order = nd["system"].tolist()
fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, m in zip(axs, ("ndcg@10", "hit@10")):
    d = summ[(summ["subset"] == "all") & (summ["metric"] == m)].set_index("system").loc[order]
    ax.barh(order, d["macro"], xerr=[d["macro"] - d["macro_lo"], d["macro_hi"] - d["macro"]], capsize=3)
    ax.set_xlim(0, 1)
    ax.set_title(f"{m} (macro over industries, 95% CI)")
plt.tight_layout()
plt.savefig("results/figures/g3a_peer_baselines.png", dpi=200)