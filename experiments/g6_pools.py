"""G6 prerequisite: candidate pools + sign labels for ALL splits (train/dev/test), using the FROZEN W*=h72
window from G3b (read from config, cross-checked against g3b_events.parquet -- never re-derived from train
counts). Reports the eligible-event count and class balance BEFORE any model code, per the G6 pre-registration.

Safety gates (nothing is written if any fails):
  1. the dev/test pools built here must reproduce the frozen G3b pools (g3b_pool/g3b_events.parquet) EXACTLY;
  2. events.csv and abnormal_returns.parquet must agree on every event's ar (labels come from the latter);
  3. no event may have a missing, NaN, or exactly-zero abnormal return.

Outputs (g3b_* files are NOT touched):
  data/processed/g6_events.parquet   one row per eligible event: ids, split, n_own, n_nbr, ar, z, label
  data/processed/g6_pool.parquet     candidate rows. NOTE: carries `kind` (own/nbr) for later EVALUATION only;
                                     `kind` is a FORBIDDEN model input (pre-registration) -- the training-data
                                     builder must drop it.
Run: uv run python experiments/g6_pools.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from lookup.common.runlog import RunLogger
from lookup.data.manifest import update_manifest
from lookup.graph.build import load_store
from lookup.graph.pools import (LinkIndex, attach_sign_labels, build_pools, class_balance, compare_to_g3b,
                                excluded_days, url_overlap)

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
gc = cfg["g6"]
SPLITS = ("train", "dev", "test")
log = RunLogger("g6_pools", gc, cfg["seed"])
store, prof = load_store(cfg, with_news=False)

L = pd.read_parquet("data/processed/news_linked.parquet",
                    columns=["url", "isin", "title", "domain", "tone", "date", "keep", "restricted"])
index = LinkIndex(L[L["keep"] & ~L["restricted"]])

ev_all = pd.read_csv("data/processed/events.csv", parse_dates=["date"])
gaps = pd.read_csv("data/interim/news_gap_days.csv", parse_dates=["date"])
excl = excluded_days(ev_all, gaps, gc["cluster_thresh"])
ev = ev_all[~ev_all["date"].isin(excl) & ev_all["split"].isin(SPLITS) & ev_all["isin"].isin(store.idx)].copy()
ev = ev.reset_index(drop=True)
print(f"events.csv: {len(ev_all)} events; {len(ev)} remain after cluster-day/gap-day/universe exclusion")

ar_df = pd.read_parquet("data/processed/abnormal_returns.parquet")
ev = attach_sign_labels(ev, ar_df)
ev["event_id"] = ev["isin"] + "|" + ev["date"].dt.strftime("%Y-%m-%d")

events6, pool6 = build_pools(store, index, ev, gc["window"], gc["min_own"])
events6 = events6.merge(ev[["event_id", "ar", "z", "label"]] if "z" in ev.columns else ev[["event_id", "ar", "label"]],
                        on="event_id", how="left", validate="one_to_one")
assert events6["label"].notna().all()

# ---- gate 1: reproduce the frozen G3b dev/test pools exactly ----
g3b_ok = None
try:
    ev3 = pd.read_parquet("data/processed/g3b_events.parquet")
    pool3 = pd.read_parquet("data/processed/g3b_pool.parquet")
except FileNotFoundError:
    ev3 = pool3 = None
if ev3 is not None:
    wins = set(ev3["window"])
    if wins != {gc["window"]}:
        raise SystemExit(f"config g6.window={gc['window']!r} but G3b's frozen window is {wins}. The window must "
                         f"stay frozen at G3b's pre-registered choice; do NOT change it here.")
    issues = compare_to_g3b(events6, pool6, ev3, pool3)
    if issues:
        raise SystemExit("G6 pools do NOT reproduce the frozen G3b dev/test pools -- NOTHING WRITTEN:\n  "
                         + "\n  ".join(issues) + "\nSomething differs between this build and g3b_pool.py "
                         "(data, config, or code drift); resolve before any G6 training.")
    g3b_ok = True
    print(f"GATE PASSED: dev/test pools reproduce the frozen G3b pools exactly "
          f"(dev events {int((events6['split'] == 'dev').sum())}, test events {int((events6['split'] == 'test').sum())}).")
else:
    print("WARNING: g3b_events/g3b_pool.parquet not found -- could NOT verify reproduction of the G3b pools.")
log.log("g3b_reproduction", verified=bool(g3b_ok))

# ---- report: eligibility, class balance, pool structure ----
ev["eligible"] = ev["event_id"].isin(set(events6["event_id"]))
cb_el = class_balance(events6, gc["balance_tol_pts"]).set_index("split")
rows = []
for sp in SPLITS:
    c, e = ev[ev["split"] == sp], events6[events6["split"] == sp]
    p = pool6[pool6["split"] == sp]
    tot = e["n_own"] + e["n_nbr"]
    top5 = e["isin"].value_counts(normalize=True).head(5).sum() if len(e) else float("nan")
    row = {"split": sp, "considered": len(c), "eligible": len(e), "eligible_frac": len(e) / max(len(c), 1),
           "pos_rate_considered": float(c["label"].mean()) if len(c) else float("nan"),
           "pos_rate_eligible": float(cb_el.loc[sp, "pos_rate"]) if sp in cb_el.index else float("nan"),
           "ci_lo": float(cb_el.loc[sp, "ci_lo"]) if sp in cb_el.index else float("nan"),
           "ci_hi": float(cb_el.loc[sp, "ci_hi"]) if sp in cb_el.index else float("nan"),
           "dev_pts": float(cb_el.loc[sp, "dev_pts"]) if sp in cb_el.index else float("nan"),
           "exceeds_10pt": bool(cb_el.loc[sp, "exceeds_10pt"]) if sp in cb_el.index else False,
           "exceeds_5pt": bool(cb_el.loc[sp, "exceeds_5pt"]) if sp in cb_el.index else False,
           "majority_class_acc": float(cb_el.loc[sp, "majority_class_acc"]) if sp in cb_el.index else float("nan"),
           "median_n_own": float(e["n_own"].median()) if len(e) else float("nan"),
           "median_n_nbr": float(e["n_nbr"].median()) if len(e) else float("nan"),
           "p90_pool": float(np.percentile(tot, 90)) if len(e) else float("nan"),
           "max_pool": int(tot.max()) if len(e) else 0,
           "frac_no_nbr": float((e["n_nbr"] == 0).mean()) if len(e) else float("nan"),
           "n_companies": int(e["isin"].nunique()), "top5_company_share": float(top5),
           "pool_rows": len(p), "unique_urls": int(p["url"].nunique()),
           "url_overlap_with_train": (url_overlap(pool6, "train", sp) if sp != "train" else float("nan"))}
    rows.append(row)
    for k, v in row.items():
        if k != "split" and isinstance(v, (int, float, bool, np.floating, np.integer)) and not pd.isna(v):
            log.metric(f"{sp}.{k}", float(v))
summ = pd.DataFrame(rows)
pd.set_option("display.width", 220)
print("\n=== Eligible events and class balance (label = sign of abnormal return; eligible = own>=%d in %s) ==="
      % (gc["min_own"], gc["window"]))
print(summ[["split", "considered", "eligible", "eligible_frac", "pos_rate_considered", "pos_rate_eligible",
            "ci_lo", "ci_hi", "dev_pts", "majority_class_acc"]].round(3).to_string(index=False))
print("\n=== Pool structure ===")
print(summ[["split", "median_n_own", "median_n_nbr", "p90_pool", "max_pool", "frac_no_nbr", "n_companies",
            "top5_company_share", "pool_rows", "unique_urls", "url_overlap_with_train"]].round(3).to_string(index=False))

tr = summ.set_index("split").loc["train"]
n_tr = int(tr["eligible"])
print("\n=== PRE-REGISTERED DECISIONS ===")
if n_tr < gc["decision_min_train_events"]:
    print(f"[SIZE RULE TRIGGERED] train-eligible {n_tr} < {gc['decision_min_train_events']}: log as a Known "
          f"Limitation and use an even smaller attention head. Do NOT loosen eligibility.")
else:
    print(f"[size rule] train-eligible {n_tr} >= {gc['decision_min_train_events']}: no limitation triggered.")
log.log("size_rule", triggered=n_tr < gc["decision_min_train_events"], eligible=n_tr)
if tr["exceeds_10pt"]:
    print(f"[BALANCE RULE TRIGGERED] train positive rate {tr['pos_rate_eligible']:.3f} is {tr['dev_pts']:.1f} pts "
          f"from 50/50 (> 10): use class-weighted BCE and BALANCED accuracy as the primary metric.")
elif tr["exceeds_5pt"]:
    print(f"[BALANCE RULE AMBIGUOUS] train positive rate {tr['pos_rate_eligible']:.3f} ({tr['dev_pts']:.1f} pts from "
          f"50/50). PROTOCOL says '10%': as 10 percentage points -> NOT triggered; as 10% relative (5 pts) -> "
          f"TRIGGERED. Decide which reading applies and log it BEFORE training.")
else:
    print(f"[balance rule] train positive rate {tr['pos_rate_eligible']:.3f} ({tr['dev_pts']:.1f} pts from 50/50): "
          f"within tolerance under either reading; plain accuracy is primary.")
others = summ[(summ["split"] != "train") & summ["exceeds_10pt"]]["split"].tolist()
if others:
    print(f"NOTE: {others} deviate > 10 pts from 50/50 even though train may not; majority-class accuracy there is "
          f"the floor any model must beat.")
sel = ev.groupby("label")["eligible"].mean()
print(f"\nselection check (share of considered events that are ELIGIBLE, by label): "
      f"negative={sel.get(0, float('nan')):.3f}  positive={sel.get(1, float('nan')):.3f}  "
      f"(a large gap means news coverage itself is correlated with the direction of the move)")
log.metric("eligible_frac_negative", float(sel.get(0, float("nan"))))
log.metric("eligible_frac_positive", float(sel.get(1, float("nan"))))
lk = summ.set_index("split")["url_overlap_with_train"]
print(f"headline overlap with the train pools (leak check): dev={lk['dev']:.3f}  test={lk['test']:.3f}")

# ---- write ----
events6.to_parquet("data/processed/g6_events.parquet", index=False)
pool6.to_parquet("data/processed/g6_pool.parquet", index=False)
summ.to_csv("results/tables/g6_pool_summary.csv", index=False)
q = events6.assign(quarter=events6["date"].dt.to_period("Q").astype(str)).groupby(["quarter", "split"]).size() \
    .unstack(fill_value=0).reset_index()
q.to_csv("results/tables/g6_events_by_quarter.csv", index=False)
today = pd.Timestamp.today().date().isoformat()
update_manifest("data/manifest.json", {
    "data/processed/g6_events.parquet": {"source": f"derived: G6 eligible events + sign labels, FROZEN window {gc['window']}", "retrieved": today},
    "data/processed/g6_pool.parquet": {"source": f"derived: G6 candidate pools (own+nbr), FROZEN window {gc['window']}", "retrieved": today}})

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
qq = q.set_index("quarter")
qq[[c for c in SPLITS if c in qq.columns]].plot.bar(stacked=True, ax=ax[0])
ax[0].set_title("Eligible events per quarter")
s = summ.set_index("split")
ax[1].errorbar(range(3), s["pos_rate_eligible"], yerr=[s["pos_rate_eligible"] - s["ci_lo"], s["ci_hi"] - s["pos_rate_eligible"]],
               fmt="o", capsize=4)
ax[1].axhline(0.5, c="gray", ls="--")
ax[1].axhspan(0.4, 0.6, color="gray", alpha=0.12)
ax[1].set_xticks(range(3))
ax[1].set_xticklabels(list(s.index))
ax[1].set_ylim(0.2, 0.8)
ax[1].set_title("Positive-return rate, eligible events (95% Wilson CI; band = +/-10 pts)")
plt.tight_layout()
plt.savefig("results/figures/g6_pools.png", dpi=200)
print("\nWrote g6_events.parquet, g6_pool.parquet, results/tables/g6_pool_summary.csv, g6_events_by_quarter.csv, "
      "results/figures/g6_pools.png")