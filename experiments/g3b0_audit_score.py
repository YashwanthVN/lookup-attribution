"""G3b-0: score the blind audit. Label 1 = headline is about THIS Indian listed company;
0 = not (foreign parent, namesake, roundup, unrelated); ? = cannot tell from the title.
Run after labeling: uv run python experiments/g3b0_audit_score.py"""
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import cohen_kappa_score

from lookup.common.runlog import RunLogger


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((c - h) / d), float((c + h) / d)


cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
log = RunLogger("g3b0_audit_score", {}, cfg["seed"])
lab = pd.read_csv("data/interim/audit_sheet_labeled.csv", encoding="utf-8-sig", dtype=str).fillna("")
key = pd.read_csv("data/interim/audit_key.csv")
lab["link_id"] = lab["link_id"].astype(int)
lab["label"] = lab["label"].str.strip()
lab["label2"] = lab["label2"].str.strip()
unclear = int((lab["label"] == "?").sum())
m = lab.merge(key, on="link_id")
m = m[m["label"].isin(["0", "1"])].copy()
m["y"] = m["label"].astype(int)

rows = []


def add(name, d):
    k, n = int(d["y"].sum()), len(d)
    lo, hi = wilson(k, n)
    rows.append({"stratum": name, "n": n, "precision": k / n if n else np.nan, "lo": lo, "hi": hi})


for amb in (False, True):
    add(f"raw, ambiguous={amb}", m[m["ambiguous"] == amb])
    add(f"kept, ambiguous={amb}", m[(m["ambiguous"] == amb) & m["keep"]])
add("kept, all (equal-weight strata)", m[m["keep"]])
add("dropped by filter", m[~m["keep"]])
res = pd.DataFrame(rows)

pop = pd.read_parquet("data/processed/news_linked.parquet", columns=["ambiguous", "keep"])
p = res.set_index("stratum")["precision"]
w_raw = pop["ambiguous"].mean()
w_kept = pop.loc[pop["keep"], "ambiguous"].mean()
pop_raw = w_raw * p["raw, ambiguous=True"] + (1 - w_raw) * p["raw, ambiguous=False"]
pop_kept = w_kept * p["kept, ambiguous=True"] + (1 - w_kept) * p["kept, ambiguous=False"]
true_links = m[m["y"] == 1]
retained = float(true_links["keep"].mean()) if len(true_links) else float("nan")

b = lab[lab["label"].isin(["0", "1"]) & lab["label2"].isin(["0", "1"])]
try:
    kappa = float(cohen_kappa_score(b["label"], b["label2"])) if len(b) >= 20 else float("nan")
except Exception:
    kappa = float("nan")

res.to_csv("results/tables/g3b0_audit.csv", index=False)
print(res.round(3).to_string(index=False))
print(f"\npopulation-weighted precision: raw={pop_raw:.3f}  kept={pop_kept:.3f}")
print(f"true links retained by filter: {retained:.1%}   unclear('?') labels: {unclear}   labeled: {len(m)}")
print(f"second-annotator overlap: n={len(b)}  Cohen kappa={kappa:.3f}")
for _, r in res.iterrows():
    log.metric(f"precision.{r['stratum']}", r["precision"], n=r["n"], lo=r["lo"], hi=r["hi"])
log.metric("precision_population_raw", pop_raw)
log.metric("precision_population_kept", pop_kept)
log.metric("true_links_retained", retained)
log.metric("kappa", kappa, n=len(b))
log.metric("unclear", unclear)