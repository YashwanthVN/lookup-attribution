"""G3b-0: score a blind audit (rule v2 -> audit 2). Labels: 1 = headline is about THIS company itself;
g = group/parent-level headline (e.g. 'Adani', 'Tata') where the company is one member; 0 = not about it
(foreign parent/namesake, market wrap, unrelated); ? = cannot tell. Precision counts label 1 only.
Run: uv run python experiments/g3b0_audit_score.py"""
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
log = RunLogger("g3b0_audit_score", {"audit": 2}, cfg["seed"])
lab = pd.read_csv("data/interim/audit2_sheet_labeled.csv", encoding="utf-8-sig", dtype=str).fillna("")
key = pd.read_csv("data/interim/audit2_key.csv")
lab["link_id"] = lab["link_id"].astype(int)
lab["label"] = lab["label"].str.strip().str.lower()
lab["label2"] = lab["label2"].str.strip().str.lower()
counts = lab["label"].value_counts().to_dict()
m = lab.merge(key, on="link_id")
m = m[m["label"].isin(["0", "1", "g"])].copy()
m["y"] = (m["label"] == "1").astype(int)

rows = []


def add(name, d):
    k, n = int(d["y"].sum()), len(d)
    lo, hi = wilson(k, n)
    rows.append({"stratum": name, "n": n, "precision": k / n if n else np.nan, "lo": lo, "hi": hi})


for r in (False, True):
    add(f"title-mention, restricted={r}", m[m["restricted"] == r])
    add(f"kept, restricted={r}", m[(m["restricted"] == r) & m["keep"]])
add("kept, all (equal-weight strata)", m[m["keep"]])
add("dropped by filter", m[~m["keep"]])
res = pd.DataFrame(rows)

pop = pd.read_parquet("data/processed/news_linked.parquet", columns=["in_title", "restricted", "keep"])
pop = pop[pop["in_title"]]
p = res.set_index("stratum")["precision"]
w_all = pop["restricted"].mean()
w_kept = pop.loc[pop["keep"], "restricted"].mean()
pop_all = w_all * p["title-mention, restricted=True"] + (1 - w_all) * p["title-mention, restricted=False"]
pop_kept = w_kept * p["kept, restricted=True"] + (1 - w_kept) * p["kept, restricted=False"]
true_links = m[m["y"] == 1]
retained = float(true_links["keep"].mean()) if len(true_links) else float("nan")
group_share = float((m["label"] == "g").mean())

b = lab[lab["label"].isin(["0", "1", "g"]) & lab["label2"].isin(["0", "1", "g"])]
agree = float((b["label"] == b["label2"]).mean()) if len(b) else float("nan")
try:
    kappa = float(cohen_kappa_score(b["label"], b["label2"])) if len(b) >= 20 else float("nan")
except Exception:
    kappa = float("nan")

res.to_csv("results/tables/g3b0_audit_v2.csv", index=False)
print(res.round(3).to_string(index=False))
print(f"\npopulation-weighted precision (title-mention links): before filter={pop_all:.3f}  kept={pop_kept:.3f}")
print(f"true links retained by filter: {retained:.1%}   group-level 'g': {group_share:.1%}   label counts: {counts}")
print(f"second annotator: n={len(b)}  raw agreement={agree:.3f}  Cohen kappa={kappa:.3f}  positives(label1)={int((b['label']=='1').sum())}")
if np.isnan(pop_kept) or np.isnan(retained):
    decision = "UNDETERMINED (empty stratum or no true links in the sample)"
else:
    decision = "PASS" if (pop_kept >= 0.80 and retained >= 0.50) else "FAIL"
print("DECISION RULE (kept precision >= 0.80 AND retention >= 0.50):", decision)
for _, r in res.iterrows():
    log.metric(f"precision.{r['stratum']}", r["precision"], n=r["n"], lo=r["lo"], hi=r["hi"])
log.metric("precision_population_title", pop_all)
log.metric("precision_population_kept", pop_kept)
log.metric("true_links_retained", retained)
log.metric("group_share", group_share)
log.metric("agreement", agree, n=len(b))
log.metric("kappa", kappa, n=len(b))