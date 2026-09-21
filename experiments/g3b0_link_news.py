"""G3b-0 (rule v2, title-mention linking): link headlines to companies, apply the pre-registered keep rule,
report event coverage, write a BLIND audit sheet + key.
Run: uv run python experiments/g3b0_link_news.py"""
import glob

import pandas as pd
import yaml

from lookup.common.runlog import RunLogger
from lookup.data.aliases import build_aliases
from lookup.data.link_news import build_links
from lookup.data.manifest import update_manifest
from lookup.data.universe import load_universe

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
P = {"rule_version": 2, "dup_days": 3, "multi_thresh": 5, "global_rate": 0.25, "global_min_n": 100,
     "audit_per_stratum": 100, "audit_seed": 2026}
log = RunLogger("g3b0_link_news", P, cfg["seed"])

files = sorted(glob.glob("data/raw/news/gkg_20*.parquet"))
news = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).drop_duplicates("url")
uni = load_universe(cfg["universe"]["csv"], cfg["universe"]["n_companies"])
alias_df = build_aliases(uni, "configs/aliases_manual.csv")
L = build_links(news, alias_df, P["dup_days"], P["multi_thresh"], P["global_rate"], P["global_min_n"])
L["company"] = L["isin"].map(uni.set_index("isin")["name"])

print(f"articles={len(news)} candidate links={len(L)}")
print(f"  alias in title: {L['in_title'].mean():.1%} of candidate links")
T = L[L["in_title"]]
fails = {"not_english": ~T["english"], "duplicate": ~T["is_first"], "roundup": T["n_linked"] >= P["multi_thresh"],
         "restricted_no_india_ctx": T["restricted"] & ~T["india_ctx"]}
print(f"  title-mention links={len(T)}  kept={T['keep'].mean():.1%} of them")
for rule, mask in fails.items():
    print(f"    failing {rule}: {mask.mean():.1%}")
    log.metric(f"fail_{rule}", mask.mean())
log.metric("candidate_links", len(L))
log.metric("title_links", len(T))
log.metric("kept_links", int(L["keep"].sum()))
kept = L[L["keep"]]
per_co = kept.groupby("isin").size().reindex(uni["isin"], fill_value=0)
log.metric("companies_with_kept_links", int((per_co > 0).sum()))
log.metric("median_kept_links_per_company", float(per_co.median()))
print(f"companies with >=1 kept link: {(per_co > 0).sum()}/{len(uni)}; median kept/company: {per_co.median():.0f}")
print("global-namesake aliases flagged:", sorted(L.loc[L["global_flag"], "matched"].unique())[:20])
print("\nTop domains (kept):")
print(kept["domain"].value_counts().head(10).to_string())

# event coverage: share of events with >=1 kept link dated in [t-1d, t]
ev = pd.read_csv("data/processed/events.csv", parse_dates=["date"])
gaps = pd.read_csv("data/interim/news_gap_days.csv", parse_dates=["date"])
gap_days = set(gaps.loc[gaps["gap"], "date"])
per_day = ev.groupby("date").size()
cluster_days = set(per_day.index[per_day >= 30])
keyset = set(zip(kept["isin"], kept["date"].dt.normalize()))
one = pd.Timedelta(days=1)
ev["has_news"] = [((i, t) in keyset) or ((i, t - one) in keyset) for i, t in zip(ev["isin"], ev["date"])]
ev["eligible"] = ~ev["date"].isin(cluster_days | gap_days)
print("\nEvent coverage (kept link dated t-1..t):")
for s, g in ev.groupby("split"):
    e = g[g["eligible"]]
    log.metric(f"coverage.{s}.all", g["has_news"].mean(), n=len(g))
    log.metric(f"coverage.{s}.eligible", e["has_news"].mean(), n=len(e))
    print(f"  {s}: all={g['has_news'].mean():.1%} (n={len(g)})  eligible(non-cluster, non-gap)={e['has_news'].mean():.1%} (n={len(e)})")

L.to_parquet("data/processed/news_linked.parquet", index=False)
update_manifest("data/manifest.json", {"data/processed/news_linked.parquet": {
    "source": "derived: GKG headlines, rule v2 (title-mention linking + pre-registered keep rule)",
    "retrieved": pd.Timestamp.today().date().isoformat()}})

samp = pd.concat([g.sample(n=min(P["audit_per_stratum"], len(g)), random_state=P["audit_seed"])
                  for _, g in T.groupby("restricted")]).sample(frac=1, random_state=P["audit_seed"]).reset_index(drop=True)
sheet = samp[["link_id", "company", "matched", "domain", "date", "title"]].copy()
sheet["label"] = ""
sheet["label2"] = ""
sheet.to_csv("data/interim/audit2_sheet.csv", index=False, encoding="utf-8-sig")
samp[["link_id", "restricted", "keep", "english", "is_first", "n_linked", "india_ctx"]].to_csv(
    "data/interim/audit2_key.csv", index=False)
print(f"\nBLIND audit-2 sheet: {len(sheet)} rows -> data/interim/audit2_sheet.csv (flags hidden in audit2_key.csv)")