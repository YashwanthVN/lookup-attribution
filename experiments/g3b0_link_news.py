"""G3b-0: link headlines to companies, apply the pre-registered keep rule, write BLIND audit sheet + key.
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
P = {"dup_days": 3, "multi_thresh": 5, "audit_per_stratum": 100}
log = RunLogger("g3b0_link_news", P, cfg["seed"])

files = sorted(glob.glob("data/raw/news/gkg_20*.parquet"))
news = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).drop_duplicates("url")
uni = load_universe(cfg["universe"]["csv"], cfg["universe"]["n_companies"])
alias_df = build_aliases(uni, "configs/aliases_manual.csv")
L = build_links(news, alias_df, P["dup_days"], P["multi_thresh"])
L["company"] = L["isin"].map(uni.set_index("isin")["name"])

log.metric("articles", len(news))
log.metric("links", len(L))
log.metric("keep_frac", L["keep"].mean())
fails = {"not_english": ~L["english"], "duplicate": ~L["is_first"],
         "roundup": L["n_linked"] >= P["multi_thresh"], "ambiguous_no_india_ctx": L["ambiguous"] & ~L["india_ctx"]}
print(f"articles={len(news)} links={len(L)} kept={L['keep'].mean():.1%}")
for rule, mask in fails.items():
    log.metric(f"fail_{rule}", mask.mean())
    print(f"  links failing {rule}: {mask.mean():.1%}")
kept = L[L["keep"]]
per_co = kept.groupby("isin").size().reindex(uni["isin"], fill_value=0)
log.metric("companies_with_kept_links", int((per_co > 0).sum()))
log.metric("median_kept_links_per_company", float(per_co.median()))
print(f"companies with >=1 kept link: {(per_co > 0).sum()}/{len(uni)}; median kept links/company: {per_co.median():.0f}")
print("\nTop matched aliases (all links):")
print(L.groupby(["matched", "ambiguous"]).size().sort_values(ascending=False).head(15).to_string())
print("\nTop domains (kept links):")
print(kept["domain"].value_counts().head(15).to_string())

L.to_parquet("data/processed/news_linked.parquet", index=False)
update_manifest("data/manifest.json", {"data/processed/news_linked.parquet": {
    "source": "derived: GKG headlines linked by exact org-name alias match + pre-registered keep rule",
    "retrieved": pd.Timestamp.today().date().isoformat()}})

samp = pd.concat([g.sample(n=min(P["audit_per_stratum"], len(g)), random_state=cfg["seed"])
                  for _, g in L.groupby("ambiguous")]).sample(frac=1, random_state=cfg["seed"]).reset_index(drop=True)
sheet = samp[["link_id", "company", "matched", "domain", "date", "title"]].copy()
sheet["label"] = ""
sheet["label2"] = ""
sheet.to_csv("data/interim/audit_sheet.csv", index=False, encoding="utf-8-sig")
samp[["link_id", "ambiguous", "keep", "english", "is_first", "n_linked", "india_ctx"]].to_csv(
    "data/interim/audit_key.csv", index=False)
print(f"\nBLIND audit sheet: {len(sheet)} rows -> data/interim/audit_sheet.csv (filter flags hidden in audit_key.csv)")