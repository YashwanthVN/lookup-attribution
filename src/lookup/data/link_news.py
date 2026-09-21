import re

import pandas as pd

_OFFSET = re.compile(r",\d+$")
_INDIA = re.compile(r"\b(india|indian|nifty|sensex|nse|bse|sebi|rbi|crore|lakh)\b|₹|\brs\.?\s?\d", re.I)
_SRC_SUFFIX = re.compile(r"\s[|\-–—]\s[^|\-–—]{2,40}$")
_NONALNUM = re.compile(r"[^a-z0-9]+")


def parse_orgs(s) -> list[str]:
    """GKG V2Organizations ('name,offset;name,offset') -> sorted unique lower-case names."""
    if not isinstance(s, str):
        return []
    return sorted({_OFFSET.sub("", o).strip().lower() for o in s.split(";") if o.strip()})


def is_english(title, thresh: float = 0.9) -> bool:
    if not isinstance(title, str) or not title:
        return False
    return sum(ord(c) < 128 for c in title) / len(title) >= thresh


def norm_text(x) -> str:
    return _NONALNUM.sub(" ", x.lower()).strip() if isinstance(x, str) else ""


def title_key(title) -> str:
    """Normalized headline for near-duplicate detection (source suffix stripped)."""
    if not isinstance(title, str):
        return ""
    return norm_text(_SRC_SUFFIX.sub("", title.lower()))


def alias_in_title(alias, title) -> bool:
    """Whole-phrase match of the alias inside the headline (punctuation/case-insensitive)."""
    a, t = norm_text(alias), norm_text(title)
    return bool(a) and f" {a} " in f" {t} "


def india_context(title, domain) -> bool:
    title = title if isinstance(title, str) else ""
    domain = domain if isinstance(domain, str) else ""
    return bool(_INDIA.search(title)) or domain.endswith(".in") or "india" in domain


def build_links(news: pd.DataFrame, alias_df: pd.DataFrame, dup_days: int = 3, multi_thresh: int = 5,
                global_rate: float = 0.25, global_min_n: int = 100) -> pd.DataFrame:
    """Rule v2 (title-mention linking). One row per (article, company) candidate from GKG org match.
    keep = alias phrase IN TITLE AND english AND earliest of near-duplicate cluster
           AND title-linked to < multi_thresh companies
           AND (not restricted OR India context), restricted = ambiguous alias OR global-namesake alias
    (global namesake = India-context rate < global_rate over >= global_min_n title-mention links)."""
    aset = set(alias_df["alias"])
    n = news.copy()
    n["org_list"] = n["orgs"].map(parse_orgs)
    n["matched"] = n["org_list"].map(lambda L: [o for o in L if o in aset])
    ex = (n.drop(columns=["org_list", "orgs"]).explode("matched").dropna(subset=["matched"])
          .merge(alias_df.rename(columns={"alias": "matched"}), on="matched", how="inner"))
    ex["in_title"] = [alias_in_title(a, t) for a, t in zip(ex["matched"], ex["title"])]
    ex["_ti"] = ex["isin"].where(ex["in_title"])
    ex["n_linked"] = ex.groupby("url")["_ti"].transform("nunique")
    ex = ex.drop(columns="_ti")
    ex["english"] = ex["title"].map(is_english)
    ex["india_ctx"] = [india_context(t, d) for t, d in zip(ex["title"], ex["domain"])]
    st = ex[ex["in_title"]].groupby("matched")["india_ctx"].agg(["mean", "size"])
    glob = set(st.index[(st["mean"] < global_rate) & (st["size"] >= global_min_n)])
    ex["global_flag"] = ex["matched"].isin(glob)
    ex["restricted"] = ex["ambiguous"] | ex["global_flag"]
    ex["title_key"] = ex["title"].map(title_key)
    ex = ex.sort_values("date", kind="stable").reset_index(drop=True)
    tm = ex["in_title"]
    gap = ex["date"] - ex[tm].groupby(["isin", "title_key"])["date"].shift()
    gap = gap.reindex(ex.index)
    new = gap.isna() | (gap > pd.Timedelta(days=dup_days))
    ex["dup_cluster"] = new.where(tm, False).groupby([ex["isin"], ex["title_key"]]).cumsum()
    keys = ["isin", "title_key", "dup_cluster"]
    ex["is_first"] = ~ex.duplicated(keys)
    ex["dup_size"] = ex.groupby(keys)["url"].transform("size")
    ex["keep"] = (ex["in_title"] & ex["english"] & ex["is_first"] & (ex["n_linked"] < multi_thresh)
                  & (~ex["restricted"] | ex["india_ctx"]))
    ex["link_id"] = range(len(ex))
    return ex