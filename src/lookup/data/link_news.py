import re

import pandas as pd

_OFFSET = re.compile(r",\d+$")
_INDIA = re.compile(r"\b(india|indian|nifty|sensex|nse|bse|sebi|rbi|crore|lakh)\b|₹|\brs\.?\s?\d", re.I)
_SRC_SUFFIX = re.compile(r"\s[|\-–—]\s[^|\-–—]{2,40}$")


def parse_orgs(s) -> list[str]:
    """GKG V2Organizations ('name,offset;name,offset') -> sorted unique lower-case names."""
    if not isinstance(s, str):
        return []
    return sorted({_OFFSET.sub("", o).strip().lower() for o in s.split(";") if o.strip()})


def is_english(title, thresh: float = 0.9) -> bool:
    if not isinstance(title, str) or not title:
        return False
    return sum(ord(c) < 128 for c in title) / len(title) >= thresh


def title_key(title) -> str:
    """Normalized headline for near-duplicate detection (source suffix stripped)."""
    if not isinstance(title, str):
        return ""
    t = _SRC_SUFFIX.sub("", title.lower())
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", "", t)).strip()


def india_context(title, domain) -> bool:
    title = title if isinstance(title, str) else ""
    domain = domain if isinstance(domain, str) else ""
    return bool(_INDIA.search(title)) or domain.endswith(".in") or "india" in domain


def build_links(news: pd.DataFrame, alias_df: pd.DataFrame, dup_days: int = 3, multi_thresh: int = 5) -> pd.DataFrame:
    """One row per (article, company). Pre-registered keep rule:
    english AND earliest of its near-duplicate cluster AND n_linked < multi_thresh
    AND (alias not ambiguous OR India context present)."""
    aset = set(alias_df["alias"])
    n = news.copy()
    n["org_list"] = n["orgs"].map(parse_orgs)
    n["n_orgs"] = n["org_list"].map(len)
    n["matched"] = n["org_list"].map(lambda L: [o for o in L if o in aset])
    ex = (n.drop(columns=["org_list", "orgs"]).explode("matched").dropna(subset=["matched"])
          .merge(alias_df.rename(columns={"alias": "matched"}), on="matched", how="inner"))
    ex["n_linked"] = ex.groupby("url")["isin"].transform("nunique")
    ex["english"] = ex["title"].map(is_english)
    ex["india_ctx"] = [india_context(t, d) for t, d in zip(ex["title"], ex["domain"])]
    ex["title_key"] = ex["title"].map(title_key)
    ex = ex.sort_values("date", kind="stable").reset_index(drop=True)
    gap = ex["date"] - ex.groupby(["isin", "title_key"])["date"].shift()
    new = gap.isna() | (gap > pd.Timedelta(days=dup_days))
    ex["dup_cluster"] = new.groupby([ex["isin"], ex["title_key"]]).cumsum()
    keys = ["isin", "title_key", "dup_cluster"]
    ex["is_first"] = ~ex.duplicated(keys)
    ex["dup_size"] = ex.groupby(keys)["url"].transform("size")
    ex["keep"] = (ex["english"] & ex["is_first"] & (ex["n_linked"] < multi_thresh)
                  & (~ex["ambiguous"] | ex["india_ctx"]))
    ex["link_id"] = range(len(ex))
    return ex