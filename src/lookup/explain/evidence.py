"""Evidence selection for G8: top-k P2 candidates per event for each retrieval condition, joined to their headline text.
Pure pandas; every selected (event, link_isin, url) must exist in the candidate pool (fails loudly otherwise)."""
import pandas as pd

KEY = ["event_id", "link_isin", "url"]


def events_table(g6_events: pd.DataFrame, names: dict) -> pd.DataFrame:
    """event_id, split, isin, company, date, ar (FRACTION), z, label. Fails if a company name is missing or ar looks like percent."""
    ev = g6_events[["event_id", "split", "isin", "date", "ar", "z", "label"]].copy()
    ev["company"] = ev["isin"].map(names)
    if ev["company"].isna().any():
        raise ValueError(f"{int(ev['company'].isna().sum())} events have no company name")
    if (ev["ar"].abs() >= 1.0).any():
        raise ValueError("abnormal returns >= 100% found: 'ar' does not look like a fraction (is it already in percent?)")
    if (ev["ar"] == 0).any():
        raise ValueError("an event has ar == 0 (undefined sign)")
    return ev.sort_values(["date", "event_id"]).reset_index(drop=True)


def condition_evidence(rankings: pd.DataFrame, pool: pd.DataFrame, conditions: dict, k: int = 3, pool_name: str = "P2") -> pd.DataFrame:
    """conditions: {condition_name: system_name_in_rankings}. Returns event_id, split, condition, rank, link_isin, url, title,
    domain, hours_before_open, kind -- the system's top-k P2 candidates per event, ordered by rank."""
    p = pool.drop_duplicates(KEY)[KEY + ["kind", "title", "domain", "hours_before_open"]]
    out = []
    for cond, system in conditions.items():
        r = rankings[(rankings["pool"] == pool_name) & (rankings["system"] == system) & (rankings["rank"] <= k)]
        if r.empty:
            raise ValueError(f"no rankings for system {system!r} in pool {pool_name}")
        m = r[["event_id", "split", "rank", "link_isin", "url"]].merge(p, on=KEY, how="left", validate="many_to_one")
        if m["kind"].isna().any():
            raise ValueError(f"{system}: some top-{k} candidates are not in the candidate pool")
        m.insert(2, "condition", cond)
        out.append(m)
    res = pd.concat(out, ignore_index=True)
    return res.sort_values(["condition", "event_id", "rank"]).reset_index(drop=True)