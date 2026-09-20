import pandas as pd
from lookup.data.aliases import build_aliases
from lookup.data.news_bq import clean_frame, month_ranges

def test_month_ranges_end_exclusive():
    r = list(month_ranges("2026-01", "2026-03"))
    assert r == [("2026-01-01", "2026-02-01", "2026-01"), ("2026-02-01", "2026-03-01", "2026-02")]

def test_clean_frame_unescape_dedupe_tone():
    df = pd.DataFrame({
        "date_raw": [20260115093000, 20260115093000],
        "url": ["http://a", "http://a"],
        "domain": ["x.in", "x.in"],
        "title": ["Tata&#x27;s profit &amp; loss", "dup"],
        "orgs": ["tata motors,10", "tata motors,10"],
        "tone": ["-2.5,1,3,4,5,6,7", "1,1,1,1,1,1,1"]})
    out = clean_frame(df)
    assert len(out) == 1
    assert out.loc[0, "title"] == "Tata's profit & loss"
    assert out.loc[0, "tone"] == -2.5
    assert out.loc[0, "date"] == pd.Timestamp("2026-01-15 09:30:00")

def test_clean_frame_empty():
    empty = pd.DataFrame(columns=["date_raw", "url", "domain", "title", "orgs", "tone"])
    assert len(clean_frame(empty)) == 0

def test_aliases():
    uni = pd.DataFrame({"isin": ["A", "B", "C"],
                        "query_name": ["Amara Raja Energy & Mobility", "ABB India", "3M India"]})
    a = build_aliases(uni)
    assert {"amara raja energy & mobility", "amara raja energy and mobility"} <= set(a[a["isin"] == "A"]["alias"])
    assert "abb" in set(a[a["isin"] == "B"]["alias"])
    assert "3m" not in set(a["alias"])
    assert a.loc[a["alias"] == "abb", "ambiguous"].all()
