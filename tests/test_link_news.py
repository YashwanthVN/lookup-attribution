import pandas as pd

from lookup.data.link_news import alias_in_title, build_links, india_context, is_english, parse_orgs, title_key


def _news(rows):
    return pd.DataFrame(rows, columns=["url", "domain", "title", "orgs", "date"])


ALIASES = pd.DataFrame({"isin": ["A", "B", "C"], "alias": ["tata motors", "acc", "pfizer"],
                        "ambiguous": [False, True, True]})


def test_parsers_and_title_match():
    assert parse_orgs("Tata Motors,10;tata motors,55;ACC,3") == ["acc", "tata motors"]
    assert is_english("Tata Motors profit jumps") and not is_english("타타 모터스 이익 급증")
    assert title_key("Tata Motors Q2 profit jumps - Business Standard") == title_key("Tata Motors Q2 profit jumps | Mint")
    assert india_context("Pfizer Rs 500 crore plant", "x.com") and not india_context("Pfizer drug prices", "wvtf.org")
    assert alias_in_title("tata steel", "Tata Steel's Q3 profit") and not alias_in_title("acc", "Accenture wins deal")
    assert not alias_in_title("tata motors", "Sensex jumps 500 points")


def test_body_only_mention_is_not_kept():
    d = pd.Timestamp("2026-01-05")
    n = _news([("m1", "livemint.com", "Sensex jumps 500 points; Nifty near record", "tata motors,1", d),
               ("m2", "livemint.com", "Tata Motors shares rally after Q2 results", "tata motors,1", d)])
    L = build_links(n, ALIASES).set_index("url")
    assert not L.loc["m1", "keep"] and not L.loc["m1", "in_title"]
    assert L.loc["m2", "keep"]


def test_dedupe_keeps_earliest_and_window_resets():
    d = pd.Timestamp("2026-01-01")
    n = _news([("u1", "a.com", "Tata Motors Q2 profit jumps - Business Standard", "tata motors,1", d),
               ("u2", "b.com", "Tata Motors Q2 profit jumps | Mint", "tata motors,1", d + pd.Timedelta(days=1)),
               ("u3", "c.com", "Tata Motors Q2 profit jumps", "tata motors,1", d + pd.Timedelta(days=30))])
    L = build_links(n, ALIASES).set_index("url")
    assert L.loc["u1", "keep"] and not L.loc["u2", "keep"] and L.loc["u3", "keep"]
    assert L.loc["u1", "dup_size"] == 2


def test_ambiguity_language_and_multicompany_rules():
    d = pd.Timestamp("2026-02-01")
    n = _news([("v1", "espn.com", "ACC tournament preview", "acc,1", d),                          # ambiguous, no India ctx
               ("v2", "ndtv.in", "ACC cement Q3 profit up", "acc,1", d),                           # ambiguous + India ctx
               ("v3", "x.com", "Markets wrap: Tata Motors, ACC, Pfizer move", "tata motors,1;acc,2;pfizer,3", d),
               ("v4", "y.co.kr", "타타 모터스 실적", "tata motors,1", d)])                           # non-English, no alias in title
    L = build_links(n, ALIASES)
    k = L.groupby(["url", "isin"])["keep"].first()
    assert not k[("v1", "B")] and k[("v2", "B")] and not k[("v4", "A")]
    assert L[L["url"] == "v3"]["n_linked"].eq(3).all() and k[("v3", "A")]


def test_roundup_flag_when_five_or_more_companies_in_title():
    al = pd.DataFrame({"isin": list("ABCDE"), "alias": [f"co{i}" for i in range(5)], "ambiguous": [False] * 5})
    n = _news([("w1", "a.com", "Movers today: co0 co1 co2 co3 co4 all rise", ";".join(f"co{i},1" for i in range(5)),
                pd.Timestamp("2026-03-01"))])
    L = build_links(n, al)
    assert (L["n_linked"] == 5).all() and not L["keep"].any()


def test_global_namesake_needs_india_context():
    d = pd.Timestamp("2026-04-01")
    rows = [(f"g{i}", "foreign.com", f"Pfizer vaccine update {i}", "pfizer,1", d + pd.Timedelta(days=i)) for i in range(120)]
    rows.append(("gi", "livemint.com", "Pfizer Ltd Q3 profit up, Sensex gains", "pfizer,1", d))
    al = pd.DataFrame({"isin": ["C"], "alias": ["pfizer"], "ambiguous": [False]})     # NOT single-token flagged on purpose
    L = build_links(_news(rows), al, global_rate=0.25, global_min_n=100).set_index("url")
    assert L["global_flag"].all() and L.loc["gi", "keep"] and not L.loc["g5", "keep"]