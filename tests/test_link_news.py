import pandas as pd

from lookup.data.link_news import build_links, india_context, is_english, parse_orgs, title_key


def _news(rows):
    return pd.DataFrame(rows, columns=["url", "domain", "title", "orgs", "date"])


ALIASES = pd.DataFrame({"isin": ["A", "B", "C"], "alias": ["tata motors", "acc", "pfizer"],
                        "ambiguous": [False, True, True]})


def test_parsers():
    assert parse_orgs("Tata Motors,10;tata motors,55;ACC,3") == ["acc", "tata motors"]
    assert is_english("Tata Motors profit jumps") and not is_english("타타 모터스 이익 급증")
    assert title_key("Tata Motors Q2 profit jumps - Business Standard") == title_key("Tata Motors Q2 profit jumps | Mint")
    assert india_context("Pfizer Rs 500 crore plant", "x.com") and not india_context("Pfizer drug prices", "wvtf.org")


def test_dedupe_keeps_earliest_and_window_resets():
    d = pd.Timestamp("2026-01-01")
    n = _news([("u1", "a.com", "Tata Motors Q2 profit jumps - Business Standard", "tata motors,1", d),
               ("u2", "b.com", "Tata Motors Q2 profit jumps | Mint", "tata motors,1", d + pd.Timedelta(days=1)),
               ("u3", "c.com", "Tata Motors Q2 profit jumps", "tata motors,1", d + pd.Timedelta(days=30))])
    L = build_links(n, ALIASES).set_index("url")
    assert L.loc["u1", "keep"] and not L.loc["u2", "keep"] and L.loc["u3", "keep"]
    assert L.loc["u1", "dup_size"] == 2


def test_ambiguity_multicompany_and_language_rules():
    d = pd.Timestamp("2026-02-01")
    many = ";".join(["tata motors,1", "acc,2", "pfizer,3"] + [f"org{i},{i}" for i in range(5)])
    n = _news([("v1", "espn.com", "ACC tournament preview", "acc,1", d),                    # ambiguous, no India context
               ("v2", "ndtv.in", "ACC cement Q3 profit up", "acc,1", d),                     # ambiguous + India context
               ("v3", "x.com", "Markets wrap: Tata Motors, ACC, Pfizer move", many.replace("org0", "a1"), d),
               ("v4", "y.co.kr", "타타 모터스 실적", "tata motors,1", d)])                     # non-English
    L = build_links(n, ALIASES)
    k = L.groupby(["url", "isin"])["keep"].first()
    assert not k[("v1", "B")] and k[("v2", "B")] and not k[("v4", "A")]
    assert L[L["url"] == "v3"]["n_linked"].eq(3).all() and k[("v3", "A")]


def test_roundup_flag_when_five_or_more_companies():
    al = pd.DataFrame({"isin": list("ABCDE"), "alias": [f"co{i}" for i in range(5)], "ambiguous": [False] * 5})
    n = _news([("w1", "a.com", "Market roundup today", ";".join(f"co{i},1" for i in range(5)), pd.Timestamp("2026-03-01"))])
    L = build_links(n, al)
    assert (L["n_linked"] == 5).all() and not L["keep"].any()