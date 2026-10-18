import numpy as np
import pandas as pd
import pytest

from lookup.explain.direction import CATEGORIES, classify, risk_flag, summarize_direction


@pytest.mark.parametrize("valence,sign,expected", [("1", 1, "consistent"), ("-1", -1, "consistent"), ("1", -1, "conflicting"),
                                                    ("-1", 1, "conflicting"), ("0", 1, "mixed"), ("0", -1, "mixed"),
                                                    ("n", 1, "neutral"), (" N ", -1, "neutral")])
def test_classify(valence, sign, expected):
    assert classify(valence, sign) == expected


@pytest.mark.parametrize("bad", ["", "+", "2", "yes", "nan"])
def test_classify_rejects_invalid_labels(bad):
    with pytest.raises(ValueError):
        classify(bad, 1)


def test_summarize_direction_counts_shares_and_decisive_rate():
    df = pd.DataFrame({"category": ["consistent"] * 20 + ["conflicting"] * 4 + ["mixed"] * 6 + ["neutral"] * 10})
    s = summarize_direction(df)
    assert s["n"] == 40 and [s[f"{c}_n"] for c in CATEGORIES] == [20, 4, 6, 10]
    assert s["consistent_share"] == pytest.approx(0.5) and s["decisive_n"] == 24
    assert s["conflict_rate_decisive"] == pytest.approx(4 / 24)
    assert s["conflict_rate_decisive_lo"] < 4 / 24 < s["conflict_rate_decisive_hi"] and 0 <= s["conflict_rate_decisive_lo"]
    assert sum(s[f"{c}_share"] for c in CATEGORIES) == pytest.approx(1.0)


def test_summarize_direction_with_no_decisive_explanations():
    s = summarize_direction(pd.DataFrame({"category": ["neutral"] * 5}))
    assert s["decisive_n"] == 0 and np.isnan(s["conflict_rate_decisive"]) and np.isnan(s["conflict_rate_decisive_hi"])
    assert risk_flag(s, 0.2) is False                                                   # undefined -> not flagged (reported as undefined)


def test_risk_flag_uses_the_upper_confidence_bound_not_the_point_estimate():
    low = summarize_direction(pd.DataFrame({"category": ["consistent"] * 38 + ["conflicting"] * 2}))      # 2/40 = 5%
    assert low["conflict_rate_decisive"] == pytest.approx(0.05) and low["conflict_rate_decisive_hi"] > 0.10
    assert risk_flag(low, 0.20) is False and risk_flag(low, 0.10) is True
    big = summarize_direction(pd.DataFrame({"category": ["consistent"] * 20 + ["conflicting"] * 20}))
    assert risk_flag(big, 0.20) is True