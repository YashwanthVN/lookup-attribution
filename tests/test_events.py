import numpy as np
import pandas as pd

from lookup.eval.events import abnormal_returns


def _panel(shock_day=400, n=500, beta=1.2, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n)
    rm = rng.normal(0, 0.01, n)
    ri = beta * rm + rng.normal(0, 0.005, n)
    ri[shock_day] += 0.10
    mkt = pd.DataFrame({"date": dates, "close": 100 * np.cumprod(1 + rm)})
    px = pd.DataFrame({"date": dates, "isin": "X", "close": 50 * np.cumprod(1 + ri)})
    return px, mkt, dates


def test_shock_flagged_and_beta_recovered():
    px, mkt, dates = _panel()
    out = abnormal_returns(px, mkt).set_index("date")
    assert out.loc[dates[400], "z"] > 5
    assert abs(out.loc[dates[380], "beta"] - 1.2) < 0.15


def test_no_lookahead():
    px, mkt, dates = _panel()
    base = abnormal_returns(px, mkt).set_index("date")
    px2 = px.copy()
    px2.loc[px2["date"] > dates[300], "close"] *= 3  # perturb the future
    alt = abnormal_returns(px2, mkt).set_index("date")
    assert np.isclose(base.loc[dates[300], "beta"], alt.loc[dates[300], "beta"])
    
def test_missing_index_day_creates_no_spurious_event():
    rng = np.random.default_rng(1)
    n = 500
    dates = pd.bdate_range("2022-01-03", periods=n)
    rm = rng.normal(0, 0.01, n)
    rm[350] = 0.05
    ri = 1.2 * rm + rng.normal(0, 0.005, n)
    mkt = pd.DataFrame({"date": dates, "close": 100 * np.cumprod(1 + rm)})
    px = pd.DataFrame({"date": dates, "isin": "X", "close": 50 * np.cumprod(1 + ri)})
    mkt = mkt[mkt["date"] != dates[350]]  # index misses a day the stock traded
    out = abnormal_returns(px, mkt).set_index("date")
    assert abs(out.loc[dates[351], "z"]) < 5