import pandas as pd


def abnormal_returns(prices: pd.DataFrame, mkt: pd.DataFrame, window: int = 250,
                     gap: int = 30, min_periods: int = 120) -> pd.DataFrame:
    """Market-adjusted abnormal returns with lagged rolling beta (no look-ahead).
    beta_t and sigma_t use only data up to t-gap. Returns: date, isin, ret, mkt_ret, beta, ar, z."""
    m = mkt.set_index("date")["close"].pct_change().rename("rm")
    out = []
    for isin, g in prices.groupby("isin"):
        ri = g.set_index("date")["close"].pct_change().rename("ri")
        d = pd.concat([ri, m], axis=1, join="inner").dropna()
        beta = (d["ri"].rolling(window, min_periods=min_periods).cov(d["rm"])
                / d["rm"].rolling(window, min_periods=min_periods).var()).shift(gap)
        ar = d["ri"] - beta * d["rm"]
        sigma = ar.rolling(window, min_periods=min_periods).std().shift(gap)
        res = pd.DataFrame({"isin": isin, "ret": d["ri"], "mkt_ret": d["rm"],
                            "beta": beta, "ar": ar, "z": ar / sigma})
        out.append(res.dropna(subset=["z"]).reset_index())
    return pd.concat(out, ignore_index=True)