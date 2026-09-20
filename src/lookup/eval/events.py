import pandas as pd


def abnormal_returns(prices: pd.DataFrame, mkt: pd.DataFrame, window: int = 250,
                     gap: int = 30, min_periods: int = 120) -> pd.DataFrame:
    """Market-adjusted abnormal returns with lagged rolling beta (no look-ahead).
    Closes are aligned on common dates BEFORE computing returns, so horizons always match.
    Returns: date, isin, ret, mkt_ret, beta, ar, z."""
    mc = mkt.set_index("date")["close"].rename("cm")
    out = []
    for isin, g in prices.groupby("isin"):
        c = pd.concat([g.set_index("date")["close"].rename("ci"), mc], axis=1, join="inner").dropna()
        d = c.pct_change().dropna().rename(columns={"ci": "ri", "cm": "rm"})
        beta = (d["ri"].rolling(window, min_periods=min_periods).cov(d["rm"])
                / d["rm"].rolling(window, min_periods=min_periods).var()).shift(gap)
        ar = d["ri"] - beta * d["rm"]
        sigma = ar.rolling(window, min_periods=min_periods).std().shift(gap)
        res = pd.DataFrame({"isin": isin, "ret": d["ri"], "mkt_ret": d["rm"],
                            "beta": beta, "ar": ar, "z": ar / sigma})
        out.append(res.dropna(subset=["z"]).reset_index())
    return pd.concat(out, ignore_index=True)    