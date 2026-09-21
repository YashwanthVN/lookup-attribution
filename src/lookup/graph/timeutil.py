"""NSE session times in UTC and the leakage-safe news windows."""
import pandas as pd

OPEN = pd.Timedelta(hours=3, minutes=45)   # 09:15 IST
CLOSE = pd.Timedelta(hours=10)             # 15:30 IST


def open_ts(t) -> pd.Timestamp:
    return pd.Timestamp(t).normalize() + OPEN


def close_ts(t) -> pd.Timestamp:
    return pd.Timestamp(t).normalize() + CLOSE


def preopen_window(t, trading_days: pd.DatetimeIndex, fallback_days: int = 3):
    """Overnight window (start, end] for the event on trading day t: news timestamped after the previous
    trading day's close and no later than day t's open. Same-day (intraday) news is EXCLUDED because it may
    report the move it would be asked to explain."""
    t = pd.Timestamp(t).normalize()
    i = int(trading_days.searchsorted(t, side="left"))
    end = open_ts(t)
    start = close_ts(trading_days[i - 1]) if i > 0 else end - pd.Timedelta(days=fallback_days)
    return start, end