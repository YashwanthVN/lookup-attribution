import time
import pandas as pd
import yfinance as yf

def make_fetcher(start: str, end: str | None, retries: int = 2, sleep: float = 0.3):
    def fetch(ticker: str) -> pd.DataFrame:
        for attempt in range(retries + 1):
            try:
                df = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
                time.sleep(sleep)
                if df is None or df.empty:
                    return pd.DataFrame()
                df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
                df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
                df.index.name = "date"
                return df
            except Exception:
                time.sleep(2 * (attempt + 1))
        return pd.DataFrame()
    return fetch
