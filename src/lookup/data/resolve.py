from dataclasses import dataclass
from typing import Callable
import pandas as pd

@dataclass
class Resolution:
    symbol: str
    ticker: str | None
    stage: str  # "ns" | "bo" | "failed"
    df: pd.DataFrame | None

def resolve(symbol: str, fetch: Callable[[str], pd.DataFrame]) -> Resolution:
    for stage, suffix in (("ns", ".NS"), ("bo", ".BO")):
        t = f"{symbol}{suffix}"
        df = fetch(t)
        if df is not None and len(df) > 0:
            return Resolution(symbol, t, stage, df)
    return Resolution(symbol, None, "failed", None)
