import re
import pandas as pd

_SUFFIX = re.compile(r"\b(ltd|limited)\b\.?", re.I)

def clean_name(name: str) -> str:
    return re.sub(r"\s+", " ", _SUFFIX.sub("", name)).strip(" .,-")

def load_universe(csv_path: str, n: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={"Company Name": "name", "Industry": "industry",
                            "Symbol": "symbol", "ISIN Code": "isin"})
    df = df[["name", "industry", "symbol", "isin"]].dropna().drop_duplicates("isin")
    df = df[~df["symbol"].str.upper().str.startswith("DUMMY") & ~df["isin"].str.upper().str.startswith("DUM")]
    df["query_name"] = df["name"].map(clean_name)
    df = df.reset_index(drop=True)
    return df.head(n) if n else df
