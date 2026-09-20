import re
from pathlib import Path
import pandas as pd

def build_aliases(uni: pd.DataFrame, manual_csv: str | None = None) -> pd.DataFrame:
    """Lower-cased organization aliases per ISIN. Exact-match only (see news_bq.SQL)."""
    rows = []
    for isin, name in zip(uni["isin"], uni["query_name"]):
        base = re.sub(r"\s+", " ", name.lower()).strip()
        cands = {base, base.replace("&", "and"), base.replace(" and ", " & "),
                 re.sub(r"\s*\(?india\)?$", "", base).strip()}
        rows += [{"isin": isin, "alias": a} for a in cands if len(a) >= 3]
    if manual_csv and Path(manual_csv).exists():
        m = pd.read_csv(manual_csv)
        if len(m):
            m["alias"] = m["alias"].str.lower().str.strip()
            rows += m[["isin", "alias"]].to_dict("records")
    df = pd.DataFrame(rows, columns=["isin", "alias"]).drop_duplicates()
    df["ambiguous"] = df["alias"].map(lambda a: len(a.split()) == 1 or len(a) <= 5)
    return df.reset_index(drop=True)
