"""Prints raw GDELT responses for several query variants."""
import time
from datetime import datetime, timedelta, timezone

import requests

URL = "https://api.gdeltproject.org/api/v2/doc/doc"
FMT = "%Y%m%d%H%M%S"
now = datetime.now(timezone.utc)
base = {"mode": "artlist", "format": "json", "maxrecords": 5}
variants = {
    "A start/end, ABB India": {"query": '"ABB India"', "startdatetime": (now - timedelta(days=7)).strftime(FMT), "enddatetime": now.strftime(FMT)},
    "B timespan=7d, ABB India": {"query": '"ABB India"', "timespan": "7d"},
    "C timespan=1week, ABB India": {"query": '"ABB India"', "timespan": "1week"},
    "D timespan=7d, Reliance Industries": {"query": '"Reliance Industries"', "timespan": "7d"},
    "E timespan=7d, unquoted": {"query": "Reliance Industries", "timespan": "7d"},
}
for name, extra in variants.items():
    r = requests.get(URL, params={**base, **extra}, timeout=60)
    print(f"--- {name}\n{r.url}\nstatus={r.status_code} type={r.headers.get('content-type')}\n{r.text[:300]!r}")
    time.sleep(6)