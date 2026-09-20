import time
from datetime import datetime

import requests

URL = "https://api.gdeltproject.org/api/v2/doc/doc"
FMT = "%Y%m%d%H%M%S"


def fetch_articles(query: str, start: datetime, end: datetime, max_records: int = 250,
                   sleep_s: float = 5.5, retries: int = 3) -> tuple[list[dict], str]:
    """Returns (articles, note). note: ok | no_results | http_<code> | non_json:<text> | exception:<name>."""
    params = {"query": f'"{query}"', "mode": "artlist", "format": "json",
              "maxrecords": max_records, "sort": "DateDesc",
              "startdatetime": start.strftime(FMT), "enddatetime": end.strftime(FMT)}
    note = "failed"
    for attempt in range(retries):
        try:
            r = requests.get(URL, params=params, timeout=60)
            time.sleep(sleep_s)
            if r.status_code == 429 or "limit requests" in r.text.lower()[:200]:
                note = "http_429"
                time.sleep(15 * (attempt + 1))
                continue
            if r.status_code != 200:
                note = f"http_{r.status_code}"
                continue
            try:
                arts = r.json().get("articles", [])
            except ValueError:
                txt = r.text.strip()
                if not txt:
                    return [], "no_results"
                note = "non_json:" + txt[:80].replace("\n", " ")
                if "limit" in txt.lower():
                    time.sleep(10)
                    continue
                return [], note
            return arts, ("ok" if arts else "no_results")
        except requests.RequestException as e:
            note = f"exception:{type(e).__name__}"
            time.sleep(5 * (attempt + 1))
    return [], note