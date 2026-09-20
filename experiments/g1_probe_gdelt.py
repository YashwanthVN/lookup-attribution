"""ONE GDELT request. Run after waiting, and once on a different network (e.g. phone hotspot)."""
import requests

r = requests.get("https://api.gdeltproject.org/api/v2/doc/doc",
                 params={"query": '"Reliance Industries"', "mode": "artlist", "format": "json",
                         "maxrecords": 3, "timespan": "1d"}, timeout=60)
print(r.status_code, r.headers.get("content-type"))
print(r.text[:200])