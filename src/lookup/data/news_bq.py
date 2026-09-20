import html
import pandas as pd

SQL = """
SELECT
  DATE AS date_raw,
  DocumentIdentifier AS url,
  SourceCommonName AS domain,
  REGEXP_EXTRACT(Extras, r'<PAGE_TITLE>(.*?)</PAGE_TITLE>') AS title,
  V2Organizations AS orgs,
  V2Tone AS tone
FROM `gdelt-bq.gdeltv2.gkg_partitioned`
WHERE _PARTITIONTIME >= TIMESTAMP(@start) AND _PARTITIONTIME < TIMESTAMP(@end)
  AND V2Organizations IS NOT NULL
  AND EXISTS (
    SELECT 1 FROM UNNEST(SPLIT(V2Organizations, ';')) AS o
    WHERE LOWER(REGEXP_REPLACE(o, r',[0-9]+$', '')) IN UNNEST(@aliases)
  )
"""

def month_ranges(start: str, end: str):
    """Yield (start_date, end_date_exclusive, tag) per month; `end` month is exclusive."""
    p, e = pd.Period(start, "M"), pd.Period(end, "M")
    while p < e:
        yield p.start_time.strftime("%Y-%m-%d"), (p + 1).start_time.strftime("%Y-%m-%d"), str(p)
        p += 1

def clean_frame(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if df.empty:
        return df.assign(date=pd.NaT).drop(columns=["date_raw"], errors="ignore")
    df["date"] = pd.to_datetime(df["date_raw"].astype(str), format="%Y%m%d%H%M%S", errors="coerce")
    df["title"] = df["title"].map(lambda t: html.unescape(t).strip() if isinstance(t, str) else None)
    df["tone"] = pd.to_numeric(df["tone"].astype("string").str.split(",").str[0], errors="coerce")
    return df.drop(columns=["date_raw"]).drop_duplicates("url").reset_index(drop=True)

def run_query(client, start: str, end: str, aliases: list[str], max_gb: float, dry_run: bool):
    """Returns (DataFrame | None, bytes_processed)."""
    from google.cloud import bigquery
    params = [bigquery.ScalarQueryParameter("start", "STRING", start),
              bigquery.ScalarQueryParameter("end", "STRING", end),
              bigquery.ArrayQueryParameter("aliases", "STRING", aliases)]
    if dry_run:
        job = client.query(SQL, job_config=bigquery.QueryJobConfig(
            query_parameters=params, dry_run=True, use_query_cache=False))
        return None, job.total_bytes_processed
    job = client.query(SQL, job_config=bigquery.QueryJobConfig(
        query_parameters=params, maximum_bytes_billed=int(max_gb * 1e9)))
    df = job.result().to_dataframe(create_bqstorage_client=False)
    return df, job.total_bytes_processed
