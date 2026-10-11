"""G8 step 1: the evidence each retrieval condition hands the generator -- top-k (k=3) P2 candidates per event from the EXISTING
G3b rankings (random, bm25, cross_encoder) for DEV and TEST events, plus the events table (company, date, abnormal return).
No model is called and no new judging happens. The attention condition is added later (test only) by g8_evidence_attention.py.
Run: uv run python experiments/g8_evidence.py"""
import pandas as pd
import yaml

from lookup.common.runlog import RunLogger
from lookup.data.manifest import update_manifest
from lookup.data.universe import clean_name
from lookup.explain.evidence import condition_evidence, events_table

cfg = yaml.safe_load(open("configs/base.yaml", encoding="utf-8"))
gc = cfg["g8"]
log = RunLogger("g8_evidence", gc, cfg["seed"])
K = gc["k"]
CONDITIONS = {"random": "random", "bm25": "bm25", "cross_encoder": "cross_encoder"}

g6 = pd.read_parquet("data/processed/g6_events.parquet")
g3b_ev = pd.read_parquet("data/processed/g3b_events.parquet")
pool = pd.read_parquet("data/processed/g3b_pool.parquet")
rankings = pd.read_parquet("data/processed/g3b_rankings.parquet")
prof = pd.read_parquet("data/processed/profiles.parquet", columns=["isin", "name"]).set_index("isin")
names = prof["name"].map(clean_name).to_dict()

ev = events_table(g6[g6["split"].isin(["dev", "test"])], names)
if set(ev["event_id"]) != set(g3b_ev["event_id"]):
    raise SystemExit("gate FAILED: G6 dev/test events differ from the G3b events (the pools must coincide).")
jr = pd.read_parquet("data/processed/g3b_judge_test_results.parquet")
if set(ev.loc[ev["split"] == "test", "event_id"]) != set(jr.loc[jr["ok"], "event_id"]):
    raise SystemExit("gate FAILED: test events are not exactly the judged events.")
print(f"events: dev {int((ev['split'] == 'dev').sum())}, test {int((ev['split'] == 'test').sum())}; abnormal return range "
      f"{100 * ev['ar'].min():+.1f}% .. {100 * ev['ar'].max():+.1f}%")

evid = condition_evidence(rankings, pool, CONDITIONS, K)
evid = evid.merge(ev[["event_id", "split"]].rename(columns={"split": "split_ev"}), on="event_id")
if (evid["split"] != evid["split_ev"]).any():
    raise SystemExit("gate FAILED: evidence split disagrees with the events table.")
evid = evid.drop(columns="split_ev")
pool_size = pool.drop_duplicates(["event_id", "link_isin", "url"]).groupby("event_id").size()
need = pd.DataFrame({"event_id": ev["event_id"], "expected": ev["event_id"].map(lambda e: min(K, int(pool_size[e])))})
have = evid.groupby(["condition", "event_id"]).size().rename("have").reset_index().merge(need, on="event_id")
if (have["have"] != have["expected"]).any():
    raise SystemExit("gate FAILED: some (condition, event) pairs do not have min(k, pool size) evidence items.")
print("gate passed: every (condition, event) has min(k, pool size) evidence items from the existing G3b rankings\n")

summ = evid.groupby(["split", "condition"]).agg(events=("event_id", "nunique"), items=("url", "size"), own_share=("kind", lambda s: float((s == "own").mean()))).reset_index()
pd.set_option("display.width", 200)
print(summ.round(3).to_string(index=False))
for r in summ.itertuples():
    log.metric(f"{r.split}.{r.condition}.own_share", r.own_share, events=int(r.events))

ev.to_parquet("data/processed/g8_events.parquet", index=False)
evid.to_parquet("data/processed/g8_evidence.parquet", index=False)
today = pd.Timestamp.today().date().isoformat()
update_manifest("data/manifest.json", {
    "data/processed/g8_events.parquet": {"source": "derived: G8 events (company, date, abnormal return), dev+test", "retrieved": today},
    "data/processed/g8_evidence.parquet": {"source": f"derived: G8 top-{K} P2 evidence per baseline condition (existing G3b rankings)", "retrieved": today}})
print("\nWrote data/processed/g8_events.parquet and g8_evidence.parquet")