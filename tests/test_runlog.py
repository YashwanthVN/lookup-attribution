import json
from lookup.common.runlog import RunLogger


def test_runlog_writes_meta_and_metric(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rl = RunLogger("t", {"a": 1}, seed=0)
    rl.metric("acc", 0.5)
    lines = [json.loads(x) for x in rl.path.read_text().splitlines()]
    assert lines[0]["type"] == "meta" and lines[0]["seed"] == 0
    assert lines[1]["name"] == "acc" and lines[1]["value"] == 0.5