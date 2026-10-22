import numpy as np
import pandas as pd
import pytest

from lookup.common.release import (START, END, build_manifest, extract_block, parse_manifest, readme_in_sync, results_block,
                                   scan_secrets, splice_block, verify_manifest)


def _tables():
    r = pd.DataFrame({"system": ["attention", "mean_pool", "majority"], "hidden": [8, 8, 0], "bal_acc": [.6, .64, .5],
                      "ci_lo": [.52, .56, .5], "ci_hi": [.68, .72, .5]})
    c = pd.DataFrame({"contrast": ["attention - mean_pool (h8)"], "role": ["primary"], "diff": [-.04], "ci_lo": [-.113], "ci_hi": [.033]})
    g = pd.DataFrame({"system": ["bm25", "dense", "bm25"], "metric": ["ndcg@3", "ndcg@3", "mrr"], "mean": [.88, .95, .87],
                      "lo": [.84, .91, .8], "hi": [.93, .98, .9], "n_events": [130] * 3})
    return r, c, g


def test_manifest_roundtrip_detects_change_and_missing(tmp_path):
    (tmp_path / "a.json").write_text("x"); (tmp_path / "b.csv").write_text("y")
    m = build_manifest(tmp_path, ["b.csv", "a.json"])
    assert list(parse_manifest(m)) == ["a.json", "b.csv"] and verify_manifest(tmp_path, m) == []
    (tmp_path / "a.json").write_text("changed"); (tmp_path / "b.csv").unlink()
    assert sorted(verify_manifest(tmp_path, m)) == ["hash changed: a.json", "missing: b.csv"]
    with pytest.raises(FileNotFoundError):
        build_manifest(tmp_path, ["nope"])
    with pytest.raises(ValueError):
        parse_manifest("short  file")


def test_results_block_numbers_come_from_tables_and_are_formatted():
    b = results_block(*_tables())
    assert "0.600 [0.520, 0.680]" in b and "-0.040 [-0.113, 0.033]" in b and "130 test events" in b
    assert b.index("dense") < b.index("bm25")                       # sorted by nDCG desc
    assert "mrr" not in b.lower() and "| majority | - |" in b


def test_results_block_fails_loudly_on_schema_or_missing_primary():
    r, c, g = _tables()
    with pytest.raises(ValueError):
        results_block(r.drop(columns=["ci_lo"]), c, g)
    with pytest.raises(ValueError):
        results_block(r, c.assign(role="secondary"), g)


def test_splice_is_idempotent_and_detects_drift():
    readme = f"top\n{START}\nold\n{END}\nbottom\n"
    b = results_block(*_tables())
    once = splice_block(readme, b)
    assert splice_block(once, b) == once and once.startswith("top") and once.endswith("bottom\n")
    assert readme_in_sync(once, b) and not readme_in_sync(once.replace("0.600", "0.601"), b)
    assert extract_block(once) == b.strip()
    with pytest.raises(ValueError):
        splice_block("no markers", b)
    with pytest.raises(ValueError):
        splice_block(f"{END}\n{START}", b)


def test_secret_scan_flags_keys_and_ignores_clean_files(tmp_path):
    (tmp_path / "ok.py").write_text("x = 1\nGEMINI_API_KEY = os.environ['GEMINI_API_KEY']\n")
    (tmp_path / "bad.py").write_text("k = 'AIza" + "A" * 35 + "'\n")
    (tmp_path / "bad2.yaml").write_text("api_key: \"abcdefghijklmnop1234\"\n")
    (tmp_path / "data.bin").write_bytes(b"AIza" + b"A" * 35)
    hits = scan_secrets(tmp_path, ["ok.py", "bad.py", "bad2.yaml", "data.bin", "gone.py"])
    assert hits == ["bad.py:1", "bad2.yaml:1"]