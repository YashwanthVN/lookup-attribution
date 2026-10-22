"""G12 release gate. Nothing is declared releasable unless every check passes.
  uv run python experiments/g12_release_check.py --write-manifest   # once, after the final results are committed
  uv run python experiments/g12_release_check.py                    # the gate
Checks: clean working tree; required tags exist; frozen artifacts + result tables match results/MANIFEST.sha256;
README results block equals what results/tables say; no secret-looking strings in tracked files; LICENSE and CITATION.cff exist;
the full test suite passes (run separately: uv run pytest -q -- this script prints the reminder, it does not shell out to it)."""
import argparse
import subprocess
from pathlib import Path

import pandas as pd

from lookup.common.release import FROZEN, build_manifest, readme_in_sync, results_block, scan_secrets, verify_manifest

TAGS = ["g6-pools", "g6-narrative", "g6-dataset", "g6-config", "g6-train", "g6-test", "g7", "g10", "g10b", "g8-g9", "g9-direction"]
ap = argparse.ArgumentParser()
ap.add_argument("--write-manifest", action="store_true")
args = ap.parse_args()


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True, encoding="utf-8")


tables = sorted(str(p).replace("\\", "/") for p in Path("results/tables").glob("*.csv"))
manifest_files = FROZEN + tables + ["PROTOCOL.md", "configs/base.yaml"]
M = Path("results/MANIFEST.sha256")
if args.write_manifest:
    M.write_text(build_manifest(".", manifest_files), encoding="utf-8", newline="\n")
    raise SystemExit(f"wrote {M} ({len(manifest_files)} files). Commit it, then run the gate.")

fails = []
if git("status", "--porcelain").stdout.strip():
    fails.append("working tree is not clean")
fails += [f"tag missing: {t}" for t in TAGS if git("rev-parse", "-q", "--verify", f"refs/tags/{t}").returncode != 0]
if not M.exists():
    fails.append("results/MANIFEST.sha256 missing (run with --write-manifest)")
else:
    fails += verify_manifest(".", M.read_text(encoding="utf-8"))
block = results_block(pd.read_csv("results/tables/g6_test_results.csv"), pd.read_csv("results/tables/g6_test_contrasts.csv"),
                      pd.read_csv("results/tables/g7_summary_P2.csv"))
if not readme_in_sync(Path("README.md").read_text(encoding="utf-8").replace("\r\n", "\n"), block):
    fails.append("README results block is out of sync with results/tables (run experiments/g12_make_readme.py)")
tracked = git("ls-files").stdout.split()
fails += [f"secret-looking string at {h}" for h in scan_secrets(".", tracked)]
fails += [f"missing file: {f}" for f in ("LICENSE", "CITATION.cff") if not Path(f).exists()]
if Path("CITATION.cff").exists() and "<" in Path("CITATION.cff").read_text(encoding="utf-8"):
    fails.append("CITATION.cff still has <placeholder> fields")
if fails:
    raise SystemExit("RELEASE GATE FAILED:\n  " + "\n  ".join(fails))
print("release gate passed. Also run: uv run pytest -q  (must be all green) before tagging g12-release.")