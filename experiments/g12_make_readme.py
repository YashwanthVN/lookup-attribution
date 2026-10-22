"""Regenerate the results block of README.md from results/tables (no hand-typed numbers).
  uv run python experiments/g12_make_readme.py"""
from pathlib import Path

import pandas as pd

from lookup.common.release import results_block, splice_block

block = results_block(pd.read_csv("results/tables/g6_test_results.csv"), pd.read_csv("results/tables/g6_test_contrasts.csv"),
                      pd.read_csv("results/tables/g7_summary_P2.csv"))
p = Path("README.md")
raw = p.read_bytes().decode("utf-8")
nl = "\r\n" if "\r\n" in raw else "\n"
p.write_bytes(splice_block(raw.replace("\r\n", "\n"), block).replace("\n", nl).encode("utf-8"))
print("README.md results block regenerated from results/tables.")