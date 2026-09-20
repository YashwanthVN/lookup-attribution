# Research Protocol (binding)

1. Metrics, baselines, and splits are defined BEFORE running. Changes go in "Deviations" below with date and reason.
2. Test set is frozen at G2 (hash recorded). Never used for tuning; final reporting only.
3. Every run logs via `RunLogger` to `results/logs/`. Failed and negative runs are kept.
4. Tables and figures are generated ONLY from logs by scripts in `experiments/`. No hand-typed numbers.
5. Stochastic components: >=5 seeds; report mean and 95% CI; paired tests for comparisons.
6. No simulated or synthetic outcome data anywhere in results.
7. Splits are temporal; no leakage; LLM knowledge cutoff noted.
8. Human labels: 2 annotators, report Cohen's kappa.
9. Data provenance and licenses recorded in a data manifest.
10. Gold peer labels (Yahoo `industry`) are NEVER a model or baseline input; `sector`/`industry` are excluded from features.
11. Event = |z| >= 2.5 on market-adjusted return with lagged rolling beta. Test window is frozen via data/splits.json; changing it requires --refreeze plus a Deviation entry.
12. Synthetic data is allowed ONLY in unit tests of code correctness, never in reported results.

## G3a pre-registration (fixed before running)
- Task: rank the other 499 companies per target; gold = same Yahoo industry; singleton industries excluded (474 targets).
- Primary metric: macro (per-industry) nDCG@10. Secondary: Hit@10, MRR, R-precision, micro averages, group-size strata.
- Systems: random, nse_industry, bm25, dense (all-MiniLM-L6-v2), return_corr (Spearman on abnormal returns, train window only), hybrid_rrf. Default hyperparameters; NO tuning on gold labels.
- 5 tie-break seeds; 95% bootstrap CIs (industries for macro, companies for micro).
- Company split by SHA-256(ISIN), 60/20/20. Trained models use train companies only and are compared on the test subset.
- cluster_day = day with >=30 events (defined before inspecting attribution results). Primary attribution evaluation excludes cluster-day events; sensitivity analysis includes them.

## Deviations
(none yet)

## Run notes
- g1_collect_news-20260920-150130-2060a5: pre-instrumentation collector (no error notes), interrupted at 68/500. Zero counts include silent HTTP 429s; NOT valid coverage evidence.
- g1_collect_news-20260920-162844-5c34e1: 5-company smoke test: 2x HTTP 429, 2x empty, 1x "phrase too short" (query "ACC"). GDELT DOC unreliable from this network.
- g1_build_data-20260920-164709-5c8213: reference build (500/500 on .NS), run on a dirty tree; re-run from a clean commit before freezing splits.

## Known limitations (for the paper)
- Universe = current Nifty 500 constituents (survivorship / look-ahead in membership).
- 41 recent listings have <500 price days; 14 have <250.
- Index has 1,158 trading days vs ~1,168 for stocks; returns are computed on common dates only.
- News linked to companies by name string (noisy, short/generic names fail).
- News linked by exact GKG organization-name match against aliases (precision-first; recall limited by alias coverage; ambiguous aliases, e.g. "acc" also = Asian Cricket Council, are flagged, not dropped). Headlines only; GDELT is a third-party corpus, so store titles+URLs for research only and cite GDELT.
- Yahoo industry is derived from business descriptions; text baselines share provenance with the gold label.