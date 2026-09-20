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

## Deviations
(none yet)