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

## G3b-0 pre-registration (fixed before labeling)
- Keep rule: english (>=90% ASCII title chars) AND earliest of its near-duplicate cluster (same company + normalized title, chained within 3 days) AND linked to <5 companies AND (alias not ambiguous OR India context in title/domain).
- Audit: 200 links (100 ambiguous-alias, 100 other), sampled from ALL links (before filtering), labeled BLIND to filter flags, title only.
- Labels: 1 = headline is about THIS Indian listed company; 0 = not (foreign parent, namesake, roundup, unrelated); ? = cannot tell (reported, excluded from precision).
- Second annotator labels the first 50 rows independently; report Cohen's kappa.
- Report: Wilson 95% CIs per stratum, population-weighted precision (raw vs kept), share of true links the filter retains.
- Decision rule: proceed if population-weighted kept precision >= 0.80 AND filter retains >= 50% of true links; otherwise revise rules/aliases once, logged as a Deviation.

## G3b-0 v2 pre-registration (fixed before audit 2)
- Link only if the alias phrase appears IN THE TITLE. keep = in_title AND english AND earliest of near-duplicate cluster AND title-linked to <5 companies AND (not restricted OR India context). restricted = ambiguous alias OR global namesake (India-context rate <0.25 over >=100 title links).
- Audit 2: fresh sample, 100 restricted + 100 unrestricted title-mention links, blind. Labels: 1 = headline is about THIS company itself (named, or unmistakable short name/abbreviation); g = group/parent/founder-level headline where the company is one member; 0 = not about it (foreign parent/namesake, market wrap, unrelated); ? = cannot tell. Precision counts label 1 only. Second annotator labels the first 100 rows; report raw agreement and kappa.
- Same decision rule: population-weighted kept precision >= 0.80 AND retention of label-1 links >= 0.50.
- Report event coverage (share of events with a kept link dated t-1..t), excluding cluster days (>=30 events/day) and news-gap days.

## Labeling clarifications for audit 2 (written during labeling, before scoring; no outcomes consulted)
- Label relative to the sheet's `company` column only, from the title alone.
- 1 = the headline makes a claim specific to that company as a business (event, result, action, number, ranking, statement, opinion, or a transaction it is party to). Substitution test: if swapping in a random other company leaves the headline equally true/meaningful, it is NOT specific.
- 0 = list/wrap/movers/"stocks to buy/watch/in focus" headlines with no company-specific claim; sector-move headlines naming the company as one example; company named only as source (e.g. brokerage) or background; sports/culture/person/product namesakes; foreign parent or namesake.
- g = group/parent/founder-level headline not specific to this company.
- Topic-agnostic: salaries, governance, legal, brokerage views count as 1 if specific to the company. Materiality for price moves is judged later (G3b), not here.
- Non-English: label by content if readable, else `?`. `?` is used sparingly (excluded from precision).
- The second annotator uses identical rules.
## G5 pre-registration (fixed before running)
- Inputs: one snapshot at the first trading day after train_end (prices/edges from the train window only); no labels as inputs.
- Train on TRAIN companies only (SHA-256(ISIN) split); early stop on DEV micro nDCG@10 with candidates excluding test companies; evaluate TEST once.
- Systems: mlp (no graph); nnconv (plain, 2x NNConv, mean aggregation); nnconv_res (same with skip connections). Same features, loss, seeds. Baselines from G3a on the same test targets (supervised vs unsupervised, labeled as such).
- Primary graph model = nnconv_res, chosen from a SYNTHETIC-graph diagnostic before any real G5 run (plain NNConv collapses on noisy graphs when trained on few nodes). Primary contrasts: nnconv_res-mlp and nnconv_res-bm25 (paired bootstrap over industries, 95% CI). Secondary: nnconv-mlp, nnconv_res-nnconv, mlp-bm25.
## G3b pre-registration (fixed before any system is run or any article is judged)
- Task: for an eligible event (company, trading day t; cluster-day and news-gap-day events excluded), rank the candidate headlines available before open_t by how likely they explain the move.
- Candidates: primary-corpus links timestamped in (open_t - W, open_t]. P1 = the company's own links (primary pool). P2 = P1 plus links about its kNN neighbours (distractors; secondary). W = the shortest of {overnight, 72h, 7d} with >=100 TEST events having >=2 own candidates, else 7d.
- Eval set: test events with >=2 own candidates in W. Dev events (same rule) are used only to develop the judge prompt.
- Query (identical text for BM25, dense, cross-encoder): "{company name}. {first 300 characters of business summary}". No outcome information in any query.
- Systems: random (floor), recency (newest first), BM25, dense (all-MiniLM-L6-v2), cross-encoder (cross-encoder/ms-marco-MiniLM-L-6-v2). Default settings, no tuning.
- Relevance is JUDGED, not inferred from linking. Pool = union of each system's top-3 (P1). Judge = Gemini with a prompt frozen on dev events before any test pair is judged; it sees company, headline, source, hours before open, and the move's sign and size (systems never see these). You label 100 random judged test pairs blind; report raw agreement and kappa; if kappa < 0.6 the judge is not used.
- Metrics on P1: nDCG@3 (primary), MRR, Hit@1; P2 secondary. Paired bootstrap over events, 95% CI. Ties broken randomly.
- No change to window, query, candidate sets, or judge prompt after any test-event judgment is seen.

## G6 + G10 pre-registration (fixed before any model code)

### Task framing
G6 is ATTRIBUTION, not forecasting: given a company c and a day t already known to be an event day
(|z| >= 2.5, from the frozen G2 split), predict the SIGN of that day's abnormal return (sign(ar), equivalently
sign(z)) from the pre-open P2 candidate pool (own + same-industry-neighbor headlines, the same pool built and
judged in G3b). This is NOT return-magnitude forecasting and NOT event detection -- both were considered and
rejected: magnitude regression from a handful of headlines is a near-impossible task in the literature and
would produce near-random attention by construction, poisoning G10 before it starts; event detection doesn't
match the project's "explain a known move" framing established since the interview-prep discussion.

### Prerequisites (infrastructure, run before any model training)
- G5 must be re-fit ONE more time with IDENTICAL hyperparameters/seeds to what is already reported, this time
  persisting the trained model weights (torch.save) so G6 can forward-pass nnconv_res at arbitrary snapshot
  dates. This does not change any already-reported G5 number.
- Train-split P2 candidate pools must be built using the exact G3b pool-building logic, applied to TRAIN dates,
  using the FROZEN W*=h72 window (not re-derived from train-event counts). The resulting train-eligible-event
  count (own >= 2 in h72) will be reported before any model is trained.
- DECISION RULE: if train-eligible-event count < 150, this is logged as a Known Limitation on the model's
  data-constrained parameter budget; we proceed with an even smaller attention head (fewer hidden units) rather
  than loosen the eligibility criterion post-hoc.

### Data and splits
- Eligible event set = IDENTICAL definition to G3b: events with >= 2 "own" candidates in the h72 pre-open
  window, on non-cluster-day, non-gap-day dates.
- Split = the event's date under G2's FROZEN split (data/splits.json), i.e. temporal, not the company-level
  SHA256(ISIN) split used in G5. Test set = the SAME 130 events already judged in G3b (no new judging needed
  for the alignment check or G7 reuse below).
- Company query embeddings: G5's frozen nnconv_res weights, forward-passed on G4's snapshot(t) for the EVENT'S
  OWN date t. Never a single static snapshot (leakage-unsafe, see above).
- Candidate item embeddings: G4/G3b's existing MiniLM title embeddings, reused (not retrained).
- Permitted input features per candidate: title embedding, hours-before-open (normalized). FORBIDDEN:
  own/nbr pool membership as an explicit feature -- this would let attention trivially learn "always attend to
  own, ignore nbr" without learning anything about genuine content relevance, making the G10 validity claim
  circular. The model must infer relevance from content and timing alone.

### Model
- GATv2-style scoring: score_i = a^T LeakyReLU(W_q q_c + W_k [emb_i ; hours_i]), softmax over the event's
  candidate set -> attention-weighted sum -> small MLP -> sigmoid -> P(positive return).
- Text and structural encoders stay FROZEN (reused from G4/G5); only the attention scorer + head are trained.
  Hidden width kept small (<=16) given the train-set size constraint above.
- Class balance (train/dev/test) is reported before training. If it deviates from 50/50 by more than 10 points,
  class-weighted BCE loss is used and BALANCED accuracy becomes the primary metric instead of raw accuracy --
  decided now, not after seeing results.
- Training: Adam, full-batch (given small N), early stopping on DEV balanced/accuracy, 5 seeds, patience and
  LR fixed in configs/base.yaml before any test-set evaluation.

### G6 baselines (the ablation line from the original plan: "random and gradient baselines")
- mean-pool (no attention): uniform averaging of candidate embeddings instead of learned attention -- isolates
  whether ATTENTION specifically adds value, vs. just having the candidates as input at all.
- random-attention: attention weights drawn randomly (untrained) -- establishes the floor.
- majority-class: always predict the majority class.
- PRIMARY metric: balanced accuracy (or accuracy, per the class-balance rule above) on TEST events, bootstrap
  95% CI over events, 5 seeds. PRIMARY contrast: trained-attention vs. mean-pool, paired bootstrap. Secondary:
  vs. random-attention, vs. majority-class.

### G7 reuse (no new pipeline)
Rank each test event's P2 candidates by the trained model's attention weight; score with the EXISTING
event_metrics() against the EXISTING G3b judged relevance labels, on the SAME 130 test events. Compare against
G3b's already-reported bm25/dense/cross_encoder/recency/random via the SAME paired_diff_events() machinery.
PRIMARY contrast: attention-ranking vs. cross_encoder (strongest text baseline) and vs. dense (closest
architecturally). This is descriptive of retrieval quality, not of attribution validity (see G10 below for why
these are different claims).

### G10: attribution validity (two independent checks -- neither alone is sufficient)

**Check 1 -- functional (counterfactual masking).** For each test event, using the trained model:
- Fidelity+ (sufficiency): keep ONLY the top-K attended candidates (others replaced with the batch-mean
  embedding, not zero, to avoid a trivial distributional-shift artifact), re-run, measure accuracy retained
  vs. the full-candidate-set accuracy. Compare against keeping RANDOM-K candidates (same K, averaged over 20
  independent random draws per event).
- Fidelity- (necessity): mask ONLY the top-K attended candidates (mean-substituted), keep the rest, measure
  the accuracy DROP vs. full-candidate-set accuracy. Compare against masking RANDOM-K (same averaging).
- K=1 is PRIMARY (cleanest interpretation); K=2 is a secondary check.
- Also computed for a GRADIENT-SALIENCY ranking (input-gradient magnitude on the trained model) instead of
  attention, to test whether attention-based and gradient-based rankings agree and whether either carries real
  information -- this is the direct empirical answer to the "attention is not explanation" critique (Jain &
  Wallace) raised in this project's interview-prep discussion, rather than an assertion either way.
- Statistics: paired bootstrap over test events, 95% CI, across the same 5 trained-model seeds from G6.

**Check 2 -- alignment (independent judgment).** AUC of attention weight as a predictor of the G3b judge's
binary relevance label, pooled over (event, candidate) test pairs. Compared against the same AUC computed from
BM25/dense/cross-encoder scores. NOTE: this substantially overlaps with G7's retrieval-quality evaluation above
-- it is not a fully independent test. The functionally distinct, more important evidence for "attribution
validity" specifically is Check 1, because a model could rank judge-relevant items highly via attention while
that attention does nothing functionally different from uniform pooling for the model's OWN prediction --
Check 1 is what would catch that; Check 2 alone would not.

### Claims this goal will and will not make
- WILL claim, if supported: attention is functionally load-bearing for the model's own prediction (Check 1),
  and/or attention correlates with independently judged relevance (Check 2) -- each reported and stood on its
  own regardless of the other's outcome.
- WILL NOT claim: that attention "causally identifies" the true driver of a price move. Attention remains
  correlational; the defensible claim is "evidence-weighted attribution, validated functionally and against
  independent judgment," not causal identification.
- Null or negative results (masking shows no difference from random; accuracy barely above chance) are
  reported as legitimate findings, not hidden or re-run until they look better.

## G6 + G10 pre-registration (fixed before any model code)

### Task framing
G6 is ATTRIBUTION, not forecasting: given a company c and a day t already known to be an event day
(|z| >= 2.5, from the frozen G2 split), predict the SIGN of that day's abnormal return (sign(ar), equivalently
sign(z)) from the pre-open P2 candidate pool (own + same-industry-neighbor headlines, the same pool built and
judged in G3b). This is NOT return-magnitude forecasting and NOT event detection.

### Prerequisites (infrastructure, run before any model training)
- G5 must be re-fit ONE more time with IDENTICAL hyperparameters/seeds to what is already reported, this time
  persisting the trained model weights (torch.save) so G6 can forward-pass nnconv_res at arbitrary snapshot
  dates. This does not change any already-reported G5 number.
- Train-split P2 candidate pools must be built using the exact G3b pool-building logic, applied to TRAIN dates,
  using the FROZEN W*=h72 window. The resulting train-eligible-event count (own >= 2 in h72) will be reported
  before any model is trained.
- DECISION RULE: if train-eligible-event count < 150, this is logged as a Known Limitation on the model's
  data-constrained parameter budget; we proceed with an even smaller attention head (fewer hidden units) rather
  than loosen the eligibility criterion post-hoc.

### Data and splits
- Eligible event set = IDENTICAL definition to G3b: events with >= 2 "own" candidates in the h72 pre-open
  window, on non-cluster-day, non-gap-day dates.
- Split = the event's date under G2's FROZEN split (data/splits.json). Test set = the SAME 130 events already
  judged in G3b.
- Company query embeddings: G5's frozen nnconv_res weights, forward-passed on G4's snapshot(t) for the EVENT'S
  OWN date t.
- Candidate item embeddings: G4/G3b's existing MiniLM title embeddings, reused (not retrained).
- Permitted input features per candidate: title embedding, hours-before-open (normalized). FORBIDDEN:
  own/nbr pool membership as an explicit feature.

### Model
- GATv2-style scoring: score_i = a^T LeakyReLU(W_q q_c + W_k [emb_i ; hours_i]), softmax over candidate set ->
  attention-weighted sum -> small MLP -> sigmoid -> P(positive return).
- Text and structural encoders stay FROZEN; only the attention scorer + head are trained.
- Class balance is reported before training. If deviation > 10% from 50/50, class-weighted BCE is used.
- Training: Adam, full-batch, early stopping on DEV, 5 seeds.

### G6 baselines
- mean-pool (no attention)
- random-attention
- majority-class

### G7 reuse
Rank P2 candidates by attention weight; score with event_metrics() against G3b test ground truth.

### G10: attribution validity
- Check 1 (Functional / Counterfactual Masking): Fidelity+ (sufficiency) and Fidelity- (necessity) with
  mean-substituted ablations at K=1 and K=2 vs. random masking and gradient saliency.
- Check 2 (Alignment): AUC of attention weight predicting binary judge relevance.

## G6 pool build: results and decisions (recorded after the run, before any model code)
- Source: results/logs/g6_pools/g6_pools-20260929-130223-9b6c20.jsonl and results/tables/g6_pool_summary.csv. Frozen window h72; the dev/test pools reproduced the frozen G3b pools exactly (reproduction gate passed).
- Eligible events: train 275, dev 104, test 130 (test = the same 130 events judged in G3b).
- Size rule (train-eligible < 150): NOT triggered.
- Balance rule: TRIGGERED. Positive rate among eligible events: train 0.680 (18.0 pts from 50/50), dev 0.625 (12.5 pts), test 0.500. Read as absolute percentage points; under the relative reading (5 pts) it also triggers, so both readings agree. Class-weighted BCE; balanced accuracy primary (extension to all splits is recorded under Deviations).
- Selection check: the share of considered events that are eligible is 0.078 for negative-sign and 0.048 for positive-sign events.
- Headline overlap between the train pools and the dev/test pools: 0.000.

## G6 dataset assembly: results (recorded after the run, before any training)
- Source: results/logs/g6_dataset/g6_dataset-20261007-100655-b5d7c9.jsonl and results/tables/g6_dataset_summary.csv; code in experiments/g6_dataset.py and src/lookup/models/narrative_data.py (commit 0458693, tag g6-dataset).
- Gates passed on real data: (1) the checkpoint sha256 matches the one logged by the verified g5b run; (2) the checkpoint, forwarded on its own snapshot, reproduces the logged G5 dev nDCG@10; (3) all 8,767 pool rows map to a cached MiniLM embedding of the identical title; (4) counts, labels, own/nbr bookkeeping, absence of post-open headlines, and train-only normalization all check out.
- 509 events (275/104/130). Items = [384-d title embedding ; standardized hours_before_open] (385-d); q = 32-d. The hours normalization is fit on train rows only (mean 36.937 h, std 21.156 h). own/nbr membership, tone and domain are not model inputs.
- Frozen-encoder queries: 341 snapshots (one per unique event date). Mean cosine between one company's query embeddings at different event dates is 0.970, versus 0.029 between different companies: the structural query is nearly static over time.

## G6 training configuration (fixed before any training run; the commit introducing this section together with the `g6_train` block in configs/base.yaml is the lock)
- Policy: ONE a-priori configuration; no hyperparameter search, no tuning on dev or test. The values were chosen before any model was trained on this data. The attention model and both baselines (mean-pool, random-attention) use identical values, so contrasts isolate the scoring mechanism.
- Values (configs/base.yaml, `g6_train`): seeds 0, 1, 2, 3, 4; hidden 8; dropout 0.0; Adam lr 0.01, weight decay 0.001; max epochs 300; evaluation every 5 epochs; patience 10 evaluations; 2000 bootstrap resamples.
- Width: the primary hidden width is 8 (about 6.4k trainable parameters in the attention model and about 3.1k in each baseline head), chosen because N_train = 275. hidden = 16 (about 12.9k / 6.2k parameters) is a pre-declared sensitivity analysis, reported alongside and never used for selection. No dropout: attention-weight dropout exists only in the attention model and would confound its contrast with the baselines.
- Training: Adam, full-batch, class-weighted BCE (pos_weight = n_negative / n_positive on the train events), early stopping on DEV balanced accuracy (threshold 0.5 on the sigmoid), the earliest best epoch kept. Dev scores of the selected epoch are optimistic by construction and are labeled as such.
- Convergence rule (pre-declared): if any model/seed has its best epoch at the maximum epoch (not converged), ALL models and seeds are re-run once with the maximum epoch doubled; both runs are reported and nothing else changes.
- Statistics: per system, the seed-mean TEST balanced accuracy, with a 95% percentile-bootstrap CI over TEST events. Each resample draws events once, applies the same draw to every seed's predictions, and averages over seeds. Paired contrasts (primary: attention minus mean-pool; secondary: versus random-attention and versus majority-class) use the SAME resamples. Seed-to-seed spread is reported separately. The majority-class baseline predicts the train majority class (positive), so its balanced accuracy is exactly 0.5.
- Test discipline: the training script reads only train and dev records and saves best-dev-epoch weights; TEST is evaluated by a separate script, once, after those weights are saved. No configuration change after that point.

## Deviations
- G3b-0 rule v1 FAILED its pre-registered decision rule: population-weighted kept precision 0.256 (< 0.80); kept, all 15/60 (95% CI 0.16-0.37); true links retained 65%. Cause: body-level GKG org matches vs. headline-only retrieval, plus global-namesake aliases. Revising ONCE to v2 (title-mention linking). If v2 fails, no further rule tweaks: change method instead of tuning on audit labels.
- news-gap detector (29-day median) missed the June 2025 outage; replaced with 181-day baseline, threshold 0.1. Events on gap days are excluded from news-based evaluation.
- G3b-0 rule v2 FAILED its pre-registered rule: population-weighted kept precision 0.769 (< 0.80; approx 95% CI 0.69-0.85, kept unrestricted 67/83, kept restricted 9/15; kappa 0.892, agreement 94.5%, n=128). Audit 2 is NOT re-scored. The 0.80 point threshold had no power analysis (a true 0.80 passes ~55% of the time at n~100).
- Method change (pre-declared): primary news corpus = keep AND NOT restricted; restricted-alias links are sensitivity-only. Selected after seeing audit-2 labels, so its 0.807 is optimistic. Confirmatory audit 3 on the FINAL corpus: 200 random links, blind, 2nd annotator on 100, accept iff Wilson 95% lower bound >= 0.70 (registered before any audit-3 label exists).
- Coverage: ~12-16% of events have a kept link dated t-1..t (test ~339 eligible events with news). G3b will judge ALL eligible test events with news instead of a 300-event sample.
- G3b-0 date-window coverage is superseded by G4's leakage-safe figures (primary news, eligible events): overnight window test 163/2091 (7.8%), dev 128/1933 (6.6%), train 364/5080 (7.2%); 72h pre-open test 250 (12.0%). ~45-46% of events counted as covered under the date window relied on same-day news only.
- G3b will judge ALL eligible test events with overnight news (n=163); the 72h pre-open window (n=250) is a sensitivity analysis. Same-day intraday news is a separately labeled, contamination-prone sensitivity analysis.
- Attribution claims are restricted to events with >=2 candidate news items (counts from G4b).
- G5 design revised BEFORE the first real run: added nnconv_res and made it the primary graph model after a synthetic edge-noise diagnostic (plain NNConv 0.42 vs skip 0.73 dev nDCG@10 at 60% random edges).
- G3b plan changed from "judge all 163 test events with overnight news" to the rule above, because events with a single candidate cannot discriminate rankers (G4b: median own-company candidates = 0; own>=2 in 7d for 204 test events).
- G6 balance rule extended beyond its literal text: dev also exceeds the +/-10pt threshold (12.5pts, not just
  train's 18.0pts). Decision: balanced accuracy / class-weighted BCE applied consistently across ALL splits
  (train loss weighting, dev model-selection metric, test primary metric), not just gated on train.
- G6 pool-size distribution is heavily right-skewed (median pool 9-13.5 events per split, p90 27-46, max 144; an earlier draft of this entry said ~8-11 before the dataset table existed -- figures from results/tables/g6_dataset_summary.csv and g6_pool_summary.csv). Decision: no
  artificial cap on the P2 pool; attention runs over the full own+nbr set per event; training loop is
  per-event/unbatched (N=275 train events makes padding/batching unnecessary complexity).
- PROTOCOL.md contains two blocks titled "G6 + G10 pre-registration"; both were committed together in b7f21d3 before any model code. The FULL version governs. The condensed copy's "deviation > 10% from 50/50" is read as 10 percentage points, as in the full version and the balance-rule entry above. Both blocks are left unedited.

## G4 design (fixed before building)
- Snapshot(t) contains only information available before day t's market open (09:15 IST = 03:45 UTC): price features from closes strictly before t; correlation edges refreshed monthly from returns strictly before the refresh date; news timestamped in (open_t - 7d, open_t].
- Candidate explanation window for an event on day t = (previous trading day's close 15:30 IST, open_t]. Same-day intraday news is excluded (may report the move). Coverage figures computed with the date-level [t-1, t] window in G3b-0 are superseded by G4's overnight-window figures.
- Company features are price-derived only. Yahoo `info` fields (market cap, ratios) are today's values and are NOT used for historical snapshots.
- Gold industry labels are never features or edges; they are used only for descriptive homophily statistics.
- Known limitation: company text embeddings use today's business summaries (static).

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
- India-context proxy is crude; it flags some Indian companies (e.g., TVS Motor Company, Piramal Pharma) as global namesakes.
- G5: 84 evaluable test targets in 44 industries (wide CIs); supervised models vs unsupervised baselines; the Yahoo industry gold label is derived from business descriptions, so text baselines share its provenance. Skip connections made no difference on the real graph (nnconv_res - nnconv = +0.001).
- Alias matching can over-link when one company's full name is a substring of another's (e.g. "X Bank"
  inside "South X Bank"). Observed once in the test judge output (Indian Bank / South Indian Bank); the
  judge caught it downstream (relevant=0), so no reported number was affected. Not urgent to fix.
- G3b P1-pool saturation: eligible test events require >=2 own candidates in the 72h window, and pool_depth=3
  covers nearly all of them (median n_own=3). 89.2% of the 130 scored test events have >=2 of their (<=3)
  candidates independently judged relevant (mean n_pos=2.33), typically because a company's genuine news
  day is covered by multiple outlets. This compresses ALL systems' scores toward a ceiling (random hit@1
  = 0.892) and makes P1 nDCG@3/MRR/Hit@1 a weak discriminator between BM25/dense/cross-encoder (every
  pairwise CI among them straddles zero). The one robust finding from P1 is content-based ranking > recency
  (bm25/cross_encoder vs recency: CIs clear of zero on all 3 metrics). P1 numbers should be reported with
  this ceiling effect stated explicitly, not as evidence of ranker quality.

- The P1 saturation caveat above (many relevant items per event because pool coverage is high) applies to P1 only. P2 adds same-industry neighbor distractors and is not saturated, so P2 is the informative retrieval benchmark; see the g3b_p2 composition tables in results/tables/.
- G3b_p2_top3_composition pools 3 picks/event as if independent (descriptive only); a formal CI would bootstrap over events, consistent with every other reported metric.
- The raw |z|>=2.5 event population is skewed positive (pos_rate 0.76/0.71/0.67 across train/dev/test, before
  any news-coverage filtering); cause not investigated. News coverage itself correlates with return direction
  (negative-return events are ~1.6x more likely to have enough own-company coverage to be eligible), which
  pulls the eligible/covered subset back toward balance by test (0.500). This selection effect means the
  eligible set is not a random sample of all events -- it's the subset of events well-covered enough to explain.
- The G5 encoder was fit on the 2025-01-01 snapshot, but it is applied to snapshots from 2023 onward. For 2023â€“24 train events its weights were fit on later data. The G5 training signal was industry labels, not returns, so this shouldn't leak event outcomes. Dev and test events are unaffected.
- The g6_pools run log records -dirty, because the code was committed after the run. That code is in 9535aab unchanged.
- G6: pool membership (own vs nbr) is not a model input, but title embeddings together with a company query could let attention rediscover it. Attention mass on own versus nbr items will be reported descriptively and the G10 results read with this in mind.
- G6: with 130 test events the 95% half-width of a single accuracy near 50% is about 8.6 points, so only fairly large effects are separable from chance or from mean-pool.
- G6: the frozen-encoder query embeddings are nearly static across event dates (same-company cosine 0.970), so they act mostly as company-identity embeddings; per-date forward-passing guarantees leakage-safety more than it adds time-varying information.

## G6 training clarifications (recorded before any training run)
- If the pre-registered convergence rule fires, the run with the doubled epoch budget is the FINAL run (the one the one-shot test script evaluates); the first run is reported alongside. This clarifies the rule and does not change it.
- Random-attention draws its attention weights at evaluation time, with a fixed per-seed RNG (1000 + training seed) so every evaluation is reproducible. Its early-stopping epoch is chosen on noisy dev scores by construction; it is a floor baseline, not a tuned model.
- Evaluation-only dev diagnostic: mean attention mass on own items versus the own share of items, computed on DEV events only and reported descriptively. Own/nbr membership remains forbidden as a model input.
- There is ONE a-priori full training run. The script refuses a second one; re-running after seeing dev scores requires a logged Deviation. A one-seed 20-epoch smoke run on dev (logged as g6_train_smoke) validates the wiring first and is not used for any decision.

## G6 test evaluation clarifications (recorded before the test set is evaluated)
- The test set is evaluated ONCE by experiments/g6_test.py, from a clean git tree, after a rehearsal of the identical pipeline on DEV (--rehearse, which never loads test records). The script refuses a second real run.
- Contrasts reported (same bootstrap resamples; resampling seed = the global seed 42): PRIMARY attention minus mean-pool at hidden 8; SECONDARY attention minus random-attention and attention minus majority at hidden 8; the same three at hidden 16 are SENSITIVITY. No other contrasts are pre-registered.
- A resample lacking either class would be NaN and excluded from the percentiles; the count is reported.
- Per-event test probabilities for every checkpoint are saved (results/tables/g6_test_predictions.csv) so G7 and G10 reuse the same trained models without retraining.
- Whatever the outcome, results are reported as-is: no retraining, reconfiguration, or seed selection follows the test evaluation.

## G10 definitions (fixed before any G10 code; confirms and pins the registered text)
- Models: the 5 final hidden-8 attention checkpoints (primary); hidden 16 sensitivity. Metric: balanced accuracy at threshold 0.5, seed-mean, same event-level paired bootstrap as G6.
- Mean substitution: a masked item's full feature vector (title embedding and standardized hours) is replaced by the mean item vector over TRAIN items (fixed, train-only). The model is re-run on the modified item set, so attention is recomputed.
- Ranking sources for "top-K": trained attention weight; gradient saliency = L2 norm over feature dimensions of d(logit)/d(item_i) on the unmodified input; random.
- K=1 primary, K=2 secondary. Fidelity+ keeps the top-K items (others substituted); Fidelity- masks the top-K. For Fidelity- the effective K is min(K, n_items - 1) so at least one item remains; the number of affected events is reported.
- Random-K: 20 draws per event per seed (fixed RNG), balanced accuracy computed per draw and averaged.
- Reported: Fidelity+ gap = bal(keep top-K) - bal(keep random-K); Fidelity- gap = bal(mask random-K) - bal(mask top-K). Positive = the ranking is functionally load-bearing. Contrasts: attention vs random, saliency vs random, attention vs saliency, plus descriptive attention-saliency rank agreement.
- Check 2 (alignment AUC vs judge labels): definition pending inspection of how the G3b P2 candidates were judged.

## G7 clarifications (recorded before any trained-attention ranking is scored)
- G7 is scored after the G6 test evaluation is recorded. It uses the same trained checkpoints (no retraining) and the existing G3b judged test labels; no new judging.
- Pool P2 is primary (weights from the P2 forward pass); P1 is secondary (own candidates re-ranked by the same weights). Ties are broken by original item order. Per-event metrics are averaged over the 5 seeds and then bootstrapped over events (2000 resamples, seed 42) with the existing summarize/paired_diff_events.
- Primary contrasts: attention (hidden 8) minus cross_encoder and minus dense, on P2 nDCG@3. Every other contrast (mrr, hit@1, bm25, recency, random, hidden 16) is secondary or sensitivity.
- Pooling bias: attention is not part of the judged pool, so some of its top-3 picks were never judged and count as not relevant. This is the same rule applied to every system, but it penalises a system that was not pooled. We therefore also report (a) the judged share of its top-3, (b) a control, random_unpooled (seeded random weights scored identically), and (c) a sensitivity analysis with condensed lists (never-judged candidates dropped, then re-ranked).
- The existing baselines are recomputed and must reproduce g3b_summary_P1.csv and g3b_summary_P2.csv exactly before any attention number is reported.
- Descriptive: the own-company share of the attention top-3, versus the existing systems.

## G10 definitions (locked before any G10 code ran)
- Models: the 5 final hidden-8 attention checkpoints (primary); hidden 16 sensitivity. Metric: balanced accuracy at threshold 0.5, seed-mean, with the same event-level paired bootstrap (shared resamples) as G6.
- Mean substitution: a masked item's full feature vector (title embedding and standardized hours) is replaced by the mean item vector over TRAIN items; the model is re-run on the modified item set, so attention is recomputed.
- Rankings for top-K: trained attention weight; input-gradient saliency (L2 norm over feature dimensions of d logit / d item_i on the unmodified input); random (20 draws per event per seed, fixed RNG).
- K=1 primary, K=2 secondary. Fidelity+ keeps the top-K (K_eff = min(K, n_items)); Fidelity- masks the top-K (K_eff = min(K, n_items - 1), so at least one item remains). Events with K_eff < K are counted and reported.
- Gaps (positive = functionally load-bearing): Fidelity+ gap = bal(keep top-K) - bal(keep random-K); Fidelity- gap = bal(mask random-K) - bal(mask top-K). PRIMARY: attention vs random at hidden 8, K=1 (both gaps). Secondary: K=2, saliency vs random, attention vs saliency. Hidden 16 is sensitivity. Descriptive: attention-saliency rank agreement.
- Check 2: pooled AUC of attention weight predicting the G3b judge's relevance over the 902 judged test pairs (seed-mean), against the AUC of bm25, dense and cross_encoder scores on the same pairs; event-level bootstrap. Secondary: within-event mean AUC. Sensitivity: pooled AUC of weight x n_items (softmax weights shrink with pool size). Limitation: the judged pairs are the baselines' own top-3 picks, so baseline AUCs are measured on pairs they selected; attention was not part of the pool.
- Gate: every checkpoint's full-pool predictions must reproduce g6_test_predictions.csv exactly before any G10 number is reported. G10 is one pre-registered analysis; a re-run needs a logged Deviation.

## G7 results note (recorded after the run)
- Attention-ranked retrieval is far below cross_encoder and dense on P2 nDCG@3 (primary contrasts, CIs well below zero). Against the random_unpooled control it is indistinguishable under the primary scoring and worse under the condensed sensitivity; the two conventions bias in opposite directions because attention's top-3 is judged far more often (0.92) than random's (0.72). The defensible reading is no evidence of better-than-random relevance ranking.

## G6 test and G10 results note (recorded after the runs; numbers in results/tables/g6_test_*.csv and g10_*.csv)
- G6 (one-shot test, 130 events): the primary contrast, attention minus mean-pool at hidden 8, is -0.040 [-0.113, +0.033]: the pre-registered hypothesis that learned attention adds value over uniform pooling is NOT supported. All trained variants beat majority class (attention minus majority +0.103 [+0.028, +0.181]); mean-pool, random-attention and learned attention are statistically tied.
- G10: the pre-registered attribution-validity claims are NOT supported. Check 1: all attention-vs-random fidelity gaps have CIs that include zero. Check 2: pooled AUC against the judge is about 0.50 versus 0.86 to 0.95 for the content-based systems. Reported as a null result.

## Known limitations (G6 / G10 additions)
- Check 1 has low sensitivity because the trained model is only about 0.60 balanced accuracy; single-item masking barely changes its predictions.
- Attention and input-gradient saliency rankings agree closely (Spearman about 0.98). This is partly mechanical: the gradient of the logit w.r.t. item i contains a direct term w_i * J with J shared across items, so the two are not independent attributions.
- Dev-selected fidelity gaps (positive on dev) did not replicate on test.

## G8/G9 pre-registration (fixed before any generation or judging)
- Task: for each of the 130 judged TEST events, write an explanation of the move from pre-open evidence. Generator: gemini-3.1-flash-lite, temperature 0. Judge: gemini-2.5-flash (a different model from the generator, same family), temperature 0. Both have a documented January 2025 knowledge cutoff, before every test event (2026).
- Generator input: company, event date, the SIGNED abnormal return (same information the G3b judge saw), and the evidence of the condition. Output: at most 3 sentences, each making one factual claim and citing evidence numbers; abstention is allowed in every condition.
- Conditions: ungrounded (no evidence); random, bm25 and cross_encoder (top-3 of the existing P2 rankings); attention (hidden 8, seed-averaged attention weights, top-3 of P2). The grounded prompt forbids outside knowledge. The ungrounded prompt differs only in its evidence rules: no evidence is given, the model may use its own knowledge only for a specific verifiable claim, and must abstain otherwise (forbidding outside knowledge with no evidence would force abstention and trivialise the baseline).
- Judge: sees the explanation and the event's FULL P2 pool of pre-open headlines as the common reference corpus; blind to condition; batched items are independent. Per sentence: type (factual_claim / restates_move / non_factual) and, for factual claims, support (supported_by_cited / supported_by_other_pool / unsupported / contradicted). Titles only; unsupported means not supported by the available pre-open evidence, not false.
- Primary metric: mean number of unsupported or contradicted factual sentences per event over all events (abstentions count 0). Secondary: unsupported share among factual sentences, abstention rate, supported sentences per event, citation precision, invalid citations.
- Primary contrast: cross_encoder minus ungrounded. Secondary: cross_encoder vs bm25, random, attention. Paired bootstrap over events, 2000 resamples, seed 42, 95% CI. Failed generations or judgments are excluded, counted, and retried once with the same prompt.
- Gates: generator and judge prompts developed on DEV events only and frozen by hash before any test generation; a human audit of 100 randomly drawn judged test sentences, labelled blind to condition and judge label (binary: supported vs unsupported or contradicted), with Cohen's kappa >= 0.6 required, otherwise the judge labels are not used.
- Limitations stated up front: judge and generator are from the same model family; the reference corpus is headline titles only; unsupported is not the same as false; no causal claim, only evidence-grounded plausible catalysts; n = 130.

## G8/G9 revisions after dev review (recorded before any test generation or judging)
- Dev outputs (15 events x 4 conditions, results/logs/g8_generate_dev) showed the abstaining ungrounded baseline abstains on 14 of 15 events, so "unsupported sentences per event" would reward abstention rather than measure hallucination.
- Added condition ungrounded_forced (same prompt as ungrounded, no abstention option). The primary metrics are now a co-primary pair: mean unsupported-or-contradicted factual sentences per event and mean supported factual sentences per event. Primary contrast: cross_encoder vs ungrounded_forced; secondary: vs ungrounded, bm25, random, attention.
- Added secondary analysis: abstention rate by whether the G3b judge found a relevant item in the evidence.
- The pre-registered conditions, judge design, audit gate, statistics and limitations are otherwise unchanged.

## G8/G9 revisions after dev review (recorded before any test generation or judging)
- Dev outputs (15 events x 4 conditions, results/logs/g8_generate_dev) showed the abstaining ungrounded baseline abstains on 14 of 15 events, so "unsupported sentences per event" alone would reward abstention rather than measure hallucination.
- Added condition ungrounded_forced (same header as ungrounded, no abstention option: its output schema has no abstain field). The primary metrics are now a co-primary pair: mean unsupported-or-contradicted factual sentences per event, and mean supported factual sentences per event. Primary contrast: cross_encoder vs ungrounded_forced; secondary: vs ungrounded, bm25, random, attention.
- Added secondary analysis: abstention rate by whether the G3b judge found a relevant item among the evidence shown.
- The judge sees each explanation's citations, so it can tell grounded from ungrounded explanations (not which retriever produced them); stated as a limitation.
- The pre-registered judge design, audit gate, statistics and remaining limitations are unchanged.

## G8/G9 clarifications after the dev judge review (recorded before any test generation or judging)
- Judge prompt v2 (stricter on inference, compound claims and causal links) replaces v1; developed on DEV explanations only.
- Dev review showed grounded conditions are near-perfectly faithful (cross_encoder 15/15, random 13/13, bm25 19/20 factual sentences supported), so the primary contrast against ungrounded_forced is expected to be large; retriever differences are expected mainly in abstention and in explanatory relevance.
- Added secondary metric: relevant supported yield = number of factual sentences labelled supported_by_cited whose cited headlines include at least one item the G3b judge labelled relevant (existing labels, no new judging).
- Added audit reporting: within-label agreement (human vs judge for judge-supported and judge-unsupported sentences) alongside Cohen's kappa; the kappa >= 0.6 gate is unchanged.
- The dev run contained 2 non_factual and 0 restates_move sentences, so those judge categories are not validated by dev review; the human audit is the check.

## G8/G9 freeze note (recorded before any test generation)
- Generator prompt v2 and judge prompt v2 are frozen as they stand after the dev review (data/g8_prompts.json). The dev judge v2 run changed 8 of 96 labels vs v1: 5 clearly corrective, 1 debatable (Bandhan forced "sector-wide buying interest"), 1 mislabelled as contradicted instead of unsupported (Ashok Leyland forced). The primary metric counts unsupported and contradicted together, so it is unaffected; the two labels are reported merged.
- All 96 dev sentences were factual claims, so the judge's non_factual and restates_move categories are not validated by dev review; the human audit is the check.
- Test phase order: freeze; attention evidence; test generation (6 conditions x 130 events, resumable); test judging; blind audit of 100 sentences; scoring behind the kappa >= 0.6 gate. No prompt or setting may change after test generation starts.

## G8/G9 results note (recorded after scoring; numbers in results/tables/g9_*.csv)
- Test generation: 780 pairs, 0 failures. Test judging: 454 answered explanations judged, 0 failures. Human audit (n = 100, labelled by the project author blind to condition and judge label): agreement 100/100, kappa 1.0, gate passed. The sample is dominated by clear-cut sentences, so the audit validates the judge on easy cases; borderline inference and compound claims were rare and are not separately validated.
- Primary: cross_encoder vs ungrounded_forced: unsupported-or-contradicted -2.931 [-2.977, -2.877] and supported +1.392 [+1.200, +1.569] per event. 98.7% of the forced baseline's factual sentences were unsupported by the available pre-open headlines (unsupported is not false; the generator's January 2025 cutoff precedes every test event, so this calibrates a naive prompt, not LLMs with later knowledge or retrieval).
- Grounded conditions were near-perfectly faithful (unsupported 0.000 to 0.015 per event; citation precision 0.986 to 1.000), so faithfulness does not separate retrievers. Retrieval quality shows in yield: relevant supported sentences per event cross_encoder 1.377, bm25 1.292, attention 0.962, random 0.962 (cross_encoder minus attention +0.415 [+0.254, +0.577]; cross_encoder minus bm25 +0.085 [-0.038, +0.208]).
- Abstention tracks the evidence: 94 to 100% when the evidence shown contained no G3b-relevant item (cross_encoder 2 of 3), 26 to 31% when it did, independent of retriever.

## Known limitations (G8/G9 additions)
- Supported means stated by a headline title, not that the headline explains the move; explanatory adequacy was not evaluated by humans.
- Generator and judge are from the same model family; the judge sees citations.
- Single labeller, n = 100, perfect agreement; sample dominated by clear-cut sentences.

## G9 direction-consistency audit (pre-registered before the sample is drawn)
- Question: does the content of grounded explanations point the same way as the actual move? Supported by a headline does not mean consistent with the direction of the move; G8/G9 did not measure this.
- Sample: 40 random answered TEST explanations of the cross_encoder condition (fixed seed). The labeller sees the company, date, explanation and cited headlines, NOT the move, and assigns a valence for the company: 1 favourable, -1 unfavourable, 0 mixed, n no clear valence (ignoring wording about the share price itself). The comparison with the sign of the abnormal return is done by code afterwards.
- Reported: shares of consistent / conflicting / mixed / neutral with 95% Wilson CIs, and the conflict rate among decisive explanations (consistent + conflicting). Product-risk flag: raised if the Wilson upper bound of that conflict rate exceeds 0.20. Descriptive audit; n = 40 gives wide intervals.
- Limitations: single labeller; valence of sector-wide or ambiguous news is a judgement call; the labeller may remember some real moves (recorded in knew_move, with a sensitivity analysis).

## G9 direction-consistency results note (recorded after scoring; numbers in results/tables/g9_direction*.csv)
- Primary (author's blind labels, n = 40 cross_encoder explanations): consistent 24, conflicting 7, mixed 3, neutral 6; conflict rate among the 31 decisive explanations 0.226 [0.114, 0.398]. The pre-registered product-risk flag (upper bound > 0.20) is RAISED.
- Sensitivity (results/tables/g9_direction_sensitivity.csv; a reviewer's re-reading of 8 labels, reason per row in results/audit/g8_direction_review.csv). NOT an independent second rating: the reviewer saw the author's labels, and for 4 of the 8 rows had also seen the move. Conflict rate among decisive: 0.259 [0.132, 0.447] (the 4 rows the reviewer was blind on) and 0.154 [0.061, 0.335] (all 8). The flag is raised in every version.
- Pattern: conflicts are mainly explanations that report growth, dividends or bonus issues while the stock fell (surprise versus expectations is not visible in the headlines); where a cited headline states the miss, the explanation carries it. One explanation omitted the "declines" wording of its cited headline and the faithfulness judge did not flag it.

## Known limitations (direction audit)
- Single labeller; the valence of bare figures and of sector-wide news is a judgement call; n = 40 gives wide intervals.

- Confirmatory audit 3 (registered in the Deviations above: 200 random links, blind, accept iff Wilson lower bound >= 0.70) was NOT run. Corpus precision rests on audit 2: kept and not restricted 0.807 [0.710, 0.878] (67 of 83), selected after seeing the labels and therefore optimistic.

## G10b (exploratory, post hoc)
- After G10, an exploratory diagnostic tested whether the attention–saliency agreement (Spearman ˜ 0.98) is mechanical.
- Input-gradient saliency factors exactly as sal_i = w_i * h_i (verified by finite differences).
- A within-event shuffled-factor null reproduces nearly all observed agreement (0.979 vs 0.983 at hidden 8; 0.985 vs 0.988 at hidden 16).
- Attention log-spread exceeds gradient-factor spread by 27.3x (hidden 8) and 39.3x (hidden 16). Saliency agreement is therefore an architectural artifact of additive pooling, not independent corroboration.
- Against mean-substitution occlusion, both rankings correlate moderately (rho ˜ 0.53–0.58), with saliency marginally higher (diff ˜ -0.012).
- Status: exploratory diagnostic; pre-registered results unchanged. Files: results/tables/g10b_*.csv, tag g10b.
