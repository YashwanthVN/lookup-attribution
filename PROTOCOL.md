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
- G6 pool-size distribution is heavily right-skewed (median pool ~8-11, p90 27-46, max 144). Decision: no
  artificial cap on the P2 pool; attention runs over the full own+nbr set per event; training loop is
  per-event/unbatched (N=275 train events makes padding/batching unnecessary complexity).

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

- the P1-vs-P2 n_pos interpretation caveat above (that pool coverage assumption only holds for P1), and the P2 composition finding once you have real numbers.
- G3b_p2_top3_composition pools 3 picks/event as if independent (descriptive only); a formal CI would bootstrap over events, consistent with every other reported metric.
- The raw |z|>=2.5 event population is skewed positive (pos_rate 0.76/0.71/0.67 across train/dev/test, before
  any news-coverage filtering); cause not investigated. News coverage itself correlates with return direction
  (negative-return events are ~1.6x more likely to have enough own-company coverage to be eligible), which
  pulls the eligible/covered subset back toward balance by test (0.500). This selection effect means the
  eligible set is not a random sample of all events -- it's the subset of events well-covered enough to explain.