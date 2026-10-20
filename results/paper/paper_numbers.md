# Paper reference numbers

Generated 2026-10-19 from commit `b4762c382008` (seed 42). Regenerate with `experiments/paper_snapshot.py`; do not hand-edit.

## G2_events

| split | events | eligible_events |
| --- | --- | --- |
| dev | 2217 | 1933 |
| test | 2416 | 2091 |
| train | 5888 | 5080 |

## G3a_peer_id_baselines_test

| metric | macro | macro_lo | macro_hi | micro | micro_lo | micro_hi | system | subset | n_targets |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hit@10 | 0.1082 | 0.0679 | 0.1505 | 0.1548 | 0.1143 | 0.1976 | random | test | 84 |
| ndcg@10 | 0.0131 | 0.0082 | 0.0189 | 0.0185 | 0.0136 | 0.0238 | random | test | 84 |
| mrr | 0.0494 | 0.0366 | 0.0648 | 0.0688 | 0.0528 | 0.0852 | random | test | 84 |
| rprec | 0.0119 | 0.0068 | 0.0179 | 0.0181 | 0.0132 | 0.0232 | random | test | 84 |
| hit@10 | 0.7795 | 0.6917 | 0.8587 | 0.8119 | 0.7547 | 0.8690 | nse_industry | test | 84 |
| ndcg@10 | 0.3473 | 0.2689 | 0.4270 | 0.3544 | 0.2999 | 0.4130 | nse_industry | test | 84 |
| mrr | 0.4257 | 0.3444 | 0.5060 | 0.4538 | 0.3919 | 0.5124 | nse_industry | test | 84 |
| rprec | 0.2526 | 0.1825 | 0.3261 | 0.2817 | 0.2281 | 0.3353 | nse_industry | test | 84 |
| hit@10 | 0.8598 | 0.7576 | 0.9470 | 0.9048 | 0.8333 | 0.9643 | bm25 | test | 84 |
| ndcg@10 | 0.5340 | 0.4365 | 0.6351 | 0.5794 | 0.5086 | 0.6506 | bm25 | test | 84 |
| mrr | 0.6522 | 0.5452 | 0.7527 | 0.7226 | 0.6418 | 0.7978 | bm25 | test | 84 |
| rprec | 0.4362 | 0.3411 | 0.5446 | 0.4816 | 0.4134 | 0.5484 | bm25 | test | 84 |
| hit@10 | 0.7481 | 0.6174 | 0.8561 | 0.8095 | 0.7262 | 0.8929 | dense | test | 84 |
| ndcg@10 | 0.4071 | 0.3149 | 0.5060 | 0.4433 | 0.3739 | 0.5156 | dense | test | 84 |
| mrr | 0.5943 | 0.4810 | 0.7059 | 0.6556 | 0.5649 | 0.7400 | dense | test | 84 |
| rprec | 0.3260 | 0.2379 | 0.4187 | 0.3519 | 0.2888 | 0.4194 | dense | test | 84 |
| hit@10 | 0.5159 | 0.3777 | 0.6508 | 0.5643 | 0.4571 | 0.6714 | return_corr | test | 84 |
| ndcg@10 | 0.2296 | 0.1548 | 0.3114 | 0.2410 | 0.1796 | 0.3069 | return_corr | test | 84 |
| mrr | 0.3788 | 0.2687 | 0.4864 | 0.4156 | 0.3247 | 0.5042 | return_corr | test | 84 |
| rprec | 0.1650 | 0.1057 | 0.2374 | 0.1709 | 0.1250 | 0.2189 | return_corr | test | 84 |
| hit@10 | 0.8750 | 0.7727 | 0.9545 | 0.9048 | 0.8333 | 0.9643 | hybrid_rrf | test | 84 |
| ndcg@10 | 0.4901 | 0.4004 | 0.5814 | 0.5199 | 0.4530 | 0.5873 | hybrid_rrf | test | 84 |
| mrr | 0.6311 | 0.5229 | 0.7418 | 0.6760 | 0.5948 | 0.7507 | hybrid_rrf | test | 84 |
| rprec | 0.3739 | 0.2845 | 0.4650 | 0.4005 | 0.3372 | 0.4597 | hybrid_rrf | test | 84 |

## G4_graph_stats

| Unnamed: 0 | value |
| --- | --- |
| companies | 500.0000 |
| news_articles | 52245.0000 |
| news_links | 53542.0000 |
| text_edges | 5000.0000 |
| text_edge_gold_homophily | 0.3134 |
| corr_refreshes | 51.0000 |
| corr_edges_median | 4470.0000 |
| corr_edge_gold_homophily_mean | 0.2108 |
| cov_train_overnight | 0.0717 |
| n_train_overnight | 364.0000 |
| cov_train_pre3d | 0.1122 |
| n_train_pre3d | 570.0000 |
| cov_dev_overnight | 0.0662 |
| n_dev_overnight | 128.0000 |
| cov_dev_pre3d | 0.0957 |
| n_dev_pre3d | 185.0000 |
| cov_test_overnight | 0.0780 |
| n_test_overnight | 163.0000 |
| cov_test_pre3d | 0.1196 |
| n_test_pre3d | 250.0000 |
| news_links_per_snapshot_median | 272.0000 |
| news_links_per_snapshot_p90 | 395.3000 |

## G5_structural_test

| metric | macro | macro_lo | macro_hi | micro | micro_lo | micro_hi | system | subset | n_targets |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hit@10 | 0.5017 | 0.3957 | 0.6036 | 0.5810 | 0.5000 | 0.6643 | mlp | test | 84 |
| ndcg@10 | 0.3190 | 0.2273 | 0.4125 | 0.3739 | 0.2959 | 0.4529 | mlp | test | 84 |
| mrr | 0.3785 | 0.2886 | 0.4708 | 0.4499 | 0.3747 | 0.5221 | mlp | test | 84 |
| rprec | 0.2820 | 0.1939 | 0.3714 | 0.3417 | 0.2689 | 0.4133 | mlp | test | 84 |
| hit@10 | 0.6318 | 0.5204 | 0.7303 | 0.7119 | 0.6286 | 0.7881 | nnconv | test | 84 |
| ndcg@10 | 0.3983 | 0.3031 | 0.4978 | 0.4790 | 0.3986 | 0.5618 | nnconv | test | 84 |
| mrr | 0.4305 | 0.3371 | 0.5297 | 0.5376 | 0.4536 | 0.6205 | nnconv | test | 84 |
| rprec | 0.3282 | 0.2366 | 0.4274 | 0.4116 | 0.3373 | 0.4906 | nnconv | test | 84 |
| hit@10 | 0.6046 | 0.4926 | 0.7005 | 0.6810 | 0.6024 | 0.7595 | nnconv_res | test | 84 |
| ndcg@10 | 0.3989 | 0.3001 | 0.4998 | 0.4727 | 0.3954 | 0.5563 | nnconv_res | test | 84 |
| mrr | 0.4579 | 0.3621 | 0.5599 | 0.5498 | 0.4669 | 0.6291 | nnconv_res | test | 84 |
| rprec | 0.3332 | 0.2437 | 0.4309 | 0.4114 | 0.3380 | 0.4853 | nnconv_res | test | 84 |

## G5_paired_diffs

| A | B | kind | metric | diff | lo | hi |
| --- | --- | --- | --- | --- | --- | --- |
| nnconv_res | mlp | primary | ndcg@10 | 0.0799 | 0.0246 | 0.1330 |
| nnconv_res | mlp | primary | hit@10 | 0.1029 | 0.0269 | 0.1879 |
| nnconv_res | mlp | primary | mrr | 0.0794 | 0.0184 | 0.1363 |
| nnconv_res | bm25 | primary | ndcg@10 | -0.1350 | -0.2218 | -0.0484 |
| nnconv_res | bm25 | primary | hit@10 | -0.2552 | -0.3604 | -0.1610 |
| nnconv_res | bm25 | primary | mrr | -0.1943 | -0.2866 | -0.1020 |
| nnconv | mlp | secondary | ndcg@10 | 0.0793 | 0.0219 | 0.1385 |
| nnconv | mlp | secondary | hit@10 | 0.1301 | 0.0517 | 0.2183 |
| nnconv | mlp | secondary | mrr | 0.0521 | -0.0077 | 0.1130 |
| nnconv_res | nnconv | secondary | ndcg@10 | 0.0006 | -0.0390 | 0.0391 |
| nnconv_res | nnconv | secondary | hit@10 | -0.0272 | -0.0833 | 0.0271 |
| nnconv_res | nnconv | secondary | mrr | 0.0274 | -0.0137 | 0.0666 |
| mlp | bm25 | secondary | ndcg@10 | -0.2149 | -0.3136 | -0.1219 |
| mlp | bm25 | secondary | hit@10 | -0.3581 | -0.4739 | -0.2477 |
| mlp | bm25 | secondary | mrr | -0.2737 | -0.3685 | -0.1801 |

## G3b0_linking_audit_v2

| stratum | n | precision | lo | hi |
| --- | --- | --- | --- | --- |
| title-mention, restricted=False | 98 | 0.8367 | 0.7511 | 0.8969 |
| kept, restricted=False | 83 | 0.8072 | 0.7096 | 0.8777 |
| title-mention, restricted=True | 91 | 0.2747 | 0.1936 | 0.3741 |
| kept, restricted=True | 15 | 0.6000 | 0.3575 | 0.8018 |
| kept, all (equal-weight strata) | 98 | 0.7755 | 0.6834 | 0.8468 |
| dropped by filter | 91 | 0.3407 | 0.2515 | 0.4427 |

## G3b_pool_saturation_by_n_own

| n_own | count | mean |
| --- | --- | --- |
| 2.0000 | 48.0000 | 1.7292 |
| 3.0000 | 26.0000 | 2.6538 |
| 4.0000 | 11.0000 | 2.8182 |
| 5.0000 | 9.0000 | 2.7778 |
| 6.0000 | 8.0000 | 2.7500 |
| 7.0000 | 6.0000 | 2.5000 |
| 8.0000 | 4.0000 | 2.5000 |
| 9.0000 | 3.0000 | 2.3333 |
| 10.0000 | 1.0000 | 3.0000 |
| 11.0000 | 1.0000 | 3.0000 |
| 12.0000 | 1.0000 | 3.0000 |
| 13.0000 | 1.0000 | 2.0000 |
| 14.0000 | 2.0000 | 3.0000 |
| 15.0000 | 1.0000 | 3.0000 |
| 16.0000 | 2.0000 | 2.0000 |
| 21.0000 | 2.0000 | 3.0000 |
| 22.0000 | 1.0000 | 2.0000 |
| 24.0000 | 1.0000 | 3.0000 |
| 35.0000 | 2.0000 | 3.0000 |

## G3b_pool_saturation_dist

| n_pos | events |
| --- | --- |
| 0 | 3 |
| 1 | 11 |
| 2 | 56 |
| 3 | 60 |

## G3b_retrieval_test_P1

| system | metric | mean | lo | hi | n_events |
| --- | --- | --- | --- | --- | --- |
| bm25 | ndcg@3 | 0.9535 | 0.9212 | 0.9793 | 130 |
| bm25 | mrr | 0.9462 | 0.9115 | 0.9769 | 130 |
| bm25 | hit@1 | 0.9154 | 0.8692 | 0.9615 | 130 |
| cross_encoder | ndcg@3 | 0.9670 | 0.9381 | 0.9901 | 130 |
| cross_encoder | mrr | 0.9615 | 0.9308 | 0.9885 | 130 |
| cross_encoder | hit@1 | 0.9462 | 0.9077 | 0.9846 | 130 |
| dense | ndcg@3 | 0.9546 | 0.9204 | 0.9840 | 130 |
| dense | mrr | 0.9500 | 0.9154 | 0.9808 | 130 |
| dense | hit@1 | 0.9308 | 0.8846 | 0.9692 | 130 |
| random | ndcg@3 | 0.9363 | 0.8998 | 0.9661 | 130 |
| random | mrr | 0.9295 | 0.8885 | 0.9628 | 130 |
| random | hit@1 | 0.8923 | 0.8308 | 0.9385 | 130 |
| recency | ndcg@3 | 0.8942 | 0.8539 | 0.9305 | 130 |
| recency | mrr | 0.8641 | 0.8179 | 0.9051 | 130 |
| recency | hit@1 | 0.7769 | 0.7077 | 0.8387 | 130 |

## G3b_paired_diffs_P1

| A | B | metric | diff | lo | hi |
| --- | --- | --- | --- | --- | --- |
| cross_encoder | bm25 | ndcg@3 | 0.0135 | -0.0011 | 0.0294 |
| cross_encoder | bm25 | mrr | 0.0154 | -0.0077 | 0.0385 |
| cross_encoder | bm25 | hit@1 | 0.0308 | -0.0154 | 0.0769 |
| cross_encoder | recency | ndcg@3 | 0.0728 | 0.0447 | 0.1032 |
| cross_encoder | recency | mrr | 0.0974 | 0.0577 | 0.1397 |
| cross_encoder | recency | hit@1 | 0.1692 | 0.1000 | 0.2462 |
| bm25 | recency | ndcg@3 | 0.0593 | 0.0322 | 0.0902 |
| bm25 | recency | mrr | 0.0821 | 0.0423 | 0.1244 |
| bm25 | recency | hit@1 | 0.1385 | 0.0692 | 0.2077 |
| dense | bm25 | ndcg@3 | 0.0011 | -0.0242 | 0.0225 |
| dense | bm25 | mrr | 0.0038 | -0.0269 | 0.0346 |
| dense | bm25 | hit@1 | 0.0154 | -0.0385 | 0.0692 |

## G3b_retrieval_test_P2

| system | metric | mean | lo | hi | n_events |
| --- | --- | --- | --- | --- | --- |
| bm25 | ndcg@3 | 0.8891 | 0.8407 | 0.9304 | 130 |
| bm25 | mrr | 0.8718 | 0.8205 | 0.9192 | 130 |
| bm25 | hit@1 | 0.8154 | 0.7462 | 0.8769 | 130 |
| cross_encoder | ndcg@3 | 0.9664 | 0.9367 | 0.9899 | 130 |
| cross_encoder | mrr | 0.9615 | 0.9308 | 0.9885 | 130 |
| cross_encoder | hit@1 | 0.9462 | 0.9077 | 0.9846 | 130 |
| dense | ndcg@3 | 0.9519 | 0.9172 | 0.9818 | 130 |
| dense | mrr | 0.9487 | 0.9128 | 0.9770 | 130 |
| dense | hit@1 | 0.9308 | 0.8846 | 0.9692 | 130 |
| random | ndcg@3 | 0.6503 | 0.5828 | 0.7124 | 130 |
| random | mrr | 0.6077 | 0.5346 | 0.6731 | 130 |
| random | hit@1 | 0.4615 | 0.3769 | 0.5538 | 130 |
| recency | ndcg@3 | 0.5867 | 0.5135 | 0.6545 | 130 |
| recency | mrr | 0.5487 | 0.4807 | 0.6231 | 130 |
| recency | hit@1 | 0.4308 | 0.3462 | 0.5154 | 130 |

## G3b_paired_diffs_P2

| A | B | metric | diff | lo | hi |
| --- | --- | --- | --- | --- | --- |
| cross_encoder | bm25 | ndcg@3 | 0.0772 | 0.0422 | 0.1162 |
| cross_encoder | bm25 | mrr | 0.0897 | 0.0474 | 0.1334 |
| cross_encoder | bm25 | hit@1 | 0.1308 | 0.0692 | 0.2000 |
| cross_encoder | recency | ndcg@3 | 0.3797 | 0.3111 | 0.4490 |
| cross_encoder | recency | mrr | 0.4128 | 0.3397 | 0.4859 |
| cross_encoder | recency | hit@1 | 0.5154 | 0.4231 | 0.6000 |
| bm25 | recency | ndcg@3 | 0.3025 | 0.2318 | 0.3739 |
| bm25 | recency | mrr | 0.3231 | 0.2474 | 0.3987 |
| bm25 | recency | hit@1 | 0.3846 | 0.2923 | 0.4846 |
| dense | bm25 | ndcg@3 | 0.0628 | 0.0232 | 0.1060 |
| dense | bm25 | mrr | 0.0769 | 0.0307 | 0.1269 |
| dense | bm25 | hit@1 | 0.1154 | 0.0462 | 0.1846 |

## G3b_p2_top3_composition

| system | nbr | own | n_picks |
| --- | --- | --- | --- |
| bm25 | 0.1943 | 0.8057 | 386 |
| cross_encoder | 0.1218 | 0.8782 | 386 |
| dense | 0.1477 | 0.8523 | 386 |
| random | 0.4793 | 0.5207 | 386 |
| recency | 0.4663 | 0.5337 | 386 |

## G3b_p2_top3_composition_ci

| system | own_share_mean | lo | hi | n_events |
| --- | --- | --- | --- | --- |
| cross_encoder | 0.8795 | 0.8538 | 0.9077 | 130 |
| dense | 0.8538 | 0.8204 | 0.8846 | 130 |
| bm25 | 0.8077 | 0.7692 | 0.8487 | 130 |
| recency | 0.5385 | 0.4743 | 0.6000 | 130 |
| random | 0.5256 | 0.4692 | 0.5821 | 130 |

## G6_pool_summary

| split | considered | eligible | eligible_frac | pos_rate_considered | pos_rate_eligible | ci_lo | ci_hi | dev_pts | exceeds_10pt | exceeds_5pt | majority_class_acc | median_n_own | median_n_nbr | p90_pool | max_pool | frac_no_nbr | n_companies | top5_company_share | pool_rows | unique_urls | url_overlap_with_train |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 5080 | 275 | 0.0541 | 0.7642 | 0.6800 | 0.6227 | 0.7323 | 18.0000 | True | True | 0.6800 | 3.0000 | 5.0000 | 45.0000 | 144 | 0.1055 | 99 | 0.1709 | 4975 | 3856 | nan |
| dev | 1933 | 104 | 0.0538 | 0.7046 | 0.6250 | 0.5291 | 0.7120 | 12.5000 | True | True | 0.6250 | 3.0000 | 8.0000 | 45.7000 | 126 | 0.0769 | 57 | 0.2692 | 2143 | 1693 | 0.0000 |
| test | 2091 | 130 | 0.0622 | 0.6652 | 0.5000 | 0.4153 | 0.5847 | 0.0000 | False | False | 0.5000 | 3.0000 | 5.0000 | 27.0000 | 60 | 0.1000 | 74 | 0.2077 | 1649 | 1328 | 0.0000 |

## G6_events_by_quarter

| quarter | dev | test | train |
| --- | --- | --- | --- |
| 2023Q1 | 0 | 0 | 4 |
| 2023Q2 | 0 | 0 | 38 |
| 2023Q3 | 0 | 0 | 37 |
| 2023Q4 | 0 | 0 | 37 |
| 2024Q1 | 0 | 0 | 37 |
| 2024Q2 | 0 | 0 | 41 |
| 2024Q3 | 0 | 0 | 32 |
| 2024Q4 | 0 | 0 | 49 |
| 2025Q1 | 26 | 0 | 0 |
| 2025Q2 | 29 | 0 | 0 |
| 2025Q3 | 26 | 0 | 0 |
| 2025Q4 | 23 | 0 | 0 |
| 2026Q1 | 0 | 46 | 0 |
| 2026Q2 | 0 | 48 | 0 |
| 2026Q3 | 0 | 36 | 0 |

## G6_dataset_summary

| split | events | items_total | items_median | items_max | item_dim | q_dim | pos_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 275 | 4975 | 10.0000 | 144 | 385 | 32 | 0.6800 |
| dev | 104 | 2143 | 13.5000 | 126 | 385 | 32 | 0.6250 |
| test | 130 | 1649 | 9.0000 | 60 | 385 | 32 | 0.5000 |

## G6_train_summary_dev

| epochs_budget | system | hidden | n | dev_bal_mean | dev_bal_min | dev_bal_max | best_epoch_mean | n_hit_budget | dev_pred_pos_rate_mean | dev_own_attention_mass_mean | dev_own_item_share_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 300 | attention | 8 | 5 | 0.5954 | 0.5744 | 0.6128 | 66.0000 | 0 | 0.4423 | 0.5195 | 0.4174 |
| 300 | attention | 16 | 5 | 0.5903 | 0.5846 | 0.5974 | 41.0000 | 0 | 0.4000 | 0.5140 | 0.4174 |
| 300 | mean_pool | 8 | 5 | 0.5667 | 0.5564 | 0.5692 | 26.0000 | 0 | 0.3962 | nan | nan |
| 300 | mean_pool | 16 | 5 | 0.5682 | 0.5538 | 0.5795 | 13.0000 | 0 | 0.3827 | nan | nan |
| 300 | random_attention | 8 | 5 | 0.5641 | 0.5282 | 0.6026 | 65.0000 | 0 | 0.4135 | nan | nan |
| 300 | random_attention | 16 | 5 | 0.5754 | 0.5590 | 0.6103 | 27.0000 | 0 | 0.4019 | nan | nan |

## G6_test_results

| system | hidden | n_seeds | bal_acc | ci_lo | ci_hi | seed_min | seed_max | accuracy | tpr | tnr | pred_pos_rate | n_boot | n_boot_nan | own_attention_mass | own_item_share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| attention | 8 | 5 | 0.6031 | 0.5277 | 0.6810 | 0.5846 | 0.6308 | 0.6031 | 0.6246 | 0.5815 | 0.5215 | 2000 | 0 | 0.5608 | 0.4923 |
| attention | 16 | 5 | 0.5877 | 0.5053 | 0.6690 | 0.5769 | 0.6000 | 0.5877 | 0.5662 | 0.6092 | 0.4785 | 2000 | 0 | 0.5611 | 0.4923 |
| mean_pool | 8 | 5 | 0.6431 | 0.5629 | 0.7210 | 0.6308 | 0.6538 | 0.6431 | 0.7231 | 0.5631 | 0.5800 | 2000 | 0 | nan | nan |
| mean_pool | 16 | 5 | 0.6462 | 0.5701 | 0.7222 | 0.6308 | 0.6769 | 0.6462 | 0.7015 | 0.5908 | 0.5554 | 2000 | 0 | nan | nan |
| random_attention | 8 | 5 | 0.6123 | 0.5439 | 0.6803 | 0.5769 | 0.6385 | 0.6123 | 0.7015 | 0.5231 | 0.5892 | 2000 | 0 | nan | nan |
| random_attention | 16 | 5 | 0.6262 | 0.5569 | 0.6954 | 0.5923 | 0.6769 | 0.6262 | 0.6738 | 0.5785 | 0.5477 | 2000 | 0 | nan | nan |
| majority | 0 | 1 | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 0.5000 | 1.0000 | 0.0000 | 1.0000 | 2000 | 0 | nan | nan |

## G6_test_contrasts

| contrast | role | diff | ci_lo | ci_hi | frac_boot_gt0 | frac_boot_eq0 | n_boot |
| --- | --- | --- | --- | --- | --- | --- | --- |
| attention - mean_pool (h8) | primary | -0.0400 | -0.1130 | 0.0329 | 0.1495 | 0.0010 | 2000 |
| attention - random_attention (h8) | secondary | -0.0092 | -0.0775 | 0.0592 | 0.3910 | 0.0015 | 2000 |
| attention - majority (h8) | secondary | 0.1031 | 0.0277 | 0.1810 | 0.9955 | 0.0000 | 2000 |
| attention - mean_pool (h16) | sensitivity | -0.0585 | -0.1343 | 0.0185 | 0.0685 | 0.0000 | 2000 |
| attention - random_attention (h16) | sensitivity | -0.0385 | -0.1151 | 0.0388 | 0.1505 | 0.0010 | 2000 |
| attention - majority (h16) | sensitivity | 0.0877 | 0.0053 | 0.1690 | 0.9820 | 0.0005 | 2000 |

## G7_retrieval_test_P1

| system | metric | mean | lo | hi | n_events |
| --- | --- | --- | --- | --- | --- |
| bm25 | ndcg@3 | 0.9535 | 0.9212 | 0.9793 | 130 |
| bm25 | mrr | 0.9462 | 0.9115 | 0.9769 | 130 |
| bm25 | hit@1 | 0.9154 | 0.8692 | 0.9615 | 130 |
| cross_encoder | ndcg@3 | 0.9670 | 0.9381 | 0.9901 | 130 |
| cross_encoder | mrr | 0.9615 | 0.9308 | 0.9885 | 130 |
| cross_encoder | hit@1 | 0.9462 | 0.9077 | 0.9846 | 130 |
| dense | ndcg@3 | 0.9546 | 0.9204 | 0.9840 | 130 |
| dense | mrr | 0.9500 | 0.9154 | 0.9808 | 130 |
| dense | hit@1 | 0.9308 | 0.8846 | 0.9692 | 130 |
| random | ndcg@3 | 0.9363 | 0.8998 | 0.9661 | 130 |
| random | mrr | 0.9295 | 0.8885 | 0.9628 | 130 |
| random | hit@1 | 0.8923 | 0.8308 | 0.9385 | 130 |
| recency | ndcg@3 | 0.8942 | 0.8539 | 0.9305 | 130 |
| recency | mrr | 0.8641 | 0.8179 | 0.9051 | 130 |
| recency | hit@1 | 0.7769 | 0.7077 | 0.8387 | 130 |
| attention_h16 | ndcg@3 | 0.8825 | 0.8425 | 0.9205 | 130 |
| attention_h16 | mrr | 0.8500 | 0.8026 | 0.8946 | 130 |
| attention_h16 | hit@1 | 0.7538 | 0.6800 | 0.8262 | 130 |
| attention_h8 | ndcg@3 | 0.8778 | 0.8388 | 0.9171 | 130 |
| attention_h8 | mrr | 0.8446 | 0.7949 | 0.8910 | 130 |
| attention_h8 | hit@1 | 0.7477 | 0.6723 | 0.8154 | 130 |
| random_unpooled | ndcg@3 | 0.8910 | 0.8531 | 0.9269 | 130 |
| random_unpooled | mrr | 0.8721 | 0.8303 | 0.9092 | 130 |
| random_unpooled | hit@1 | 0.8046 | 0.7508 | 0.8569 | 130 |

## G7_paired_diffs_P1

| pool | A | B | metric | diff | lo | hi | role |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P1 | attention_h8 | cross_encoder | ndcg@3 | -0.0892 | -0.1238 | -0.0576 | primary |
| P1 | attention_h8 | cross_encoder | mrr | -0.1169 | -0.1597 | -0.0767 | secondary |
| P1 | attention_h8 | cross_encoder | hit@1 | -0.1985 | -0.2723 | -0.1308 | secondary |
| P1 | attention_h8 | dense | ndcg@3 | -0.0768 | -0.1107 | -0.0458 | primary |
| P1 | attention_h8 | dense | mrr | -0.1054 | -0.1485 | -0.0654 | secondary |
| P1 | attention_h8 | dense | hit@1 | -0.1831 | -0.2554 | -0.1154 | secondary |
| P1 | attention_h8 | bm25 | ndcg@3 | -0.0757 | -0.1089 | -0.0441 | secondary |
| P1 | attention_h8 | bm25 | mrr | -0.1015 | -0.1428 | -0.0600 | secondary |
| P1 | attention_h8 | bm25 | hit@1 | -0.1677 | -0.2369 | -0.1000 | secondary |
| P1 | attention_h8 | recency | ndcg@3 | -0.0164 | -0.0299 | -0.0054 | secondary |
| P1 | attention_h8 | recency | mrr | -0.0195 | -0.0367 | -0.0046 | secondary |
| P1 | attention_h8 | recency | hit@1 | -0.0292 | -0.0585 | -0.0031 | secondary |
| P1 | attention_h8 | random | ndcg@3 | -0.0585 | -0.0900 | -0.0316 | secondary |
| P1 | attention_h8 | random | mrr | -0.0849 | -0.1272 | -0.0469 | secondary |
| P1 | attention_h8 | random | hit@1 | -0.1446 | -0.2139 | -0.0800 | secondary |
| P1 | attention_h8 | random_unpooled | ndcg@3 | -0.0132 | -0.0402 | 0.0165 | secondary |
| P1 | attention_h8 | random_unpooled | mrr | -0.0274 | -0.0621 | 0.0085 | secondary |
| P1 | attention_h8 | random_unpooled | hit@1 | -0.0569 | -0.1154 | -0.0015 | secondary |
| P1 | attention_h16 | cross_encoder | ndcg@3 | -0.0845 | -0.1181 | -0.0539 | sensitivity |
| P1 | attention_h16 | cross_encoder | mrr | -0.1115 | -0.1546 | -0.0708 | sensitivity |
| P1 | attention_h16 | cross_encoder | hit@1 | -0.1923 | -0.2692 | -0.1231 | sensitivity |
| P1 | attention_h16 | dense | ndcg@3 | -0.0721 | -0.1067 | -0.0403 | sensitivity |
| P1 | attention_h16 | dense | mrr | -0.1000 | -0.1441 | -0.0595 | sensitivity |
| P1 | attention_h16 | dense | hit@1 | -0.1769 | -0.2493 | -0.1092 | sensitivity |
| P1 | attention_h16 | bm25 | ndcg@3 | -0.0710 | -0.1030 | -0.0408 | sensitivity |
| P1 | attention_h16 | bm25 | mrr | -0.0962 | -0.1390 | -0.0559 | sensitivity |
| P1 | attention_h16 | bm25 | hit@1 | -0.1615 | -0.2354 | -0.0908 | sensitivity |
| P1 | attention_h16 | recency | ndcg@3 | -0.0117 | -0.0264 | 0.0009 | sensitivity |
| P1 | attention_h16 | recency | mrr | -0.0141 | -0.0339 | 0.0041 | sensitivity |
| P1 | attention_h16 | recency | hit@1 | -0.0231 | -0.0600 | 0.0092 | sensitivity |
| P1 | attention_h16 | random | ndcg@3 | -0.0539 | -0.0830 | -0.0284 | sensitivity |
| P1 | attention_h16 | random | mrr | -0.0795 | -0.1213 | -0.0420 | sensitivity |
| P1 | attention_h16 | random | hit@1 | -0.1385 | -0.2092 | -0.0723 | sensitivity |
| P1 | attention_h16 | random_unpooled | ndcg@3 | -0.0085 | -0.0374 | 0.0212 | sensitivity |
| P1 | attention_h16 | random_unpooled | mrr | -0.0221 | -0.0579 | 0.0131 | sensitivity |
| P1 | attention_h16 | random_unpooled | hit@1 | -0.0508 | -0.1092 | 0.0077 | sensitivity |

## G7_retrieval_test_P2

| system | metric | mean | lo | hi | n_events |
| --- | --- | --- | --- | --- | --- |
| bm25 | ndcg@3 | 0.8891 | 0.8407 | 0.9304 | 130 |
| bm25 | mrr | 0.8718 | 0.8205 | 0.9192 | 130 |
| bm25 | hit@1 | 0.8154 | 0.7462 | 0.8769 | 130 |
| cross_encoder | ndcg@3 | 0.9664 | 0.9367 | 0.9899 | 130 |
| cross_encoder | mrr | 0.9615 | 0.9308 | 0.9885 | 130 |
| cross_encoder | hit@1 | 0.9462 | 0.9077 | 0.9846 | 130 |
| dense | ndcg@3 | 0.9519 | 0.9172 | 0.9818 | 130 |
| dense | mrr | 0.9487 | 0.9128 | 0.9770 | 130 |
| dense | hit@1 | 0.9308 | 0.8846 | 0.9692 | 130 |
| random | ndcg@3 | 0.6503 | 0.5828 | 0.7124 | 130 |
| random | mrr | 0.6077 | 0.5346 | 0.6731 | 130 |
| random | hit@1 | 0.4615 | 0.3769 | 0.5538 | 130 |
| recency | ndcg@3 | 0.5867 | 0.5135 | 0.6545 | 130 |
| recency | mrr | 0.5487 | 0.4807 | 0.6231 | 130 |
| recency | hit@1 | 0.4308 | 0.3462 | 0.5154 | 130 |
| attention_h16 | ndcg@3 | 0.5990 | 0.5343 | 0.6659 | 130 |
| attention_h16 | mrr | 0.5510 | 0.4836 | 0.6213 | 130 |
| attention_h16 | hit@1 | 0.4138 | 0.3308 | 0.4938 | 130 |
| attention_h8 | ndcg@3 | 0.5952 | 0.5288 | 0.6608 | 130 |
| attention_h8 | mrr | 0.5492 | 0.4774 | 0.6141 | 130 |
| attention_h8 | hit@1 | 0.4138 | 0.3369 | 0.5000 | 130 |
| random_unpooled | ndcg@3 | 0.5775 | 0.5280 | 0.6279 | 130 |
| random_unpooled | mrr | 0.5259 | 0.4782 | 0.5726 | 130 |
| random_unpooled | hit@1 | 0.3754 | 0.3246 | 0.4308 | 130 |

## G7_paired_diffs_P2

| pool | A | B | metric | diff | lo | hi | role |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P2 | attention_h8 | cross_encoder | ndcg@3 | -0.3712 | -0.4341 | -0.3046 | primary |
| P2 | attention_h8 | cross_encoder | mrr | -0.4123 | -0.4787 | -0.3413 | secondary |
| P2 | attention_h8 | cross_encoder | hit@1 | -0.5323 | -0.6185 | -0.4431 | secondary |
| P2 | attention_h8 | dense | ndcg@3 | -0.3567 | -0.4209 | -0.2917 | primary |
| P2 | attention_h8 | dense | mrr | -0.3995 | -0.4677 | -0.3302 | secondary |
| P2 | attention_h8 | dense | hit@1 | -0.5169 | -0.6016 | -0.4246 | secondary |
| P2 | attention_h8 | bm25 | ndcg@3 | -0.2940 | -0.3587 | -0.2268 | secondary |
| P2 | attention_h8 | bm25 | mrr | -0.3226 | -0.3938 | -0.2472 | secondary |
| P2 | attention_h8 | bm25 | hit@1 | -0.4015 | -0.4938 | -0.3046 | secondary |
| P2 | attention_h8 | recency | ndcg@3 | 0.0085 | -0.0217 | 0.0417 | secondary |
| P2 | attention_h8 | recency | mrr | 0.0005 | -0.0308 | 0.0331 | secondary |
| P2 | attention_h8 | recency | hit@1 | -0.0169 | -0.0615 | 0.0247 | secondary |
| P2 | attention_h8 | random | ndcg@3 | -0.0551 | -0.1311 | 0.0254 | secondary |
| P2 | attention_h8 | random | mrr | -0.0585 | -0.1421 | 0.0305 | secondary |
| P2 | attention_h8 | random | hit@1 | -0.0477 | -0.1554 | 0.0585 | secondary |
| P2 | attention_h8 | random_unpooled | ndcg@3 | 0.0177 | -0.0385 | 0.0745 | secondary |
| P2 | attention_h8 | random_unpooled | mrr | 0.0233 | -0.0351 | 0.0828 | secondary |
| P2 | attention_h8 | random_unpooled | hit@1 | 0.0385 | -0.0323 | 0.1108 | secondary |
| P2 | attention_h16 | cross_encoder | ndcg@3 | -0.3673 | -0.4311 | -0.3016 | sensitivity |
| P2 | attention_h16 | cross_encoder | mrr | -0.4105 | -0.4769 | -0.3379 | sensitivity |
| P2 | attention_h16 | cross_encoder | hit@1 | -0.5323 | -0.6170 | -0.4400 | sensitivity |
| P2 | attention_h16 | dense | ndcg@3 | -0.3529 | -0.4169 | -0.2872 | sensitivity |
| P2 | attention_h16 | dense | mrr | -0.3977 | -0.4664 | -0.3267 | sensitivity |
| P2 | attention_h16 | dense | hit@1 | -0.5169 | -0.6062 | -0.4246 | sensitivity |
| P2 | attention_h16 | bm25 | ndcg@3 | -0.2901 | -0.3563 | -0.2221 | sensitivity |
| P2 | attention_h16 | bm25 | mrr | -0.3208 | -0.3931 | -0.2448 | sensitivity |
| P2 | attention_h16 | bm25 | hit@1 | -0.4015 | -0.4954 | -0.2985 | sensitivity |
| P2 | attention_h16 | recency | ndcg@3 | 0.0124 | -0.0169 | 0.0420 | sensitivity |
| P2 | attention_h16 | recency | mrr | 0.0023 | -0.0272 | 0.0323 | sensitivity |
| P2 | attention_h16 | recency | hit@1 | -0.0169 | -0.0600 | 0.0246 | sensitivity |
| P2 | attention_h16 | random | ndcg@3 | -0.0512 | -0.1282 | 0.0309 | sensitivity |
| P2 | attention_h16 | random | mrr | -0.0567 | -0.1390 | 0.0318 | sensitivity |
| P2 | attention_h16 | random | hit@1 | -0.0477 | -0.1539 | 0.0600 | sensitivity |
| P2 | attention_h16 | random_unpooled | ndcg@3 | 0.0216 | -0.0340 | 0.0807 | sensitivity |
| P2 | attention_h16 | random_unpooled | mrr | 0.0251 | -0.0331 | 0.0872 | sensitivity |
| P2 | attention_h16 | random_unpooled | hit@1 | 0.0385 | -0.0354 | 0.1154 | sensitivity |

## G7_condensed_paired_P2

| pool | A | B | metric | diff | lo | hi | role |
| --- | --- | --- | --- | --- | --- | --- | --- |
| P2-condensed | attention_h8 | cross_encoder | ndcg@3 | -0.3421 | -0.4062 | -0.2794 | primary |
| P2-condensed | attention_h8 | cross_encoder | mrr | -0.3879 | -0.4562 | -0.3203 | secondary |
| P2-condensed | attention_h8 | cross_encoder | hit@1 | -0.5138 | -0.6000 | -0.4231 | secondary |
| P2-condensed | attention_h8 | dense | ndcg@3 | -0.3276 | -0.3913 | -0.2658 | primary |
| P2-condensed | attention_h8 | dense | mrr | -0.3751 | -0.4446 | -0.3082 | secondary |
| P2-condensed | attention_h8 | dense | hit@1 | -0.4985 | -0.5847 | -0.4046 | secondary |
| P2-condensed | attention_h8 | bm25 | ndcg@3 | -0.2648 | -0.3302 | -0.1998 | secondary |
| P2-condensed | attention_h8 | bm25 | mrr | -0.2982 | -0.3675 | -0.2277 | secondary |
| P2-condensed | attention_h8 | bm25 | hit@1 | -0.3831 | -0.4739 | -0.2877 | secondary |
| P2-condensed | attention_h8 | recency | ndcg@3 | 0.0377 | 0.0100 | 0.0687 | secondary |
| P2-condensed | attention_h8 | recency | mrr | 0.0249 | -0.0041 | 0.0572 | secondary |
| P2-condensed | attention_h8 | recency | hit@1 | 0.0015 | -0.0385 | 0.0415 | secondary |
| P2-condensed | attention_h8 | random | ndcg@3 | -0.0259 | -0.1053 | 0.0557 | secondary |
| P2-condensed | attention_h8 | random | mrr | -0.0341 | -0.1205 | 0.0572 | secondary |
| P2-condensed | attention_h8 | random | hit@1 | -0.0292 | -0.1369 | 0.0785 | secondary |
| P2-condensed | attention_h8 | random_unpooled | ndcg@3 | -0.1115 | -0.1664 | -0.0560 | secondary |
| P2-condensed | attention_h8 | random_unpooled | mrr | -0.1108 | -0.1700 | -0.0520 | secondary |
| P2-condensed | attention_h8 | random_unpooled | hit@1 | -0.0938 | -0.1693 | -0.0169 | secondary |
| P2-condensed | attention_h16 | cross_encoder | ndcg@3 | -0.3412 | -0.4047 | -0.2789 | sensitivity |
| P2-condensed | attention_h16 | cross_encoder | mrr | -0.3869 | -0.4533 | -0.3174 | sensitivity |
| P2-condensed | attention_h16 | cross_encoder | hit@1 | -0.5138 | -0.6000 | -0.4215 | sensitivity |
| P2-condensed | attention_h16 | dense | ndcg@3 | -0.3267 | -0.3895 | -0.2650 | sensitivity |
| P2-condensed | attention_h16 | dense | mrr | -0.3741 | -0.4428 | -0.3054 | sensitivity |
| P2-condensed | attention_h16 | dense | hit@1 | -0.4985 | -0.5847 | -0.4046 | sensitivity |
| P2-condensed | attention_h16 | bm25 | ndcg@3 | -0.2639 | -0.3315 | -0.1969 | sensitivity |
| P2-condensed | attention_h16 | bm25 | mrr | -0.2972 | -0.3708 | -0.2246 | sensitivity |
| P2-condensed | attention_h16 | bm25 | hit@1 | -0.3831 | -0.4785 | -0.2831 | sensitivity |
| P2-condensed | attention_h16 | recency | ndcg@3 | 0.0386 | 0.0134 | 0.0668 | sensitivity |
| P2-condensed | attention_h16 | recency | mrr | 0.0259 | 0.0005 | 0.0536 | sensitivity |
| P2-condensed | attention_h16 | recency | hit@1 | 0.0015 | -0.0339 | 0.0385 | sensitivity |
| P2-condensed | attention_h16 | random | ndcg@3 | -0.0251 | -0.1028 | 0.0545 | sensitivity |
| P2-condensed | attention_h16 | random | mrr | -0.0331 | -0.1167 | 0.0533 | sensitivity |
| P2-condensed | attention_h16 | random | hit@1 | -0.0292 | -0.1369 | 0.0800 | sensitivity |
| P2-condensed | attention_h16 | random_unpooled | ndcg@3 | -0.1107 | -0.1660 | -0.0559 | sensitivity |
| P2-condensed | attention_h16 | random_unpooled | mrr | -0.1097 | -0.1695 | -0.0508 | sensitivity |
| P2-condensed | attention_h16 | random_unpooled | hit@1 | -0.0938 | -0.1708 | -0.0154 | sensitivity |

## G7_pooling_coverage

| pool | system | judged_share | judged_share_nbr | judged_share_own |
| --- | --- | --- | --- | --- |
| P1 | attention_h8_s0 | 0.9708 | nan | 0.9708 |
| P1 | random_unpooled_s0 | 0.9269 | nan | 0.9269 |
| P2 | attention_h8_s0 | 0.9197 | 0.8531 | 0.9761 |
| P2 | random_unpooled_s0 | 0.7202 | 0.5436 | 0.9005 |

## G7_own_share_P2

| system | metric | mean | lo | hi | n_events |
| --- | --- | --- | --- | --- | --- |
| attention_h16 | own_share | 0.5559 | 0.4985 | 0.6144 | 130 |
| attention_h8 | own_share | 0.5528 | 0.4959 | 0.6118 | 130 |
| random_unpooled | own_share | 0.4887 | 0.4426 | 0.5354 | 130 |

## G10_fidelity_summary

| hidden | K | source | bal_keep | keep_lo | keep_hi | bal_mask | mask_lo | mask_hi | gap_plus | gap_minus |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 0 | full | 0.6031 | 0.5277 | 0.6810 | nan | nan | nan | nan | nan |
| 8 | 1 | attention | 0.5400 | 0.4631 | 0.6179 | 0.6031 | 0.5316 | 0.6745 | 0.0202 | -0.0208 |
| 8 | 1 | saliency | 0.5415 | 0.4639 | 0.6137 | 0.6000 | 0.5297 | 0.6714 | 0.0218 | -0.0177 |
| 8 | 1 | random | 0.5198 | 0.4840 | 0.5550 | 0.5823 | 0.5102 | 0.6546 | nan | nan |
| 8 | 2 | attention | 0.5677 | 0.4892 | 0.6452 | 0.5677 | 0.5000 | 0.6391 | 0.0385 | 0.0165 |
| 8 | 2 | saliency | 0.5738 | 0.4976 | 0.6481 | 0.5754 | 0.5070 | 0.6464 | 0.0447 | 0.0088 |
| 8 | 2 | random | 0.5292 | 0.4841 | 0.5748 | 0.5842 | 0.5128 | 0.6545 | nan | nan |
| 16 | 0 | full | 0.5877 | 0.5053 | 0.6690 | nan | nan | nan | nan | nan |
| 16 | 1 | attention | 0.5262 | 0.4449 | 0.6048 | 0.6123 | 0.5372 | 0.6897 | 0.0048 | -0.0302 |
| 16 | 1 | saliency | 0.5431 | 0.4648 | 0.6221 | 0.6108 | 0.5350 | 0.6889 | 0.0217 | -0.0287 |
| 16 | 1 | random | 0.5214 | 0.4818 | 0.5609 | 0.5821 | 0.5061 | 0.6579 | nan | nan |
| 16 | 2 | attention | 0.5585 | 0.4776 | 0.6400 | 0.5938 | 0.5202 | 0.6715 | 0.0278 | -0.0125 |
| 16 | 2 | saliency | 0.5723 | 0.4904 | 0.6548 | 0.5923 | 0.5197 | 0.6712 | 0.0416 | -0.0110 |
| 16 | 2 | random | 0.5307 | 0.4812 | 0.5793 | 0.5813 | 0.5063 | 0.6549 | nan | nan |

## G10_fidelity_contrasts

| hidden | K | contrast | role | diff | lo | hi | frac_boot_gt0 | n_boot |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8 | 1 | attention: Fidelity+ gap vs random | primary | 0.0202 | -0.0449 | 0.0851 | 0.7145 | 2000 |
| 8 | 1 | attention: Fidelity- gap vs random | primary | -0.0208 | -0.0637 | 0.0247 | 0.1850 | 2000 |
| 8 | 1 | saliency: Fidelity+ gap vs random | secondary | 0.0218 | -0.0423 | 0.0825 | 0.7460 | 2000 |
| 8 | 1 | saliency: Fidelity- gap vs random | secondary | -0.0177 | -0.0592 | 0.0252 | 0.2180 | 2000 |
| 8 | 1 | attention - saliency: Fidelity+ gap | secondary | -0.0015 | -0.0202 | 0.0181 | 0.4330 | 2000 |
| 8 | 1 | attention - saliency: Fidelity- gap | secondary | -0.0031 | -0.0160 | 0.0093 | 0.3085 | 2000 |
| 8 | 2 | attention: Fidelity+ gap vs random | secondary | 0.0385 | -0.0155 | 0.0961 | 0.9105 | 2000 |
| 8 | 2 | attention: Fidelity- gap vs random | secondary | 0.0165 | -0.0345 | 0.0669 | 0.7195 | 2000 |
| 8 | 2 | saliency: Fidelity+ gap vs random | secondary | 0.0447 | -0.0074 | 0.0978 | 0.9525 | 2000 |
| 8 | 2 | saliency: Fidelity- gap vs random | secondary | 0.0088 | -0.0386 | 0.0572 | 0.6250 | 2000 |
| 8 | 2 | attention - saliency: Fidelity+ gap | secondary | -0.0062 | -0.0215 | 0.0066 | 0.1825 | 2000 |
| 8 | 2 | attention - saliency: Fidelity- gap | secondary | 0.0077 | -0.0057 | 0.0227 | 0.8635 | 2000 |
| 16 | 1 | attention: Fidelity+ gap vs random | sensitivity | 0.0048 | -0.0610 | 0.0709 | 0.5555 | 2000 |
| 16 | 1 | attention: Fidelity- gap vs random | sensitivity | -0.0302 | -0.0786 | 0.0194 | 0.1245 | 2000 |
| 16 | 1 | saliency: Fidelity+ gap vs random | sensitivity | 0.0217 | -0.0460 | 0.0874 | 0.7370 | 2000 |
| 16 | 1 | saliency: Fidelity- gap vs random | sensitivity | -0.0287 | -0.0768 | 0.0204 | 0.1325 | 2000 |
| 16 | 1 | attention - saliency: Fidelity+ gap | sensitivity | -0.0169 | -0.0333 | -0.0016 | 0.0140 | 2000 |
| 16 | 1 | attention - saliency: Fidelity- gap | sensitivity | -0.0015 | -0.0105 | 0.0075 | 0.3770 | 2000 |
| 16 | 2 | attention: Fidelity+ gap vs random | sensitivity | 0.0278 | -0.0313 | 0.0870 | 0.8110 | 2000 |
| 16 | 2 | attention: Fidelity- gap vs random | sensitivity | -0.0125 | -0.0679 | 0.0426 | 0.3245 | 2000 |
| 16 | 2 | saliency: Fidelity+ gap vs random | sensitivity | 0.0416 | -0.0186 | 0.1027 | 0.9080 | 2000 |
| 16 | 2 | saliency: Fidelity- gap vs random | sensitivity | -0.0110 | -0.0666 | 0.0453 | 0.3495 | 2000 |
| 16 | 2 | attention - saliency: Fidelity+ gap | sensitivity | -0.0138 | -0.0270 | -0.0032 | 0.0025 | 2000 |
| 16 | 2 | attention - saliency: Fidelity- gap | sensitivity | -0.0015 | -0.0140 | 0.0078 | 0.3935 | 2000 |

## G10_rank_agreement

| hidden | n_events | spearman_mean | top1_agreement | top1_chance |
| --- | --- | --- | --- | --- |
| 8.0000 | 126.0000 | 0.9827 | 0.9048 | 0.1338 |
| 16.0000 | 126.0000 | 0.9885 | 0.9460 | 0.1338 |

## G10_alignment_auc

| kind | system | auc | lo | hi |
| --- | --- | --- | --- | --- |
| pooled | bm25 | 0.8596 | 0.8249 | 0.8903 |
| pooled | dense | 0.9274 | 0.9066 | 0.9459 |
| pooled | cross_encoder | 0.9492 | 0.9324 | 0.9646 |
| pooled | recency | 0.5028 | 0.4505 | 0.5568 |
| pooled | random | 0.4493 | 0.4103 | 0.4890 |
| pooled | attention_h8 | 0.5026 | 0.4500 | 0.5586 |
| pooled | attention_h8_xn | 0.4994 | 0.4438 | 0.5553 |
| pooled | attention_h16 | 0.5073 | 0.4539 | 0.5633 |
| pooled | attention_h16_xn | 0.5033 | 0.4482 | 0.5590 |
| within | bm25 | 0.8882 | 0.8519 | 0.9204 |
| within | dense | 0.9335 | 0.9007 | 0.9604 |
| within | cross_encoder | 0.9738 | 0.9564 | 0.9887 |
| within | recency | 0.4700 | 0.3992 | 0.5366 |
| within | random | 0.4324 | 0.3787 | 0.4845 |
| within | attention_h8 | 0.4899 | 0.4221 | 0.5565 |
| within | attention_h8_xn | 0.4899 | 0.4221 | 0.5565 |
| within | attention_h16 | 0.4919 | 0.4238 | 0.5588 |
| within | attention_h16_xn | 0.4919 | 0.4238 | 0.5588 |

## G10_alignment_contrasts

| kind | contrast | diff | lo | hi | frac_boot_gt0 | role |
| --- | --- | --- | --- | --- | --- | --- |
| pooled | attention_h8 - bm25 | -0.3569 | -0.4198 | -0.2944 | 0.0000 | primary |
| pooled | attention_h8 - dense | -0.4247 | -0.4827 | -0.3658 | 0.0000 | primary |
| pooled | attention_h8 - cross_encoder | -0.4466 | -0.5010 | -0.3899 | 0.0000 | primary |
| within | attention_h8 - bm25 | -0.3982 | -0.4756 | -0.3235 | 0.0000 | primary |
| within | attention_h8 - dense | -0.4435 | -0.5126 | -0.3685 | 0.0000 | primary |
| within | attention_h8 - cross_encoder | -0.4838 | -0.5509 | -0.4168 | 0.0000 | primary |
| pooled | attention_h16 - bm25 | -0.3523 | -0.4140 | -0.2904 | 0.0000 | sensitivity |
| pooled | attention_h16 - dense | -0.4201 | -0.4790 | -0.3607 | 0.0000 | sensitivity |
| pooled | attention_h16 - cross_encoder | -0.4419 | -0.4962 | -0.3847 | 0.0000 | sensitivity |
| within | attention_h16 - bm25 | -0.3963 | -0.4724 | -0.3208 | 0.0000 | sensitivity |
| within | attention_h16 - dense | -0.4416 | -0.5126 | -0.3676 | 0.0000 | sensitivity |
| within | attention_h16 - cross_encoder | -0.4819 | -0.5503 | -0.4146 | 0.0000 | sensitivity |
| pooled | attention_h8_xn - bm25 | -0.3602 | -0.4262 | -0.2943 | 0.0000 | sensitivity (weight x n_items) |
| pooled | attention_h8_xn - dense | -0.4280 | -0.4887 | -0.3687 | 0.0000 | sensitivity (weight x n_items) |
| pooled | attention_h8_xn - cross_encoder | -0.4498 | -0.5040 | -0.3929 | 0.0000 | sensitivity (weight x n_items) |
| within | attention_h8_xn - bm25 | -0.3982 | -0.4756 | -0.3235 | 0.0000 | sensitivity (weight x n_items) |
| within | attention_h8_xn - dense | -0.4435 | -0.5126 | -0.3685 | 0.0000 | sensitivity (weight x n_items) |
| within | attention_h8_xn - cross_encoder | -0.4838 | -0.5509 | -0.4168 | 0.0000 | sensitivity (weight x n_items) |

## G9_audit

| n | agreement | kappa | human_pos_rate | judge_pos_rate | judge_supported_n | human_agrees_when_judge_supported | judge_unsupported_n | human_agrees_when_judge_unsupported |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100.0000 | 1.0000 | 1.0000 | 0.5800 | 0.5800 | 58.0000 | 1.0000 | 42.0000 | 1.0000 |

## G9_summary

| condition | metric | mean | lo | hi | n_events | n_failed |
| --- | --- | --- | --- | --- | --- | --- |
| attention | unsupported_or_contradicted | 0.0077 | 0.0000 | 0.0231 | 130 | 0 |
| attention | supported | 1.0077 | 0.8308 | 1.1846 | 130 | 0 |
| attention | relevant_supported | 0.9615 | 0.7923 | 1.1308 | 130 | 0 |
| attention | abstain | 0.4462 | 0.3615 | 0.5308 | 130 | 0 |
| attention | unsupported_share | 0.0069 | 0.0000 | 0.0208 | 72 | 0 |
| attention | citation_precision | 0.9931 | 0.9792 | 1.0000 | 72 | 0 |
| attention | invalid_cites | 0.0000 | 0.0000 | 0.0000 | 130 | 0 |
| attention | sentences | 1.0154 | 0.8383 | 1.2000 | 130 | 0 |
| bm25 | unsupported_or_contradicted | 0.0000 | 0.0000 | 0.0000 | 130 | 0 |
| bm25 | supported | 1.3154 | 1.1308 | 1.4923 | 130 | 0 |
| bm25 | relevant_supported | 1.2923 | 1.1154 | 1.4617 | 130 | 0 |
| bm25 | abstain | 0.3154 | 0.2385 | 0.3923 | 130 | 0 |
| bm25 | unsupported_share | 0.0000 | 0.0000 | 0.0000 | 89 | 0 |
| bm25 | citation_precision | 1.0000 | 1.0000 | 1.0000 | 89 | 0 |
| bm25 | invalid_cites | 0.0000 | 0.0000 | 0.0000 | 130 | 0 |
| bm25 | sentences | 1.3154 | 1.1385 | 1.5000 | 130 | 0 |
| cross_encoder | unsupported_or_contradicted | 0.0154 | 0.0000 | 0.0385 | 130 | 0 |
| cross_encoder | supported | 1.4308 | 1.2385 | 1.6154 | 130 | 0 |
| cross_encoder | relevant_supported | 1.3769 | 1.2000 | 1.5540 | 130 | 0 |
| cross_encoder | abstain | 0.2846 | 0.2152 | 0.3615 | 130 | 0 |
| cross_encoder | unsupported_share | 0.0090 | 0.0000 | 0.0233 | 93 | 0 |
| cross_encoder | citation_precision | 0.9910 | 0.9767 | 1.0000 | 93 | 0 |
| cross_encoder | invalid_cites | 0.0000 | 0.0000 | 0.0000 | 130 | 0 |
| cross_encoder | sentences | 1.4462 | 1.2615 | 1.6385 | 130 | 0 |
| random | unsupported_or_contradicted | 0.0154 | 0.0000 | 0.0385 | 130 | 0 |
| random | supported | 0.9692 | 0.7923 | 1.1385 | 130 | 0 |
| random | relevant_supported | 0.9615 | 0.7923 | 1.1308 | 130 | 0 |
| random | abstain | 0.4615 | 0.3769 | 0.5462 | 130 | 0 |
| random | unsupported_share | 0.0143 | 0.0000 | 0.0357 | 70 | 0 |
| random | citation_precision | 0.9857 | 0.9643 | 1.0000 | 70 | 0 |
| random | invalid_cites | 0.0000 | 0.0000 | 0.0000 | 130 | 0 |
| random | sentences | 0.9846 | 0.8154 | 1.1615 | 130 | 0 |
| ungrounded | unsupported_or_contradicted | 0.0000 | 0.0000 | 0.0000 | 130 | 0 |
| ungrounded | supported | 0.0000 | 0.0000 | 0.0000 | 130 | 0 |
| ungrounded | relevant_supported | 0.0000 | 0.0000 | 0.0000 | 130 | 0 |
| ungrounded | abstain | 1.0000 | 1.0000 | 1.0000 | 130 | 0 |
| ungrounded | invalid_cites | 0.0000 | 0.0000 | 0.0000 | 130 | 0 |
| ungrounded | sentences | 0.0000 | 0.0000 | 0.0000 | 130 | 0 |
| ungrounded_forced | unsupported_or_contradicted | 2.9462 | 2.9000 | 2.9846 | 130 | 0 |
| ungrounded_forced | supported | 0.0385 | 0.0077 | 0.0769 | 130 | 0 |
| ungrounded_forced | relevant_supported | 0.0000 | 0.0000 | 0.0000 | 130 | 0 |
| ungrounded_forced | abstain | 0.0000 | 0.0000 | 0.0000 | 130 | 0 |
| ungrounded_forced | unsupported_share | 0.9872 | 0.9769 | 0.9974 | 130 | 0 |
| ungrounded_forced | invalid_cites | 0.0000 | 0.0000 | 0.0000 | 130 | 0 |
| ungrounded_forced | sentences | 2.9846 | 2.9615 | 3.0000 | 130 | 0 |

## G9_paired

| A | B | metric | diff | lo | hi | n_events | role |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cross_encoder | ungrounded_forced | unsupported_or_contradicted | -2.9308 | -2.9769 | -2.8769 | 130 | primary |
| cross_encoder | ungrounded_forced | supported | 1.3923 | 1.2000 | 1.5692 | 130 | primary |
| cross_encoder | ungrounded_forced | relevant_supported | 1.3769 | 1.1921 | 1.5538 | 130 | secondary |
| cross_encoder | ungrounded_forced | abstain | 0.2846 | 0.2152 | 0.3692 | 130 | secondary |
| cross_encoder | ungrounded | unsupported_or_contradicted | 0.0154 | 0.0000 | 0.0385 | 130 | secondary |
| cross_encoder | ungrounded | supported | 1.4308 | 1.2385 | 1.6077 | 130 | secondary |
| cross_encoder | ungrounded | relevant_supported | 1.3769 | 1.1921 | 1.5538 | 130 | secondary |
| cross_encoder | ungrounded | abstain | -0.7154 | -0.7848 | -0.6308 | 130 | secondary |
| cross_encoder | bm25 | unsupported_or_contradicted | 0.0154 | 0.0000 | 0.0385 | 130 | secondary |
| cross_encoder | bm25 | supported | 0.1154 | -0.0154 | 0.2462 | 130 | secondary |
| cross_encoder | bm25 | relevant_supported | 0.0846 | -0.0385 | 0.2077 | 130 | secondary |
| cross_encoder | bm25 | abstain | -0.0308 | -0.0846 | 0.0231 | 130 | secondary |
| cross_encoder | random | unsupported_or_contradicted | 0.0000 | -0.0308 | 0.0308 | 130 | secondary |
| cross_encoder | random | supported | 0.4615 | 0.2769 | 0.6462 | 130 | secondary |
| cross_encoder | random | relevant_supported | 0.4154 | 0.2385 | 0.6000 | 130 | secondary |
| cross_encoder | random | abstain | -0.1769 | -0.2615 | -0.0923 | 130 | secondary |
| cross_encoder | attention | unsupported_or_contradicted | 0.0077 | -0.0154 | 0.0385 | 130 | secondary |
| cross_encoder | attention | supported | 0.4231 | 0.2462 | 0.5923 | 130 | secondary |
| cross_encoder | attention | relevant_supported | 0.4154 | 0.2538 | 0.5771 | 130 | secondary |
| cross_encoder | attention | abstain | -0.1615 | -0.2385 | -0.0846 | 130 | secondary |

## G9_abstention_by_relevance

| condition | evidence_has_relevant | events | abstained | abstain_rate | lo | hi |
| --- | --- | --- | --- | --- | --- | --- |
| attention | False | 35 | 33 | 0.9429 | 0.8139 | 0.9842 |
| attention | True | 95 | 25 | 0.2632 | 0.1851 | 0.3597 |
| bm25 | False | 8 | 8 | 1.0000 | 0.6756 | 1.0000 |
| bm25 | True | 122 | 33 | 0.2705 | 0.1996 | 0.3554 |
| cross_encoder | False | 3 | 2 | 0.6667 | 0.2077 | 0.9385 |
| cross_encoder | True | 127 | 35 | 0.2756 | 0.2053 | 0.3590 |
| random | False | 28 | 28 | 1.0000 | 0.8794 | 1.0000 |
| random | True | 102 | 32 | 0.3137 | 0.2318 | 0.4091 |

## G9_counts

| condition | events | failed_generation | abstained | answered | judged | judge_failed |
| --- | --- | --- | --- | --- | --- | --- |
| attention | 130 | 0 | 58.0000 | 72.0000 | 72.0000 | 0.0000 |
| bm25 | 130 | 0 | 41.0000 | 89.0000 | 89.0000 | 0.0000 |
| cross_encoder | 130 | 0 | 37.0000 | 93.0000 | 93.0000 | 0.0000 |
| random | 130 | 0 | 60.0000 | 70.0000 | 70.0000 | 0.0000 |
| ungrounded | 130 | 0 | 130.0000 | 0.0000 | 0.0000 | 0.0000 |
| ungrounded_forced | 130 | 0 | 0.0000 | 130.0000 | 130.0000 | 0.0000 |

## G9_direction

| n | consistent_n | consistent_share | consistent_lo | consistent_hi | conflicting_n | conflicting_share | conflicting_lo | conflicting_hi | mixed_n | mixed_share | mixed_lo | mixed_hi | neutral_n | neutral_share | neutral_lo | neutral_hi | decisive_n | conflict_rate_decisive | conflict_rate_decisive_lo | conflict_rate_decisive_hi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 40.0000 | 24.0000 | 0.6000 | 0.4460 | 0.7365 | 7.0000 | 0.1750 | 0.0875 | 0.3195 | 3.0000 | 0.0750 | 0.0258 | 0.1986 | 6.0000 | 0.1500 | 0.0706 | 0.2907 | 31.0000 | 0.2258 | 0.1139 | 0.3981 |

## G9_direction_cases

| audit_id | event_id | condition | move_sign | ar_pct | your_valence | category | knew_move |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | INE383A01012|2026-04-27 | cross_encoder | 1 | 5.9300 | 1 | consistent | nan |
| 36 | INE040A01034|2026-07-06 | cross_encoder | 1 | 3.0000 | 1 | consistent | nan |
| 16 | INE002A01018|2026-03-27 | cross_encoder | -1 | -2.5100 | n | neutral | nan |
| 4 | INE237A01036|2026-01-27 | cross_encoder | -1 | -3.7500 | 1 | conflicting | nan |
| 15 | INE040A01034|2026-03-19 | cross_encoder | -1 | -3.2200 | -1 | consistent | nan |
| 2 | INE775A01035|2026-08-07 | cross_encoder | 1 | 8.8400 | 1 | consistent | nan |
| 23 | INE931S01010|2026-04-24 | cross_encoder | 1 | 5.6200 | 1 | consistent | nan |
| 7 | INE918Z01012|2026-05-14 | cross_encoder | -1 | -22.1100 | 0 | mixed | nan |
| 17 | INE040A01034|2026-03-23 | cross_encoder | -1 | -2.5600 | -1 | consistent | nan |
| 13 | INE302A01020|2026-05-07 | cross_encoder | 1 | 3.2000 | 1 | consistent | nan |
| 25 | INE769A01020|2026-05-05 | cross_encoder | -1 | -4.7300 | 1 | conflicting | nan |
| 19 | INE262H01021|2026-06-29 | cross_encoder | -1 | -10.7200 | n | neutral | nan |
| 34 | INE931S01010|2026-05-26 | cross_encoder | 1 | 4.4500 | n | neutral | nan |
| 21 | INE066A01021|2026-02-11 | cross_encoder | 1 | 6.4000 | 0 | mixed | nan |
| 8 | INE669E01016|2026-01-30 | cross_encoder | 1 | 11.5700 | 1 | consistent | nan |
| 31 | INE238A01034|2026-04-27 | cross_encoder | -1 | -4.2200 | 0 | mixed | nan |
| 9 | INE423A01024|2026-01-27 | cross_encoder | 1 | 4.3300 | n | neutral | nan |
| 6 | INE002A01018|2026-05-06 | cross_encoder | -1 | -3.1100 | n | neutral | nan |
| 5 | INE036D01028|2026-07-21 | cross_encoder | 1 | 12.9800 | 1 | consistent | nan |
| 11 | INE010B01027|2026-02-10 | cross_encoder | -1 | -4.2000 | 1 | conflicting | nan |
| 3 | INE191B01025|2026-08-21 | cross_encoder | 1 | 15.2100 | 1 | consistent | nan |
| 37 | INE949L01017|2026-02-23 | cross_encoder | -1 | -5.6800 | -1 | consistent | nan |
| 18 | INE081A01020|2026-01-29 | cross_encoder | 1 | 4.0500 | 1 | consistent | nan |
| 12 | INE0LEZ01016|2026-08-28 | cross_encoder | 1 | 7.9500 | 1 | consistent | nan |
| 26 | INE545U01014|2026-04-29 | cross_encoder | 1 | 10.3400 | 1 | consistent | nan |
| 30 | INE761H01022|2026-05-25 | cross_encoder | -1 | -3.3700 | 1 | conflicting | nan |
| 10 | INE522F01014|2026-03-30 | cross_encoder | 1 | 3.3300 | 1 | consistent | nan |
| 24 | INE791I01019|2026-03-27 | cross_encoder | 1 | 5.7500 | 1 | consistent | nan |
| 35 | INE081A01020|2026-01-14 | cross_encoder | 1 | 3.6900 | 1 | consistent | nan |
| 14 | INE399L01023|2026-03-16 | cross_encoder | -1 | -8.4800 | n | neutral | nan |
| 32 | INE791I01019|2026-05-07 | cross_encoder | -1 | -4.8500 | 1 | conflicting | nan |
| 0 | INE010J01012|2026-01-12 | cross_encoder | -1 | -9.7900 | -1 | consistent | nan |
| 39 | INE151A01013|2026-05-21 | cross_encoder | 1 | 6.7000 | 1 | consistent | nan |
| 29 | INE917I01010|2026-07-23 | cross_encoder | 1 | 3.2800 | 1 | consistent | nan |
| 33 | INE670A01012|2026-07-15 | cross_encoder | -1 | -5.0900 | 1 | conflicting | nan |
| 27 | INE976G01028|2026-01-19 | cross_encoder | -1 | -6.1300 | 1 | conflicting | nan |
| 38 | INE814H01029|2026-04-22 | cross_encoder | 1 | 6.5600 | 1 | consistent | nan |
| 1 | INE522F01014|2026-01-02 | cross_encoder | 1 | 6.3700 | 1 | consistent | nan |
| 22 | INE302A01020|2026-08-07 | cross_encoder | 1 | 3.4200 | 1 | consistent | nan |
| 28 | INE066A01021|2026-05-25 | cross_encoder | 1 | 4.8900 | 1 | consistent | nan |

## G9_direction_sensitivity

| n | consistent_n | consistent_share | consistent_lo | consistent_hi | conflicting_n | conflicting_share | conflicting_lo | conflicting_hi | mixed_n | mixed_share | mixed_lo | mixed_hi | neutral_n | neutral_share | neutral_lo | neutral_hi | decisive_n | conflict_rate_decisive | conflict_rate_decisive_lo | conflict_rate_decisive_hi | scenario | rows_changed | risk_flag_0.20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 40 | 24 | 0.6000 | 0.4460 | 0.7365 | 7 | 0.1750 | 0.0875 | 0.3195 | 3 | 0.0750 | 0.0258 | 0.1986 | 6 | 0.1500 | 0.0706 | 0.2907 | 31 | 0.2258 | 0.1139 | 0.3981 | primary (author labels) | 0 | True |
| 40 | 20 | 0.5000 | 0.3520 | 0.6480 | 7 | 0.1750 | 0.0875 | 0.3195 | 4 | 0.1000 | 0.0396 | 0.2305 | 9 | 0.2250 | 0.1232 | 0.3750 | 27 | 0.2593 | 0.1317 | 0.4468 | review rows, reviewer BLIND to the move | 4 | True |
| 40 | 22 | 0.5500 | 0.3983 | 0.6929 | 4 | 0.1000 | 0.0396 | 0.2305 | 4 | 0.1000 | 0.0396 | 0.2305 | 10 | 0.2500 | 0.1419 | 0.4019 | 26 | 0.1538 | 0.0615 | 0.3353 | all review rows | 8 | True |
