# Paper reference numbers

Generated 2026-09-25 from commit `66d6d93fd66e` (seed 42). Regenerate with `experiments/paper_snapshot.py`; do not hand-edit.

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
