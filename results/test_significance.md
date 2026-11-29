# Test significance

> Bootstrap: 10,000 paired resamples (seed 42). Permutation: sign-flip, 10,000 resamples (seed 42). Holm correction applied across all 10 comparisons. n = 376 scorable test questions.

| Comparison | Δ recall@10 | 95% CI | p (permut.) | p_Holm | Verdict |
|---|---|---|---|---|---|
| R4 vs R2 | +0.1202 | [+0.0803, +0.1614] | 0.0001 | 0.0010 | significant at 0.05 |
| R4 vs R3 | -0.0073 | [-0.0594, +0.0428] | 0.7827 | 1.0000 | not significant |
| R4 vs R1 | -0.0622 | [-0.1085, -0.0155] | 0.0071 | 0.0426 | significant at 0.05 |
| R3 vs R1 | -0.0549 | [-0.1062, -0.0030] | 0.0358 | 0.1432 | not significant |
| R5 vs R1 | +0.0623 | [+0.0278, +0.0982] | 0.0003 | 0.0024 | significant at 0.05 |
| R1+R4 vs R5 | -0.0244 | [-0.0580, +0.0088] | 0.1543 | 0.4629 | not significant |
| R1+R6 vs R1 | +0.0530 | [+0.0248, +0.0829] | 0.0006 | 0.0042 | significant at 0.05 |
| R5+R6 vs R5 | +0.0381 | [+0.0096, +0.0680] | 0.0114 | 0.0570 | not significant |
| R5+R6 vs R1+R4+R6 | +0.0068 | [-0.0184, +0.0329] | 0.5947 | 1.0000 | not significant |
| R5+R6 vs R1+R6 | +0.0474 | [+0.0236, +0.0727] | 0.0001 | 0.0010 | significant at 0.05 |
