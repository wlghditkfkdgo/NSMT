# Test-time order reliance of the nswap models (no training; report only)

See order_eval_nswap.py. R = 5. ETT: r = changed test MSE / normal − 1 (%), positive = worse; MIT-BIH: drop = normal − changed test macro-F1 (%p), positive = worse. body: tokens shuffled for both paths, hippocampus output put back (= neo, checked); all: as body, not put back (ETT: the flat head reads tokens at wrong positions; MIT-BIH = body, checked). memoff (not pre-registered; extra): the Neocortex runs every token alone.

| task | model | normal (mean) | body per unit | body mean | runs > 0 | order reading | memoff mean | runs > 0 | memoff reading | all mean |
|---|---|---|---|---|---|---|---|---|---|---|
| ETT | DH-SNN Neocortex, patch 32 | 0.4157 | ETTh1 H96 +4.90 / +5.15 / +4.98; ETTh1 H720 +4.42 / +3.44 / +3.66; ETTm1 H96 +1.79 / +0.78 / +1.15; ETTm1 H720 -0.09 / +1.03 / +0.26 | +2.62 | 11/12 | relies | +4.60 | 12/12 | relies | +109.17 |
| ETT | pop LIF (나) learnable tau, tau lr 0.02, patch 32 | 0.4187 | ETTh1 H96 +0.14 / +0.81 / +2.69; ETTh1 H720 +0.99 / +1.01 / -0.19; ETTm1 H96 +0.58 / +0.70 / +1.46; ETTm1 H720 +0.10 / +0.13 / +0.43 | +0.74 | 11/12 | relies | +1.57 | 11/12 | relies | +111.17 |
| ETT | memory+f-LIF, patch 8 / 4 | 0.4125 | ETTh1 H96 +3.69 / +1.78 / +5.41; ETTh1 H720 +9.73 / +4.18 / +1.38; ETTm1 H96 +2.96 / +1.22 / +1.33; ETTm1 H720 +1.50 / +5.24 / +3.50 | +3.49 | 12/12 | relies | +4.34 | 12/12 | relies | +98.00 |
| ETT | f-LIF q = 1 (alpha 0.7), patch 8 / 4 | 0.4122 | ETTh1 H96 +3.90 / +3.86 / +3.65; ETTh1 H720 +0.84 / +0.78 / +1.36; ETTm1 H96 +15.74 / +10.97 / +6.49; ETTm1 H720 +4.60 / +10.08 / +12.92 | +6.27 | 12/12 | relies | +11.44 | 12/12 | relies | +99.38 |
| ETT | memory+f-LIF, patch 16 / 8 | 0.4136 | ETTh1 H96 +6.16 / +5.78 / +7.73; ETTh1 H720 +7.08 / +4.89 / +9.34; ETTm1 H96 +3.82 / +2.26 / +1.42; ETTm1 H720 +7.31 / +6.02 / +5.64 | +5.62 | 12/12 | relies | +6.81 | 12/12 | relies | +104.52 |
| ETT | f-LIF q = 1 (alpha 0.7), patch 16 / 8 | 0.4153 | ETTh1 H96 +5.37 / +4.94 / +3.78; ETTh1 H720 +4.29 / +2.52 / +4.55; ETTm1 H96 +5.24 / +0.63 / +3.70; ETTm1 H720 +3.19 / +4.96 / +4.33 | +3.96 | 12/12 | relies | +5.89 | 12/12 | relies | +103.91 |
| MIT-BIH | DH-SNN Neocortex, patch 32 | 91.7907 | +11.97 / +12.67 / +13.19 | +12.61 | 3/3 | relies | +31.12 | 3/3 | relies | +12.61 |
| MIT-BIH | pop LIF (나) learnable tau, tau lr 0.02, patch 32 | 91.5126 | +17.70 / +17.35 / +19.70 | +18.25 | 3/3 | relies | +39.08 | 3/3 | relies | +18.25 |
| MIT-BIH | memory+f-LIF, patch 8 / 4 | 87.2264 | +14.32 / +14.38 / +12.34 | +13.68 | 3/3 | relies | +11.22 | 3/3 | relies | +13.68 |
| MIT-BIH | f-LIF q = 1 (alpha 0.7), patch 8 / 4 | 88.8706 | +11.62 / +8.75 / +8.22 | +9.53 | 3/3 | relies | +60.29 | 3/3 | relies | +9.53 |
| MIT-BIH | memory+f-LIF, patch 16 / 8 | 89.8844 | +13.13 / +13.99 / +12.16 | +13.09 | 3/3 | relies | +19.35 | 3/3 | relies | +13.09 |
| MIT-BIH | f-LIF q = 1 (alpha 0.7), patch 16 / 8 | 89.9912 | +5.26 / +7.60 / +7.95 | +6.94 | 3/3 | relies | +22.37 | 3/3 | relies | +6.94 |

Units: ETT cells ETTh1 H96, H720, ETTm1 H96, H720 with seeds 42 / 7 / 2026 each; MIT-BIH seeds 42 / 7 / 2026.

## memory+f-LIF: which past steps are kept (q 0.5, Pearson over all units; pooled over runs, steps t >= 2)

lag = t − j (1 = the step just before). "share kept" = kept / offered at that lag. Without any preference every past step would be kept with share round(J / 2) / J (about 0.5). mean kept lag vs the mean lag a uniform choice would give.

| task | model | neuron | share kept, lag 1 | lag 2 | lag 3 | largest lag | mean kept lag | uniform | ratio |
|---|---|---|---|---|---|---|---|---|---|
| ETT | memory+f-LIF, patch 8 / 4 | encoding_neo.emb_lif.neuron | 0.698 | 0.774 | 0.528 | 23: 0.705 | 7.62 | 8.36 | 0.912 |
| ETT | memory+f-LIF, patch 8 / 4 | time_block.Mem.0.lif.neuron | 0.673 | 0.779 | 0.484 | 23: 0.723 | 7.80 | 8.36 | 0.933 |
| ETT | memory+f-LIF, patch 8 / 4 | time_block.Mem.1.lif.neuron | 0.681 | 0.775 | 0.481 | 23: 0.706 | 7.81 | 8.36 | 0.934 |
| ETT | memory+f-LIF, patch 16 / 8 | encoding_neo.emb_lif.neuron | 0.726 | 0.653 | 0.521 | 11: 0.688 | 3.97 | 4.38 | 0.907 |
| ETT | memory+f-LIF, patch 16 / 8 | time_block.Mem.0.lif.neuron | 0.717 | 0.644 | 0.508 | 11: 0.696 | 4.02 | 4.38 | 0.917 |
| ETT | memory+f-LIF, patch 16 / 8 | time_block.Mem.1.lif.neuron | 0.722 | 0.627 | 0.497 | 11: 0.684 | 4.03 | 4.38 | 0.921 |
| MIT-BIH | memory+f-LIF, patch 8 / 4 | encoding_neo.emb_lif.neuron | 0.221 | 0.929 | 0.185 | 45: 0.548 | 15.53 | 15.67 | 0.991 |
| MIT-BIH | memory+f-LIF, patch 8 / 4 | time_block.Mem.0.lif.neuron | 0.285 | 0.931 | 0.215 | 45: 0.381 | 15.44 | 15.67 | 0.985 |
| MIT-BIH | memory+f-LIF, patch 8 / 4 | time_block.Mem.1.lif.neuron | 0.291 | 0.932 | 0.215 | 45: 0.398 | 15.40 | 15.67 | 0.983 |
| MIT-BIH | memory+f-LIF, patch 16 / 8 | encoding_neo.emb_lif.neuron | 0.456 | 0.831 | 0.411 | 22: 0.400 | 7.33 | 8.01 | 0.915 |
| MIT-BIH | memory+f-LIF, patch 16 / 8 | time_block.Mem.0.lif.neuron | 0.492 | 0.829 | 0.408 | 22: 0.439 | 7.30 | 8.01 | 0.912 |
| MIT-BIH | memory+f-LIF, patch 16 / 8 | time_block.Mem.1.lif.neuron | 0.694 | 0.823 | 0.559 | 22: 0.365 | 6.46 | 8.01 | 0.806 |

run time per evaluation: 20-736 s
