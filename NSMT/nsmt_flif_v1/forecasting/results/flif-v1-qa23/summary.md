# qa23 / E25 judge (SWA validation screen), sha 9f060c244 (ETT) / 650bbcf16 (MIT-BIH), tag exp/nsmt-flif-neo-20261222-qa23-prereg

## F (rd_pop_lif_memd)
- MIT-BIH: label no clear difference, bar not met, mean -0.062 %p, d = -0.210, -0.281, +0.307; E 1.0030 [1.0030, 1.0030]
- ETT: label no clear difference, bar not met, R -0.368 %, r < 0 in 9 / 12; E 1.0009 [1.0009, 1.0009]
- screen: **stop** (no bar met (with energy <= 1.5)); setting status {"mit": ["not", "ok"], "ett": ["not", "ok"]}
- report (mit, no verdict; reference label = the registered thresholds without the rounding box): averaging mean +0.183 %p (+3 / -0, reference no clear difference); restart + extra training mean -0.425 %p (+0 / -3, reference no clear difference); BN recomputation mean +0.181 %p (+2 / -1, reference no clear difference); total mean -0.062 %p (+1 / -2, reference no clear difference)
- report (ett, no verdict; reference label = the registered thresholds without the rounding box): averaging mean -0.088 % (+2 / -10, reference no clear difference); restart + extra training mean -0.324 % (+5 / -7, reference no clear difference); BN recomputation mean +0.044 % (+9 / -3, reference no clear difference); total mean -0.368 % (+3 / -9, reference no clear difference)

## Spikformer(DE) (spkall_lif)
- MIT-BIH: label no clear difference, bar not met, mean -0.143 %p, d = -0.190, -0.400, +0.162; E 1.0024 [1.0024, 1.0024]
- ETT: label no clear difference, bar not met, R -0.170 %, r < 0 in 8 / 12; E 1.0012 [1.0012, 1.0012]
- screen: **stop** (no bar met (with energy <= 1.5)); setting status {"mit": ["not", "ok"], "ett": ["not", "ok"]}
- report (mit, no verdict; reference label = the registered thresholds without the rounding box): averaging mean +0.374 %p (+3 / -0, reference no clear difference); restart + extra training mean -0.368 %p (+0 / -3, reference no clear difference); BN recomputation mean -0.149 %p (+1 / -2, reference no clear difference); total mean -0.143 %p (+1 / -2, reference no clear difference)
- report (ett, no verdict; reference label = the registered thresholds without the rounding box): averaging mean -0.107 % (+3 / -9, reference no clear difference); restart + extra training mean -0.179 % (+4 / -8, reference no clear difference); BN recomputation mean +0.116 % (+6 / -6, reference no clear difference); total mean -0.170 % (+4 / -8, reference no clear difference)

## interaction (report): MIT-BIH d_F - d_SF mean +0.081 %p; ETT r_F - r_SF mean -0.198 %

## runs (b, N, K, steps, move_last, move_swa, bn_batches)
- mit F  s42: b 29 N 30 K 8 steps 960 move 1.136962e-01 / 6.136985e-02 bn 120
- mit F  s7: b 29 N 30 K 8 steps 960 move 1.127893e-01 / 6.374861e-02 bn 120
- mit F  s2026: b 29 N 30 K 8 steps 960 move 1.105565e-01 / 6.119379e-02 bn 120
- mit Spikformer(DE)  s42: b 29 N 30 K 8 steps 960 move 1.283895e-01 / 7.090921e-02 bn 120
- mit Spikformer(DE)  s7: b 29 N 30 K 8 steps 960 move 1.307696e-01 / 7.066296e-02 bn 120
- mit Spikformer(DE)  s2026: b 29 N 30 K 8 steps 960 move 1.215865e-01 / 6.733320e-02 bn 120
- ett F ETTh1:96 s42: b 12 N 16 K 4 steps 532 move 1.587157e-02 / 9.154910e-03 bn 133
- ett F ETTh1:96 s7: b 4 N 8 K 2 steps 266 move 1.336743e-02 / 7.265909e-03 bn 133
- ett F ETTh1:96 s2026: b 7 N 11 K 3 steps 399 move 1.522415e-02 / 8.608214e-03 bn 133
- ett F ETTh1:720 s42: b 6 N 10 K 3 steps 369 move 3.073407e-02 / 1.762359e-02 bn 123
- ett F ETTh1:720 s7: b 7 N 11 K 3 steps 369 move 3.068723e-02 / 1.751717e-02 bn 123
- ett F ETTh1:720 s2026: b 5 N 9 K 3 steps 369 move 3.238570e-02 / 1.866421e-02 bn 123
- ett F ETTm1:96 s42: b 0 N 4 K 1 steps 538 move 4.008693e-02 / 2.004346e-02 bn 538
- ett F ETTm1:96 s7: b 1 N 5 K 2 steps 1076 move 4.939297e-02 / 2.708614e-02 bn 538
- ett F ETTm1:96 s2026: b 2 N 6 K 2 steps 1076 move 4.547869e-02 / 2.470541e-02 bn 538
- ett F ETTm1:720 s42: b 5 N 9 K 3 steps 1584 move 8.999581e-02 / 5.531815e-02 bn 528
- ett F ETTm1:720 s7: b 4 N 8 K 2 steps 1056 move 8.253545e-02 / 4.719022e-02 bn 528
- ett F ETTm1:720 s2026: b 4 N 8 K 2 steps 1056 move 8.175187e-02 / 4.685917e-02 bn 528
- ett Spikformer(DE) ETTh1:96 s42: b 4 N 8 K 2 steps 266 move 1.594343e-02 / 8.683583e-03 bn 133
- ett Spikformer(DE) ETTh1:96 s7: b 7 N 11 K 3 steps 399 move 1.885832e-02 / 1.068567e-02 bn 133
- ett Spikformer(DE) ETTh1:96 s2026: b 9 N 13 K 4 steps 532 move 2.064573e-02 / 1.197562e-02 bn 133
- ett Spikformer(DE) ETTh1:720 s42: b 6 N 10 K 3 steps 369 move 3.534871e-02 / 2.053055e-02 bn 123
- ett Spikformer(DE) ETTh1:720 s7: b 13 N 17 K 5 steps 615 move 3.742115e-02 / 2.282639e-02 bn 123
- ett Spikformer(DE) ETTh1:720 s2026: b 5 N 9 K 3 steps 369 move 3.728413e-02 / 2.168255e-02 bn 123
- ett Spikformer(DE) ETTm1:96 s42: b 0 N 4 K 1 steps 538 move 4.878066e-02 / 2.439033e-02 bn 538
- ett Spikformer(DE) ETTm1:96 s7: b 4 N 8 K 2 steps 1076 move 4.563302e-02 / 2.540770e-02 bn 538
- ett Spikformer(DE) ETTm1:96 s2026: b 5 N 9 K 3 steps 1614 move 5.641038e-02 / 3.242627e-02 bn 538
- ett Spikformer(DE) ETTm1:720 s42: b 13 N 17 K 5 steps 2640 move 4.913980e-02 / 2.734453e-02 bn 528
- ett Spikformer(DE) ETTm1:720 s7: b 8 N 12 K 3 steps 1584 move 6.039534e-02 / 3.428548e-02 bn 528
- ett Spikformer(DE) ETTm1:720 s2026: b 3 N 7 K 2 steps 1056 move 1.005790e-01 / 5.755056e-02 bn 528

## report from swa_result.json (no verdict)
- mit F: tensors never updated by AdamW (no gradient) up to 0 per run []; firing rate SWA / A0 mean 1.0006; phase seconds (sum over runs) source_checks 0, gate_val 23, swa_train 807, bn 163, sealed 419, interp 54; GPU peak allocated 1647 MiB
  - interpolation mit F  seed 42 (w_hat -> w_SWA, BN recomputed): t 0.0: 0.915323, t 0.2: 0.916153, t 0.4: 0.911817, t 0.6: 0.914569, t 0.8: 0.915875, t 1.0: 0.910117
- mit Spikformer(DE): tensors never updated by AdamW (no gradient) up to 0 per run []; firing rate SWA / A0 mean 1.0014; phase seconds (sum over runs) source_checks 0, gate_val 10, swa_train 300, bn 53, sealed 167, interp 55; GPU peak allocated 1257 MiB
  - interpolation mit Spikformer(DE)  seed 42 (w_hat -> w_SWA, BN recomputed): t 0.0: 0.907824, t 0.2: 0.914768, t 0.4: 0.912982, t 0.6: 0.913830, t 0.8: 0.913911, t 1.0: 0.911691
- ett F: tensors never updated by AdamW (no gradient) up to 1 per run ['inner.weak_decoder.recon2.weight']; firing rate SWA / A0 mean 1.0009; phase seconds (sum over runs) source_checks 0, gate_val 139, swa_train 1513, bn 1231, sealed 1617, interp 47; GPU peak allocated 624 MiB
  - interpolation ett F ETTh1:96 seed 42 (w_hat -> w_SWA, BN recomputed): t 0.0: 0.548538, t 0.2: 0.548353, t 0.4: 0.548113, t 0.6: 0.548279, t 0.8: 0.548538, t 1.0: 0.548942
- ett Spikformer(DE): tensors never updated by AdamW (no gradient) up to 0 per run []; firing rate SWA / A0 mean 1.0017; phase seconds (sum over runs) source_checks 0, gate_val 76, swa_train 806, bn 527, sealed 1015, interp 17; GPU peak allocated 444 MiB
  - interpolation ett Spikformer(DE) ETTh1:96 seed 42 (w_hat -> w_SWA, BN recomputed): t 0.0: 0.551425, t 0.2: 0.551227, t 0.4: 0.551002, t 0.6: 0.550843, t 0.8: 0.550784, t 1.0: 0.550654
