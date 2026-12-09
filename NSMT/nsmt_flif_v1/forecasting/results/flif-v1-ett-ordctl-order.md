# Test-time order / memory reliance of the final forecasting recipe, ETTh1 / ETTm1 (no training)

See order_eval_ordctl.py / order_eval_p32.py. R = 5; r = changed test MSE / normal - 1 (%). body: tokens shuffled for both paths, hippocampus output put back before the flat head; memoff: the Neocortex runs every token alone; all: as body, not put back.

| model | normal MSE (mean of 12) | body r % (min .. max) | runs r > 0 | order reading | memoff r % (min .. max) | runs r > 0 | memory reading | all r % |
|---|---|---|---|---|---|---|---|---|
| pop LIF (나), final recipe | 0.4053 | +6.18 (+0.40 .. +14.85) | 12/12 | relies | +7.66 (+2.32 .. +23.79) | 12/12 | relies | +96.9 |
| Spikformer(DE), same recipe | 0.4078 | +0.00 (+0.00 .. +0.00) | 0/12 | — (check: 0) | — | — | — | +91.3 |
| memoryless Neocortex (retrained), same recipe | 0.4050 | +0.00 (-0.00 .. +0.00) | 3/12 | — (check: 0) | — | — | — | +91.4 |

### body r % per cell (mean of 3 seeds; seeds 42 / 7 / 2026 in brackets)

| model | ETTh1 H96 | ETTh1 H720 | ETTm1 H96 | ETTm1 H720 |
|---|---|---|---|---|
| pop LIF (나), final recipe | +1.27 (+1.02 / +1.48 / +1.30) | +0.70 (+0.44 / +1.26 / +0.40) | +12.18 (+7.65 / +14.05 / +14.85) | +10.56 (+14.11 / +13.30 / +4.28) |
| Spikformer(DE), same recipe | +0.00 (+0.00 / +0.00 / +0.00) | +0.00 (+0.00 / +0.00 / +0.00) | +0.00 (+0.00 / +0.00 / +0.00) | +0.00 (+0.00 / +0.00 / +0.00) |
| memoryless Neocortex (retrained), same recipe | +0.00 (+0.00 / +0.00 / +0.00) | +0.00 (+0.00 / +0.00 / +0.00) | +0.00 (+0.00 / +0.00 / +0.00) | -0.00 (-0.00 / -0.00 / +0.00) |

### memoff r % per cell (mean of 3 seeds; seeds 42 / 7 / 2026 in brackets)

| model | ETTh1 H96 | ETTh1 H720 | ETTm1 H96 | ETTm1 H720 |
|---|---|---|---|---|
| pop LIF (나), final recipe | +4.41 (+2.32 / +5.35 / +5.57) | +6.52 (+5.25 / +8.72 / +5.58) | +10.94 (+5.16 / +23.79 / +3.87) | +8.78 (+7.55 / +15.52 / +3.28) |

### all r % per cell (mean of 3 seeds; seeds 42 / 7 / 2026 in brackets)

| model | ETTh1 H96 | ETTh1 H720 | ETTm1 H96 | ETTm1 H720 |
|---|---|---|---|---|
| pop LIF (나), final recipe | +96.32 (+96.01 / +96.18 / +96.77) | +62.81 (+62.87 / +62.63 / +62.91) | +147.02 (+139.21 / +152.41 / +149.45) | +81.42 (+83.84 / +85.11 / +75.31) |
| Spikformer(DE), same recipe | +96.22 (+94.65 / +96.63 / +97.39) | +61.89 (+61.02 / +62.32 / +62.33) | +137.12 (+136.80 / +136.59 / +137.98) | +69.80 (+67.61 / +71.25 / +70.55) |
| memoryless Neocortex (retrained), same recipe | +96.16 (+96.61 / +96.23 / +95.65) | +62.20 (+62.02 / +62.23 / +62.34) | +136.03 (+135.72 / +136.46 / +135.90) | +71.08 (+70.39 / +71.07 / +71.79) |
