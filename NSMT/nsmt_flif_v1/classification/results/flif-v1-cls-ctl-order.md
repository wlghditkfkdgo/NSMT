# Test-time order / memory reliance of pop LIF (나) on MIT-BIH and Sleep-EDF (no training)

See order_eval_ctl.py. R = 5; drop = normal − changed test macro-F1 (%p; positive = worse). body: tokens shuffled for both paths, hippocampus output put back; neo: only the Neocortex reads the shuffled tokens; memoff: the Neocortex runs every token alone; all: as body, not put back (MIT-BIH = body; Sleep: the head reads a random epoch). changed = share of test samples whose prediction changes.

| task | model | normal macro-F1 | body drop %p (per unit) | mean | order reading | memoff drop %p (per unit) | mean | memory reading | body changed % | all drop %p |
|---|---|---|---|---|---|---|---|---|---|---|
| MIT-BIH | pop LIF (나) | 91.71 | +18.77 / +14.04 / +24.00 | +18.93 | relies | +42.73 / +38.86 / +42.43 | +41.34 | relies | 7.96 | +18.93 |
| MIT-BIH | pop LIF (나), memoryless Neocortex (retrained) | 91.36 | +0.00 / +0.00 / +0.00 | +0.00 | — (check: body = normal) | — | — | — | 0.00 | +0.00 |
| Sleep-EDF | pop LIF (나) | 74.70 | +8.68 / +3.38 / +6.13 / +3.88 / +4.30 | +5.28 | relies | +14.31 / +8.12 / +16.94 / +15.56 / +12.81 | +13.55 | relies | 13.57 | +11.27 |
| Sleep-EDF | pop LIF (나), memoryless Neocortex (retrained) | 73.99 | +0.00 / +0.00 / +0.00 / +0.00 / +0.00 | +0.00 | — (check: body = normal) | — | — | — | 0.00 | +11.12 |

Units: MIT-BIH seeds 42 / 7 / 2026, Sleep-EDF folds 0 / 1 / 2 / 3 / 4 (in this order).
run time per model: 15-71 s
