# AD reference: uniform random scores (5 draws, mean ± sd; same protocol and metric code as train_ad.py)

| dataset | test points | anomaly share | AUC-PR | AUC-ROC | raw F1 | PA P | PA R | PA F1 |
|---|---|---|---|---|---|---|---|---|
| SMD | 708400 | 0.0416 | 4.16 ± 0.02 | 49.95 ± 0.10 | 0.93 ± 0.08 | 86.55 ± 0.26 | 74.06 ± 1.44 | 79.81 ± 0.94 |
| MSL | 7363000 | 0.1055 | 10.54 ± 0.01 | 49.98 ± 0.04 | 1.82 ± 0.02 | 90.34 ± 0.01 | 79.50 ± 0.15 | 84.57 ± 0.09 |
| SMAP | 42751800 | 0.1279 | 12.79 ± 0.01 | 50.00 ± 0.01 | 1.85 ± 0.01 | 93.26 ± 0.01 | 94.38 ± 0.03 | 93.82 ± 0.02 |
| PSM | 8774200 | 0.2774 | 27.73 ± 0.01 | 49.99 ± 0.02 | 1.92 ± 0.00 | 97.32 ± 0.01 | 94.54 ± 0.09 | 95.91 ± 0.04 |

Values in %. Point-adjusted (PA) scores mark a whole labelled segment once one of its points is above the threshold.
