# qa13 diagnostics — readout (report only; eval sha f342105ba)

Per-position recall R^2 (lags 2 / 3 / 4), token-mean class probe macro-F1 (%), per training condition (query source) and readout; mean over seeds 42 / 7 / 2026 (per-seed values in the json).

| trained with | readout | R^2 lag 2 | lag 3 | lag 4 | class F1 | const share | rate |
|---|---|---|---|---|---|---|---|
| memd | pre | 0.7969 | 0.7765 | 0.7714 | 55.37 | 0.000 | — |
| memd | post | 0.7956 | 0.7792 | 0.7757 | 59.58 | 0.000 | — |
| memd | spk | 0.7205 | 0.7101 | 0.7106 | 60.72 | 0.059 | 0.1704 |
| memd | current token | 0.3949 | 0.2336 | 0.1502 | 26.96 | — | — |
| memr | pre | 0.7955 | 0.7765 | 0.7726 | 53.52 | 0.000 | — |
| memr | post | 0.7971 | 0.7821 | 0.7800 | 59.46 | 0.000 | — |
| memr | spk | 0.7250 | 0.7166 | 0.7216 | 61.91 | 0.045 | 0.2145 |
| memr | current token | 0.3949 | 0.2336 | 0.1502 | 26.96 | — | — |
| spkd | pre | 0.7979 | 0.7804 | 0.7776 | 54.71 | 0.000 | — |
| spkd | post | 0.7989 | 0.7857 | 0.7852 | 60.57 | 0.000 | — |
| spkd | spk | 0.7305 | 0.7246 | 0.7298 | 63.06 | 0.049 | 0.2004 |
| spkd | current token | 0.3949 | 0.2336 | 0.1502 | 26.96 | — | — |

| trained with | test F1 (RESULT) | attention adds / beat | q_bn in const share | q_bn out zero share |
|---|---|---|---|---|
| memd | 91.713 | 31,239 | 0.000 | 0.000 |
| memr | 91.374 | 32,145 | 0.000 | 0.000 |
| spkd | 91.629 | 30,790 | 0.049 | 0.000 |
