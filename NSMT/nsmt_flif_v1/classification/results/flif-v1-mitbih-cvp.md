# cvp (mb): past content vs position signal, test time only

## base

| run | base | d_memoff (%p F1 drop) | d_swap (draw min..max) | d_pos | recovered | share_pos | share_content | output norm base / memoff / swap / pos | pos acc base / memoff / token (chance) |
|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.919580 | 42.726 | 25.846 (25.640..26.220) | 21.023 | 21.703 | 0.508 | 0.605 | 26.68 / 4.76 / 26.27 / 14.90 | 0.721 / 0.321 / 0.283 (0.091) |
| 7 | 0.916718 | 38.857 | 24.000 (23.704..24.478) | 17.158 | 21.699 | 0.558 | 0.618 | 28.42 / 5.73 / 27.94 / 14.83 | 0.714 / 0.321 / 0.283 (0.091) |
| 2026 | 0.915101 | 42.432 | 31.012 (30.357..31.898) | 22.589 | 19.843 | 0.468 | 0.731 | 30.42 / 6.26 / 30.00 / 17.80 | 0.745 / 0.328 / 0.283 (0.091) |

readings: {"n": 3, "R1_content": true, "R2_position": true, "mean_d_swap": 26.952654785580105, "n_pos_swap": 3, "mean_d_memoff": 41.3381944100062, "mean_d_pos": 20.256473620732624, "mean_share_pos": 0.5113468888819148, "n_share_ge_half": 2, "n_share_defined": 3}

## fill

| run | base | d_memoff (%p F1 drop) | d_swap (draw min..max) | d_pos | recovered | share_pos | share_content | output norm base / memoff / swap / pos | pos acc base / memoff / token (chance) |
|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.914766 | 48.616 | 52.654 (52.371..52.806) | 52.081 | -3.465 | -0.071 | 1.083 | 76.44 / 53.65 / 76.19 / 52.42 | 0.512 / 0.420 / 0.283 (0.091) |
| 7 | 0.911447 | 55.077 | 54.878 (54.612..55.024) | 51.710 | 3.367 | 0.061 | 0.996 | 80.50 / 58.88 / 80.30 / 55.65 | 0.500 / 0.421 / 0.283 (0.091) |
| 2026 | 0.915341 | 50.863 | 55.563 (54.911..56.119) | 58.168 | -7.305 | -0.144 | 1.092 | 74.98 / 54.47 / 74.71 / 49.78 | 0.502 / 0.420 / 0.283 (0.091) |

readings: {"n": 3, "R1_content": true, "R2_position": false, "mean_d_swap": 54.36500443352594, "n_pos_swap": 3, "mean_d_memoff": 51.51886343955994, "mean_d_pos": 53.98627916971842, "mean_share_pos": -0.05124828016901931, "n_share_ge_half": 0, "n_share_defined": 3}

