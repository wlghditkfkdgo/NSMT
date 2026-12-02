# DH-SNN Neocortex with tau init matched to the token count (taum): does the readout depend on the input? (test set; report only)

Same definitions as flif-v1-nswap-dhsilent.md (check_dh_silent.one).

| run | spikes input / layer 0 / layer 1 | input diff | position diff | layer 0 silent |
|---|---|---|---|---|
| ETTh1 96 42 | 444146 / 88312 / 0 | 0.205 | 0.243 | no |
| ETTh1 96 7 | 377158 / 69724 / 0 | 0.193 | 0.266 | no |
| ETTh1 96 2026 | 526048 / 205377 / 0 | 0.441 | 0.308 | no |
| ETTh1 720 42 | 33147 / 0 / 0 | 0 | 0.221 | yes |
| ETTh1 720 7 | 25349 / 0 / 0 | 0 | 0.277 | yes |
| ETTh1 720 2026 | 91300 / 269 / 0 | 0.0528 | 0.219 | no |
| ETTm1 96 42 | 3811061 / 1260514 / 110 | 0.94 | 0.696 | no |
| ETTm1 96 7 | 3367261 / 2981339 / 15 | 1.36 | 0.863 | no |
| ETTm1 96 2026 | 4908620 / 4170889 / 86681 | 1.73 | 0.908 | no |
| ETTm1 720 42 | 4443708 / 2916857 / 17 | 1.14 | 0.656 | no |
| ETTm1 720 7 | 3431128 / 1391281 / 0 | 0.858 | 0.479 | no |
| ETTm1 720 2026 | 3393398 / 2343639 / 3182 | 1.01 | 0.745 | no |

runs whose readout is identical for every test sample: 2 / 12 (checked: every run with a silent layer 0 is one).
