# DH-SNN Neocortex: does the readout depend on the input? (test set, tested weights; report only)

readout = memd of the last DH layer. input diff = largest |readout(sample) − readout(first sample)| over all test samples, token positions and units; position diff = largest |readout(token t) − readout(token 0)| of the first sample. spikes = total spike count of the DH layer over the test pass.

| task | run | spikes input / layer 0 / layer 1 | input diff | position diff | layer 0 silent |
|---|---|---|---|---|---|
| ETT | ETTh1 96 42 | 4413 / 0 / 0 | 0 | 0.159 | yes |
| ETT | ETTh1 96 7 | 0 / 0 / 0 | 0 | 0.0797 | yes |
| ETT | ETTh1 96 2026 | 0 / 0 / 0 | 0 | 0.0559 | yes |
| ETT | ETTh1 720 42 | 0 / 0 / 0 | 0 | 0.0937 | yes |
| ETT | ETTh1 720 7 | 0 / 0 / 0 | 0 | 0.0895 | yes |
| ETT | ETTh1 720 2026 | 0 / 0 / 0 | 0 | 0.0594 | yes |
| ETT | ETTm1 96 42 | 729273 / 374631 / 0 | 0.0638 | 0.267 | no |
| ETT | ETTm1 96 7 | 0 / 0 / 0 | 0 | 0.175 | yes |
| ETT | ETTm1 96 2026 | 0 / 0 / 0 | 0 | 0.209 | yes |
| ETT | ETTm1 720 42 | 0 / 0 / 0 | 0 | 0.247 | yes |
| ETT | ETTm1 720 7 | 0 / 0 / 0 | 0 | 0.32 | yes |
| ETT | ETTm1 720 2026 | 0 / 0 / 0 | 0 | 0.301 | yes |
| MIT-BIH | 42 | 308724 / 75349 / 3245099 | 0.98 | 2.18 | no |
| MIT-BIH | 7 | 243522 / 217898 / 1816968 | 0.997 | 3.97 | no |
| MIT-BIH | 2026 | 776408 / 436723 / 1299329 | 1.08 | 2.89 | no |

ETT runs whose readout is identical for every test sample: 11 / 12 (checked: every run with a silent layer 0 is one).
