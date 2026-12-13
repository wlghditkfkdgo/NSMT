# qa13 diagnostics — kd (report only; eval sha f342105ba)

Training-mode pass on a fixed training subset (BatchNorm train mode, Dropout off), means over batches and seeds. Task loss as in training (MIT-BIH class-weighted CE, ETT L1). Gradient norms w.r.t. the trainable Neocortex parameters (surrogate gradients of the spiking path). Loss ratios are not optimisation influence; grad kd / grad task is the ratio of the batch sums of the norms; the cosine column is the mean of the defined per-batch cosines (a mean near 0 does not show per-batch orthogonality; Codex I P2); kd baselines are in-batch (zero prediction = target mean square; per-unit mean; per-position-and-unit mean).

| task | model | lambda | task loss | kd loss | lambda x kd / task | grad kd / grad task | grad cosine | kd zero-pred | kd mean-pred | kd pos-mean-pred | rate (train BN) | all-zero (train BN) | rate (eval BN) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ett | kd | 0.9/1/2 | 0.4798 | 0.0497 | 0.130 | 0.531 | +0.067 | 0.0981 | 0.0781 | 0.0774 | 0.2027 | 0.042 | 0.2019 |
| ett | kd_nml | 0.9/1/2 | 0.4795 | 0.0396 | 0.102 | 0.376 | +0.018 | 0.1007 | 0.0791 | 0.0786 | 0.1610 | 0.275 | 0.1608 |
| ett | kd_nshuf | 0.9/1/2 | 0.4825 | 0.0601 | 0.157 | 0.807 | +0.011 | 0.1000 | 0.0794 | 0.0788 | 0.2603 | 0.052 | 0.2562 |
| ett | kd_ntrep | 0.9/1/2 | 0.4794 | 0.0302 | 0.082 | 0.290 | +0.001 | 0.0954 | 0.0760 | 0.0755 | 0.2181 | 0.116 | 0.2187 |
| mit | kd | 5 | 0.0072 | 0.0193 | 13.320 | 0.209 | +0.004 | 0.0807 | 0.0596 | 0.0469 | 0.1423 | 0.000 | 0.1421 |
| mit | kd_nml | 5 | 0.0151 | 0.0190 | 6.358 | 0.183 | +0.006 | 0.0724 | 0.0555 | 0.0440 | 0.1076 | 0.000 | 0.1063 |
| mit | kd_nshuf | 5 | 0.0142 | 0.0254 | 9.075 | 0.665 | +0.025 | 0.0745 | 0.0542 | 0.0418 | 0.1182 | 0.000 | 0.1190 |
| mit | kd_ntrep | 5 | 0.0129 | 0.0158 | 6.182 | 0.145 | +0.007 | 0.0691 | 0.0536 | 0.0420 | 0.1660 | 0.000 | 0.1665 |
