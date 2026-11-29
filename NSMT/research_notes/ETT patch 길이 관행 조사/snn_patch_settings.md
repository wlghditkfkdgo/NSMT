# Token / patch settings of SNN time-series forecasters (ETT, input 96)

Research date: 2026-11-29. Code was read at the exact commits named below (GitHub API + raw files; SpikF from the local clone `/home/yschoi/SpikF` with `git show HEAD:<file>`, because that working tree has local edits). "Not verified" marks anything I could not check in a primary source.

Reference point for the reader: the setting under judgment is patch length 32, stride 16 at input 96. With PatchTST-style end padding (one extra stride of padding) that gives 6 tokens; without padding, (96 - 32) / 16 + 1 = 5 tokens. The patches overlap by 16 steps.

## Q1. SpikF (paper + official code): how is the input of 96 cut into patches, and is there a patch-number sensitivity study?

### Takeaway
SpikF ("SpikF: Spiking Fourier Network for Efficient Long-term Prediction", Wu, Huo, Chen, ICML 2025, PMLR 267) splits the input into N non-overlapping patches of length L/N. Its released ETT code uses N = 48, so the input of 96 becomes 48 patches of length 2. The paper never states N in its hyperparameter table. Its sensitivity studies cover patch *dimension* (embedding width), temporal resolution Ts and look-back length, not patch number or patch length.

### Cited Findings
- Paper identity: "SpikF: Spiking Fourier Network for Efficient Long-term Prediction", Wenjie Wu, Dexuan Huo, Hong Chen, ICML 2025, PMLR vol. 267, pp. 67342–67368 — [PMLR page](https://proceedings.mlr.press/v267/wu25m.html); [ICML poster](https://icml.cc/virtual/2025/poster/46411). Official code: [WWJ-creator/SpikF](https://github.com/WWJ-creator/SpikF), README: "(ICML, 2025)".
- Paper, Sec. 3.3 Spiking Patch Encoder: "the input time-series signal is segmented into patches, each of which is processed through a shared learnable linear layer … as being put forward by PatchTST". Eq. (5): p_k = x_{(L/N)(k−1)+1 : (L/N)k}, "where N is the number of patches and we assume L can be divided by N" (so patches do not overlap; stride = patch length). Each patch goes through S_enc = SN(BN(LN(p_k))), then is upsampled Ts times by zero-order hold — [SpikF PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wu25m/wu25m.pdf)
- Paper, Table 7 (hyperparameters) lists only Ts, Layers, d_patch, d_hidden, batch size, lr, epochs. ETTh: Ts 16, 1 layer, d_patch 32, d_hidden 720, batch 32, lr 5e-4, 5 epochs. ETTm: same but 10 epochs. Electricity: Ts 4, 2 layers, d_patch 16. Search ranges: layers {1, 2, 4}, patch dimension {8, 16, 32, 64}, hidden {180, 360, 540, 720}. No patch-number or patch-length column — [SpikF PDF, App. B.3 / Table 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wu25m/wu25m.pdf)
- Paper, App. C.3 "Sensitivity to Patch Dimension": patch dimension varied over {4, 8, 16, 32} on ETTh1, ETTm1, ETTm2 at look-back 96 / horizon 720; "average variation of 1.2%", ETTm2 0.5%. This is the embedding width, not the patch length — [SpikF PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wu25m/wu25m.pdf)
- Paper, main-text sensitivity: Ts ∈ {1, 2, 4, 8, 16} at look-back 96 / horizon 720 ("average variation of only 3.7%"). Look-back ∈ {48, 96, 192, 336, 720}: loss generally decreases with longer input — [SpikF PDF, Sec. 4 / Fig. 4–5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wu25m/wu25m.pdf)
- Paper, Fig. 2 caption: S-FFT complexity is plotted "for an input length of L = 48" on ETTh1. The FFT runs along the patch axis (`time2freq = nn.Linear(patch_num, patch_num // 2 + 1)` in code), so this 48 matches 48 patches — [SpikF PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wu25m/wu25m.pdf); [models/SpikF.py @041e398](https://github.com/WWJ-creator/SpikF/blob/041e398/models/SpikF.py)
- Paper: look-back is fixed at 96 for all datasets except Solar-Energy (128, "following (Lv et al., 2024b)") — [SpikF PDF, App. B.1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wu25m/wu25m.pdf)
- Code, `run_long.py` @ commit 041e398 ("release"): `--seq_len` default 96, `--T` default 16, `--patch_num` default 48, `--patch_dim` default 32, `--hidden_dim` default 720, `--levels` default 2 — [run_long.py](https://github.com/WWJ-creator/SpikF/blob/041e398/run_long.py)
- Code, `models/SpikF.py` @041e398: `SPE.patch_projector = nn.Linear(input_len // patch_num, patch_dim)`. Forward: `x.view(B, patch_num, L // patch_num, D)` (a non-overlapping reshape, so stride = patch length), then `x.repeat(self.T, …)` (the Ts repeat). Shape becomes (T, B, patch_dim, patch_num, D), so each variate D is kept separate (channel-independent) — [models/SpikF.py](https://github.com/WWJ-creator/SpikF/blob/041e398/models/SpikF.py)
- Code, released scripts @041e398. `scripts/run_ETTh1.sh`, `run_ETTh2.sh`, `run_ETTm1.sh`, `run_ETTm2.sh`, `run_exchange.sh`: `--seq_len 96 --levels 1 --patch_dim 32 --T 16 --hidden_dim 720`, no `--patch_num`, so 48 patches of length 2. `run_weather.sh`: `--hidden_dim 360 --patch_dim 32 --T 16`, seq 96 (48 × 2). `run_ECL.sh`: `--patch_dim 16 --T 4 --levels 2`, seq 96 (48 × 2). `run_solar-energy.sh`: `--seq_len 168 --patch_num 84 --patch_dim 16 --T 4 --hidden_dim 360 --levels 2` (84 × 2). `run_traffic.sh` has an empty `--patch_dim` value (script defect) — [scripts/](https://github.com/WWJ-creator/SpikF/tree/041e398/scripts)
- Conflict: the paper says Solar look-back is 128, but the released Solar script uses `seq_len 168` with `patch_num 84`. Every released script still gives patch length 2 — [SpikF PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wu25m/wu25m.pdf) vs [scripts/run_solar-energy.sh](https://github.com/WWJ-creator/SpikF/blob/041e398/scripts/run_solar-energy.sh)
- The SNN baselines in SpikF's ETT Table 12 (SpikeRNN, iSpikformer) "are equipped with SPE", SpikF's own patch encoder. In the repo, `models/iSpikformer.py` and `models/SpikeRNN.py` reuse the same `SPE` (`nn.Linear(input_len // patch_num, patch_dim)`) — [SpikF PDF, App. "More benchmarks"](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wu25m/wu25m.pdf); [models/iSpikformer.py](https://github.com/WWJ-creator/SpikF/blob/041e398/models/iSpikformer.py)
- In SpikF's iSpikformer re-implementation, Q/K/V are reshaped to (T, B, pd, D, pn) and `attn = q @ k^T` is D × D. Attention therefore runs over the D variates (inverted); each variate carries its 48 patch values per embedding channel — [models/iSpikformer.py](https://github.com/WWJ-creator/SpikF/blob/041e398/models/iSpikformer.py)

### Inferences
- In SpikF the "patch" is effectively a 2-step local projection (96 → 48 × 2). It is a very fine split and the opposite end from 32/16.
- The SpikF ETT rows that other papers cite (SpikF, and SpikeRNN / iSpikformer "with SPE") all come from this 48 × 2 encoder.

### Gaps
- The paper's text and tables never give N for any dataset. N = 48 comes from code defaults and released scripts plus the Fig. 2 "L = 48" caption (consistent, but an inference for the paper itself).
- Which patch number was used in the look-back study (48 → 720) is not stated. Not verified.

## Q2. SeqSNN (Lv et al., ICML 2024; microsoft/SeqSNN): how do Spikformer, iSpikformer, SpikeTCN, SpikeRNN / SpikeGRU tokenise the input?

### Takeaway
SeqSNN uses no patches anywhere. Spikformer (and QKFormer / Spikingformer / CPG / RPE variants) uses one token per input time step (168 tokens on Electricity / Solar, 12 on METR-LA / PEMS-BAY). iSpikformer uses one token per variate. SpikeTCN convolves over raw time steps, and SpikeRNN / GRU recur over them. The SNN time axis is a separate Ts = 4 axis made by a conv spike encoder. SeqSNN has no ETT configs at all.

### Cited Findings
- Paper: "Efficient and Effective Time-Series Forecasting with Spiking Neural Networks", Changze Lv, Yansen Wang, Dongqi Han, Xiaoqing Zheng, Xuanjing Huang, Dongsheng Li, ICML 2024. The main table covers 4 benchmarks (Metr-la, Pems-bay, Solar, Electricity). The paper text has no "ETT" and no "patch" — [arXiv 2402.01533](https://arxiv.org/abs/2402.01533)
- Paper, Sec. 3.2 "Temporal Alignment": "we divide a time step ∆T of the time series into Ts segments … ∆T = Ts ∆t". Spike trains are B × Ts × T × C (T = history length, C = variates). The appendix sets "step Ts = 4" — [arXiv 2402.01533](https://arxiv.org/abs/2402.01533)
- Repo tree @ commit 15cbacb123 (2026-02-08, "Add RPE [NeurIPS 2025]"): `exp/forecast/` has configs only for electricity, metr-la, pems-bay and solar (spikformer, ispikformer, spikernn, spikegru, tcn, snn, qkformer, spikingformer, CPG, xnor / gray / log RPE variants). No ETT config — [SeqSNN exp/forecast](https://github.com/microsoft/SeqSNN/tree/15cbacb123/exp/forecast)
- Dataset windows: `electricity.yml` window 168; `solar.yml` window 168; `metr-la.yml` and `pems-bay.yml` window 12 — [exp/forecast/dataset/](https://github.com/microsoft/SeqSNN/tree/15cbacb123/exp/forecast/dataset)
- `spikformer_electricity.yml`: window 168, horizon 24, `type: Spikformer`, dim 256, d_ff 1024, depths 2, `num_steps: 4`, heads 8, `pe_type: neuron`, `pe_mode: add`, `num_pe_neuron: 40` — [spikformer_electricity.yml](https://github.com/microsoft/SeqSNN/blob/15cbacb123/exp/forecast/spikformer/spikformer_electricity.yml)
- `SeqSNN/network/snn/spikformer.py`: `ConvEncoder` applies `Conv2d(1, num_steps, kernel_size=(1, 3))` over (B, 1, C, L), giving (T, B, C, L) spikes. The forward transposes to (T, B, L, C), applies `nn.Linear(C [+PE], dim)` per time step, and runs blocks on (T, B, L, D). So tokens = the L input time steps, and T = num_steps is a separate axis — [spikformer.py](https://github.com/microsoft/SeqSNN/blob/15cbacb123/SeqSNN/network/snn/spikformer.py)
- `ispikformer_electricity.yml`: window 168, `type: iSpikformer`, dim 256, depths 2, `num_steps: 4`, `encoder_type: conv`, runner `vsts` with `valid_variates: 321` — [ispikformer_electricity.yml](https://github.com/microsoft/SeqSNN/blob/15cbacb123/exp/forecast/ispikformer/ispikformer_electricity.yml)
- `ispikformer.py`: `DataEmbedding_inverted(max_length, dim)` with `value_embedding = nn.Linear(c_in = window, d_model)`. Forward: (T, B, L, C) → permute → (TB, C, L) → Linear → (T, B, C, H). So tokens = variates (C tokens), each embedding the whole window (comment: "# T B C H") — [ispikformer.py](https://github.com/microsoft/SeqSNN/blob/15cbacb123/SeqSNN/network/snn/ispikformer.py)
- `spiketcn2d_electricity.yml`: `SNN_TCN2D`, kernel_size 16, num_levels 3, dilation 2, `num_steps: 4`, window 168. The TCN convolves along the raw time axis (shapes "B, H, C, L") — [spiketcn2d_electricity.yml](https://github.com/microsoft/SeqSNN/blob/15cbacb123/exp/forecast/tcn/spiketcn2d_electricity.yml); [spike_tcn.py](https://github.com/microsoft/SeqSNN/blob/15cbacb123/SeqSNN/network/snn/spike_tcn.py)
- `spikernn_electricity.yml`: `SpikeRNN`, hidden 128, layers 2, `num_steps: 4`, window 168, horizon 96. `spikegru_electricity.yml`: `ISNNGRU2d`, `num_steps: 4`, hidden 64, window 168. `spikernn.py` contains a variant that loops `for i in range(length)` over the L input time steps — [spikernn_electricity.yml](https://github.com/microsoft/SeqSNN/blob/15cbacb123/exp/forecast/spikernn/spikernn_electricity.yml); [spikegru_electricity.yml](https://github.com/microsoft/SeqSNN/blob/15cbacb123/exp/forecast/spikegru/spikegru_electricity.yml); [spikernn.py](https://github.com/microsoft/SeqSNN/blob/15cbacb123/SeqSNN/network/snn/spikernn.py)
- CPG-PE (Lv et al., NeurIPS 2024, "Advancing Spiking Neural Networks for Sequential Modeling with Central Pattern Generators") is in the same repo as `SpikformerCPG`. `CPG_electricity.yml`: window 168, `pe_type: neuron`, `pe_mode: concat`, `num_pe_neuron: 10`, `num_steps: 4`. Same per-time-step tokens — [arXiv 2405.14362](https://arxiv.org/abs/2405.14362); [CPG_electricity.yml](https://github.com/microsoft/SeqSNN/blob/15cbacb123/exp/forecast/spikformer/CPG_electricity.yml)
- RPE ("Toward Relative Positional Encoding in Spiking Transformers", Lv et al., NeurIPS 2025): evaluated on time-series forecasting, text classification and patch-based image classification. "Patch" in that paper refers only to image patches. Code is in SeqSNN (xnor / gray / log configs, all window 168 or 12, per-time-step tokens) — [arXiv 2501.16745](https://arxiv.org/abs/2501.16745); [SeqSNN spikformer configs](https://github.com/microsoft/SeqSNN/tree/15cbacb123/exp/forecast/spikformer)

### Inferences
- In the SeqSNN family the token count equals the window length (12 or 168). On ETT at input 96 (as ported by SpikingTSF, Q4), that means 96 tokens of length 1. This is the opposite extreme from 6 tokens.

### Gaps
- The CPG-PE PDF did not convert to text here. Its dataset list and window are taken from the SeqSNN repo configs, not from the paper text.
- SeqSNN publishes no ETT settings, so ETT-specific SeqSNN numbers exist only in later re-implementations (SpikF Table 12 with SPE; SpikingTSF).

## Q3. iSpikformer: one token per variate (like iTransformer)?

### Takeaway
Confirmed in the official SeqSNN code: iSpikformer embeds each variate's whole window with one Linear(L → d) and attends over variates. On ETT that is 7 tokens. SpikF's re-implementation also attends over variates, but feeds in its 48 × 2 patch encoding.

### Cited Findings
- SeqSNN `ispikformer.py`: `DataEmbedding_inverted(max_length, dim)`, `nn.Linear(c_in, d_model)` applied to (TB, C, L), output "T B C H". Blocks then run on C tokens — [ispikformer.py](https://github.com/microsoft/SeqSNN/blob/15cbacb123/SeqSNN/network/snn/ispikformer.py)
- SpikingTSF's iSpikformer port: "DataEmbeddingInverted -> (T, B, D, d_model)" and "Transformer blocks: SSA + MLP over D channel tokens with d_model features … here seq=D". ETTh1 config: seq_len 96, T 4, alpha (d_model) 512, `encoder_type: conv` — [SpikingTSF models/iSpikformer.py](https://github.com/spikora/SpikingTSF/blob/6154af0585/models/iSpikformer.py); [configs/iSpikformer/ETTh1.yaml](https://github.com/spikora/SpikingTSF/blob/6154af0585/configs/iSpikformer/ETTh1.yaml)
- SpikF's iSpikformer: attention matrix q @ kᵀ over the D variates, with a per-variate feature of length patch_num (48) per patch_dim channel — [SpikF models/iSpikformer.py](https://github.com/WWJ-creator/SpikF/blob/041e398/models/iSpikformer.py)

### Inferences
- "7 tokens on ETT" for inverted models is a variate count, not a time split. Inverted models are not evidence that few *temporal* tokens are common.

### Gaps
- None for the tokenisation itself.

## Q4. Other SNN forecasters (2024–2026): tokenisation, ETT input length, code

### Takeaway
Among the SNN forecasters found, only SpikF and models built on SpikF use temporal patches on ETT at input 96, with 48 non-overlapping patches of length 2. One third-party benchmark (SpikingTSF) tuned SpikF on ETTh1 to 16 patches of length 6. One unpublished GitHub repo (MS-PatchSNN, created 2026-11-27) uses non-overlapping patches of length 16 (6 patches), flattened rather than used as tokens. Every other model uses per-time-step tokens, per-variate tokens, per-scalar graph nodes, or step-by-step recurrence / SSM.

### Cited Findings
Per-paper summary (ETT input 96 unless stated):

| Model (venue) | Tokens / temporal split | ETT? | SNN time axis | Source |
|---|---|---|---|---|
| SpikF (ICML 2025) | 48 non-overlapping patches × length 2 (code); channel-independent | ETTh1/h2/m1/m2, L = 96 | Ts = 16 repeat (ZOH), separate from patches | Q1 |
| SpikeRNN / iSpikformer "with SPE" (SpikF Table 12) | same SPE (48 × 2) | ETT, L = 96 | Ts repeat | Q1 |
| SeqSNN Spikformer / QKFormer / Spikingformer / CPG / RPE (ICML 2024, NeurIPS 2024/2025) | 1 token per time step | no ETT in official code | Ts = 4 separate | Q2 |
| iSpikformer (ICML 2024) | 1 token per variate | no ETT in official code | Ts = 4 | Q2/Q3 |
| TS-LIF (ICLR 2025) | SeqSNN backbones (TCN, GRU, Transformer), per time step | no ETT (Metr-la, Pems-bay, Solar, Electricity) | SNN timesteps aligned to history length | below |
| SpikySpace (arXiv 2026) | spiking SSM over the sequence | no ETT (Metr-la, Pems-bay, Solar, Electricity) | T = 3 | below |
| SpikeSTAG (arXiv 2025) | graph, 1 node per variable | ETTh1 only, input 96, horizons {6, 24, 48, 96} | — | below |
| SpikeLite (arXiv 2026) | channel (variable) tokens | ETTh1/h2/m1/m2, L = 96 (SpikF protocol) | Ts = 4 | below |
| SpikF-GO (arXiv 2026 / ECML PKDD 2026) | every scalar (time × variable) is a graph node | no ETT (input 12 on 8 other sets) | Ts tuned | below |
| SH²RFSSM (ICML 2026) | SpikF architecture with S-FFT replaced by HRF SSM; patch_number axis in Fig. 6 | ETTh1/h2/m1/m2 | — | below |
| SpikingTSF benchmark (GitHub, 2026) | SpikF tuned: 16 patches × 6; others per time step or per variate | ETTh1, ETTh2, L = 96 | T 4 or 16 | below |
| MS-PatchSNN (GitHub only, 2026-11) | Conv1d patch 16, stride 16, giving 6 patches, flattened (no token mixing) | ETTh1 (+Weather), L = 96 | T = 4 repeat | below |
| Closed-loop SSM SNN (arXiv 2026) | one step per raw time step | ETTh1, ETTh2, ETTm1 (ETTm2 omitted), context 48/96/720, F 24/96 | sequential | below |

- TS-LIF ("TS-LIF: A Temporal Segment Spiking Neuron Network for Time Series Forecasting", ICLR 2025): datasets Metr-la, Pems-bay (context {12, 168}), Solar (168), Electricity (168); "The settings for history and prediction lengths … followed those in the paper by Lv et al. (2024)". It reuses the SNN TCN / RNN / GRU / Transformer "format from Lv et al. (2024)". "As for the timesteps in the SNN structures, we align them with the history length in each setting." Code [kkking-kk/TS-LIF @a59826a6c7](https://github.com/kkking-kk/TS-LIF) is a SeqSNN fork with only electricity / metr-la / pems-bay / solar configs — [arXiv 2503.05108](https://arxiv.org/abs/2503.05108)
- SpikySpace ("A Spiking State Space Model for Energy-Efficient Time Series Forecasting", arXiv 2601.02411): Table 1 covers Metr-la, Pems-bay, Solar, Electricity; trained "with a timestep of T = 3". No ETT. Code at an anonymous link (not read) — [arXiv 2601.02411](https://arxiv.org/abs/2601.02411)
- SpikeSTAG (arXiv 2508.02069): "each [variable] represented as a node in a graph". The dataset table lists ETTh1 with input 96 and horizons {6, 24, 48, 96} (short-horizon R² protocol, with Electricity 168, METR-LA / PEMS-BAY 12, Weather / Exchange 96) — [arXiv 2508.02069](https://arxiv.org/abs/2508.02069)
- SpikeLite ("Lightweight Spiking Neural Networks for Time-Series Forecasting", Hu, Lv, Li, …, arXiv 2609.35097): "The spike-form variable states produced by FSSE are used as the input tokens of sparse SSA" (channel tokens). Long-term protocol: "lookback length of 96 and prediction horizons of 96, 192, 336, 720" on ETTh1/ETTh2/ETTm1/ETTm2, with SpikF as the SNN comparison. "Ts = 4 simulation steps". Avg ETTh2 0.374/0.394, ETTm2 0.278/0.319 (SpikF 0.372/0.394, 0.281/0.320). No code link found in the PDF — [arXiv 2609.35097](https://arxiv.org/abs/2609.35097)
- SpikF-GO ("Spiking Fourier Graph Operators for Multivariate Time Series Forecasting", Bakhshaliyev & Landwehr; SpikingTSF lists it as "accepted to ECML PKDD 2026"): "treats each scalar observation in the input window as a node in a hypervariate graph". Eight benchmarks (Traffic, METR-LA, PEMS-BAY, Solar, Electricity, COVID-19, ECG, Wiki), with input window and horizon both 12. Sensitivity over Ts, input window L (96 → 168 "negligible") and embedding size E. No ETT, no patches. Code: [jafarbakhshaliyev/SpikF-GO](https://github.com/jafarbakhshaliyev/SpikF-GO) (not read) — [arXiv 2606.13901](https://arxiv.org/abs/2606.13901)
- SH²RFSSM ("A Spiking Heterogeneous Harmonic Resonate-and-Fire State Space Model for Time Series", Agrawal et al., ICML 2026, PMLR 306): "We adopt the architectural principles of SpikF (Wu et al., 2025), replacing its S-FFT and S-iFFT components with our proposed H²RFSSM … However, due to limitations arising from SpikF's patch-based processing, this architecture proves insufficient for modelling long-range temporal interactions". ETT avg MSE/MAE: ETTh2 0.368/0.393, ETTm2 0.274/0.316. SNN baselines are taken from Wu et al. (2025). Fig. 6 raster axes are labelled "patch_dim (pd)" (0–30) and "patch_number (pn)" (0–40+) — [PMLR v306 agrawal26c](https://proceedings.mlr.press/v306/agrawal26c.html); [PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/agrawal26c/agrawal26c.pdf)
- SpikingTSF ("Open-source Benchmark Library for Spiking Neural Network based Time-Series Forecasting", spikora, HEAD 6154af0585, 2026-06-07). Protocol: "Look-back window (input length): 96", horizons 96/192/336/720, ETTh1 + ETTh2, Optuna tuning "per model per dataset". `configs/SpikF/ETTh1.yaml`: `seq_len: 96`, `T: 16`, `levels: 1`, **`patch_num: 16`**, `patch_dim: 32`, `hidden_dim: 256`, lr 5.24e-4, batch 64, loss mae. Its `run_long.py` keeps the SpikF default `--patch_num 48`. There is no SpikF ETTh2 config at that commit — [PROTOCOL.md](https://github.com/spikora/SpikingTSF/blob/6154af0585/PROTOCOL.md); [configs/SpikF/ETTh1.yaml](https://github.com/spikora/SpikingTSF/blob/6154af0585/configs/SpikF/ETTh1.yaml); [run_long.py](https://github.com/spikora/SpikingTSF/blob/6154af0585/run_long.py)
- SpikingTSF's other SNN ports at seq_len 96 use no patches. Spikingformer forward comments: "Spike encoder: (B, L, D) -> (T, B, D, L)", then "(T, B, L, d_model)", i.e. per-time-step tokens. ETTh2 configs: Spikingformer T 4, d_model 128, `attn_type: xnor_gray`. SpikeRNN T 4. SpikGRU T 4. SpikTCN T 4, kernel 5. TSGRU / TSTCN T 4 — [models/Spikingformer.py](https://github.com/spikora/SpikingTSF/blob/6154af0585/models/Spikingformer.py); [configs/](https://github.com/spikora/SpikingTSF/tree/6154af0585/configs)
- MS-PatchSNN (GitHub only; repo created 2026-11-27, HEAD 50f074152e; no paper found). README: "Temporal Patching (Conv1D, P=16)", channel independence, RevIN, T = 4, ETTh1 H = 720 MSE 0.4772. Code: `nn.Conv1d(1, hidden_dim // 2, kernel_size=patch_len, stride=patch_len)` with `patch_len = 16` and `num_patches = seq_len // patch_len` (6 at 96). The patches are then flattened into one `nn.Linear((hidden_dim//2) * num_patches, hidden_dim)`, so they are not processed as separate tokens. The ablation script compares patching vs direct linear projection only — [MS-PatchSNN](https://github.com/kaitokid0502/MS-PatchSNN/tree/50f074152e); [mspatchsnn/model.py](https://github.com/kaitokid0502/MS-PatchSNN/blob/50f074152e/mspatchsnn/model.py)
- Closed-loop SSM SNN ("Model- and Layer-Level Closed-Loop Forecasting with SSM-Based Spiking Neural Networks", Stolt & Karilanova, arXiv 2610.28495): ETTh1, ETTh2, ETTm1 ("We omit ETTm2"), split 0.6/0.2/0.2, context lengths P ∈ {48, 96, 720}, horizons F = 24 and F = 96. The context is fed step by step to S4D-style SSM layers (non-standard protocol, not comparable to the 96-input multivariate LTSF tables) — [arXiv 2610.28495](https://arxiv.org/abs/2610.28495)
- Other SNN forecasting papers found, with no ETT or with tokenisation not checked: "Information-Preserving Spiking for Accurate Time-Series Forecasting in SNNs" (Electronics 2026, "two public energy load datasets") — [doi](https://doi.org/10.3390/electronics15081597). STDA-Net (IEMCON 2025, Electricity and Solar) — [doi](https://doi.org/10.1109/iemcon67450.2025.11381145). STG-GAPE (PeerJ CS 2026, "multiple multivariate time-series forecasting benchmarks") — [doi](https://doi.org/10.7717/peerj-cs.3874). Binary-event reformulation with iSpikformer / Spike-TCN / Spike-GRU (ICNC 2026, "four benchmark datasets") — [doi](https://doi.org/10.1109/icnc68183.2026.11416922). MI-TRQR (NeurIPS 2025, plug-in module, includes time-series forecasting, code github.com/dfxue/MI-TRQR) — [doi](https://doi.org/10.52202/085713-5098). Parallel Training in SNNs (arXiv 2602.01133, lists time-series forecasting among tasks; no ETT string in the text) — [arXiv 2602.01133](https://arxiv.org/abs/2602.01133).

### Inferences
- The ETT-at-96 SNN literature is small: SpikF, its descendants (SpikeLite compares to it, SH²RFSSM builds on it), SpikeSTAG (ETTh1 only, short horizons) and the SpikingTSF benchmark. Most SNN forecasting work stays on the SeqSNN datasets (Metr-la, Pems-bay, Solar, Electricity).
- SH²RFSSM probably keeps SpikF's 48 patches, since the Fig. 6 axis reaches ~48 and the paper says it adopts SpikF's architecture. Not verified (no code found).

### Gaps
- Not verified: tokenisation and datasets of STG-GAPE, TSSA-Net (LNCS 2026, no abstract), STDA-Net, MI-TRQR forecasting experiments and the ICNC 2026 paper (closed access or not read).
- SpikeLite and SH²RFSSM code locations not found. The SpikySpace anonymous repo and the SpikF-GO repo were not read.
- The search was arXiv API ("spiking" AND "forecasting" in abstract, 120 newest), OpenAlex keyword search and GitHub repository search. Papers that never use the word "forecasting" in the abstract could be missed.

## Q5. Does any SNN forecaster use few temporal tokens (≤ 8) or patch length ≥ 24 at input 96? Does any report patch-length tuning or sensitivity?

### Takeaway
No published SNN forecasting paper found uses patch length ≥ 24, overlapping patches (stride < patch length), or ≤ 8 temporal tokens at input 96. None publishes a patch-length or patch-number sensitivity study. The nearest points are:
- SpikingTSF's Optuna-tuned SpikF on ETTh1: 16 patches of length 6.
- The unpublished MS-PatchSNN: 6 non-overlapping patches of length 16, flattened, not token-mixed.

"Patch 32 / stride 16 → 6 tokens" is unusual among spiking forecasters. It is coarser and overlapping, and it sits about 3–24× away from the published SNN patch lengths (2, or 6 when tuned).

### Cited Findings
- SpikF: patch length 2 (48 tokens) in all released ETT scripts. Sensitivity reported only for patch dimension {4, 8, 16, 32}, Ts {1…16} and look-back {48…720} — [SpikF PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wu25m/wu25m.pdf); [SpikF scripts](https://github.com/WWJ-creator/SpikF/tree/041e398/scripts)
- SpikF's patch definition requires L divisible by N (non-overlapping), so it has no stride parameter — [SpikF PDF Eq. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wu25m/wu25m.pdf); [models/SpikF.py](https://github.com/WWJ-creator/SpikF/blob/041e398/models/SpikF.py)
- SpikingTSF ETTh1 SpikF config after Optuna: `patch_num: 16` at `seq_len: 96` (patch length 6) — [configs/SpikF/ETTh1.yaml](https://github.com/spikora/SpikingTSF/blob/6154af0585/configs/SpikF/ETTh1.yaml)
- SpikingTSF says hyperparameters are tuned with Optuna "(see `hparam/`)", but no `hparam/` directory exists in the tree at 6154af0585. The search range for `patch_num` is therefore not public — [PROTOCOL.md](https://github.com/spikora/SpikingTSF/blob/6154af0585/PROTOCOL.md); [repo tree](https://github.com/spikora/SpikingTSF/tree/6154af0585)
- MS-PatchSNN: `patch_len = 16`, `stride = patch_len`, 6 patches at 96, flattened. Its ablation is patching vs no patching, not a length sweep — [mspatchsnn/model.py](https://github.com/kaitokid0502/MS-PatchSNN/blob/50f074152e/mspatchsnn/model.py)
- SH²RFSSM states that SpikF's "patch-based processing" limits long-range modelling, but reports no patch sweep — [PMLR v306 agrawal26c](https://proceedings.mlr.press/v306/agrawal26c.html)
- SpikF-GO sensitivity covers Ts, input window and embedding size only (no patches) — [arXiv 2606.13901](https://arxiv.org/abs/2606.13901)
- SeqSNN / TS-LIF / SpikySpace / SpikeLite / SpikeSTAG use no temporal patches at all (Q2, Q4).

### Inferences
- A 32/16 design (5 tokens without padding, 6 with PatchTST-style end padding) has no precedent among SNN forecasters on ETT. A reviewer comparing with SpikF would see a 16× longer patch (32 vs 2) and 8× fewer tokens (6 vs 48).
- The only evidence on SNN patch size at input 96 is indirect: a third-party Optuna run preferred 16 × 6 over the 48 × 2 default for SpikF on ETTh1, with the search space unknown. That hints coarser patches than 2 can suit SNNs, but it is weak and unpublished as a study.
- PatchTST-style overlapping patching (stride < patch length) is an ANN convention. SpikF cites PatchTST for patching but drops overlap. This note did not verify ANN patch defaults.

### Gaps
- Any tuned SNN patch-length range on ETTh2 / ETTm2 (SpikingTSF has no SpikF ETTh2 config, and none covers ETTm2).
- Whether SpikF's authors tried other patch numbers (not reported).

## Q6. How do tokens relate to the SNN time axis (T = N?) in these works?

### Takeaway
In none of the patch- or token-based SNN forecasters on ETT are the tokens used as SNN time steps. The SNN time axis is a separate repeat or upsampling axis: Ts = 4 in SeqSNN, iSpikformer and SpikeLite; Ts = 16 in SpikF on ETT; T = 4 in MS-PatchSNN. Models where the SNN steps through the sequence itself work on raw time steps, not patches:
- TS-LIF aligns SNN timesteps with the history length.
- SeqSNN SpikeRNN/GRU recur over the L steps.
- Closed-loop SSM SNNs feed one raw step per update.

### Cited Findings
- SeqSNN: "we divide a time step ∆T of the time series into Ts segments … ∆T = Ts ∆t". Spike tensors are B × Ts × T × C with Ts = 4, so each token (time step) gets Ts SNN steps — [arXiv 2402.01533](https://arxiv.org/abs/2402.01533); code `ConvEncoder` returns "T, B, D, L" with T = num_steps = 4 — [spikformer.py](https://github.com/microsoft/SeqSNN/blob/15cbacb123/SeqSNN/network/snn/spikformer.py)
- SpikF: patches "are then temporally upsampled by a factor of Ts using a zero-order hold"; code `x.repeat(self.T, 1, 1, 1, 1)` with T = 16 on ETT. The 48 patches stay a separate axis processed by S-FFT — [SpikF PDF Sec. 3.3](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wu25m/wu25m.pdf); [models/SpikF.py](https://github.com/WWJ-creator/SpikF/blob/041e398/models/SpikF.py)
- TS-LIF: "As for the timesteps in the SNN structures, we align them with the history length in each setting" (SNN steps = input time steps, no patches) — [arXiv 2503.05108, App. A.3](https://arxiv.org/abs/2503.05108)
- SeqSNN `spikernn.py` variant: `for i in range(length): spks, mems = self.net(h[:, i, :])` (recurrence over each input time step) — [spikernn.py](https://github.com/microsoft/SeqSNN/blob/15cbacb123/SeqSNN/network/snn/spikernn.py)
- SpikeLite: FSSE output is "replicat[ed] … over the Ts simulation steps", Ts = 4; tokens are channels — [arXiv 2609.35097](https://arxiv.org/abs/2609.35097)
- MS-PatchSNN: `cur_seq = (feat * ts_scale).unsqueeze(0).repeat(self.T, 1, 1)`, T = 4. The README frames its contribution as "decoupling sequence horizon length (L) from spiking simulation steps (T)" — [mspatchsnn/model.py](https://github.com/kaitokid0502/MS-PatchSNN/blob/50f074152e/mspatchsnn/model.py); [README](https://github.com/kaitokid0502/MS-PatchSNN/blob/50f074152e/README.md)
- Closed-loop SSM SNN: the P-step context is propagated through the network step by step, then closed-loop generation follows — [arXiv 2610.28495](https://arxiv.org/abs/2610.28495)

### Inferences
- A design where the N patch tokens themselves are the SNN time axis (T = N, with N = 6 patches) is not used by any SNN forecaster found. Prior "T = sequence" designs (TS-LIF, recurrent SeqSNN models, SSM SNNs) step over raw time steps (96 steps at input 96). Prior patch / token designs (SpikF, SpikeLite, SeqSNN Spikformer) keep T as a separate repeat axis.
- With 6 patch tokens used as time steps, the SNN would integrate over only 6 steps, far fewer than the 96 steps of TS-LIF-style alignment or the 4–16 repeated steps per token elsewhere. This contrast is worth stating explicitly if the paper claims T = N.

### Gaps
- No source discusses the trade-off between patch count and SNN steps for forecasting. MS-PatchSNN's "time-step scaling paradox" claim is GitHub-only and not peer-reviewed.
