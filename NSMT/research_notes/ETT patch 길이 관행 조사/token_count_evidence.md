# Token count and patch length in Transformer-style long-term forecasting (focus: ETTh2 / ETTm2, input 96)

Scope: multivariate long-term forecasting; priority ETTh2 / ETTm2, horizons 96 and 720, look-back (input) L = 96. Other look-backs are labelled. All numbers below were read directly from the paper PDFs (arXiv / PMLR / AAAI) or official GitHub scripts on 2026-11-29. Values marked "approx." were read off a plotted figure, not a table. "4-cell mean" = mean over {ETTh2-96, ETTh2-720, ETTm2-96, ETTm2-720}, computed here from the per-horizon numbers cited (not reported by the papers themselves).

Token-count arithmetic used throughout: PatchTST-style patching gives N = floor((L - P)/S) + 2 tokens (the "+2" includes S padded copies of the last value) — [PatchTST §3.1](https://arxiv.org/abs/2211.14730). For L = 96, P = 32, S = 16 this gives floor(64/16) + 2 = **6 tokens** (5 without the end padding). For L = 96, P = 16, S = 8 (the common default) it gives 12 tokens; for L = 336 it gives 42 ("PatchTST/42").

## Q1. iTransformer: one token per variate — the argument, and ETTh2 / ETTm2 at input 96 vs PatchTST at input 96

### Takeaway
iTransformer is the extreme "fewest temporal tokens" design: the whole 96-step series of each variate is one token (so 7 tokens on ETT, attention only across variates, zero tokens along time). Its authors explicitly call this "the extreme case of Patching" and argue patching adds compute and noise. On ETTh2 / ETTm2 at L = 96 it is roughly tied with PatchTST (12 tokens per variate) and slightly behind a plain linear model (RLinear) — so "fewer temporal tokens" costs little or nothing on these two datasets, but it also does not win.

### Cited Findings
- Argument: iTransformer "embed[s] the whole time series of each variate independently into a (variate) token, the extreme case of Patching (Nie et al., 2023) that enlarges local receptive field"; the inverted token "aggregates the global representations of series". — [iTransformer (ICLR 2024), §1/§3](https://arxiv.org/abs/2310.06625)
- Argument against fine temporal tokens: embedding multiple variates of one timestamp into a temporal token "may fail in learning variate-centric representations and result in meaningless attention maps"; and "Although it is believed that Patching ... can be more fine-grained, it also brings higher computational complexity and the potential interaction noise between time-unaligned patches." — [iTransformer abstract and Appendix (tokenization discussion, Fig. 19)](https://arxiv.org/abs/2310.06625)
- iTransformer also notes PatchTST "fails in many cases of PEMS ... the patching mechanism of PatchTST may lose focus on specific locality to handle rapid fluctuation" (i.e., coarse tokens are a risk on fast-fluctuating data, not on ETT). — [iTransformer §4.1](https://arxiv.org/abs/2310.06625)
- Look-back study: "the performance of Transformer-based forecasters does not necessarily benefit from the increased lookback length", whereas the inverted design does (Fig. 6, T ∈ {48, 96, 192, 336, 720}, S = 96). — [iTransformer Fig. 6](https://arxiv.org/abs/2310.06625)
- Full results, L = 96 for all baselines (iTransformer arXiv v4, Table 10 "Full results of the long-term forecasting task", Appendix F.4): — [iTransformer Table 10](https://arxiv.org/abs/2310.06625)

| Model (L = 96), source = iTransformer Table 10 | ETTh2-96 MSE/MAE | ETTh2-720 | ETTm2-96 | ETTm2-720 | 4-cell mean (computed) |
|---|---|---|---|---|---|
| iTransformer (7 variate tokens) | 0.297 / 0.349 | 0.427 / 0.445 | 0.180 / 0.264 | 0.412 / 0.407 | 0.3290 / 0.3663 |
| PatchTST (patch tokens, rerun at L = 96) | 0.302 / 0.348 | 0.431 / 0.446 | 0.175 / 0.259 | 0.402 / 0.400 | 0.3275 / 0.3632 |
| RLinear (linear + RevIN, no tokens) | 0.288 / 0.338 | 0.420 / 0.440 | 0.182 / 0.265 | 0.407 / 0.398 | 0.3242 / 0.3603 |
| DLinear (no tokens) | 0.333 / 0.387 | 0.831 / 0.657 | 0.193 / 0.292 | 0.554 / 0.522 | 0.4778 / 0.4645 |
| TimesNet | 0.340 / 0.374 | 0.462 / 0.468 | 0.187 / 0.267 | 0.408 / 0.403 | – |
| Crossformer (segment tokens, 2-D attention) | 0.745 / 0.584 | 1.104 / 0.763 | 0.287 / 0.366 | 1.730 / 1.042 | – |

- The PatchTST row in iTransformer's table is a rerun at L = 96. The Time-Series-Library (TSLib) PatchTST implementation defaults to patch_len = 16, stride = 8, padding = stride, giving int((96-16)/8 + 2) = 12 tokens; whether iTransformer used exactly these defaults is not stated in the paper (**not verified**). — [TSLib models/PatchTST.py](https://github.com/thuml/Time-Series-Library/blob/main/models/PatchTST.py)
- The original PatchTST paper's own L = 96 numbers (PatchTST/42 configuration P = 16, S = 8 run with L = 96; Table 9 "varying look-back window") are somewhat better than iTransformer's rerun: ETTh2-96 0.294/0.343, ETTh2-720 0.412/0.433, ETTm2-96 0.178/0.260, ETTm2-720 0.400/0.398 (4-cell mean computed: 0.3210 / 0.3585). — [PatchTST Table 9](https://arxiv.org/abs/2211.14730)
- Other reruns of PatchTST at L = 96 differ again: TimeMixer Table 13 gives ETTh2 0.308/0.355 (96), 0.436/0.450 (720); ETTm2 0.183/0.270, 0.412/0.404 (4-cell mean computed 0.3347 / 0.3698). Pathformer Table 1 gives ETTh2 0.294/0.343, 0.412/0.433; ETTm2 0.177/0.260, 0.403/0.397 (mean 0.3215 / 0.3583). — [TimeMixer Table 13](https://arxiv.org/abs/2405.14616); [Pathformer Table 1](https://arxiv.org/abs/2402.05956)
- Spiking adaptation: Lv et al. (ICML 2024) built their spiking Transformer "iSpikformer" on iTransformer (variate tokens), reporting it "nearly matches" iTransformer. — [Lv et al., "Efficient and Effective Time-Series Forecasting with Spiking Neural Networks"](https://arxiv.org/abs/2402.01533)

### Inferences
- On ETTh2 / ETTm2 at L = 96, going from 12 temporal tokens (PatchTST) to zero temporal tokens (iTransformer) changes the 4-cell mean MSE by only ~+0.0015 (0.3275 → 0.3290, same source table). This is the strongest published evidence that very coarse temporal tokenization is not harmful on these two datasets at this input length.
- The same "PatchTST at L = 96" spans 0.3210–0.3347 4-cell mean MSE across four papers' reruns (spread ≈ 0.014). Any between-model gap of ~0.001 on these four cells is far below cross-paper reproduction spread; comparisons should be same-codebase / same-seed.
- RLinear (no tokens at all) beats both iTransformer and PatchTST on ETTh2 at L = 96, consistent with ETTh2 being "linear-friendly" (see Q4).

### Gaps
- iTransformer does not ablate token granularity (e.g., 1 vs 2 vs 6 temporal tokens per variate) on ETT; the "extreme case of patching" argument is conceptual, not an ablation.
- Exact PatchTST hyperparameters used in iTransformer's L = 96 rerun are not stated (assumed TSLib defaults; not verified).

## Q2. Studies that vary patch length / stride (tested values, datasets, input length, direction of effect)

### Takeaway
No study found sweeps patch length on ETTh2 or ETTm2 at L = 96 for a patch Transformer. The sweeps that exist (PatchTST, PatchMixer, PITS, TimeXer, SegRNN, SparseTSF) consistently report that accuracy is flat-to-better as patches/segments get longer, that very small patches (P ≤ 4) are worst, and that the chosen default (P = 16, S = 8) is a convention rather than an ETT-tuned optimum. The only ETT-specific evidence on coarse patches comes indirectly: MTST picks a P = 96 / S = 48 branch (≈6 tokens at L = 336) for ETTh2/ETTm1/ETTm2; Pathformer's ETTh2 configuration includes P = 32 (3 tokens at L = 96); PatchTST shows patching vs no patching barely changes ETTh2/ETTm2 accuracy.

### Cited Findings
**PatchTST (ICLR 2023)**
- Patch-length sweep: L = 336, T = 96, P ∈ {2, 4, 8, 12, 16, 24, 32, 40}, stride = P (non-overlapping), datasets **Weather, Electricity, Traffic only** (no ETT). Text: "MSE scores don't vary significantly with different choices of P ... PatchTST benefits from increased patch length, not only in forecasting performance but also in the computational reduction. The ideal patch length may depend on the dataset, but P between {8, 16} seems to be general good numbers." — [PatchTST App. A.4.1, Fig. 4](https://arxiv.org/abs/2211.14730)
- Fig. 4 values (approx., read from plot): Weather 0.155 (P = 2) → 0.150 (P = 16–32) → 0.151 (P = 40); Electricity flat 0.132–0.134; Traffic 0.453 (P = 2) → 0.391 (P = 12) → 0.415 (P = 40). At L = 336, P = 32–40 means ≈ 8–11 non-overlapping tokens. — [PatchTST Fig. 4](https://arxiv.org/abs/2211.14730)
- Patching vs no patching on ETT (L = 336; Table 10): ETTh2-96 P+CI 0.274/0.336 vs CI-only (P = S = 1, 336 tokens) 0.277/0.337; ETTh2-720 0.379/0.422 vs 0.379/0.420; ETTm2-96 0.165/0.255 vs 0.166/0.259; ETTm2-720 0.367/0.385 vs 0.370/0.387. Authors: gains are "more convincing" on larger datasets (Weather, Traffic, Electricity) "where the models are less susceptible to overfitting". — [PatchTST Table 10 / App. A.4.3](https://arxiv.org/abs/2211.14730)
- Look-back sweep with fixed P = 16, S = 8 (Table 9, L ∈ {24, 48, 96, 192, 336, 720}): ETTh2-96 MSE 0.294 (L = 96) → 0.274 (336) → 0.279 (720); ETTh2-720: 0.412 → 0.379 → 0.394; ETTm2-96: 0.178 → 0.165 → 0.162; ETTm2-720: 0.400 → 0.367 → 0.350. — [PatchTST Table 9](https://arxiv.org/abs/2211.14730)
- Token-count case study (Traffic, T = 96, Table 1): L = 96 with N = 96 point tokens MSE 0.518; L = 380 down-sampled every 4 steps to N = 96 tokens 0.447; L = 336, N = 336 0.397; L = 336 patched to N = 42 0.367. — [PatchTST Table 1](https://arxiv.org/abs/2211.14730)

**PatchMixer (2023)**
- Patch-length sweep P ∈ {1, 2, 4, 8, 12, 16, 24, 32, 40}, L = 336, T = 96, on "the top 3 largest datasets" (not ETT): "For patch-based methods, losses generally decrease or show minor fluctuations with larger patches. Notably, PatchMixer consistently achieves greater performance gains at larger patch sizes." Stride sweep S = 1..16 (L = 336, T = 720): MSE "oscillates irregularly within a range of ±0.002". — [PatchMixer Fig. 5–6](https://arxiv.org/abs/2310.00655)

**PITS (ICLR 2024)**
- Patch-size sweep on **ETTh1** (avg MSE over horizons), P ∈ {2, 4, 8, 12, 16, 24, 32}: "MLP is more robust to patch size than Transformer". Approx. from Fig. 6: Transformer + PD-task MSE ≈ 0.445 at P = 2, ≈ 0.42–0.43 at P = 4–16, ≈ 0.415–0.42 at P = 24–32 (Transformer error falls as patches grow); MLP curves ≈ 0.41–0.42 throughout. Input length for Fig. 6 not stated in the text I extracted (their ablation Table 7 uses L = 512; **not verified** for Fig. 6). PITS's own search space: P ∈ {12, 18, 24}, L ∈ {336, 512, 768}. — [PITS §5, Fig. 6, App.](https://arxiv.org/abs/2312.16427)

**TimeXer (NeurIPS 2024)**
- Long-term forecasting uses non-overlapping patches, P = 16, L = 96 for all datasets ("we uniformly use the patch length 16 and fix the length of the look-back series at 96") → N = floor(96/16) = **6 patch tokens** per endogenous series, plus one learnable global token. ETT multivariate scripts set seq_len 96 and leave patch_len at its default 16. — [TimeXer §4 / App.](https://arxiv.org/abs/2402.19072); [TimeXer scripts/multivariate/ETT/TimeXer_ETTh2.sh](https://github.com/thuml/TimeXer/blob/main/scripts/multivariate/ETT/TimeXer_ETTh2.sh); [TimeXer run.py default patch_len=16](https://github.com/thuml/TimeXer/blob/main/run.py)
- Patch-length sweep: L = 96, P ∈ {2, 4, 6, 8, 12, 24} on five short-term electricity-price datasets (not ETT): "average prediction performance does not vary dramatically ... the model generally performs lower when the patch length is small ... small patches are not enough to represent the semantic information". — [TimeXer App. B.2](https://arxiv.org/abs/2402.19072)
- Overlap ablation (EPF datasets): non-overlapping avg 0.307/0.265 vs overlapping P = 24, S = 12 avg 0.316/0.269; "TimeXer has the lowest complexity while having the optimal performance ... excessive overlap can result in a smoothed representation for each patch". — [TimeXer Table 7](https://arxiv.org/abs/2402.19072)
- TimeXer multivariate results at L = 96 (6 temporal tokens): ETTh2-96 0.286/0.338, ETTh2-720 0.408/0.432, ETTm2-96 0.171/0.256, ETTm2-720 0.392/0.394 (4-cell mean computed 0.3143 / 0.3550). Main-text averages: ETTh2 0.367/0.396, ETTm2 0.274/0.322 (Table 10 lists ETTh2 as 0.366/0.395 — small internal inconsistency). — [TimeXer Table 3 and full multivariate table](https://arxiv.org/abs/2402.19072)

**Pathformer (ICLR 2024) — multi-scale, input 96**
- Input H = 96 for all datasets except ILI; each block uses 4 patch sizes from the pool {2, 3, 6, 12, 16, 24, 32}; patches are non-overlapping (P = H/S patches). — [Pathformer §3–4](https://arxiv.org/abs/2402.05956)
- Official ETTh2 config: seq_len 96, patch_size_list "16 12 8 32 | 12 8 6 4 | 8 6 4 2", k = 2 (first layer includes P = 32 → 3 tokens and P = 16 → 6 tokens). ETTm2: "16 12 8 32 | 12 8 6 32 | 8 6 16 12". — [Pathformer scripts/multivariate/ETTh2.sh](https://github.com/decisionintelligence/pathformer/blob/main/scripts/multivariate/ETTh2.sh); [ETTm2.sh](https://github.com/decisionintelligence/pathformer/blob/main/scripts/multivariate/ETTm2.sh)
- Results at L = 96: ETTh2-96 0.279/0.331, ETTh2-720 0.398/0.424, ETTm2-96 0.170/0.248, ETTm2-720 0.390/0.389 (4-cell mean computed 0.3093 / 0.3480 — best of all L = 96 numbers collected here). — [Pathformer Table 1](https://arxiv.org/abs/2402.05956)
- Number of selected patch sizes K on ETTh2 (L = 96): K = 1: 0.283/0.333 (96), 0.411/0.430 (720); K = 2: 0.279/0.331, 0.398/0.424; K = 3: 0.286/0.337, 0.406/0.428. "K = 2 and K = 3 yield better results than K = 1 and K = 4". — [Pathformer Table 4](https://arxiv.org/abs/2402.05956)

**MTST (AISTATS 2024) — multi-resolution branches**
- Motivation: "shorter patches are effective for learning localized, high-frequency patterns, whereas mining long-term seasonalities and trends requires longer patches"; "a small number of large-sized patches results in low-resolution feature maps". — [MTST abstract/§1](https://arxiv.org/abs/2311.04147)
- Grid: branches B ∈ {2, 3, 4}, patch sizes Pb ∈ {4, 8, 16, 24, 36, 48, 64, 96}, stride S = P/2, L = 336. Selected for **ETTh2, ETTm1, ETTm2: two branches with P = [16, 96], S = [8, 48]** (the coarse branch has floor((336-96)/48)+1 = 6 tokens before any padding; ETTh1: [8, 16]). — [MTST Table 6, App. B.2](https://arxiv.org/abs/2311.04147)
- Ablation (L = 336), ETTh2: full MTST 96: 0.257/0.326, 720: 0.372/0.416; without the coarsest branch ("w/o Low-RES"): 0.260/0.329, 0.373/0.417; without the finest branch ("w/o High-RES", i.e., coarse P = 96 branch only): 0.266/0.335, 0.380/0.422. ETTm1 w/o High-RES is slightly *better* at 96 (0.285 vs 0.286) and 192 (0.322 vs 0.327). Authors: "removing the highest-resolution branch results in slightly better performance in a few cases for small datasets (e.g., ETTm1). This is potentially due to overfitting, which usually focuses on high-frequency components." (ETTm2 not in this ablation.) — [MTST Table 3, §5.2](https://arxiv.org/abs/2311.04147)
- At L = 96, MTST uses 2 layers, 2 branches, P = [12, 16]: ETTh2-96 0.276/0.333, ETTh2-720 0.406/0.430, ETTm2-96 0.174/0.256, ETTm2-720 0.397/0.395 (4-cell mean computed 0.3133 / 0.3535). Authors note "the one branch patch-based TST could have slightly better performance for small datasets because of the overfitting on high-resolution components". — [MTST App. C.2, Table 8](https://arxiv.org/abs/2311.04147)

**LLM-based forecasters (GPT4TS/OFA, Time-LLM) and simple encoders**
- OFA (GPT4TS) official ETTh2 script: seq_len 336, patch_size 16, stride 8 (≈42 tokens); ETTm2: seq_len 512, patch_size 16, stride 16. — [OFA Long-term_Forecasting/scripts/ETTh2.sh](https://github.com/DAMO-DI-ML/NeurIPS2023-One-Fits-All/blob/main/Long-term_Forecasting/scripts/ETTh2.sh); [ETTm2.sh](https://github.com/DAMO-DI-ML/NeurIPS2023-One-Fits-All/blob/main/Long-term_Forecasting/scripts/ETTm2.sh)
- Time-LLM: ETTh2 script uses seq_len 512; run_main.py defaults patch_len 16, stride 8. Paper: patches give P = floor((T - Lp)/S) + 2 tokens to "better preserv[e] local semantic information ... [and reduce] computational burdens". — [Time-LLM §3](https://arxiv.org/abs/2310.01728); [Time-LLM scripts/TimeLLM_ETTh2.sh](https://github.com/KimMeen/Time-LLM/blob/main/scripts/TimeLLM_ETTh2.sh)
- Tan et al. (NeurIPS 2024): "a structure combining patching and attention, named 'PAttn', performs better than most other encoding methods on small datasets ... and is even comparable to LLM methods" (instance norm → patching → projection → one attention layer). — [Are Language Models Actually Useful for Time Series Forecasting?](https://arxiv.org/abs/2406.16964)
- xPatch (AAAI 2025): unified L = 96 setting; "for a fair comparison with PatchTST and CARD, we adopt their setup for patch embedding, setting P = 16 and S = 8". — [xPatch §3](https://arxiv.org/abs/2412.17323)
- HDMixer (AAAI 2024) argues the opposite risk: "length-fixed patch are prone to losing temporal boundary information, such as complete peaks and periods" and proposes a length-extendable patcher. — [HDMixer](https://doi.org/10.1609/aaai.v38i11.29155)

### Inferences
- Direction of effect, across all sweeps found: very short patches (P ≤ 4) hurt; from P ≈ 8 up to P ≈ 32–40 the curve is flat or still improving; the reported optima sit at 12–32 (PatchTST Traffic 12, Weather 16–32; PITS Transformer 24–32; SegRNN 48–96, see Q3). None of the studies shows a sharp loss at P = 32.
- For L = 96 specifically, P = 32 / S = 16 (6 tokens) has the same token count as TimeXer's published L = 96 configuration (P = 16 non-overlapping → 6 tokens) and more tokens than Pathformer's P = 32 scale (3 tokens). It is therefore within published practice at this input length; it is coarser in patch length than TimeXer but equal in token count.
- MTST's choice of a P = 96 / S = 48 branch for ETTh2/ETTm1/ETTm2, and its "w/o High-RES" result, suggest that on ETT a coarse-only tokenization loses ~0.008–0.009 MSE on ETTh2 vs adding a fine branch, but can win on ETTm1 — i.e., coarse tokens are close to, not clearly worse than, fine ones on ETT.
- The PatchTST ablation shows patching itself barely changes ETTh2/ETTm2 accuracy (|Δ| ≤ 0.004 MSE); patch granularity on ETT is mainly a compute decision.

### Gaps
- No ablation found that varies patch length on **ETTh2 or ETTm2 at L = 96** for a patch Transformer (PatchTST, PatchMixer and TimeXer sweeps exclude ETT; PITS uses ETTh1; MTST ablates branches at L = 336).
- No patch-length ablation found in GPT4TS/OFA or Time-LLM papers (searched full text; only fixed P = 16 settings).
- HDMixer's exact ETT patch settings and any length ablation were not extracted (not verified).
- PITS Fig. 6 input length not confirmed.

## Q3. Segment / down-sampling designs that use few tokens on purpose (token counts and ETTh2 / ETTm2 accuracy)

### Takeaway
Several strong lightweight models deliberately use very few temporal units: SegRNN's best segment length leaves only 2–4 segments, TimeMixer's coarsest scale is 12 averaged points, CycleNet and RLinear/DLinear use no tokens, SparseTSF/TimeBase reduce the problem to a few periods. At L = 96 the best numbers on ETTh2/ETTm2 come from multi-scale patch models (Pathformer, MTST, TimeXer, TimeMixer), and token-free linear models are within ~0.01 MSE of them.

### Cited Findings
**SegRNN (2023)**
- Default: look-back 720, segment length w = 48 → 720/48 = **15 segments** (recurrent steps), single GRU layer, hidden 512; decoding with parallel multi-step forecasting. — [SegRNN §5.1](https://arxiv.org/abs/2308.11200)
- Segment-length ablation (ETTm1, look-back = horizon = 192; Fig. 6), approx. MSE: point-wise (w = 1, 192 steps) 0.405; w = 6 0.373; w = 12 0.361; w = 24 0.339; w = 48 (4 segments) 0.331; w = 96 (**2 segments**) 0.328; w = 192 (1 segment = MLP) 0.332. Inference time falls from ≈0.5 to ≈0.21 ms/sample. Text: "As the segment length increases (i.e., the number of iterations decreases), the forecast error consistently decreases. However, when the segment length equals the look-back length, the model degenerates into a multilayer perceptron, leading to an increase in prediction error." — [SegRNN Fig. 6](https://arxiv.org/abs/2308.11200)
- Paper results (L = 720, w = 48): ETTh2-96 0.263/0.320, ETTh2-720 0.394/0.424, ETTm2-96 0.158/0.241, ETTm2-720 0.330/0.366. — [SegRNN Table 2](https://arxiv.org/abs/2308.11200)
- Bug-fixed rerun by CycleNet authors (L = 720): SegRNN ETTh2-96 0.275/0.338, ETTh2-720 0.431/0.464, ETTm2-96 0.165/0.251, ETTm2-720 0.361/0.392. — [CycleNet Table 8](https://arxiv.org/abs/2409.18479)
- SegRNN results at L = 96 on ETTh2/ETTm2: **not found** (Fig. 8 look-back sweep is ETTm1, H = 192, plot only).

**TimeMixer (ICLR 2024)**
- Down-samples the input into M + 1 scales by average pooling, x_m of length floor(P/2^m); for long-term forecasting M = 3 (ETTh2: M = 3, 2 PDM layers, d_model 16; ETTm2: d_model 32). Official ETTh2 script: seq_len 96, down_sampling_layers 3, down_sampling_window 2, method avg → scales of 96, 48, 24, **12** points (MLP mixing, no attention tokens). — [TimeMixer §3.1, Table 7](https://arxiv.org/abs/2405.14616); [TimeMixer_ETTh2_unify.sh](https://github.com/kwuking/TimeMixer/blob/main/scripts/long_term_forecast/ETT_script/TimeMixer_ETTh2_unify.sh)
- Results at L = 96 (Table 13, unified setting): ETTh2-96 0.289/0.341, ETTh2-720 0.412/0.434, ETTm2-96 0.175/0.258, ETTm2-720 0.391/0.396 (4-cell mean computed 0.3167 / 0.3572). — [TimeMixer Table 13](https://arxiv.org/abs/2405.14616)
- On number of scales (ETTm1, Fig. 6 / Table 12): "when M increases, the performance gain declines for shorter prediction lengths. In contrast, for longer prediction lengths, the performance improves more as M increases. Therefore, we set M as 3 for long-term forecast and 1 for short-term forecast to trade off performance and efficiency." (More coarse scales help long horizons.) — [TimeMixer §4.3](https://arxiv.org/abs/2405.14616)

**CycleNet (NeurIPS 2024)** — linear or MLP on the whole 96-step input plus learnable periodic cycles (W = 24 for ETTh, W = 96 for ETTm); no tokens.
- L = 96 (Table 7, mean of 5 seeds): CycleNet/Linear ETTh2-96 0.285/0.335, ETTh2-720 0.453/0.458, ETTm2-96 0.166/0.248, ETTm2-720 0.395/0.389 (mean computed 0.3247 / 0.3575). CycleNet/MLP: 0.298/0.344, 0.450/0.458, 0.163/0.246, 0.389/0.391 (0.3250 / 0.3598). — [CycleNet Table 7](https://arxiv.org/abs/2409.18479)
- RevIN: "On the ETTh2 and Weather datasets, RevIN significantly enhances the performance of CycleNet, possibly due to more severe distribution drift issues in these datasets." — [CycleNet App. (Table 10)](https://arxiv.org/abs/2409.18479)

**SparseTSF (ICML 2024)** — down-samples by period w into w subsequences of length n = L/w; a shared linear layer forecasts across periods; < 1k parameters; default L = 720 (following FITS).
- ETTh2 (L = 720, w = 24, MSE only): 96 0.267, 192 0.314, 336 0.312, 720 0.370. ETTm2 not evaluated (only datasets with daily periodicity at hourly sampling: ETTh1, ETTh2, Electricity, Traffic). — [SparseTSF Table 2](https://arxiv.org/abs/2405.00946)
- Bug-fixed rerun (L = 720): ETTh2-96 0.294/0.346, ETTh2-720 0.383/0.424; ETTm2-96 0.163/0.252, ETTm2-720 0.352/0.379. — [CycleNet Table 8](https://arxiv.org/abs/2409.18479)
- Period w sweep on ETTh1 (L = 720): H = 96 MSE w = 6/12/24/48 → 0.376/0.369/0.359/0.380; H = 192 → 0.410/0.402/0.397/0.400. Best at the true daily period w = 24. — [SparseTSF Table 6](https://arxiv.org/abs/2405.00946)
- Adding the sparse (period-downsampling) technique to a Transformer on ETTh2 (L = 720): MSE 0.340/0.376/0.366/0.468 → 0.322/0.380/0.353/0.432 for H = 96/192/336/720. — [SparseTSF Table 5](https://arxiv.org/abs/2405.00946)

**FITS (ICLR 2024)** — linear interpolation in the complex frequency domain with a low-pass cut-off; ~10k parameters; default L = 720.
- "the high-frequency components filtered out by the LPF typically comprise noise, which are inherently irrelevant for effective time series modeling"; cut-off chosen by harmonics of the dominant frequency. — [FITS §3](https://arxiv.org/abs/2307.03756)
- FITS ETTh2 MSE as reported in SparseTSF's table (L = 720): 0.274 / 0.333 / 0.340 / 0.374 (H = 96/192/336/720). — [SparseTSF Table 2](https://arxiv.org/abs/2405.00946)

**TimeBase (ICML 2025)** — segment-level forecasting on a few extracted basis components; 0.39k parameters; segment length P = 24 for hourly data (L = 720 → 30 segments).
- Rationale: long series show "temporal pattern similarity and low-rank structures", "a considerable amount of redundant information". Averages (L = 720): ETTh2 0.347/0.397, ETTm2 0.250/0.314. — [TimeBase (PMLR v267)](https://proceedings.mlr.press/v267/huang25az.html)

**Linear baselines (no tokens)**
- DLinear (L = 336 default) hypothesis: "long-term forecasting is only feasible for those time series with a relatively clear trend and periodicity. As linear models can already extract such information..." — [DLinear](https://arxiv.org/abs/2205.13504)
- At L = 96, RLinear vs DLinear differ widely on ETTh2-720 (0.420 vs 0.831 MSE), so "linear" results depend strongly on normalisation (RevIN). — [iTransformer Table 10](https://arxiv.org/abs/2310.06625)

**Summary at L = 96 (4-cell mean, computed from cited per-horizon values)**

| Model | temporal tokens per variate at L = 96 | 4-cell MSE / MAE | Source |
|---|---|---|---|
| Pathformer | multi-scale, 3–48 per scale (P = 2…32) | 0.3093 / 0.3480 | [Table 1](https://arxiv.org/abs/2402.05956) |
| MTST (P = [12, 16]) | ≈ 15 and ≈ 11 (two branches; S = P/2 assumed from App. B.2, padding not verified) | 0.3133 / 0.3535 | [Table 8](https://arxiv.org/abs/2311.04147) |
| TimeXer | 6 (+1 global) | 0.3143 / 0.3550 | [full Table](https://arxiv.org/abs/2402.19072) |
| TimeMixer | none (scales 96/48/24/12 points) | 0.3167 / 0.3572 | [Table 13](https://arxiv.org/abs/2405.14616) |
| PatchTST (own paper, L = 96) | 12 | 0.3210 / 0.3585 | [Table 9](https://arxiv.org/abs/2211.14730) |
| RLinear | none | 0.3242 / 0.3603 | [iTrans T10](https://arxiv.org/abs/2310.06625) |
| CycleNet/Linear | none | 0.3247 / 0.3575 | [Table 7](https://arxiv.org/abs/2409.18479) |
| PatchTST (iTrans rerun) | 12 (assumed) | 0.3275 / 0.3632 | [iTrans T10](https://arxiv.org/abs/2310.06625) |
| iTransformer | 0 (1 variate token) | 0.3290 / 0.3663 | [iTrans T10](https://arxiv.org/abs/2310.06625) |

- SNN reference at L = 96: SpikF (ICML 2025, attention-free, spiking patch encoder + spiking frequency selector) reports averages over 4 horizons ETTh2 0.372/0.394 and ETTm2 0.281/0.320; its ETT hyperparameters list d_patch = 32 with T_s = 16, 1 layer (Table 7). Patches are non-overlapping (p_k = x_{(L/N)(k-1)+1 : (L/N)k}, N = number of patches). Whether "d_patch = 32" denotes the patch length (→ 3 patches at L = 96) or another dimension is not stated in the text I extracted (**not verified**; code repo not reachable). — [SpikF (PMLR v267), §3.3, Table 1, Table 7](https://proceedings.mlr.press/v267/wu25m.html)

### Inferences
- Deliberately few-unit designs are mainstream in the lightweight-forecaster literature: SegRNN's optimum at 2–4 segments, TimeMixer's 12-point coarsest scale, SparseTSF/TimeBase's period-level units, and token-free linear models all reach competitive ETTh2/ETTm2 numbers. A 6-token patch encoder at L = 96 sits between these and the 12-token PatchTST default.
- At L = 96, multi-scale models that combine coarse and fine views (Pathformer, MTST, TimeMixer) post the best 4-cell means; single coarse tokenizations (TimeXer 6 tokens) are close behind (≈0.005 MSE from Pathformer). This suggests the accuracy ceiling for a single coarse scale is roughly TimeXer-level, and that adding a finer scale is the published route to the last ~0.005.

### Gaps
- SegRNN and SparseTSF at L = 96 on ETTh2/ETTm2: not reported in their papers. SparseTSF has no ETTm2 results.
- TimeBase per-horizon ETTh2/ETTm2 values and its ETTm segment length were not extracted.
- Several of the original L = 720 numbers (SegRNN, SparseTSF, FITS) predate the "drop-last test batch" fix; SparseTSF footnote: "a long-standing bug in the current benchmark framework ... may affect model performance on small datasets"; CycleNet reruns "after fixing a long-standing bug (discarding the last batch of data during the test phase)". Whether the L = 96 TSLib-based tables (iTransformer, TimeMixer, TimeXer) are affected was not verified. — [SparseTSF footnote 4](https://arxiv.org/abs/2405.00946); [CycleNet Table 8 caption](https://arxiv.org/abs/2409.18479)

## Q4. Why short input (96) with coarse patches can work on ETTh2 / ETTm2 — published arguments

### Takeaway
No paper was found that measures the spectrum of ETTh2/ETTm2 and concludes "coarse patches suffice because the series is smooth". The published arguments are indirect: (a) high-frequency content is mostly noise (FITS), (b) fine-resolution branches overfit on small datasets such as ETT (MTST, PatchTST), (c) ETT-type series are dominated by trend + periodicity that linear maps capture (DLinear; RLinear/CycleNet results), (d) ETTh2 has strong distribution drift, so normalisation matters more than token granularity (CycleNet), (e) time series are redundant / low-rank (TimeBase, TimeXer).

### Cited Findings
- Low-pass argument: "the high-frequency components filtered out by the LPF typically comprise noise, which are inherently irrelevant for effective time series modeling"; the LPF keeps "essential information" with a fraction of the spectrum. — [FITS §3](https://arxiv.org/abs/2307.03756)
- Overfitting at fine granularity on small datasets: MTST — removing the finest branch "results in slightly better performance in a few cases for small datasets (e.g., ETTm1). This is potentially due to overfitting, which usually focuses on high-frequency components"; at L = 96 "the one branch patch-based TST could have slightly better performance for small datasets because of the overfitting on high-resolution components". — [MTST §5.2, App. C.2](https://arxiv.org/abs/2311.04147)
- PatchTST: its larger datasets "are less susceptible to overfitting" (implying ETT/ILI are), and on ETT patching vs point tokens changes MSE by ≤ 0.004 (Table 10). — [PatchTST App. A.4.3](https://arxiv.org/abs/2211.14730)
- Trend + periodicity: DLinear hypothesises long-term forecasting "is only feasible for those time series with a relatively clear trend and periodicity", which "linear models can already extract". — [DLinear §1](https://arxiv.org/abs/2205.13504)
- Empirical: at L = 96, RLinear (no tokens) is the best of 11 models on ETTh2-96 (0.288/0.338) and best MSE at ETTh2-720 (0.420/0.440) in iTransformer's own table. — [iTransformer Table 10](https://arxiv.org/abs/2310.06625)
- Distribution drift: "On the ETTh2 and Weather datasets, RevIN significantly enhances the performance of CycleNet, possibly due to more severe distribution drift issues in these datasets." — [CycleNet App.](https://arxiv.org/abs/2409.18479)
- Redundancy: TimeBase — long series show "temporal pattern similarity and low-rank structures ... a considerable amount of redundant information"; TimeXer — non-overlapping patches are preferred possibly because of "the limited redundancy present in time series data, as excessive overlap can result in a smoothed representation for each patch". — [TimeBase](https://proceedings.mlr.press/v267/huang25az.html); [TimeXer App.](https://arxiv.org/abs/2402.19072)
- Periodicity is short relative to L = 96 for hourly data: SparseTSF and TimeBase use the daily period w = P = 24 for hourly ETT; CycleNet uses W = 24 (ETTh) and W = 96 (ETTm, i.e., one day of 15-min steps). — [SparseTSF §3](https://arxiv.org/abs/2405.00946); [CycleNet App.](https://arxiv.org/abs/2409.18479)
- Counter-point: longer look-back helps patch Transformers on ETTh2/ETTm2 (PatchTST Table 9: ETTh2-720 0.412 at L = 96 → 0.379 at L = 336), so at L = 96 all models are information-limited, which compresses differences between tokenizations. — [PatchTST Table 9](https://arxiv.org/abs/2211.14730)
- Counter-point: iTransformer warns that patching "may lose focus on specific locality to handle rapid fluctuation" (PEMS); HDMixer warns fixed patches lose peaks/period boundaries. — [iTransformer §4.1](https://arxiv.org/abs/2310.06625); [HDMixer](https://doi.org/10.1609/aaai.v38i11.29155)

### Inferences
- With L = 96 on ETTm2 (15-min data), 96 steps = exactly one daily cycle; with P = 32 / S = 16, each token spans 8 hours (ETTm2) or 32 hours (ETTh2). On ETTh2 a 32-step patch is longer than the 24-step daily period, so within-day shape is carried only inside each patch embedding, not across tokens. That is defensible only if the patch embedding (linear map) keeps intra-patch shape — which a linear projection of 32 raw values does — and if the dataset rewards trend-level modelling more than fine timing, which the RLinear/DLinear evidence suggests for ETTh2.
- The "overfitting at high resolution on small ETT datasets" argument (MTST, PatchTST) is the most directly citable justification for coarse tokens on ETT; the "high frequencies are noise" argument (FITS) is general and was not shown specifically for ETTh2/ETTm2.

### Gaps
- No paper found that quantifies the spectral content / smoothness of ETTh2 vs ETTm2 and links it to optimal patch length.
- No study found that relates the best patch length to the dominant period (24 / 96 steps) for patch Transformers on ETT at L = 96.

## Q5. Token count vs compute / energy (relevance to low-power and spiking models)

### Takeaway
Every patching paper motivates fewer tokens by compute: attention cost scales with the square of the token count, so halving the tokens cuts attention-map cost by ~4×; per-token layers scale linearly. For spiking models, energy is counted as synaptic operations proportional to firing rate × time steps × FLOPs, so the same quadratic saving applies to spiking attention. Published speed-ups are large on big datasets (Traffic 22×), but accuracy evidence on ETT says the saving comes almost free.

### Cited Findings
- PatchTST: "the number of input tokens can reduce from L to approximately L/S. This implies the memory usage and computational complexity of the attention map are quadratically decreased by a factor of S." Training time at L = 336 with vs without patching: Traffic 464 s vs 10,040 s (×22), Electricity 300 vs 5,730 (×19), Weather 156 vs 680 (×4). — [PatchTST §3.1, Table 1](https://arxiv.org/abs/2211.14730)
- CARD: "The total number of tokens is on the order of O(L/S) per channel and the complexity in attention along tokens is upper bounded by O(C·d²·L²/S²)" (as printed), smaller than O(C·d²·L²) for point tokens. — [CARD §3](https://arxiv.org/abs/2305.12095)
- iTransformer: patching "brings higher computational complexity" relative to the inverted design (whose attention is over N variates, independent of L). — [iTransformer Appendix](https://arxiv.org/abs/2310.06625)
- TimeXer: non-overlapping patches give "the lowest complexity while having the optimal performance" vs P = 24, S = 12 overlap. — [TimeXer Table 7](https://arxiv.org/abs/2402.19072)
- SegRNN: fewer segments → lower inference time (≈0.5 → ≈0.21 ms/sample from point-wise to w = 96, approx. from Fig. 6) and "a runtime and memory reduction of over 78%" vs Transformer baselines. — [SegRNN abstract, Fig. 6](https://arxiv.org/abs/2308.11200)
- SpikF (SNN): "SOPs = α × T × FLOPs" per layer (α = firing rate, T = simulation steps), energy at 45 nm "4.6 pJ per FLOP and 0.9 pJ per SOP"; the spiking patch encoder is motivated as "reducing computational complexity, this design enables SNNs to effectively handle longer input sequences". SpikF "reduces overall operational energy consumption by 75.05% compared to iTransformer on the ECL dataset" (L = 96, H = 720), and the abstract states "lowering total energy consumption by 3.16×". — [SpikF App. C.1, §1, §4](https://proceedings.mlr.press/v267/wu25m.html)
- Lightweight extremes: SparseTSF < 1k parameters ("1∼4 orders of magnitude smaller"); TimeBase 0.39k parameters and "reducing MACs by 120×" (Electricity, H = 720); FITS ~10k parameters. — [SparseTSF](https://arxiv.org/abs/2405.00946); [TimeBase](https://proceedings.mlr.press/v267/huang25az.html); [FITS](https://arxiv.org/abs/2307.03756)

### Inferences
- For L = 96: going from the common 12 tokens (P = 16, S = 8) to 6 tokens (P = 32, S = 16) cuts the N²-terms (QKᵀ and attention·V) by 4× and the per-token linear/MLP terms by 2× (the patch-embedding layer cost is unchanged because total input values are the same: 6 × 32 = 12 × 16). In a spiking model the SOP count of those terms scales the same way (SOPs ∝ α·T·FLOPs), assuming similar firing rates.
- Given Q1–Q3 (patching vs no patching ≤ 0.004 MSE on ETT; TimeXer with 6 tokens at L = 96 among the best single-scale models; iTransformer with zero temporal tokens within 0.0015 of PatchTST), the compute saving from a coarse tokenization is well supported, while an accuracy cost on ETTh2/ETTm2 at L = 96 is not shown by any published ablation.

### Gaps
- No published energy/SOP measurement found that isolates token count (patch length) for a spiking Transformer on ETT.
- SpikF's ETT token count (d_patch = 32 meaning) not verified.
