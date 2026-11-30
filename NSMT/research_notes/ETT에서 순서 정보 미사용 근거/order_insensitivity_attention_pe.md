# Evidence that LTSF models on ETT do not use / need token order inside the sequence-modelling body (attention, positional encoding, token mixing)

Scope note for the report writer. Research date 2026-11-30. All numbers marked **[verified]** were read by me in the paper's own PDF text (arXiv PDF downloaded and converted with pdftotext). Items marked **[not verified]** come from a secondary statement (another paper's citation, a search snippet, or my prior knowledge) and were not checked in the primary text. "Body" = the token-mixing part (attention / recurrence / mixer across tokens); "head" = the flatten + linear projection used by PatchTST-style models.

The user's setting for comparison: look-back 96, horizons 96 / 720, patch 32, stride 16 (6 tokens), ETTh2 / ETTm2. Test-time shuffle of tokens inside the body: MSE change <= ~1 %. Shuffle of token order fed to the flatten head: MSE +~21 %. A memoryless body is as accurate as the normal one.

## Q1. Input-shuffling experiments (DLinear and follow-ups, incl. patch models and ETTh2 / ETTm2)

### Takeaway
DLinear (Zeng et al.) shuffled the raw input only on Exchange-Rate and ETTh1 with point-token Transformers (Informer, Autoformer, FEDformer). Its argument is that self-attention loses order, so shuffling hurts Transformers *less* than a linear model. The closest follow-ups on patch-based models and on ETTh2 / ETTm2 are three papers. Tan et al. (NeurIPS 2024) shuffle the inputs of LLM-based patch forecasters, and their ablations with the LLM body removed lose about the same accuracy, so the order sensitivity sits in the patch embedding and linear head, not in the body. Kim & Kim (arXiv, Nov 2026) shuffle 16-step chunks and find that restoring PatchTST's attention output recovers almost nothing on ETTh1, ETTh2, ETTm2 and Exchange. I found no paper that shuffles patch tokens only inside the body while keeping the head's order fixed, which is the user's exact test.

### Cited Findings
- **DLinear, Table 5 [verified].** Zeng, Chen, Zhang, Xu, "Are Transformers Effective for Time Series Forecasting?", AAAI 2023, arXiv 2205.13504 (v3).
  - Setup: look-back 96, horizons 96 / 192 / 336 / 720, test MSE averaged over 5 runs.
  - Datasets: **Exchange-Rate and ETTh1 only.** No ETTh2 / ETTm2, and no patch model.
  - Variants: "Shuf." randomly shuffles the whole input sequence. "Half-Ex." swaps the first and second halves.
  - Average MSE drop under Shuf., Exchange: Linear +27.26 %, FEDformer -0.09 %, Autoformer +0.09 %, Informer -0.12 %.
  - Average MSE drop under Shuf., ETTh1: Linear +81.06 %, FEDformer +73.28 %, Autoformer +56.91 %, Informer +1.98 %.
  - ETTh1 Half-Ex.: Linear +4.78 %, FEDformer +3.44 %, Autoformer +0.46 %, Informer +0.18 %.
  - Example rows, ETTh1 H96: Linear 0.395 → 0.824; FEDformer 0.376 → 0.753; Informer 0.974 → 0.971.
  - — [arXiv 2205.13504](https://arxiv.org/abs/2205.13504)
- **DLinear's explanation [verified].**
  - Abstract: "the nature of the permutation-invariant self-attention mechanism inevitably results in temporal information loss".
  - Section text: "even with positional and temporal embeddings, existing Transformer-based methods still suffer from temporal information loss … LTSF-Transformers with different positional and temporal embeddings preserve quite limited temporal relations and are prone to overfit on noisy financial data, while the LTSF-Linear can model the order naturally".
  - FEDformer / Autoformer lose more on ETTh1 because they "introduce time series inductive bias … when the dataset has more clear temporal patterns (e.g., periodicity)".
  - Informer "still suffers less … due to its no such temporal inductive bias."
  - — [arXiv 2205.13504](https://arxiv.org/abs/2205.13504)
- **DLinear shuffle protocol not stated [checked, not resolved].** The paper does not say whether models were retrained on shuffled inputs or only tested on them. The official repo's `exp/exp_main.py` (cure-lab/LTSF-Linear, main branch) contains no shuffle or permutation code. — [LTSF-Linear repo](https://github.com/cure-lab/LTSF-Linear)
- **DLinear, Table 4 [verified].** Informer is turned into a linear model step by step on ETTh1, look-back 96, MSE at H96 / 192 / 336 / 720:
  - Informer: 0.865 / 1.008 / 1.107 / 1.181
  - Att.-Linear (each attention layer replaced by a linear layer): 0.613 / 0.759 / 0.921 / 0.902
  - Embed + Linear: 0.454 / 0.686 / 0.821 / 1.051
  - Linear: 0.400 / 0.438 / 0.479 / 0.515
  - Authors: this shows "the unnecessary of the self-attention scheme … at least for existing LTSF benchmarks."
  - — [arXiv 2205.13504](https://arxiv.org/abs/2205.13504)
- **DLinear, Table 6 (embedding ablation) [verified].** Traffic only, not ETT. Without positional embedding, Informer gets much worse (H96 0.719 → 1.035). FEDformer / Autoformer are unchanged or slightly better without positional embedding (FEDformer H96 0.597 → 0.587). — [arXiv 2205.13504](https://arxiv.org/abs/2205.13504)
- **Tan et al., shuffle follow-up on patch-based LLM forecasters [verified].** Tan, Merrill, Gupta et al., "Are Language Models Actually Useful for Time Series Forecasting?", NeurIPS 2024, arXiv 2406.16964v2.
  - Models: Time-LLM, OneFitsAll, CALF, each with three ablations.
  - "w/o LLM": the language model is removed entirely and the input tokens go straight to the output projection.
  - "LLM2Attn": the LLM is replaced by a single randomly initialised attention layer.
  - "LLM2Trsf": the LLM is replaced by a single Transformer block.
  - Shuffles: "sf-all" shuffles the whole input, "sf-half" shuffles the first half, "ex-half" swaps the halves. Numbers are % degradation.
  - ETTh1 (H96, Table 6), sf-all: Time-LLM 51.8 % vs w/o LLM 56.0 % vs LLM2Attn 53.8 %; OneFitsAll 62.1 % vs w/o LLM 58.6 %; CALF 50.5 % vs w/o LLM 56.2 %.
  - **ETTh2 (Table 22)**, sf-all: Time-LLM 27.1 % vs w/o LLM 31.2 %; OneFitsAll 33.0 % vs 32.7 %; CALF 11.3 % vs 23.1 %. sf-half: 1.0–4.5 %.
  - **ETTm2 (Table 23)**, sf-all: Time-LLM 47.0 % vs w/o LLM 49.8 %; OneFitsAll 48.0 % vs 48.1 %; CALF 23.5 % vs 27.1 %. sf-half: 3.3–11.2 %.
  - Authors: "LLM-based methods were no more vulnerable to input shuffling than their ablations. This implies that LLMs do not have unique capabilities for representing sequential dependencies in time series."
  - — [arXiv 2406.16964](https://arxiv.org/abs/2406.16964)
- **Kim & Kim, chunk-shuffle activation patching on PatchTST [verified].** Mingyu Kim & Doguk Kim, "Tokenization and Architecture Jointly Allocate Component Roles in Time Series Transformers", arXiv 2611.31730v1, 24 Nov 2026. The footer reads "NeurIPS 2026"; I did not verify acceptance independently.
  - Setup: PatchTST with seq_len 336, patch length 16, prediction length 96.
  - Method: the input's 16-step chunks are shuffled in time, then clean Layer-1 component outputs are restored and the recovered forecasting MSE is measured.
  - Result: "restoring attention recovers at most 0.022 MSE on the 4 datasets where probing puts ∆attn near zero (ETTh1, ETTh2, ETTm2, Exchange) and 0.036 to 0.229 on the other 4."
  - — [arXiv 2611.31730](https://arxiv.org/abs/2611.31730)
- **Other shuffle uses, related but different [not verified, search snippet only].** A 2026 arXiv paper (2604.09067, "Sliding-Window Reordering with Overlap Averaging") and a "Dominant Shuffle" augmentation use shuffling as *training augmentation* with PatchTST on ETT. That is not an inference-time order ablation. — [arXiv 2604.09067](https://arxiv.org/pdf/2604.09067)

### Inferences
- DLinear's shuffle result does not directly support "the body does not need order on ETTh2 / ETTm2":
  - It uses point-token models, not patch models.
  - Its ETT dataset is ETTh1 only.
  - On ETTh1, FEDformer / Autoformer *do* lose 57–73 % when the input is shuffled.
  - It is best cited for the general claim that attention is permutation-invariant and that Transformer bodies preserve "limited temporal relations".
- Tan et al. is the closest published analogue to the user's result. Removing the sequence-modelling body leaves shuffle sensitivity unchanged on ETTh2 / ETTm2. So the order sensitivity of patch-based forecasters lives in the patch embedding and linear output projection, which matches the user's head-shuffle result (+~21 %).
- Kim & Kim's near-zero attention recovery on ETTh1 / ETTh2 / ETTm2 matches the user's <= ~1 % body-shuffle effect on ETTh2 / ETTm2. The same paper finds larger attention contributions on ETTm1, Weather, Electricity and Traffic.

### Gaps
- I found no paper that permutes patch tokens *inside the body only* while keeping the flatten head's order fixed, on ETTh2 / ETTm2. Nor did I find any paper using look-back 96 with patch 32 (6 tokens).
- DLinear does not state whether its shuffle was train-and-test or test-only.
- Tan et al.'s ETTh2 / ETTm2 tables do not state the horizon in their captions (Table 6 says H96 for ETTh1), nor which metric the % degradation is computed on.
- I did not search spiking-Transformer forecasting papers (SpikF, Spikformer variants) for order ablations.

## Q2. Positional-encoding ablations on ETT

### Takeaway
On patch-based models with a flatten head, removing or changing positional encoding (PE) on ETT changes MSE very little:
- PatchMixer, ETTh2 H720: 0.396 with PE vs 0.395 without.
- MTST, ETTh2: PE type changes MSE by <= 0.005.
- Zida et al.: zeroing PatchTST's PE in a trained model changes nothing (0.142 → 0.142). They explicitly attribute this to the position-specific flatten-linear head.

The only strong counter-claim (Zhang et al., "Intriguing Properties of PE") uses point-wise temporal tokens. Its "ETTh2" PE tables are internally inconsistent: the caption says ETTh2, the text says Weather. A PE survey finds PE necessary for time-series *classification*, not forecasting.

### Cited Findings
- **Zida, Zhu, Sun, "Why Attention Fails: The Degeneration of Transformers into MLPs in Time Series Forecasting", arXiv 2509.20942v1 (preprint, "Under review"), Table 2 [verified].**
  - Zeroing PE in trained models: ViT accuracy 89.8 % → 32.4 %; PatchTST MSE 0.142 → 0.142.
  - Authors: "PatchTST adds a flatten layer and a linear layer after the transformer blocks, where the relative positions of the linear layer weights corresponding to different tokens are fixed. As a result, the model is able to recognize the relative positions of the tokens even in the absence of positional encoding."
  - Authors also: "If this positional information is lost, the model will be unable to handle temporal dependencies, except for the final flatten and linear layers."
  - Their PE similarity analysis: "for PatchTST, the attention mechanism does not utilize any positional information".
  - The dataset for the 0.142 number is not named in the text I read.
  - — [arXiv 2509.20942](https://arxiv.org/abs/2509.20942)
- **Gong, Tang, Liang, "PatchMixer: A Patch-Mixing Architecture for Long-Term Time Series Forecasting", arXiv 2310.00655v2, Table 3 [verified].** L = 336, T = 720, MSE on Electricity / Weather / ETTh2:
  - Patch + Attention + Dual Heads: 0.203 / 0.319 / 0.396
  - Same without positional encoding: 0.202 / 0.320 / 0.395
  - Patch + Linear Head (no token-mixing module at all): 0.210 / 0.329 / **0.383** (best ETTh2 entry in the table)
  - Authors: "Position encoding tends to reduce accuracy in patch-based models for LTSF tasks, with better performance observed without it in two out of three datasets."
  - — [arXiv 2310.00655](https://arxiv.org/abs/2310.00655)
- **Zhang, Ma, Pal, Zhang, Coates, "Multi-resolution Time-Series Transformer for Long-term Forecasting" (MTST), AISTATS 2024, arXiv 2311.04147v2, Table 4 [verified].**
  - PE *type* ablation only (relative RPE vs sinusoidal absolute vs learned absolute as in PatchTST); there is no "no PE" condition.
  - ETTh2 MSE, H96: 0.257 / 0.258 / 0.258. H720: 0.372 / 0.377 / 0.375.
  - ETTh1 H720: 0.430 / 0.440 / 0.435.
  - Authors: RPE "is beneficial … for most cases", consistent with "RPE performs better than APE when periodicities are important".
  - — [arXiv 2311.04147](https://arxiv.org/abs/2311.04147)
- **Zhang et al., "Intriguing Properties of Positional Encoding in Time Series Forecasting", arXiv 2404.10337v1 (Apr 2024); v2/v3 retitled "Exploring the Role of Token in Transformer-based Time Series Forecasting" [verified].** This is counter-evidence.
  - Claims: "(i) The positional information injected by PEs diminishes as the network depth increases; (ii) Enhancing positional information in deep networks is advantageous".
  - v1 Table I: PatchTST + learnable PE on Weather 0.259 → 0.250 with "enhanced PE". iTransformer w/o PE on Weather 0.258/0.279 vs 0.255 (sinusoidal) / 0.251 (learnable), i.e. ≤ 3 % difference. Datasets are Weather and ECL only, not ETT.
  - v1 Tables VI / VII, captioned "ETTh2", for their own T2B-PE model with point-wise temporal tokens: No PE averages 0.372 vs 0.279 (sinusoidal), a large gap.
  - **Inconsistency:** the text introducing these tables says "We experiment on Weather Dataset". The values (H96 ≈ 0.19–0.21, average ≈ 0.27) look like Weather-scale MSEs, and v3's main table reports T2B-PE on ETTh2 at 0.378 MSE. The "ETTh2" labelling is therefore unreliable.
  - v3 adds that "without PE, the model assigns a very high token significance to most tokens" (Transformer trained on Weather).
  - — [arXiv 2404.10337v1](https://arxiv.org/abs/2404.10337v1); [v3](https://arxiv.org/abs/2404.10337v3)
- **Irani & Metsis, "Positional Encoding in Transformer-Based Time Series Models: A Survey", arXiv 2502.12370v3 [verified].** Benchmarks are classification (15 datasets, TST and PatchTST). "No PE consistently ranks last with 3-17% accuracy degradation", and the authors conclude "positional encoding is not optional for time series classification." No ETT forecasting experiments. — [arXiv 2502.12370](https://arxiv.org/abs/2502.12370)
- **iTransformer (Liu, Hu, Zhang, Wu, Wang, Ma, Long, ICLR 2024, arXiv 2310.06625) [verified].** It drops positional embedding by design: "as the order of sequence is implicitly stored in the neuron permutation of the feed-forward network, the position embedding in the vanilla Transformer is no longer needed here." Its ablation (Table 3) covers ECL / Traffic / Weather / Solar, not ETT. — [arXiv 2310.06625](https://arxiv.org/abs/2310.06625)
- **SAMformer (Ilbert et al., arXiv 2402.10198v3; venue ICML 2024 per my knowledge, not confirmed in the PDF text) [verified for the quote].** Its channel-wise attention "ensures feature permutation invariance, eliminating the need for positional encoding". The time axis is handled by a linear layer, and the model is evaluated on ETTh1 / ETTh2 / ETTm1 / ETTm2 among others. — [arXiv 2402.10198](https://arxiv.org/abs/2402.10198)
- **CATS (Kim, Park, Lee, Kim, NeurIPS 2024, arXiv 2405.16877v3) [verified].**
  - Uses learnable positional embedding for inputs and omits it for the learnable queries.
  - Has no PE-off or input-shuffle ablation; a grep for "shuffl" found nothing.
  - — [arXiv 2405.16877](https://arxiv.org/abs/2405.16877)
- **PatchTST (Nie et al., ICLR 2023, arXiv 2211.14730) [verified by grep].** The arXiv full text contains no PE-removal or shuffle ablation. The learnable additive PE "is applied to monitor the temporal order of patches". — [arXiv 2211.14730](https://arxiv.org/abs/2211.14730)

### Inferences
- Across patch-based models with a flatten / linear head (PatchTST, PatchMixer, MTST), PE removal or PE-type changes move ETTh2 MSE by ≤ ~1–1.6 %. This matches the user's observation that body-level order processing contributes little on ETTh2 / ETTm2.
- Zida et al. give the mechanism in exactly the user's terms: the flatten-linear head has fixed position-specific weights, so position is recoverable without PE or body order processing.
- The counter-evidence (Zhang et al.; the classification survey) concerns (a) point-wise temporal tokens, where no flatten head exists over patches, or (b) classification, where the head is typically order-blind. Both are settings where the body must carry order. This fits the user's own contrast: on MIT-BIH, with an order-blind head, order use passes through the body.

### Gaps
- I found no paper reporting a PE-off ablation of PatchTST itself on ETTh2 / ETTm2 with per-horizon numbers.
- Zida et al.'s PE-zeroing experiment does not name its dataset in the text I read.
- The "Intriguing properties" ETTh2 tables are internally inconsistent (see above), so they should not be cited as ETTh2 evidence without checking the code or contacting the authors.

## Q3. Removing attention / token mixing across patches on ETT without loss

### Takeaway
Several independent papers show that removing or neutralising cross-patch attention in PatchTST changes ETT MSE by about 0–2 %, and often improves it on ETTh2 / ETTm2. In each case the remaining model lets tokens interact only through the flatten-linear head:
- Zida et al.: zero / identity / mean attention.
- Kim & Kim: attention-free PatchTST trained from scratch, ETTh2 +0.5 %, ETTm2 +0.6 %.
- RAM: MLP-replace-attention, ETTh2 +0.2 to +1.0 %, ETTm2 -0.4 to +1.0 %.
- CATS: PatchTST without self-attention on ETTm1.
- PITS: patch-independent MLP vs Transformer, ETTh2 0.334 vs 0.342.

One nuance: when the head is a per-token shared projection rather than a flatten head, the attention design does matter on ETT (Shen et al. 2025, see Q4).

### Cited Findings
- **Zida et al., arXiv 2509.20942 (preprint) [verified].**
  - Table 1: PatchTST on ETTm2 with vs without multi-head attention, MSE 0.277 vs 0.277.
  - Variants in Tables 7–10: RAW (learned attention); EYE (identity attention, tokens mutually invisible); ZERO (attention output = 0, so the block reduces to an FFN and, quoting the authors, "different tokens remain in an independent state until the final flatten and linear layers aggregate them"); MEAN (uniform 1/T attention).
  - Results are mean ± std over seeds. The input length is not stated in the text I read.
  - H96 (Table 7), MSE as RAW / EYE / ZERO / MEAN:
    - ETTh1: 0.404 / 0.381 / 0.384 / 0.392
    - **ETTh2: 0.306 / 0.290 / 0.291 / 0.295**
    - ETTm1: 0.304 / 0.294 / 0.294 / 0.300
    - **ETTm2: 0.174 / 0.174 / 0.174 / 0.175**
    - Weather: 0.162 / 0.152 / 0.152 / 0.154
  - H720 (Table 10), same order:
    - ETTh1: 0.559 / 0.459 / 0.467 / 0.521
    - **ETTh2: 0.416 / 0.410 / 0.411 / 0.419**
    - ETTm1: 0.442 / 0.427 / 0.426 / 0.435
    - **ETTm2: 0.377 / 0.369 / 0.369 / 0.375**
  - Authors: "the model's performance remained unaffected even after the replacement of the context-aware attention mechanism … with performance even improving on certain datasets. On the ECL and Traffic datasets, the zero-attention model experienced a slight performance drop".
  - Perturbation of a trained model (Fig. 1): degrading attention caused no "noticeable disruption", while perturbing the FFN "led to a substantial decrease".
  - Patch-length sweep: even with patch length = input length (a single token, so the backbone is an MLP) there is "no significant decrease in performance".
  - — [arXiv 2509.20942](https://arxiv.org/abs/2509.20942)
- **Kim & Kim, arXiv 2611.31730v1 (Nov 2026), Table 39 [verified].**
  - PatchTST, seq_len 336, H96, 3 seeds; "ablated" = attention output zeroed in the trained model; "from scratch" = trained with attention output fixed to zero.
  - ETTm1: 0.289 → ablated 0.340 (+17.6 %), from scratch 0.295 (+2.0 %)
  - **ETTm2: 0.164 → 0.183 (+11.4 %), 0.165 (+0.6 %)**
  - ETTh1: 0.375 → 0.381 (+1.6 %), 0.377 (+0.4 %)
  - **ETTh2: 0.275 → 0.276 (+0.3 %, "not positive for every seed"), 0.276 (+0.5 %)**
  - 8-dataset mean: +14.4 % ablated, +2.0 % from scratch, at most +5.4 % on any dataset (Traffic).
  - Authors: the retrained network "forecasts within a few percent of PatchTST, with the FFN as its only nonlinear transformation of token content … and with tokens interacting only through the linear head."
  - Their explanation of the frozen-model cost on ETTm2 (+11.4 % with almost no probing change) is a train/inference shift, not a missing feature.
  - — [arXiv 2611.31730](https://arxiv.org/abs/2611.31730)
- **Guo, Deng, Wei, Dou, Shen, Zhao, "RAM: Replace Attention with MLP for Efficient Multivariate Time Series Forecasting", arXiv 2410.24023v2, Table 5 [verified].**
  - Method: the attention layer is removed, keeping feed-forward, residual and LayerNorm.
  - Model: PatchTST/42, MSE original → MLP-replace-attention, with relative change.
  - **ETTh2**: H96 0.275 → 0.277 (+0.63 %); H192 0.339 → 0.340 (+0.20 %); H336 0.328 → 0.331 (+0.81 %); H720 0.378 → 0.383 (+1.02 %).
  - **ETTm2**: H96 0.165 → 0.165 (-0.05 %); H192 0.221 → 0.223 (+0.97 %); H336 0.276 → 0.279 (+0.79 %); H720 0.364 → 0.363 (-0.44 %).
  - ETTh1: +0.44 / +0.39 / -0.07 / -0.47 %. ETTm1: +0.99 / +0.05 / +0.69 / -0.69 %.
  - Contrast, Traffic: +5.4 / +4.0 / +3.9 / +2.3 %.
  - Authors: the scaled dot-product attention "is redundant"; "replacing the attention layer with the MLP layer maintains performance for LTSF tasks, demonstrating that attention is not essential". Larger drops occur on high-variate datasets (Traffic, Electricity).
  - **Caveat (noted by Kim & Kim and visible in RAM's text):** RAM states a look-back of 96 but labels the model PatchTST/42, which is the 336-step setting. Its ETTh2 H96 baseline (0.275) matches the L = 336 published value.
  - — [arXiv 2410.24023](https://arxiv.org/abs/2410.24023)
- **CATS, Table 1 [verified].**
  - PatchTST on ETTm1, original vs "w/o self-attn" (self-attention replaced by a linear embedding layer, non-overlapping patches of length 24).
  - MSE: H96 0.290 vs 0.290; H192 0.332 vs 0.328; H336 0.366 vs 0.359; H720 0.416 vs 0.414.
  - Authors: "self-attention may not only be unnecessary for effective time series forecasting but could even hinder performance".
  - CATS Table 7: replacing CATS's cross-attention layers with self-attention worsens ETTm1 (H720: 0.400 zero SA vs 0.429 one SA vs 0.442 two SA).
  - The input length for Table 1 is not stated. Its "original" column equals PatchTST's published ETTm1 numbers (0.290 / 0.332 / 0.366 at H96–336 match PatchTST/42; 0.416 at H720 matches PatchTST/64).
  - — [arXiv 2405.16877](https://arxiv.org/abs/2405.16877); [PatchTST arXiv 2211.14730](https://arxiv.org/abs/2211.14730)
- **Lee, Park, Lee, "Learning to Embed Time Series Patches Independently" (PITS), ICLR 2024, arXiv 2312.16427v4, Table 7 [verified].**
  - Self-supervised pretraining then forecasting; input 512, patch 12; MSE averaged over 4 horizons.
  - With the patch-independent (PI) pretraining task:
    - Linear (no patch interaction): ETTh1 0.408, ETTh2 0.338, ETTm1 0.358, ETTm2 0.243; average 0.340.
    - MLP (no patch interaction): 0.407, 0.334, 0.355, 0.253; average 0.337.
    - MLP-Mixer (patch interaction): 0.409, 0.341, 0.352, 0.253; average 0.339.
    - Transformer (patch interaction): 0.415, 0.342, 0.350, 0.256; average 0.341.
  - Authors: "capturing such patch dependencies might not be an optimal strategy … learning to embed patches independently results in better time series representations"; "PI architectures exhibit competitive performance compared to PD architectures".
  - — [arXiv 2312.16427](https://arxiv.org/abs/2312.16427)
- **TSMixer (Chen et al., TMLR 09/2023, arXiv 2303.06053v5) [verified, quote only].** "TMix-Only performs at a level comparable to the state-of-the-art PatchTST, suggesting that the simple time-mixing layer is on par with more complex attention mechanisms." Time-mixing MLPs use fixed, position-specific weights, not content-based token mixing. I did not extract its per-dataset ETT numbers. — [arXiv 2303.06053](https://arxiv.org/abs/2303.06053)
- **Tang & Zhang, "Unlocking the Power of Patch: Patch-Based MLP for Long-Term Time Series Forecasting" (PatchMLP), arXiv 2405.13575v3; AAAI 2025 per Kim & Kim's reference list [quote verified, venue not verified].** Intro: "Attention is so poor that it cannot even outperform a simple single-layer MLP". Kim & Kim summarise it as attributing "the gains mainly to patching rather than attention". — [arXiv 2405.13575](https://arxiv.org/abs/2405.13575)
- **Chen, Céspedes, Barnaghi, "A Closer Look at Transformers for Time Series Forecasting: Understanding Why They Work and Where They Struggle", ICML 2025, PMLR 267: 7763–7780 [verified from the PMLR PDF].** No arXiv version found.
  - Finding: "intra-variate dependencies are the primary contributors to prediction performance on benchmarks, while inter-variate dependencies have a minor impact".
  - Z-score normalisation and skip connections are "crucial".
  - Results are "largely influenced by the self-dependent and stationary nature of benchmark datasets".
  - Its ablations (skip connections, variate-dependent decoder, Z-norm on iTransformer) do not test token order or PE.
  - — [PMLR v267 chen25f](https://proceedings.mlr.press/v267/chen25f.html)

### Inferences
- The user's "memoryless body ≈ normal body" result on ETTh2 / ETTm2 has a direct published counterpart. PatchTST's attention can be zeroed or removed (Zida et al. ZERO; Kim & Kim from scratch; RAM) with ≤ ~1 % MSE change on ETTh2 / ETTm2, and frequently a small improvement. In all of these, the only cross-token path left is the flatten-linear head.
- The literature also shows the effect is dataset-dependent:
  - Kim & Kim: larger costs on ETTm1 / Weather / Electricity / Traffic, both for frozen knockouts and for attention's restoration share.
  - RAM: larger drops on Traffic / Electricity.
  - So the "body adds nothing" claim is safest on ETTh1 / ETTh2 / ETTm2, which is exactly where the user's evidence lies.

### Gaps
- Zida et al. do not state the look-back length for their benchmark tables. Kim & Kim and RAM use L = 336 (RAM's text is internally inconsistent). None uses L = 96 with 6 patch tokens.
- No paper tests a *recurrent / stateful* (memoryless vs stateful) body on ETT in the way the user did. The published ablations are attention-based.
- I could not confirm SAMformer's or PatchMLP's venue from the PDFs.

## Q4. Papers stating that order information is carried by the flatten / linear head or the embedding, not by the token-mixing body

### Takeaway
At least four sources say this explicitly or nearly so:
- Zida et al. (2025): the flatten-linear head's fixed per-token weights let PatchTST recognise token positions without PE.
- Kim & Kim (2026): in attention-free PatchTST, tokens interact only through the linear head, and PatchTST's body does not raise the decodability of token position.
- iTransformer (ICLR 2024): order is "implicitly stored in the neuron permutation" of the MLP embedding / FFN.
- CATS (NeurIPS 2024): visualises temporal structure in the final linear layer's weights.

Supporting this, Shen et al. (2025) show that replacing a flatten head with a per-token shared projection costs a lot on ETT, and that attention design only matters in that configuration. Tan et al. (2024) show that shuffle sensitivity survives removing the body.

### Cited Findings
- **Zida et al., arXiv 2509.20942 (preprint) [verified].**
  - "PatchTST adds a flatten layer and a linear layer after the transformer blocks, where the relative positions of the linear layer weights corresponding to different tokens are fixed. As a result, the model is able to recognize the relative positions of the tokens even in the absence of positional encoding."
  - "for PatchTST, the attention mechanism does not utilize any positional information".
  - — [arXiv 2509.20942](https://arxiv.org/abs/2509.20942)
- **Kim & Kim, arXiv 2611.31730 [verified].**
  - The attention-free PatchTST forecasts "within a few percent of PatchTST … with tokens interacting only through the linear head."
  - Table 21, probing of token position ("position_quarter", whose label depends on a token's position): Layer-1 deltas for PatchTST are attention -0.9 pp and FFN -3.4 pp, i.e. the body makes position slightly *less* linearly decodable. For iTransformer (variate tokens) the deltas are +11.3 / +8.1.
  - The paper's framing: the probing framework "targets models whose probed representations are read by a linear forecasting head".
  - — [arXiv 2611.31730](https://arxiv.org/abs/2611.31730)
- **iTransformer, arXiv 2310.06625 [verified].** "as the order of sequence is implicitly stored in the neuron permutation of the feed-forward network, the position embedding in the vanilla Transformer is no longer needed here." The Embedding (R^T → R^D) and Projection are MLPs, so time order is encoded by position-specific weights in the embedding, not by token mixing. — [arXiv 2310.06625](https://arxiv.org/abs/2310.06625)
- **CATS, Fig. 2 [verified].** "Absolute values of weights in the final linear layer for different PatchTST variations. The distinct patterns reveal how each model captures temporal information." The variant with self-attention replaced by a linear layer "demonstrates the clearest capture of temporal information, suggesting that the self-attention mechanism itself may not be necessary for capturing temporal information." — [arXiv 2405.16877](https://arxiv.org/abs/2405.16877)
- **Shen, Chen, Fu, Ren et al., "The Power of Architecture: Deep Dive into Transformer Architectures for Long-Term Time Series Forecasting", arXiv 2507.13043v1 (preprint), Tables 2–3 [verified].**
  - Table 3, MSE averaged over 4 horizons, comparing the prediction head's "aggregation". No aggregation = shared projection applied to each token separately; complete = flatten all tokens, then project.
    - ETTh1: no 0.474 / partial 0.439 / complete 0.410
    - **ETTh2: 0.393 / 0.350 / 0.335**
    - ETTm1: 0.363 / 0.355 / 0.351
    - **ETTm2: 0.290 / 0.270 / 0.260**
  - Table 2 (attention-mask comparison) uses the per-token "no aggregation" head; its encoder-only row equals Table 3's no-aggregation row.
  - With that head, bi-directional attention beats causal (decoder-only) attention: ETTh2 0.393 vs 0.441; ETTm2 0.290 vs 0.324. The gap "is significant for Illness and four ETT datasets, but minimal for Weather, ECL, and Traffic."
  - Authors' explanation: "in the attention module, token interaction occurs at the token-wise level. However, a complete aggregation in the prediction head flattens token embedding into a one-dimensional vector before projection, enabling interaction at both token-wise and feature-wise levels."
  - The look-back is given in the paper's setup section; the line I read was truncated, so I did not confirm the value.
  - — [arXiv 2507.13043](https://arxiv.org/abs/2507.13043)
- **Tan et al., arXiv 2406.16964 [verified].** In "w/o LLM", "the input encodings are passed directly to the output" projection, and it degrades about as much under input shuffling as the full model (ETTh2 sf-all 31.2 % vs Time-LLM 27.1 %; ETTm2 49.8 % vs 47.0 %). So the order sensitivity is carried by the patch embedding and output projection, not the body. — [arXiv 2406.16964](https://arxiv.org/abs/2406.16964)
- **Zida et al., ZERO-attention definition [verified].** "For PatchTST, different tokens remain in an independent state until the final flatten and linear layers aggregate them." This variant matches or beats RAW on ETTh2 / ETTm2 (Q3). — [arXiv 2509.20942](https://arxiv.org/abs/2509.20942)

### Inferences
- The literature supports the user's decomposition. On ETT (especially ETTh2 / ETTm2), a PatchTST-style model gets its order information from the position-specific weights of the flatten-linear head (and, in iTransformer-style models, from the embedding MLP), not from content-based token mixing.
- Shen et al. add the complementary condition. When the head is order-blind (per-token shared projection), the body's attention design *does* matter on ETT, and accuracy is much worse. So "the body does not need order" is conditional on a flatten head. This mirrors the user's MIT-BIH observation that order passes through the body when the head is order-blind.
- Citable framing for a paper: "Consistent with prior analyses of patch-based forecasters (Zida et al., 2025; Kim & Kim, 2026; Tan et al., 2024), the flatten-linear head carries the token-order information on ETT, and the token-mixing body contributes little (Zeng et al., 2023; Kim et al., 2024; Guo et al., 2024)."

### Gaps
- None of these papers runs the user's exact two-part test: body-only token shuffle vs head-input token shuffle in the same trained model. Zida et al. (PE zeroing) and Kim & Kim (chunk-shuffle activation patching) are the closest.
- Zida et al. and Shen et al. are unrefereed preprints as far as I could verify. Kim & Kim carries a NeurIPS 2026 footer, but I did not verify acceptance.
- I did not find a published claim specific to ETTh2 / ETTm2 explaining *why* these two datasets need less body-level order than ETTm1 / Weather. Kim & Kim and RAM only report the dataset dependence.
