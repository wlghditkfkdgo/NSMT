# Why ETT (esp. ETTh2 / ETTm2) does not reward order / memory across tokens: dataset characterisations and SNN forecasting evidence

Research date: 2026-11-30. Method: full texts were downloaded from arXiv / PMLR and converted to text (pdftotext), then searched and read around each quoted passage. Markers used below:
- **[verified]**: I read the claim / number in the paper text in this session.
- **[prior notes]**: taken from the lab's earlier verified notes (`research_notes/순서와 축적이 중요한 시계열 과제 후보/forecasting_regression_anomaly.md`, `research_notes/ETT patch 길이 관행 조사/snn_patch_settings.md`), not re-read today.
- **[venue from memory]**: the venue is not stated in the text I read.
Unless stated otherwise, ETT numbers are multivariate MSE / MAE on standardized data with the usual 12/4/4-month split.

## A1. What published dataset characterisations say about ETT (ETTh1 / ETTh2 / ETTm1 / ETTm2)

### Takeaway
ETTh2 and ETTm2 stand out among the four ETT sets: TFB-style measures give them strong trend, no seasonality flag and about 6–7× more distribution shift than ETTh1 / ETTm1. The 2025–26 "accuracy law" study finds 100 % of their variables already at the estimated lowest reachable error. Everything that can be predicted is captured by daily periodicity, trend and level shift (low-pass content), which a linear map over the window can read. No source calls ETTh2 / ETTm2 a random walk, and naive "repeat" forecasts are clearly worse than modern models, so "the data are unpredictable" is the wrong explanation. "The predictable part needs no sequential state" is the supported one.

### Cited Findings
**TFB benchmark (Qiu et al., PVLDB 2024, arXiv 2403.20150)**
- TFB defines six characteristics (trend, seasonality, stationarity, shifting, transition, correlation) and says the per-dataset values "can be found in our code repository", not in the paper. [verified] — [TFB, Sec. 4.1](https://arxiv.org/abs/2403.20150)
- Multivariate result Table 7 lists datasets "ordered based on their trend characteristic, where datasets with weaker trend occur first": PEMS04, METR-LA, PEMS08, Traffic, Solar, ETTm1, Weather, ILI, Electricity, ETTh1, Exchange, **ETTm2, ETTh2**. Within that table, ETTm2 and ETTh2 are the two strongest-trend datasets. [verified] — [TFB, Sec. 5.2.2, Table 7](https://arxiv.org/abs/2403.20150)
- TFB's conclusions: "Transformer-based methods generally outperform other methods on datasets with weak trend. Next, Linear-based methods tend to perform moderately better on datasets with strong trend". Also: "Linear-based methods excel when the dataset shows an increasing trend or significant shifts". [verified] — [TFB, Sec. 5.2.2 and 5.3.1](https://arxiv.org/abs/2403.20150)
- TFB's numeric values as reproduced in TSCOMP (Liang et al., KDD 2026, arXiv 2605.26562), Table 9 "Datasets characteristics from TFB" (columns: Trend, Seasonal, Unstationary, Transition, Shifting, Correlation) [verified in TSCOMP; not checked against the TFB repository]:
  - ETTh1: Trend ✓, Seasonal ×, 0.0012, 0.0198, **0.0614**, 0.6302
  - ETTh2: Trend ✓, Seasonal ×, 0.0218, 0.0420, **0.4038**, 0.5090
  - ETTm1: Trend ×, Seasonal ×, 9.73e-05, 0.0269, **0.0630**, 0.6124
  - ETTm2: Trend ✓, Seasonal ×, 0.0030, 0.0377, **0.4056**, 0.5036
  - For comparison, ECL: × / ✓ / 0.0051 / 0.0105 / 0.0749 / 0.8025; Traffic: × / × / 3.71e-08 / 0.0109 / 0.0670 / 0.8135; Weather: × / × / 1.04e-08 / 0.0368 / 0.2136 / 0.6942; Exchange: ✓ / × / 0.3598 / 0.0623 / 0.3253 / 0.5655.
  - Source: [TSCOMP, App. Table 9](https://arxiv.org/abs/2605.26562)
- TFB uses ETTh2 to illustrate the test-time "Drop Last" bug. With look-back 512 and horizon 336, the reported MSE of PatchTST / DLinear / FEDformer changes with batch size (Table 2). [verified] — [TFB, Sec. 1, Table 2](https://arxiv.org/abs/2403.20150)

**Forecastability (spectral entropy) — TimeMixer, by the TSLib group (Wang et al., ICLR 2024, arXiv 2405.14616)**
- "Forecastability is calculated by one minus the entropy of Fourier decomposition of time series (Goerg, 2013). A larger value indicates better predictability."
  - ETTh1 0.38, ETTh2 0.45, ETTm1 0.46, ETTm2 0.55.
  - Electricity 0.77, Weather 0.75, Traffic 0.68, Solar 0.33, M4 0.43–0.47.
  - Text: "ETT, M4, and Solar-Energy exhibit relatively low forecastability".
  - The table lists ETTh frequency as "15 min", an error in the source.
  - [verified] — [TimeMixer, Table 1 and Table 6](https://arxiv.org/abs/2405.14616)
- The TSLib survey itself (Wang et al., arXiv 2407.13278, IEEE TPAMI header) has no per-dataset forecastability or characteristic table. Its only ETT-specific analysis is a zero-shot context-length study of foundation models. There it says "excessively long inputs may introduce irrelevant information or stochastic noise" and that the optimum depends on "the inherent predictability of the input data". [verified] — [TSLib survey, Sec. on TSFM input length](https://arxiv.org/abs/2407.13278)
- Caveat from the same group: "Accuracy law" (Wang, Wu, …, Long, arXiv 2510.02729v2, marked "Preliminary work") finds that classical series-wise predictability metrics do not track the achievable error. Pearson correlation with MSE: ACF 0.0444, ADF −0.0428, ForeCA (the Goerg forecastability) −0.0541 (Table 1). Their words: "a long-standing gap between forecastability and forecasting methods". [verified] — [Accuracy law, Sec. 3.3 and Table 1](https://arxiv.org/abs/2510.02729)

**Entropy / stationarity / complexity table — Brigato et al., "There are no Champions in Supervised Long-Term Time Series Forecasting" (TMLR 01/2026, arXiv 2502.14045v2), Table 6** [verified]
- Spectral entropy: ETTh1 0.669, ETTm1 0.548, ETTh2 0.639, ETTm2 0.527; Electricity 0.497, Weather 0.57, Exchange 0.347.
- Sample entropy: 0.769 / 0.430 / 0.526 / 0.319; Electricity 0.714, Weather 0.110, Exchange 0.066.
- ADF γ ("scales with stationarity", more negative = more stationary): −5.909 / −14.985 / **−4.136** / −5.664; Electricity −8.445, Weather −26.681, Exchange −1.902.
- Higuchi fractal dimension ("complexity"): 0.497 / 0.485 / 0.397 / 0.425.
- PC1 explained variance (inter-variate similarity): 0.344 / 0.346 / 0.431 / 0.431.
- Source: [Brigato et al., Table 6 and App. B.1](https://arxiv.org/abs/2502.14045)

**Stationarity — Non-stationary Transformers (Liu et al., NeurIPS 2022 [venue from memory], arXiv 2205.14415)**
- ADF test statistic (smaller = more stationary): Exchange −1.889, ILI −5.406, **ETTm2 −6.225**, Electricity −8.483, Traffic −15.046, Weather −26.661. ETTm2 is the least stationary of the standard long-horizon sets after Exchange and ILI. [verified] — [NS-Transformer, Table 1](https://arxiv.org/abs/2205.14415)

**Distribution drift — BasicTS+ (Shao et al., IEEE TKDE 2024, arXiv 2310.06119)**
- "ETT contains data from transformer sensors. Although it contains evident cyclic patterns, the period is not fixed, and the mean is shifting, indicating distribution drift. This is because the measured values are affected by external, unobserved factors, such as weather and sensor quality." [verified] — [BasicTS+, Sec. V-A](https://arxiv.org/abs/2310.06119)
- In t-SNE / KDE plots of train vs test windows (P = F = 336), "the data distributions of the training and testing sets in PEMS03 exhibit a high degree of similarity, whereas in the cases of ETTh2 and ExchangeRate, such similarity is not observed". [verified] — [BasicTS+, Fig. 2 text](https://arxiv.org/abs/2310.06119)
- Hypothesis 1.2: "Basic neural networks generally outperform advanced ones on datasets with significant distribution drift and datasets with unclear patterns, while advanced neural networks suffer from over-fitting". [verified] — [BasicTS+, Sec. V-A](https://arxiv.org/abs/2310.06119)
- Counterpoint: Brigato et al. re-test this with HP search and find PatchTST beats DLinear on both the clear- and the unclear-pattern datasets, "contradicting the previous recommendations". [verified] — [Brigato et al., Sec. 4](https://arxiv.org/abs/2502.14045)
- Zeng et al. (AAAI 2023, arXiv 2205.13504), App. C: "there are serious distribution shifts between training and test sets … on ETTh1 and ETTh2 datasets. Simply normalization via the last value from the lookback window can greatly relieve the distribution shift problem". [verified] — [Zeng et al., App. C.1](https://arxiv.org/abs/2205.13504)

**Periodicity**
- Saqur, Bergmeir, Horvath, Schmidt, Rudzicz, Lyons, "Seeking SOTA: Time-Series Forecasting Must Adopt Taxonomy-Specific Evaluation to Dispel Illusory Gains" (arXiv 2603.15506v2, Aug 2026; no venue stated) [verified]:
  - "A critical characteristic of the ETT datasets is their strong and persistent periodicity".
  - ACF peaks are at lag 24 (ETTh1 / ETTh2) and lag 96 (ETTm1 / ETTm2), with "striking similarity in ACF patterns … between the train and test segments".
  - "This inherent, stable periodicity implies that forecasting models, even simpler linear ones like LTSF-Linear, can achieve strong performance by effectively capturing these recurring cycles".
  - "ETTh2 displays consistent daily periodic behavior."
  - Source: [Seeking SOTA, App. E.1](https://arxiv.org/abs/2603.15506)
- CycleNet (Lin et al., NeurIPS 2024) sets its learnable cycle length to 24 for ETTh1 / ETTh2 and 96 for ETTm1 / ETTm2 (168 for Electricity / Traffic), "confirmed through the ACF analysis". [verified] — [CycleNet, Sec. 4.1 and Table](https://arxiv.org/abs/2409.18479)
- SpikeLite describes ETT as exposing "trend and periodic components at different sampling frequencies" and ETTh1 / ETTh2 as "combining trend, periodicity, and regime-dependent variation". [verified] — [SpikeLite, App. A](https://arxiv.org/abs/2609.35097)
- Conflict: TFB's binary "Seasonal" flag is × (false) for all four ETT sets (as reproduced by TSCOMP), while Seeking SOTA, CycleNet and SparseTSF treat ETT as strongly daily-periodic. TFB's seasonality is a thresholded seasonal-strength test, so a weak but regular daily cycle can fall below the threshold. Not resolved in either source. — [TSCOMP Table 9](https://arxiv.org/abs/2605.26562); [Seeking SOTA, App. E.1](https://arxiv.org/abs/2603.15506)

**Low-frequency content — FITS (Xu, Zeng, Xu, ICLR 2024 [venue from memory], arXiv 2307.03756)**
- FITS keeps only frequencies up to an n-th harmonic of the dominant period: "the high-frequency components filtered out by the LPF typically comprise noise, which are inherently irrelevant for effective time series modeling". [verified] — [FITS, Sec. 3](https://arxiv.org/abs/2307.03756)
- ETTh2 (Table 4), look-back 90, forecasting-only supervision [verified] — [FITS, Table 4](https://arxiv.org/abs/2307.03756):
  - H = 96: MSE 0.2939 keeping up to the 2nd harmonic vs 0.2924 up to the 5th (−0.5 %).
  - H = 720: 0.4209 vs 0.4199.
  - Longer look-back helps more: H = 96 goes 0.2939 → 0.2756 from L = 90 to 720.
  - Text: "increasing the cutoff frequency only results in marginal performance improvements".
- ETTm2 (Table 15), look-back 90 [verified] — [FITS, App. Table 15](https://arxiv.org/abs/2307.03756):
  - H = 96: 0.1860 (6th harmonic) vs 0.1855 (12th).
  - H = 720: 0.4090 vs 0.4087.
  - "FITS constantly achieves SOTA performance on the ETTm2 dataset with under 10k parameters."

**Saturation — Accuracy law (arXiv 2510.02729v2)** [verified]
- Relative improvement of new models on ETT by year, 2022 → 2025: "14.98%, 7.77%, 3.93%, and 3.51%". — [Accuracy law, Sec. 1 / Fig. 1](https://arxiv.org/abs/2510.02729)
- Saturation test (univariate, input 96 → predict 96, best of five SOTA deep models per variable; Table 2): count of variables already below the error estimated from window-wise pattern complexity:
  - ETTh1 4/7 (57.14 %)
  - **ETTh2 7/7 (100 %)**
  - ETTm1 6/7 (85.71 %)
  - **ETTm2 7/7 (100 %)**
  - Electricity 314/321 (97.82 %), Traffic 677/862 (78.54 %), Weather 20/21 (printed "85.24 %", which does not equal 20/21 = 95.2 %; inconsistency in the source), Exchange 8/8.
  - Text: "100% of the variables in the ETTh2, ETTm2, Weather and Exchange-Rate benchmarks fall below the estimated performance bound, suggesting that these datasets can be considered saturated."
  - Source: [Accuracy law, App. C, Table 2](https://arxiv.org/abs/2510.02729)

### Inferences
- Among the four ETT sets, ETTh2 and ETTm2 combine (a) the strongest trend and level shift (TFB shifting ≈ 0.40 vs ≈ 0.06 for ETTh1 / ETTm1), (b) channels that move together more (PC1 share 0.431 vs 0.344 / 0.346), with ETTm2 also having the lowest sample entropy of the four (0.319; Brigato), and (c) full saturation in the accuracy-law test. What is predictable there is a smooth level / trend plus a daily cycle. A linear map over the window, plus instance normalisation, already reads both. A body that carries state across 6 tokens has nothing left to add. This is consistent with the lab's finding that memoryless and order-shuffled Neocortex variants match the stateful one on exactly these two datasets.
- The "low forecastability" numbers (TimeMixer) should not be cited alone as the explanation: the same group later shows ForeCA-type forecastability does not correlate with achievable error. The safer wording is "already at the empirically reachable error", citing the accuracy law.
- No published characterisation supports calling ETTh2 / ETTm2 a random walk (see A2: last-value repetition is far worse than modern models). The appropriate claim is "distribution-shifted, trend-plus-daily-cycle, low-frequency, saturated".

### Gaps
- The raw TFB characteristic values (continuous trend / seasonality strengths) for ETT were not read from the TFB repository. The numbers above come from TSCOMP's reproduction (binary trend / seasonal flags plus four numbers).
- No paper found that computes forecastability or entropy per ETT channel together with per-model order sensitivity.
- No paper found that explicitly calls ETTh2 or ETTm2 "near random walk" or "noise-dominated". FITS says filtered high frequencies are noise in general, not specifically for ETTh2 / ETTm2.

## A2. Are naive / simple baselines competitive on ETT, and does ETT performance saturate?

### Takeaway
Naive "repeat the past" forecasts are not competitive with modern models at look-back 96. On ETTh2 they beat the 2021-era Transformers (Informer etc.) by large margins, but not anything after 2022. Every linear or classical model with instance normalisation matches or beats the best deep models on ETTh2 / ETTm2:
- closed-form OLS
- AR / Auto-AR
- a single linear layer + RevIN
- SparseTSF (< 1k parameters)
- FITS (< 10k parameters)

Sequence-modelling bodies with frozen random weights do as well as trained ones. Gains on ETT therefore come from normalisation and a linear read-out of trend / period, not from learned temporal processing.

### Cited Findings
**Naive repetition**
- Zeng et al. (AAAI 2023), Table 2, "Repeat repeats the last value in the look-back window" [verified] — [Zeng et al., Table 2 and Sec. 5.2](https://arxiv.org/abs/2205.13504):
  - ETTh2, H = 96 / 192 / 336 / 720: MSE 0.432 / 0.534 / 0.591 / 0.588.
  - ETTm2: 0.266 / 0.340 / 0.412 / 0.521.
  - Same table, NLinear (last-value normalisation + one linear layer, L = 336): ETTh2 0.277 / 0.344 / 0.357 / 0.394; ETTm2 0.167 / 0.221 / 0.274 / 0.368.
  - Transformers at L = 96: FEDformer ETTh2 0.346 / 0.429 / 0.496 / 0.463; Informer 3.755 / 5.602 / 4.721 / 3.647.
  - Text: Repeat "surprisingly outperforms all Transformer-based methods on Exchange-Rate (around 45%)", attributed to Transformers that "overfit toward sudden change noises".
- Historical Inertia (Cui et al., arXiv 2103.16349; CIKM 2021 [venue from memory]): HI uses "the most recent historical data-points in the input time series" as the forecast [verified] — [HI, Table 3 and Sec. 3.4](https://arxiv.org/abs/2103.16349):
  - Multivariate ETTh2 MSE at H = 24 / 48 / 168 / 336 / 720: HI 0.266 / 0.379 / 0.572 / 0.567 / 0.635, vs Informer 0.720 / 1.457 / 3.489 / 2.723 / 3.467.
  - Text: "bringing in up to 82% relative improvement".
  - Univariate: "Informer and its variant almost dominate the ETTh2 dataset".
- Seeking SOTA says that for "LTSF benchmarks such as ETTm2 and Weather", "A seasonal naïve model (e.g., repeating past day/hour values) can achieve surprisingly low MSE on such datasets", but gives no number. [verified] — [Seeking SOTA, Sec. on metrics](https://arxiv.org/abs/2603.15506)

**Classical / linear models match the best deep models**
- Seeking SOTA, Table 3, ETT MSE at H = 96 / 192 / 336 / 720 [verified] — [Seeking SOTA, Table 3](https://arxiv.org/abs/2603.15506):
  - "AR (1951) (with d=0)": ETTh2 0.271 / 0.334 / 0.361 / 0.395; ETTm2 0.163 / 0.218 / 0.271 / 0.366.
  - Auto-AR: ETTh2 0.269 / 0.332 / 0.359 / 0.394.
  - TimeMixer++ (2025): ETTh2 0.276 / 0.342 / 0.346 / 0.392; ETTm2 0.170 / 0.229 / 0.303 / 0.373.
  - iTransformer: ETTh2 0.297 / 0.380 / 0.428 / 0.427; ETTm2 0.180 / 0.250 / 0.311 / 0.412.
  - PatchTST: ETTh2 0.308 / 0.393 / 0.427 / 0.436.
  - Abstract: these datasets' "dominant auto-correlation patterns and seasonal cycles … can be effectively captured by simpler linear or statistical models, rendering complex deep-learning architectures frequently no more performant than their classical counterparts".
- Toner & Darlow, "An Analysis of Linear Time Series Forecasting Models" (arXiv 2403.14587; ICML 2024 [venue from memory, ICML 2024 template]) [verified] — [Toner & Darlow, Abstract and Table 2](https://arxiv.org/abs/2403.14587):
  - Popular linear variants (DLinear, FITS, RLinear, NLinear) "are equivalent and functionally indistinguishable from standard, unconstrained linear regression", and "the simpler closed form solutions are superior forecasters across 72% of test settings".
  - Table 2, closed-form OLS with instance norm: ETTh2 H = 96 0.270, H = 192 0.331; ETTm2 H = 96 0.162, H = 720 0.349.
- RLinear (Li, Qi, Li, Xu; arXiv 2305.10721v2, published in Academia AI and Applications, DOI 10.20935/AcadAI8236) [verified] — [RLinear, Table 1 and Sec. 2](https://arxiv.org/abs/2305.10721):
  - Table 1 (L = 336, H = 336). RLinear (one linear layer + RevIN): ETTh2 0.325 / 0.386, ETTm2 0.273 / 0.326.
  - Trained vs frozen random temporal feature extractors (†), ETTh2 MSE: PatchTST 0.331 vs †0.328; TimesNet 0.358 vs †0.342; SCINet 0.365 vs †0.349.
  - Same comparison on ETTm2: PatchTST 0.276 vs †0.280; TimesNet 0.304 vs †0.306; SCINet 0.329 vs †0.299.
  - Text: "Sometimes, these complicated models even perform worse than their prototypes with frozen randomly initialized weights in their temporal feature extractors. These intriguing observations prompt us to question whether temporal feature extractors are effective in LTSF tasks".
  - Abstract: "affine mapping dominates forecasting performance across commonly utilized benchmarks, with models learning similar transition matrices from input to output".
- SparseTSF (Lin et al., ICML 2024, PMLR 235; look-back 720 "Following FITS") [verified] — [SparseTSF, Sec. 1 and Table 2](https://arxiv.org/abs/2405.00946):
  - Fewer than 1k parameters.
  - ETTh2 MSE 0.267 / 0.314 / 0.312 / 0.370 vs PatchTST 0.274 / 0.341 / 0.329 / 0.379 and FITS 0.274 / 0.333 / 0.340 / 0.374.
  - "the basis for accurate long-term time series forecasting lies in the inherent periodicity and trend of the data".
  - Seeking SOTA's re-implementation of SparseTSF gives worse ETTh2 numbers (0.295 / 0.340 / 0.360 / 0.383), so the margin over PatchTST is not robust. [verified] — [Seeking SOTA, Table 3](https://arxiv.org/abs/2603.15506)
- Brigato et al. (TMLR 2026), Table 2, eight models HP-searched (input length 96–512), mean over horizons [verified] — [Brigato et al., Table 2](https://arxiv.org/abs/2502.14045):
  - ETTm2: **DLinear best**, 0.151 / 0.261 (PatchTST 0.156, TimeMixer 0.162, iTransformer 0.166, ModernTCN 0.166).
  - ETTh2: TimeMixer 0.374, iTransformer 0.378, TimeXer 0.377, PatchTST 0.379, S-Mamba 0.383 (all within 0.009); DLinear 0.485, xLSTMTime 0.803.

**Saturation**
- Accuracy law: ETTh2 and ETTm2 100 % saturated; yearly ETT improvement fell to 3.51 % (see A1). [verified] — [Accuracy law](https://arxiv.org/abs/2510.02729)
- Ma, Shi, Qiu, Yang et al., "Position: The Inevitable End of One-Architecture-Fits-All-Domains in Time Series Forecasting" (arXiv 2602.01736, preprint 2026-02-01) [verified] — [Ma et al., Abstract and Sec. 4](https://arxiv.org/abs/2602.01736):
  - General-domain architectures' "performance has almost saturated in recent years".
  - Citing the accuracy law: "accuracies for ETT, Electricity and Weather datasets are unlikely to be improved".

**Order / look-back evidence on ETT** (prior lab notes, earlier verified)
- Zeng et al. Table 5, ETTh1, L = 96, time-step shuffle of the raw input: Linear loses 81.06 % on average; swapping the two halves costs only 4.78 %. Informer changes 1.98 % / 0.18 %. [prior notes] — [Zeng et al., Table 5](https://arxiv.org/abs/2205.13504)
- Tan et al. (NeurIPS 2024), ETTh1 H = 96: shuffling the whole input costs 50.3–68.5 %, shuffling only the older half 3.3–12.1 %. [prior notes] — [Tan et al., Table 6](https://arxiv.org/abs/2406.16964)
- PatchTST: going from L = 96 to 336 lowers ETTh2 MSE by about 5–8 %, and L = 720 is often worse than 336. [prior notes] — [PatchTST, Table 9](https://arxiv.org/abs/2211.14730)

### Inferences
- The strong form "naive repeat is as good as deep models on ETT" is **not** supported at look-back 96 with modern models. On ETTh2, Repeat gives 0.432 at H = 96 vs ≈0.27–0.31 for linear and deep models, and 0.588 at H = 720 vs ≈0.39–0.44. HI gives 0.379 at H = 48 and 0.572 at H = 168. The supported statement: "a linear regression over the look-back window with instance normalisation (OLS / AR / RLinear) matches every deep architecture on ETTh2 / ETTm2, and replacing learned temporal feature extractors by frozen random ones does not hurt".
- For the lab's argument, the RLinear frozen-extractor result plus Toner & Darlow's OLS equivalence are the most direct DNN-side analogues of "the Neocortex (temporal body) can be made memoryless or order-blind with no loss". The prediction is a linear function of the window, and the body's temporal processing is not what supplies it.
- Order of raw time steps does matter on ETT (Zeng: −81 % when shuffled), but through the position-specific linear read-out of the window, not through sequential state. This matches the lab's raw-input shuffle (all 7 models lost ≈22 %, no Neocortex-specific effect).

### Gaps
- No published seasonal-naive (repeat yesterday) MSE on standard multivariate ETTh2 / ETTm2 with L = 96 was found.
- Seeking SOTA's AR look-back / lag order and fitting details were not located in the extracted text. Toner & Darlow's look-back for Table 2 was not checked.
- The HI paper's venue (CIKM 2021) is from memory. Its split / horizons follow the Informer protocol (H = 24…720).

## A3. Papers arguing LTSF benchmarks (ETT) are flawed / saturated / do not test sequence modelling

### Takeaway
Since 2024 several critiques argue that ETT-style benchmarks credit sequence-modelling operators for gains that come from other design choices, that the datasets are periodicity-dominated and saturated, and that rankings are unstable under fair tuning:
- Brigato et al., TMLR 2026
- Moretti et al., ICML 2026 position paper
- Saqur, Bergmeir et al., 2026
- Accuracy law, 2025–26
- Ma et al., 2026
- BasicTS+, TKDE 2024
- TFB, PVLDB 2024

I could not confirm a paper titled "Position: what can LTSF benchmarks tell us". The closest verified position papers are listed below.

### Cited Findings
- **Moretti, Marisca, Alippi, Cini, "Position: Current Benchmarking Hinders Real Progress in Deep Learning for Time Series Forecasting" (ICML 2026, PMLR 306; arXiv 2512.22702v2)** [verified] — [Moretti et al., Abstract, Sec. 3.3, Table 3, Sec. 5](https://arxiv.org/abs/2512.22702):
  - "differences–often treated as mere implementation details–can have a greater impact than adopting specific sequence modeling layers".
  - "benchmarks often credit sequence modeling operators for performance gains that actually stem from other design choices".
  - "evaluating the effect of a sequence modeling operator on performance requires keeping all other design dimensions identical".
  - Table 3 (H = 96, same pipeline), Electricity MSE: MLP 0.129, RNN 0.147, TCN 0.130, Transformer 0.129, PatchTST 0.125. Weather: MLP 0.148, RNN 0.149, TCN 0.148, Transformer 0.149. The main experiments are on Electricity / Weather / Traffic / Solar, not ETT.
  - Alternative-views section: benchmarks rely "on a narrow set of often saturated datasets, where models achieve marginal, potentially insignificant performance gains, often stemming from overfitting rather than methodological improvements".
- **Brigato et al. (TMLR 01/2026)** [verified] — [Brigato et al., Abstract and Sec. 4.2](https://arxiv.org/abs/2502.14045):
  - Eight models on 14 datasets, about 5,000 trained networks: "slight changes to experimental setups or current evaluation metrics drastically shift the common belief that newly published results are advancing the state of the art".
  - On ETT in particular: averaging over ETT datasets in iTransformer "increased the percentage of wins of their proposed method from 33.3% to 71.4%".
  - They also quote Shao et al.'s warning about "potential overfitting to commonly used datasets like ETT*, Electricity, Weather, and Exchange".
- **Seeking SOTA (Saqur, Bergmeir et al., arXiv 2603.15506v2)**: the field should "retire or substantially augment current benchmarks" because periodicity-dominant datasets favour "models adept at learning repetitive patterns". Their Table 3 shows AR / Auto-AR equal to or better than all listed deep and foundation models on ETTh2 / ETTm2 (numbers in A2). [verified] — [Seeking SOTA, Abstract, Table 3](https://arxiv.org/abs/2603.15506)
- **Accuracy law (arXiv 2510.02729v2)**: "the proposed accuracy law provides an empirical lens" to "identify saturated tasks". It reports ETT, Electricity, Weather and Exchange "have likely reached their predictability limits", whereas a large share of Traffic variables remain above the bound because "this task is highly spatiotemporal dependent". [verified] — [Accuracy law, Sec. 4.2](https://arxiv.org/abs/2510.02729)
- **BasicTS+ (TKDE 2024)**: the LTSF-Linear conclusion that Transformers are ineffective was drawn on "datasets without clear and stable patterns", i.e. ETT / Exchange-type data with drift, "leading to the biased conclusion". [verified] — [BasicTS+, Sec. V-A](https://arxiv.org/abs/2310.06119)
- **TFB (PVLDB 2024)**: "recent methods not consistently outperform earlier studies, such as Informer, LR, and VAR"; "Drop Last" test trick shown on ETTh2. [verified] — [TFB, Sec. 5.2.2](https://arxiv.org/abs/2403.20150)
- **Closed-loop SSM SNN (Stolt, Karilanova, Özçelikkale, arXiv 2610.28495)**, a contrasting view: ETT-small sets "are widely used benchmarks for long-range dependency (LRD) tasks because they combine long- and short-term periodic patterns with numerous irregular fluctuations". [verified] — [arXiv 2610.28495, Sec. V-B](https://arxiv.org/abs/2610.28495)

### Inferences
- The strongest citable sentences for "ETT does not test sequence modelling" are:
  - Moretti et al.: gains attributed to sequence operators really come from other design choices.
  - RLinear: frozen random temporal extractors do as well as trained ones.
  - Accuracy law: ETTh2 / ETTm2 are 100 % saturated.
  - Seeking SOTA: AR equals the best deep models on ETT.
- None of these tests token-level order or recurrent state across patches directly, so the lab's own memoryless / order-shuffled controls remain the direct evidence. The literature supplies the explanation for why such controls show nothing on ETT.

### Gaps
- No paper found with the exact title "Position: what can LTSF benchmarks tell us" (or similar). This may be a misremembered title. The four position / critique papers above are verified substitutes.
- Moretti et al.'s ETT results (App. Tab. 18) concern exogenous inputs only. I found no ETT sequence-operator comparison in that paper.

## B. SNN forecasting papers that evaluate on ETT: do neuron dynamics / recurrence / positional information help there?

### Takeaway
Only a handful of spiking forecasters report standard ETT results:
- SpikF (ICML 2025), with SpikeRNN / iSpikformer re-implemented on its encoder
- SpikeLite (arXiv 2026)
- SH²RFSSM / SpikHRFSSM (ICML 2026)
- SpikeSTAG (ETTh1 only, short horizons)
- a univariate closed-loop SSM-SNN paper (2026)

The SeqSNN family (SeqSNN, CPG-PE, RPE, TS-LIF) has no ETT experiments. None of the ETT papers ablates neuron time constants, recurrence or memory on ETT. The closest evidence:
1. In SpikF's own ablation, deleting its only token-mixing / order-sensitive module ("Feature Extraction w/o") changes ETTh1 / ETTm1 MSE by ≤ 0.001, while the spike encoder choice changes it by 4–11 %.
2. A recurrent SNN (SpikeRNN), an order-blind attention-over-variates SNN (iSpikformer) and SpikF land within 0.002 MSE of each other on ETTm2.
3. SpikF's number of spiking time steps Ts changes accuracy by only 3.7 % on average.

No paper states outright that ETT gains come from the encoder / read-out rather than spiking temporal dynamics, but SpikF's table shows exactly that.

### Cited Findings
**SpikF (Wu, Huo, Chen, "SpikF: Spiking Fourier Network for Efficient Long-term Prediction", ICML 2025, PMLR 267)**, all [verified] in the PMLR PDF:
- Ablation, Table 4 / App. Table 8 (L = 96, mean over H = 96–720, MSE / MAE):
  - Original: ETTh1 0.440 / 0.428, ETTm1 0.388 / 0.385, Weather 0.245 / 0.265.
  - **Feature Extraction "w/o"** (S-FFT frequency selector removed, no replacement): ETTh1 **0.441 / 0.428**, ETTm1 **0.388 / 0.387**, Weather 0.246 / 0.266.
  - Feature extraction replaced by inverted spiking self-attention (iSSA): 0.452 / 0.440, 0.389 / 0.389.
  - Spike encoder replaced by Delta: 0.468 / 0.450, 0.431 / 0.424. By Conv: 0.467 / 0.446, 0.404 / 0.397.
  - Spike decoder without temporal synchronisation: 0.444 / 0.430, 0.391 / 0.387.
  - The text reports only "SFS shows a 1.6% performance enhancement compared to iSSA" and "SPE achieves 6.6% and 3.2% accuracy improvement over the Delta Encoder and Convolutional Encoder". It does not discuss the near-identical "w/o" row.
  - ETTh2 / ETTm2 were not ablated.
  - Source: [SpikF, Table 4, App. C.2 Table 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wu25m/wu25m.pdf)
- Temporal resolution (number of spiking time steps) Ts ∈ {1, 2, 4, 8, 16} at L = 96, H = 720: "SpikF maintains robust performance across temporal resolution variations, with an average variation of only 3.7%". — [SpikF, Sec. 4, Fig. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wu25m/wu25m.pdf)
- Order: App. A.1 shows that (spiking) self-attention and its inverted form are permutation-equivariant: "In the absence of subsequent position-sensitive operations, the model's prediction output would remain invariant". With a "uniformly shuffled" input, "SpikF achieves a 0.8% improvement in MAE when sequential properties are incorporated, while iTransformer shows no performance improvement". The dataset of Fig. 7 is not stated in the text. — [SpikF, App. A.1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wu25m/wu25m.pdf)
- Look-back 48 → 720 on ETTh2 / ETTm2: "an averaged prediction promotion is 9.0% in terms of MSE and 2.4% in terms of MAE". — [SpikF, Sec. 4, Fig. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wu25m/wu25m.pdf)
- SNN baselines, Table 12. The baselines "are equipped with SPE", i.e. SpikF's own patch encoder. Mean MSE / MAE:
  - ETTh2: SpikF 0.372 / 0.394, SpikeRNN 0.380 / 0.396, iSpikformer 0.392 / 0.407.
  - ETTm2 per-horizon (H = 96 / 192 / 336), SpikF vs SpikeRNN vs iSpikformer: 0.175 / 0.176 / 0.178; 0.242 / 0.243 / 0.243; 0.302 / 0.302 / 0.304.
  - ETTm2 means (from prior notes): 0.281 / 0.320, 0.283 / 0.319, 0.283 / 0.322.
  - Source: [SpikF, App. Table 12](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wu25m/wu25m.pdf)
- Encoder detail from code: 96 → 48 patches of length 2, non-overlapping. [prior notes] — [SpikF code](https://github.com/WWJ-creator/SpikF)

**SpikeLite (Hu, Lv, Li, Zheng, Cao, Zhang; arXiv 2609.35097v1, 2026-09-28)** [verified]
- Architecture: an encoder of parallel LIF branches with learnable decay factors over raw time steps (FSSE, "exploits the low-pass filtering behavior of LIF dynamics"), optional spiking channel attention (SSCA), and "a lightweight prediction head". "When explicit channel interaction is unnecessary, SpikeLite uses the lighter FSSE-only channel-independent path."
- ETT means: ETTh2 0.374 / 0.394, ETTm2 0.278 / 0.319 vs SpikF 0.372 / 0.394, 0.281 / 0.320.
- Ablations only on Traffic and Weather. On Traffic, removing FSSE: 0.479 → 0.489 MSE; removing SSCA: → 0.602. No ETT ablation, no time-constant or memory ablation.
- Source: [SpikeLite, Abstract, Sec. 5, App. D](https://arxiv.org/abs/2609.35097)

**SH²RFSSM / SpikHRFSSM (Agrawal, Nagabhushana, Vikram, Sharma, Borthakur, ICML 2026, PMLR 306)** [verified]
- Replaces SpikF's FFT / iFFT with resonate-and-fire SSM neurons and reuses SpikF's hyperparameters.
- ETTh2 0.368 / 0.393 vs SpikF 0.372 / 0.394; ETTm2 0.274 / 0.316 vs 0.281 / 0.320; "comparable performance to SpikF for ETTh1 and ETTm1".
- On ETTh1 (H = 720), the HRF layer "suppresses temporally isolated spikes …, which likely correspond to noise-like events".
- The paper states SpikF's architecture "proves insufficient for modelling long-range temporal interactions".
- No memoryless / order ablation on ETT.
- Source: [PMLR v306 agrawal26c PDF, Sec. 4.5, Table 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/agrawal26c/agrawal26c.pdf)

**SpikeSTAG (arXiv 2508.02069)** [verified]
- ETTh1 only, input 96, H ∈ {6, 24, 48, 96}, R². SpikeSTAG 0.8350 / 0.7419 / 0.6907 / 0.6309; iSpikformer 0.7526 / 0.6060 / 0.5954 / 0.5798; iTransformer 0.8085 / 0.7357 / 0.6825 / 0.6406.
- Presented as a "generalization study"; no ablation on ETT.
- Source: [SpikeSTAG, Sec. 4.4, Table 3](https://arxiv.org/abs/2508.02069)

**Closed-loop SSM SNN (arXiv 2610.28495)** [verified]
- Univariate ETTh1 / ETTh2 / ETTm1 ("We omit ETTm2"), context P ∈ {48, 96, 720}.
- Compares GELU vs spike activations and closed-loop strategies. "GELU yields uniformly lower errors than Signed-Spk. at F = 24".
- No memory or order ablation.
- Source: [arXiv 2610.28495, Sec. VI](https://arxiv.org/abs/2610.28495)

**SeqSNN family: no ETT**
- SeqSNN (Lv et al., ICML 2024, arXiv 2402.01533): the string "ETT" does not occur in the text. Datasets are Metr-la, Pems-bay, Solar, Electricity. [verified] — [SeqSNN](https://arxiv.org/abs/2402.01533)
  - Its neuron-dynamics ablations are on Metr-la and Solar (H = 24). Ts ∈ {4, 8, 12, 16}: "R2 values remain relatively stable with minimal variation as Ts increases".
  - Decay β ∈ {0.80 … 0.99}: "when the value of β increases, there is a noticeable decrease in R2 performance on both the Metr-la and Solar benchmarks". The next sentence says a higher β "is beneficial for retaining long-term information"; the two sentences pull in opposite directions.
  - The decoder is "Y = Linear(S_hidden)".
- CPG-PE (Lv et al., NeurIPS 2024, arXiv 2405.14362) and RPE (Lv et al., NeurIPS 2025, arXiv 2501.16745): no "ETT" in either text. [verified] — [CPG-PE](https://arxiv.org/abs/2405.14362); [RPE](https://arxiv.org/abs/2501.16745)
  - CPG-PE's positional-encoding ablation is on the SeqSNN datasets. Average R²: Spikformer without PE .719, original relative PE .733, CPG-PE .744; Spike-RNN .768 → .773 with CPG-PE. [prior notes] — [CPG-PE, Table 1](https://arxiv.org/abs/2405.14362)
- TS-LIF (ICLR 2025, arXiv 2503.05108): no ETT dataset (the three "ETT" string hits are section headings, "SETTINGS"). Memory is shown only on a synthetic delayed spiking XOR: delay 10 / 20 / 30 steps, LIF 0.748 / 0.504 / 0.504, TS-LIF 0.994 / 0.977 / 0.791. [verified: no ETT; XOR numbers prior notes] — [TS-LIF](https://arxiv.org/abs/2503.05108)
- SpikingTSF (GitHub benchmark library, 2026) ports SeqSNN-style SNNs to ETTh1 / ETTh2 at input 96. Only configs were read; no results or ablations. [prior notes] — [SpikingTSF](https://github.com/spikora/SpikingTSF)

### Inferences
- SpikF's "Feature Extraction w/o" row is the closest published analogue of the lab's memoryless / order-shuffled Neocortex control. Removing the only module that mixes information across patch tokens leaves ETTh1 and ETTm1 accuracy unchanged to 0.001 MSE. Encoder choice moves it by up to 0.043 (ETTm1, Delta). SpikF's ETT accuracy therefore comes from the patch encoder and the read-out, not from cross-token temporal processing. Caveat: shown on ETTh1 / ETTm1 / Weather, not ETTh2 / ETTm2.
- On ETTm2 three SNNs with very different temporal mechanisms are within 0.002–0.003 MSE per horizon: recurrent state (SpikeRNN), order-blind attention over variates (iSpikformer) and position-sensitive Fourier mixing (SpikF). With a shared encoder, the temporal body does not matter there.
- SpikF's Ts sweep (3.7 %) and SeqSNN's Ts sweep ("minimal variation") both say the number of spiking time steps matters little. The literature has no ETT test of neuron time constants or of recurrent state carried across tokens. The lab's taum / memoryless / order-shuffled runs are therefore new evidence, not a repeat.
- A safe paper sentence: prior SNN forecasters on ETT report gains from the spike encoder (SpikF: 3–7 % over Delta / Conv encoders) while the token-mixing module can be removed with ≤ 0.001 MSE change (SpikF Table 4). Together with DNN results that frozen random temporal extractors match trained ones on ETT (RLinear) and that ETTh2 / ETTm2 are saturated (accuracy law), this explains why our Neocortex shows no order or memory gain there.

### Gaps
- No SNN paper ablates neuron time constant, reset, recurrence or memory on ETTh2 / ETTm2. SpikF ablates only on ETTh1 / ETTm1 / Weather. SpikeLite ablates only on Traffic / Weather. SH²RFSSM has no ETT ablation.
- SpikF's shuffle test (0.8 % MAE) does not name its dataset in the text (Figure 7 only).
- Whether SpikeLite used the FSSE-only path (no channel attention) on ETT is not stated in the paper.
- SH²RFSSM's patch count on ETT is not confirmed (no code found). SpikingTSF results were not read.
- iSpikformer / Spikformer variants with and without positional encoding on ETT: not found in any paper.
