# Literature notes: why ETTh1/ETTm1 (station 1) and ETTh2/ETTm2 (station 2) behave differently

Compiled 2026-12-11. Web research only. Every number below was read from the paper text
(arXiv HTML / ar5iv / PMLR PDF converted to text) in this session unless marked otherwise.
Status tags: **[V]** = opened and read the passage/table; **[P]** = partly (opened, but a caveat applies);
**[N]** = not opened / not verified. "My arithmetic" = percentages I computed from verified table values.
Local text copies of the papers: `scratchpad/lit/<arxiv-id>.txt`.

---------------------------------------------------------------------------------------------------

## 0. Short answer

1. Prior work consistently describes station 2 (ETTh2, ETTm2) as: weaker / less stable periodicity,
   more trend-dominated, less stationary, and with stronger distribution shift than station 1
   (ETTh1, ETTm1). Several independent quantified tables agree (section 1).
2. One paper reports input-order shuffle tests on all four ETT sets (Tan et al., NeurIPS 2024):
   shuffling the input hurts ETTh1 / ETTm1 clearly more than ETTh2 / ETTm2 (1.4 to 4.5 times the
   percentage degradation, in every model row; section 3).
   This matches our own shuffle result. No paper explains it; the periodicity tables in section 1
   are the natural reading (my inference).
3. Prior work does NOT show that a longer look-back helps station 1 more than station 2.
   Published look-back sweeps (PatchTST, CycleNet, SparseTSF, FITS) show similar or larger gains
   on ETTh2 / ETTm2; FITS even says ETTh1 / ETTm1 stop benefiting at very long look-back (section 2).
   So "gain only at look-back 336 and only on ETTh1 / ETTm1" is not an established pattern.
4. Early-epoch best validation / validation-test mismatch on ETT is documented (BasicTS+ on ETTh2,
   ReNF, "Ellipsoidal Time Series Forecasting" on ETTh1, DLinear train-test shift figure) (section 4).
5. SNN forecasting papers: Lv et al. (ICML 2024) and TS-LIF (ICLR 2025) do not use ETT at all;
   SpikF (ICML 2025) uses all four ETT sets at look-back 96 and sweeps look-back only on ETTh2 / ETTm2
   (section 5).

---------------------------------------------------------------------------------------------------

## 1. How the four ETT sets differ

### 1.1 Original description
- **[V] Informer** — Zhou, Zhang, Peng, Zhang, Li, Xiong, Zhang. "Informer: Beyond Efficient Transformer
  for Long Sequence Time-Series Forecasting." AAAI 2021. arXiv 2012.07436, DOI 10.1609/aaai.v35i12.17325.
  Text: "We collected 2-year data from two separated counties in China ... {ETTh1, ETTh2} for 1-hour-level
  and ETTm1 for 15-minute-level. Each data point consists of the target value 'oil temperature' and
  6 power load features. The train/val/test is 12/4/4 months." Nothing else about how the two stations differ.
- **[V] ETDataset README** (github.com/zhouhaoyi/ETDataset): "data of 2 Electricity Transformers at
  2 stations", 2016/07 to 2018/07, "from two regions of a province of China"; says the data combine
  short-term periodic patterns, long-term periodic patterns, long-term trends and "many irregular patterns";
  the autocorrelation figure is shown for ETT-small-h1 only (oil temperature "maintains some short-term
  local continuity", load variables show daily and weekly patterns). No station-1-vs-2 comparison.

### 1.2 Quantified characteristics (table for the four sets)

| Measure (source) | ETTh1 | ETTh2 | ETTm1 | ETTm2 | Reading |
|---|---|---|---|---|---|
| Seasonality strength, STL-based (TSFM-Bench Table 3) | 0.731 | 0.615 | 0.760 | 0.615 | higher = more seasonal |
| Trend strength, STL-based (TSFM-Bench Table 3) | 0.853 | 0.906 | 0.614 | 0.906 | higher = more trend |
| Stationarity value (TSFM-Bench Table 3) | 0.001 | 0.022 | 0.000 | 0.003 | appears to be an ADF p-value (see caveat) |
| Transition (TSFM-Bench Table 3) | 0.020 | 0.042 | 0.027 | 0.038 | |
| **Shifting** (TSFM-Bench Table 3) | 0.061 | 0.404 | 0.063 | 0.406 | "as the value approaches 1, shifting is more severe" (TFB def.) |
| Correlation between channels (TSFM-Bench Table 3) | 0.630 | 0.509 | 0.612 | 0.504 | |
| Non-Gaussianity (TSFM-Bench Table 3) | 0.104 | 0.150 | 0.134 | 0.174 | |
| Trend strength F_T, window-level (ProbTS Table 1, "-L") | 0.7728 | 0.9412 | 0.9462 | 0.9770 | |
| Seasonality strength F_S, window-level (ProbTS Table 1) | 0.4772 | 0.3608 | 0.0105 | 0.0612 | |
| Non-Gaussianity, JS divergence (ProbTS Table 1) | 0.0719 | 0.1422 | 0.0833 | 0.1701 | |
| ADF test statistic (TimeBridge Table 7; same values in CDFM Table 1) | -5.91 | -4.13 | -14.98 | -5.66 | smaller = more stationary |
| ADF test statistic (Non-stationary Transformers Table 1) | - | - | - | -6.225 | only ETTm2 reported |
| ADF test statistic (Koopa Table 5) | - | -4.135 | - | - | only ETTh2 reported |
| Share of channels stationary by ADF (SARAF Table 1) | 100.0 % | 57.1 % | 100.0 % | 85.7 % | |
| SARAF "stationarity score" (SARAF Table 1) | 0.7041 | 0.5731 | 0.6466 | 0.6080 | higher = local mean/variance more stable |
| Mean ADF p-value over chunks of 720 (xPatch Table 5) | 0.131 | 0.370 | - | - | both "non-stationary"; ETTh2 higher |
| Average Wasserstein between patches, time domain (TFPS Table 5) | 9.268 | 13.221 | 9.336 | 13.606 | "a large Wasserstein indicates a more severe drift" |
| Average Wasserstein between patches, frequency domain (TFPS) | 11.561 | 18.970 | 10.660 | 16.574 | |
| Forecastability = 1 - spectral entropy (TimeMixer appendix dataset table) | 0.38 | 0.45 | 0.46 | 0.55 | higher = "better predictability" |
| Dominant period L_p, steps (Cakiroglu et al. Table 1 / A1) | 24 | 960 ("trend scale") | 96 | 96 ("daily, weak power") | |
| Spectral concentration = share of detrended power at the modal period (Cakiroglu et al. Table 1) | 0.136 | 0.082 | 0.160 | 0.089 | |
| "Trend variation" (FAN Table 1) | 3.839 | 0.154 | 0.030 | 0.196 | see caveat |
| "Seasonality variation" (FAN Table 1) | 3.690 | 1.013 | 3.330 | 1.648 | variance of FFT amplitudes across input windows |
| FAN's chosen number of main frequencies K (FAN Table 1) | 4 | 3 | 11 | 5 | |

Sources and caveats for the table:
- **[V] TSFM-Bench** — Li, Qiu, Chen, Wang, Cheng, Shu, et al. "TSFM-Bench: A Comprehensive and Unified
  Benchmark of Foundation Models for Time Series Forecasting." KDD 2025. arXiv 2410.11802,
  DOI 10.1145/3711896.3737442. Table 3 "statistics of evaluation datasets". Same group and same
  characteristic algorithms as TFB (appendix B.2 repeats TFB's algorithms). Caveats: (a) the ETTh2 and
  ETTm2 rows print identical seasonality (0.615) and trend (0.906) — as printed, possibly a copy;
  (b) the "stationarity" algorithm returns "ADF p <= 0.05"; the printed small decimals look like an
  ADF p-value (averaged over channels) — my reading, not stated.
- **[P] TFB** — Qiu, Hu, Zhou, Wu, Du, Zhang, et al. "TFB: Towards Comprehensive and Fair Benchmarking of
  Time Series Forecasting Methods." PVLDB 2024. arXiv 2403.20150. The paper defines trend, seasonality,
  stationarity, shifting, transition, correlation, but does NOT print per-dataset values for ETT; it says
  the values "can be found in our code repository". I did not find a per-dataset values file in the
  GitHub tree (only the extractor script). The TSFM-Bench table above is the printed source.
- **[V] ProbTS** — Zhang, Wen, Zhang, Zheng, Li, Bian. "ProbTS: Benchmarking Point and Distributional
  Forecasting across Diverse Prediction Horizons." NeurIPS 2024 Datasets and Benchmarks. arXiv 2310.07446.
  Table 1. Strengths are computed per time-series segment whose window equals the prediction horizon and
  averaged (STL; non-Gaussianity uses window 336 for long-term sets). Text: "the ETT datasets and the
  Exchange dataset manifest conspicuous trends".
- **[V] TimeBridge** — Liu, Wu, Hu, Li, Dai, Bao, et al. "TimeBridge: Non-Stationarity Matters for
  Long-term Time Series Forecasting." ICML 2025 (venue per OpenAlex). arXiv 2410.04442. Table 7.
  Text: "most datasets exhibit significant non-stationarity, especially the ETT, CSI 500, and S&P 500".
- **[V] CDFM** — Jia, Xie, Sun, Kudrat, Hu. "Lightweight Channel-wise Dynamic Fusion Model:
  Non-stationary Time Series Forecasting via Entropy Analysis." Information Fusion 2026 (per OpenAlex,
  DOI 10.1016/j.inffus.2026.104313). arXiv 2503.02609. Table 1 (same four ADF values). Text: "Exchange
  Rate, ETTh2, and ETTm2 exhibit relatively high non-stationarity, indicating challenges for forecasting."
- **[V] Non-stationary Transformers** — Liu, Wu, Wang, Long. NeurIPS 2022. arXiv 2205.14415,
  DOI 10.52202/068431-0718. Table 1 lists only ETTm2 from the ETT family (-6.225; Exchange -1.889,
  ILI -5.406, Electricity -8.483, Traffic -15.046, Weather -26.661). Note the ETTm2 value differs from
  TimeBridge's -5.66 (different length: the table lists 69,680 observations, i.e. the full file).
- **[V] Koopa** — Liu, Li, Wang, Long. NeurIPS 2023. arXiv 2305.18803. Table 5 header: ETTh2 ADF -4.135.
- **[V] SARAF** — Zhou, Schöner, Wu, Fouché, Wilson, Wang. "Stationarity-Aware Retrieval-Augmented Time
  Series Forecasting." arXiv 2606.04135 (comment: accepted by KDD 2026). Table 1 and appendix text:
  "ETTh2, and to a lesser extent ETTm2, exhibit moderate non-stationarity ... while ETTh1 and ETTm1 also
  appear relatively stationary overall."
- **[V] xPatch** — Stitsyuk, Choi. AAAI 2025. arXiv 2412.17323, DOI 10.1609/aaai.v39i19.34270. Table 5.
- **[V] TFPS** — Sun, Xie, Eldele, Chen, Hu, Wu. "Learning Pattern-Specific Experts for Time Series
  Forecasting Under Patch-level Distribution Shift." NeurIPS 2025 (per OpenAlex, DOI 10.52202/085713-3071).
  arXiv 2410.09836. Dataset table in the appendix. Patch-to-patch drift inside each series, not
  train-vs-test.
- **[V] TimeMixer** — Wang, Wu, Shi, Hu, Luo, Ma, et al. ICLR 2024. arXiv 2405.14616. Appendix dataset
  table ("forecastability is calculated by one minus the entropy of Fourier decomposition ... A larger
  value indicates better predictability"). NOTE the direction: station 2 scores HIGHER (0.45 / 0.55) than
  station 1 (0.38 / 0.46). My reading: a trend-dominated series has a spectrum concentrated at low
  frequency, hence low spectral entropy; this number therefore does not contradict the rows above, but
  it does mean "station 2 is noisier" is NOT supported by this measure.
- **[V] Cakiroglu, Buxton, Dalkilic, Kurban.** "When Does Retrieval Help Time-Series Forecasting?"
  arXiv 2609.20193 (July 2026, preprint; read via ar5iv). Table 1, Table A1. Text: "ETTh2's modal peak near
  960 steps reflects trend rather than seasonality, while ETTm2 has little power at its nominal daily
  period." "ETTm2 and ETTh2 have the lowest concentration and are the only datasets where no copy or
  retrieval mechanism reliably helps."
- **[V] FAN** — Ye, Deng, Zou, Gui. "Frequency Adaptive Normalization For Non-stationary Time Series
  Forecasting." NeurIPS 2024. arXiv 2409.20371. Table 1 and appendix B.2 / B.4. Caveats: FAN uses a 7:2:1
  split for all datasets; "trend variation" = |mean(train) - mean(val+test)| / mean(train) of the FIRST
  channel only, so it can be inflated when the training mean is near zero (ETTh1 3.839 is an outlier).
  Text (B.2): besides low-frequency trend, "the high-frequency parts also exhibit significant variations,
  especially in ETTh1, ETTm1, and Traffic ... in the ETTh2, ExchangeRate, and Weather datasets, which have
  relatively low seasonal variation, our model's improvement ... is relatively smaller."

### 1.3 Qualitative statements
- **[V] BasicTS+** — Shao, Wang, Xu, Wei, Yu, Zhang, et al. "Exploring Progress in Multivariate Time
  Series Forecasting: Comprehensive Benchmarking and Heterogeneity Analysis." IEEE TKDE (arXiv comment).
  arXiv 2310.06119. Three classes: clear and stable patterns (PEMS03 example), significant distribution
  drift (ETTh2 example), unclear patterns (ExchangeRate example). Text: ETT "contains evident cyclic
  patterns, [but] the period is not fixed, and the mean is shifting, indicating distribution drift";
  "the data distributions of the training and testing sets in PEMS03 exhibit a high degree of similarity,
  whereas in the cases of ETTh2 and ExchangeRate, such similarity is not observed." The experiment section
  uses "ETTh2 and ETTm2, which demonstrate significant distribution drift or unclear patterns".
  The paper treats ETT as one family; it does NOT say ETTh1 / ETTm1 are different from ETTh2 / ETTm2.
- **[V] DLinear** — Zeng, Chen, Zhang, Xu. "Are Transformers Effective for Time Series Forecasting?"
  AAAI 2023. arXiv 2205.13504, DOI 10.1609/aaai.v37i9.26317. Appendix: "there are serious distribution
  shifts between training and test sets (as shown in Fig. 5 (a), (b)) on ETTh1 and ETTh2 datasets";
  Figure 5 caption: "A clear distribution shift between training and testing data can be observed in
  ETTh1, ETTh2, and ILI." Both stations are named; no ranking between them.
- **[V] CycleNet** — Lin, Lin, Hu, Wu, Mo, Zhong. "CycleNet: Enhancing Time Series Forecasting through
  Modeling Periodic Patterns." NeurIPS 2024. arXiv 2409.18479. RevIN ablation (Table 10, look-back not
  stated in the caption; values match the look-back-96 table), CycleNet/Linear MSE with vs without RevIN
  at horizon 720: ETTh1 0.462 vs 0.484; ETTh2 0.457 vs 0.773; ETTm1 0.457 vs 0.434; ETTm2 0.394 vs 0.526.
  Text: "On the ETTh2 and Weather datasets, RevIN significantly enhances the performance of CycleNet,
  possibly due to more severe distribution drift issues in these datasets." (My arithmetic: removing the
  per-window normalisation costs +69 % on ETTh2 and +34 % on ETTm2 but +5 % on ETTh1 and -5 % on ETTm1.)
- **[V] PHAT** — Ma, Huang, Ma, Wang, Huang, Zhou, et al. "PHAT: Modeling Period Heterogeneity for
  Multivariate Time Series Forecasting." arXiv 2602.00654 (preprint). Appendix: "in the ETTh1 dataset,
  variate 3 shows only positively correlated periodicity, while variate 4 demonstrates a bilateral
  periodic pattern ..., and variate 5 exhibits no significant periodicity. In contrast, the ETTh2 dataset
  lacks clear periodicity across the entire dataset."
- **[V] S-Mamba** — Wang, Kong, Feng, Wang, Yang, Zhao, et al. "Is Mamba Effective for Time Series
  Forecasting?" Neurocomputing (per OpenAlex, DOI 10.1016/j.neucom.2024.129178). arXiv 2403.11144.
  Treats the ETT and Exchange datasets together as "a few number of variates, predominantly of an
  aperiodic nature". No station-1-vs-2 statement.
- **[V] TFB "drop last"** (TFB, Table 2): on ETTh2 (horizon 336, look-back 512) the PatchTST test error
  goes 0.4203 (batch 1) -> 0.3483 (batch 512) when the last incomplete test batch is discarded, i.e. the
  final part of the ETTh2 test period carries a disproportionate share of the error.
  **[V] SparseTSF** adds: this bug "significantly improved the performance on ETTh1 and ETTh2 datasets
  when the batch size was large, while the impact on other datasets was relatively minor."

---------------------------------------------------------------------------------------------------

## 2. Look-back length effects on ETT

### 2.1 Per-dataset look-back sweeps at horizon 720 (MSE)

| Source (model) | Look-backs | ETTh1 | ETTh2 | ETTm1 | ETTm2 |
|---|---|---|---|---|---|
| PatchTST Table 9 (PatchTST/42) | 96 / 336 / 720 | 0.480 / 0.449 / 0.458 | 0.412 / 0.379 / 0.394 | 0.450 / 0.420 / 0.416 | 0.400 / 0.367 / 0.350 |
| CycleNet Tables 7-8 (CycleNet/Linear) | 96 / 336 / 720 | 0.461 / 0.450 / 0.477 | 0.453 / 0.426 / 0.415 | 0.457 / 0.417 / 0.410 | 0.395 / 0.363 / 0.353 |
| CycleNet Tables 7-8 (CycleNet/MLP) | 96 / 336 / 720 | 0.520 / 0.497 / 0.486 | 0.450 / 0.428 / 0.425 | 0.447 / 0.436 / 0.431 | 0.389 / 0.374 / 0.361 |
| SparseTSF Table 12 | 96 / 192 / 336 / 720 | 0.451 / 0.426 / 0.413 / 0.418 | 0.407 / 0.389 / 0.372 / 0.371 | - | - |
| FITS Tables 4, 12, 14, 15 (F supervision; cutoff 6th harmonic for ETTh, 14th for ETTm) | 90 / 180 / 360 / 720 | 0.4682 / 0.4380 / 0.4247 / 0.4303 | 0.4194 / 0.4036 / 0.3847 / 0.3775 | 0.4912 / 0.4431 / 0.4266 / 0.4153 | 0.4088 / 0.3839 / 0.3658 / 0.3489 |

My arithmetic, change from look-back 96 (or 90) to 336 (or 360) at horizon 720:
- PatchTST/42: ETTh1 -6.5 %, ETTh2 -8.0 %, ETTm1 -6.7 %, ETTm2 -8.3 %.
- CycleNet/Linear: ETTh1 -2.4 %, ETTh2 -6.0 %, ETTm1 -8.8 %, ETTm2 -8.1 %.
- SparseTSF: ETTh1 -8.4 %, ETTh2 -8.6 %.
- FITS: ETTh1 -9.3 %, ETTh2 -8.3 %, ETTm1 -13.2 %, ETTm2 -10.5 %.
From 336 to 720: ETTh1 gets worse in PatchTST (+2.0 %), CycleNet/Linear (+6.0 %), SparseTSF (+1.2 %),
FITS (+1.3 %); ETTh2 gets worse in PatchTST (+4.0 %) but not in the other three; ETTm2 keeps improving
in all three sources that report it (PatchTST -4.6 %).
=> In published sweeps a longer look-back helps station 2 at least as much as station 1.

Sources:
- **[V] PatchTST** — Nie, Nguyen, Sinthong, Kalagnanam. "A Time Series is Worth 64 Words." ICLR 2023.
  arXiv 2211.14730. Appendix Table 9 ("our model gains performance improvement with increasing look-back
  window"). Also: "Transformer-based baselines are easy to overfit when look-back window is long while
  DLinear tend to underfit"; "For very small datasets (ILI, ETTh1, ETTh2), a reduced size of parameters
  is used (H=4, D=16 and F=128) to mitigate the possible overfitting." Main-text look-back figure uses
  Electricity / Traffic / Weather only.
- **[V] CycleNet** (above). Tables 7 (look-back 96, 5 seeds) and 8 (look-back 336 / 720; other models
  re-run "after fixing a longstanding bug (discarding the last batch ...)"). The HTML tables were
  flattened by me; column order checked against the header row.
- **[V] SparseTSF** — Lin, Lin, Wu, Chen, Yang. "SparseTSF: Modeling Long-term Time Series Forecasting
  with 1k Parameters." arXiv 2405.00946 (ICML 2024 from memory; venue not re-checked). Table 12. Text:
  "the performance of the ETTh1 & ETTh2 datasets remains relatively stable across different look-back
  windows, while ... Traffic & Electricity ... varies significantly".
- **[V] FITS** — Xu, Zeng, Xu. "FITS: Modeling Time Series with 10k Parameters." ICLR 2024 (per OpenAlex).
  arXiv 2307.03756. Text: "ETTh1 shows a abnormal behavior since FITS does not benefits form the longer
  look-back window, i.e. 720 ... We also find this phenomenon in the ETTm1 dataset. We attribute this
  phenomenon to the distribution shift that exist in the datasets. The longer look-back window will
  introduce more information from a shifted distribution". (Their grid is 90 / 180 / 360 / 720, not 96 / 336.)

### 2.2 Other look-back evidence
- **[V] DLinear** (above). Look-back sweep text: existing Transformers' "performance deteriorates or
  stays stable when the look-back window size increases", LTSF-Linear improves; "existing solutions tend
  to overfit temporal noises instead of extracting temporal information if given a longer sequence".
  Appendix figure covers ETTh1 / ETTh2 (24 to 720) and ETTm1 / ETTm2 (24 to 288); text names "ETTm1 and
  Traffic" as examples where LTSF-Linear is boosted. **[N]** Per-dataset numbers are only in the figure
  (not read). Also the "Close vs Far" input test: "long-term forecasting depends on whether models can
  capture the trend and periodicity well only."
- **[V] RLinear** — Li, Qi, Li, Xu. "Revisiting Long-term Time Series Forecasting: An Investigation on
  Linear Mapping." arXiv 2305.10721 (v2 lists journal: Academia AI and Applications 2(2), 2026,
  DOI 10.20935/AcadAI8236, retitled "... Affine Mapping"). Theory: a linear map predicts a periodic signal
  exactly once the input covers one period; with channels of different periods the input must cover their
  least common multiple, so "increasing the input horizon can lead to a significant improvement". Text:
  "RLinear-CI and RMLP perform worse on the ETTh1 dataset when the input horizon is longer, which may be
  due to the small volume of this particular dataset." Numbers are in a figure (not read).
- **[V] Cakiroglu et al. 2026** (above), Table A2, mean test MSE of six backbones at window 96 vs 12
  (horizon 96): ETTh1 0.391 -> 0.601; ETTh2 0.309 -> 0.359; ETTm1 0.332 -> 0.834; ETTm2 0.181 -> 0.228.
  (My arithmetic: +54 %, +16 %, +151 %, +26 %.) Horizon 336: ETTh1 0.488 -> 0.681; ETTh2 0.461 -> 0.519;
  ETTm1 0.413 -> 0.912; ETTm2 0.322 -> 0.388. Text: "ETTm1 and ETTm2 share the same S, L, and H, yet SPM
  helps only on ETTm1. The contrast shows that the period must be strong, not merely present."
  This is the one source showing that the content of the window matters much more on station 1 —
  but for SHORT windows (12 vs 96), not 96 vs 336.
- **[V] FAN** (above): look-back sweep only on ETTm2 with DLinear (gain of FAN over earlier
  normalisations grows from 0.49 % at 48 to 4.37 % at 336).
- **[V] iTransformer** — Liu, Hu, Zhang, Wu, Wang, Ma, et al. ICLR 2024. arXiv 2310.06625. Look-back
  figure (48 to 720, prediction 96); datasets are not named in the text and I did not read the figure. **[P]**
- **[V] TimeMixer** (above): no per-dataset look-back ablation on ETT (input length is only a searched
  hyperparameter in the appendix; one input-336 ablation on ETTm1).
- **[V] SegRNN** — Lin, Lin, Wu, Zhao, Mo, Zhang. arXiv 2308.11200 (journal version IEEE IoT-J 2025 per
  OpenAlex). Look-back sweep on ETTm1 only (horizon 192): "forecast error consistently diminishes as the
  look-back length increases".
- **[V] CATS** — Kim, Park, Lee, Kim. "Are Self-Attentions Effective for Time Series Forecasting?"
  NeurIPS 2024. arXiv 2405.16877. Input-length study on ETTm1 only; "to avoid overfitting on small
  datasets, we use patch length 48 on the ETTh1 and ETTh2 datasets".
- **[V] S-Mamba** (above): look-back figure on four datasets (not ETT-specific in the text); conclusion
  that adding a Mamba block (recurrent-like, order-preserving) between encoder and decoder gives gains
  "sometimes" but "encoding temporal sequence information into the model beforehand does not resolve the
  issue" of flat performance with longer look-back.

---------------------------------------------------------------------------------------------------

## 3. When does input order / recurrent memory matter

- **[V] Tan, Merrill, Gupta, Althoff, Hartvigsen.** "Are Language Models Actually Useful for Time Series
  Forecasting?" NeurIPS 2024 (Spotlight). arXiv 2406.16964, DOI 10.52202/079017-1922. Input ablations on
  all four ETT sets: shuffle the whole input ("Sf-all"), shuffle the first half ("Sf-half"), swap the two
  halves ("Ex-half"), "Masking". Values are the percentage degradation of forecasting performance
  (the tables do not restate the metric or look-back; Tables 22-23 do not state the prediction length;
  Table 6 for ETTh1 is prediction length 96; "Masking" is not defined in the text I read). **[P]** for
  those unstated settings; the numbers themselves are verified.

  | Model | Ablation | ETTh1 | ETTh2 | ETTm1 | ETTm2 |
  |---|---|---|---|---|---|
  | Time-LLM | Sf-all | 51.8 % | 27.1 % | 66.6 % | 47.0 % |
  | Time-LLM without LLM | Sf-all | 56.0 % | 31.2 % | 68.7 % | 49.8 % |
  | OneFitsAll | Sf-all | 62.1 % | 33.0 % | 74.4 % | 48.0 % |
  | OneFitsAll without LLM | Sf-all | 58.6 % | 32.7 % | 66.7 % | 48.1 % |
  | CALF | Sf-all | 50.5 % | 11.3 % | 64.3 % | 23.5 % |
  | CALF without LLM | Sf-all | 56.2 % | 23.1 % | 66.7 % | 27.1 % |
  | Time-LLM | Ex-half | 79.6 % | 44.6 % | 107.7 % | 77.7 % |
  | OneFitsAll | Ex-half | 16.6 % | 39.7 % | 123.4 % | 82.9 % |
  | CALF | Ex-half | 5.6 % | 9.1 % | 122.3 % | 47.1 % |
  | Time-LLM | Masking | 32.5 % | 99.5 % | 43.5 % | 202.9 % |
  | OneFitsAll | Masking | 31.3 % | 112.1 % | 41.8 % | 172.9 % |
  | CALF | Masking | 8.5 % | 44.7 % | 13.7 % | 61.7 % |

  Reading: full shuffling costs more on ETTh1 than on ETTh2 and more on ETTm1 than on ETTm2 in all
  12 model rows of the paper's tables (Time-LLM, OneFitsAll, CALF, each with 3 ablated variants; ratio
  about 1.4 to 4.5); masking goes the other way in all 12 rows (station 2 is hurt more).
  The authors do not comment on the station difference (their point is that LLM and non-LLM variants
  degrade alike). This is the only per-dataset order-sensitivity result covering ETTh1 vs ETTh2 that I found.
- **[V] DLinear** (Table 5): shuffle test only on Exchange and ETTh1 (not ETTh2 / ETTm1 / ETTm2).
  Average drop under full shuffle on ETTh1: Linear 81.06 %, FEDformer 73.28 %, Autoformer 56.91 %,
  Informer 1.98 %; half-exchange: 4.78 %, 3.44 %, 0.46 %, 0.18 %. On Exchange: Linear 27.26 %, the three
  Transformers about 0 %. Text: FEDformer / Autoformer extract "certain temporal information when the
  dataset has more clear temporal patterns (e.g., periodicity) than the Exchange Rate".
- **[V] SpikF** (section 5): shuffle test in the appendix — "SpikF achieves a 0.8 % improvement in MAE when
  sequential properties are incorporated, while iTransformer shows no performance improvement"; the
  dataset is only in the figure (not read).
- **[V] S-Mamba**: ablation on Electricity / Traffic / Weather / Solar / ETTh2 replacing the temporal
  encoder (feed-forward vs attention vs bidirectional / unidirectional Mamba): "the Feed-Forward Network
  maintained its dominance in TD [temporal dependency] encoding"; ETTh2 is the only ETT set in it.
- **[V] SegRNN**, **[V] CATS**: no per-dataset order test on ETTh1 vs ETTh2.
- **[V] Cakiroglu et al. 2026**: a parameter-free "period tile" (copy the last full period) changes MSE by
  -8.2 % on ETTh1, -44.3 % on ETTm1, but +4.6 % on ETTh2 and +3.7 % on ETTm2 (window 12; six backbones,
  four horizons, three seeds) — i.e. an explicit memory of past periodic content pays on station 1 only.

---------------------------------------------------------------------------------------------------

## 4. Early-epoch best checkpoints, validation / test mismatch on ETT

- **[V] BasicTS+** (above), Figure 5 text: "on the ETTh2 dataset, the training MAE of FEDformer keeps
  decreasing, while its validation and testing MAEs start to increase already when reaching 2 epochs,
  which indicates that FEDformer suffers from serious over-fitting." General claim: on datasets with
  distribution drift or unclear patterns "advanced models are more likely to capture spurious features
  present only in the training dataset".
- **[V] Wang, Qilin.** "Ellipsoidal Time Series Forecasting." arXiv 2505.17370 (comment: accepted by
  ICML 2026). Table 1 "Recency bias on ETTh1" (MSE in the paper's units; the input / horizon of this
  table is not stated in the passage I read — the paper's main ETT runs use 336-step input and 336-step
  horizon, and the table uses "an earlier Fern variant"),
  epoch 1 vs the later best-test epoch (epoch 6): PatchTST validation 6.49 -> 9.24, test 6.85 -> 6.21;
  TimeMixer validation 6.28 -> 9.51, test 7.38 -> 7.34; Fern validation 8.24 -> 12.10, test 18.88 -> 5.51;
  DLinear validation 7.12 -> 6.22, test 7.79 -> 7.39. Text: "ETT's non-stationarity — likely low-frequency
  trend drift — makes training's tail statistically closer to validation than to test"; "validation errors
  are universally around 45 % higher than at epoch one [at the best-test epoch]"; "naive early-stopping
  effectively compare DLinear against three expressive models locked at epoch 1"; "early validation error
  is often anti-predictive of final test error ... Naive early stopping tends to trap expressive models in
  local minima typical of Epochs 1-2." Remedy used: a 3-epoch grace period before checkpointing.
  This is on ETTh1 — the closest published match I found to "the selected checkpoint is the first epoch".
- **[V] ReNF** — Lu, Meng, Chen. "ReNF: Rethinking the Design of Neural Long-Term Time Series
  Forecasters." arXiv 2509.25914 (preprint). "On many time series datasets, particularly those with
  smaller volumes, the validation and test losses exhibit significantly different and, at times,
  conflicting dynamics during training. This issue invalidates the early stopping criterion"; "on smaller
  or less stable datasets like ETTh2, EMA [exponential moving average of weights] mitigates spurious
  overfitting and stabilizes the learning curves".
- **[V] DLinear**: train-vs-test distribution shift on ETTh1 and ETTh2 (section 1.3).
- **[V] PatchTST**: with channel mixing, test loss overfits "after a few initial epochs" — shown on Weather,
  not ETT; small-model setting for ETTh1 / ETTh2 to limit overfitting.
- **[V] TFB / SparseTSF**: the "drop last" test bug mainly changes ETTh1 / ETTh2 results (section 1.3).
- **[V] Brigato, Morand, Strømmen, Panagiotou, Schmidt, Mougiakakou.** "There are no Champions in
  Supervised Long-Term Time Series Forecasting." TMLR. arXiv 2502.14045. General benchmark-reliability
  paper; I found no ETT-specific statement about early epochs or validation mismatch in it.
- **[P] Dish-TS** — Fan, Wang, Wang, Wang, Zhou, Fu. AAAI 2023. arXiv 2302.14829. Opened; discusses
  look-back vs horizon distribution shift and visualises it on ETTm2; no station comparison found.
- **[N] RevIN** — Kim, Kim, Tae, Park, Choi, Choo. ICLR 2022 (bibliographic data via OpenAlex; OpenReview
  is blocked from this server, paper not opened). **[N] SAN** — Liu, Cheng, Li, Huang, et al. NeurIPS 2023,
  DOI 10.52202/075280-0628 (bibliographic data via OpenAlex only, paper not opened).

---------------------------------------------------------------------------------------------------

## 5. SNN time-series papers

- **[V] Lv, Wang, Han, Zheng, Huang, Li.** "Efficient and Effective Time-Series Forecasting with Spiking
  Neural Networks." ICML 2024. arXiv 2402.01533. Datasets: Metr-la, Pems-bay, Solar, Electricity only;
  horizons 6 / 24 / 48 / 96; input length 12 (traffic sets) and 168 (Solar, Electricity) per its Table 4;
  metrics R^2 and RSE. The string "ETT" does not occur in the paper. iSpikformer (their spiking
  iTransformer) is introduced here. No look-back or input-order study.
- **[V] TS-LIF** — Feng, Feng, Gao, Zhao, Shen. "TS-LIF: A Temporal Segment Spiking Neuron Network for
  Time Series Forecasting." ICLR 2025. arXiv 2503.05108. Same four datasets and horizons as Lv et al.
  (input lengths {12, 168} / 168); "ETT" does not occur. Has a figure on training time steps
  24 / 96 / 168 for Solar and Electricity.
- **[V] SpikF** — Wu, Huo, Chen. "SpikF: Spiking Fourier Network for Efficient Long-term Prediction."
  ICML 2025, PMLR 267:67342-67368 (no arXiv id found). Eight long-term benchmarks including ETTh1,
  ETTh2, ETTm1, ETTm2; look-back fixed at 96 (Solar 128), horizons 96 / 192 / 336 / 720. Look-back sweep
  48 / 96 / 192 / 336 / 720 shown ONLY for ETTh2 and ETTm2 (Figure 5): "loss values generally decrease as
  the input sequence length increases ... from 48 to 720, an averaged prediction promotion is 9.0 % in
  terms of MSE and 2.4 % in terms of MAE". Input-shuffle test in the appendix (0.8 % MAE; dataset not
  named in the text). No discussion of station-1-vs-2 differences.
- **[N]** "Spikformer for time series" as a separate paper: not searched beyond the above (iSpikformer in
  Lv et al. is the time-series Spikformer variant I verified).

---------------------------------------------------------------------------------------------------

## 6. What I could NOT find or verify

- No paper found that directly compares station 1 with station 2 on look-back benefit, or that reports
  ETTh2 / ETTm2 benefiting LESS from a longer look-back than ETTh1 / ETTm1. The published sweeps point
  the other way or show no difference (section 2.1).
- No paper found that studies a recurrent / order-carrying component as a function of look-back length
  per ETT dataset (our 96-vs-336 x station interaction has no published counterpart that I found).
- No paper found stating that validation loss is a worse selector specifically on ETTh2 than on ETTh1, or
  specifically at long look-back. What exists: ETTh2 curve in BasicTS+ (overfit from epoch 2), ETTh1 table
  in Wang 2025 (validation best at epoch 1, test best at epoch 6, look-back 336), general statements in ReNF.
- No per-dataset train / validation / test distribution-distance table for the four ETT sets found
  (TFPS measures patch-to-patch drift within the series; TSFM-Bench "shifting" is a whole-series statistic;
  DLinear shows histograms for ETTh1 / ETTh2 only as a figure).
- No "noise level" measurement that separates the stations. The one spectral-entropy number (TimeMixer
  forecastability) rates station 2 as MORE forecastable, so "station 2 is noisier" is not supported;
  "station 2 is trend-dominated with weak periodic power and stronger level shift" is what is supported.
- TFB per-dataset characteristic values: not printed in the TFB paper; taken from TSFM-Bench Table 3.
- Figures not read (numbers unavailable as text): DLinear look-back figure per dataset, RLinear look-back
  figure, iTransformer look-back figure, SpikF Figures 5 and 7.
- Tan et al.: prediction length of Tables 22-23, the look-back, the metric behind the percentages and the
  definition of "Masking" were not stated in the text I read.
- Not opened: RevIN, SAN (OpenReview blocked / no arXiv copy located). SparseTSF venue not re-checked.

---------------------------------------------------------------------------------------------------

## 7. How this bears on our result (my inference, not a claim of any paper)

- Station 1 has a strong, usable daily period (spectral concentration 0.136 / 0.160; seasonality
  strength 0.73 / 0.76; period tile helps), so the ORDER of the input carries forecast-relevant
  information; shuffling costs about 50-74 % there in Tan et al. Station 2's power is mostly trend-scale / level
  (concentration 0.082 / 0.089; dominant ETTh2 peak near 960 steps; shifting 0.40 vs 0.06; RevIN removal
  costs +69 % / +34 %), so the forecast depends more on the recent level than on within-window order;
  shuffling costs less (11-50 %) and masking costs more. A component whose only contribution is
  carrying token order / past-token content would therefore be expected to matter on station 1 and hardly
  on station 2 — consistent with both of our observations.
- Why only at look-back 336: not explained by prior work. Published models gain about 6-9 % from 96 to 336
  on all four sets. A possible reading (untested): 96 steps are 4 days of hourly data but only 1 day
  (one period) of 15-minute data, while 336 steps are 14 days hourly / 3.5 days at 15 minutes, so only
  the longer window holds several daily periods on ETTm1 and a weekly cycle on ETTh1 for an
  order-carrying summary to align; RLinear's theory (need input >= period, or >= least common multiple of channel periods) is the
  nearest published argument. This is a hypothesis to test, not a citation.
- Checkpoint selection at the first epoch with look-back 336 matches the documented ETTh1 pathology
  (Wang 2025) — a grace period or weight averaging (ReNF) are the published remedies.
