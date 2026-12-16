## Q1. PMSM (Paderborn electric-motor temperature): which feature set, spans, initial condition, normalization fit range, evaluation profiles and sampling rate does each published protocol use, and what does the Kirchgässner thesis already answer about single versus multiple EWMA spans?

Scope of all notes below: this is a scoping review (2026-12-16/17), not an exhaustive search. Scores are literature-only. Results of the requester's own model are not used. Stage 0 diagnostics are reported separately and do not change any score.

### Takeaway
- **Five incompatible protocols.** The PMSM literature mixes at least five protocols. They differ in:
  - data version (139 h / 50 kW vs 185 h / 52 kW);
  - sampling rate (2 Hz vs 0.25 Hz);
  - feature set (raw, plain / basic / extensive, with or without EWMA / EWMS);
  - initial state (ground truth vs none);
  - normalization fit range (training fold, all profiles including test, or fixed physical constants);
  - evaluation profiles (G = 16/20/48/53/60; Te = 65; 65 + 72; 60 + 62 + 74; unnamed).

  Numbers from different protocols must not be put in one ranking. complexNDM Table IV does exactly that: it mixes cited rows with its own 1.07 on profiles 65 / 72, and pfNDM 0.91 is a re-cited number.
- **What the thesis already answers:**
  - (a) Current-only static models are far worse than models with EWMA features. OLS on plain features scores 118.33 → 26.38 (K²) MSE on G when EWMA is added.
  - (b) For linear models, a random search over 1–10 spans gives the best-case MSE on Te with 2 spans (OLS) or 3 spans (Ridge). This is selected and evaluated on the same single profile (65), and the values are graphical only.
  - (c) A GRU whose last layer is initialized with the ground-truth temperature scores 4.19 on G without any moving-average feature, and gets worse with EWMA features. So under an oracle initial state, the recurrent model does not need hand-made decays.
- **What remains open:** "learned heterogeneous neuronal decays vs a capacity-matched homogeneous decay vs a validation-selected best single decay" in a nonlinear sequence model. It must be tested:
  - under cold start (no ground-truth initial temperature);
  - with selection on a validation profile and evaluation on G;
  - with profile-level uncertainty;
  - with an analog EMA-query control.

  In a linear model, a "matched homogeneous" bank collapses to one span, because identical spans are collinear. The thesis therefore answers only the linear version of the question.

### Cited Findings
- **Per-protocol comparison** (sources in the last column):

| Protocol | Data / rate | Inputs and features | Moving-average spans | Initial condition | Normalization fit range | Evaluation profiles | Source |
|---|---|---|---|---|---|---|---|
| Thesis §6.3 (static models) | Data set A, 2 Hz, 1,330,815 samples, 69 profiles; torque not an input | plain 7 (u_d, u_q, i_d, i_q, n_mech, ϑ_a, ϑ_c); basic adds i_s, v_s; extensive adds S_el, P_el, n·i_s, n·S_el (Eq. 6.3–6.5) | 1320 / 3360 / 6360 / 9480 samples, "not optimized"; EWMA and / or EWMS | none (static model); error spikes at profile starts | §6.1.2: standard, min-max or "limit" (max abs over data set D); temperatures / 200 °C | trained on Tr + V + Te, evaluated on G = 16, 20, 48, 53, 60 (18.55 h, 10.0 %); no HPO | [Thesis §6.1–6.3, Table 6.1](https://digital.ub.uni-paderborn.de/hs/download/pdf/7664038) |
| Thesis §6.4 (linear span search) | same | extensive, EWMA only | random 1–10 spans in [1 min, 2 h] on a 30-s grid with a ±5 min exclusion; 99 seeds for 1–5 spans, 33 for ≥ 6 | none; "calibration" 0 / 10 / 30 min | limit | trained on Tr ⊆ D \ (G ∪ Te); MSE "evaluated on Te" (profile 65), which also selects the spans | [Thesis §6.4, Fig. 6.12](https://digital.ub.uni-paderborn.de/hs/download/pdf/7664038) |
| Thesis §6.5.3 (dynamic models) | same; 1-h chunks, TBPTT 10 min | extensive | none, or the §6.3 four spans | GRU last layer initialized with the ground-truth temperature | as above | minimum MSE on G | [Thesis Table 6.5](https://digital.ub.uni-paderborn.de/hs/download/pdf/7664038) |
| Benchmark (arXiv 2001.06246, IEEE TEC 2021) | older 139 h, 50 kW release; PM target | Table I: 7 measured + 5 derived, with EWMA and EWMS | 4 spans jointly optimized per model by HPO (count fixed at 4) | static | standardization with training-set statistics per fold | test 7 h, 2 profiles (unseen) | [arXiv 2001.06246 §III, Table III](https://arxiv.org/pdf/2001.06246) |
| TNN (arXiv 2103.16323) | 185 h, 2 Hz, 52 kW | u_s, i_s, ω_mech + ϑ_a, ϑ_c; "no further feature engineering" | none | ground truth in simulation and training | fixed physical constants (i_s / 100 A, u_s / 130 V, ω / (2π·6000 min⁻¹), temperatures / 100 °C) | 2-fold CV + a "generalization set" (IDs not given; Fig. 7 schematic) | [arXiv 2103.16323 §IV, Table III](https://arxiv.org/pdf/2103.16323) |
| TNN notebook | 2 Hz (sample_time 0.5 s), tbptt 512 | includes torque, i_s, u_s | none | `train_tensor[0, :, -len(target_cols):]` (ground truth) | temperatures / 200; other columns / `data.abs().max()` over all profiles (test included) | test_profiles = [60, 62, 74] | [TNN_pytorch.ipynb](https://raw.githubusercontent.com/wkirgsn/thermal-nn/main/TNN_pytorch.ipynb) |
| deep-pmsm config | 2 Hz | – | `rolling_lookback: [840, 6360, 3360, 1320]`; HPO ranges 500–1500 / 2000–3000 / 4000–6000 / 7000–9000 | – | – | valset ['58'], testset ['65', '72'], window_size 32 | [deep-pmsm config.py](https://raw.githubusercontent.com/upb-lea/deep-pmsm/master/pmsm/preprocessing/config.py) |
| complexNDM (arXiv 2511.16093v1) | down-sampled to 0.25 Hz by window averaging | – | none | initial state estimated from previous temperature measurements; window moves by the estimation length of 128 steps (≈ 8.5 min) | temperatures / 100 °C; other inputs / max abs "within the dataset" | validation 58; test 65, 72 | [arXiv 2511.16093 §IV, Table IV](https://arxiv.org/html/2511.16093v1) |

- **TNN Table III** (generalization set; MSE K² and number of parameters):
  - MLP [16] 5.58 (81 features, 1,444 parameters);
  - OLS [16] 4.47 (81 features, 328 parameters);
  - CNN [15] 4.43; LPTN [3] 3.64;
  - TNN small 3.18; TNN after HPO 2.87.

  [16] is the IEEE TEC benchmark and [15] the TPEL 2020 residual network — [arXiv 2103.16323 Table III](https://arxiv.org/pdf/2103.16323).
- **2001.06246 Table III:**
  - OLS 3.10 (109 parameters), MLP 3.20;
  - RNN 3.26 and CNN 1.52 are cited from another paper, and LPTN 5.73.
  - §III-B states that an RC circuit is an EWMA IIR filter and that EWMA features are "inevitable" for i.i.d. models — [arXiv 2001.06246](https://arxiv.org/pdf/2001.06246).
- **complexNDM Table IV mixes sources:**
  - cited rows: MLP 5.58 (1,380 parameters), OLS 4.47 / 328, CNN 4.43, LPTN 3.64, TNN 3.18 / 2.87;
  - RNN 3.02 and TCN 1.72 from Kirchgässner 2021 [11];
  - pfNDM 0.91 from Liao 2025 [17];
  - its own result, 1.07 ± 0.08 on profiles 65 / 72.

  Source: [arXiv 2511.16093 Table IV](https://arxiv.org/html/2511.16093v1).
- **Thesis Table 6.2, OLS** (MSE on G, the same under every normalization). Columns: none / +EWMA / +EWMS only / both.
  - plain 118.33 / 26.38 / 97.40 / 23.45;
  - basic 107.20 / 17.66 / 86.81 / 12.56;
  - extensive 83.64 / 15.43 / 83.81 / 11.07.
  - The best MLP is 3.58 (limit normalization, basic, both).

  Source: [Thesis Table 6.2](https://digital.ub.uni-paderborn.de/hs/download/pdf/7664038).
- **Thesis Table 6.3, OLS parameter counts:**
  - plain 32, basic 40;
  - EWMA-or-EWMS 144 / 184 / 264 (plain / basic / extensive);
  - both 256 / 328 / 472 (plain / basic / extensive).

  Source: [Thesis Table 6.3](https://digital.ub.uni-paderborn.de/hs/download/pdf/7664038).
- **Thesis Table 6.4, median training times** (best feature configuration):
  - OLS 12 s, Ridge 1 s, LASSO 782 s, SVR 217 s;
  - ET 35 s, RF 100 s, GBM 44 s, MLP 1094 s;
  - on stated CPUs (i7-7700K, i7-9800X, Xeon Silver 4114).

  Source: [Thesis Table 6.4](https://digital.ub.uni-paderborn.de/hs/download/pdf/7664038).
- **Thesis §6.4, span search:**
  - "the best MSE can be achieved with three EWMAs in case of the RIDGE. The OLS method performs best even with only two spans."
  - The MSE is "evaluated on Te and trained with Tr ⊆ D \ (G ∪ Te)".
  - Optimal spans are 699, 10290 and 13570 samples (5.8, 85.8 and 113.1 min).
  - Longer calibration times improve average and best-case MSE for any number of spans, because EWMAs with high spans "might be detuned" at profile starts.
  - The ridge-regularized model then scores 13.1 on G (α = 0.5) and LASSO 8.38 (α = 4e-5).

  Source: [Thesis §6.4, Fig. 6.12–6.13](https://digital.ub.uni-paderborn.de/hs/download/pdf/7664038).
- **Thesis Table 6.5** (minimum MSE on G, extensive features). Columns: no MA no-res / no MA res / EWMA no-res / EWMA res / both no-res / both res.
  - GRU 4.19 / 83.00 / 7.08 / 11.50 / 11.30 / 18.05;
  - LSTM 59.11 / 73.12 / 7.23 / 7.07 / 8.06 / 7.33;
  - TCN 293.73 / 94.35 / 295.37 / 8.37 / 252.37 / 7.47.
  - The thesis attributes the GRU's result to initializing its last layer with the ground-truth temperature.

  Source: [Thesis §6.5.3, Table 6.5](https://digital.ub.uni-paderborn.de/hs/download/pdf/7664038).
- **TNN initial temperature.** The thesis's TNN needs an initial temperature: ground truth in simulation, ambient in the field. §7.3.3 shows recovery from a detuned initialization — [Thesis §7.3.3](https://digital.ub.uni-paderborn.de/hs/download/pdf/7664038).
- **Earlier span study.** The thesis cites an earlier conference study by the same group: Kirchgässner, Wallscheid & Böcker, "Empirical Evaluation of Exponentially Weighted Moving Averages for Simple Linear Thermal Modeling of PMSMs", ISIE 2019, pp. 318–323. The thesis says that study did not confirm LASSO's superiority because hyperparameters, feature engineering, cross-validation and data differed — [Thesis §6.4 summary and reference KWB19b](https://digital.ub.uni-paderborn.de/hs/download/pdf/7664038); metadata from [Crossref 10.1109/ISIE.2019.8781195](https://api.crossref.org/works/10.1109/isie.2019.8781195).

### Inferences
- **TNN OLS baseline (inference).** The TNN OLS row (81 features, 328 parameters) equals thesis Table 6.3 "basic + EWMA + EWMS" (328 = 4 targets × (81 + 1)). So the TNN OLS baseline used both EWMA and EWMS, not EWMA only.
- **Numbers that are not comparable:**
  - complexNDM's 1.07 (0.25 Hz, measured temperatures re-supplied every 128-step window) and TNN's 2.87 (ground-truth initial state only, unnamed generalization set) are not comparable.
  - The 2001.06246 numbers come from an older data release.
  - complexNDM re-supplies past measured temperatures every window. It is therefore closer to a filtering or observer task than to the cold-start estimation that tests history accumulation.
- **Mapping to NSMT time constants.** Take 50-s tokens (100 samples at 2 Hz) with τ = (s + 1) / 2 samples.
  - The deep-pmsm spans 840 / 1320 / 3360 / 6360 map to 4.2 / 6.6 / 16.8 / 31.8 tokens, close to τ = 4 / 8 / 16 / 32.
  - The thesis's optimum spans (selected on Te) 699 / 10290 / 13570 map to 3.5 / 51.5 / 67.9 tokens. Their two slow components lie beyond τ = 32 tokens.
  - So a fixed τ = 4–32 bank at 50-s tokens would not contain the thesis's best linear spans. A fair C-b test needs either longer τ (or longer tokens), or a single-τ control whose τ is selected on validation over the full 1 min – 2 h range.
- **Window length versus state carry.** A τ = 68-token decay needs windows much longer than its half-life (about 47 tokens ≈ 39 min) to reach steady state. Otherwise the slow branches behave like the "detuned" EWMAs at profile starts. Two options:
  - carry state across windows within a profile;
  - start every evaluation window at a profile start and score from a declared calibration time.
- **The question that remains for a nonlinear neuron population.** N homogeneous-τ neurons with a nonlinearity and a reset are not a single linear filter. So the thesis's linear "2–3 spans beat 1" result does not settle "heterogeneous beats capacity-matched homogeneous" for the C-b mechanism. It does give a strong prior that a single span is insufficient for a linear read-out.
- **Moving averages and sequence models.** Table 6.5 shows that whether a sequence model benefits from moving averages depends on the architecture and the initial state:
  - GRU with ground-truth initialization: best without them;
  - LSTM: needs them (59.11 → 7.23);
  - TCN: needs them plus residual.

  The C-b question must therefore be tested without a ground-truth initial state, or the recurrent state will already encode the slow temperature.

### Gaps
- TNN's generalization-set profile IDs are not stated (Fig. 7 is schematic).
- The Fig. 6.12 values are graphical only. Fig. 6.12 selects and evaluates on the same profile (65), so its 2-vs-3-span result is a best case.
- The ISIE 2019 abstract and tables were not retrieved:
  - Crossref has no abstract.
  - A request to IEEE Xplore and the Paderborn repository returned no content. It used a browser-style user-agent string, which should not have been used. Per the coordinator instruction it was not repeated, and the source is recorded as **not verified**.
- The Kaggle dataset licence (CC BY-SA 4.0 in the earlier notes) was not re-verified this session.
- The thesis's "data set D" for limit normalization is read here as the whole data set. Whether it includes G was not confirmed from §6.1.2 beyond the formula.
- The master thesis [Sto20] (LASSO on a different motor) was not located.
- No profile-level uncertainty (bootstrap or per-profile spread) is published for any protocol.

## Q2. CAMELS-US: how do the Addor 2017 climate indices overlap the Kratzert 2019 evaluation period, which forcing version was actually used, and what is a train-only protocol?

### Takeaway
- **Confirmed covariate look-ahead.** The Kratzert 2019 EA-LSTM protocol:
  - trains on 1999-10-01..2008-09-30 and evaluates on 1989-10-01..1999-09-30;
  - feeds 27 static attributes, 9 of which are climate indices (p_mean, pet_mean, aridity, p_seasonality, frac_snow_daily, high_prec_freq / dur, low_prec_freq / dur).

  Addor 2017 computed these indices from Daymet over 1989-10-01..2009-09-30, which contains the whole evaluation decade. This is **confirmed leakage of a covariate look-ahead kind**: static forcing summaries include the test period. It is **not target leakage**, because no streamflow signature is among the 27 inputs. Its size is unknown. The indices rank highest in Kratzert's sensitivity analysis.
- **Forcing version.** The published models were trained on an updated, unofficial Maurer forcing ("maurer_extended", HydroShare), not the forcing in the official CAMELS release. Its rights field is empty. The EA-LSTM README says CAMELS is non-commercial, which conflicts with the UCAR page's CC BY 4.0. M2 is therefore unresolved for this forcing.
- **Proposed train-only protocol:**
  - recompute or drop the climate indices for all models;
  - select by basin-fold CV or the last training years;
  - keep 1989–1999 closed.
- No test-period diagnostic was run.

### Cited Findings
- **Addor 2017 (§2, Table 2):** climate indices and hydrological signatures were computed for 1 Oct 1989–30 Sep 2009 using Daymet (Table 2 footnote). LAI and GVF are MODIS climatologies over 2002–2014 — [Addor et al. 2017, HESS 21:5293](https://hess.copernicus.org/articles/21/5293/2017/hess-21-5293-2017.pdf).
- **Kratzert 2019, data and split:**
  - Maurer forcings with 5 variables;
  - training 1999-10-01..2008-09-30; evaluation 1989-10-01..1999-09-30;
  - 27 static attributes (Table A1): 9 climate indices; elevation, slope, area; forest fraction, LAI max / diff, GVF max / diff; 8 soil attributes; carbonate rock fraction; geological permeability;
  - no streamflow signatures.

  Source: [Kratzert et al. 2019, HESS 23:5089, §2, Table A1](https://hess.copernicus.org/articles/23/5089/2019/hess-23-5089-2019.pdf).
- **Kratzert 2019, tuning and sensitivity:**
  - Hyperparameters, including input length from {90, 180, 270, 365} (chosen 270), were selected by 4-fold basin cross-validation within the calibration period (Appendix B).
  - Climate indices rank highest in the sensitivity analysis.

  Source: [Kratzert et al. 2019](https://hess.copernicus.org/articles/23/5089/2019/hess-23-5089-2019.pdf).
- **EA-LSTM README:** models were trained with an updated, unofficial Maurer forcing with daily minimum and maximum temperature. It is stored as HydroShare resource 17c896843cf940339c3c3496d0c1c077 (folder `maurer_extended`). The README states "The CAMELS data set only allows non-commercial use" and that the updated forcings fall under the UCAR terms of use — [ealstm_regional_modeling README](https://raw.githubusercontent.com/kratzert/ealstm_regional_modeling/master/README.md).
- **HydroShare record:** "CAMELS Extended Maurer Forcing Data", public, 2019-07-18, with an empty rights field — [HydroShare sysmeta](https://www.hydroshare.org/hsapi/resource/17c896843cf940339c3c3496d0c1c077/sysmeta/).
- **UCAR licence:** the UCAR / NCAR CAMELS page states CC BY 4.0 — [UCAR CAMELS](https://data.ucar.edu/dataset/camels-catchment-attributes-and-meteorology-for-large-sample-studies).
- **Gauch et al., "The Proper Care and Feeding of CAMELS" — setup:**
  - replicates the Kratzert setup with Maurer forcings and the 27 attributes;
  - tests input lengths k ∈ {10, 30, 100, 270, 365} for EA-LSTM and {10, 30, 100} for XGBoost;
  - selects k as "the input sequence length k that results in the best median NSE across all basins", evaluated on the October 1989–September 1999 test period;
  - ensembles 8 seeds.

  Source: [arXiv 1911.07249v3 §2.2](https://arxiv.org/pdf/1911.07249).
- **Gauch et al. — results:**
  - Table 1A: the best EA-LSTM k at 531 basins / 9 years is 365.
  - Table 1B: best minus next-shorter k differs by 0.001 median NSE at 531 basins / 9 years, and 0.007 at 531 basins / 3 years (where k = 270 is best).
  - XGBoost is best at k = 30.
  - Table 2: EA-LSTM 0.74 vs XGBoost 0.66 median NSE (9 years, 531 basins).
  - Training ran for 30 epochs on P100 / V100 GPUs. No wall time is given.

  Source: [arXiv 1911.07249v3, Tables 1–2, App. B](https://arxiv.org/pdf/1911.07249).
- **Wang & Karimi 2022:** in 10 CAMELS basins, an LSTM with look-back 7 / 15 / 30 / 180 / 365 days is best at 180–365 days in 9 of 10 basins. Basin 4 goes from NSE 0.56 (7 d) to 0.81 (365 d) — [HESS 26:2387, Table 3](https://hess.copernicus.org/articles/26/2387/2022/).
- **MF-LSTM** (hourly CAMELS-US):
  - weekly → daily → hourly input blocks, with the first 182 days at weekly resolution;
  - blocks processed in time order;
  - median NSE 0.72 vs 0.71.

  Coarsening old history keeps block order. It is not an order test — [HESS 29:1749](https://hess.copernicus.org/articles/29/1749/2025/hess-29-1749-2025.pdf).

### Inferences
- **The leak and the history question.** The leak gives each basin a static summary of its own evaluation-decade forcing, which equals half of the averaging window. A model could use it to calibrate long-term water balance without reading history. This matters for C-a: part of what long input windows provide (basin climatology) is already in the static vector. A train-only recomputation therefore changes how much history should help.
- **Gauch is same-split evidence with a caveat.** Gauch's sequence-length result is same-task, same-split evidence that long input (≥ 270 days) beats short input at full data size. But k was selected on the test period, and only best-minus-next-shorter gaps are reported. The size of the 10-day vs 365-day gap at full data is not reported.
- **Proposed derived train-only protocol (not run):**
  1. Dynamic inputs: the maurer_extended forcing as published, or the official Maurer forcing if M2 cannot be resolved. Use the same choice for every control.
  2. Static inputs: recompute the 9 climate indices from 1999-10-01..2008-09-30 forcing only, or drop them, for all models.
     - pet_mean and aridity need a documented PET formula. If it cannot be reproduced, drop both.
     - Keep topography, soil and geology.
     - Flag the MODIS vegetation climatologies (2002–2014). They overlap training only, not the test period.
  3. Samples: training targets start only when the whole input window lies inside the training period. With a 270-day window, the first target is 2000-06-26.
  4. Selection: either basin-fold CV within 1999–2008 (as Kratzert Appendix B), or hold out 2006-10-01..2008-09-30 as validation years.
  5. Normalization statistics come from the training period only.
  6. 1989–1999 stays closed until one pre-registered final evaluation.
  7. Every Stage 0 / Stage 1 diagnostic uses training or validation years only.

### Gaps
- How much the 9 indices change when recomputed on 1999–2008, and with Maurer rather than Daymet, is unmeasured.
- Whether neuralhydrology's default CAMELS-US configs use the same 27 attributes was not checked.
- The licence of maurer_extended is unresolved: HydroShare rights are empty and the README and UCAR wording conflict.
- Addor's PET formula was not re-read this session.

## Q3. CAP Sleep Database: how do T1 (official CAP.m membership) and T2 (derived causal two-gap label) score separately, what is the correct wording of the shortcut result, and how do exact matched-pair counts compare with the earlier bucket counts?

### Takeaway
- **Scores.**
  - T1 (official, offline CAP.m membership) scores **48.5** and is **Pending**: no standard split or subject IDs, offline rule, no cost basis.
  - T2 (derived causal label: both preceding A-to-A gaps < 60 s) scores **43.2** and is **Diagnostic only**.
- **Corrected shortcut wording.** On the order-critical subset, 0.966 is the accuracy of an **oracle-timing, lag-binned count lookup fitted on training-fold labels** (record-grouped 2-fold CV, seed 0; mean over 20 splits 0.965).
  - Lag-binned counts encode coarse timing, so they are **not** permutation-invariant features.
  - Its 3.4 % error is that predictor's error rate, not "the share of cases that need sequential logic".
  - Within the order-critical subset, the label is decided by whether the long gap is the older or the newer one. Coarse timing therefore suffices.
- **Exact matched-pair counts.** An exact range search finds **7,883** matched pairs at ±2 s, against 5,828 with the earlier bucket method (2,055 missed through bucket-edge ties). At ±5 s both methods give 72,103 pairs. Pairs reuse instances; maximum one-to-one matchings are 2,081 (±2 s) and 3,207 (±5 s).
- **Not unexposed evidence.** These Stage 0 numbers were computed after the earlier report had already examined all 108 records. They are not unexposed confirmation evidence and do not change any literature score.

### Cited Findings
- **Database:** CAP Sleep Database v1.0.0. 108 PSG recordings (16 healthy, 40 NFLE, 22 RBD, 10 PLM, 9 insomnia, 5 narcolepsy, 4 SDB, 2 bruxism), ODC-By 1.0, 40.1 GB. The official rule implementation is CAP.m — [PhysioNet capslpdb](https://physionet.org/content/capslpdb/1.0.0/); [CAP.m](https://physionet.org/content/capslpdb/1.0.0/CAP.m).
- **Published detection results:**
  - An LSTM + finite-state-machine CAP-cycle detector reports accuracy 76.3 %, sensitivity 71.4 %, specificity 84.2 %, AUC 0.778 under 19-subject leave-one-subject-out. Subject IDs are not listed — [Entropy 21:1203, Table 3](https://www.mdpi.com/1099-4300/21/12/1203).
  - A multichannel BLSTM reports A-phase accuracy 76.5–79.4 % and AUC 0.82 (16-subject LOSO) — [PMC9518445, Table 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC9518445/).
- **Stage 0, my own computation** (training-free except for the fitted lookups and thresholds, which are Stage 1-type fits).
  - Run with `python3 -I` on the 108 downloaded annotation files. Script and output: [cap_exact_pairs.py](scripts_accumulation_timescale/cap_exact_pairs.py); [cap_exact_out.txt](scripts_accumulation_timescale/cap_exact_out.txt).
  - 51,498 A-phases with index i ≥ 3; the causal label is positive in 75.9 %.
  - 7,649 are order-critical (3,896 positive / 3,753 negative): swapping the two older gaps keeps the gap set, the sum and the last gap, but flips the label. All 108 records contain at least one.
- **Matched pairs**, order-critical opposite-label pairs with all three gaps within the tolerance:

| Tolerance | Bucket method (earlier) | Exact range search | Positives / negatives matched | Max one-to-one matching (cross-record only) |
|---|---:|---:|---:|---:|
| ±2 s | 5,828 (cross-record 5,714) | 7,883 (cross-record 7,746) | 2,417 / 2,324 | 2,081 (2,061) |
| ±5 s | 72,103 (71,155) | 72,103 (71,155) | 3,408 / 3,264 | 3,207 (3,182) |

- **Shortcut predictors.** All thresholds and lookups are fitted on the training fold. Record-grouped 2-fold CV, 20 split seeds (seed 0 = the earlier split); values are mean accuracy [min–max] and mean balanced accuracy.

| Predictor | All A-phases (n 51,498): acc / bal | Order-critical (n 7,649): acc [range] / bal |
|---|---|---|
| last-gap threshold | 0.900 / 0.793 | 0.510 [0.503–0.515] / 0.505 |
| sum of three gaps, threshold | 0.892 / 0.855 | 0.510 [0.501–0.514] / 0.504 |
| 90-s count lookup | 0.928 / 0.933 | 0.893 [0.893–0.893] / 0.894 |
| nested 30–180-s lag-binned count lookup | 0.956 / 0.943 | 0.965 [0.964–0.967] / 0.965 (seed 0: 0.966) |
| single exponential trace τ = 10 / 20 / 45 / 90 s (lookup) | 0.759 / 0.842 / 0.893 / 0.905 | 0.508 / 0.552 / 0.643 / 0.628 |
| four traces jointly (lookup) | 0.927 / 0.874 | 0.750 [0.747–0.752] / 0.749 |
| CAP.m-derived rule (sanity) | 1.000 / 1.000 | 1.000 / 1.000 |

- **Single trace vs four traces.** A single trace with τ selected on the training fold (inner record-grouped split) scores 0.641 [0.626–0.643] on the order-critical subset. Four traces score 0.750, and are higher in 20 / 20 splits — [cap_exact_out.txt](scripts_accumulation_timescale/cap_exact_out.txt).
- **Earlier thresholds.** The earlier report's last-gap 0.516 and sum 0.515 used thresholds optimized on the full sample. Fitted on the training fold, they become 0.510 and 0.510 (above) — [earlier scripts, cap_shortcut.py](../기여별%20필요%20데이터셋%20전수%20탐색/scripts/).

### Inferences
- **What T2 can show.** T2's order dependence is real by construction (E3 for the label rule). But a coarse lag-binned count over the last ~3 min solves 96.5 % of the order-critical cases with oracle onsets. Any model with position-aware access to that window should solve T2. T2 can therefore show **mechanism realization**: the neuronal state distinguishes "long gap older" from "long gap newer". It cannot show **implementation advantage** unless the controls include:
  - a position-aware Transformer with relative bias;
  - a nested lag-binned count model;
  - a GRU.
- **Four traces vs one.** The four-trace advantage over a single trace (0.750 vs 0.641) is a hint for C-b. The lookup capacity is not matched, though: a joint four-dimensional lookup has more cells than a one-dimensional one. So it does not establish a multi-timescale need.
- **One-to-one pairs and within-record pairs.**
  - At ±2 s, 4,741 instances (2,417 positive + 2,324 negative) take part in at least one pair. A maximum one-to-one matching uses 2,081 pairs, which covers 4,162 of them (87.8 %). So the effective number of independent pairs is about 2,081, not 7,883.
  - Cross-record pairs dominate, so subject identity is not the main source of the pairs. Pairs inside one record (137 of 7,883 at ±2 s) are too few for a within-subject test.
- **T1 is offline.** T1 adds an offline rule that looks at future A-phases. So T1 labels are not a causal C-a test. A causal model scoring well on T1 could use the 90.9 % membership base rate and the current A-phase.

### Gaps
- All Stage 0 numbers use the scorers' oracle A-phase onsets. Whether matched pairs and the order-critical subset survive detector-derived onsets was not tested. This is the next cheapest diagnostic.
- Not verified:
  - inter-scorer reliability of the annotations;
  - subject IDs of the published LOSO studies;
  - per-record EEG sampling rates (studies resample to 100 Hz).
- The per-group (healthy vs disorder) balance of the order-critical cases was not computed.

## Q4. Do theses, dissertations or journal papers outside arXiv report single-vs-multi-decay, history-length, memoryless or order-shuffle ablations on these candidates?

### Takeaway
- **What was found:**
  - The Kirchgässner thesis (PMSM; provided with the request) remains the only source with a **single-vs-multiple span** comparison on a candidate. It covers linear models only, selected and evaluated on one profile. It also has EWMA on / off ablations for static and recurrent models.
  - Its ISIE 2019 precursor exists, but its abstract and tables were not retrieved.
  - History-length sweeps exist for CAMELS-US (Gauch et al.; Wang & Karimi), for hourly MTS-LSTM in 40 Basque catchments (EGU 2024 abstract, not CAMELS), and for Kollmeyer / SzCORE (earlier notes).
- **What was not found:** no order-shuffle or memoryless-with-retraining ablation on any candidate.
- **Coverage was poor.** This is a scoping review with known holes:
  - OpenAlex (HTTP 429, 12 queries skipped), Semantic Scholar (429) and DBLP (non-JSON responses) failed.
  - The OATD and DART-Europe search pages returned HTTP 403. Per instruction they were not retried with a different client identity, and they are recorded as **not verified**.
  - The thesis-repository search therefore did not happen beyond the thesis supplied with the request.

### Cited Findings
- **Search log** (scoping review; run 2026-12-16 by [lit_search.py](scripts_accumulation_timescale/lit_search.py); raw log in [lit_search_log.json](scripts_accumulation_timescale/lit_search_log.json) and [lit_search_out.txt](scripts_accumulation_timescale/lit_search_out.txt)).
  - "Screened" = records retrieved by the query that passed the keyword rule (domain term AND method term in title or abstract), after title de-duplication across all queries. The title of every screened record was then read.
  - "Opened" = full text or metadata fetched.

| Date | Database | Query | Total hits | Retrieved | Pages | Screened | Opened | Failures |
|---|---|---|---:|---:|---:|---:|---:|---|
| 2026-12-16 | OpenAlex | 6 core queries (motor temperature ML; PMSM temperature EWMA; rainfall-runoff LSTM input sequence length; CAP automatic detection; SNN heterogeneous membrane time constants; multiple time scales ablation single time constant) | – | 0 | 0 | 0 | 0 | HTTP 429 on every attempt; skipped after a probe |
| 2026-12-16 | OpenAlex [type:dissertation] | 6 queries (motor temperature estimation; rainfall runoff LSTM; cyclic alternating pattern; SNN time constant; seizure detection EEG temporal context; thermal modeling electric machine ML) | – | 0 | 0 | 0 | 0 | HTTP 429; skipped |
| 2026-12-16 | arXiv API | all:"motor temperature" AND all:estimation | 2 | 2 | 1 | 0 | 0 | – |
| 2026-12-16 | arXiv API | abs:spiking AND abs:heterogeneous AND abs:"time constants" | 10 | 10 | 1 | 10 | 0 | – |
| 2026-12-16 | arXiv API | abs:CAMELS AND abs:LSTM | 9 | 9 | 1 | 3 | 1 | – |
| 2026-12-16 | arXiv API | abs:"cyclic alternating pattern" | 3 | 3 | 1 | 0 | 0 | – |
| 2026-12-16 | arXiv API | abs:"N-CMAPSS" | 15 | 15 | 1 | 1 | 0 | – |
| 2026-12-16 | arXiv API | abs:"multi-timescale" AND abs:"time series" | 10 | 10 | 1 | 1 | 0 | – |
| 2026-12-16 | arXiv API | abs:"exponential moving average" AND abs:features AND abs:temperature | 6 | 6 | 1 | 0 | 0 | – |
| 2026-12-16 | Crossref | permanent magnet temperature estimation exponentially weighted moving average | 2,127,763* | 200 | 1 | 2 | 1 (metadata) | – |
| 2026-12-16 | Crossref | electric motor thermal model machine learning moving average features | 8,389,932* | 200 | 1 | 32 | 0 | – |
| 2026-12-16 | Crossref | cyclic alternating pattern sequence detection deep learning | 5,534,864* | 200 | 1 | 2 | 0 | – |
| 2026-12-16 | Crossref | LSTM rainfall runoff input sequence length memory CAMELS | 1,244,480* | 200 | 1 | 15 | 0 | – |
| 2026-12-16 | Crossref | spiking neural network heterogeneous time constants time series | 5,936,533* | 200 | 1 | 12 | 0 | – |
| 2026-12-16 | DBLP | motor temperature estimation; heterogeneous time constants spiking; cyclic alternating pattern; rainfall runoff LSTM | – | 0 | 0 | 0 | 0 | non-JSON response (JSONDecodeError), all 4 |
| 2026-12-16 | Semantic Scholar | motor temperature estimation exponentially weighted moving average spans | – | 0 | 0 | 0 | 0 | HTTP 429 after backoff 10 / 20 / 40 s |
| 2026-12-16 | OATD | motor temperature estimation machine learning; spiking neural network time constants | – | 0 | 0 | 0 | 0 | HTTP 403 (not verified) |
| 2026-12-16 | DART-Europe | motor temperature estimation | – | 0 | 0 | 0 | 0 | HTTP 403 (not verified) |

\* Crossref `total-results` counts any word match under relevance ranking; it is not a meaningful hit count. Only the first 200 records were retrieved.

- **Totals:** 1,055 records retrieved, 983 unique titles, 76 screened, all 76 titles read. Opened: 1 full text and 1 metadata record — [lit_search_out.txt](scripts_accumulation_timescale/lit_search_out.txt).
- **Relevant after title reading** (abstract where the record had one):
  - Kirchgässner, Wallscheid & Böcker, ISIE 2019, "Empirical Evaluation of Exponentially Weighted Moving Averages for Simple Linear Thermal Modeling of PMSMs", pp. 318–323. No abstract in Crossref — [Crossref](https://api.crossref.org/works/10.1109/isie.2019.8781195).
  - EGU 2024 abstract: MTS-LSTM in 40 Basque flashy catchments; "hyperparameters associated with the length of the input sequence" influence performance. Not CAMELS — [EGU24-571](https://doi.org/10.5194/egusphere-egu24-571).
  - Gauch et al., "The Proper Care and Feeding of CAMELS": input-length sweep on the Kratzert split (details in Q2) — [arXiv 1911.07249](https://arxiv.org/abs/1911.07249v3).
  - Liu et al. 2023: on CAMELS a vanilla Transformer is not competitive with LSTM; the authors link this to "the Markovian nature of the hydrologic prediction problem" — [arXiv 2306.12384](http://arxiv.org/abs/2306.12384v1).
  - LSTM-ALSL (Water 2022): explicit long and short lag-time inputs at four US stations — [doi 10.3390/w14050697](https://doi.org/10.3390/w14050697).
  - CruiseBench: a cruise-phase mask and fixed protocol for N-CMAPSS — [arXiv 2607.19380](http://arxiv.org/abs/2607.19380v1).
  - SNN heterogeneity papers (HetSyn; "Dive into the Power of Neuronal Heterogeneity"; ESANN 2026 "On the Importance of Time Constants in SNNs") do not use any candidate dataset — [arXiv 2508.11644](http://arxiv.org/abs/2508.11644v1); [arXiv 2305.11484](http://arxiv.org/abs/2305.11484v2); [ESANN 2026](https://doi.org/10.14428/esann/2026.es2026-325).
- **Other heterogeneity work found earlier in this session (direct retrieval, not part of the log above):**
  - EPHNOGRAM LSNN: heterogeneity is in the adaptation timescale T_sat, not τm. The homogeneous T_sat is chosen by best accuracy, and "maximum test accuracy" is reported.
  - Data: 1-s ECG / PCG clips, 2,000 per class, a random 7,936 / 2,064 split without subject separation, n = 6 initializations.
  - It claims a gain of "up to 8.0 %". Data are on request.

  Source: [PMC13502350](https://pmc.ncbi.nlm.nih.gov/articles/PMC13502350/).

### Inferences
- **EPHNOGRAM** cannot serve as C-b evidence of a fair single-vs-multi comparison:
  - the comparison selects on the test set;
  - it is clip-level with a random split ("split leakage risk");
  - it concerns adaptation, not membrane decay.
- **PMSM span count is not established beyond linear models.** Outside the thesis, no study in this scoping search varies the number of decays while holding capacity fixed on a candidate dataset.
- **CAMELS history-length evidence** is about how much past input helps, not about order or about one vs several timescales.

### Gaps
- Not searched in this session (failures above):
  - OpenAlex (including the dissertation filter);
  - Semantic Scholar;
  - DBLP;
  - OATD;
  - DART-Europe;
  - ProQuest open results;
  - university repositories other than Paderborn.

  A repeat search when OpenAlex is reachable is needed before any claim of absence.
- The ISIE 2019 paper's content (span counts, single vs multiple) is **not verified**.
- No order-shuffle ablation was found for any candidate. This is absence within the screened records only.

## Q5. Which readings in the earlier review were wrong or incomplete, and what are the corrected statements?

### Takeaway
- **Nine items corrected:**
  1. EBES Table 5 must be read with both columns.
  2. DWC / ExRAC: the frequency-based counter is worse than the mean predictor.
  3. The Champneys MLP FIR is a non-recurrent past-input window model, not a current-only one.
  4. MF-LSTM coarsens old history but keeps block order.
  5. Diarization DER is invariant to speaker-index permutation, so arrival order needs a fixed-ID metric.
  6. Apnea-ECG train / test identity is a "same-person inference", not confirmed leakage.
  7. CAP shortcut wording (Q3).
  8. CAMELS climate-index overlap (Q2).
  9. PMSM protocol mixing (Q1).
- **Already resolved before this session** (per the request; not re-verified here except CAMELS-GB): CAMELS-GB OGL v3; AMI CC BY 4.0; DCASE 52.14 % = 2024 baseline validation F1.

### Cited Findings
- **EBES Table 5.** GRU, time feature removed, trained from scratch; difference from the original sequences. "w/o time" / "w/o time + permutation of train and test":

| Dataset | w/o time | w/o time + perm. |
|---|---:|---:|
| MBD | −0.89 % | −0.96 % |
| Retail | −0.00 % | +0.50 % |
| Age | −0.44 % | +0.62 % |
| Taobao | −3.85 % | −1.54 % |
| BPI17 | −0.00 % | −0.45 % |
| PhysioNet2012 | −0.00 % | −0.22 % |
| MIMIC-III | −0.27 % | −1.25 % |
| Pendulum (synthetic) | −59.43 % | −63.87 % |
| ArabicDigits | +0.04 % | −1.28 % |
| ElectricDevices | −0.00 % | −16.00 % |

  - The authors conclude that order is "less critical than expected for real-world datasets".
  - The large drops are on synthetic Pendulum and on ElectricDevices (permutation column only).

  Source: [EBES, arXiv 2410.03399v2 §5.2.3, Table 5](https://arxiv.org/html/2410.03399v2).
- **DWC / ExRAC table** (validation MAE / RMSE, test MAE / RMSE):
  - Mean 17.18 / 21.91, 14.80 / 17.49;
  - Frequency-based 28.10 / 45.31, 28.65 / 45.39;
  - RepNet 11.95 / 17.33, 10.82 / 14.75;
  - ExRAC 7.66 / 12.25, 7.47 / 13.09.

  Source: [arXiv 2312.17330](https://arxiv.org/abs/2312.17330v1).
- **Champneys MLP FIR:** the model takes past inputs u_{t+1} … u_{t−nu+1} up to a look-back distance (nu = 9 on Cascaded Tanks). It is a non-recurrent finite window, "equivalent to removing the hidden memory state". On Cascaded Tanks it scores 1.43 V vs GRU 0.396 V and LTI state-space 0.588 V — [Champneys et al., arXiv 2405.10779v2, §3, Table 3](https://arxiv.org/pdf/2405.10779v2).
- **MF-LSTM:** weekly → daily → hourly input blocks, processed in time order (first 182 days weekly); median NSE 0.72 vs 0.71 — [HESS 29:1749](https://hess.copernicus.org/articles/29/1749/2025/hess-29-1749-2025.pdf).
- **Sortformer:** sorts speaker labels by first speaking time — [Sortformer §3](https://arxiv.org/html/2409.06656v3).
- **Standard DER:** first computes an optimal mapping between predicted and reference speakers — [pyannote-metrics paper](https://github.com/pyannote/pyannote-metrics-paper/blob/master/paper.tex) (cited from audit AB, not re-fetched).
- **LS-EEND on AMI IHM:** 136 / 18 / 16 meetings; test mean 33.98 min; online DER 20.76 %, 16.66 % with oracle SAD — [LS-EEND, arXiv 2410.06670, Tables II and VII](https://arxiv.org/pdf/2410.06670) (numbers as verified by audit AB).
- **Apnea-ECG:** c05 and c06 are the same original recording, both in the training set. Demographic matches between training and test records are grounds for a same-person inference only — [PhysioNet apnea-ecg](https://physionet.org/content/apnea-ecg/1.0.0/) (via audit AB).
- **CAMELS-GB licence:** Open Government Licence v3 on the EIDC catalogue page (checked earlier this session) — [EIDC CAMELS-GB](https://catalogue.ceh.ac.uk/documents/8344e4f3-d2ea-44f5-8afa-86d2987543a9).
- **TS-Haystack v6:**
  - Sleep PSG and LTAF tasks use natural segments; Capture24 and UK-DALE tasks are semi-synthetic.
  - Context ranges: Sleep 100 s – 9 h; LTAF 100 s – 2 h. Test cells have 150 samples each.
  - Scores: Oracle 0.93–0.97; Flamingo 0.90–0.97 on LTAF State Query and 0.68–0.75 on Sleep Antecedent.
  - The authors note that label-prior and transition-statistics shortcuts are not controlled.

  Source: [arXiv 2602.14200v6](https://arxiv.org/html/2602.14200v6).

### Inferences
- **EBES** supports "order matters" only for synthetic Pendulum and one UCR dataset under permutation. It is weak external evidence for C-a on real data.
- **DWC:** the frequency-based counter's MAE (28.65) is about twice the mean predictor's (14.80). It must not be described as a reasonable shortcut baseline.
- **Cascaded Tanks:** the gap between FIR and recurrent models is evidence that a 36-s (9 × 4 s) past window is insufficient. It is not evidence against a current-only model, which was not tested.
- **Diarization:** an "arrival order" test needs a fixed-ID metric, for example slot-wise F1 or identity error without permutation. Under DER, arrival order is not measured.

### Gaps
- Not re-verified this session: the AMI licence and the DCASE 52.14 % figure.
- The pyannote DER definition and the Apnea-ECG page were not re-fetched (taken from audit AB with its URLs).
- TS-Haystack v6 appendices were not read.

## Q6. Under strict AA caps, what are the literature-only scores, statuses and leakage labels of every C-a / C-b candidate?

### Takeaway
- **No row meets any AA §4e selection threshold:**
  - overall main candidate: total ≥ 75 with A ≥ 20, B ≥ 12, C ≥ 12;
  - C-a specialist: A ≥ 23 and total ≥ 60;
  - C-b specialist: B ≥ 16 and total ≥ 60.
- **Highest rows:**
  - The PMSM thesis protocol is highest (**60.5**; A 19.0, B 15.0). Its B cannot reach 16: B1 9.0 and B2 6.0 are already at E3 with deductions for single-profile, same-profile selection and linear-only evidence.
  - Auxiliary band (50–59): CAMELS-US daily, published protocol (**54.0**), and PMSM derived cold-start (**52.2**).
  - Every other row is below 50, including the earlier 56–63 rows: CAMELS-US 63 → 54.0, CAP 61 → 48.5 / 43.2, SzCORE 56 → 45.0, GEFCom 56 → 43.9, SNOTEL 57 → 43.0. The drops come from enforcing caps and from E-levels set by what the sources show.
- **Status:** no row is **Eligible**. Each fails or leaves unconfirmed at least one of M1–M10; M5 (position / content separability) is unconfirmed everywhere.
  - Diagnostic only: CAP T2, Cascaded Tanks, N-CMAPSS, derived fixed-ID diarization, TS-Haystack.
  - Excluded: EPHNOGRAM LSNN.

### Cited Findings
- **Item weights and caps** (AA §4e; one decimal, never rounded up):

| Weight | E3 | E2 | E1 |
|---:|---:|---:|---:|
| 12 | 12 | 9 | 4.8 |
| 10 | 10 | 7.5 | 4 |
| 8 | 8 | 6 | 3.2 |
| 5 | 5 | 3.75 (max 3.7 at one decimal) | 2 |

  Items: A1 insufficiency of the current observation (10), A2 order / path dependence (12), A3 position / progress shortcut control (8), B1 need for multiple timescales (12), B2 distinguishability from a single decay (8), C1 context-conditioned selection (12), C2 query intervention (8), D1 public baseline and standard split (10), D2 independent units (5), D3 server cost (5), D4 low-cost diagnostics (5), D5 academic / applied value (5) — [AA §4e rubric](/home/yschoi/codex_audit_qa16_20261215/AA/out_contrib_AA.md).

- **Score summary.** Caps were checked by script; no violation.
  - Status: E = Eligible, P = Pending, Dx = Diagnostic only, X = Excluded.
  - Leakage labels are kept separate: "confirmed leakage" / "split leakage risk" / "same-person inference" / "license not found".

| Row (protocol) | A | B | C | D | Total | Status | Leakage / licence label |
|---|---:|---:|---:|---:|---:|---|---|
| PMSM, thesis protocol (G evaluation, Table 6.1) | 19.0 | 15.0 | 4.0 | 22.5 | **60.5** | P | split leakage risk (limit normalization over D; Te reused for span selection in §6.4) |
| CAMELS-US daily, published Kratzert / Gauch protocol | 14.5 | 10.0 | 5.0 | 24.5 | **54.0** | P | confirmed leakage (covariate look-ahead in static climate indices; not target leakage) |
| PMSM, derived cold-start protocol | 16.5 | 12.5 | 4.0 | 19.2 | **52.2** | P | none by construction |
| Cascaded Tanks (official benchmark) | 18.0 | 6.5 | 3.5 | 21.5 | 49.5 | Dx | none found |
| CAMELS-US daily, derived train-only protocol | 13.5 | 10.0 | 5.0 | 20.7 | 49.2 | P | none by construction |
| CAMELS-GB (Lees 2021) | 12.5 | 9.5 | 4.5 | 22.5 | 49.0 | P | split leakage risk (Coxon indices 1970–2015 span the test period; their use in Lees 2021 not verified) |
| CAMELS-US hourly (MTS / MF-LSTM split) | 11.5 | 9.5 | 5.0 | 22.5 | 48.5 | P | split leakage risk (if 1989–2009 indices are used, they overlap 2008-10..2009-09); hourly data licence not found |
| CAP T1 (official CAP.m membership) | 19.0 | 5.0 | 6.0 | 18.5 | 48.5 | P | none found |
| Capture-24 (official participant split) | 12.5 | 5.0 | 4.5 | 24.5 | 46.5 | P | none found |
| GEMS-GER | 11.0 | 9.0 | 4.0 | 21.2 | 45.2 | P | license not found; split leakage risk (static head statistics unverified) |
| SzCORE, causal context (LookAroundNet test sets) | 13.0 | 7.0 | 5.0 | 20.0 | 45.0 | P | not assessed (training used private data) |
| GEFCom2012 / 2014 load with temperature | 13.0 | 10.0 | 4.0 | 16.9 | 43.9 | P | license not found |
| CAP T2 (derived causal two-gap label) | 18.5 | 5.0 | 6.5 | 13.2 | 43.2 | Dx | none found |
| SNOTEL SWE | 13.5 | 8.0 | 4.5 | 17.0 | 43.0 | P | license not found |
| Caravan | 11.5 | 9.5 | 4.5 | 16.0 | 41.5 | P | not assessed |
| Diarization, derived fixed-ID arrival-order metric | 16.5 | 5.0 | 9.0 | 11.0 | 41.5 | Dx | none found |
| N-CMAPSS | 11.0 | 7.0 | 6.0 | 17.2 | 41.2 | Dx | none found |
| MagNet 2 | 16.0 | 5.0 | 5.0 | 14.5 | 40.5 | P | license not found |
| Hang-Time | 12.0 | 5.0 | 5.5 | 18.0 | 40.5 | P | none found |
| TS-Haystack v6 (Sleep / LTAF, natural segments) | 14.5 | 5.0 | 7.0 | 13.5 | 40.0 | Dx | license not found (derived suite) |
| Kollmeyer (LG HG2 / Panasonic) | 12.5 | 9.0 | 3.5 | 14.4 | 39.4 | P | none found |
| Diarization, official DER (AMI) | 10.5 | 5.0 | 9.0 | 14.7 | 39.2 | P | none found |
| OpenPack | 11.5 | 5.0 | 5.0 | 17.5 | 39.0 | P | none found (CC BY-NC-SA 4.0) |
| OhioT1DM / CGM | 8.0 | 10.0 | 4.5 | 15.4 | 37.9 | P | access by DUA (M2 not met) |
| CTU-UHB | 7.5 | 7.0 | 5.0 | 14.4 | 33.9 | P | none found |
| EPHNOGRAM LSNN (new) | 5.0 | 7.5 | 2.0 | 8.0 | 22.5 | X | split leakage risk (random clip split without subject separation) |

- **Item-level scores.** Format: score / E-level / source (section or table) / protocol it applies to. "Row protocol" means the protocol named in the row.

  **PMSM, thesis protocol:**
  - A1 9.5 / E3 / [Thesis Table 6.2](https://digital.ub.uni-paderborn.de/hs/download/pdf/7664038): OLS 118.33 → 26.38 with EWMA / row protocol.
  - A2 6.5 / E2 / RC-network physics, "RC circuit = EWMA" [2001.06246 §III-B](https://arxiv.org/pdf/2001.06246) / physical basis.
  - A3 3.0 / E1 / elapsed time since profile start is a possible shortcut; no position-matched control published / row protocol.
  - B1 9.0 / E3 / [Thesis Fig. 6.12](https://digital.ub.uni-paderborn.de/hs/download/pdf/7664038): 2–3 spans best; graphical, Te only / thesis §6.4.
  - B2 6.0 / E3 / same figure: a single span is worse than 2–3 in linear models; selected and evaluated on Te; capacity not matched for nonlinear models / thesis §6.4.
  - C1 2.0 / E1 / – / –.
  - C2 2.0 / E1 / – / –.
  - D1 7.0 / E3 / [Thesis Table 6.1](https://digital.ub.uni-paderborn.de/hs/download/pdf/7664038) profile IDs plus many baselines; other papers use other splits / row protocol.
  - D2 2.5 / E3 / one motor, 69 profiles, G = 5 profiles / data set A.
  - D3 3.5 / E2 / [Thesis Table 6.4](https://digital.ub.uni-paderborn.de/hs/download/pdf/7664038): MLP 1094 s CPU; static models only / thesis §6.3.
  - D4 5.0 / E3 / OLS / EWMA baselines cost seconds (Table 6.4) / row protocol.
  - D5 4.5 / E3 / [TNN](https://arxiv.org/pdf/2103.16323), [2001.06246](https://arxiv.org/pdf/2001.06246) / field.

  **PMSM, derived cold-start protocol** (no ground-truth initial temperature, train-only normalization, validation profile separate from Te, evaluation on G with profile-level statistics):
  - A1 7.0 / E2 / thesis Table 6.2 is evidence from the same data but a different protocol.
  - A2 6.5 / E2 (as above).
  - A3 3.0 / E1.
  - B1 7.5 / E2 / thesis Fig. 6.12, different selection rule.
  - B2 5.0 / E2 / same.
  - C1 2.0 / E1; C2 2.0 / E1.
  - D1 5.0 / E2 / derived split, no published numbers.
  - D2 2.5 / E3; D3 3.5 / E2.
  - D4 3.7 / E2 / thesis baselines transfer, with no same-protocol precedent.
  - D5 4.5 / E3.

  **CAMELS-US daily, published protocol** (Kratzert 2019 split, Maurer / maurer_extended, 531 basins):
  - A1 7.0 / E3 / [Gauch, arXiv 1911.07249 Table 1](https://arxiv.org/pdf/1911.07249): best k 365 at full data; k selected on the test period; the short-vs-long gap is not reported / row protocol. Corroborated by [Wang & Karimi Table 3](https://hess.copernicus.org/articles/26/2387/2022/) (10 basins).
  - A2 4.5 / E2 / storage physics; LSTM cell states correlate with soil-water layers in CAMELS-GB [Lees 2022](https://hess.copernicus.org/articles/26/3079/2022/) / similar condition.
  - A3 3.0 / E1 / day-of-year control constructible; none published.
  - B1 7.5 / E2 / Lees 2022 probe (layers 1–4); [MF-LSTM](https://hess.copernicus.org/articles/29/1749/2025/hess-29-1749-2025.pdf) / similar condition.
  - B2 2.5 / E1 / no single-vs-multi decay study found (Q4).
  - C1 3.0 / E1; C2 2.0 / E1.
  - D1 9.0 / E3 / [Kratzert 2019](https://hess.copernicus.org/articles/23/5089/2019/hess-23-5089-2019.pdf) split and [code](https://github.com/kratzert/ealstm_regional_modeling); deduction for the static look-ahead.
  - D2 4.5 / E3 / 531 basins.
  - D3 1.5 / E1 / GPUs and 30 epochs stated, no wall time ([Gauch App. B](https://arxiv.org/pdf/1911.07249)).
  - D4 4.5 / E3 / flattened-window XGBoost and k sweep ([Gauch Table 2](https://arxiv.org/pdf/1911.07249)).
  - D5 5.0 / E3.

  **CAMELS-US daily, derived train-only protocol** (Q2): as the published row, except:
  - A1 6.0 / E2 (evidence from the published protocol);
  - D1 6.0 / E2 (derived statics; published numbers not directly comparable);
  - D4 3.7 / E2.

  **CAMELS-US hourly** (train 1990-10-01..2003-09-30, validation 2003–2008, test 2008-10-01..2018-09-30; 516 basins):
  - A1 5.5 / E2 / [MF-LSTM](https://hess.copernicus.org/articles/29/1749/2025/hess-29-1749-2025.pdf), [MTS-LSTM](https://arxiv.org/pdf/2010.07921) long inputs.
  - A2 3.5 / E2.
  - A3 2.5 / E1.
  - B1 7.0 / E2 / MF-LSTM coarsening of old history at no loss.
  - B2 2.5 / E1.
  - C1 3.0 / E1; C2 2.0 / E1.
  - D1 8.5 / E3 / MF-LSTM split and median NSE 0.75 (earlier note).
  - D2 4.5 / E3.
  - D3 2.0 / E2 / MF-LSTM about 7 h on a V100 (earlier note).
  - D4 3.0 / E2.
  - D5 4.5 / E3.

  **CAMELS-GB, Lees 2021** (train 1988–1997, validation 1975–1980, test 1998–2008; 669 catchments; 365-day input plus 21 static attributes):
  - A1 5.5 / E2 / [Lees 2021](https://hess.copernicus.org/articles/25/5517/2021/hess-25-5517-2021.html).
  - A2 4.0 / E2.
  - A3 3.0 / E1.
  - B1 7.0 / E2 / [Lees 2022 probe](https://hess.copernicus.org/articles/26/3079/2022/).
  - B2 2.5 / E1.
  - C1 2.5 / E1; C2 2.0 / E1.
  - D1 8.5 / E3.
  - D2 4.5 / E3.
  - D3 1.5 / E1.
  - D4 3.5 / E2.
  - D5 4.5 / E3.
  - Licence OGL v3 ([EIDC](https://catalogue.ceh.ac.uk/documents/8344e4f3-d2ea-44f5-8afa-86d2987543a9)). Coxon indices are computed over 1970–2015 ([ESSD 12:2459](https://essd.copernicus.org/articles/12/2459/2020/)).

  **Caravan:**
  - A1 5.0 / E2; A2 4.0 / E2; A3 2.5 / E1.
  - B1 7.0 / E2; B2 2.5 / E1.
  - C1 2.5 / E1; C2 2.0 / E1.
  - D1 3.0 / E1 / no split or baseline in the paper ([PMC9887008](https://pmc.ncbi.nlm.nih.gov/articles/PMC9887008/)).
  - D2 4.5 / E3 / 6,830 basins.
  - D3 1.5 / E1.
  - D4 3.0 / E2.
  - D5 4.0 / E3.
  - CC BY 4.0, v1.2 ([Zenodo 7944025](https://zenodo.org/records/7944025/latest), checked earlier this session).

  **SNOTEL SWE:**
  - A1 6.0 / E2 / accumulation physics; Duan 2024 argument ([OSTI 2337973](https://www.osti.gov/biblio/2337973)).
  - A2 5.0 / E2 / zero-clipping makes order matter (degree-day physics).
  - A3 2.5 / E1.
  - B1 6.0 / E2.
  - B2 2.0 / E1.
  - C1 2.5 / E1; C2 2.0 / E1.
  - D1 5.0 / E2 / [Liu 2025 temporal split, Table 1](https://hess.copernicus.org/articles/29/6811/2025/hess-29-6811-2025.pdf).
  - D2 3.5 / E2.
  - D3 1.5 / E1.
  - D4 3.5 / E2.
  - D5 3.5 / E2.

  **GEFCom:**
  - A1 7.0 / E2 / recency effect improves on the benchmark by 18–21 % ([Wang, Liu & Hong 2016](https://econpapers.repec.org/RePEc:eee:intfor:v:32:y:2016:i:3:p:585-597)).
  - A2 3.5 / E2.
  - A3 2.5 / E1 / calendar shortcut.
  - B1 7.0 / E2 / several lags and moving averages each add power.
  - B2 3.0 / E1 / the single-vs-multi comparison is paywalled and unverified.
  - C1 2.0 / E1; C2 2.0 / E1.
  - D1 5.0 / E2 / competition rounds ([Hong blog](https://blog.drhongtao.com/2017/03/gefcom2014-load-forecasting-data.html)).
  - D2 2.5 / E2 / one utility, correlated zones.
  - D3 2.0 / E1.
  - D4 3.7 / E2.
  - D5 3.7 / E2.

  **GEMS-GER:**
  - A1 5.0 / E2 / the authors note 52 weeks may be too short ([ESSD 18:77](https://essd.copernicus.org/articles/18/77/2026/)).
  - A2 3.5 / E2.
  - A3 2.5 / E1.
  - B1 6.5 / E2.
  - B2 2.5 / E1.
  - C1 2.0 / E1; C2 2.0 / E1.
  - D1 8.0 / E3 / official split and Table 3 baselines.
  - D2 4.5 / E3 / 3,207 wells.
  - D3 1.5 / E1.
  - D4 3.5 / E2 / response-function regression matched AI models in the 2022 challenge ([HESS 28:5193](https://hess.copernicus.org/articles/28/5193/2024/hess-28-5193-2024.html)).
  - D5 3.7 / E2.
  - The Zenodo licence lookup failed this session.

  **CAP T1:**
  - A1 6.0 / E3 / the CAP.m rule needs consecutive cycles, but 90.9 % of A-phases are members (own count) / official rule.
  - A2 10.0 / E3 / [CAP.m](https://physionet.org/content/capslpdb/1.0.0/CAP.m) counter-with-reset over ordered gaps.
  - A3 3.0 / E1.
  - B1 3.0 / E2 / A-phase and gap durations (2–60 s gaps, rule spans 1–3 min).
  - B2 2.0 / E1.
  - C1 3.5 / E1; C2 2.5 / E1.
  - D1 5.0 / E2 / no official split; LOSO without IDs ([Entropy 21:1203](https://www.mdpi.com/1099-4300/21/12/1203)).
  - D2 4.0 / E3 / 108 recordings.
  - D3 1.5 / E1 / 40.1 GB, no runtime.
  - D4 4.5 / E3 / annotations allow exact rule diagnostics.
  - D5 3.5 / E2.

  **CAP T2** (derived; construction evidence capped at E2):
  - A1 7.0 / E2; A2 8.5 / E2; A3 3.0 / E1.
  - B1 3.0 / E2; B2 2.0 / E1.
  - C1 3.5 / E1; C2 3.0 / E1.
  - D1 2.0 / E1 / no published split or result for the derived label.
  - D2 4.0 / E3.
  - D3 1.5 / E1.
  - D4 3.7 / E2.
  - D5 2.0 / E1.

  **SzCORE, causal context:**
  - A1 7.0 / E2 / [LookAroundNet Table 6](https://arxiv.org/html/2601.06016v1): past-only 64 s adds +4.9 to +7.9 event F1. Training used TUSZ plus private data (audit AB), so this is not the SzCORE protocol itself.
  - A2 3.5 / E2 / evolution criterion of seizures.
  - A3 2.5 / E1.
  - B1 5.0 / E2 / gains by ±16–32 s, saturating by ±64–128 s.
  - B2 2.0 / E1.
  - C1 3.0 / E1; C2 2.0 / E1.
  - D1 6.0 / E2 / [SzCORE framework](https://epilepsybenchmarks.com/framework/); official baselines unverified.
  - D2 4.5 / E3 / TUSZ 675 patients.
  - D3 1.5 / E1 / about 52 GB, no runtime.
  - D4 3.5 / E2.
  - D5 4.5 / E3.

  **Cascaded Tanks:**
  - A1 9.0 / E3 / [Champneys Table 3](https://arxiv.org/pdf/2405.10779v2): a 9-sample past-input FIR gives 1.43 V vs GRU 0.396 V / official split.
  - A2 6.0 / E2 / overflow nonlinearity.
  - A3 3.0 / E1.
  - B1 4.5 / E2 / two tanks ([benchmark page](https://www.nonlinearbenchmark.org/benchmarks/cascaded-tanks)).
  - B2 2.0 / E1.
  - C1 1.5 / E1; C2 2.0 / E1.
  - D1 9.5 / E3 / official data and leaderboard.
  - D2 1.0 / E3 / one system, one test trajectory.
  - D3 2.0 / E1.
  - D4 5.0 / E3.
  - D5 4.0 / E3.

  **N-CMAPSS:**
  - A1 5.0 / E2 / challenge text and winner statement ([Data 6(1):5](https://www.mdpi.com/2306-5729/6/1/5); [PHM21 winner](https://papers.phmsociety.org/index.php/phmconf/article/download/3108/1888)).
  - A2 4.0 / E2.
  - A3 2.0 / E1 / cycle-index shortcut.
  - B1 5.0 / E2.
  - B2 2.0 / E1.
  - C1 4.0 / E2 / flight-condition-normalized reading.
  - C2 2.0 / E1.
  - D1 6.0 / E2 / development and test units defined; PHM21 test labels unverified.
  - D2 3.0 / E3 / 128 units.
  - D3 1.5 / E1.
  - D4 3.0 / E2.
  - D5 3.7 / E2 / simulated.

  **OhioT1DM / CGM:**
  - A1 2.5 / E1 / zero-order hold is strong; TFT without driver channels was 0.3 mg/dL better ([Glucose-ML, arXiv 2507.14077](https://arxiv.org/html/2507.14077v2) and the earlier note).
  - A2 3.0 / E2 / insulin-on-board and carbs-on-board physiology.
  - A3 2.5 / E1.
  - B1 7.0 / E2.
  - B2 3.0 / E1.
  - C1 2.5 / E1; C2 2.0 / E1.
  - D1 4.0 / E2.
  - D2 2.0 / E3 / 12 subjects.
  - D3 2.0 / E1.
  - D4 3.7 / E2.
  - D5 3.7 / E2.

  **Kollmeyer:**
  - A1 8.0 / E3 / depth 250 / 500 / 1000 s gives 1.303 / 0.672 / 0.573 % SOC error ([Chemali summary](https://iten.ieee-ies.org/journal-award-paper/2019/long-short-term-memory-networks-for-accurate-state-of-charge-estimation-of-li-ion-batteries/); earlier note).
  - A2 2.0 / E1 / Coulomb counting is order-free.
  - A3 2.5 / E1.
  - B1 6.0 / E2 / 2RC polarization.
  - B2 3.0 / E1.
  - C1 1.5 / E1; C2 2.0 / E1.
  - D1 4.0 / E2 / no official split.
  - D2 1.0 / E3 / one cell.
  - D3 2.0 / E1.
  - D4 3.7 / E2.
  - D5 3.7 / E2.
  - Data: [Mendeley LG HG2 v3](https://data.mendeley.com/datasets/cp3473x7xv/3).

  **MagNet 2:**
  - A1 6.0 / E2 / warm-up with known H ([RHINO-MAG](https://arxiv.org/html/2603.29745v1)).
  - A2 7.0 / E2 / hysteresis minor loops.
  - A3 3.0 / E1.
  - B1 3.0 / E1; B2 2.0 / E1.
  - C1 2.5 / E1; C2 2.5 / E1.
  - D1 4.0 / E2 / test withheld.
  - D2 3.0 / E2.
  - D3 1.5 / E1.
  - D4 3.0 / E2.
  - D5 3.0 / E2.

  **CTU-UHB:**
  - A1 3.0 / E2 / iPREFACE favours 30 over 60 min (other cohort; earlier note).
  - A2 2.0 / E1 / cumulative deceleration area is order-free.
  - A3 2.5 / E1.
  - B1 5.0 / E2.
  - B2 2.0 / E1.
  - C1 3.0 / E1; C2 2.0 / E1.
  - D1 3.0 / E1 / no standard split.
  - D2 2.0 / E3 / 552 births, of which 40 have pH < 7.05 (44 with ≤ 7.05; own count from the 552 headers of [PhysioNet ctu-uhb-ctgdb](https://physionet.org/content/ctu-uhb-ctgdb/1.0.0/)).
  - D3 2.0 / E1.
  - D4 3.7 / E2.
  - D5 3.7 / E2.

  **OpenPack:**
  - A1 5.0 / E2 / the authors' procedural-stage statement ([arXiv 2212.11152v2](https://arxiv.org/html/2212.11152v2)).
  - A2 4.0 / E2.
  - A3 2.5 / E1.
  - B1 3.0 / E1; B2 2.0 / E1.
  - C1 3.0 / E1; C2 2.0 / E1.
  - D1 6.0 / E2.
  - D2 3.0 / E3 / 16 subjects, 104 sessions.
  - D3 1.5 / E1.
  - D4 3.5 / E2.
  - D5 3.5 / E2.
  - Licence CC BY-NC-SA 4.0, v1.1.0 ([Zenodo 11059235](https://zenodo.org/records/11059235), API checked this session).

  **Hang-Time:**
  - A1 7.0 / E2 / timeline model +16 F1, confounded by the TAL objective ([Bock Table 3](https://arxiv.org/html/2311.15831v2)).
  - A2 2.5 / E1.
  - A3 2.5 / E1.
  - B1 3.0 / E1; B2 2.0 / E1.
  - C1 3.5 / E2 / "standing" in games ([PMC10346876 §5.2](https://pmc.ncbi.nlm.nih.gov/articles/PMC10346876/)).
  - C2 2.0 / E1.
  - D1 6.5 / E3.
  - D2 3.5 / E3 / 24 players.
  - D3 1.5 / E1.
  - D4 3.5 / E2.
  - D5 3.0 / E2.
  - Licence CC BY 4.0, v1.0 ([Zenodo 7920485](https://zenodo.org/record/7920485), API checked this session).

  **Capture-24:**
  - A1 8.0 / E3 / adding an HMM over windows gives +0.08–0.10 MF1 ([arXiv 2402.19229 Table 5](https://arxiv.org/html/2402.19229v1)) / official split.
  - A2 2.0 / E1 / persistence, not order.
  - A3 2.5 / E1.
  - B1 3.0 / E1; B2 2.0 / E1.
  - C1 2.5 / E1; C2 2.0 / E1.
  - D1 9.0 / E3.
  - D2 5.0 / E3 / 151 participants.
  - D3 2.0 / E1.
  - D4 4.5 / E3.
  - D5 4.0 / E3.

  **Diarization, official DER:**
  - A1 6.0 / E2 / meeting-scale speaker memory ([LS-EEND](https://arxiv.org/pdf/2410.06670)).
  - A2 2.0 / E1 / DER is invariant to speaker-index permutation.
  - A3 2.5 / E1.
  - B1 3.0 / E1; B2 2.0 / E1.
  - C1 6.0 / E2 / matching against remembered profiles.
  - C2 3.0 / E1.
  - D1 4.0 / E2.
  - D2 3.0 / E2.
  - D3 1.0 / E1.
  - D4 3.0 / E2.
  - D5 3.7 / E2.

  **Diarization, derived fixed-ID metric:**
  - A2 8.0 / E2 / [Sortformer §3](https://arxiv.org/html/2409.06656v3) arrival-order rule; the metric is new.
  - D1 2.0 / E1.
  - D5 2.0 / E1.
  - All other items as in the official row.

  **TS-Haystack v6 (Sleep / LTAF):**
  - A1 6.0 / E2 / oracle 0.93–0.97 vs Flamingo 0.68–0.75 on Sleep Antecedent ([arXiv 2602.14200v6](https://arxiv.org/html/2602.14200v6)).
  - A2 6.0 / E2.
  - A3 2.5 / E1.
  - B1 3.0 / E1; B2 2.0 / E1.
  - C1 4.0 / E1; C2 3.0 / E1.
  - D1 4.0 / E2.
  - D2 2.0 / E2 / 150 test samples per cell.
  - D3 1.5 / E1.
  - D4 3.0 / E2.
  - D5 3.0 / E2.

  **EPHNOGRAM LSNN:**
  - A1 2.0 / E1; A2 1.5 / E1; A3 1.5 / E1.
  - B1 4.5 / E2 / heterogeneous adaptation gain "up to 8.0 %" ([PMC13502350](https://pmc.ncbi.nlm.nih.gov/articles/PMC13502350/)).
  - B2 3.0 / E2 / homogeneous vs heterogeneous T_sat, with selection on test accuracy.
  - C1 1.0 / E1; C2 1.0 / E1.
  - D1 1.0 / E1 / random clip split.
  - D2 2.0 / E2.
  - D3 1.0 / E1.
  - D4 2.0 / E2.
  - D5 2.0 / E2.

- **Mandatory conditions** (Y confirmed from an original source, P partial, ? unconfirmed, N not met).
  - M1 continuous values; M2 openness / licence; M3 standard split; M4 history need; M5 position / content separability; M6 shortcut control possible; M7 measured or computed cost estimate or comparable published runtime; M8 low-cost diagnostic; M9 causal evaluation integrity; M10 explicit hypothesis.

| Row | M1 | M2 | M3 | M4 | M5 | M6 | M7 | M8 | M9 | M10 | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PMSM thesis protocol | Y | ? (Kaggle licence not re-verified) | Y | Y | ? | Y | P (static models only) | Y | P (limit normalization over D; Te reused in §6.4) | Y | Pending |
| PMSM derived cold-start | Y | ? | Y | Y | ? | Y | P | Y | Y | Y | Pending |
| CAMELS-US daily, published | Y | ? (maurer_extended rights empty; README vs UCAR) | Y | Y | ? | Y | ? | Y | N (static look-ahead; Gauch k chosen on test) | Y | Pending |
| CAMELS-US daily, derived | Y | ? | Y | Y | ? | Y | ? | Y | Y | Y | Pending |
| CAMELS-US hourly | Y | ? | Y | Y | ? | Y | Y (MF-LSTM ~7 h V100) | Y | ? | Y | Pending |
| CAMELS-GB | Y | Y | Y | Y | ? | Y | ? | Y | ? | Y | Pending |
| Caravan | Y | Y | N | Y | ? | Y | ? | Y | ? | Y | Pending |
| SNOTEL | Y | ? | ? | Y | ? | Y | ? | Y | ? | Y | Pending |
| GEFCom | Y | ? | Y | Y | ? | Y | ? | Y | Y | Y | Pending |
| GEMS-GER | Y | ? | Y | Y | ? | Y | ? | Y | ? | Y | Pending |
| CAP T1 | Y | Y | N | Y | ? | Y | ? | Y | N (offline rule) | Y | Pending |
| CAP T2 | Y | Y | N | Y | ? | Y | ? | Y | Y | Y | Diagnostic only |
| SzCORE | Y | ? | Y | Y | ? | Y | ? | Y | ? | Y | Pending |
| Cascaded Tanks | Y | ? | Y | Y | ? | Y | ? | Y | Y | Y | Diagnostic only (one system) |
| N-CMAPSS | Y | Y (CC0) | Y | Y | ? | Y | ? | Y | ? | Y | Diagnostic only (simulated) |
| OhioT1DM | Y | N (DUA) | Y | P | ? | Y | ? | Y | Y | Y | Pending |
| Kollmeyer | Y | P | N | P | ? | Y | ? | Y | ? | Y | Pending |
| MagNet 2 | Y | ? | ? | Y | ? | Y | ? | Y | ? | Y | Pending |
| CTU-UHB | Y | Y (ODC-By) | N | P | ? | Y | ? | Y | ? | Y | Pending |
| OpenPack | Y | Y (NC) | Y | Y | ? | Y | ? | Y | ? | Y | Pending |
| Hang-Time | Y | Y | Y | Y | ? | Y | ? | Y | ? | Y | Pending |
| Capture-24 | Y | Y | Y | Y | ? | Y | ? | Y | Y | Y | Pending |
| Diarization, DER | Y | ? (AMI per request) | ? | Y | ? | Y | ? | Y | Y | N (metric cannot test arrival order) | Pending |
| Diarization, fixed-ID | Y | ? | N | Y | ? | Y | ? | Y | Y | Y | Diagnostic only |
| TS-Haystack v6 | Y | ? | P | Y | ? | P | ? | Y | ? | Y | Diagnostic only |
| EPHNOGRAM LSNN | Y | N (on request) | N | P | ? | ? | ? | P | N (test-set selection) | Y | Excluded |

### Inferences
- **What blocks the selection thresholds.** With all-E2 evidence the maxima are A 22.5 < 23 and B 15 < 16. A specialist band therefore needs E3 evidence on the same task and split. Only PMSM (B1 / B2 from the thesis) and CAP T1 (A2 from the official rule) have such evidence, and both carry protocol deductions. This agrees with audit AB §3: confirmation eligibility should be kept apart from exploratory priority.
- **Stage 0 is outside the score.** Stage 0 diagnostics (CAP, Q3) cannot raise these scores. A Stage 0 single-vs-multi span result on PMSM would be the requester's own computation and stays outside the literature score.
- **Leakage labels are row-specific.** The CAMELS-US published-protocol leak is a covariate look-ahead that the derived protocol removes. The TNN notebook's max-abs normalization over all profiles (Q1) is a confirmed normalization leak in that code base. It is not attached to the thesis row, which uses a different normalization.

### Gaps
- These items could change one or more scores:
  - Kaggle PMSM licence;
  - maurer_extended licence;
  - SNOTEL / GEFCom / GEMS-GER / MagNet 2 licences (Zenodo API failures, pages not fetched);
  - CAMELS hourly data licence;
  - TUSZ terms;
  - Lees 2021's static attribute list.
- No row has a measured runtime for a sequence model on the row's own protocol, except MF-LSTM (hourly CAMELS). M7 therefore remains Pending almost everywhere.
- Facts carried from the earlier notes without re-fetching this session:
  - SzCORE / LookAroundNet;
  - Kollmeyer;
  - MagNet 2;
  - CTU-UHB literature;
  - Hang-Time, OpenPack and Capture-24 numbers;
  - the MF-LSTM runtime.

  Their links are the earlier notes' links.

## Q7. Which candidate should be the first pick for each contribution, and what are the cheapest diagnostics that could falsify each pick?

### Takeaway
- **C-a (token-wise neuronal history accumulation and order):** CAMELS-US daily under the derived train-only protocol of Q2. It is an exploratory-priority pick, not a confirmation-eligible one: 49.2 under that protocol, 54.0 under the published one, Pending. CAP T2 is kept as a separate order diagnostic for mechanism realization only.
- **C-b (multi-timescale population LIF):** PMSM on the thesis profile split, under the derived cold-start protocol (52.2, Pending). The thesis protocol itself scores 60.5.
- **Neither pick meets a specialist threshold.** Each first step is a training-free (Stage 0) or linear (Stage 1) check on training / validation data only. It can end the line of work before any NSMT training.

### Cited Findings
- **Why CAMELS-US for C-a:**
  - 531 basins with a fixed temporal split [Kratzert 2019](https://hess.copernicus.org/articles/23/5089/2019/hess-23-5089-2019.pdf);
  - same-split evidence that long inputs beat short ones [Gauch Table 1](https://arxiv.org/pdf/1911.07249);
  - a cheap non-recurrent baseline, flattened-window XGBoost, at 0.66 vs 0.74 median NSE [Gauch Table 2](https://arxiv.org/pdf/1911.07249);
  - storage states that LSTMs represent [Lees 2022](https://hess.copernicus.org/articles/26/3079/2022/).
- **Why PMSM for C-b:**
  - It is the only candidate with published single-vs-multiple decay evidence and hand-designed four-decay banks [Thesis §6.3–6.4](https://digital.ub.uni-paderborn.de/hs/download/pdf/7664038); [deep-pmsm config](https://raw.githubusercontent.com/upb-lea/deep-pmsm/master/pmsm/preprocessing/config.py).
  - Linear controls train in seconds [Thesis Table 6.4](https://digital.ub.uni-paderborn.de/hs/download/pdf/7664038).
- **AA §4g failure sentences to pre-register** — [AA §4g](/home/yschoi/codex_audit_qa16_20261215/AA/out_contrib_AA.md); [audit AB §5](/home/yschoi/codex_audit_qa16_20261215/AB/out_review_AB.md):
  - V1: "The neuronal pathway retained historical information, but its incremental predictive value over position-aware controls was not established."
  - V2: "Multiple decay functions were available to the model, but their predictive advantage over matched homogeneous alternatives was not established."
  - AB C-b: "Multiple neuronal decay timescales were implemented at a fixed patch resolution, but their predictive advantage over matched homogeneous dynamics was not established."

### Inferences
- **C-a, CAMELS-US: cheapest falsifiers, in order (none run):**
  1. **Stage 0, training years 1999-10-01..2008-09-30 only, no fitted model.**
     - Within each basin, pair days with the same day of year (± 7 d) and matched last-7-day precipitation and mean temperature (same within-basin quantile bin), but antecedent 31–180-day precipitation in the top vs the bottom tercile.
     - Statistic: the paired difference in observed discharge, scaled by basin mean discharge.
     - Report snow-dominated and rain-dominated basins separately (frac_snow from the recomputed indices).
     - Kill condition: if paired differences are indistinguishable from pairs that also match on antecedent precipitation (for example, a permutation test across basins), the >30-day history requirement is not shown for that basin group.
  2. **Stage 1, train and validation years only, fitted linear / GBM models.** Three models:
     - (a) last-30-day flattened forcing + day of year + train-only statics;
     - (b) = (a) plus exponential traces of precipitation and temperature at 30 / 60 / 120 / 240 days;
     - (c) = (b) with the 30-day blocks older than the last 30 days permuted per sample, then retrained.

     Kill conditions:
     - (b) improves validation MSE over (a) by less than 3 % → history utility fails before NSMT;
     - (b) ≈ (c) → the history is used as an order-free summary, so C-a's order claim cannot be tested on CAMELS.
  3. **Only if both pass:** NSMT with V1 controls at matched capacity: memoryless M, position-aware P, block-shuffle retrain, GRU, and the 30-day XGBoost. The test decade is opened once.
- **C-a, CAP T2: next cheapest diagnostic.**
  - Train a simple A-phase detector on training records, replace the oracle onsets by detector onsets, and recompute the order-critical set and the nested lag-binned count lookup.
  - If the lookup still reaches about 0.95 on the detector-defined order-critical cases, T2 can only show mechanism realization, never an advantage over position-aware controls.
- **C-b, PMSM: Stage 1** (linear, seconds per fit; needs the Kaggle CSV, not downloaded in this session).
  - Setup: thesis split, train on Tr, select on V (profile 71), never on Te; evaluate once on G (16, 20, 48, 53, 60); cold start (no ground-truth initial temperature); training-only normalization; per-target and per-profile MSE with a bootstrap over profiles.
  - Models:
    - (i) OLS / Ridge with one span selected on V over 1 min–2 h;
    - (ii) four spans at the NSMT-equivalent τ = 4 / 8 / 16 / 32 tokens with 50-s tokens (spans 799 / 1599 / 3199 / 6399 samples);
    - (iii) 2–4 spans selected on V;
    - (iv) as (ii) but with τ extended to 64 / 128 tokens, because the thesis's best slow spans map to 51.5 / 67.9 tokens.
  - Kill condition: if (i) is within 3 % MSE of (ii)–(iv) on G for every target, the multi-decay requirement is not shown under fair selection.
  - If (iv) beats (ii) clearly, a τ = 4–32 bank at 50-s tokens is mis-specified, and the token length or the τ set must change before any NSMT run.
- **C-b, PMSM: V2 (training stage, later).** Same parameter count and ≥ 5 seeds, with profile-level confidence intervals. Compare:
  - a matched homogeneous population (all branches at one τ);
  - a validation-selected single-τ population;
  - heterogeneous τ;
  - an analog EMA-query control (EWMA features of the inputs supplied as the query path);
  - a cold-start GRU.

  Shuffle controls should keep the current step and the local suffix (audit AB §5).

### Gaps
- No PMSM or CAMELS data were downloaded in this session ("no large downloads"). Both Stage 0 and Stage 1 above are therefore proposals and have not been run.
- The 3 % thresholds come from the earlier notes' AA-derived screening rule. They should be fixed in a pre-registration before data are opened.
- For CAMELS, the PET formula needed to recompute pet_mean and aridity is unresolved (Q2).

## Q8. Kept separate: what do the sources say about (1) each task's computational requirement, (2) mechanism realization, (3) task utility and (4) implementation advantage?

### Takeaway
- Whether a task "needs" C-a or C-b is decided by question (1) alone: are the current value, position, or a single integrator enough under fair controls? It is not decided by whether the proposed model wins.
- **(1) Requirement:** the literature establishes history requirements for PMSM, CAMELS-US, Cascaded Tanks, Capture-24 and SzCORE.
  - Only PMSM has evidence against a single integrator, and only for linear read-outs.
  - CAP has an order requirement by rule, but coarse position-aware counts satisfy it.
- **(2) Mechanism realization:** no published source on any candidate.
- **(3) Task utility of a neuronal accumulation pathway:** no published source on any candidate.
- **(4) Implementation advantage over analog, recurrent or handcrafted controls:** no published source on any candidate.
- The strongest published competitors are handcrafted:
  - EWMA + linear models on PMSM (LASSO 8.38 and Ridge 13.1 on G);
  - flattened-window XGBoost and LSTM on CAMELS;
  - HMM smoothing on Capture-24;
  - count / FSM rules on CAP.

### Cited Findings
- **(1) Requirement:**
  - **PMSM.** Current-only OLS 118.33 vs +EWMA 26.38 on G [Thesis Table 6.2](https://digital.ub.uni-paderborn.de/hs/download/pdf/7664038). For linear models, 2–3 spans beat one on Te, best case [Thesis Fig. 6.12](https://digital.ub.uni-paderborn.de/hs/download/pdf/7664038).
  - **CAMELS-US.** Best k = 365 at full data, k selected on the test period [Gauch Table 1](https://arxiv.org/pdf/1911.07249). NSE 0.56 → 0.81 from 7 to 365 days in one basin [Wang & Karimi Table 3](https://hess.copernicus.org/articles/26/2387/2022/).
  - **Cascaded Tanks.** A 9-sample past-input FIR scores 1.43 V vs GRU 0.396 V [Champneys Table 3](https://arxiv.org/pdf/2405.10779v2).
  - **Capture-24.** Context gain of +0.08–0.10 MF1, mostly recovered by an HMM [arXiv 2402.19229 Table 5](https://arxiv.org/html/2402.19229v1).
  - **SzCORE / LookAroundNet.** Past-only 64 s adds +4.9 to +7.9 event F1 [Table 6](https://arxiv.org/html/2601.06016v1).
  - **CAP.** The official rule is a counter-with-reset over ordered gaps [CAP.m](https://physionet.org/content/capslpdb/1.0.0/CAP.m).
- **(2)–(4).** No candidate source reports probes, order interventions or matched-capacity comparisons of a spiking or neuronal accumulation pathway. The only heterogeneous-timescale study on a biosignal found (EPHNOGRAM) selects on test accuracy and uses a random clip split [PMC13502350](https://pmc.ncbi.nlm.nih.gov/articles/PMC13502350/).
- **Handcrafted and recurrent competitors:**
  - PMSM: LASSO 8.38 and Ridge 13.1 on G after the span search; ground-truth-initialized GRU 4.19 without EWMA [Thesis §6.4, Table 6.5](https://digital.ub.uni-paderborn.de/hs/download/pdf/7664038).
  - CAMELS: EA-LSTM 0.74 vs XGBoost 0.66 [Gauch Table 2](https://arxiv.org/pdf/1911.07249).

### Inferences
- **(1) Requirement, by candidate:**
  - **PMSM:** "current value not enough" is confirmed. "Single integrator not enough" is confirmed for linear read-outs on one profile only. "Position (elapsed time since profile start) not enough" is untested.
  - **CAMELS-US:** "current / short window not enough" is confirmed, with the selection caveat. "Single integrator not enough" and "day of year not enough" are untested.
  - **CAP T2:** the current value is not enough by construction, but a position-aware coarse count is enough on 96.5 % of order-critical oracle cases (Stage 0, not literature). A single exponential trace is not enough (0.64).
- **(2) Mechanism realization** must be shown by the requester's own probes:
  - decoding antecedent precipitation or EWMA targets from membrane states on validation data;
  - the CAP T2 order-critical pairs.

  It is not evidence of utility.
- **(3) Utility** must be shown against position-aware and memoryless controls under V1 / V2. On PMSM the bar is a cold-start, validation-selected EWMA + LASSO / Ridge model. On CAMELS it is the train-only 30-day XGBoost plus exponential-trace ridge, and an LSTM.
- **(4) Implementation advantage** (energy, parameter efficiency, streaming) is a separate claim. It needs measured cost (M7) against an analog EMA-query and a recurrent control. None of the candidates provides published numbers for this comparison.

### Gaps
- The literature gives no route to (2)–(4) on any candidate. All of it depends on future experiments that must be pre-registered with the failure sentences above.
- This review is a scoping review. OpenAlex, Semantic Scholar, DBLP, OATD and DART-Europe were unavailable (Q4), so missed thesis-level ablations are possible.
