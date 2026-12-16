# Physical and industrial latent-state estimation, system identification and prognostics: survey under the AA rubric (search date 2026-12-16)

Fixed search question (copied from AA §4.0 before any search): "Find continuous-valued time-series tasks in which locally similar observations require different predictions because of the ordered, accumulated, or selectively relevant history that precedes them, with established public benchmarks and feasible evaluation costs."

Scoring rules: AA §4e. The 100-point rubric uses evidence-level caps E3 = 100 %, E2 = 75 %, E1 = 40 % and E0 = 0. Scores come only from literature and data conditions. No NSMT result was used. Items marked "(snippet)" were read only in a search-engine result summary, not on the fetched page, and they never support more than E1–E2. Every derived number (time constants, half-lives, row counts) is my own calculation and appears under Inferences.

---

## Q0. Which candidates exist in this domain, how were they found, and how do they score? (Outputs 1, 2, 4 and 5)

### Takeaway
Thirty-one candidates were screened.
- **Eligible:** Paderborn electric-motor temperature (PMSM, 60 points) and N-CMAPSS (54 points).
- **Pending:** Kollmeyer drive-cycle battery SOC/temperature (51) and MagNet Challenge 2 transient hysteresis (51).
- **Diagnostic only:** Cascaded Tanks (57) is the best mechanism diagnostic.

No candidate reaches the "comprehensive main candidate" bar of 75 points. Under the caps, no candidate yet qualifies as a C-a, C-b or C-c specialist either.

PMSM is closest to a C-b specialist (B = 14/20; 16 needed). The missing evidence is a published single-decay versus multi-decay ablation. A Stage-0 diagnostic could supply it.

### Cited Findings

#### (1) Search log, 2026-12-16

The tool was a generic web-search engine (WebSearch, "standard" mode, US results), plus direct page fetches and API calls.

**Not searched directly:** Google Scholar, Semantic Scholar, OpenAlex, IEEE Xplore, ACM DL, Scopus and Web of Science. I had no direct query interface to them, so they must not be reported as searched. IEEE and Elsevier items were reached only through web-search hits or open copies.

No filters were available beyond the query text. "Returned" counts the result links shown. All returned items were title-screened. "Fetched" counts pages opened in full.

| # | Date | DB / tool | Query string (verbatim) | Returned | Fetched / read | Duplicates (versions or mirrors among returned) | Access failures |
|---|---|---|---|---:|---|---:|---|
| S1 | 2026-12-16 | Web search | "Benchmarking for nonlinear system identification" submission platform baseline results | 10 | arXiv 2405.10779v2 (HTML + PDF) | 6 | WebFetch could not parse the PDF; solved with local pdftotext |
| S2 | 2026-12-16 | Web search | electric motor temperature kaggle dataset 185 hours 69 profiles license measures_v2 | 10 | 0 (2001.06246 fetched separately) | 2 | – |
| S3 | 2026-12-16 | Web search | PMSM temperature estimation transformer OR mamba OR "state space" Paderborn dataset test profiles 60 62 74 | 10 | arXiv 2511.16093, MDPI WEVJ 17(3):133 | 3 | Paderborn dissertation PDF > 10 MB (not fetched) |
| S4 | 2026-12-16 | Web search | LG 18650HG2 Kollmeyer dataset SOC estimation LSTM window length ablation drive cycles temperatures | 10 | Mendeley cp3473x7xv v3 | 3 | – |
| S5 | 2026-12-16 | Web search | Panasonic 18650PF Li-ion battery data Kollmeyer Mendeley drive cycles US06 HWFET UDDS LA92 temperatures | 10 | HF mirror card | 4 | Mendeley license field not captured |
| S6 | 2026-12-16 | Web search | Chemali LSTM state of charge estimation Panasonic 18650PF mean absolute error 0.573% 10°C | 10 | Google Patents US11171498B2 | 2 | McMaster MacSphere thesis: "not authorized"; patents.justia: HTTP 403 |
| S7 | 2026-12-16 | Web search | BSEBench battery state estimation benchmark | 10 | 0 | 3 | – |
| S8 | 2026-12-16 | Web search | feedforward neural network SOC estimation moving average voltage current inputs window 400 seconds LG HG2 Vidal Kollmeyer | 10 | 0 | 2 | – |
| S9 | 2026-12-16 | Web search | state of charge estimation "sequence length" OR "time window" ablation LSTM history length effect error battery drive cycle | 10 | (patent, see S6) | 4 | – |
| S10 | 2026-12-16 | Web search | N-CMAPSS PHM 2021 data challenge winning solution RMSE test units DS02 window length ablation | 10 | PHM21 winner paper (PDF via pdftotext); MDPI Data 6(1):5 | 4 | – |
| S11 | 2026-12-16 | Web search | debutanizer column sulfur recovery unit soft sensor benchmark dataset Fortuna time delay LSTM comparison test set RMSE | 10 | 0 | 1 | – |
| S12 | 2026-12-16 | Web search | Fonollosa reservoir computing slow response chemosensor array fast varying gas concentrations continuous monitoring dataset UCI dynamic gas mixtures | 10 | UCI #322 | 6 | – |
| S13 | 2026-12-16 | Web search | IndPenSim industrial-scale penicillin simulation 100 batches dataset soft sensor penicillin concentration prediction | 10 | Mendeley pdnjz7zz5x v2 | 5 | STAMM/INRAE page returned empty |
| S14 | 2026-12-16 | Web search | time series extrinsic regression archive 63 datasets Guijo-Rubio Middlehurst Bagnall unsupervised feature based list | 10 | ar5iv 2305.01429 | 5 | – |
| S15 | 2026-12-16 | Web search | Google Brain ventilator pressure prediction Kaggle dataset breath u_in cumulative sum feature test lung R C license | 10 | 0 | 2 | Kaggle competition API: HTTP 401 |
| S16 | 2026-12-16 | Web search | MagNet Challenge 2025 hysteresis H(t) sequence prediction transient magnetic core dataset history-dependent | 10 | arXiv 2603.29745 (HTML) | 2 | – |
| S17 | 2026-12-16 | Web search | NASA randomized battery usage dataset random walk discharge 28 cells Bole voltage prediction benchmark | 10 | data.nasa.gov RW1 | 3 | – |
| S18 | 2026-12-16 | Web search | building thermal dynamics indoor zone temperature prediction public dataset benchmark neural network thermal inertia LBNL Building 59 OR BOPTEST | 10 | arXiv 2604.16443 (abstract only) | 5 | – |
| S19 | 2026-12-16 | Web search | battery path dependent degradation dataset order of aging conditions Oxford OR "path dependence" lithium-ion open data machine learning | 10 | 0 | 4 | – |
| S20 | 2026-12-16 | Web search | C-MAPSS FD001 time window length effect RMSE ablation 30 40 50 cycles CNN LSTM remaining useful life | 10 | 0 | 2 | – |
| S21 | 2026-12-16 | Web search | XJTU-SY bearing run-to-failure dataset license … ; FEMTO PRONOSTIA IEEE PHM 2012 challenge 17 bearings test split | 20 | 0 | 3 | – |
| S22 | 2026-12-16 | Web search | "CARE to Compare" wind turbine SCADA fault detection benchmark dataset Zenodo normal behaviour temperature | 10 | 0 | 6 | – |
| S23 | 2026-12-16 | Web search | "Battery and Heating Data in Real Driving Cycles" BMW i3 72 trips IEEE DataPort license battery temperature | 10 | 0 | 6 | – |
| S24 | 2026-12-16 | Web search | Kirchgässner "deep residual" electric motor temperatures EWMA spans 1320 3360 6360 9480 | 10 | GitHub deep-pmsm (API + raw config) | 4 | scispace / typeset PDF: empty |
| S25 | 2026-12-16 | Web search | "Reservoir computing compensates slow response of chemosensor arrays" abstract results improvement static regression | 10 | arXiv 1708.09175 (abstract) | 3 | Full RC paper not accessed (paywall) |
| S26 | 2026-12-16 | Web search | IEC 60076-7 thermal model oil time constant winding time constant minutes ONAN typical values top-oil hot-spot | 10 | 0 | 4 | – |
| S27 | 2026-12-16 | Web search | two RC equivalent circuit model lithium-ion time constants seconds polarization diffusion identified values 18650 drive cycle | 10 | 0 | 1 | – |
| S28 | 2026-12-16 | Web search | BatteryLife benchmark KDD 2025 battery life prediction first 100 cycles baselines Severson variance feature dataset split | 10 | 0 | 8 | – |
| S29 | 2026-12-16 | Web search | spiking neural network battery state of charge estimation OR motor temperature estimation OR system identification LIF regression | 10 | 0 | 4 | – |
| F1 | 2026-12-16 | Direct: nonlinearbenchmark.org | Home page plus pages for bouc-wen, two-story-frame, industrial-robot, emps and cascaded-tanks | 15 benchmarks listed | 6 pages | – | – |
| F2 | 2026-12-16 | Direct: arXiv | 2001.06246 (PDF), 2103.16323 (PDF), 2511.16093v1, 2405.10779v2, 2603.29745v1, 2305.01429 (ar5iv), 2604.16443 (abs), 1708.09175 (abs) | – | 8 | – | Binary PDFs parsed locally with pdftotext |
| F3 | 2026-12-16 | Direct: GitHub API / raw | wkirgsn/thermal-nn (README + TNN_pytorch.ipynb); upb-lea/deep-pmsm (tree, config.py, LICENSE) | – | 3 repos | – | – |
| F4 | 2026-12-16 | Direct: Kaggle public API | /api/v1/datasets/view/wkirgsn/electric-motor-temperature | – | 1 | – | Competition endpoint: 401 Unauthenticated |
| F5 | 2026-12-16 | Direct: Mendeley Data, UCI, data.nasa.gov, MDPI, PHM Society, Google Patents, Hugging Face | Pages listed above | – | 9 | – | – |

**DB-level summary**

| DB | Status |
|---|---|
| arXiv | Searched via web search plus direct fetch |
| nonlinearbenchmark.org | Browsed in full |
| Kaggle | Dataset API worked; competition API failed (401) |
| UCI | 1 dataset page |
| Mendeley Data | 2 pages |
| NASA PCoE / data.gov | 1 page fetched; others snippet only |
| Zenodo | Snippet only (CARE) |
| IEEE DataPort | Snippet only |
| Hugging Face | 1 card |
| Monash/TSER archive | Via the 2305.01429 paper |
| Google Scholar, Semantic Scholar, OpenAlex, IEEE Xplore, ACM DL, Scopus, Web of Science | **Not searched** |

#### (2) Screened-candidate table

Subscores follow AA §4e. The A/B/C/D totals are A1–A3, B1–B2, C1–C2 and D1–D5. "Evid." gives the dominant evidence level.

| # | Dataset / task | Status | Primary contrib. | A (/30) | B (/20) | C (/20) | D (/30) | Total | Evid. |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| 1 | Paderborn PMSM "Electric Motor Temperature" (Kaggle v3): 4 component temperatures from voltage, current, speed, coolant and ambient | **Eligible** | C-b (also C-a) | 17 (7/7/3) | 14 (9/5) | 5 (2/3) | 24 (8/2/4/5/5) | **60** | E2 (code-level E3 for split) |
| 2 | Cascaded Tanks with Overflow (nonlinearbenchmark): lower-tank level from pump voltage | Diagnostic only | C-a | 19 (9/8/2) | 9 (6/3) | 4 (2/2) | 25 (10/1/5/5/4) | 57 | E3 for A1 and D1 |
| 3 | N-CMAPSS (NASA, CC0): RUL under real flight conditions | **Eligible** (auxiliary) | C-a (also C-c) | 15 (6/6/3) | 8 (6/2) | 8 (5/3) | 23 (9/3/3/3/5) | 54 | E2/E3 |
| 4 | Kollmeyer drive-cycle cells (LG 18650HG2, Panasonic 18650PF): SOC (and temperature) | **Pending** | C-b (C-a weak) | 15 (9/3/3) | 11 (7/4) | 5 (2/3) | 20 (5/1/4/5/5) | 51 | E3 for A1 (Panasonic), else E2 |
| 5 | MagNet Challenge 2 / MagNetX: transient B(t)→H(t) hysteresis | **Pending** | C-a | 19 (7/9/3) | 6 (4/2) | 6 (3/3) | 20 (6/3/4/4/3) | 51 | E2 |
| 6 | C-MAPSS FD001–FD004 (re-scored from audit Z) | Diagnostic only | C-a | 10 (5/3/2) | 5 (3/2) | 5 (3/2) | 28 (9/4/5/5/5) | 48 | E1–E3 |
| 7 | EMPS electro-mechanical positioning (pure integrator) | Diagnostic only (integrator control) | C-a | 15 (9/4/2) | 5 (3/2) | 3 (1/2) | 24 (10/1/5/5/3) | 47 | E3 for A1 and D1 |
| 8 | Bouc-Wen hysteretic benchmark (synthetic) | Diagnostic only | C-a | 18 (6/9/3) | 5 (3/2) | 5 (2/3) | 19 (5/3/4/4/3) | 47 | E2 |
| 9 | ETT oil temperature as a load-driven thermal state (reformulation, not forecasting) | Diagnostic only (anti-rescue caution) | C-b | 11 (4/4/3) | 11 (7/4) | 4 (2/2) | 20 (6/1/5/5/3) | 46 | E1–E2 |
| 10 | CARE to Compare wind-turbine SCADA (anomaly) | Diagnostic only | C-a / C-c | 9 | 6 | 6 | 22 | 43 | E1–E2 |
| 11 | IndPenSim fed-batch penicillin (simulated, 100 batches) | Pending | C-a | 16 (6/6/4) | 6 (4/2) | 6 (3/3) | 16 (5/3/2/3/3) | 44 | E1–E2 |
| 12 | Silverbox (Duffing-type circuit) | Excluded as main; diagnostic | – | 13 | 3 | 2 | 25 | 43 | E3 for A1 |
| 13 | Industrial Robot (KUKA KR300) forward/inverse dynamics | Pending (details unverified) | C-a | 12 | 5 | 4 | 21 | 42 | E1 |
| 14 | Google Brain Ventilator Pressure (Kaggle; TSER copy) | Diagnostic only (single-RC negative control) | C-a / C-c | 12 (6/3/3) | 3 (2/1) | 8 (5/3) | 19 (4/4/4/4/3) | 42 | E1–E2 |
| 15 | Two-story frame with hysteretic links (simulated) | Diagnostic only | C-a | 14 | 5 | 4 | 18 | 41 | E1 |
| 16 | Gas sensor array under dynamic gas mixtures (UCI #322) | Diagnostic only | C-b / C-c | 12 (5/4/3) | 6 (4/2) | 7 (4/3) | 15 (3/1/4/4/3) | 40 | E1–E2 |
| 17 | NASA Randomized Battery Usage (random walk RW1–RW7) | Pending | C-b | 12 (5/4/3) | 10 (6/4) | 5 (2/3) | 13 (2/2/2/4/3) | 40 | E1–E2 |
| 18 | Wiener-Hammerstein (and process-noise / parallel variants) | Excluded | – | 9 | 3 | 2 | 24 | 38 | E3 for A1 (negative) |
| 19 | Debutanizer column soft sensor | Excluded (< 50 after review) | C-a | 10 | 4 | 3 | 19 | 36 | E1–E2 |
| 20 | Oxford Path-Dependent Battery Degradation, Parts 1–3 | Diagnostic only | C-a (order) | 13 (3/8/2) | 6 | 3 | 13 | 35 | E1–E2 |
| 21 | Sulfur Recovery Unit soft sensor | Excluded / unverified | – | ~9 | ~4 | ~3 | ~17 | ~33 | E1 |
| 22 | BMW i3 Battery and Heating Data in Real Driving Cycles (72 trips) | Pending | C-b | 11 | 6 | 5 | 10 | 32 | E1 |
| 23 | Building thermal (ecobee DYD, BOPTEST, ORNL building) | Pending (no verified split or license) | C-b | – | – | – | – | ~30 | E0–E1 |
| 24 | Coupled Electric Drives | Excluded | – | – | – | – | – | < 40 | E3 (negative) |
| 25 | F-16 GVT, Fine Steering Mirror, Nano-Drone, Unsteady Fluid | Excluded (short fading memory or not screened in depth) | – | – | – | – | – | n.s. | E0–E1 |
| 26 | TSER ElectricMotorTemperature (30-s windows, random 70/30) | **Excluded** (leakage, window too short) | – | – | – | – | – | n.s. | E3 (split rule) |
| 27 | TSER VentilatorPressure (random 70/30 of breaths, 2 channels) | Diagnostic only (as #14) | – | – | – | – | – | n.s. | E2 |
| 28 | XJTU-SY, FEMTO/PRONOSTIA bearings | Excluded | – | – | – | – | – | n.s. | E1 |
| 29 | Tennessee Eastman (fault classification) | Excluded (not state regression) | – | – | – | – | – | n.s. | E1 |
| 30 | BatteryLife / Severson-type cycle-life prediction | Excluded for this question (cycle-level summaries) | – | – | – | – | – | n.s. | E1 |
| 31 | PHM 2010 CNC milling tool wear | Not investigated (gap) | – | – | – | – | – | n.s. | E0 |

n.s. = not scored, because a fixed exclusion condition applies or the candidate was not investigated.

#### Key source facts behind the table (details are in Q1–Q4)
- nonlinearbenchmark.org lists 15 benchmarks. Nine of them (marked *) have leaderboards and Python dataloaders: Nano-Drone, Fine Steering Mirror, EMPS, F-16 GVT, Coupled Electric Drives, Cascaded Tanks, Silverbox, Parallel Wiener-Hammerstein and Wiener-Hammerstein. Bouc-Wen, Two-Story Frame, Industrial Robot, Unsteady Fluid, Cortical Responses and WH-with-process-noise have no leaderboard support — [nonlinearbenchmark.org](https://www.nonlinearbenchmark.org/)
- The expanded TSER archive has 63 problems. Its 44 new datasets were "mostly randomly split 70/30", and it contains ElectricMotorTemperature (15,503 / 6,645, length 60, 6 channels; the target is the maximum rotor temperature in a 30-s window) and VentilatorPressure (52,815 / 22,635, length 80, 2 channels). It has no battery dataset — [Guijo-Rubio et al., Table V and appendix](https://ar5iv.labs.arxiv.org/html/2305.01429)

#### (4) Excluded candidates and reasons
- **TSER ElectricMotorTemperature.** Windows are random 70/30 across 30-s segments of the same profiles, so adjacent windows leak across the split. A 30-s window also cannot contain the 3.5–26.5 min thermal memory (see Q1) — [TSER appendix](https://ar5iv.labs.arxiv.org/html/2305.01429)
- **Wiener-Hammerstein and Coupled Electric Drives.** The memoryless finite-window MLP FIR is competitive. On W-H the FIR scores 24.8 mV against LTI SS 43.4 mV and GRU 3.97 mV. On CED the FIR scores 0.122 / 0.095 against RNN 0.096 / 0.235 ticks/s. Short fading memory means no accumulated-history requirement — [Champneys et al., Table 3](https://arxiv.org/pdf/2405.10779v2)
- **Silverbox.** The FIR scores 18.9 mV against RNN 1.64 mV on the multisine test, so memory matters. The memory is a lightly damped oscillation, not accumulation or path dependence. Kept only as a diagnostic — [Table 3](https://arxiv.org/pdf/2405.10779v2)
- **XJTU-SY and FEMTO bearings.** Data are vibration snapshots: 1.28 s every minute at 25.6 kHz (snippet). The ordered history is snapshot-indexed. Elapsed time is a strong RUL shortcut. There are only 15 / 17 bearings, and sources disagree on the FEMTO count (16 vs 17) — [Mendeley XJTU-SY mirror (snippet)](https://data.mendeley.com/datasets/mpn45f4gxc); [FEMTO description (snippet)](https://yanncalec.github.io/dpmhm/datasets/femto)
- **Tennessee Eastman.** Fault classification on a simulated plant; not a latent-state regression benchmark in its standard form. Not investigated further.
- **Debutanizer and SRU.** Each is a single plant run, so there is one independent unit. Common formulations feed lagged lab outputs y(t−k) as inputs, which is the "previous ground truth given" leakage type (snippet; see Q4).
- **BatteryLife / Severson cycle-life.** These are cycle-level summary sequences, not raw continuous sensor history. BatteryLife spans 1–100 input cycles and 18 baselines (snippet) — [BatteryLife (snippet)](https://arxiv.org/html/2502.18807v7). Permutation-invariant summary features are the known strong baseline (unverified here).

#### (5) Unverified items (domain-wide)
- **PMSM:**
  - The "69 profiles" count is secondary ([MDPI WEVJ 2026](https://www.mdpi.com/2032-6653/17/3/133)).
  - It is unclear which profiles form the TNN paper's "generalization set" in Table III. The TNN notebook uses 60/62/74; deep-pmsm and complexNDM use validation 58 and test 65/72.
  - No published single-EWMA ablation was found.
  - The Kirchgässner TPEL 2021 full text was not accessed.
- **Battery:**
  - The Panasonic Mendeley license was seen only on a mirror (CC BY 4.0).
  - The LG HG2 raw sampling rate (10 Hz) and the published LG HG2 split numbers come from audit Z, not re-verified.
  - Identified 2RC time constants in seconds were not found.
  - The original Chemali TIE 2018 paper was not accessed; the patent text was used instead.
- **MagNet MC2:** license, release of test labels, and the fixed warm-up length.
- **N-CMAPSS:** availability of the PHM21 challenge test labels; dev/test unit lists beyond DS02.
- **IndPenSim:** sampling interval, batch length, offline assay frequency.
- **Gas sensor:** the numeric reservoir-computing gain.
- **Ventilator:** license and availability of test labels.
- **Cascaded Tanks:** Ts = 4 s and 1,024 / 1,024 samples come from audit Z; the benchmark page does not state them.
- **Others:** Industrial Robot sampling and split, XJTU-SY license, BMW i3 license, ecobee DYD access terms, SNN SOC paper details.

### Inferences
- Within this domain, the strongest published memoryless-versus-state ablation is the MLP FIR baseline of the nonlinear-benchmark baseline paper. The paper defines it as "equivalent to removing the hidden 'memory' state". On Cascaded Tanks and EMPS it loses badly to state models. It is the closest public analogue of a calibrated memoryless control (see Q3).
- **No study in this domain retrained a model on order-shuffled history.** Every C-a "order" claim therefore rests on physics (E2) or my reasoning (E1).
- **Under the caps, B ≥ 16 needs E3 or strong E2 for both B1 and B2. No candidate has a published single-decay control.** That is why no C-b specialist exists yet.

### Gaps
- Google Scholar, Semantic Scholar, OpenAlex and IEEE Xplore were not queried directly. Coverage of IEEE-only papers (motor thermal, battery SOC, soft-sensor journals) is therefore incomplete.
- Not investigated:
  - Kelmarsh and Penmanshiel wind SCADA (Zenodo)
  - KW51 or Z24 bridge thermal lag
  - PHM 2010 milling
  - CALCE and Sandia battery protocols
  - Industrial-robot split details
  - LBNL Building 59

---

## Q1. Electric motor temperature (Paderborn PMSM): splits, test profiles, baselines incl. EWMA; does a single EWMA explain most of it?

### Takeaway
The standard published feature baseline is already a **four-span EWMA bank**, not a single EWMA. Its spans are 840 / 1320 / 3360 / 6360 samples at 2 Hz, equivalent to time constants of about 3.5 / 5.5 / 14 / 26.5 min.

With these features, a linear OLS model (81 features) reaches MSE 4.47 K² on the TNN generalisation set. The state-space TNN reaches 2.87 K², and newer neural dynamics models reach 0.91–1.07 K².

So a linear multi-decay filter bank explains much, but not all, of the variance. **No published single-EWMA versus multi-EWMA ablation exists. The answer to "does single-EWMA explain most of it?" is unknown and must be measured.**

Splits differ between the authors' own code bases. The public reference code also initialises the state from ground-truth temperatures and normalises over all profiles (two leakage modes).

### Cited Findings
- **Dataset.** Kaggle "Electric Motor Temperature", version 3, last updated 2021-04-26, license **CC BY-SA 4.0**, 300,061,411 bytes, subtitle "185 hrs recordings from a permanent magnet synchronous motor (PMSM)" — [Kaggle API metadata](https://www.kaggle.com/api/v1/datasets/view/wkirgsn/electric-motor-temperature); [dataset page](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature)
- **Test bench.** 185 h at 2 Hz from a 52 kW automotive traction PMSM on a test bench. Inputs are voltage norm, current norm and mechanical speed, with ambient and coolant temperatures as boundary. Targets are permanent magnet, stator yoke, stator tooth and stator winding temperatures — [TNN paper §III](https://arxiv.org/pdf/2103.16323)
- **Profile count.** 69 operational profiles (secondary source, profile-level 48/10/11 random split with seed 42) — [MDPI WEVJ 17(3):133, 2026](https://www.mdpi.com/2032-6653/17/3/133)
- **TNN paper protocol.** Two folds of mutually exclusive profile sets act as validation or test, plus a separate "generalization set" used for the final comparison — [TNN §III-A, Fig. 7](https://arxiv.org/pdf/2103.16323)
- **TNN Table III (generalization set; MSE in K² averaged over 4 targets, ℓ∞ in K, model size):**

  | Model | MSE (K²) | ℓ∞ (K) | Size | Features |
  |---|---:|---:|---:|---:|
  | MLP | 5.58 | 14.29 | 1444 | 81 |
  | OLS | 4.47 | 9.85 | 328 | 81 |
  | CNN | 4.43 | 15.54 | 4916 | 81 |
  | LPTN | 3.64 | 7.37 | 34 | 4 (12,810 LUT entries) |
  | TNN small | 3.18 | 5.84 | 64 | – |
  | TNN HPO | 2.87 | 6.02 | 1525 | 5 |

  Source: [TNN Table III](https://arxiv.org/pdf/2103.16323)
- **complexNDM paper.** It reproduces the same baseline rows and adds RNN 3.02, TCN 1.72, pfNDM 0.91 and complexNDM 1.07 ± 0.08 (MSE K²; complexNDM ℓ∞ 5.63 K). It states validation profile 58 and test profiles 65 and 72. Data are downsampled to 0.25 Hz. The initial state is estimated from previous temperature measurements. There is no history-length ablation — [arXiv 2511.16093 Table IV](https://arxiv.org/html/2511.16093v1)
- **Authors' deep-pmsm code (MIT license).** `'rolling_lookback': [840, 6360, 3360, 1320]`, `'valset': ['58']`, `'testset': ['65', '72']` — [deep-pmsm config.py lines 24–26](https://raw.githubusercontent.com/upb-lea/deep-pmsm/HEAD/pmsm/preprocessing/config.py)
- **Official TNN notebook.**
  - `test_profiles = [60, 62, 74]`.
  - Non-temperature inputs are divided by `data.abs().max()` over **all** profiles, test included.
  - Training and **test** states are initialised with `test_tensor[0, :, -len(target_cols):]`, i.e. the measured first-sample target temperatures.

  Source: [TNN_pytorch.ipynb](https://raw.githubusercontent.com/wkirgsn/thermal-nn/main/TNN_pytorch.ipynb); [repo](https://github.com/wkirgsn/thermal-nn)
- **Why EWMA features.** The 2020 benchmark (older 139-h data version, 7-h test set of 2 profiles, PM target only) computes the EWMA and EWMS with span s, α = 2/(s+1). It shows that an LPTN RC element is the same IIR filter as an EWMA (Eqs. 6–9). It states that incorporating these features "is inevitable" for models that assume i.i.d. data. The four-span set is optimised jointly with each model — [Kirchgässner et al. 2020/2021, §III-A, §III-B, §III-E](https://arxiv.org/pdf/2001.06246)
- **2020 benchmark Table III (PM temperature; MSE °C², R², ℓ∞, size):**

  | Model | MSE | R² | ℓ∞ | Size |
  |---|---:|---:|---:|---:|
  | k-NN | 26.10 | – | – | – |
  | RF | 16.26 | – | – | – |
  | SVR | 13.42 | – | – | – |
  | ET | 6.51 | – | – | – |
  | LPTN | 5.73 | – | – | – |
  | RNN | 3.26 | – | – | 1.9k |
  | MLP | 3.20 | – | – | 1.8k |
  | OLS | 3.10 | 0.98 | 7.47 | 109 |
  | CNN | 1.52 | 0.99 | 7.04 | 67k |

  Source: [arXiv 2001.06246 Table III](https://arxiv.org/pdf/2001.06246)
- **PCA view.** A 2-D PCA of the input features shows "no trivial relationship" between inputs and high or low magnet temperature — [2001.06246 Fig. 2](https://arxiv.org/pdf/2001.06246)
- **Recovery times differ by component.** From detuned initial conditions, the worst case recovers to a ±10 °C band in under 30 min for stator temperatures and under 45 min for the rotor. "The higher the thermal capacitance … the slower the convergence" — [TNN §III-D, Fig. 12](https://arxiv.org/pdf/2103.16323)
- **No sequence-model results.** Transformer or Mamba results on this dataset were not found (S3). An MDPI 2026 hybrid uses 600-step (300 s) windows to predict PM temperature 30 s ahead. It reports no window-length ablation — [MDPI WEVJ 2026](https://www.mdpi.com/2032-6653/17/3/133)

### Inferences
- **EWMA spans as time constants.** With α = 2/(s+1) the per-sample decay is (1 − 1/τ) with τ = (s+1)/2 samples. Spans 840 / 1320 / 3360 / 6360 give τ = 420.5 / 660.5 / 1680.5 / 3180.5 samples, i.e. 210 / 330 / 840 / 1590 s (3.5 / 5.5 / 14.0 / 26.5 min) at 2 Hz.
- **Mapping onto the project's branches.** NSMT branches use u ← (1 − 1/τ)u + I per token with τ = 4 / 8 / 16 / 32. A **100-sample (50-s) patch** maps the published spans to 4.2 / 6.6 / 16.8 / 31.8 tokens, nearly the fixed branch set.
  - Discrete half-lives ln 0.5 / ln(1 − 1/τ) = 2.41 / 5.19 / 10.74 / 21.83 tokens = 120 / 260 / 537 / 1092 s (2.0 / 4.3 / 9.0 / 18.2 min).
  - With 30-s tokens (audit Z's proposal), the branches would cover only about 2–16 min.
- **Same load and energy, different temperature.** For an LTI RC network, T(t) is an exponentially weighted sum of past losses. Two load histories with the same total energy and the same current load give different temperatures if the order differs. This is the AA "C-a·C-b high" row. A fixed multi-EWMA bank (OLS, 328 parameters) represents this exactly, so **the C-a/C-b test here is "learned mixture of fixed decays vs a fixed linear multi-EWMA regression", not "memory vs no memory".** The TNN, TCN and pfNDM advantage over OLS (2.87 / 1.72 / 0.91 vs 4.47 K²) indicates nonlinear, temperature-dependent dynamics beyond a linear filter bank.
- **Leakage-free protocol.** A fair state-estimation protocol has three parts:
  1. No ground-truth initial temperature.
  2. Train-only normalisation.
  3. One fixed test set (60/62/74 or 58/65/72) declared before training.

  The published TNN, complexNDM and notebook numbers use ground-truth initial states, so they are a different task from cold-start estimation.
- **Statistical units.** With only 2–3 test profiles, the independent unit is the profile. Window counts must not be used as n.

### Gaps
- No published single-EWMA, current-only (no EWMA) or block-shuffle-retrain result on this dataset was found.
- No measured runtime for any sequence model on the full 185 h.
- Exact profile list of the TNN "generalization set" not confirmed.

---

## Q2. Battery SOC / SOH / temperature under dynamic drive cycles: hysteresis, relaxation, multiple time constants, standard splits and baselines

### Takeaway
The Kollmeyer drive-cycle cells (Panasonic 18650PF 2018; LG 18650HG2 2020, CC BY 4.0) are the usable public SOC benchmark here. On the Panasonic data there is direct E3-type history-length evidence: LSTM SOC MAE falls from 1.303 % to 0.672 % to 0.573 % as the truncated depth in time grows from 250 to 500 to 1000 s at 10 °C.

But the SOC target is Coulomb-counted, i.e. an **order-invariant sum of current** when sampling is uniform. C-a (order) is therefore weak. The dataset suits C-b (fast and slow relaxation) and works as a negative control for "accumulation equals sum".

There is no official split, and each dataset is a single cell. NASA Random-Walk and Oxford path-dependence data offer path-dependent aging but very few independent cells.

### Cited Findings
- **LG HG2 v3.** "LG 18650HG2 Li-ion Battery Data and Example Deep Neural Network xEV SOC Estimator Script", v3, 2020-03-05, DOI 10.17632/cp3473x7xv.3, **CC BY 4.0**. One new 3 Ah cell in a thermal chamber on a Digatron tester. Includes an FNN SOC MATLAB script (50 epochs × 3 repetitions by default; 5500 epochs × 10 repetitions to reproduce the paper) — [Mendeley Data](https://data.mendeley.com/datasets/cp3473x7xv/3)
- **Panasonic 18650PF.** Kollmeyer, University of Wisconsin-Madison, 2018-06-21, DOI 10.17632/wykht8y7tg.1. Panasonic NCR18650PF, 2.9 Ah, NCA. Profiles DST, US06, FUDS, HWFET, LA92, NN and Cycle_1–4 at −20 / −10 / 0 / 10 / 25 °C. Mirror license CC BY 4.0. No split is defined — [Mendeley](https://data.mendeley.com/datasets/wykht8y7tg/1); [BSEBench HF mirror card](https://huggingface.co/datasets/bsebench-org/panasonic-kollmeyer-2018-raw)
- **Chemali et al. LSTM-RNN (IEEE TIE 65(8), 2018).** MAE 0.573 % at a fixed ambient temperature and 1.606 % on a dataset with ambient temperature rising from 10 to 25 °C — [IEEE IES award summary](https://iten.ieee-ies.org/journal-award-paper/2019/long-short-term-memory-networks-for-accurate-state-of-charge-estimation-of-li-ion-batteries/)
- **Depth-in-time comparison** (same group's patent text; Panasonic 18650 NCA cell; drive cycles HWFET, UDDS, LA92, US06 logged at 1 Hz; networks trained at 10 °C; 15,000 epochs each):

  | Ñ (s) | MAE % | RMS % | Max % |
  |---:|---:|---:|---:|
  | 250 | 1.303 | 1.670 | 5.380 |
  | 500 | 0.672 | 0.863 | 3.015 |
  | 1000 | 0.573 | 0.690 | 2.569 |

  Going from 250 to 500 roughly halves MAE; going from 500 to 1000 gives about 15 % more. From a wrong initial SOC with zero hidden state, the Ñ = 1000 net converges in under 50 s — [US11171498B2](https://patents.google.com/patent/US11171498B2/en)
- **FNN SOC estimators** on LG HG2 use voltage, current, temperature and **averaged** voltage and current. A recurrent-free net needs moving averages to supply recent history (snippet) — [MathWorks example (snippet)](https://www.mathworks.com/help/deeplearning/ug/battery-state-of-charge-estimation-simulink-deep-learning.html)
- **Fast and slow dynamics.** A second RC pair is added for concentration polarisation; one RC pair cannot capture both fast and slow dynamics (snippet) — [Polito thesis (snippet)](https://webthesis.biblio.polito.it/31936/1/tesi.pdf). Identified time constants in seconds for these cells were not found.
- **Audit Z's LG HG2 study** (not re-verified): training on LA92 and UDDS at 6 temperatures and testing on US06 / Mixed1 / Mixed2 gives about 67K-parameter LSTM MAE 1.903 % and RMSE 2.541 %. The reference SOC is current integration after full charge — [MDPI Batteries 12(9):349 (via audit Z)](https://www.mdpi.com/2313-0105/12/9/349)
- **NASA Randomized Battery Usage 1 (RW9–RW12).** Four 18650 cells with random charge and discharge currents between −4.5 A and 4.5 A in 5-min loading periods. Reference cycles run after 1,500 periods (about 5 days). Public, US government works license — [data.nasa.gov RW1](https://data.nasa.gov/dataset/randomized-battery-usage-1-random-walk). Further sets RW2–RW7 cover room temperature, variable recharge, 40 °C and low temperature with skewed distributions (snippet) — [data.gov listing (snippet)](https://catalog.data.gov/dataset/randomized-battery-usage-3-room-temperature-variable-recharge-random-walk-a58a7)
- **Oxford Path-Dependent Battery Degradation, Parts 1–3** (Raj and Howey). Part 1: 12 × NCR18650BD in 4 groups of 3 that combine cycling and calendar aging in different orders and durations. Parts 2 and 3 continue and vary the conditions (snippet) — [ORA Part 1](https://ora.ox.ac.uk/objects/uuid:de62b5d2-6154-426d-bcbb-30253ddb7d1e); [ORA Part 3](https://ora.ox.ac.uk/objects/uuid:78f66fa8-deb9-468a-86f3-63983a7391a9)
- **BMW i3 "Battery and Heating Data in Real Driving Cycles"** (TUM). 72 real drives with battery voltage, current, temperature and SoC plus heating-circuit data. IEEE DataPort login required; license field blank in results (snippet) — [IEEE DataPort (snippet)](https://ieee-dataport.org/open-access/battery-and-heating-data-real-driving-cycles)
- **BSEBench (2026)** hosts raw and harmonised mirrors (e.g. NASA RW 2014, LG HG2 WLTC). Cards say "pending validation" and make no leaderboard claims (snippet) — [bsebench-org NASA RW card (snippet)](https://huggingface.co/datasets/bsebench-org/nasa-rw-2014)
- **SNN SOC prior work exists:** a silicon-validated spiking SOC core (nBMS) and a reservoir SNN (snippet; contents not verified) — [arXiv 2609.13506 (snippet)](https://arxiv.org/pdf/2609.13506); [TUJE 2026 (snippet)](https://dergipark.org.tr/tr/pub/tuje/article/1804828)

### Inferences
- **The longer-depth gain may be mostly integration.** The depth-in-time result is history-length evidence on the same data, but the SOC label is a Coulomb count. Most of the gain from 250 to 1000 s may come from better current integration plus voltage relaxation, not from order.
  - A cumulative-current-plus-voltage-statistics regressor is the essential shortcut control.
  - Windows that start from fully charged must be avoided. From full charge, cumsum alone is the label up to efficiency and capacity terms.
- **Hysteresis.** Hysteresis (the "same input, different output" case) is weak in NCA/NMC 18650s. It is chemistry-dependent: strong in LFP (unverified here; no public LFP drive-cycle set was verified in this pass).
- **Cell temperature.** Temperature under drive cycles (in both datasets) is a cleaner C-b target than SOC, because it is a thermal RC state not generated from the input by a rule. No published temperature-estimation baseline on these files was verified.
- **Aging data.** Path-dependent aging (Oxford, NASA RW) is the domain's best natural test of order (C-a). With 4–12 cells per set, it can only be a diagnostic.

### Gaps
- CALCE (A123 LFP hysteresis, DST/FUDS/US06) and Sandia data were not fetched; license and splits unknown.
- No published LG HG2 or Panasonic split is official.
- No permutation, shuffle or single-RC versus 2RC learned-model ablation was found.

---

## Q3. Hysteresis and nonlinear system-identification benchmarks: same input, different output; official signals; RMSE tables

### Takeaway
The nonlinearbenchmark baseline paper gives the cleanest published memoryless-versus-state evidence in this domain. Its MLP FIR (inputs only, "equivalent to removing the hidden memory state") loses clearly to stateful models:
- **Cascaded Tanks:** 1.43 V versus 0.396–0.588 V
- **EMPS:** 121 mm versus 5.53 mm
- **Silverbox:** 18.9 mV versus 1.5 mV

But each benchmark has one or two test trajectories, so they serve as mechanism diagnostics, not main benchmarks.

EMPS is a pure integrator. RNN, GRU and LSTM all fail on it (≥ 74 mm) while a 3-state LTI model gets 5.53 mm. That makes it a good "accumulation needs an integrator" negative control for leaky branches.

The new MagNet Challenge 2 (transient B→H hysteresis) is the only large, recent, history-dependent physical benchmark found. Its license and test-label status are unverified.

### Cited Findings
- **Baseline paper Table 3** (simulation RMSE on the official test sets; free-run simulation where only output initial conditions are observed). Columns: SB multisine, SB arrow full, SB arrow no-extrap (mV); W-H (mV); EMPS (mm); Cascaded Tanks (V); CED test 1 / 2 (ticks/s).

  | Model | SB multisine | SB arrow full | SB no-extrap | W-H | EMPS | CT | CED 1 | CED 2 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | LTI SS | 6.96 | 14.4 | 6.58 | 43.4 | 5.53 | 0.588 | 0.224 | 0.384 |
  | pNARX | 0.640 | 2.25 | 0.571 | 27.3 | 5.17 | 0.413 | 0.10 | 0.141 |
  | MLP FIR | 18.9 | 20.2 | 15.3 | 24.8 | 121 | 1.43 | 0.122 | 0.095 |
  | RNN | 1.64 | 4.88 | 1.73 | 6.87 | 89.2 | 0.543 | 0.096 | 0.235 |
  | GRU | 1.49 | 2.80 | 0.947 | 3.97 | 220 | 0.396 | 0.286 | 0.238 |
  | LSTM | 1.50 | 2.68 | 0.960 | 4.45 | 74.1 | 0.490 | 0.303 | 0.145 |

  Source: [Champneys et al., IFAC SYSID 2024, Table 3](https://arxiv.org/pdf/2405.10779v2)
- **Table 4 state of the art:**
  - CT: grey-box 0.191 V; CT-subnet 0.306 V; DT-subnet 0.37 V
  - EMPS: dynoNet 2.64 mm; CT-subnet 4.61 mm
  - W-H: DT-subnet 0.241 mV

  Source: [Table 4](https://arxiv.org/pdf/2405.10779v2)
- **Model definitions.** "MLP FIR … is equivalent to removing the hidden 'memory' state from the recurrence relation", y_{t+1} = F(u_{t+1}, …, u_{t−nu+1}). Lags are chosen by linear-ARX AIC on a hold-out validation set (max 20). The input-lag row of Table 2 is SB 10, W-H 8, EMPS 16, CT 9, CED 10. RNN look-back and hidden size are chosen by cross-validation. State orders n_x are 2 / 6 / 4 / 2 / 3 — [§3, Tables 1–2](https://arxiv.org/pdf/2405.10779v2)
- **Platform paper.** Successor: "Benchmarking for nonlinear system identification: submission platform and baseline results", Data-Centric Engineering 2026 (snippet) — [search result (snippet)](https://arxiv.org/html/2405.10779v2)
- **EMPS:** "Due to the presence of a pure integrator in the system, the measurements are obtained in a closed-loop setting." Friction is the main nonlinearity — [EMPS page](https://www.nonlinearbenchmark.org/benchmarks/emps)
- **Cascaded Tanks:** two tanks with free outlets fed by a pump; soft plus hard (overflow) nonlinearities. Data on 4TU (doi:10.4121/12960104) — [CT page](https://www.nonlinearbenchmark.org/benchmarks/cascaded-tanks). Audit Z (not re-verified): Ts = 4 s, 1,024 estimation and 1,024 test samples, CC BY-SA 4.0 — [audit Z source](https://www.nonlinearbenchmark.org/benchmarks/cascaded-tanks)
- **Bouc-Wen:** synthetic data; hysteresis represented by the Bouc-Wen model; MATLAB required; data at doi:10.4121/12967592; not supported by dataloaders or leaderboard — [Bouc-Wen page](https://www.nonlinearbenchmark.org/benchmarks/bouc-wen)
- **Two-Story Frame:** simulated two-story shear frame with Bouc-Wen links including strength and stiffness degradation; code on GitHub (KosVla/NonlinearBoucWenFrameBenchmark), data on Zenodo 4742248 — [page](https://www.nonlinearbenchmark.org/benchmarks/two-story-frame)
- **Industrial Robot (KUKA KR300 R2500 ultra SE):** real robot; 12 states; backlash, pose-dependent inertia and temperature-dependent friction; forward and inverse dynamics tasks; data doi:10.26204/data/5 — [page](https://www.nonlinearbenchmark.org/benchmarks/industrial-robot)
- **MagNet Challenge 2 (MC2) on MagNetX.**
  - Task: reconstruct H(t) from observed B-flux history, prior H during a warm-up, and core temperature, at sampling period 62.5 ns.
  - Phase 2 materials: 3C92, 3C95, FEC007, FEC014, T37. Train/test sequences: 105/1,260; 6,758/945; 8,158/1,116; 9,536/1,242; 6,901/1,080. Test data was withheld and names anonymised during the challenge.
  - Metrics: sequence relative error (SRE) and normalised energy relative error (NERE).
  - RHINO-MAG GRU-P: average SRE 8.02 % and NERE 1.07 %, first place in the performance category.
  - The paper argues hysteresis "is essentially a hidden state" requiring recurrent memory. JA-type models drift when minor loops do not close.
  - Data license not stated.

  Source: [RHINO-MAG, arXiv 2603.29745, §I, Table IV](https://arxiv.org/html/2603.29745v1)
- **More MC2 details (snippet).** Windows are 1000 samples (62.5 µs); frequencies 50–800 kHz; random duty cycles give quasi-transient waveforms. A Prandtl–Ishlinskii-type gain-scheduled circuit is reported to beat the challenge-winning RNN on 12 of 15 materials with a tenth of the parameters — [arXiv 2611.02222 (snippet)](https://arxiv.org/pdf/2611.02222)

### Inferences
- **MLP FIR is the domain's published memoryless control.** On CT it is 2.4× worse than a 2-state LTI model and 3.6× worse than a GRU. The local input window (9 lags, about 36 s if Ts = 4 s) is insufficient, and state integration is needed (E3 for A1). Whether a leaky multi-decay bank without output feedback can reach the LTI level is open.
- **EMPS shows that integrators are hard for gated RNNs in free-run simulation.** Leaky branches with τ ≤ 32 tokens cannot represent a pure integral over long horizons either. EMPS is a principled negative control for C-b: decays bounded below 32 tokens should fail where an explicit integrator succeeds.
- **Rate-independent hysteresis is not a decay.** Bouc-Wen and MC2 hysteresis remember past extrema (wiping-out memory), which is the cleanest "same input, different output" case (A2). The NSMT leaky branches with fixed decays represent fading memory, not extremum memory. The C-a test is whether the resetting soma and attention query can build it.
  - **The MC2 warm-up supplies true H history by design**, so "initial state given" is part of the official protocol. A no-warm-up variant would be a separate task.

### Gaps
- MC2 data license, public test labels and the official warm-up length were not verified.
- No permutation or shuffle ablations were found for any sysid benchmark.
- Industrial Robot sampling rate, trajectory counts and baseline numbers not retrieved.
- Deep-SSM results on Bouc-Wen not retrieved.

---

## Q4. Building thermal / HVAC, industrial soft sensors, RUL and fatigue, and TSER tasks of this kind

### Takeaway
N-CMAPSS is the only RUL benchmark here with an open license (CC0), official development/test units, a public challenge leaderboard and published long-history models. The PHM21 winner used variable-length inputs of 8k–30k decimated steps and argued that the long-range trend matters more than within-flight perturbations.

The soft-sensor candidates have single runs or simulated batches:
- debutanizer and SRU: single plant runs;
- IndPenSim: 100 simulated batches, CC BY 4.0;
- UCI dynamic gas mixtures: two 12-h runs.

No building-thermal benchmark with a verified public split and license was found in this pass. The TSER archive's physical tasks use random 70/30 splits. Its motor-temperature task uses 30-s windows, so it is excluded.

### Cited Findings
- **N-CMAPSS dataset.** Real flight conditions (DASHlink commercial-jet recordings) drive a simulated CMAPSS engine with noise (SNR 65 dB).
  - 128 units in DS01–DS08 (10 / 9 / 15 / 10 / 10 / 10 / 10 / 54).
  - Variables: 4 scenario descriptors W, 14 sensors Xs, 14 virtual sensors, 10 health parameters θ, plus unit, cycle, flight class and health state.
  - Flights last 1–3, 3–5 or more than 5 h.
  - DS02 example split: units 2, 5, 10, 16, 18, 20 for development and 11, 14, 15 for test.
  - License **CC0 1.0**.

  Source: [Arias Chao et al., Data 6(1):5, 2021](https://www.mdpi.com/2306-5729/6/1/5)
- **PHM21 winner (Lövberg).**
  - Challenge: 90 training trajectories; 38 test engines truncated at random points; score = 0.5·RMSE + 0.5·s.
  - Top 5 scores: 3.006, 3.327, 3.651, 3.689, 4.017 (Table 1).
  - Data decimated from 1 Hz to 0.1 Hz. Sensors normalised against flight conditions with a feed-forward net trained on healthy-state data, using within-flight elapsed time as an input.
  - Variable-length input from Ll = 8,000 to Lh = 30,000 decimated steps (300k raw).
  - "Working on a coarser scale over many flight cycles is more important than working on a local scale within individual cycles."
  - The challenge text says operating conditions "relate to the degradation conditions where its history determine[s] the onset of abnormal degradation".

  Source: [PHM 2021 paper §3.1–3.2, Table 1, §4–5](https://papers.phmsociety.org/index.php/phmconf/article/download/3108/1888)
- **C-MAPSS.** Window length is confounded with sensor selection, RUL capping and normalisation across papers (snippet) — [engrXiv audit (snippet)](https://engrxiv.org/preprint/download/8145/13229/11468). A common default window is 30 cycles. One paper reports CNN 16.97 versus LSTM 14.93 RMSE on FD001 (snippet) — [arXiv 2604.27234 (snippet)](https://arxiv.org/html/2604.27234v1)
- **IndPenSim.** "Data for: Modern day monitoring and control challenges …" v2 (2019-10-08), **CC BY 4.0**, about 2.5 GB, 100 simulated batches of a 100,000-L penicillin fed-batch process including Raman spectra. Batches 1–30 follow the recipe, 31–60 are operator-controlled, 61–90 use APC with Raman, and 91–100 contain faults — [Mendeley](https://data.mendeley.com/datasets/pdnjz7zz5x/2)
  - Recent soft-sensor use (snippet): 22 accessible variables in the fed-batch phase after 24 h ([arXiv 2501.03295 (snippet)](https://arxiv.org/pdf/2501.03295)). Training on recipe batches and testing on operator, APC and fault batches ([arXiv 2607.06623 (snippet)](https://arxiv.org/pdf/2607.06623)).
- **Gas sensor array under dynamic gas mixtures (UCI #322).**
  - 16 MOX sensors (TGS-2600 / 2602 / 2610 / 2620, 4 each) sampled at 100 Hz for about 12 h per mixture (ethylene + CO, ethylene + methane).
  - Set-points change at random times every 80–120 s.
  - 4,178,504 instances; CC BY 4.0.
  - Associated paper: "Reservoir Computing compensates slow response of chemosensor arrays exposed to fast varying gas concentrations in continuous monitoring" (Sens. Actuators B 215, 2015).

  Source: [UCI #322](https://archive.ics.uci.edu/dataset/322/gas+sensor+array+under+dynamic+gas+mixtures). Numeric reservoir-computing gains were not seen.
- **Related multisensor calibration study.** Across three continuous-monitoring datasets it "confirm[s], on a much wider basis, the advantages of dynamic approaches with respect to static ones" — [De Vito et al., arXiv 1708.09175 abstract](https://arxiv.org/abs/1708.09175)
- **Debutanizer (snippet):** 2,394 records with 7 sensor measurements; butane analyser delay of about 30–75 min (or about 45 min); chronological split of the first 1,500 samples for training and the last 894 for test (ESN test NRMSE 0.06276). Formulations extend to 13 lagged dimensions — [arXiv 2406.16959 (snippet)](https://arxiv.org/pdf/2406.16959); [arXiv 2211.05979 (snippet)](https://arxiv.org/pdf/2211.05979)
- **Google Brain Ventilator (Kaggle 2021).**
  - Data come from a physical test lung driven by an open-source ventilator (snippet) — [Google AI blog (snippet)](https://ai.googleblog.com/2022/02/machine-learning-for-mechanical.html)
  - Inputs u_in, u_out, R, C; target airway pressure; 80 steps per breath (TSER Table V) — [TSER](https://ar5iv.labs.arxiv.org/html/2305.01429)
  - A widely shared feature is the per-breath cumulative sum of u_in (snippet) — [blog (snippet)](https://joatom.github.io/blog/posts/2021-11-22-vpp-seq/2021-11-22-vpp-seq.html)
  - The winner combined LSTM and CNN-Transformer models with PID matching (snippet) — [GitHub (snippet)](https://github.com/GillesVandewiele/google-brain-ventilator)
  - License not verified (Kaggle API 401).
- **CARE to Compare.** Fraunhofer IEE, Data 9:138 (2024). 95 SCADA datasets, 89 turbine-years from 36 turbines in 3 farms; 44 datasets contain labelled anomaly events before faults; v6 corrected labels (snippet) — [arXiv 2404.10320](https://arxiv.org/html/2404.10320v2); [Zenodo (snippet)](https://zenodo.org/records/14006163)
- **Building thermal.**
  - A real multi-zone commercial building, gray-box RC versus RNN (Energy and Buildings 298, 2023) (snippet) — [OSTI 2000358 (snippet)](https://www.osti.gov/biblio/2000358)
  - Thermal-GEMs (2026) uses the public ecobee dataset and simulated households. Multi-source transfer learning gives up to 63 % lower error — [arXiv 2604.16443 abstract](https://arxiv.org/abs/2604.16443)
  - No verified standard split or license.
- **Transformer thermal physics.** Example IEC 60076-7 calibration values for an ONAN unit: oil time constant 210 min, winding time constant 10 min (illustrative, site-calibrated) (snippet) — [SP Energy Networks technical note (snippet)](https://www.spenergynetworks.co.uk/userfiles/file/TechnicalNoteOnCalibrationOfIEC60076_7Model30.pdf)

### Inferences
- **N-CMAPSS: C-a and C-c.**
  - C-a: health parameters θ are latent cumulative states.
  - C-c: flight conditions W determine which sensor deviations indicate degradation. The winner's normalisation is an explicit "condition first, then read sensors" step, an analogue of a history- or context-conditioned query.
  - Strong shortcut: cycle index or elapsed life.
  - Simulated engine response limits external validity.
- **IndPenSim** offers 100 independent batches and a natural control-regime shift. Penicillin is an accumulated product, which makes it a C-a candidate, but batch time is a strong position shortcut and the data are simulated.
- **ETT reformulation.** Oil temperature is physically a load-driven thermal state with two time constants (about 10 and 210 min in the IEC example). Reformulating ETT as OT estimation from loads would be a C-b diagnostic. Three cautions:
  1. Ambient temperature is absent.
  2. Only 2 transformers.
  3. ETT is an already-tried dataset, so the AA anti-rescue rule (§4g) applies. It should be registered as a separate exploratory question, not as a rescue of E18.

### Gaps
- LBNL Building 59, BOPTEST scenario data, ecobee DYD access terms, Kelmarsh/Penmanshiel SCADA and SRU details not verified.
- PHM 2010 milling not investigated.
- No soft-sensor study with a shuffle or memoryless ablation found.

---

## Q5. Cross-cutting: published evidence that current-only, cumulative-sum, single-decay or permutation-invariant baselines fail; physical time per token; input/head changes; runtime basis

### Takeaway
Published evidence in this domain is strongest for **"memoryless/local window < state"** (CT, EMPS, Silverbox FIR; Panasonic SOC depth in time) and for **"fixed multi-decay linear filter bank ≈ strong but beatable"** (PMSM OLS + 4 EWMA spans).

No published single-decay ablation and no shuffle-retrain ablation was found for any candidate. Cumulative sum is the dominant hand-crafted feature where the target is an integral (SOC, ventilator), so those tasks are better negative controls than evidence for C-a ordering.

### Cited Findings
- **Memoryless controls (MLP FIR):**
  - CT: 1.43 V vs GRU 0.396 V
  - EMPS: 121 mm vs LTI 5.53 mm
  - SB: 18.9 vs 1.49 mV
  - W-H: 24.8 vs 3.97 mV
  - CED: 0.122 / 0.095 vs RNN 0.096 / 0.235 ticks/s

  Source: [Champneys et al. Table 3](https://arxiv.org/pdf/2405.10779v2)
- **History length:** SOC LSTM depth 250 → 500 → 1000 s gives MAE 1.303 → 0.672 → 0.573 % — [US11171498B2](https://patents.google.com/patent/US11171498B2/en)
- **Multi-EWMA linear baseline:** OLS with 81 EWMA-augmented features scores 4.47 K² against TNN 2.87 and pfNDM 0.91 K² — [TNN Table III](https://arxiv.org/pdf/2103.16323); [complexNDM Table IV](https://arxiv.org/html/2511.16093v1). In the 2020 PM-only benchmark, OLS (3.10) ≈ RNN (3.26) ≈ MLP (3.20) < CNN (1.52) — [2001.06246 Table III](https://arxiv.org/pdf/2001.06246)
- **Long context in RUL:** the variable-length long-context design won PHM21; no fixed-window ablation was reported — [Lövberg 2021](https://papers.phmsociety.org/index.php/phmconf/article/download/3108/1888)
- **NSMT branch update** (project code): `decay = 1.0 - 1.0 / tau`, `H = decay * V + (1.0/tau) * pre` — local file `NSMT/neorecall_v2/forecasting/tier1_analysis.py` lines 55–61 (repository code, not a web source)

### Inferences

**Physical time per token.** Discrete half-life is ln 0.5 / ln(1 − 1/τ) = 2.41 / 5.19 / 10.74 / 21.83 tokens for τ = 4 / 8 / 16 / 32.

| Candidate | Raw rate | Proposed patch = stride | Tokens N | Window | Branch half-lives (physical) | Domain time constants |
|---|---|---|---:|---|---|---|
| PMSM | 2 Hz | 100 samples = 50 s | 96 | 80 min | 2.0 / 4.3 / 9.0 / 18.2 min | EWMA τ 3.5 / 5.5 / 14 / 26.5 min; recovery < 30 min (stator), < 45 min (rotor) |
| Kollmeyer SOC / temperature | 1 Hz (logged; cycler 10 Hz) | 10 samples = 10 s | 100 | 1000 s | 24 / 52 / 107 / 218 s | LSTM depth gains saturate 500–1000 s; RC values unverified |
| MagNet MC2 | 16 MHz (62.5 ns) | 10 samples = 0.625 µs | 100 | 62.5 µs | 1.5 / 3.2 / 6.7 / 13.6 µs | switching periods 1.25–20 µs (800–50 kHz) |
| N-CMAPSS | 1 Hz → 0.1 Hz | option A: 360 samples = 1 h; option B: 1 token = 1 flight (resampled) | 96 | 96 h (A) or 96 flights (B) | 2.4 / 5.2 / 10.7 / 21.8 h or flights | degradation over tens of flights; flights 1–7 h |
| Cascaded Tanks | 0.25 Hz (audit Z) | 4 samples = 16 s | 64 | 17 min | 39 / 83 / 172 / 349 s | tank dynamics (values not retrieved) |

**Non-overlapping history lags for diagnostics.** Use token bins [0, 4), [4, 8), [8, 16), [16, 32), [32, N). For PMSM these are 0–3.3, 3.3–6.7, 6.7–13.3, 13.3–26.7 and 26.7–80 min.

**Input and head changes.** All candidates are multivariate regression with exogenous inputs. The current ETT wrapper is channel-independent forecasting. Required changes:
- a multivariate input (channel-mixing patch embedding);
- a regression head emitting per-token targets: 4 temperatures (PMSM), 1 SOC (battery), H(t) per sample (MC2), or RUL at sequence end (N-CMAPSS);
- causal masking of attention, if per-token outputs must be causal estimates;
- the same inputs fed to all controls.

**Runtime basis.** No measured runtime exists, so only data size can be given:
- PMSM: 185 h × 7,200 samples/h ≈ 1.33 M rows ≈ 13.3k 50-s tokens. 96-token windows at 1-token stride give at most about 6.8k windows (13,320 − 69 × 95). There are fewer if profiles shorter than 80 min are dropped or padded. Token count matches existing ETT-scale runs.
- MC2 phase 2: 31,458 training and 5,643 test sequences (sum of Table IV counts), each about 1,000 samples.
- N-CMAPSS: about 90 M rows at 1 Hz, as computed by the fetch tool from MDPI Table 2 sizes (unverified).

A smoke test on one GPU is needed before any time claim (AA M7).

### Gaps
- No single-EWMA, single-RC or block-shuffle ablation in any source.
- Runtime numbers are not available from the literature for an architecture comparable to NSMT.

---

## Q6. Full AA per-candidate templates (output 3): Eligible or Pending candidates scoring ≥ 50

### Takeaway
Four candidates qualify:
- **Paderborn PMSM:** Eligible, 60, C-b-leaning auxiliary
- **N-CMAPSS:** Eligible, 54
- **Kollmeyer drive-cycle cells:** Pending, 51
- **MagNet MC2:** Pending, 51

Cascaded Tanks (57) is Diagnostic only, so it has no full template. Its key facts are in Q3.

### Cited Findings
All facts in the templates below are cited in Q1–Q5. Template field values are my structured restatement. Computed items are marked "(calc.)".

#### T1. Paderborn PMSM: Electric Motor Temperature

```text
Dataset / version: Kaggle wkirgsn/electric-motor-temperature, v3 (updated 2021-04-26), measures_v2.csv
Primary task and target: continuous estimation of permanent magnet, stator yoke, stator tooth and stator winding temperatures from u_d, u_q, i_d, i_q, speed, torque, coolant and ambient temperature
Official dataset URL: https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature
Original benchmark paper URL: https://arxiv.org/pdf/2001.06246 (2020/2021 benchmark); https://arxiv.org/pdf/2103.16323 (TNN, EAAI 2023)
Official baseline code URL: https://github.com/wkirgsn/thermal-nn (MIT); https://github.com/upb-lea/deep-pmsm (MIT)
License and access status: CC BY-SA 4.0 (Kaggle API metadata); free Kaggle download

Signal modality and sampling frequency: test-bench electrical/mechanical signals and thermocouple/telemetry temperatures, 2 Hz
Number of subjects / profiles / sessions: one 52 kW motor; 69 profiles (secondary source, unverified)
Recording length distribution: 185 h total; 1–6 h per session per audit Z (not re-verified)
Standard train / validation / test split: no single standard. TNN notebook test = 60/62/74; deep-pmsm and complexNDM val = 58, test = 65/72; TNN paper uses 2 folds plus a "generalization set"
Independent statistical unit: measurement profile (2–3 test profiles)
Published metrics and baseline scores: MSE (K^2) and l_inf (K). Generalization set: OLS(4 EWMA spans) 4.47, MLP 5.58, CNN 4.43, LPTN 3.64, TNN 3.18 / 2.87, RNN 3.02, TCN 1.72, pfNDM 0.91, complexNDM 1.07 +/- 0.08

C-a hypothesis and supporting evidence: under equal current load and equal recent energy, temperature differs by load order (RC convolution); E2 physics (LPTN = IIR/EWMA, 2001.06246 Sec. III-B); no order-shuffle evidence
C-b hypothesis and supporting evidence: components with different thermal capacitances need different decays (recovery < 30 min stator vs < 45 min rotor, TNN Fig. 12); the 4-span EWMA bank is the standard feature set; no single-span control published (E2)
C-c hypothesis and supporting evidence: thermal state may change which input (coolant vs electrical losses) dominates; E1 only
Strongest likely shortcut: fixed linear multi-EWMA regression (OLS, 328 parameters); ground-truth initial temperature (notebook); coolant temperature tracking stator temperature
Strongest competing model: pfNDM (0.91 K^2) / TCN (1.72) / TNN (2.87) with ground-truth init; for cold start, TNN with ambient-temperature init
Evidence from context-length or shuffle ablations: none published; initial-condition recovery time (TNN Sec. III-D) is the only history-length-type evidence

Proposed patch length / stride / token count: 100 / 100 / 96 (calc.)
Physical duration per token: 50 s; window 80 min (calc.)
Branch half-lives in physical units: 2.0 / 4.3 / 9.0 / 18.2 min (calc.; tau = 4/8/16/32 tokens = 4.2/6.6/16.8/31.8-token equivalents of the published spans)
Non-overlapping history lags: 0–3.3, 3.3–6.7, 6.7–13.3, 13.3–26.7, 26.7–80 min (calc.)
Required input and head changes: multivariate channel-mixing patch input; 4-output per-token regression head; causal attention mask; train-only normalisation; no ground-truth initial state
Estimated runtime / memory and basis: about 1.33 M rows, at most about 6.8k 96-token windows at 1-token stride (calc.); no measured runtime; smoke test needed

Training-free diagnostics:
  (i) OLS on current-only features vs 1 EWMA (validation-selected span) vs 4 EWMA spans, with train-only normalisation and no initial state
  (ii) cumulative-loss (sum of i_s^2) regression
  (iii) matched pairs with similar current inputs and similar recent energy but different 30–80-min history; measure the temperature spread
  (iv) per-target best single span
Low-cost screening models: AA Stage-1 list. Local-only (last 1–2 tokens) MLP; full-window position-aware Transformer; small GRU; block-shuffle retrain; pooling + local suffix; OLS with 1 vs 4 EWMA spans; TNN (official code) with ambient init
Primary falsification condition: a validation-selected single-EWMA OLS is within 3 % MSE of 4-EWMA OLS and of the full model, or the full model does not beat 4-EWMA OLS by >= 3 % on the pre-declared test profiles
Failure statement: "Multiple decay functions were available to the model, but their predictive advantage over matched homogeneous alternatives was not established."

Eligibility status: Eligible (M1–M3 verified; M4 E2; M7 small data)
A / B / C / D scores: A 17 (7/7/3), B 14 (9/5), C 5 (2/3), D 24 (8/2/4/5/5)
Total score and evidence level: 60; E2 (split and code E3)
Unverified items: profile count 69; TNN generalization-set profile IDs; session length distribution; runtime
```

#### T2. N-CMAPSS

```text
Dataset / version: N-CMAPSS (NASA PCoE), Arias Chao et al. 2021
Primary task and target: remaining useful life in flight cycles (PHM21 challenge); secondary latent target: health parameters theta (provided)
Official dataset URL: https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/ (as given in the paper)
Original benchmark paper URL: https://www.mdpi.com/2306-5729/6/1/5
Official baseline code URL: none verified; PHM21 winner description at https://papers.phmsociety.org/index.php/phmconf/article/download/3108/1888
License and access status: CC0 1.0 (paper)

Signal modality and sampling frequency: 4 flight descriptors + 14 sensor channels at 1 Hz (winner decimated to 0.1 Hz)
Number of subjects / profiles / sessions: 128 units in 8 sub-datasets
Recording length distribution: flights 1–3 / 3–5 / >5 h; sub-dataset sizes 6.5–35.6 M rows
Standard train / validation / test split: per-subset development/test units (DS02: 2,5,10,16,18,20 / 11,14,15); PHM21: 90 training trajectories, 38 truncated test engines
Independent statistical unit: engine unit
Published metrics and baseline scores: PHM21 score 0.5*RMSE + 0.5*s; top-5 scores 3.006–4.017

C-a hypothesis and supporting evidence: latent degradation accumulates; the challenge text says history determines the onset of abnormal degradation (E2)
C-b hypothesis and supporting evidence: slow degradation vs within-flight transients; the winner states the coarse multi-cycle trend matters more (E2)
C-c hypothesis and supporting evidence: flight conditions W determine expected sensor values; the winner normalises sensors against W before reading degradation (E2)
Strongest likely shortcut: cycle index / elapsed life; flight class; per-unit end-of-life similarity
Strongest competing model: PHM21 winner (dilated CNN, variable length 8k–30k decimated steps)
Evidence from context-length or shuffle ablations: none published (winner's statement only)

Proposed patch length / stride / token count: option A 360 samples (1 h at 0.1 Hz) x 96 tokens; option B one token per flight (resampled), 96 tokens (calc.)
Physical duration per token: 1 h (A) / 1 flight (B)
Branch half-lives in physical units: 2.4 / 5.2 / 10.7 / 21.8 h (A) or flights (B) (calc.)
Non-overlapping history lags: tokens [0,4), [4,8), [8,16), [16,32), [32,96)
Required input and head changes: multivariate input with W as context channels; scalar RUL head at sequence end (or per token); flight-boundary handling
Estimated runtime / memory and basis: about 90 M raw rows (calc. from listed sizes, unverified); decimation required; no measured runtime

Training-free diagnostics: RUL vs cycle index only; condition-normalised residuals vs RUL; matched units at equal cycle index with different flight-class history
Low-cost screening models: cycle-index regression; last-flight-only model; pooled residual statistics; small GRU over flight summaries; block-shuffle of flight order
Primary falsification condition: the full model does not beat the cycle-index + last-flight-residual regression by >= 3 % RMSE on test units
Failure statement: V1 failure sentence (AA Sec. 4g)

Eligibility status: Eligible (auxiliary; simulated engine response)
A / B / C / D scores: A 15 (6/6/3), B 8 (6/2), C 8 (5/3), D 23 (9/3/3/3/5)
Total score and evidence level: 54; E2 (split E3)
Unverified items: PHM21 test-label availability; dev/test units of the other DS; total size
```

#### T3. Kollmeyer drive-cycle cells (LG 18650HG2 v3; Panasonic 18650PF v1)

```text
Dataset / version: LG HG2 v3 (DOI 10.17632/cp3473x7xv.3); Panasonic 18650PF v1 (DOI 10.17632/wykht8y7tg.1)
Primary task and target: SOC (Coulomb-counted reference); secondary: cell temperature
Official dataset URL: https://data.mendeley.com/datasets/cp3473x7xv/3 ; https://data.mendeley.com/datasets/wykht8y7tg/1
Original benchmark paper URL: Chemali et al., IEEE TIE 2018 (summary: https://iten.ieee-ies.org/journal-award-paper/2019/long-short-term-memory-networks-for-accurate-state-of-charge-estimation-of-li-ion-batteries/)
Official baseline code URL: MATLAB FNN script inside LG HG2 v3
License and access status: CC BY 4.0 (LG HG2 verified); Panasonic CC BY 4.0 per mirror

Signal modality and sampling frequency: voltage, current, temperature; 1 Hz logged (cycler 10 Hz) per the Panasonic patent text
Number of subjects / profiles / sessions: one cell per dataset; Panasonic: 10 profiles x 5 temperatures
Recording length distribution: not verified
Standard train / validation / test split: none official; published cycle-wise splits (e.g. LA92/UDDS train, US06/Mixed test; via audit Z)
Independent statistical unit: drive cycle x temperature (single cell)
Published metrics and baseline scores: MAE / RMSE %SOC; LSTM 0.573 % (fixed ambient), 1.606 % (varying ambient); depth 250/500/1000 s: 1.303/0.672/0.573 %

C-a hypothesis and supporting evidence: weak for the SOC target (order-invariant Coulomb sum); voltage relaxation is path-dependent (E2)
C-b hypothesis and supporting evidence: fast and slow polarisation (2RC; one RC cannot capture both) (E2, snippet); depth gain saturates 500–1000 s (E3 for history length)
C-c hypothesis and supporting evidence: temperature-dependent dynamics (E1)
Strongest likely shortcut: cumulative current since window start; time since start of cycle; window start at full charge
Strongest competing model: LSTM (Chemali), FNN with averaged V/I
Evidence from context-length or shuffle ablations: depth-in-time table (patent); no shuffle

Proposed patch length / stride / token count: 10 / 10 / 100 (calc.)
Physical duration per token: 10 s; window 1000 s
Branch half-lives in physical units: 24 / 52 / 107 / 218 s (calc.)
Non-overlapping history lags: 0–40, 40–80, 80–160, 160–320, 320–1000 s
Required input and head changes: 3-channel multivariate input; per-token SOC/temperature regression head; random window starts (not at full charge); no initial SOC
Estimated runtime / memory and basis: small (single-cell files); not measured

Training-free diagnostics: SOC vs cumulative-current regression within random-start windows; OCV-lookup from rest periods; matched windows with equal current history sum but different order
Low-cost screening models: current-only V/I/T MLP; V/I/T + cumsum(I); single-EWMA vs multi-EWMA of V and I; small GRU; 1RC vs 2RC ECM + EKF
Primary falsification condition: the full model does not beat cumsum + multi-EWMA regression by >= 3 % MAE on held-out cycles
Failure statement: V2 failure sentence (AA Sec. 4g)

Eligibility status: Pending (no official split; single cell; Panasonic license mirror-only)
A / B / C / D scores: A 15 (9/3/3), B 11 (7/4), C 5 (2/3), D 20 (5/1/4/5/5)
Total score and evidence level: 51; E2 (A1 E3)
Unverified items: sampling and recording lengths; exact SOC label computation for Panasonic; RC constants
```

#### T4. MagNet Challenge 2 / MagNetX (transient hysteresis)

```text
Dataset / version: MagNetX (MC2, 2025–2026)
Primary task and target: H(t) from B(t) and temperature after a warm-up with known H
Official dataset URL: not verified (referenced via MagNetX)
Original benchmark paper URL: RHINO-MAG https://arxiv.org/html/2603.29745v1 (official challenge paper not retrieved)
Official baseline code URL: not verified
License and access status: not stated (unverified)

Signal modality and sampling frequency: B, H, temperature at 62.5 ns (16 MHz)
Number of subjects / profiles / sessions: 10 phase-1 materials + 5 phase-2 materials; thousands of sequences per material
Recording length distribution: about 1000 samples per sequence (snippet)
Standard train / validation / test split: phase-2 train/test per material (e.g. FEC014 9,536 / 1,242); test withheld during the challenge
Independent statistical unit: material (and sequence)
Published metrics and baseline scores: SRE / NERE; RHINO-MAG GRU-P average 8.02 % / 1.07 %

C-a hypothesis and supporting evidence: hysteresis is a hidden state; minor loops (E2)
C-b hypothesis and supporting evidence: rate-dependent effects across 50–800 kHz (E1)
C-c hypothesis and supporting evidence: material/temperature-conditioned response (E1)
Strongest likely shortcut: warm-up H as an initial state; B-H phase shift; Prandtl–Ishlinskii operator models
Strongest competing model: GRU-P; gain-scheduled equivalent circuit (reported better on 12/15 materials, snippet)
Evidence from context-length or shuffle ablations: none (arbitrary warm-up supported, no ablation)

Proposed patch length / stride / token count: 10 / 10 / 100 (calc.)
Physical duration per token: 0.625 µs
Branch half-lives in physical units: 1.5 / 3.2 / 6.7 / 13.6 µs (calc.)
Non-overlapping history lags: 0–2.5, 2.5–5, 5–10, 10–20, 20–62.5 µs
Required input and head changes: 2–3 channel input; per-sample (or per-token upsampled) H regression head; warm-up handling identical for all controls
Estimated runtime / memory and basis: 31,458 phase-2 training + 5,643 test sequences x about 1000 samples (calc. from RHINO-MAG Table IV); not measured

Training-free diagnostics: same-B-window pairs with different preceding extrema; linear B→H fit residuals
Low-cost screening models: local-window MLP; GRU; Preisach/PI model; block-shuffle; no-warm-up variant
Primary falsification condition: no advantage over a local-window + warm-up-statistics model or the PI model
Failure statement: V1 failure sentence

Eligibility status: Pending (license, test labels)
A / B / C / D scores: A 19 (7/9/3), B 6 (4/2), C 6 (3/3), D 20 (6/3/4/4/3)
Total score and evidence level: 51; E2
Unverified items: license; official URLs; warm-up length; public test labels; other teams' scores
```

### Inferences
- **For C-b:** PMSM is the best candidate in this domain. Its existing literature literally uses a hand-chosen 4-decay bank whose time constants match NSMT's τ = 4 / 8 / 16 / 32 at 50-s tokens. Whether learned use of the bank beats the linear bank, and whether one decay suffices, is untested.
- **For C-a:** Cascaded Tanks / EMPS (memoryless control, diagnostic) and MC2 (hysteresis, if the license clears) are the domain's best options. Battery SOC should serve as a negative control for "accumulation = order-invariant sum".
- **For C-c:** this domain is weak. N-CMAPSS's condition-dependent sensor reading is the closest analogue.

### Gaps
- A Stage-0 single-versus-multi EWMA diagnostic on PMSM is the cheapest step that could raise B2 to E3 and qualify PMSM as a C-b specialist (B ≥ 16).
- MC2 license and data access must be confirmed before any use.
