# Environment, energy and traffic: continuous-valued tasks whose targets need ordered, accumulated or multi-timescale history (hydrology, weather / air quality, energy, traffic, forecasting suites)

Search date: 2026-12-16. Fixed search question (AA §4.0): *"Find continuous-valued time-series tasks in which locally similar observations require different predictions because of the ordered, accumulated, or selectively relevant history that precedes them, with established public benchmarks and feasible evaluation costs."*

Scope rules applied: rubric, evidence levels E0–E3 and categories from `/home/yschoi/codex_audit_qa16_20261215/AA/out_contrib_AA.md` lines 784–1379; scores use literature and data structure only (no NSMT results, consistent with AA §4g "no dataset / length / bias search to rescue the structure"; E18 ETTh2 failure is untouched). Every number below carries a URL; items I could not open are marked **unverified**. "Inference" marks my own reasoning or arithmetic.

Notation used throughout. Token-branch half-lives assume the non-resetting branch decays by a factor (1 − 1/τ) per token step. This is inferred from the project log statement that τ = 16 "reaches 50.83 % in 11 steps" (1 − 0.9375^11 = 0.5083). Half-life in tokens = ln 0.5 / ln(1 − 1/τ): τ = 4 → 2.41, τ = 8 → 5.19, τ = 16 → 10.74, τ = 32 → 21.83 tokens (inference, arithmetic).

---

## 1. Hydrology: CAMELS family, Caravan, LamaH, snow, groundwater, soil moisture

### Takeaway
Large-sample rainfall–runoff *simulation* (same-day streamflow from meteorological forcings only, no observed streamflow input) is the best-documented public task in this domain where the target physically depends on accumulated hidden storages (soil, snow, groundwater) with timescales from days to months. It has official splits, strong published baselines, and some history-length evidence. However: (i) published sequence-length gains beyond ~100–270 days are tiny at full data; (ii) older inputs can be coarse-grained (daily → weekly) without loss, which weakens a fine-order (C-a order) claim; (iii) static catchment attributes and seasonality are strong shortcuts; (iv) no time-step shuffle-retraining study was found. Snow-water-equivalent estimation and groundwater-head simulation are physically strong C-a / C-b tasks, but each has a weaker standard-benchmark status. Variants that feed lagged observed streamflow are dominated by persistence and should not be used for C-a.

### Cited Findings

**Task definitions: simulation (nowcasting from meteorology) vs forecasting**
- Kratzert et al. 2019 (EA-LSTM, HESS 23:5089). Daily streamflow from basin-averaged Maurer forcings (precipitation, min/max temperature, shortwave radiation, vapour pressure) plus 27 static attributes, run sequence-to-value with 270 daily steps (269 preceding days + target day). The inputs contain no observed discharge. Training period 1 Oct 1999–30 Sep 2008; evaluation ("validation") period 1 Oct 1989–30 Sep 1999 (earlier than training). 531 basins, of which 447 are used for the benchmark comparison. — [HESS 23:5089, §2–3](https://hess.copernicus.org/articles/23/5089/2019/)
- Kratzert 2019 Table 2, median NSE on 531 basins (single model ± SD / 8-member ensemble):
  - LSTM without static inputs: 0.60 ± 0.005 / 0.65 (MSE loss); 0.59 ± 0.008 / 0.64 (NSE* loss).
  - LSTM with static inputs: 0.73 ± 0.003 / 0.76 (MSE); 0.73 ± 0.002 / 0.76 (NSE*).
  - EA-LSTM: 0.71 ± 0.005 / 0.74 (both losses).
  — [Kratzert 2019 PDF, Table 2](https://hess.copernicus.org/articles/23/5089/2019/hess-23-5089-2019.pdf)
- Kratzert 2019 Table 3, median NSE on the 447 common basins:
  - EA-LSTM single 0.714, ensemble 0.742; LSTM single 0.731, ensemble 0.758.
  - SAC-SMA 0.603; VIC (basin) 0.551; VIC (CONUS) 0.307; mHM (basin) 0.666; mHM (CONUS) 0.527.
  - HBV lower benchmark (ensemble of 1000 uncalibrated runs) 0.416; HBV upper (100 calibrated) 0.676.
  - FUSE 900 / 902 / 904: 0.639 / 0.650 / 0.622.
  — [Kratzert 2019 PDF, Table 3](https://hess.copernicus.org/articles/23/5089/2019/hess-23-5089-2019.pdf)
- Code and data: [Zenodo 10.5281/zenodo.3530884](https://doi.org/10.5281/zenodo.3530884) and [github.com/kratzert/ealstm_regional_modeling](https://github.com/kratzert/ealstm_regional_modeling) — [Kratzert 2019 PDF, code availability](https://hess.copernicus.org/articles/23/5089/2019/hess-23-5089-2019.pdf)
- CAMELS (US) data:
  - 671 HCDN-2009 basins; Daymet, NLDAS and Maurer forcings (Maurer runs only through 2008); USGS streamflow; SAC-SMA + SNOW-17 outputs; record 1980-01-01 to 2014-12-31.
  - License "Creative Commons Attribution 4.0 International"; no access constraints listed.
  - DOIs: [10.5065/D6MW2F4D](https://doi.org/10.5065/D6MW2F4D) (time series) and [10.5065/D6G73C3Q](https://doi.org/10.5065/D6G73C3Q) (attributes).
  — [UCAR/NCAR GDEX CAMELS page](https://data.ucar.edu/dataset/camels-catchment-attributes-and-meteorology-for-large-sample-studies)
- Forecasting with observed streamflow (autoregression) is a different task, and persistence dominates it:
  - Nearing et al. 2022 (CAMELS, 531 basins, 365-day sequences): median NSE rises from 0.796 (simulation LSTM) to 0.879 with 1-day-lagged observed streamflow (AR), about +10 %; data assimilation gives about +8 %.
  - The AR lags tested were 1, 2, 4, 8 and 10 days. An AR model with all lagged data withheld performs similarly to the simulation model.
  — [HESS 26:5493, §2.2, §3.1–3.2, Table 2](https://hess.copernicus.org/articles/26/5493/2022/hess-26-5493-2022.html)
- Liu et al. 2025 benchmark of 11 architectures:
  - The "regression" task is simulation with a fixed 365-day input.
  - The "forecasting" task uses lagged observations. The authors state the 1-day case is simplest "because high performance can be achieved by simply setting the forecast equal to the previous day's runoff".
  - For LSTM, KGE falls from 0.15 at a 7-day horizon to −0.03 at 30 days. Pyraformer reaches KGE 0.32 at 7 days.
  — [HESS 29:6811, §2.4, §3.2](https://hess.copernicus.org/articles/29/6811/2025/hess-29-6811-2025.pdf)

**Published sequence-length / memory evidence**
- Gauch, Mai & Lin, "The Proper Care and Feeding of CAMELS" (arXiv 1911.07249v3, Aug 2020): EA-LSTM input length k ∈ {10, 30, 100, 270, 365} days; XGBoost k ∈ {10, 30, 100}. — [arXiv 1911.07249, §2.2.1](https://arxiv.org/pdf/1911.07249)
  - Table 1A: the best EA-LSTM k grows with data size. With 531 basins it is 270 / 365 / 365 for 3 / 6 / 9 training years. XGBoost's best k stays at 30.
  - Table 1B: the gain of the best k over the next-shorter k on 531 basins is only +0.007 / +0.005 / +0.001 median NSE. On 265 basins it is +0.017 / +0.005 / +0.002.
  - Test period Oct 1989–Sep 1999, same as Kratzert 2019.
  — [arXiv 1911.07249, Table 1](https://arxiv.org/pdf/1911.07249)
  - Table 2 (9 years, 531 basins): median NSE EA-LSTM 0.74 vs XGBoost 0.66, where XGBoost is limited to a flattened ≤30-day window plus static attributes. — [arXiv 1911.07249, Table 2](https://arxiv.org/pdf/1911.07249)
  - Journal publication (Environmental Modelling & Software 2021): **unverified** in this session.
- Kratzert et al. 2019, "NeuralHydrology – Interpreting LSTMs in Hydrology" (2 basins, 365-day input, integrated gradients):
  - Snow basin A: the window of past days that influences the output is ~10–20 days in summer and grows to a plateau of ~140–150 days through winter and snowmelt.
  - Rain basin B: ~10–15 days in the dry summer, with a median maximum of ~120 days in the wet season.
  - Some memory cells correlate (ρ > 0.5) with SAC-SMA upper/lower-zone storage and with SWE.
  — [ar5iv 1903.07903, Figs. 3–4](https://ar5iv.arxiv.org/html/1903.07903)
- Acuña Espinoza et al. 2025 (MF-LSTM), hourly streamflow, 516 CAMELS-US basins:
  - Split: train 1 Oct 1990–30 Sep 2003, validation 2003–2008, test 1 Oct 2008–30 Sep 2018.
  - Inputs: one year in which only the last 14 days (336 h) are hourly and the older 351 days are daily blocks, i.e. 687 steps instead of 8760.
  - All variants (MTS-LSTM, sMTS-LSTM, MF-LSTM, and a naive hourly LSTM with 4320 h input) reach median NSE 0.75.
  - Weekly–daily–hourly coarsening (182 d weekly + 169 d daily + 14 d hourly) gives median NSE 0.72 vs 0.71 (mean of 10 ensemble-member medians) for daily–hourly.
  - Rationale quoted: "the importance of the temporal distribution of inputs diminishes the further back in time we look".
  - Compute: the naive hourly model is ~5× slower; training MF-LSTM took ~7 h on a Tesla V100.
  — [HESS 29:1749, §1, §2.1, §3.1–3.2, Fig. C1](https://hess.copernicus.org/articles/29/1749/2025/hess-29-1749-2025.pdf)
- An EGU24 presentation reportedly found a 3-year input outperforming 1 year in regional models (search snippet only, **unverified**). — [EGU24-571 slides](https://presentations.copernicus.org/EGU24/EGU24-571_presentation.pdf)

**State representation inside LSTMs (C-a / C-b mechanism evidence)**
- Lees et al. 2022, CAMELS-GB, 669 catchments, 365-day input. A linear probe (elastic net) on the 64-dim cell state against ERA5-Land soil water layers 1–4 gives median correlations 0.85 / 0.90 / 0.89 / 0.77. Controls:
  - Spatial shuffle: 0.72 / 0.76 / 0.76 / 0.68.
  - 180-day time shift: 0.39 / 0.26 / 0.63 / 0.50.
  - Snow-depth probe (33 catchments with >5 % snow): median r = 0.84.
  - The probe captures anomalies rather than absolute values.
  - My reading tool flagged that the abstract's "R² > 0.8" phrasing does not match the correlation values in §3.1 (**unverified** discrepancy).
  — [HESS 26:3079, §3.1–3.2, App. A](https://hess.copernicus.org/articles/26/3079/2022/)
- Liu et al. (J. Hydrol. 2024, arXiv 2306.12384): a vanilla Transformer "is not competitive" with LSTM on CAMELS. A recurrence-free variant matched LSTM's KGE. The authors attribute the lack of advantage to "the Markovian nature of the hydrologic prediction problem". Exact numbers not obtained. — [arXiv 2306.12384 abstract](https://arxiv.org/abs/2306.12384)
- Liu et al. 2025, simulation with 365-day input:
  - LSTM KGE 0.80 (CAMELS), 0.75 (global streamflow), 0.71 (ISMN soil moisture). Crossformer is second on CAMELS, 0.07 behind.
  - On the SWE dataset, the Non-stationary Transformer is slightly better (KGE 0.88).
  - SWE split: train 2001–2015, test 2016–2019. ISMN split: train 2017–2020, test 2015-04 to 2016-12.
  — [HESS 29:6811, Table 1, §3.1](https://hess.copernicus.org/articles/29/6811/2025/hess-29-6811-2025.pdf)

**CAMELS-GB benchmark**
- Lees et al. 2021:
  - Train 1988–1997, validation 1975–1980, test 1998–2008; 365-day input (P, PET, T) + 21 static attributes; 669 catchments (518 for the national comparison).
  - Median test NSE: LSTM ensemble 0.88, EA-LSTM 0.86. The four conceptual models are lower by 0.07 (SACRAMENTO), 0.09 (ARNOVIC), 0.10 (PRMS) and 0.10 (TOPMODEL).
  - The LSTM is weakest in south-east England in summer, where the authors hypothesise unmodelled chalk aquifers, groundwater, abstractions and percolation.
  - Predictions on [Zenodo 4555819](https://zenodo.org/record/4555819).
  — [HESS 25:5517](https://hess.copernicus.org/articles/25/5517/2021/hess-25-5517-2021.html)

**Caravan and LamaH-CE**
- Caravan (Kratzert et al. 2023, Sci. Data):
  - 6,830 catchments from CAMELS-US 482, CAMELS-AUS 150, CAMELS-BR 376, CAMELS-CL 314, CAMELS-GB 408, HYSETS 4,621 and LamaH-CE 479.
  - Daily 1981–2020, median record 31 years. ERA5-Land forcings aggregated to local-time days; ERA5-Land soil-moisture layers and SWE included as state variables.
  - The authors state all data are openly licensed. The paper reports no LSTM baseline scores. ERA5-Land is generally less accurate than local forcings.
  — [PMC9887008](https://pmc.ncbi.nlm.nih.gov/articles/PMC9887008/)
- The GRDC-Caravan extension is CC BY 4.0 (search snippet). — [ESSD 17:4613](https://essd.copernicus.org/articles/17/4613/2025/essd-17-4613-2025.pdf)
- LamaH-CE: 859 gauged basins in Central Europe, daily and hourly series with quality flags. Licensed CC BY-SA 4.0 per earlier Zenodo records; the v1.0 page license text was not seen. Exceptions: water-quality data is non-commercial, and Czech runoff may not be used for operational warning. Search snippet only, **partly unverified**. — [Zenodo 4525244](https://zenodo.org/record/4525244); [ESSD 13:4529](https://essd.copernicus.org/articles/13/4529/2021/)

**Groundwater**
- GEMS-GER (Ohmer et al., ESSD 2026):
  - 3,207 wells, weekly (Monday-aligned) heads, 1991–2022.
  - Forcings: HYRAS (precipitation, temperature, humidity, evapotranspiration, soil moisture, soil temperature) and ERA5-Land (SWE, snowfall, snowmelt, surface/subsurface runoff). More than 50 static features.
  - Temporal split: train 1991–2007, validation 2008–2012, test 2013–2022, same wells. Input length 52 weeks for all models.
  - Median NSE (Table 3): single-well CNN 0.52 (52 % of wells > 0.5); global LSTM, dynamic only 0.44; global LSTM, dynamic + static 0.50.
  - The authors say 52 weeks "may be too short" for thick unsaturated zones and deep confined aquifers.
  - Data: [Zenodo 15530171](https://doi.org/10.5281/zenodo.15530171); code: [Zenodo 17855212](https://doi.org/10.5281/zenodo.17855212). The data license is not named in the article text (**unverified**).
  — [ESSD 18:77](https://essd.copernicus.org/articles/18/77/2026/)
- 2022 Groundwater Time Series Modelling Challenge (Collenteur et al., HESS 2024):
  - Four wells (NL, DE, SE, US), about 15 years of calibration heads, about 4–5 years of organiser-held validation. Daily stresses start ~10 years before the heads.
  - 15 teams: 3 lumped-parameter (e.g., Pastas / HydroSight response functions), 4 ML, 8 DL.
  - "Lumped-parameter models generally performed as well as artificial intelligence models." Average NSE fell from ~0.80 in calibration to 0.64 in validation (0.72 without Sweden).
  - Data and code: [Zenodo 10438290](https://doi.org/10.5281/zenodo.10438290).
  — [HESS 28:5193, abstract, §4.1](https://hess.copernicus.org/articles/28/5193/2024/hess-28-5193-2024.html)
- Challenge rules: "the groundwater time series may not be model inputs" (a pure simulation task). The repository is GPL-3.0; the data-file license is not stated. — [github.com/gwmodeling/challenge](https://github.com/gwmodeling/challenge)

**Snow (SNOTEL)**
- Duan et al. 2024 (WRR 60(4), doi 10.1029/2023WR035009): three deep temporal models estimate daily SWE at SNOTEL sites over the Rocky Mountains from gridded meteorology. They achieve higher median NSE than a conceptual SWE model and interpolated gridded products. Station count, look-back N, and numbers not obtained (**unverified**). — [OSTI 2337973](https://www.osti.gov/biblio/2337973)
- Saranathan et al. (arXiv 2504.20129): LSTM SWE from ERA5 drivers trained on SNOTEL; snow-presence accuracy ≥ 93 %, SWE correlation ~0.9 (search snippet, not fetched; **unverified**). — [arXiv 2504.20129](https://arxiv.org/abs/2504.20129v1)
- Thapa et al. AAAI 2024 (attention models, 323 SNOTEL stations): the page was bot-blocked and details are **unverified**. — [AAAI 30337](https://ojs.aaai.org/index.php/AAAI/article/view/30337)

**Lower benchmarks**
- Day-of-year (AvgDOY / MedDOY) climatological lower benchmarks are recommended (citing Knoben et al. 2020). In one US study, MedDOY beat the model at 18 % of sites (KGE-based). — [HESS preprint hess-2022-276 supplement](https://hess.copernicus.org/preprints/hess-2022-276/hess-2022-276-AC2-supplement.pdf)
- I found no NSE value of a day-of-year climatology on the Kratzert CAMELS split (gap).

**Order / shuffle evidence**
- No hydrology study retraining on time-step-shuffled inputs was found (search S29).
- A HydroLSTM preprint cites three gradient-identified mechanisms (snowmelt, recent rainfall, historical rainfall) from Jiang et al. 2022 (snippet). — [HESS preprint hess-2023-252](https://hess.copernicus.org/preprints/hess-2023-252/hess-2023-252.pdf)

### Inferences
- **Same recent input → different target.** Physically satisfied (inference, E2). In simulation mode the model never sees past discharge, so storages must be inferred from forcing history. The same week of rain produces different runoff depending on antecedent soil moisture and snowpack.
  - The Kratzert IG windows (10–150 days, seasonally varying) and the Lees probes support that LSTMs represent these stores.
  - But a memoryless NSMT control that attends over the whole 365-day window can, in principle, also compute storages. The decisive comparisons are F vs calibrated M / P / shuffle / D on the same window, not local-only vs full.
- **Order (A2) is the weakest axis in hydrology.** MF-LSTM shows that the fine-grained ordering of inputs older than two weeks can be aggregated away at no cost (HESS 29:1749). Catchments are dissipative, so order matters mainly between coarse blocks (recent vs antecedent), which coarse patches already preserve.
- **Multi-timescale (C-b).** Physically strong: quickflow (days), soil moisture (weeks–months), snow (months), groundwater (months–years).
  - With 7-day tokens, branch half-lives become 16.9 / 36.3 / 75.2 / 152.8 days, which spans the IG windows 10–150 days (inference).
  - The single-vs-multi-decay distinction (B2) has no published evidence. The groundwater challenge result (lumped response functions ≈ AI) predicts that a fixed multi-kernel regression will be a very strong shortcut.
- **Shortcuts to control.**
  - Static attributes: +0.13 median NSE (0.60 → 0.73) in Kratzert Table 2. This is a basin-identity shortcut.
  - Day-of-year seasonality.
  - Cumulative / EWMA precipitation and temperature (degree-days for snow).
  - In GEMS-GER and Caravan, model-state inputs (ERA5-Land soil moisture, SWE, runoff) that hand the accumulated state to every model. They must be removed for a C-a test (inference).
- **Leakage flags.**
  - Kratzert split is reverse-chronological (test before train): no feature leakage, but not a forecasting set-up.
  - CAMELS static climate indices may be computed over periods overlapping the test years (**unverified**).
  - GEMS-GER evaluates on series including imputed values (<1 %), per the ESSD text.
  - Sliding windows overlap within a split; across-split overlap must be avoided by starting test windows after a 365-day warm-up from the test start (inference).

### Gaps
- No published local-only vs full-history NSE on the Kratzert split. Table 1B only gives best-vs-next-shorter increments.
- No day-of-year-climatology or linear-reservoir NSE on the same split.
- No shuffle-retraining in hydrology.
- Daily CAMELS LSTM training time is not published in the papers read. Nearing 2022 lists "simulation: under 5 min" GPU time, but it is unclear whether this is training or inference.
- CAMELS-GB license (UKCEH; believed Open Government Licence) not verified. CAMELS-CL / BR / AUS / CH licenses and benchmarks not individually checked; covered only via Caravan composition.
- ISMN license varies by network (not checked).
- Duan 2024 and Thapa 2024 details inaccessible (escholarship empty, AAAI bot block).

---

## 2. Energy: electricity load with temperature inertia, building energy, solar / wind

### Takeaway
The strongest energy evidence for history beyond the current input is the load-forecasting "recency effect". On GEFCom2012 data, adding lagged hourly temperatures and multiple daily moving-average temperatures to a regression improved accuracy by 18–21 % at aggregate level. This is direct E2/E3 support for C-b (several temperature integration windows), but it also identifies the strongest shortcut: fixed multi-window moving averages.

Building benchmarks (BDG2 / GEPIII, BuildingsBench) are dominated by calendar / schedule effects and persistence, with feature-engineered GBMs winning.

A new physically ideal indoor-temperature dataset (ThermBuild, 2026) has no license statement, no splits and no baselines.

Solar and wind power, given their drivers, are near-instantaneous mappings; without drivers they are persistence problems. Excluded for C-a.

### Cited Findings
- Wang, Liu & Hong 2016 (IJF 32(3):585–597), "Electric load forecasting with recency effect":
  - Asks how many lagged hourly temperatures and moving-average temperatures are needed.
  - On GEFCom2012 data, the recency-effect model beat the benchmark by 18 %–21 % at aggregate level and 12 %–15 % on average at the bottom level of the hierarchy.
  - Abstract / summary only; full text paywalled and not read. Exact lag counts **unverified**.
  — [EconPapers record](https://econpapers.repec.org/RePEc:eee:intfor:v:32:y:2016:i:3:p:585-597)
- GEFCom2014 load track (search snippets; **partly unverified**):
  - Month-ahead hourly probabilistic forecasts over 15 rounds. Round 1 provided 69 months of hourly load and 117 months of hourly temperature from 25 stations.
  - Data published as the IJF paper appendix (doi 10.1016/j.ijforecast.2016.02.001) and mirrored on the organiser's blog. The extended GEFCom2014-E has 11 years of temperature and 9 years of load.
  - License not stated.
  — [Hong blog, GEFCom2014 data](https://blog.drhongtao.com/2017/03/gefcom2014-load-forecasting-data.html)
- ASHRAE GEPIII / BDG2:
  - Competition: >20 M training points from 2,380 meters in 1,448 buildings. Top solutions were GBM ensembles (LightGBM most popular). Several top teams used lagged weather features. Preprocessing was the key differentiator (search snippets of the overview paper).
  — [arXiv 2007.06933](https://arxiv.org/pdf/2007.06933)
  - BDG2: 3,053 meters, 1,636 non-residential buildings, 19 sites, hourly 2016–2017, with NOAA ISD weather. License not found (**unverified**).
  — [arXiv 2006.02273](https://arxiv.org/pdf/2006.02273); [Zenodo 3887306](https://zenodo.org/record/3887306)
- BuildingsBench (NeurIPS 2023 D&B):
  - Day-ahead protocol with 168-hour context and 24-hour horizon.
  - Snippet values (100 + 100 building subsample, NRMSE %): fine-tuned Transformer 12.96 (commercial) / 77.20 (residential); persistence ensemble 16.68 / 77.88. Table not fetched (**unverified**).
  — [arXiv 2307.00142](https://arxiv.org/abs/2307.00142v3); [github.com/NREL/BuildingsBench](https://github.com/nrel/BuildingsBench)
- ThermBuild (arXiv 2606.01994v2, Jun 2026):
  - 2 real TwinHouses (15 months, Feb 2025–Apr 2026) and 958 TRNSYS-simulated residential multi-zone buildings (3 years each). 15-min sampling.
  - Room air temperature, outdoor temperature, beam/diffuse radiation, heat-pump electrical and thermal power, window and valve states.
  - No license stated, no benchmark tasks, no baselines, no split.
  - Download: [Fordatis 486](https://fordatis.fraunhofer.de/handle/fordatis/486).
  — [arXiv 2606.01994v2](https://arxiv.org/html/2606.01994v2)
- Other building thermal datasets screened (search snippets):
  - Multizone office test-facility dataset (Sci. Data 2022, 1-min, >500 sensors, Figshare). — [doi 10.1038/s41597-022-01858-6](https://www.doi.org/10.1038/s41597-022-01858-6)
  - RICO test-facility dataset (Data in Brief 2025). — [PMC12212170](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12212170/)
  - Smart Buildings Control Suite (11 buildings, up to 6 years). — [arXiv 2410.03756](https://arxiv.org/pdf/2410.03756)
- Solar ramps: no public dataset combining ramp labels with standardised persistence baselines was found. SKIPP'D pairs sky images with PV power for 2017–2019. Nouri et al. note that persistence cannot predict cloud-passage ramps (snippets). — [arXiv 2207.00913](https://arxiv.org/pdf/2207.00913v1.pdf); [Nouri 2024](https://elib.dlr.de/207615/1/Solar%20RRL%20-%202024%20-%20Nouri%20-%20Ramp%20Rate%20Metric%20Suitable%20for%20Solar%20Forecasting.pdf)
- Monash archive energy sets: Solar (137 × 10-min), Electricity (321 hourly), London Smart Meters (5,560 half-hourly), Wind Farms (339 minutely), and single long series (Electricity Demand, Solar Power, Wind Power at 4 s). All are univariate targets without exogenous drivers in the archive. — [ar5iv 2105.06643, Table 1](https://ar5iv.labs.arxiv.org/html/2105.06643)

### Inferences
- **Load + temperature regression is a natural C-b test.** The target (load) responds to temperature through building thermal mass at several integration windows (hours to days). The published winning recipe is a fixed bank of moving averages, i.e., the AA "multi-EWMA" shortcut.
  - The NSMT claim would need to beat a validation-selected single EWMA and a fixed multi-MA regression (inference).
  - Calendar (hour, weekday, holiday) and season are strong position shortcuts.
  - Heating vs cooling regime (sign of the temperature effect) is mostly seasonal, so C-c is weak.
- **BDG2 / GEPIII.** Many independent buildings (good for D2), but meter noise, schedules and building identity dominate. Use for diagnostics only.
- **ThermBuild.** Physically ideal for C-a / C-b: indoor temperature under the same current weather depends on the heating history and thermal mass. Simulation also allows counterfactual histories, i.e., C2 interventions. It fails M2 / M3 until a license and split exist, and has only 2 real buildings.
- **Solar / wind power with measured drivers.** Mostly an instantaneous mapping. Without drivers it is weather persistence. Excluded for C-a (E1 reasoning).

### Gaps
- Recency-effect full text (exact number of lags / MAs, single-MA vs multi-MA ablation) not read (paywall).
- GEFCom2012 / 2014 and BDG2 licenses not verified.
- No public context-length ablation for building load found beyond BuildingsBench's fixed 168 h.
- ThermBuild license unknown.

---

## 3. Traffic, air quality and weather

### Takeaway
Traffic benchmarks (METR-LA, PEMS-BAY, PEMS03/04/07/08, LargeST) show that long history (1–2 weeks) helps STGNN forecasts by roughly 4–8 % MAE at the 1-hour horizon. But:
- That gain is tied to learnable positional embeddings that encode multi-periodicity.
- A 12-step MLP with spatial and time-of-day / day-of-week identity embeddings (STID) matches or beats STGNNs.
- No public dataset with labelled hysteresis / capacity-drop states was found.

Air quality (Beijing multi-site, KnowAir) has plausible accumulation physics (stagnation) but no history ablations and strong persistence. Weather (Jena / LTSF Weather, Monash Weather) is periodic, has few independent units, and lacks a driver → state structure. Excluded or diagnostic-only.

### Cited Findings
- STID (CIKM 2022), 12-step (1-hour) input with spatial, time-in-day and day-in-week identity embeddings. Average MAE vs Graph WaveNet:
  - PEMS04: 18.29 vs 18.97
  - PEMS07: 19.54 vs 20.25
  - PEMS08: 14.20 vs 14.67
  - PEMS-BAY: 1.55 vs 1.58
  - Horizon 12 on PEMS04: 19.58 vs 20.53.
  - The ablation (Fig. 3, PEMS04, figure only) shows the spatial identity is most important.
  — [ar5iv 2208.05233, Table 3, Fig. 3](https://ar5iv.labs.arxiv.org/html/2208.05233)
- STEP (KDD 2022): long history of 168 patches × 12 steps (one week) for METR-LA and PEMS-BAY, 336 patches (two weeks) for PEMS04. Horizon-12 MAE, Graph WaveNet → STEP:
  - METR-LA: 3.53 → 3.37 (−4.5 %)
  - PEMS-BAY: 1.95 → 1.79 (−8.2 %)
  - PEMS04: 20.69 → 19.27 (−6.9 %)
  - Percentages are my arithmetic.
  - The learnable positional embeddings "better reflect the multi-periodicity". TSFormer "could not get meaningful representations" with sinusoidal PE.
  — [arXiv 2206.09113, Table 2, §4.3–4.4](https://arxiv.org/pdf/2206.09113)
- BasicTS+ (Shao et al., TKDE 2025; arXiv 2310.06119):
  - Temporal classes: "clear and stable patterns" (PEMS03 / 04 / 08), "significant distribution drift" (ETT), "unclear patterns" (ExchangeRate).
  - Spatial indistinguishability is high for METR-LA, PEMS-BAY, PEMS04 and PEMS08, and low for ETT, Electricity, ExchangeRate and Weather. Traffic STF uses 12 → 12 steps.
  - Table III: Linear vs FEDformer MAE on PEMS04 is 37.42 vs 26.89. DLinear beats FEDformer on ETTh2 (3.13 vs 3.27).
  - The paper does not analyse long-history effects.
  — [ar5iv 2310.06119, §V–VI, Tables III–V](https://ar5iv.labs.arxiv.org/html/2310.06119)
- LargeST (NeurIPS 2023 D&B): 8,600 California sensors, 5 years, 15-min aggregation (96 steps/day), default 12 → 12 steps. Data CC BY-NC 4.0, code MIT (search snippet of README). — [github.com/liuxu77/LargeST](https://github.com/liuxu77/LargeST); [arXiv 2306.08259](https://arxiv.org/abs/2306.08259)
- Hysteresis and capacity drop are well established in traffic-flow theory. No public dataset labelled for hysteresis / capacity-drop events was found (search S26). Closest: Polson & Sokolov's deep-learning model of free-flow → breakdown transitions on I-55 loop data. — [arXiv 1604.04527](https://arxiv.org/abs/1604.04527v1)
- Beijing Multi-Site Air Quality (UCI): 12 sites, hourly, 1 Mar 2013–28 Feb 2017, 6 pollutants + 6 meteorological variables, 420,768 instances, CC BY 4.0. — [UCI 501](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data)
- KnowAir (PM2.5-GNN): 184 Chinese cities, 3-hourly, 2015–2018, 17 meteorological attributes.
  - Splits: general (2:1:1), heating season (Nov–Feb), and an online-mimicking split.
  - KnowAir-V2 (2016–2023, PM2.5 + O3) is on Zenodo.
  - Search snippets; license **unverified**.
  — [arXiv 2002.12898](https://arxiv.org/pdf/2002.12898); [Zenodo 15614907](https://zenodo.org/records/15614907)
- Monash archive:
  - KDD Cup 2018: 270 hourly pollutant series (Beijing and London), no meteorology.
  - Weather: 3,010 daily Australian series of rain, min/max temperature and radiation, each a separate univariate series.
  - Evaluation: fixed origin; lag = seasonality × 1.25.
  — [ar5iv 2105.06643, Table 1, §4](https://ar5iv.labs.arxiv.org/html/2105.06643)

### Inferences
- **Traffic congestion has genuine state** (queues persist after demand drops). Standard benchmarks score aggregate forecasts, where time-of-day / day-of-week / sensor identity explain most variance (STID, BasicTS+), and long-history gains are periodicity-carried (STEP PE).
  - A NSMT gain on these sets would be uninterpretable for C-a unless restricted to incident / non-recurrent congestion. No labelled public protocol was found for that.
  - Diagnostic-only (inference).
- **Air quality.** PM2.5 accumulates over multi-day stagnation episodes: a plausible C-a / C-b structure (E1). But observed pollutant history gives a strong persistence shortcut. A meteorology-only PM2.5 estimation task (no pollutant inputs) would isolate accumulation, but no published protocol or ablation was found. Pending.

### Gaps
- STEP history-length ablation (shorter vs longer patches) not reported in the table read.
- STID ablation numbers are only in a figure.
- No traffic incident / hysteresis-labelled public protocol.
- No air-quality context-length ablation.
- KnowAir license.
- WeatherBench 2 / ERA5 gridded tasks were not searched. They were excluded a priori by cost and spatial format (inference only).

---

## 4. Forecasting suites and context-length literature (Monash, TFB, LTSF, GIFT-Eval, ProbTS, BasicTS)

### Takeaway
No benchmark suite in this survey contains a controlled history ablation that separates accumulated state from periodicity and channel / process identity. The evidence that exists points the other way:
- Long windows help mainly by identifying the generating process (Butera et al. 2026).
- Lookback preference depends on channel-independent vs channel-dependent model design (Abdelmalak et al. 2026).
- Electricity and Traffic gains plateau at about one week (PatchTST, via Z).

Forecasting suites are therefore suitable only as cost and recipe references, not as C-a / C-b evidence.

### Cited Findings
- Butera, De Felice, Cini & Alippi, "Why Do Time Series Models Need Long Context Windows?" (arXiv 2606.01999, Jun 2026; NeurIPS 2026 poster listing):
  - Long windows "reduce the uncertainty about which specific process is generating the input time series". A window larger than the process order can be necessary (Thm. 3.2).
  - A local GRU reaches near-optimal error at W = P = 2. A global GRU needs W ≫ P, while a context-augmented global GRU reaches the optimum at W = P (§3.2, Fig. 3).
  - On LargeST-SD, CEREn, ClmUS-T and ClmUS-R, the short-window + context strategy and the long-window strategy "yield analogous performance trends". "Only a short window of the most recent observations can be enough for effective forecasting" (§3.1, Fig. 2).
  - Dataset table: CEREn 960 hourly SME meters; LargeST-SD 716; ClmUS 1000 grid points; Electricity 321; Traffic 862; Weather 21 channels.
  — [arXiv 2606.01999 (html), §3, App. Tables 1, 3](https://arxiv.org/html/2606.01999); [NeurIPS listing](https://neurips.cc/virtual/2026/poster/149819)
- Nguyen et al., "Memory in Deep Time-Series Models" (survey, arXiv 2609.06006, Sep 2026):
  - Motivating example: zero-shot Chronos error on a winter peak drops sharply once context reaches the prior winter (~275–302 days back) and plateaus afterwards (Fig. 2).
  - This is an annual-recurrence retrieval effect. The paper is a survey, not a benchmark.
  — [arXiv 2609.06006, §1, §3, Fig. 2](https://arxiv.org/pdf/2609.06006)
- Abdelmalak et al., "Channel Dependence, Limited Lookback Windows, and the Simplicity of Datasets" (arXiv 2502.09683v3, Feb 2026):
  - Lookbacks {96, 192, 336, 512, 720} tuned per model.
  - Channel-independent models favour 336 / 720 (96 chosen only 11 % of the time). Channel-dependent models pick 96 / 192 in 55 % of cases.
  - ETTh1 / ETTh2 prefer windows around 96.
  - Standard datasets have weak Granger dependence: average F = 2.46 / 1.40 / 1.23 at lags 30 / 96 / 192, vs 335.21 / 88.50 / 35.29 on chaotic ODE sets.
  - DLinear average rank on standard sets is 5.43.
  — [arXiv 2502.09683v3, §5.3, §6.1–6.4, Table 3](https://arxiv.org/html/2502.09683v3)
- TFB: 8,068 univariate and 25 multivariate datasets. Lookbacks reported as best of {96, 336, 512} in follow-up use (search snippets; TFB tables not read, **unverified**). — [arXiv 2403.20150](https://arxiv.org/html/2403.20150v4)
- GIFT-Eval: 23 datasets, 144k series, 177M observations, 17 baselines (search snippet). I found no context-length ablation (search S17). — [arXiv 2410.10393](https://pdf.arxiv.org/pdf/2410.10393)
- Lookback results previously recorded by audit Z, not re-fetched here:
  - PatchTST Table 9, horizon 96, MSE at lookback 96 → 336 → 720: Electricity 0.174 → 0.130 → 0.130; Traffic 0.477 → 0.367 → 0.365; ETTh2 0.294 → 0.274 → 0.279. — [PatchTST Table 9](https://ar5iv.labs.arxiv.org/html/2211.14730)
  - DLinear: input-window shift experiments show trend and periodicity sufficiency. — [arXiv 2205.13504 Table 3](https://arxiv.org/pdf/2205.13504)
- Monash: no context ablation; fixed-origin evaluation. Its only hydrology series (Saugeen River Flow) is a single daily series of 23,741 points without forcings. — [ar5iv 2105.06643](https://ar5iv.labs.arxiv.org/html/2105.06643)
- ProbTS: not searched in this session (gap).

### Inferences
- In the forecasting suites, "long context helps" is explained by periodicity (Electricity / Traffic plateau at about one week), by process / channel identification (Butera), and by architecture (CI vs CD; Abdelmalak).
  - Electricity and Traffic remain diagnostic-only: useful to show that NSMT does not lose to PatchTST at equal lookback, not to show C-a / C-b.
- **Practical contrast.** In hydrology simulation the target is never an input, so the "process identification by recent target values" route used by forecasting models is closed. That is why the hydrology tasks score higher on A1 than any suite dataset.

### Gaps
- ProbTS context results not checked.
- TFB and GIFT-Eval per-lookback tables not read.
- Butera exact MAE values exist only in figures.

---

## 5. Exhaustiveness log, screening, scoring, templates, exclusions and unverified items

### Takeaway
31 web searches and 26 page fetches (23 successful, 3 failed) screened about 70 distinct works.
- **Top candidate:** CAMELS-US daily simulation, 63 / 100. It reaches ≥ 60 but meets none of the axis thresholds: A = 16 < 23, B = 12 < 16, C = 8 < 16.
- **Next:** CAMELS-GB 59, SNOTEL SWE 57, CAMELS-US hourly 57, GEFCom load + temperature 56, GEMS-GER 54, Caravan 50. All are auxiliary and most are Pending (license or split).
- **No candidate in this domain reaches the C-a (A ≥ 23) or C-b (B ≥ 16) specialist thresholds.** The binding constraint is evidence level: there are no same-task E3 ablations of order or of single-vs-multi-decay.
- **Recommended C-b test bed:** CAMELS-US daily, with GEFCom load + temperature as a cheap second domain.
- **Recommended C-a test bed:** SNOTEL SWE, if a reproducible split is fixed.
- Traffic, air quality, weather, solar / wind and the forecasting suites are diagnostic-only or excluded.

### Cited Findings

#### (1) Search-log table
All searches: 2026-12-16. Tool: general web search (US index) via the agent WebSearch tool. Google Scholar, Semantic Scholar, OpenAlex, Scopus and Web of Science were **not** queried directly and are not reported as searched. Filters: none (no date / domain filters). "Returned" = links returned; "Unique" = distinct works among them; "Dup" = duplicate links removed. AA query mapping: group-E #31 ≈ S1 / S2 / S23; #32 ≈ S6 / S21; #33 ≈ S7 / S8 / S26; #34 ≈ S4 / S25; A-#4 ≈ S3 / S17 / S22 / S31; B-#16 ≈ S19. Shortened variants were used instead of the verbatim AA strings; AA #35 and #36 are out of domain and were not run.

| # | Query | Returned | Unique | Dup | Fetched / outcome |
|---|---|---|---|---|---|
| S1 | LSTM rainfall-runoff input sequence length ablation CAMELS | 10 | 6 | 4 | arXiv 1911.07249 (PDF → text OK); HESS 29:1749 (PDF → text OK) |
| S2 | hydrological concept formation inside LSTM cell state snow soil moisture probe | 10 | 2 | 8 | HESS 26:3079 (OK, first 100k chars) |
| S3 | why do time series models need long context windows | 10 | 6 | 4 | arXiv 2606.01999 (OK, full in 2 parts); arXiv 2609.06006 (PDF → text OK) |
| S4 | electric load forecasting recency effect lagged temperature moving average | 10 | 9 | 1 | none; IJF full text paywalled (not accessed), abstract via EconPapers |
| S5 | groundwater time series modelling challenge 2022 results lessons learned HESS | 10 | 2 | 8 | HESS 28:5193 (OK, partial) |
| S6 | snow water equivalent SNOTEL LSTM estimation meteorological inputs sequence length | 10 | 7 | 3 | none (see S21) |
| S7 | spatial-temporal identity simple baseline traffic forecasting STID time of day day of week embedding | 10 | 2 | 8 | ar5iv 2208.05233 (OK) |
| S8 | pre-training long-term history traffic forecasting STEP two weeks history ablation PEMS | 10 | 6 | 4 | arXiv 2206.09113 (PDF → text OK) |
| S9 | BuildingsBench real building load forecasting benchmark context length 168 hours results | 10 | 1 | 9 | none (snippet numbers only) |
| S10 | Caravan global large-sample hydrology dataset ERA5-Land benchmark LSTM license | 10 | 3 | 7 | PMC9887008 (redirect, then OK) |
| S11 | GEMS-GER groundwater level benchmark dataset Germany machine learning | 10 | 1 | 9 | ESSD 18:77 (OK, partial) |
| S12 | benchmarking data-driven rainfall-runoff models Great Britain LSTM conceptual models CAMELS-GB | 10 | 1 | 9 | HESS 25:5517 (OK, partial) |
| S13 | LamaH-CE large-sample hydrology Central Europe daily hourly dataset license | 10 | 1 | 9 | none (Zenodo snippet) |
| S14 | ASHRAE Great Energy Predictor III overview results winning solutions lagged weather features | 10 | 5 | 5 | none (snippets) |
| S15 | data assimilation autoregression near-real-time streamflow observations LSTM rainfall-runoff HESS | 10 | 1 | 9 | HESS 26:5493 (OK, partial) |
| S16 | transformer rainfall-runoff CAMELS comparison LSTM probing limit hydrologic predictability | 10 | 5 | 5 | arXiv 2306.12384 abstract (OK); HESS 29:6811 (PDF → text OK) |
| S17 | GIFT-Eval benchmark context length ablation foundation models results | 10 | 4 | 6 | none; results drifted to LLM benchmarks |
| S18 | PM2.5 forecasting meteorology history accumulation stagnation deep learning benchmark dataset KnowAir | 10 | 7 | 3 | none |
| S19 | open dataset indoor air temperature HVAC building thermal dynamics Scientific Data multi-year | 10 | 6 | 4 | arXiv 2606.01994v2 (OK) |
| S20 | LargeST benchmark dataset large-scale traffic forecasting NeurIPS 2023 license input length | 10 | 2 | 8 | none (README snippet) |
| S21 | temporal deep learning snow water equivalent look-back window Water Resources Research SNOTEL | 10 | 6 | 4 | OSTI 2337973 (OK, abstract); escholarship 34v4h1zz **failed (empty page)**; AAAI 30337 **failed (bot block)** |
| S22 | TFB benchmark time series forecasting dataset characteristics look-back window 96 336 512 results | 10 | 8 | 2 | arXiv 2502.09683v3 (OK, partial) |
| S23 | integrated gradients LSTM rainfall-runoff how many days back inputs influence snow-driven catchments memory timescale | 10 | 7 | 3 | ar5iv 1903.07903 (OK) |
| S24 | Building Data Genome 2 dataset Scientific Data 3053 meters license weather | 10 | 1 | 9 | none (license not found) |
| S25 | GEFCom2014 load forecasting data download temperature hourly Hong Pinson IJF data availability | 10 | 8 | 2 | none (snippets) |
| S26 | traffic flow hysteresis capacity drop loop detector deep learning prediction state dependence dataset | 10 | 10 | 0 | none; no labelled dataset found |
| S27 | Monash time series forecasting archive datasets list Saugeen river flow KDD cup air quality wind solar temperature rain | 15 | 2 | 13 | ar5iv 2105.06643 (OK, partial) |
| S28 | seasonal climatology benchmark streamflow model performance CAMELS calendar day mean flow NSE lower benchmark | 10 | 8 | 2 | data.ucar.edu CAMELS page (OK) |
| S29 | streamflow LSTM shuffled input time steps temporal order permutation importance ablation antecedent precipitation | 10 | 9 | 1 | none; no shuffle-retraining study found |
| S30 | solar power ramp event forecasting public benchmark dataset sky imager history persistence baseline | 10 | 8 | 2 | none |
| S31 | BasicTS benchmark exploring progress multivariate time series forecasting heterogeneity long input length | 10 | 3 | 7 | ar5iv 2310.06119 (OK, partial) |

Additional direct fetches, not search-initiated:
- Kratzert 2019 HESS 23:5089 html (OK, partial) and PDF (PDF → text OK, Tables 2–3).
- UCI Beijing Multi-Site (OK).
- github.com/gwmodeling/challenge (OK).

Totals: 31 searches, 315 links returned, ~140 unique links / ~70 distinct works after cross-query de-duplication (approximate), 26 fetch attempts (23 OK, 3 failed: escholarship, AAAI, plus ScienceDirect not attempted because it is paywalled).

#### (2) Screened-candidate table
Scores follow the AA rubric. Maximum per item: A1 10, A2 12, A3 8, B1 12, B2 8, C1 12, C2 8, D1 10, D2 5, D3 5, D4 5, D5 5. Each item is capped by its evidence level (E3 100 %, E2 75 %, E1 40 %, E0 0). The "Ev." column gives the evidence level that dominates the score.

| Dataset | Task | Status | Primary | A | B | C | D | Total | Ev. |
|---|---|---|---|---|---|---|---|---|---|
| CAMELS-US daily (Kratzert 2019 protocol) | same-day Q simulation from forcings + static | **Eligible** | C-a (C-b 2nd) | 16 (7/4/5) | 12 (9/3) | 8 (5/3) | 27 (10/5/3/4/5) | **63** | E2–E3 |
| CAMELS-GB (Lees 2021 protocol) | same-day Q simulation | Pending (license) | C-b (C-a) | 14 (6/4/4) | 11 (8/3) | 7 (4/3) | 27 (10/5/3/4/5) | **59** | E2–E3 |
| SNOTEL SWE estimation (Duan 2024; Liu 2025 SWE set) | daily SWE from meteorology | Pending (no single official split) | C-a | 17 (7/6/4) | 9 (6/3) | 7 (4/3) | 24 (6/5/4/5/4) | **57** | E1–E2 |
| CAMELS-US hourly (Gauch 2021 / MF-LSTM protocol) | hourly Q simulation | Pending (hourly data license) | C-b | 14 (6/4/4) | 11 (8/3) | 7 (4/3) | 25 (9/5/2/4/5) | **57** | E2–E3 |
| GEFCom2012/2014 load + temperature | hourly load from temperature + calendar | Pending (license, split detail) | C-b | 15 (7/4/4) | 13 (8/5) | 5 (3/2) | 23 (6/2/5/5/5) | **56** | E2 |
| GEMS-GER | weekly groundwater head simulation | Pending (license) | C-b | 13 (6/4/3) | 11 (8/3) | 6 (3/3) | 24 (9/5/2/4/4) | **54** | E1–E3 |
| Caravan (6,830 basins) | daily Q simulation, ERA5-Land | Pending (no baseline in paper) | C-a external | 13 (5/4/4) | 11 (8/3) | 7 (4/3) | 19 (3/5/2/4/5) | **50** | E1–E2 |
| GW Modelling Challenge 2022 | head simulation, 4 wells | Diagnostic-only | C-b (IRF shortcut test) | 12 (5/4/3) | 10 (8/2) | 4 (2/2) | 22 (8/1/5/5/3) | 48 | E2–E3 |
| LamaH-CE (859 basins, daily / hourly) | Q simulation | Pending | C-a / C-b | 11 (4/4/3) | 11 (8/3) | 7 (4/3) | 18 (2/5/3/4/4) | 47 | E1 |
| BDG2 / GEPIII | hourly meter load from weather | Diagnostic-only | C-b | 8 (3/3/2) | 6 (4/2) | 5 (3/2) | 27 (9/5/4/5/4) | 46 | E1, D E3 |
| METR-LA / PEMS-BAY / PEMS04/08 (BasicTS) | 12-step traffic forecasting | Diagnostic-only | none | 11 (6/3/2) | 4 (3/1) | 4 (2/2) | 26 (10/3/3/5/5) | 45 | E3 (A3 low) |
| KnowAir / KnowAir-V2 | 3-h PM2.5 forecasting | Pending | C-a | 11 (4/4/3) | 6 (4/2) | 5 (3/2) | 23 (6/4/5/4/4) | 45 | E1 |
| LargeST | traffic forecasting (8,600 sensors) | Diagnostic-only | none | 11 | 4 | 4 | 24 | 43 | E2 |
| ISMN soil moisture (Liu 2025 framework) | daily soil-moisture regression | Pending | C-b | 10 (4/3/3) | 9 (6/3) | 5 (3/2) | 19 (6/4/3/3/3) | 43 | E1–E2 |
| LTSF Electricity (321) | long-horizon forecasting | Diagnostic-only | none | 10 (7/1/2) | 4 | 2 | 26 | 42 | E3 (lookback) |
| ThermBuild (2 real + 958 sim) | indoor temperature / heat-pump modelling | Pending (Diagnostic) | C-b / C-c (sim) | 11 (4/4/3) | 10 (7/3) | 7 (3/4) | 12 (0/1/4/4/3) | 40 | E1 |
| Beijing Multi-Site AQ (UCI) | hourly PM2.5 | Pending | C-a | 11 | 6 | 5 | 18 (3/2/5/4/4) | 40 | E1 |
| LTSF Traffic (862) | long-horizon forecasting | Diagnostic-only | none | 9 | 4 | 2 | 25 | 40 | E3 (lookback) |
| BuildingsBench real-building eval | day-ahead load, 168 h context | Diagnostic-only | none | 6 | 4 | 2 | 24 | 36 | E2 |
| Multizone office HVAC test facility (Sci. Data 2022) | zone temperature | Diagnostic-only (not scored in detail) | C-b | n/s | n/s | n/s | n/s | n/s | E0–E1 |
| CAMELS-CL / BR / AUS / CH (individually) | Q simulation | Pending (not assessed individually; via Caravan) | — | n/s | n/s | n/s | n/s | n/s | E0 |
| CAMELS-US with lagged observed Q (Nearing 2022 AR) | nowcast with Q lags | **Excluded** (C-a) | — | — | — | — | — | — | E3 persistence |
| Liu 2025 "forecasting" task (lagged obs, 1–60 d) | Q forecasting | **Excluded** (C-a) | — | — | — | — | — | — | E3 |
| LTSF Weather (21-ch, 1 site) | forecasting | **Excluded** | — | — | — | — | — | <35 | E2 |
| Monash Saugeen River Flow | univariate daily Q | **Excluded** | — | — | — | — | — | — | E3 |
| Monash Weather (3,010 daily) | univariate rain / temperature | **Excluded** | — | — | — | — | — | — | E2 |
| Monash KDD Cup 2018 | pollutants only | **Excluded** | — | — | — | — | — | — | E2 |
| Monash Solar / Wind Farms / Solar Power / Wind Power; SKIPP'D | PV / wind power | **Excluded** | — | — | — | — | — | — | E1 |
| CEREn (Irish smart meters), ClmUS-T/R | forecasting | **Excluded** / Pending M2 | — | — | — | — | — | — | E1 |

Category assignment (AA §4e, stage 3): none reaches "comprehensive main" (≥ 75), C-a-specialist (A ≥ 23), C-b-specialist (B ≥ 16) or C-c-specialist (C ≥ 16). CAMELS-US (63) is ≥ 60 without any axis threshold, so it is labelled auxiliary-plus. The entries scoring 50–59 are auxiliary; those below 50 are Pending (insufficiently verified) or Diagnostic-only.

#### (3) Full AA template: Eligible / Pending candidates scoring ≥ 50

##### T1. CAMELS-US daily, same-day streamflow simulation (Kratzert 2019 protocol): 63

**Dataset and access**
- Dataset / version: CAMELS v1.2 time series (671 basins) + attributes. Protocol uses 531 basins, Maurer forcings. — [UCAR](https://data.ucar.edu/dataset/camels-catchment-attributes-and-meteorology-for-large-sample-studies); [HESS 23:5089](https://hess.copernicus.org/articles/23/5089/2019/)
- Primary task and target: daily streamflow (mm/d) at day t from forcings of days t−269…t (or t−364…t) plus static attributes. No observed streamflow input.
- Official dataset URL: [doi 10.5065/D6MW2F4D](https://doi.org/10.5065/D6MW2F4D).
- Original benchmark paper: [Kratzert 2019](https://hess.copernicus.org/articles/23/5089/2019/).
- Official baseline code: [ealstm_regional_modeling](https://github.com/kratzert/ealstm_regional_modeling); [neuralhydrology](https://github.com/neuralhydrology/neuralhydrology) (license not checked).
- License and access status: CC BY 4.0, no access constraints (UCAR page).

**Data structure and split**
- Signal modality and sampling: daily basin-averaged meteorology (5 dynamic variables) and discharge. The MF-LSTM variant adds hourly NLDAS.
- Units: 531 basins (447 in the benchmark comparison).
- Record length: 1980–2014 (Maurer to 2008). Train 9 years, evaluation 10 years.
- Standard split: train 1999-10-01…2008-09-30; evaluation 1989-10-01…1999-09-30, reverse chronological, same basins. A basin-wise (PUB) variant exists in other papers but was not read.
- Independent statistical unit: basin. Spatially correlated, so a basin-bootstrap is needed.
- Published scores: median NSE LSTM (static) 0.731 / 0.758 (single / ensemble); EA-LSTM 0.714 / 0.742; LSTM without static 0.59–0.60; SAC-SMA 0.603; mHM (basin) 0.666; HBV upper 0.676 / lower 0.416. — [Kratzert 2019 Tables 2–3](https://hess.copernicus.org/articles/23/5089/2019/hess-23-5089-2019.pdf)

**Hypotheses**
- C-a: the same recent week of forcing gives different flow depending on antecedent soil water and snowpack. Supported (E2):
  - IG windows of 10–150 days. — [1903.07903 Fig. 3](https://ar5iv.arxiv.org/html/1903.07903)
  - LSTM states probe-able for soil water. — [HESS 26:3079](https://hess.copernicus.org/articles/26/3079/2022/)
  - Best input length grows to 270–365 days with data. — [1911.07249 Table 1](https://arxiv.org/pdf/1911.07249)
  - Fine order of distant inputs is not needed. — [HESS 29:1749](https://hess.copernicus.org/articles/29/1749/2025/hess-29-1749-2025.pdf)
- C-b: quickflow (days), soil (weeks–months), snow (months), baseflow (months–years). E2 physical. IG windows vary seasonally. No single-vs-multi-decay evidence (E1).
- C-c: the relevance of temperature tokens for runoff is conditioned on a snowpack built months earlier, and the relevance of rain on antecedent wetness. E1–E2 (snowmelt / recent-rain / historical-rain mechanisms cited in the [HydroLSTM preprint](https://hess.copernicus.org/preprints/hess-2023-252/hess-2023-252.pdf)).

**Shortcuts and competitors**
- Strongest likely shortcut: static attributes (+0.13 median NSE) and day-of-year climatology. Also cumulative / EWMA precipitation and degree-day temperature sums.
- Strongest competing model: LSTM with static inputs (neuralhydrology recipe). Transformers trail it (KGE 0.80 vs Crossformer −0.07). — [HESS 29:6811](https://hess.copernicus.org/articles/29/6811/2025/hess-29-6811-2025.pdf)
- Context-length or shuffle ablations: seq-length Table 1 (best-vs-next-shorter ≤ 0.007 NSE at 531 basins); MF-LSTM coarsening (0.75 for all); no shuffle retraining found.

**NSMT configuration**
- Proposed patch / stride / tokens: 7 d / 7 d / 52 tokens (364 days) ending at day t. Alternative: 5 d / 5 d / 73 tokens.
- Physical duration per token: 7 days.
- Branch half-lives (inference): 16.9 / 36.3 / 75.2 / 152.8 days for τ = 4 / 8 / 16 / 32.
- Non-overlapping history lags for diagnostics: 0–7, 8–30, 31–90, 91–180, 181–364 days.
- Required input and head changes:
  - Multivariate exogenous patch embedding (5 forcings; current ETT wrapper is channel-independent).
  - 27 static attributes as per-token conditioning, identical for all controls.
  - Sequence-to-one regression head on the final token.
  - NSE* loss (basin-variance-normalised MSE).
  - Training-period-only normalisation.
  - Test windows start after a 364-day warm-up inside the test period.
- Estimated runtime / memory and basis: no hour estimate. Basis: about 531 × 3,288 ≈ 1.75 M training targets and about 531 × 3,652 ≈ 1.94 M test targets (arithmetic). 52 tokens per sample (shorter than ETT 336-input settings in tokens, inference). Published reference: hourly MF-LSTM ~7 h on one V100. A 1-epoch smoke run is required before any budget claim.

**Diagnostics**
- Training-free diagnostics:
  - Per-basin NSE of a day-of-year climatology on the test period.
  - Correlation of Q with precipitation sums over each lag bin.
  - Matched pairs: same basin, day of year ±7, similar last-7-day forcing, different 31–180-day antecedent precipitation → distribution of flow ratios.
  - Fraction of snow basins.
- Low-cost screening models:
  1. Short-window model (2 tokens).
  2. Linear regression on 1 vs 4 EWMAs of P / T / PET per basin.
  3. Small GRU.
  4. Position-aware Transformer on 52 tokens.
  5. Block-shuffle retrain (shuffle 7-day blocks across the 52-token window).
  6. Day-of-year + static GBM.
  7. Published LSTM / SAC-SMA as references.

**Falsification**
- Primary falsification condition (AA V1 / V2 adapted; inference): F vs calibrated M, P, shuffle-retrained and D (bias on), all on the same 52-token window. Support requires basin-median MSE reduction ≥ 3 % vs each control (≈ +0.0075 NSE at NSE 0.75) with a consistent sign under basin bootstrap. For C-b: F vs homogeneous-τ variants and a validation-selected single τ.
- Failure statement: AA V1 / V2 sentences.

**Scores**
- Eligibility status: Eligible (M1–M10 confirmed; license CC BY 4.0).
- Scores: A 16, B 12, C 8, D 27. Total 63, E2–E3.
- Unverified items: whether static climate indices overlap the test years; neuralhydrology license; DOY-climatology NSE on this split.

##### T2. CAMELS-GB, same-day streamflow simulation (Lees 2021 protocol): 59

**Dataset and access**
- Dataset / version: CAMELS-GB (671 gauges; 669 used). — [HESS 25:5517](https://hess.copernicus.org/articles/25/5517/2021/hess-25-5517-2021.html)
- Primary task and target: daily Q from 365 days of P / PET / T plus 21 static attributes.
- Official dataset URL: [doi 10.5285/8344e4f3-d2ea-44f5-8afa-86d2987543a9](https://doi.org/10.5285/8344e4f3-d2ea-44f5-8afa-86d2987543a9).
- Original benchmark paper: Lees 2021 (above).
- Official baseline code: neuralhydrology. Predictions on [Zenodo 4555819](https://zenodo.org/record/4555819).
- License and access status: **unverified** (UKCEH EIDC).

**Data structure and split**
- Signal modality and sampling: daily.
- Units: 669 catchments (518 in the national comparison). Record length up to 2015 (not verified here).
- Standard split: train 1988–1997, validation 1975–1980, test 1998–2008.
- Independent statistical unit: catchment.
- Published scores: LSTM 0.88, EA-LSTM 0.86. Conceptual models are 0.07–0.10 lower (SACRAMENTO, ARNOVIC, PRMS, TOPMODEL).

**Hypotheses**
- C-a: as for CAMELS-US. Probe evidence: soil layers 1–4 r = 0.85 / 0.90 / 0.89 / 0.77; a 180-day shift lowers r to 0.26–0.63. — [HESS 26:3079](https://hess.copernicus.org/articles/26/3079/2022/)
- C-b: a slow groundwater component (chalk, SE England) is the LSTM's weakest region, so it is a candidate for long, slow branches beyond a 365-day window. E2 (authors' hypothesis).
- C-c: weak; snow matters in only 33 catchments (>5 % snow).

**Shortcuts and competitors**
- Strongest likely shortcut: rain-dominated, fast-responding catchments where recent precipitation suffices. Static attributes.
- Strongest competing model: LSTM ensemble at 0.88.
- Context-length or shuffle ablations: none on GB.

**NSMT configuration**
- Proposed patch / stride / tokens: 7 d / 7 d / 52. For the C-b slow-store test, add a 2-year variant (104 tokens).
- Physical duration per token: 7 days.
- Branch half-lives: 16.9–152.8 days.
- Non-overlapping history lags: as for T1, plus 365–730 days.
- Required input and head changes: as for T1.
- Estimated runtime / memory and basis: about 669 × 3,653 ≈ 2.44 M training targets (arithmetic). No hour estimate.

**Diagnostics**
- Training-free diagnostics: baseflow index vs performance of EWMA regressions; matched-antecedent pairs in chalk vs non-chalk catchments.
- Low-cost screening models: as for T1.

**Falsification**
- Primary falsification condition: as for T1, plus a pre-registered subgroup of high-baseflow-index catchments (stated before results).
- Failure statement: AA V1 / V2.

**Scores**
- Eligibility status: Pending (license).
- Scores: A 14, B 11, C 7, D 27. Total 59.
- Unverified items: license, record end, static attribute list.

##### T3. SNOTEL snow-water-equivalent estimation from meteorology: 57

**Dataset and access**
- Dataset / version: NRCS SNOTEL station SWE with gridded meteorology. Versions differ by paper: Duan 2024 (Rocky Mountains); Liu 2025 SWE set (train 2001–2015, test 2016–2019); Thapa 2024 (323 stations, **unverified**). — [OSTI 2337973](https://www.osti.gov/biblio/2337973); [HESS 29:6811, Table 1](https://hess.copernicus.org/articles/29/6811/2025/hess-29-6811-2025.pdf)
- Primary task and target: daily SWE at a station from precipitation, Tmin / Tmax, radiation, wind, humidity plus static site attributes. No SWE input.
- Official dataset URL: NRCS SNOTEL (not fetched; public-domain status **unverified**). Liu 2025 code / data on Zenodo (not checked).
- Original benchmark papers: Duan 2024 WRR; Liu 2025 HESS.
- Official baseline code: Liu 2025 framework (not checked).
- License and access status: **unverified**.

**Data structure and split**
- Signal modality and sampling: daily.
- Units: hundreds of stations (about 800 SNOTEL sites exist per a search snippet, **unverified**).
- Standard split: temporal (Liu 2025). Duan 2024 split not obtained.
- Independent statistical unit: station (spatially correlated).
- Published scores: LSTM KGE below 0.88; NS-Transformer KGE 0.88 (Liu 2025 §3.1). Duan 2024 reports DL median NSE above a conceptual SWE model (numbers **unverified**).

**Hypotheses**
- C-a: SWE is a gated integrator. Accumulation happens when precipitation falls below the rain / snow threshold temperature; melt is driven by temperature and radiation; SWE is clipped at zero. The same April weather therefore gives a different SWE depending on winter accumulation.
  - Order matters through the clipping: a melt-favouring period before vs after a storm changes the end state. This is inference from the degree-day state equation (E2 physical).
  - Duan 2024 argues that non-temporal models cannot capture accumulation (search snippet).
- C-b: two regimes, slow accumulation (months) and fast melt (days–weeks). This is more a gated integrator than a set of decays, so B2 is weak.
- C-c: the relevance of warm-day tokens depends on whether a snowpack exists, a history-conditioned selection (E1).

**Shortcuts and competitors**
- Strongest likely shortcut: a two-state degree-day / temperature-index model; cumulative snowfall minus cumulative positive degree-days; day-of-year climatology per station.
- Strongest competing model: LSTM / NS-Transformer (Liu 2025); conceptual SWE model (Duan 2024).
- Context-length or shuffle ablations: none found.

**NSMT configuration**
- Proposed patch / stride / tokens: 3 d / 3 d / 122 tokens (one water year). Alternative: 7 d / 52 tokens.
- Physical duration per token: 3 days.
- Branch half-lives: 7.2 / 15.6 / 32.2 / 65.5 days (3-d tokens); 16.9–152.8 days (7-d tokens).
- Non-overlapping history lags: 0–9, 10–30, 31–90, 91–180, 181–365 days.
- Required input and head changes: multivariate exogenous embedding; static site attributes; regression head; zero-floor output.
- Estimated runtime / memory and basis: small (station-days, 1-D). No hour estimate.

**Diagnostics**
- Training-free diagnostics: matched pairs with the same day of year and similar last-14-day weather but different cumulative snowfall; NSE of a calibrated degree-day model.
- Low-cost screening models: degree-day model, EWMA regression, GRU, position-aware Transformer, block-shuffle retrain.

**Falsification**
- Primary falsification condition: F vs degree-day model and vs M / P / shuffle. Support requires ≥ 3 % MSE reduction vs all.
- Failure statement: AA V1.

**Scores**
- Eligibility status: Pending (no single official split or license verified).
- Scores: A 17, B 9, C 7, D 24. Total 57.
- Unverified items: Duan numbers and window; Thapa details; SNOTEL license; Liu 2025 data release.

##### T4. CAMELS-US hourly, streamflow simulation (Gauch 2021 / MF-LSTM protocol): 57

**Dataset and access**
- Dataset / version: CAMELS-US 516 basins with NLDAS-2 hourly forcings and USGS hourly discharge. — [HESS 29:1749](https://hess.copernicus.org/articles/29/1749/2025/hess-29-1749-2025.pdf); [MTS-LSTM arXiv 2010.07921](https://arxiv.org/pdf/2010.07921)
- Primary task and target: hourly Q from up to one year of forcings.
- Official dataset URL: hourly assembly by Gauch 2021 (location and license **unverified**).
- Original benchmark papers: MTS-LSTM (Gauch 2021, HESS); MF-LSTM 2025.
- Official baseline code: neuralhydrology.
- License and access status: **unverified**.

**Data structure and split**
- Signal modality and sampling: hourly.
- Units: 516 basins.
- Standard split: train 1990-10-01…2003-09-30; validation 2003–2008; test 2008-10-01…2018-09-30.
- Independent statistical unit: basin.
- Published scores: median NSE 0.75 (MTS / sMTS / MF / naive 4320 h); 0.81 with mixed daily + hourly inputs (validation period).

**Hypotheses**
- C-a: as for T1.
- C-b: hourly event response (hours) vs seasonal storage (months). Multi-resolution architectures are state of the art. Coarsening old history loses nothing (E3 on this split), which supports "fixed patch + slow branches" as a cheaper alternative.
- C-c: as for T1.

**Shortcuts and competitors**
- Strongest likely shortcut: the daily-resolution model plus hourly disaggregation.
- Strongest competing model: MF-LSTM / MTS-LSTM.
- Context-length or shuffle ablations: MF-LSTM coarsening; naive 4320 h input.

**NSMT configuration**
- Proposed patch / stride / tokens: 24 h / 24 h / 180 tokens (6 months), or 6 h / 6 h over 60 days = 240 tokens. Fixed resolution per C-b.
- Physical duration per token: 24 h or 6 h.
- Branch half-lives: 2.4 / 5.2 / 10.7 / 21.8 days (24-h tokens); 14.5 / 31 / 64 / 131 h (6-h tokens).
- Non-overlapping history lags: 0–6 h, 6–24 h, 1–3 d, 3–14 d, 14–180 d.
- Required input and head changes: as for T1, plus an hourly-target head.
- Estimated runtime / memory and basis: about 516 × 113,976 ≈ 58.8 M hourly targets (subsampling required). MF-LSTM reference ~7 h on a V100. Highest cost in this domain.

**Diagnostics**
- Training-free diagnostics: event-scale matched pairs (same 24-h rainfall, different 30-day antecedent).
- Low-cost screening models: daily model + disaggregation; MF-LSTM reference.

**Falsification**
- Primary falsification condition: F vs homogeneous τ and single τ at fixed 6-h tokens. Support requires ≥ 3 % MSE reduction.
- Failure statement: AA V2.

**Scores**
- Eligibility status: Pending.
- Scores: A 14, B 11, C 7, D 25. Total 57.
- Unverified items: hourly data license and location.

##### T5. GEFCom2012 / 2014 electricity load with temperature: 56

**Dataset and access**
- Dataset / version: GEFCom2012 load (20 zones; used by Wang et al. 2016) and GEFCom2014-L / -E. — [EconPapers](https://econpapers.repec.org/RePEc:eee:intfor:v:32:y:2016:i:3:p:585-597); [Hong blog](https://blog.drhongtao.com/2017/03/gefcom2014-load-forecasting-data.html)
- Primary task and target: hourly load given hourly temperature (and calendar), ex-post (actual temperature). Excludes load lags for a C-a / C-b test (inference).
- Official dataset URL: IJF appendix / blog Dropbox.
- Original benchmark papers: GEFCom2014 IJF 32(3):896–913; Wang, Liu & Hong 2016.
- Official baseline code: none found.
- License and access status: **unverified**.

**Data structure and split**
- Signal modality and sampling: hourly load and temperature from 25 stations (GEFCom2014).
- Units: 1 utility (GEFCom2014), 20 zones (GEFCom2012, correlated).
- Record length: 69 months load / 117 months temperature (round 1); GEFCom2014-E 9 / 11 years.
- Standard split: competition rolling monthly rounds (chronological).
- Independent statistical unit: zone / year (few).
- Published scores: recency effect improves on the benchmark by 18–21 % (aggregate) and 12–15 % (bottom level).

**Hypotheses**
- C-a: the same current temperature and hour give different load depending on the previous hours' and days' temperatures (building thermal inertia). E2 via the recency effect.
- C-b: lagged hourly temperatures plus several daily moving averages each add explanatory power (E2; exact single-vs-multi comparison **unverified**).
- C-c: heating vs cooling regime decides the sign; mostly seasonal (weak).

**Shortcuts and competitors**
- Strongest likely shortcut: calendar plus a fixed bank of temperature moving averages (Tao's Vanilla + recency MLR).
- Strongest competing model: MLR with recency; GBM (LightGBM with rolling features). — [arXiv 2305.05575](https://arxiv.org/pdf/2305.05575)
- Context-length or shuffle ablations: lag / MA count selection (paywalled).

**NSMT configuration**
- Proposed patch / stride / tokens: 6 h / 6 h / 28 tokens (7 days).
- Physical duration per token: 6 h.
- Branch half-lives: 14.5 / 31.1 / 64.4 / 131 h.
- Non-overlapping history lags: 0–6 h, 6–24 h, 1–2 d, 2–4 d, 4–7 d.
- Required input and head changes: exogenous temperature (multi-station) + calendar embedding (identical for controls); regression head for the hourly load at the last step.
- Estimated runtime / memory and basis: tiny (one utility, about 50k hourly targets per zone). No hour estimate.

**Diagnostics**
- Training-free diagnostics: partial correlation of the load residual (after calendar) with temperature MAs at 6 h / 1 d / 2 d / 4 d / 7 d; matched pairs with the same hour, temperature and weekday but different previous 2-day mean temperature.
- Low-cost screening models: MLR vanilla; MLR + recency; single EWMA; multi-EWMA; GRU; Transformer; block-shuffle retrain.

**Falsification**
- Primary falsification condition: F vs MLR + recency and vs single-τ. Support requires ≥ 3 % MAPE / MSE reduction.
- Failure statement: AA V2.

**Scores**
- Eligibility status: Pending (license, D2 small).
- Scores: A 15, B 13, C 5, D 23. Total 56.
- Unverified items: license, exact lag / MA results, zone count per year.

##### T6. GEMS-GER, weekly groundwater-level simulation: 54

**Dataset and access**
- Dataset / version: GEMS-GER (ESSD 18:77, 2026). — [ESSD](https://essd.copernicus.org/articles/18/77/2026/)
- Primary task and target: weekly head from 52 weeks of meteorological inputs (plus static). No head inputs.
- Official dataset URL: [Zenodo 15530171](https://doi.org/10.5281/zenodo.15530171).
- Original benchmark paper: Ohmer et al. 2026.
- Official baseline code: [Zenodo 17855212](https://doi.org/10.5281/zenodo.17855212); GitHub KITHydrogeology/GEMS-GER (snippet).
- License and access status: open access; license **unverified**.

**Data structure and split**
- Signal modality and sampling: weekly.
- Units: 3,207 wells.
- Record length: 1991–2022.
- Standard split: train 1991–2007, validation 2008–2012, test 2013–2022 (same wells).
- Independent statistical unit: well (spatially clustered).
- Published scores: median NSE CNN 0.52, LSTM dynamic 0.44, LSTM dynamic + static 0.50 (Table 3).

**Hypotheses**
- C-a: the head under the same recent recharge depends on the multi-season storage state. E2 (authors: 52 weeks may be too short for deep / unsaturated-zone wells).
- C-b: fast (event recharge) vs slow (inter-annual) components. E2 physical.
- C-c: weak.

**Shortcuts and competitors**
- Strongest likely shortcut: the input set already contains HYRAS soil moisture and ERA5-Land SWE / runoff (model states). This must be removed for the C-a test. Also seasonality, and response-function (Pastas-type) regression, which equalled AI in the 2022 challenge. — [HESS 28:5193](https://hess.copernicus.org/articles/28/5193/2024/hess-28-5193-2024.html)
- Strongest competing model: single-well CNN (0.52).
- Context-length or shuffle ablations: none (52 weeks fixed).

**NSMT configuration**
- Proposed patch / stride / tokens: 2 weeks / 2 weeks / 52 tokens (104 weeks). Also the official 1 week × 52.
- Physical duration per token: 2 weeks (or 1 week).
- Branch half-lives: 4.8 / 10.4 / 21.5 / 43.7 weeks (2-week tokens); 2.4–21.8 weeks (1-week tokens).
- Non-overlapping history lags: 0–4, 5–13, 14–26, 27–52, 53–104 weeks.
- Required input and head changes: multivariate exogenous embedding; static conditioning; per-well normalisation from training years only.
- Estimated runtime / memory and basis: about 3,207 × (884 − 52) ≈ 2.67 M training targets (arithmetic). No hour estimate.

**Diagnostics**
- Training-free diagnostics: cross-correlation of head with precipitation-minus-ET sums over each lag bin; wells whose best lag is > 52 weeks.
- Low-cost screening models: Pastas-like gamma response-function regression; single / multi EWMA; global LSTM (official).

**Falsification**
- Primary falsification condition: F (without state inputs) vs multi-EWMA regression and M / P / shuffle at 104 weeks. Support requires ≥ 3 % MSE reduction.
- Failure statement: AA V2.

**Scores**
- Eligibility status: Pending (license).
- Scores: A 13, B 11, C 6, D 24. Total 54.
- Unverified items: license; whether static features include long-term head statistics (leakage check).

##### T7. Caravan, global daily streamflow simulation: 50

**Dataset and access**
- Dataset / version: Caravan (Sci. Data 2023); Zenodo record 7944025 shows a "latest" v1.6 (2025) in the search snippet, **unverified**. — [PMC9887008](https://pmc.ncbi.nlm.nih.gov/articles/PMC9887008/); [Zenodo](https://zenodo.org/records/7944025/latest)
- Primary task and target: daily Q from ERA5-Land forcings plus static attributes, across 7 regions.
- Official dataset URL: Zenodo (above).
- Original benchmark paper: Kratzert 2023 (no baseline in the paper).
- Official baseline code: neuralhydrology (supports Caravan; not checked).
- License and access status: "all data openly licensed" per the paper; per-source license folder not read.

**Data structure and split**
- Signal modality and sampling: daily, 1981–2020.
- Units: 6,830 basins (HYSETS 4,621 dominates).
- Standard split: none in the paper. Candidate: Kratzert-style temporal split per region, or region hold-out.
- Independent statistical unit: basin / region.
- Published scores: none in the paper.

**Hypotheses**
- C-a / C-b / C-c: as for T1. Use as an external replication (e.g., CAMELS-AUS / CL / BR / GB subsets).

**Shortcuts and competitors**
- Strongest likely shortcut: the same as T1, plus ERA5-Land soil-moisture and SWE state columns (must be excluded).
- Strongest competing model: LSTM (neuralhydrology).
- Context-length or shuffle ablations: none.

**NSMT configuration**
- Proposed patch / stride / tokens, branch half-lives, lags and head changes: as for T1.
- Estimated runtime / memory and basis: a subset (e.g., non-HYSETS ~2,209 basins) is advised; cost scales with basin count. No hour estimate.

**Diagnostics**
- Training-free diagnostics and low-cost screening models: as for T1.

**Falsification**
- Primary falsification condition: pre-registered replication of the T1 verdict on ≥ 2 non-US regions.
- Failure statement: AA V1.

**Scores**
- Eligibility status: Pending (no standard split or baseline).
- Scores: A 13, B 11, C 7, D 19. Total 50.
- Unverified items: version, per-source licenses, published Caravan LSTM baselines.

#### (4) Excluded candidates with reasons
- **CAMELS-US / any basin set with lagged observed streamflow (AR / DA nowcast).** The persistence shortcut dominates: median NSE 0.796 → 0.879 from a 1-day lag ([HESS 26:5493](https://hess.copernicus.org/articles/26/5493/2022/hess-26-5493-2022.html)), and the 1-day forecast is "achieved by simply setting the forecast equal to the previous day's runoff" ([HESS 29:6811 §3.2](https://hess.copernicus.org/articles/29/6811/2025/hess-29-6811-2025.pdf)). Excluded as a C-a test (AA: "current observation sufficient").
- **Liu 2025 long-horizon forecasting (7–60 d)**: near-zero skill (LSTM KGE −0.03 at 30 d), so there is no stable target signal ([same](https://hess.copernicus.org/articles/29/6811/2025/hess-29-6811-2025.pdf)).
- **Monash Saugeen River Flow**: a single series with no forcings; univariate autoregression with no independent units ([Monash Table 1](https://ar5iv.labs.arxiv.org/html/2105.06643)).
- **Monash Weather, KDD Cup 2018**: univariate series without drivers; KDD has pollutants only ([same](https://ar5iv.labs.arxiv.org/html/2105.06643)).
- **Solar / wind power (Monash Solar, Wind Farms, Solar Power, Wind Power; SKIPP'D)**: power is an instantaneous function of measured irradiance / wind; without drivers it is persistence; SKIPP'D is image-based (E1 reasoning; [SKIPP'D](https://arxiv.org/pdf/2207.00913v1.pdf)).
- **LTSF Weather (Jena, 21 channels, one site)**: no independent units; lookback preferences reflect channel-independent model design ([Abdelmalak 2026](https://arxiv.org/html/2502.09683v3)).
- **CEREn**: Irish CER smart-meter data, access by application (M2 not met, **unverified**). **ClmUS-T/R**: derived gridded climate series ([Butera 2026 App.](https://arxiv.org/html/2606.01999)).
- **Not excluded but diagnostic-only** (A3 / position shortcuts dominate):
  - Traffic (METR-LA, PEMS-BAY, PEMS04/08, LargeST), because of STID / STEP evidence.
  - LTSF Electricity / Traffic, where gains plateau at one week (periodicity).
  - BDG2 / GEPIII and BuildingsBench (calendar / persistence).
  - The 2022 groundwater challenge (4 wells, but a valuable impulse-response-function shortcut test).

### Inferences
- **Why no C-a / C-b specialist emerged.** The rubric caps E2 at 75 %, so A2 ≤ 9 and B2 ≤ 6 without same-task ablations. No hydrology or energy paper retrained on shuffled history or compared single-vs-multi-decay. The highest achievable B under the current literature is about 13–15.
  - Reaching the specialist thresholds would require the NSMT team's own Stage-1 screening (AA §4b), but that cannot feed back into these selection scores (AA §4g rule 4).
- **Recommended ordering for this domain** (literature-only):
  1. CAMELS-US daily (C-a + C-b; best splits, baselines and license).
  2. GEFCom load + temperature (cheap C-b with a known multi-moving-average shortcut, ideal for the "beats validation-selected single τ and fixed multi-MA" test).
  3. SNOTEL SWE (cleanest order-through-clipping C-a structure, once a split is fixed).
  - Optional: CAMELS-GB as a second-region replication; GEMS-GER for slow-store C-b, with state inputs removed.
- **Most likely negative outcome to pre-register.** A fixed multi-EWMA / response-function regression plus static and day-of-year features will come within 3 % of any neural model on CAMELS, GEMS-GER and GEFCom. The groundwater challenge (lumped ≈ AI) and the recency-effect literature both point this way. A null result here would support the AA V2 failure sentence rather than contradict the architecture.
- **C-c is weakly served in this domain.** The only natural history-conditioned-selection structure is "temperature matters only if a snowpack exists" (snow basins, SWE). The C-c primary candidate should come from other domains (e.g., DWC in AA §4f).

### Gaps
**(5) Unverified items**
- **Licenses:**
  - CAMELS-GB.
  - CAMELS-CL / BR / AUS / CH (individually).
  - LamaH-CE v1.0 license text (CC BY-SA 4.0 seen only in earlier records).
  - GEMS-GER.
  - BDG2.
  - GEFCom2012 / 2014.
  - KnowAir / KnowAir-V2.
  - ThermBuild.
  - SNOTEL / NRCS.
  - CAMELS-US hourly assembly.
  - neuralhydrology code.
  - Groundwater challenge data files (repository GPL-3.0 only).
- **Numbers seen only in search snippets:**
  - BuildingsBench NRMSE (12.96 / 77.20 vs 16.68 / 77.88).
  - GEPIII team feature counts.
  - LargeST license (CC BY-NC 4.0).
  - EGU24 "3-year > 1-year".
  - Saranathan SWE accuracy.
  - GIFT-Eval size.
  - TFB lookback protocol.
  - KnowAir splits.
- **Inaccessible full texts:**
  - Wang, Liu & Hong 2016 IJF (paywall; exact lag / MA counts).
  - Duan 2024 WRR (escholarship empty; station count, look-back N, scores).
  - Thapa et al. AAAI 2024 (bot block).
  - Liu et al. 2024 J. Hydrol. Transformer numbers.
  - MTS-LSTM (Gauch 2021) not opened directly.
  - Gauch 2020 journal version.
- **Not found in the literature:**
  - Day-of-year-climatology and linear-reservoir NSE on the Kratzert CAMELS split.
  - Time-step shuffle retraining in any hydrology / energy task.
  - Single-vs-multi-decay comparisons.
  - A public traffic hysteresis / capacity-drop labelled dataset.
  - Air-quality context-length ablations.
  - Daily CAMELS LSTM training time (Nearing 2022 "<5 min simulation" GPU time has unclear meaning).
- **Not searched:**
  - ProbTS.
  - WeatherBench 2.
  - PUB (basin-hold-out) CAMELS protocols.
  - ISMN license details.
  - HYSETS standalone.
  - Ecobee Donate-Your-Data (restricted access, not checked).
- **Potential leakage to check before use:**
  - Whether CAMELS static climate indices span the test period.
  - GEMS-GER model-state inputs (soil moisture, SWE, runoff) and imputed values in the evaluation.
  - Caravan ERA5-Land state columns.
  - Overlapping sliding windows at split boundaries (start test windows after a full-window warm-up).
- **Discrepancy:** Lees 2022 abstract "R² > 0.8" vs §3.1 median correlations 0.77–0.90 (flagged by my reading tool, not independently checked).
- **Carried from audit Z, not re-fetched here:** PatchTST Table 9 and DLinear Table 3 values; TS-LIF Table 3 (12 / 168 traffic inputs).
