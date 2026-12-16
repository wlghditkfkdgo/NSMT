# SNN time-series benchmarks and published evidence that order / history matters on real continuous signals (search date 2026-12-16)

Reading conventions

- Fixed search question (from audit AA §4.0): "Find continuous-valued time-series tasks in which locally similar observations require different predictions because of the ordered, accumulated, or selectively relevant history that precedes them, with established public benchmarks and feasible evaluation costs."
- This note extends, and does not repeat, `NSMT/research_notes/순서와 축적이 중요한 시계열 과제 후보/snn_sequence_benchmarks.md` and `order_evidence_methods.md` (both 2026-11-26), `ETT에서 순서 정보 미사용 근거/ett_data_and_snn_papers.md`, and audits Z / AA (`/home/yschoi/codex_audit_qa16_20261215/{Z/out_datasets_Z.md, AA/out_contrib_AA.md}`). Items from those notes appear only as one-line rows marked "(prior note)" so that the tables are complete; their numbers were not re-read in this session.
- "Verified" = I read the cited table / section in this session (arXiv HTML, or the PDF converted with `pdftotext`). "Abstract only" = only the landing page was read. "Snippet only" = seen only in a search-engine result; treated as unverified.
- Page numbers are printed page numbers of the PDF unless noted. Abbreviations: F = full NSMT model, M = memoryless control, P = position-only control, NoTD = "no temporal dependency" training (state cut at every step), LOSO = leave-one-subject-out, MF1 = macro-F1, PA = point adjustment, EWMA = exponentially weighted moving average.
- NSMT branch half-lives used in proposals: with Euler decay factor (1 − 1/τ) per token, τ = 4 / 8 / 16 / 32 tokens gives half-lives of 2.41 / 5.19 / 10.74 / 21.83 tokens (my computation; consistent with AA's "τ 16 reaches 50.83 % in 11 steps").

---

## (a) Which datasets and tasks does the 2023–2026 SNN time-series literature use, and what memory / order / context / timescale ablations does it report?

### Takeaway
The spiking time-series papers of 2023–2026 evaluate almost only on two forecasting protocols, the SeqSNN set (METR-LA / PEMS-BAY with 12 input steps, Solar / Electricity with 168) and the LTSF set (ETT / Weather / ECL / Traffic / Exchange with 96 input steps), plus an irregular Wikipedia-traffic task (SEDformer). **None of them reports a memoryless (state-reset) control, a per-sample order-shuffle retrain, or a neuron-timescale ablation on a real continuous signal.** Memory is shown only on synthetic tasks (delayed spiking XOR, STORE–RECALL, selective copying, adding) or with the NoTD probe on the Neuromorphic Sequential Arena (NSA) tasks. The continuous-signal tasks in this literature that have *any* published history evidence are WISDM gyroscope HAR and OpenBMI EEG motor imagery (NoTD −13.5 / −12.7 points), QTDB ECG wave labelling (memory-bearing neurons +8–10 points over LIF), and forecasting look-back sweeps. None of these shows an *order* requirement.

### Cited Findings

**Table A — SNN-literature dataset table** (continuous vs event input; which history controls are reported)

| Paper (venue / status) | Data and tasks | Input | Window / length | Memoryless / state-reset | Order / shuffle | Context length | Timescale / decay | Source |
|---|---|---|---|---|---|---|---|---|
| SeqSNN (ICML 2024) | METR-LA, PEMS-BAY, Solar, Electricity; horizons 6/24/48/96 | Continuous, spike-encoded (conv / delta / repetition encoder) | T = 12 (traffic) / 168 (Solar, Electricity) (App. A.1, Table 4) | None; Spike-TCN resets membrane each data step, discussed qualitatively | None | None ("different lengths of historical observations" only, §4.3.1) | Ts ∈ {4, 8, 12, 16} sub-steps "relatively stable" (Fig. 4a,b); decay β ∈ {0.99 … 0.80}: R² "noticeably decreases as β increases" (Fig. 4c,d; values only in figure); encoder Table 2 | [SeqSNN HTML](https://arxiv.org/html/2402.01533) |
| TS-LIF (ICLR 2025) | Same four sets; delayed spiking XOR | Continuous | Context 12 or 168 (Table 3) | None | None | "Timesteps" 24 / 96 / 168 on Solar H24 and Electricity H96: largest gain 24 → 96 (Fig. 5; values only in figure) | Neuron comparison with GRU backbone, e.g. METR-LA H96 R² TS-LIF 0.329 vs TC-LIF 0.259 (Table 8); XOR delay 10/20/30/40/50: LIF 0.748/0.504/0.504/0.500/0.500, TS-LIF 0.994/0.977/0.791/0.585/0.585 (Table 11) | [TS-LIF HTML](https://arxiv.org/html/2503.05108v1) |
| CPG-PE (NeurIPS 2024) | Same four sets; text; image | Continuous | 12 / 168 | None | PE ablation: Spikformer w/o PE avg R² .719, relative PE .733, CPG-PE .744; SpikeRNN .768 → .773 (Table 1) (prior note) | None | None | [CPG-PE](https://arxiv.org/abs/2405.14362) |
| Relative PE for SNN (arXiv 2501.16745 v3) | Same four sets (SeqSNN framework); AGNEWS / IMDB; image | Continuous | 12 / 168 (Table S3) | None | PE variants only. Avg R² (table extraction garbled; re-check PDF): Spikformer Conv-PE .733, CPG-PE .744, Spikformer-XNOR Gray-PE .750; Spikformer + ALiBi .413 (Table 1) | Short (12) vs long (168) discussed for Gray- vs Log-PE (§5.2, §5.7) | None | [RPE HTML](https://arxiv.org/html/2501.16745v3) |
| SpikF (ICML 2025) | ETTh1/h2/m1/m2, Weather, ECL, Traffic, Exchange | Continuous | L = 96 | Removing the only token-mixing module ("Feature Extraction w/o") changes ETTh1 / ETTm1 MSE ≤ 0.001 (Table 4) (prior note) | "Uniformly shuffled" input: SpikF 0.8 % MAE gain from order, iTransformer none (App. A.1; dataset unnamed) (prior note) | Look-back 48 → 720 on ETTh2 / ETTm2: avg MSE −9.0 % (Fig. 5) (prior note) | Ts ∈ {1 … 16}: avg variation 3.7 % (Fig. 4) (prior note) | [SpikF PDF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wu25m/wu25m.pdf) |
| SpikF-GO (ECML-PKDD 2026, arXiv) | 8 sets incl. ECG, Solar, METR-LA, Traffic | Continuous | 12 → 12 | None | None | "Increasing the input window from L = 96 to L = 168 yields negligible improvement" (prior note) | None | [SpikF-GO](https://arxiv.org/html/2606.13901) |
| SpikeSTAG (arXiv 2508.02069); SH²RFSSM (ICML 2026, PMLR 306); closed-loop SSM SNN (arXiv 2610.28495) | ETT (and others) | Continuous | 96 (and 48 / 720 for the last) | None | None | Context 48 / 96 / 720 compared only for activations (last paper) | None (prior note) | [ett_data_and_snn_papers.md, prior note](https://arxiv.org/abs/2508.02069) |
| SpikeLite (arXiv 2609.35097) | SeqSNN set + LTSF set (ECL, Weather, ETT×4, Traffic, Exchange) | Continuous; parallel LIF branches with learnable decays over raw steps (FSSE) | 96 (LTSF); SeqSNN configs | None | None | None | Only module removal: Traffic avg MSE 0.479 → 0.489 w/o FSSE, 0.602 w/o channel attention (§5.4, Fig. 4); Weather H96 .158 → .172 w/o FSSE (App. D, Table 8). Branch number / decay not ablated. App. H: "The current benchmarks provide regularly sampled, fully observed windows" | [SpikeLite HTML](https://arxiv.org/html/2609.35097v1) |
| SEDformer (arXiv 2602.02230, "under review") | Wiki2000 (200 pages), WikiArticle (300 pages), daily, made irregular by random masking at 25 / 50 / 75 % | Continuous, irregular | 90-day history → 30-day forecast (§5.1.1) | None | None | Not varied | w/o Event-Aligned LIF (vanilla LIF), Wiki2000 25 %: MSE 9.19 → 10.95 (×10⁻³) (Table 4); τ sensitivity only qualitative (§5.6, Fig. 6); no SNN baseline rows (Table 2) | [SEDformer HTML](https://arxiv.org/html/2602.02230v2) |
| SpikySpace (arXiv 2601.02411) | METR-LA, PEMS-BAY, Solar, Electricity; horizons 3/6/12/24 | Continuous | 12 / 12 / 168 / 168 (Table 5) | None | None | None | Timestep T 1–15 "nearly flat" (Fig. 4); other ablations only on activation approximations (Tables 3–4) | [SpikySpace HTML](https://arxiv.org/html/2601.02411) |
| SpikingTSF (GitHub library, 2026) | ETTh1/h2/m1/m2 only | Continuous | seq_len 96, horizons 96–720 | None | None | None | None; 12 SNN models (SpikF-GO, SpikF, Spikformer, Spikingformer, QKFormer, TSGRU, TSTCN, TSFormer, iSpikformer, SpikeRNN, SpikTCN, SpikGRU); leaderboard empty | [SpikingTSF](https://github.com/spikora/SpikingTSF) |
| Neuromorphic Sequential Arena (IJCAI 2025) | AL (synthetic), WISDM gyroscope HAR (200 steps), OpenBMI EEG-MI (500), SLoClas sound localisation (500), DVS-Lip (event, excluded), N-DNS denoising, AISHELL ASR | Mixed | 200–3,751 steps | **NoTD probe** (STBP / SDBP / NoTD): HAR 81.27 / 76.29 / 67.75; EEG-MI 65.20 / 57.48 / 52.48; SSL 8.88 / 5.79 / 3.45 (Table 2) (prior note) | None | AL length user-defined | Neuron-model comparison (Table 3) (prior note) | [NSA](https://arxiv.org/abs/2505.22035) |
| SNN temporal-processing survey (IEEE TNNLS 2026) | PTB, PS-MNIST, Binary Adding; NoTD probe on GSC, SHD, SSC, TIMIT | Mixed (SHD/SSC event) | 70–2,400 | NoTD probe (Table I; Fig. 6) (prior note) | PS-MNIST is a fixed permutation, not a shuffle (prior note) | Binary Adding length adjustable | Neuron table (Table V) (prior note) | [Ma et al.](https://arxiv.org/abs/2502.09449) |
| PMSN (IEEE TNNLS 2026) | S/PS-MNIST, SHD (event), sCIFAR, UEA-6 (EigenWorms 17,984 … Heartbeat 405), PPG-DaLiA (49,920) | Mixed | up to 49,920 | Not reported in prior reading | None | None | Multi-state neuron vs others (Tables II–V) (prior note) | [PMSN](https://arxiv.org/abs/2408.14917) |
| DH-SNN (Nat. Commun. 2024) | Delayed / multi-timescale spiking XOR, SHD, SSC (event), S/PS-MNIST, GSC, TIMIT, DEAP EEG, NeuroVPR (event) | Mixed | — | Reset "cleans the memorized historic information" (Fig. 3c) (prior note) | None | SHD bin 8 → 1 ms (Fig. 3g) (prior note) | Heterogeneous dendritic timescales; multi-timescale XOR (synthetic) (prior note) | [DH-SNN](https://www.nature.com/articles/s41467-023-44614-z) |
| TC-LIF (AAAI 2024) | S/PS-MNIST, GSC, SHD, SSC | Mixed | 784 / 250 / 101 | None | Fixed permutation only | None | Two-compartment vs LIF (Table 1) (prior note) | [TC-LIF](https://arxiv.org/abs/2308.13250) |
| P-SpikeSSM (ICLR 2025) | psMNIST, raw Speech Commands SC10 / SC35 (16,000 samples), LRA | Mixed | up to 16 K | None | None | None | None (prior note) | [P-SpikeSSM](https://arxiv.org/abs/2406.02923) |
| Time-variant spiking neuron TV-MCN (arXiv 2610.23981) | GSC; SHD, SSC, DVS128 Gesture (event); synthetic Adding, Selective Copying, 20D STORE–RECALL, MAD ICR / Noisy ICR, Induction | Mixed | Not stated in text read | Selective copying: full 93.46 % token acc. vs 7.20 % without internal-time modulation, 61.24 % without dynamic B/C (Table 5) | None | Length generalisation on Induction (Fig. 3, no table) | Internal time Δt lowered during STORE (Fig. 6, qualitative). Motivation: "Such time-invariant rules limit the ability of neurons to adjust information processing" (Abstract / §1) | [TV-MCN HTML](https://arxiv.org/html/2610.23981v1) |
| LRF-Dyn (arXiv 2603.19290) | ImageNet-1K, ADE20K, CIFAR-100 only | Static images | — | — | — | — | Receptive-field size Ω ≤ 1/3/5 on CIFAR-100 (Table 3). **Not a time-series paper** | [LRF-Dyn HTML](https://arxiv.org/html/2603.19290v1) |
| ChronoPlastic SNN (arXiv 2601.00805) | Datasets not named on abstract page | Unknown | — | Search snippet claims removing the slow trace "collapses CPSNN to a short-memory model" (unverified) | — | "long-gap temporal dependencies" | Multiple traces + learned time-warping | [Abstract only](https://arxiv.org/abs/2601.00805) |
| Masked-timestep SNN for TSC (PeerJ CS 2026) | 49 univariate UCR datasets, ≤ 5 timesteps | Continuous | UCR lengths | — | — | — | — | [Snippet only](https://peerj.com/articles/cs-3460) |
| TAFNet, time-adaptive fractional LIF (ICLR 2027 submission) | Irregular multivariate forecasting, "real-world datasets" (not named in abstract) | Continuous, irregular | — | Abstract claims "persistent historical memory" via a fractional kernel; no ablation read | — | — | Interval-aware fractional decay | [OpenReview abstract](https://openreview.net/forum?id=IEAVz5ihi7) |
| LIF recurrent memory micro-circuit (ICML 2026) | PS-MNIST 96.52 %; "long sequence tasks" incl. speech per abstract | Mixed | — | Architectural memory module vs ALIF / TC-LIF / LSTM | — | — | — | [OpenReview abstract](https://openreview.net/forum?id=xwQytK4Yio) |
| SPE, spiking positional encoding (ICML 2026) | Thirteen NLP benchmarks | Text | — | — | Position via PE-LIF thresholds | — | — | [OpenReview abstract](https://openreview.net/forum?id=tr8Qv2X5pq) |
| SHaRe-SSM, second-order spiking SSM for wearables (NeurIPS 2025 TS4H workshop) | Classification / regression on "ultra-long sequences" up to 50 k steps (datasets not named in abstract) | Continuous | ≤ 50 k | — | — | — | — | [OpenReview abstract](https://openreview.net/forum?id=hv52KEOshb) |
| Task-aware LIF time constants (arXiv 2508.20121) | Static image, dynamic image, biosignal TSC (datasets not named in abstract) | Mixed | — | — | — | — | Leak time-constant sweep: "inference accuracy peaks at specific LTC ranges, with significant degradation beyond this optimal band" | [OpenAlex abstract](https://doi.org/10.48550/arxiv.2508.20121) |
| QTDB ECG wave labelling (Yin 2021; BRF ICML 2024; SE-adLIF Nat. Commun. 2025; Rhythm-SNN) | Per-step P / PQ / QR / RS / ST / TP labels | Continuous ECG converted to 4 level-crossing spike channels | full records | Recurrent LIF 77.8 ± 1.85 vs adaptive / resonating neurons 85.9–88.18 (SE-adLIF Table 2) (prior note) | None | None | Neuron type only | [SE-adLIF](https://arxiv.org/abs/2408.07517) |
| NeuroBench (Nat. Commun. 2025) | Primate reaching (cortical spike counts), Mackey-Glass, keyword FSCIL, event detection | Spike-derived / synthetic | — | Stateless ANN needs a 50-sample buffer to match the stateful SNN (Table 4) (prior note) | None | None | None | [NeuroBench](https://arxiv.org/abs/2304.04640) |

Event / spike benchmarks used in the same literature, listed only to describe it and **excluded** by the continuous-signal constraint: SHD, SSC, N-MNIST, CIFAR10-DVS, DVS128 Gesture, DVS-Gesture-Chain, DVS-Lip, NeuroVPR, N-TIDIGITS, and NeuroBench primate spike counts (prior note `snn_sequence_benchmarks.md`). Static-image sequence tasks (S/PS-MNIST, sCIFAR, LRA Image / Pathfinder) are also excluded as non-time-series.

**Which continuous-signal tasks in this literature carry evidence of long-range or ordered dependence**

- WISDM gyroscope HAR (200 steps) and OpenBMI EEG motor imagery (500 steps): accuracy falls 13.52 and 12.72 points when temporal state is cut (NoTD), on MLP SNN backbones (NSA Table 2) (prior note). This is accumulation evidence for a network whose only cross-time path is the neuron state. It does not test order, and audit Z notes that the NSA split mixes subjects' overlapping windows (NSA appendix p. 12) — [NSA](https://arxiv.org/pdf/2505.22035#page=12).
- QTDB ECG: per-step wave labels need the phase context; adaptive neurons beat recurrent LIF by about 8–10 points at equal size (prior note) — [SE-adLIF](https://arxiv.org/abs/2408.07517).
- Forecasting: longer look-back helps SpikF on ETTh2 / ETTm2 (−9.0 % MSE from 48 to 720) and TS-LIF from 24 to 96 timesteps, but SpikF-GO reports negligible gain from 96 to 168 (prior notes; TS-LIF Fig. 5) — [SpikF](https://raw.githubusercontent.com/mlresearch/v267/main/assets/wu25m/wu25m.pdf), [TS-LIF](https://arxiv.org/html/2503.05108v1).
- PPG-DaLiA (49,920 steps) and UEA EigenWorms are long, but no history or order ablation is published for them in SNN papers; for EigenWorms the non-SNN evidence (random-k beats last-k) points to coverage, not order (prior note) — [UnICORNN](https://arxiv.org/abs/2103.05487).

### Inferences
- The forecasting protocols that dominate SNN time-series work (12 / 168 / 96 input steps on traffic, solar, electricity, ETT) are the ones where the DNN literature finds periodicity and local order sufficient (section b). An SNN paper using them cannot show a benefit of carried neuronal state, which is what NSMT observed on ETT.
- NSMT's three controls (memoryless M, order-shuffled retrain, position-only P) have no counterpart in any 2023–2026 SNN time-series paper I found. Reporting them is new evidence regardless of sign (consistent with the prior note's conclusion).
- Papers that argue fixed LIF dynamics are too short-lived (TS-LIF, DH-SNN, TV-MCN, ChronoPlastic) support that claim only on synthetic tasks. The SNN community therefore lacks a real-signal task on which "longer or multi-timescale neuronal memory helps" has been demonstrated with controls.
- SEDformer's task is irregular because of random masking, so its gains concern event alignment of sparse samples, not a target defined by ordered history.

### Gaps
- ChronoPlastic SNN: datasets and ablation values not read (abstract page only).
- Masked-timestep SNN (PeerJ 2026) and "Curriculum design helps SNNs classify time series" (arXiv 2401.10257; datasets not named on the abstract page): not read in full.
- PMSN: whether a memoryless control exists for UEA / PPG-DaLiA was not re-checked in this session.
- SpikingTSF `RESULTS.md` was not opened; the README leaderboard is empty.
- The Relative-PE Table 1 row-to-label mapping was garbled in extraction and must be re-read from the PDF before quoting.

---

## (b) Which published order / history tests on real data exist, which real datasets lose substantially when order or history is removed, and which are solved by pooling, local features or periodicity?

### Takeaway
Published history evidence on real continuous data comes in three forms. (i) Look-back / context-length sweeps: gains usually saturate at about two seasonal periods and are attributed to identifying the generating process or to periodicity rather than to long memory. (ii) Inter-window context in activity and sleep recognition: worth +5–16 macro-F1 points in HAR and +0.08–0.10 in Capture-24, but most of it is recovered by a first-order HMM or recurrent smoothing over labels. (iii) Physical-state regression (hydrology, motor temperature): long input clearly helps (CAMELS NSE 0.56 → 0.81 from 7- to 365-day look-back in one basin), but linear models on four fixed EWMA spans are nearly as good as recurrent nets. I found **no** per-sample shuffle-with-retrain study on a real continuous benchmark that also includes a position-aware control. Retrain-with-shuffle evidence exists only for event sequences (EBES), the UCR archive (fixed permutation), and NLP / video (prior note).

### Cited Findings

**Table B — order / history evidence on real data** (new rows first, then prior-note rows for completeness)

| Dataset (signal) | Test | Effect size | Reading | Source |
|---|---|---|---|---|
| Capture-24 (wrist accelerometer, 100 Hz, 151 participants; test = P101–P151) | Add a post-hoc HMM over 10-s windows; BiLSTM over up to 8 windows (80 s) | Intensity MF1: RF .711 → .789, XGBoost .693 → .783, CNN .716 → .800, RNN .776 → .787. ADL MF1: RF .388 → .486, CNN .485 → .576, RNN .534 → .537 (Table 5) | Inter-window context is worth about +0.08–0.10 MF1, but a label-transition HMM recovers most of it ("HMM consistently achieves big improvements") | [Capture-24, Sci. Data 2024](https://arxiv.org/html/2402.19229v1) |
| WEAR, Wetlab, Hang-Time, RWHAR, Opportunity, SBHAR (inertial HAR, LOSO) | Causal inter-window LSTM (DeepConvContext) vs single-window DeepConvLSTM | MF1 +4.83 / +10.54 / +6.82 / +14.39 / +6.59 / +16.53; average 49.09 → 59.04. Inter-window LSTM 59.04 > attention 56.17 > Transformer 53.50 (unidirectional) (Tables 1–2) | Context across windows helps a lot under LOSO. In scripted protocols (e.g. SBHAR) the context may encode the script order, so this is not clean history evidence | [DeepConvContext, arXiv 2505.20894](https://arxiv.org/html/2505.20894v1) |
| WEAR 3rd challenge (windows shuffled at test) | Recover neighbour / successor windows | Stacking neighbour + successor features +0.051 MF1; seam matching finds the true successor in 83.9 % of cases but changes MF1 by −0.0001 | Order can be partly recovered from content; recovered order adds little once neighbour features are stacked | [Technical report, arXiv 2610.32398](https://arxiv.org/abs/2610.32398) |
| SHHS (sleep EEG, 30-s epochs) | Sequence length 20 → 100 → 200 epochs | SeqSleepNet acc. 87.2 → 87.4 → 87.5; SleepTransformer 87.7 → 86.6 → 86.3 (Table I). L-SeqSleepNet at 200: 88.4 acc., MF1 81.6 (Table IV); N1 F1 49.1 → 51.1, REM 88.2 → 89.8 vs SeqSleepNet-20 (Table III) | Whole-cycle (about 90-min) context gives about 1 point and needs a hierarchical design. Flat attention gets worse with longer input | [L-SeqSleepNet, IEEE JBHI 2023](https://ar5iv.labs.arxiv.org/html/2301.03441) |
| CAMELS-US, 10 basins (daily meteorology → discharge) | LSTM look-back 7 / 15 / 30 / 180 / 365 days | Best at 180 / 365 days in all basins but one (basin 7 best at 30 / 180 days); basin 4 NSE 0.56 (7 d) → 0.81 (365 d); basin 3 RMSE 1.92 → 1.45 (Table 3) | Months of history matter (snow and soil storage). Shuffle and position controls were not run | [Wang & Karimi, HESS 2022](https://hess.copernicus.org/articles/26/2387/2022/) |
| Electric-motor temperature (permanent-magnet temperature from currents, voltages, speed, coolant) | Four EWMA spans (+ moving std) as inputs to every model | Test MSE (°C²): OLS 3.10 (109 parameters), MLP 3.20, RNN 3.26 (1.9 k), CNN 1.52 (67 k), RF 16.26, k-NN 26.10 (Table III, p. 6; EWMA definition Sec. III-A, p. 4) | Fixed multi-timescale exponential traces plus a linear read-out are about as good as an RNN. This is the strongest C-b competitor, and it is close to NSMT's own branch design | [Kirchgässner et al., arXiv 2001.06246 (IEEE TEC 2021)](https://arxiv.org/pdf/2001.06246) |
| Electricity, Traffic, Volatility, Retail (TFT) | Remove the LSTM local-processing layer (replace with positional encoding) or replace self-attention with a fixed matrix | Temporal components give "P90 loss increases of > 6 % on average and > 20 % on select datasets"; removing local processing *lowers* P50 loss on Electricity, where daily seasonality dominates and hour-of-day outranks past load (§6.6, Fig. 3, pp. 16–17; Table B.4) | History processing helps on Traffic / Retail / Volatility. On Electricity, periodic attention plus a calendar feature suffices | [TFT, IJF 2021](https://arxiv.org/pdf/1912.09363) |
| Traffic, Electricity (horizon 720) | Look-back L from 24 to 720 | Transformer forecasters "deteriorate or stay stable"; LTSF-Linear improves (Fig. 4, p. 6) | Longer windows help only models that can use them; values only in figure | [DLinear, AAAI 2023](https://arxiv.org/pdf/2205.13504) |
| Electricity, Traffic, PEMS04, ETTm1 | Look-back 96 → 720 | S-Mamba and iTransformer improve, which the authors attribute to the shared FFN temporal encoding; Transformer / Informer / Reformer with Mamba blocks "do not achieve optimization with longer lookback lengths" (§5.7, Fig. 8) | Benefit comes from a linear temporal map, not from recurrent state | [S-Mamba, arXiv 2403.11144](https://arxiv.org/html/2403.11144) |
| LargeST-SD (traffic), CEREn (energy), ClmUS-T / -R (climate) | Window sweep; short window plus distant non-contiguous context | "only a short window of the most recent observations can be enough" (§3.1); gains from longer windows mainly reduce uncertainty about which process generated the input; W > P needed for a process of memory P (Thm 3.2) | Long context is often process identification, not memory | [Why Do Time Series Models Need Long Context Windows?, NeurIPS 2026 poster per OpenReview](https://openreview.net/forum?id=n51PuFNKYi); [arXiv HTML](https://arxiv.org/html/2606.01999) |
| GIFT-Eval with 11 time-series foundation models | Context-length sweep | "consistent diminishing returns as the context length grows", "signs of recency bias"; oracle-chosen shorter contexts give lower error and cost than the maximum context (abstract) | Long context is under-used by current foundation models | [Does More History Help?, ICLR 2027 submission](https://openreview.net/forum?id=eawtD3XFSV) |
| 24 UEA tasks (PatchTST ± patch-order pretext task) | ACF-CoS = 1 − cosine(ACF of series, ACF of patch-shuffled series); a training-free orderness score | Cricket 0.418, EigenWorms 0.289, NATOPS 0.216, LargeKitchenAppliances 0.190, GestureMidAirD1 0.186, GestureMidAirD3 0.060 (white noise 0.001). Order pretext wins in 75.9 / 61.1 / 75.3 / 54.3 / 48.1 / 37.7 % of 162 configurations; slope vs ACF-CoS +0.47 (OLS) (Table 4, p. 10; full list App. L) | A cheap Stage-0 diagnostic of patch-order structure in the *signal*. It does not show that the *label* needs order | [PPT, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/7ffafadc6100ef20a85d449bb05291a9-Paper-Conference.pdf) |
| Synthetic + real (foundation models, zero-shot) | Context saturation length | Saturation "reliably achieved" at W ≈ 2P for a dominant period P; curves align in W/P (abstract) | Periodicity bounds useful context on periodic benchmarks | [Context Saturation, ICML 2026 workshop](https://icml.cc/virtual/2026/68280) |
| EBES: Pendulum, ElectricDevices, ArabicDigits, MIMIC-III, PhysioNet2012 (+ discrete event sets) | GRU retrained without timestamps, with and without per-sample permutation of train **and** test | Pendulum −63.9 %, ElectricDevices −16.00 %, ArabicDigits −1.28 %, MIMIC-III −1.25 %, PhysioNet2012 −0.22 % (with permutation) (§5.2.3, Table 5) | The cleanest shuffle-retrain precedent in time series. Order matters on the physical pendulum and a UCR set, and hardly on clinical event sets: "less critical than expected for real-world datasets" | [EBES, arXiv 2410.03399](https://arxiv.org/html/2410.03399v2) |
| Synthetic ARMA "long dependency" (lag 50), look-back 96 | Error vs ARIMA reference | MSE (H = 10): ARIMA 1.0070, DLinear 1.0402, PatchTST 1.1431, SegRNN 1.9756 vs mean forecast 1.9769 (Table 5) | Some deep forecasters fail on a sparse lag-50 dependency (SegRNN is no better than the mean) | [SynTSBench, NeurIPS 2025 D&B](https://arxiv.org/html/2510.20273v1) |
| Capture-24 with inserted real activity bouts (TS-Haystack) | Retrieval vs context length 2.56 s → 2 h | OpenTSLM-Flamingo retrieval 29.6 % → 23.2 % (15 min), about 25 % at 1–2 h vs random 19.5 %; classification MF1 32.9 → 41.4 (2.56 s → 15 min); oracle with text timeline 82.2–91.3 % | Compression helps classification but hurts retrieval of a located event; the encoder is the bottleneck | [TS-Haystack, arXiv 2602.14200](https://arxiv.org/html/2602.14200v2) |
| ETTh1, Exchange (prior note) | Shuffle look-back / exchange halves | ETTh1 Linear +81.06 % / +4.78 % MSE; Transformers ≈ 0 on Exchange (Table 5) | Local order near the origin matters; far order does not | [Zeng et al.](https://arxiv.org/pdf/2205.13504) |
| UCR, 112 equal-length sets (prior note) | Fixed permutation, train and test | 38 (MiniRocket) / 36 (catch22) sets within one sum of SDs of the original | About a third need no local order | [Zhang et al. 2025](https://arxiv.org/abs/2503.20264) |
| UCR / UEA, 128 univariate sets (prior note) | Mean + SD only | Beats chance on 69 / 128 | Distribution features solve many | [Henderson et al. 2023](https://arxiv.org/abs/2303.17809) |
| UEA Sleep, EpilepticSeizure, JapaneseVowels (prior note) | No-PE Transformer | Sleep 83.2 vs 88.8; Epilepsy 65.8 vs 75.5 | Position matters for attention models | [Irani & Metsis](https://arxiv.org/abs/2502.12370) |
| WISDM HAR, OpenBMI EEG-MI (prior note) | NoTD | −13.52 / −12.72 points | Accumulation needed in an MLP SNN | [NSA](https://arxiv.org/abs/2505.22035) |
| EigenWorms (prior note) | Last-k vs random-k entries | Random subsets beat last entries | Evidence of coverage, not order | [UnICORNN](https://arxiv.org/abs/2103.05487) |
| Apnea-ECG (audit Z; not re-read) | 1 → 5 min input | Apnea F1 +9.29 points | Context helps, possibly as smoothing | [Diagnostics 2026, via Z](https://www.mdpi.com/2075-4418/16/18/2939) |
| ISRUC-Sleep (audit Z; not re-read) | 3 → 15 → 20 epochs | MF1 78.09 → 79.94 → 79.55 | Small, saturating | [Li et al., via Z](https://pmc.ncbi.nlm.nih.gov/articles/PMC10557479/) |

**Datasets where removing order or history hurts substantially** (≥ 5 % relative error or ≥ 2 points, with retraining or a model trained without it): Capture-24 (window-only vs +HMM, +0.08–0.10 MF1); HAR under LOSO (WEAR, Wetlab, Hang-Time, RWHAR, Opportunity, SBHAR, +4.8 to +16.5 MF1); CAMELS (7- vs 365-day look-back); Apnea-ECG (1 vs 5 min, via Z); WISDM HAR and OpenBMI EEG-MI (NoTD); EBES Pendulum and ElectricDevices (per-sample shuffle retrain); ETTh1 full shuffle for linear models (test-time). **Only the EBES rows test order with retraining**, and none of the continuous-signal rows includes a position-aware or smoothing-matched control.

**Datasets solved largely by pooling, local features or periodicity**: ETT / Electricity / Traffic (periodicity: W ≈ 2P saturation; TFT Electricity better without local processing; half-exchange +4.78 %); about one third of UCR (fixed permutation) and half of UCR / UEA beaten at chance by mean / SD; Speech Commands (99 % of accuracy with 32 % of the sequence, prior note); PhysioNet2012 / MIMIC-III event sets (order −0.22 / −1.25 %); Yahoo anomaly benchmark (86.1 % one-liners, section c); TSB-AD multivariate (order-blind PCA ties the best detectors, prior note).

### Inferences
- The recurring shortcuts are label persistence (HMM or smoothing), periodicity and calendar position, global distribution statistics, and fixed multi-EWMA traces. Each has a cheap baseline. A candidate task for C-a / C-b / C-c must beat the matching baseline (CNN + HMM; seasonal-naive or W = 2P; mean / SD pooling; OLS on multi-EWMA) before any neuronal-state claim is possible.
- The motor-temperature result matters for C-b in both directions. Fixed multi-span exponential traces are demonstrably useful on a real physical-state task (OLS on four spans ≈ RNN), but that also means NSMT's population-LIF branches must beat OLS / MLP on the same spans to claim anything beyond the feature design.
- The inter-window HAR result (an LSTM over windows beats attention over windows by about 3–6 points) is the only real-signal evidence I found in which a recurrent context path beats attention over the same window tokens. The authors do not control for protocol order or label persistence.
- Context-length theory (process identification; W ≈ 2P) predicts that long-window gains on periodic forecasting sets will not translate into a need for ordered neuronal state. This matches E18's failure on ETTh2.

### Gaps
- I found no per-sample shuffle-with-retrain study on a real continuous-signal benchmark that also reports a position-aware control. The prior note's gap remains.
- History ablations in xLSTM-for-time-series papers (xLSTMTime, xLSTM-Mixer) and in PatchTST's look-back table were not read in this session.
- The real-dataset curves in "Why Do Time Series Models Need Long Context Windows?" are only in figures (Figs. 2, 6–7); no numbers could be extracted.
- The Context Saturation paper was read only on its workshop page (no dataset names).
- Wang & Karimi give per-basin numbers in Tables 3–4; only the examples quoted in the text were extracted.

---

## (c) Which anomaly benchmarks have explicit contextual or collective labels, and what are the caveats of PA on SMD / MSL / SMAP / PSM?

### Takeaway
Explicit anomaly-type labels on real data exist in ESA-ADB, where every annotated event is tagged local vs global, point vs subsequence, uni- vs multivariate, and anomaly vs rare nominal event, and in Exathlon (six injected anomaly types with root-cause and effect intervals). In both, however, "contextual" means *within the normal value range* (ESA-ADB) or *range-based* (Exathlon), and the standard taxonomy defines a contextual outlier as a deviation from a ±k neighbourhood (Lai et al.). None of these labels guarantees that long, ordered history is needed. ESA-ADB alone has annotation semantics in which the same local pattern changes status with history: commanded vs non-commanded resets, and rare nominal events that should alarm only at their first occurrence. PA and the classic benchmarks remain discredited (prior note; Wu & Keogh).

### Cited Findings
- Wu & Keogh (IEEE TKDE; extended abstract ICDE 2022) list four flaws of the Yahoo / Numenta / NASA / OMNI benchmarks: "triviality, unrealistic anomaly density, mislabeled ground truth and run-to-failure bias". 316 of 367 Yahoo series (86.1 %) are solvable with a one-line rule (Table 1, p. 4–5). Of NASA, "perhaps 10 % of the examples … are mildly challenging" (p. 4). The UCR Time Series Anomaly Archive puts one anomaly per series, with the training prefix and anomaly location encoded in the file name (Sec. 3, p. 7) — [Wu & Keogh, arXiv 2009.13807](https://arxiv.org/pdf/2009.13807).
- Point adjustment: with PA "even a random anomaly score can easily turn into a state-of-the-art TAD method" (prior note) — [Kim et al., AAAI 2022](https://ar5iv.labs.arxiv.org/html/2109.05257). ESA-ADB states that "many recent advances criticise popular sample-wise and point-adjust protocols for being overoptimistic" and adopts the corrected event-wise F-score, the affiliation-based F-score and its own ADTQC instead (Methods, p. 19) — [ESA-ADB](https://arxiv.org/pdf/2406.17826).
- TSB-AD (NeurIPS 2024 D&B): order-blind PCA ties the best multivariate detectors at VUS-PR 0.31; transformer detectors score 0.12–0.19 (Table 5) (prior note) — [TSB-AD](https://proceedings.neurips.cc/paper_files/paper/2024/file/c3f3c690b7a99fba16d0efd35cb83b2c-Paper-Datasets_and_Benchmarks_Track.pdf).
- Behaviour-driven taxonomy (Lai et al., NeurIPS 2021 D&B): point-global, point-contextual, pattern-shapelet, pattern-seasonal and pattern-trend outliers. A contextual outlier deviates from "the neighboring time points within certain ranges", i.e. a window X_{t−k, t+k} (Eq. 5). The benchmark has 35 synthetic sets and 4 real ones (credit card, CICIDS, GECCO water IoT, SWAN-SF space weather). "classical algorithms generally outperform deep learning based methods"; "detecting contextual outliers is challenging for most of the algorithms. Among all of the algorithms, only AR is able to achieve good performance" (Sec. 4.3, p. 8). Real-data F1, IForest vs LSTM-RNN: GECCO 0.391 vs 0.305, SWAN-SF 0.583 vs 0.312 (Table 2) — [Lai et al.](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/file/ec5decca5ed3d6b8079e2e7e7bacc9f2-Paper-round1.pdf).
- ESA-ADB (arXiv 2406.17826 v2, 2025; data CC BY 3.0 IGO at [Zenodo 10.5281/zenodo.12528696](https://doi.org/10.5281/zenodo.12528696), code MIT at [kplabs-pl/ESA-ADB](https://github.com/kplabs-pl/ESA-ADB)):
  - Size (Table 1, p. 5). Mission1 / Mission2: 76 / 100 channels (58 / 47 target); 14 / 3.5 years (anonymised); about 775 M / 777 M data points; 200 / 644 annotated events; anomalies 118 / 31; rare nominal events 78 / 613. Global / local: 113 / 83 and 585 / 59. Point / subsequence: 12 / 184 and 0 / 644.
  - Locality rule: an event is global if any sample lies outside the per-channel min–max of all nominal samples, "otherwise it is local". The paper describes local anomalies as "challenging" and links them to the "global and local (contextual)" distinction of Lai et al. (Methods, pp. 16–17). Dominant sampling: 0.033 Hz for Mission1 and 0.056 Hz for Mission2 (p. 17).
  - History-dependent semantics: "resets caused by telecommands are rare nominal events, but unexpected and non-commanded resets are anomalies" (p. 5–6; Suppl. 1.5). For rare nominal events, "it would be acceptable if an anomaly detection system shows a false alarm for the first occurrence of the specific rare event, but it should not alarm for any subsequent occurrences of similar rare events", which the authors call "active one-shot learning" (Suppl. 1.6, pp. 50–51).
  - Split: the first half of each mission is training (84 months for Mission1, 21 for Mission2), the last 3 months of training are validation, and the test follows chronologically; detection is online "without using future samples from the test set" (pp. 15–16; Methods). Lightweight subsets are channels 41–46 (Mission1) and 18–28 (Mission2) (p. 16).
  - Baselines (Table 2, p. 10). Mission1 lightweight: Telemanom-ESA-Pruned event-wise F0.5 0.786; Telemanom-ESA 0.178; DC-VAE-ESA ≤ 0.075; classical detectors ≤ 0.253. The 3-SD global baseline "is unable to detect local anomalies" (p. 33). In Mission2 "no algorithm was able to accurately identify 9 actual anomalies in this overabundance of rare nominal events" (p. 9).
- Exathlon (VLDB 2021; arXiv 2010.05073): 93 traces kept from about 100 executions of 10 Spark streaming jobs over 2.5 months. Each trace has 2,283 metrics per second for about 7 hours on average. Six injected disturbance types: bursty input, bursty input until crash, stalled input, CPU contention, driver failure, executor failure. Labels give a root-cause interval and an extended-effect interval. Detection is scored at four levels (existence, range detection, early detection, exactly-once) with range-based precision / recall, and the benchmark targets "range-based anomalies (i.e., contextual and collective anomalies occurring over a time interval)" (Sec. 1, Sec. 3, Table 1) — [Exathlon](https://arxiv.org/pdf/2010.05073).
- TS-Haystack has a "Contextual Anomaly" category: find a cross-regime activity (e.g. vigorous activity in a sedentary background) among same-regime distractors, built by inserting real bouts into real 24-h recordings — [TS-Haystack](https://arxiv.org/html/2602.14200v2).

### Inferences
- In the anomaly literature, "contextual" usually means a local window (Lai Eq. 5), a value within range (ESA-ADB) or a range-shaped label (Exathlon). An AR model on a short window is the strongest detector of such outliers in Lai et al. These labels therefore do not by themselves test C-a / C-c.
- ESA-ADB is the only real benchmark I found whose official annotations encode that **the same local pattern has a different label depending on history** (telecommand preceding the event; first vs repeated occurrence of a rare event). Turning this into a C-c test would need a derived task with matched pairs (commanded vs non-commanded events of the same class), which ESA-ADB does not ship. Section (d) scores it as a Pending candidate.
- SMD / MSL / SMAP / PSM with PA remain unsuitable (prior note). If anomaly detection is reported at all, ESA-ADB's non-PA metrics or TSB-AD's VUS-PR are the defensible choices.

### Gaps
- Whether TSB-AD labels anomalies by type (point vs sequence) per series was not checked.
- How many ESA-ADB test-set events are commanded vs non-commanded resets, and the time gap between telecommand and event, were not extracted. This is needed before any C-c derivation.
- The NAB and TimeEval / GutenTAG anomaly-type generators were not read.

---

## (d) Is there a benchmark that isolates history-conditioned selection or multi-timescale integration on real continuous signals? Gap statement, screened candidates and AA templates

### Takeaway
**No.** The closest resources are TS-Haystack (real accelerometer recordings with inserted real bouts; ordering, state-query, antecedent and contextual-anomaly tasks; built for time-series language models; workshop / arXiv), SynTSBench (fully synthetic), NSA (SNN-specific; memory probe only; synthetic AL plus real tasks with mixed-subject splits) and ESA-ADB (history-dependent annotation semantics, but no matched-pair task). The 2026 memory survey states the gap directly. A benchmark that controls *which* past event matters, *where* it lies and *at what timescale*, on real continuous signals and with position / periodicity / pooling / smoothing controls, is missing for both the SNN and the time-series communities.

### Cited Findings
- "Standard task accuracy conflates the store, the access mechanism, and the predictor. A memory-specific benchmark should instead control what information is needed, where it is located, and how long it must remain recoverable." TS-Haystack is "the closest existing resource to this objective" and "currently a workshop benchmark, rather than a mature field standard" (§10.6, pp. 42–43). Existing suites "do not explicitly evaluate the dynamic selection problem. Future benchmarks must evolve to place informative causal precursors at highly variable temporal distances from the target window" (§11.1, p. 45). "Most reasoning benchmarks still lack matched with-memory and without-memory variants" (§10.4, p. 42) — [Memory in Deep Time-Series Models, arXiv 2609.06006](https://arxiv.org/pdf/2609.06006).
- TS-Haystack: Capture-24 (151 participants, 100 Hz wrist accelerometer; classification at 50 Hz). Real activity bouts are inserted with mean alignment and cosine blending; an XGBoost detector separates inserted from natural segments at AUC ≈ 0.49–0.50. Contexts run from 2.56 s to 2 h. Ten tasks in four categories: Direct Retrieval (existence, localization, counting), Temporal Reasoning (ordering, state query, antecedent), Multi-Step (comparison, multi-hop) and Contextual Anomaly. Evaluated only on two time-series language models (arXiv 2602.14200 v2; ICLR 2026 workshop per the survey's reference [147]) — [TS-Haystack](https://arxiv.org/html/2602.14200v2). A later version, "TS-Haystack: A Multi-Task Retrieval Benchmark for Long-Context Physiological Time Series" (ICLR 2027 submission), extends contexts to "100 seconds to 9 hours" and adds an oracle, a signal-blind baseline and an agentic retrieval baseline. Its abstract says "Our code and datasets will be made publicly available upon ac[ceptance]", so they are not yet confirmed public — [OpenReview](https://openreview.net/forum?id=wPVsmYYd6L).
- SynTSBench tests trend, seasonality, short- / long-range dependence (ARMA lag 50) and cross-variable lags on synthetic data only, with look-back 96 (§4.3–4.4) — [SynTSBench](https://arxiv.org/html/2510.20273v1).
- Capture-24 data: CC BY 4.0 at the Oxford Research Archive (doi 10.5287/bodleian:NGx0JOMP5); 3,883 h recorded, 2,562 h annotated; official participant split; benchmark code free for non-commercial use — [Capture-24](https://arxiv.org/html/2402.19229v1).
- No SNN paper in Table A evaluates on a real task whose label is defined by ordered or accumulated history with a memoryless or shuffle control (section a).

**Gap statement (proposal, for the paper's positioning; not a result)**

> Spiking time-series models are evaluated on forecasting windows (12–168 or 96 steps of traffic, energy and ETT data) where published controls show periodicity and local order suffice, while claims that neuronal state or multiple timescales are needed rest on synthetic tasks (delayed XOR, STORE–RECALL, selective copying, adding). Time-series memory benchmarks either are synthetic (SynTSBench) or target language-model retrieval (TS-Haystack); anomaly benchmarks call local deviations "contextual". There is no public benchmark on real continuous signals in which (i) the target is defined by ordered, accumulated or cue-selected history; (ii) locally matched cases with different histories exist by construction; (iii) position, periodicity, global pooling, label smoothing and fixed single / multi-EWMA baselines are supplied as mandatory controls; and (iv) the relevant lag or timescale is known, so multi-timescale integration can be tested separately from long context.

Two contribution angles follow, both separate from NSMT's architecture claim. (A) A semi-synthetic history-conditioned suite built TS-Haystack-style on real recordings (Capture-24 accelerometer; possibly ESA-ADB telemetry), with matched-pair tasks for order (A-then-B vs B-then-A), accumulation (count or duration of earlier bouts), cue-conditioned selection (which later bout to report depends on an earlier cue) and timescale (fixed known lags), evaluated against the four shortcut baselines. (B) Physically grounded state-estimation tasks (motor temperature, CAMELS) with the same controls. Caveat from AA §4g: such a suite must be registered as a new research question, not as a search for a dataset that rescues E18.

**Table D — screened candidates proposed or re-scored in this note** (AA §4e rubric; evidence levels E3 = 100 %, E2 ≤ 75 %, E1 ≤ 40 %, E0 = 0; scores are my judgement from the cited sources, not NSMT results)

| Candidate | Status | A1 /10 | A2 /12 | A3 /8 | B1 /12 | B2 /8 | C1 /12 | C2 /8 | D1 /10 | D2 /5 | D3 /5 | D4 /5 | D5 /5 | A / B / C | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TS-Haystack-style matched-pair suite on Capture-24 (semi-synthetic) | **Diagnostic only** (≥ 60, but semi-synthetic) | 9 (E3, construction) | 10 (E3, ordering task) | 6 (E2, random insertion) | 6 (E2) | 3 (E1) | 9 (E2, antecedent / state query) | 6 (E2) | 4 (E2, QA format, LLM baselines only) | 4 | 2 (E1) | 4 | 3 | 25 / 9 / 15 | **65** |
| CAMELS-US (evidence update to AA candidate) | Pending (≥ 60, no axis threshold met) | 7 (E2, look-back sweep) | 6 (E2, physics) | 4 (E1, season / day-of-year) | 8 (E2, snow vs soil vs quickflow) | 3 (E1) | 4 (E1) | 3 (E1) | 9 (E3) | 5 | 3 (E1) | 5 | 5 | 17 / 11 / 7 | **62** |
| ESA-ADB Mission1 lightweight (channels 41–46) + telecommands | **Pending** (auxiliary, 50–59) | 6 (E2, local = in-range) | 5 (E1–E2, first vs repeat occurrence) | 3 (E1) | 4 (E1) | 2 (E1) | 8 (E2, commanded vs non-commanded) | 5 (E2) | 9 (E3) | 2 | 2 (E1) | 4 | 4 | 14 / 6 / 13 | **54** |
| Capture-24 activity (intensity / ADL; official split) | **Pending** (auxiliary, 50–59) | 8 (E3, +HMM gain) | 3 (E1, persistence ≠ order) | 3 (E1, time-of-day) | 4 (E1) | 2 (E1) | 3 (E1) | 2 (E1) | 9 (E3) | 5 | 3 (E1) | 5 | 4 | 14 / 6 / 5 | **51** |
| HAR inter-window context (SBHAR, RWHAR, Wetlab; LOSO) | Excluded for main (< 50) | 9 (E3) | 4 (E1, scripted order risk) | 2 | 3 | 1 | 3 | 2 | 8 | 4 | 4 | 4 | 3 | 15 / 4 / 5 | 47 |
| SHHS whole-cycle sleep staging | Excluded for main (< 50) | 4 (E3, about +1 point) | 4 (E1) | 2 | 6 (E2) | 2 | 3 | 2 | 6 (E2, NSRR data-use agreement) | 5 | 2 | 4 | 4 | 10 / 8 / 5 | 44 |
| UCR Time Series Anomaly Archive | Diagnostic only (< 50) | 4 (E1) | 3 | 3 | 2 | 1 | 2 | 2 | 8 | 4 | 5 | 5 | 4 | 10 / 3 / 4 | 43 |
| Exathlon (Spark traces) | Excluded for main (< 50) | 4 (E1) | 3 | 3 | 3 | 1 | 4 (E1) | 3 (E1, disturbed vs undisturbed runs) | 8 | 3 | 2 | 4 | 4 | 10 / 4 / 7 | 42 |
| WISDM HAR, NSA protocol | Excluded for main (< 50) | 5 (E2, NoTD) | 2 | 3 | 2 | 1 | 2 | 1 | 4 (mixed-subject split) | 4 | 5 | 4 | 3 | 10 / 3 / 3 | 36 |
| OpenBMI EEG-MI, NSA protocol | Excluded for main (< 50) | 5 (E2, NoTD) | 2 | 3 | 2 | 1 | 2 | 1 | 4 | 4 | 4 | 4 | 3 | 10 / 3 / 3 | 35 |

No candidate reaches the AA thresholds for "종합 주 후보" (≥ 75 with A ≥ 20, B ≥ 12, C ≥ 12) or for a C-a / C-b / C-c specialised candidate with a confirmed real benchmark. The TS-Haystack-style suite meets A ≥ 23 on paper, but only because the history requirement is built in by construction; under AA §4e it is a diagnostic, not a main benchmark.

**AA template — ESA-ADB (Pending, 54)**

```text
Dataset / version: ESA Anomalies Dataset / ESA-ADB, arXiv 2406.17826 v2 (2025); Mission1 lightweight subset (channels 41-46, subsystem 5)
Primary task and target: online multivariate anomaly detection on target channels; derived diagnostic (proposed): commanded vs non-commanded event classification with matched event classes
Official dataset URL: https://doi.org/10.5281/zenodo.12528696
Original benchmark paper URL: https://arxiv.org/pdf/2406.17826
Official baseline code URL: https://github.com/kplabs-pl/ESA-ADB (built on TimeEval)
License and access status: data CC BY 3.0 IGO, code MIT (paper "Code/Data availability", p. ~30); open download (not attempted)

Signal modality and sampling frequency: spacecraft telemetry channels + telecommand executions; irregular sampling, dominant 0.033 Hz (Mission1)
Number of subjects / profiles / sessions: 2 missions (one spacecraft each); Mission1 76 channels (58 target), 200 annotated events (118 anomalies, 78 rare nominal events)
Recording length distribution: Mission1 14 years (anonymised), ~775 M data points
Standard train / validation / test split: chronological halves; Mission1 84 months train (last 3 months validation), second half test (pp. 15-16)
Independent statistical unit: annotated event (not independent across one spacecraft); missions = 2
Published metrics and baseline scores: corrected event-wise F0.5, channel-aware F0.5, affiliation F0.5, ADTQC; Mission1 lightweight event-wise F0.5: Telemanom-ESA-Pruned 0.786, Telemanom-ESA 0.178, classical <= 0.253 (Table 2, p. 10)

C-a hypothesis and supporting evidence: same local pattern (rare nominal event) should alarm only at first occurrence -> label depends on prior occurrence; source: Suppl. 1.6, pp. 50-51 (E2: operational rule, not a scored label)
C-b hypothesis and supporting evidence: telemetry mixes fast transients and slow drifts over years; no published timescale evidence (E1)
C-c hypothesis and supporting evidence: commanded resets are nominal, non-commanded are anomalies (p. 5-6; Suppl. 1.5) -> whether a reset is relevant depends on an earlier telecommand (E2 for the rule; lag unknown)
Strongest likely shortcut: telecommand indicator at the event time (if aligned in the same token) -> a lookup, not history; global min/max for global events
Strongest competing model: Telemanom-ESA-Pruned (LSTM forecaster + pruning); Windowed iForest on Mission2
Evidence from context-length or shuffle ablations: none published; training-length study (Suppl. 4.3) shows longer training data helps, unrelated to input context

Proposed patch length / stride / token count: resample to 30 s grid; patch 8 samples (4 min), stride 8, N = 90 tokens (6 h) [my proposal]
Physical duration per token: 4 min
Branch half-lives in physical units: 2.41/5.19/10.74/21.83 tokens = 9.6 / 20.8 / 43 / 87 min
Non-overlapping history lags: 4-min blocks back to 6 h
Required input and head changes: multivariate input (6 target + non-target channels + telecommand channels) instead of channel-independent; per-token anomaly score head; event-wise metric pipeline
Estimated runtime / memory and basis: not estimated (no basis; lightweight subset size after resampling not computed)

Training-free diagnostics: count commanded vs non-commanded events per class in train/val; telecommand-to-event lag distribution; fraction of local events; whether repeated rare events are locally similar to first occurrences
Low-cost screening models: STD3/5 global, Windowed iForest, Telemanom-ESA (official), telecommand-lookup rule, local-window AR, small GRU with/without telecommand history
Primary falsification condition: a telecommand-lookup rule or a local-window model matches F on the derived commanded-vs-non-commanded task, or no matched event classes exist in the test half
Failure statement: "ESA-ADB's history-dependent annotation semantics could not be turned into a matched task on which carried neuronal state added detection value over local and lookup baselines."

Eligibility status: Pending (cost and derived-task feasibility unverified)
A / B / C / D scores: 14 / 6 / 13 / 21
Total score and evidence level: 54; mostly E1-E2
Unverified items: number of matched commanded/non-commanded events; telecommand timing; resampled data size; whether the dataset download includes telecommand timestamps per channel group
```

**AA template — Capture-24 activity recognition (Pending, 51)**

```text
Dataset / version: CAPTURE-24 (Sci. Data 11:1135, 2024; arXiv 2402.19229)
Primary task and target: 10-s window activity intensity (4 classes: sleep / sedentary / light / MVPA) or ADL (10 classes), causal per-window labels
Official dataset URL: https://doi.org/10.5287/bodleian:NGx0JOMP5
Original benchmark paper URL: https://arxiv.org/html/2402.19229v1
Official baseline code URL: listed in the paper (code free for non-commercial use; repository not opened)
License and access status: data CC BY 4.0; open

Signal modality and sampling frequency: wrist tri-axial accelerometer (Axivity AX3), 100 Hz, ±8 g
Number of subjects / profiles / sessions: 151 participants, ~24 h each; 3,883 h recorded, 2,562 h annotated
Recording length distribution: ~1 day per participant
Standard train / validation / test split: P001-P100 derivation (80 train / 20 validation for deep models), P101-P151 test (922,199 windows total)
Independent statistical unit: participant (51 in test)
Published metrics and baseline scores: MF1 / Cohen's kappa; intensity CNN+HMM .800 / .814, RNN .776 / .790; ADL CNN+HMM .576 / .735 (Table 5)

C-a hypothesis and supporting evidence: label of a window depends on preceding windows (bout persistence, transitions); +HMM +0.08-0.10 MF1 (E3) -- but mostly persistence, not order
C-b hypothesis and supporting evidence: bout (minutes) vs daily (hours) structure; no published timescale ablation (E1)
C-c hypothesis and supporting evidence: none published for the official task (E1); see TS-Haystack-style derived tasks
Strongest likely shortcut: label smoothing / HMM over per-window predictions; time of day (sleep at night)
Strongest competing model: CNN + HMM (official); BiLSTM over 8 windows
Evidence from context-length or shuffle ablations: HMM on/off (Table 5); TS-Haystack context 2.56 s-2 h for derived tasks

Proposed patch length / stride / token count: resample 100 -> 25 Hz (my assumption, not verified as standard); patch 250 samples = 10 s (= official window), N = 48 tokens (8 min), label of last token [my proposal]
Physical duration per token: 10 s
Branch half-lives in physical units: 24 s / 52 s / 1.8 min / 3.6 min
Non-overlapping history lags: 10-s blocks back to 8 min (the official RNN uses 80 s)
Required input and head changes: 3-channel input jointly (not channel-independent); per-token causal classification head
Estimated runtime / memory and basis: not estimated (922 k windows; no measured basis)

Training-free diagnostics: label run-length distribution; accuracy of "copy previous label" oracle; time-of-day-only classifier; per-participant window counts
Low-cost screening models: per-window CNN; CNN + HMM; time-of-day + window features; causal GRU over windows; order-shuffled-window retrain of the same GRU
Primary falsification condition: F does not beat CNN + HMM by >= 0.01 MF1 with participant-level uncertainty, or the gain vanishes against a causal smoothing baseline
Failure statement: "Inter-window context improved activity recognition, but the improvement was explained by label persistence captured by an HMM."

Eligibility status: Pending (useful as external real-signal check of C-a under a strong smoothing baseline; weak for order and C-c)
A / B / C / D scores: 14 / 6 / 5 / 26
Total score and evidence level: 51; A1 and D1 E3, rest E1
Unverified items: resampling convention; official code licence details; per-participant label coverage
```

**Compact template — TS-Haystack-style matched-pair suite on Capture-24 (Diagnostic only, 65)**

```text
Source: TS-Haystack (arXiv 2602.14200 v2) construction on CAPTURE-24 (CC BY 4.0)
Tasks to derive (proposal): ordering (A-then-B vs B-then-A with identical bouts), state query at time t, antecedent (which activity preceded X), cue-conditioned counting (count bouts matching an earlier cue), contextual anomaly (cross-regime bout with same-regime distractors); classification head instead of text QA
Why: by construction the same local suffix maps to different labels; insertion position is controlled (A3), lag can be fixed to test timescales (B1/B2), cue tests selection (C1/C2)
Published evidence: TSLM retrieval near chance beyond 15 min (29.6 -> 23.2 %), oracle 82-91 % (Table 2); inserted segments undetectable by XGBoost (AUC ~0.49-0.50)
Shortcuts to control: bag-of-bouts pooling (fails ordering by construction), position of insertion, blending artefacts, activity priors
Cost: up to 2 h x 50 Hz = 360 k samples per example at the longest context; start at <= 15 min
Status: Diagnostic only (semi-synthetic; AA §4e) — suitable as a mechanism test for C-a/C-b/C-c, not as a main real-data benchmark
Unverified: TS-Haystack code / splits are announced for release only "upon acceptance" (ICLR 2027 submission); its licence is unknown; reimplementing the insertion procedure from the paper may be necessary
```

**CAMELS-US (Pending, 62)**: the AA / Z template stands. New evidence from this session: the look-back sweep (Wang & Karimi, Table 3), with 180–365 days best in 9 of 10 basins, raises A1 to E2. Its C-b evidence remains physical reasoning (E2) and no shuffle or position control is published.

### Inferences
- A benchmark that *isolates* the three contributions on real signals would itself be a publishable contribution (angle A above). It would also answer the AA §4g concern that NSMT searches for a dataset to rescue a failed confirmation: the suite fixes the history requirement before any NSMT run.
- Among real tasks, none scores high on all three axes. Physical-state regression (motor temperature, CAMELS) remains the best C-b test, ESA-ADB is the only real-annotation C-c lead, and Capture-24 / HAR are C-a tests that a smoothing baseline is likely to absorb.
- The OLS-on-four-EWMA result (motor temperature) shows that C-b's computational idea already works as feature engineering. The open question is whether NSMT's learned mixture plus spiking soma plus attention query adds anything over that baseline.

### Gaps (consolidated list of unverified items for the report writer)
- ChronoPlastic SNN datasets and ablations; masked-timestep SNN (PeerJ 2026); curriculum SNN (arXiv 2401.10257) datasets: unverified.
- Relative-PE SNN Table 1 mapping (garbled extraction): re-check the PDF.
- SeqSNN decay-sweep direction (β definition) and numeric values: figure only.
- TS-LIF Fig. 5 and SpikySpace Fig. 4 values: figure only.
- "Why Do Time Series Models Need Long Context Windows?" real-data numbers: figures only; Context Saturation datasets: not named on the page read.
- Apnea-ECG (+9.29) and ISRUC (78.09 → 79.94) rows are copied from audit Z, not re-read.
- ESA-ADB: telecommand-to-event lag, count of matched commanded / non-commanded events, data size after resampling, exact download contents.
- TS-Haystack: code and data release status, licence; the State-Query numbers are inconsistent between text (24.7 % at 15 min) and Table 2 (24.7 % at 100 s, 22.0 % at 15 min).
- Capture-24: resampling convention and code licence wording.
- DeepConvContext: context length in seconds is not stated (depends on batch size × window length); arXiv only.
- WEAR challenge report: single-author technical report, not peer-reviewed.
- xLSTM-TS and PatchTST look-back tables: not read.
- No paywalled database (Scopus, Web of Science, IEEE Xplore, ACM DL) was searched; see the search log.

---

## Search protocol and exhaustiveness log

### Takeaway
All searches were run on 2026-12-16. Three scholarly databases were searched through their public APIs: OpenAlex, the arXiv API and the OpenReview API v2, with 17 fixed queries each. This returned 1,038 records, of which 733 titles were unique after removing 305 duplicates. Fifteen web-search queries and about 39 full-text or abstract reads followed. Semantic Scholar refused every request (HTTP 429), and Google Scholar, Scopus, Web of Science, IEEE Xplore, ACM DL and PubMed were **not searched**. The survey is therefore exhaustive only with respect to OpenAlex / arXiv / OpenReview coverage and the queries listed.

### Cited Findings

**Database API queries** (scripts and raw JSON in the session scratchpad, not in Git; the totals are what each API reported)

Filters:
- OpenAlex `/works?search=` with `from_publication_date:2023-01-01,to_publication_date:2026-12-16`, sorted by relevance, 25 per query. Totals are large because OpenAlex search is not a phrase search.
- arXiv API `search_query=all:w1 AND all:w2 …`, relevance sort, max 25, no date filter (older items screened out by hand).
- OpenReview API v2 `/notes/search?type=terms&content=all&source=forum`, 25 per query. Its reported count was the cap value 10,000 for every query and is not informative.

| ID | Query string | OpenAlex total (fetched) | arXiv total (fetched) | OpenReview fetched | Unique titles after de-duplication (duplicates removed) |
|---|---|---|---|---|---|
| S1 | `spiking neural network time series forecasting` | 31,042 (25) | 25 (25) | 25 | 58 (17) |
| S2 | `spiking neural network time series classification` | 52,543 (25) | 37 (25) | 25 | 59 (16) |
| S3 | `spiking transformer time series` | 30,484 (25) | 30 (25) | 25 | 68 (7) |
| S4 | `spiking state space model long sequence` | 89,877 (25) | 16 (16) | 25 | 43 (23) |
| S5 | `spiking neuron long-term temporal dependency benchmark` | 6,249 (25) | 1 (1) | 25 | 36 (15) |
| S6 | `spiking neural network physiological signal ECG EEG temporal` | 2,544 (25) | 0 (0) | 25 | 47 (3) |
| O1 | `time series forecasting context length look-back window` | 20,209 (25) | 2 (2) | 25 | 42 (10) |
| O2 | `time series classification temporal order permutation` | 30,695 (25) | 3 (3) | 25 | 48 (5) |
| O3 | `time series shuffle temporal order ablation` | 18,446 (25) | 0 (0) | 25 | 47 (3) |
| O4 | `memory deep time series models` | 603,497 (25) | 479 (25) | 25 | 63 (12) |
| O5 | `long input sequence time series forecasting benchmark` | 82,690 (25) | 31 (25) | 25 | 63 (12) |
| O6 | `rainfall runoff LSTM sequence length` | 2,575 (25) | 0 (0) | 25 | 43 (7) |
| A1 | `contextual anomaly detection time series benchmark` | 34,033 (25) | 19 (19) | 25 | 57 (12) |
| A2 | `time series anomaly detection benchmark flawed` | 9,528 (25) | 8 (8) | 25 | 46 (12) |
| A3 | `point adjustment time series anomaly detection evaluation` | 97,594 (25) | 13 (13) | 25 | 46 (17) |
| G1 | `multi-timescale benchmark real-world time series` | 15,176 (25) | 1 (1) | 25 | 47 (4) |
| G2 | `history-dependent time series benchmark state tracking` | 65,119 (25) | 0 (0) | 25 | 46 (4) |
| Total | 17 queries × 3 DBs | — | — | — | 733 unique of 1,038 fetched (305 duplicates across queries and DBs) |

Screening:
- All SNN-query titles (S1–S6) were screened by title.
- Titles of O / A / G queries were screened through a keyword filter (order, shuffle, permutation, context, look-back, memory, history, contextual, benchmark, adjust, evaluation, timescale, multi-scale, long-range, window, sequence / input length, flawed).
- Abstracts were then pulled from the OpenReview or OpenAlex APIs for: TAFNet, LIF recurrent memory, SPE, SHaRe-SSM, task-aware LIF time constants, "Does More History Help?", PPT, the TS-Haystack ICLR 2027 version, ProtoRoute, "Why Do Time Series Models Need Long Context Windows?" (venue update) and PDD / TOST.
- Screened but not read further (title relevance only): "Information-Preserving Spiking …" (Electronics 2026, already in audit AA); "Rethinking Time-Series Forecasting as Binary Event Prediction with SNNs" (2026); "Spiking Temporal Dual-Attention Network …" (2025); "TFST: hardware-aware spiking transformer for biomedical time series" (2026); "Membrane-Augmented Self-attention SNN for ECG Classification" (LNCS 2026; no abstract in OpenAlex); "Hybrid SNN–Transformer for motor imagery and sleep apnea" (Frontiers 2025; = SpiTranNet in audit Z); "Hybrid spike-encoded SNNs for EEG seizure detection" (Biomimetics 2026); 4SM, Dyn-SSM, PRF, SiLIF, LongSpike (spiking SSMs on LRA / speech per prior notes); TAB (VLDB 2025) and mTSBench (TMLR 2026) anomaly benchmarks; "Anomalies in Multivariate TSAD Benchmarks Are Mostly Univariate" (KDD 2026 workshop); "Hydrological Significance of Input Sequence Lengths in LSTM-Based Streamflow Prediction" (EGU 2025 abstract); MarathonTS (2026).

**Web-search queries** (built-in search engine, US index, 2026-12-16; 9–10 links returned each; all screened)
1. `time series classification temporal order shuffled retraining benchmark UEA 2026` (extended mode; 9 links) → EBES, Zhang 2025, Swelam 2026
2. `look-back window length long-term forecasting longer input does not improve Transformer` → DLinear, S-Mamba
3. `rainfall-runoff LSTM sequence length input days ablation CAMELS memory timescale` → Wang & Karimi HESS 2022
4. `time series foundation model context length ablation Chronos TimesFM longer context` → Context Saturation (ICML 2026 workshop), Chronos-2
5. `TS-Haystack multi-scale retrieval benchmark time series language models arXiv` → arXiv 2602.14200
6. `L-SeqSleepNet whole-cycle long sequence sleep staging context length ablation` → arXiv 2301.03441
7. `SynTSBench rethinking temporal pattern learning long-range dependency synthetic benchmark NeurIPS 2025` → arXiv 2510.20273
8. `Revisiting time series outlier detection definitions and benchmarks point contextual pattern taxonomy` → Lai et al. 2021
9. `spiking neural network time series classification UEA UCR 2026 arXiv` → PeerJ 2026, arXiv 2510.20997, 2401.10257
10. `spiking neural network long-term time series forecasting 2026 look-back ablation membrane memory` → ChronoPlastic 2601.00805
11. `CAPTURE-24 wrist accelerometer dataset Scientific Data hidden Markov model smoothing activity recognition benchmark` → arXiv 2402.19229
12. `human activity recognition temporal order shuffled windows ablation accuracy does order matter inertial` → DeepConvContext, WEAR report, SIGHT TTA (2605.04617, not read)
13. `benchmark dataset path dependence hysteresis real measurements recurrent neural network state estimation public` → IEEE DataPort hysteresis set, Bouc-Wen (synthetic); not pursued
14. `"multi-timescale" real-world time series benchmark recurrent memory time constants dataset evaluation 2025` → no benchmark found (memory survey, TS-Haystack again)
15. `"Patch order" pretext task time series ACF-CoS orderness arXiv` → PPT ICLR 2025 proceedings PDF

**Full texts read** (HTML, or PDF converted with `pdftotext`): SeqSNN, TS-LIF, SpikeLite, SEDformer, SpikySpace, TV-MCN, Relative-PE SNN, LRF-Dyn, SpikingTSF README, Memory survey (PDF §§10–11), "Why Do Time Series Models Need Long Context Windows?" (first 100 k characters), TFT (§6.6), DLinear (§5, Fig. 4), S-Mamba (§5.7), Wang & Karimi, Kirchgässner et al., L-SeqSleepNet, Capture-24, DeepConvContext, EBES (§5.2.3), SynTSBench (first 100 k characters), TS-Haystack v2, PPT, Wu & Keogh, ESA-ADB (main text + supplement), Exathlon (§§1–3), Lai et al. Abstract pages only: ChronoPlastic, curriculum SNN, Kirchgässner (abstract first, then PDF), WEAR report, Context Saturation (workshop page), and the OpenReview abstracts listed above.

**Access failures**
- Semantic Scholar Graph API: HTTP 429 on every request (re-checked at the end of the session), so not searched.
- OpenReview forum HTML pages and the OpenReview `notes?forum=` endpoint returned a browser challenge (HTTP 403); the search endpoint worked, so abstracts were obtained that way.
- arXiv abstract pages give no body text; HTML or PDF was used instead. PDFs returned by WebFetch were binary and were converted locally.
- ScienceDirect (Thermal Neural Network paper), the NSRR (SHHS) and Kaggle pages were not accessed.
- Google Scholar, Scopus, Web of Science, IEEE Xplore, ACM DL and PubMed were not accessed and are **not** reported as searched.

### Inferences
- The combination of database APIs and targeted reading covers the arXiv / OpenReview-centred SNN and time-series ML literature well. Coverage of IEEE / Elsevier-only SNN application papers (EEG / ECG / wearables) is weak: OpenAlex lists them, but most were screened by title only.
- The title screen found five additional SNN time-series items (TAFNet, LIF recurrent memory, SPE, SHaRe-SSM, task-aware time constants). None changes the conclusion of section (a): no 2023–2026 SNN paper tests history or order on a real continuous signal with controls.

### Gaps
- Semantic Scholar and Google Scholar citation chasing (forward citations of NSA, TS-LIF, SeqSNN, TS-Haystack, ESA-ADB) was not possible in this session. A follow-up should run it once the API rate limit clears.
- Paywalled databases were not searched; IEEE-only SNN biomedical papers may contain memory ablations that were missed.
- OpenReview counts are capped and arXiv's all-field AND search is strict (several 0-hit queries), so recall from those two sources is uneven across queries.
