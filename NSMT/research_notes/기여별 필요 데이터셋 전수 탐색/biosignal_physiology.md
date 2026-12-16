# Biosignal and physiological time-series tasks whose targets need ordered, accumulated, multi-timescale or selectively relevant history (C-a primary, also C-b and C-c)

Search date: 2026-12-16. Scope: continuous-valued biosignal and physiological series (EEG, ECG, PPG, CTG, CGM, EMG, ICU waveforms and vitals). Rubric, evidence levels E0-E3, selection rules and template follow AA section 4 (`/home/yschoi/codex_audit_qa16_20261215/AA/out_contrib_AA.md`, lines 784-1379). Already-covered lists were skimmed: `/home/yschoi/codex_audit_qa16_20261215/Z/out_datasets_Z.md`, `NSMT/reports/순서와 축적이 중요한 시계열 과제 후보.md` and `NSMT/reports/MIT BIH 환자 단위 beat 문맥.md`. Already-tried datasets (MIT-BIH, CinC 2017, Sleep-EDF, PTB, PPG-DaLiA, Speech Commands) are not re-proposed.

Three training-free diagnostics were run locally on official annotation and metadata files only. No model was trained. The data are the 108 CAP scoring files, the Apnea-ECG `additional-information.txt` and the 552 CTU-UHB headers. Scripts and downloads are in the session scratchpad: `/tmp/claude-1001/-home-yschoi-CLS-spiking-transformer-Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning-NSMT/29521dc8-0b33-46a4-a392-cfde9e653c36/scratchpad/` (`capscript/`, `capdl/`, `apndl/`, `ctudl/`). That folder may be cleared, so the core logic is restated in KQ1. Raw files stay local, per AGENTS.md.

Bottom line first (bad news first):
- No candidate in this domain reaches the AA main bar (total >= 75 with A >= 20, B >= 12, C >= 12). None reaches a specialised bar either: C-a needs A >= 23, C-b needs B >= 16, C-c needs C >= 16, each with total >= 60.
- The CAP Sleep Database scores highest (61; A 21, B 10, C 10, D 20). The official CAP.m rule does make the label order-dependent. In the annotations there are 7,649 "order-critical" A-phases: swapping the two earlier gaps keeps the gap set, the gap sum and the last gap, but flips the causal label. There are 5,828 natural cross-record matched pairs within ±2 s.
- The order is, however, almost entirely bounded recency. On the order-critical subset, an order-free count of A-phase onsets in nested past windows (30/60/90/120/180 s) recovers the label with 0.966 record-grouped 2-fold accuracy. A single 90 s window gives 0.893, while the last gap or the gap sum alone give 0.516 / 0.515. A relative-position attention over A-phase-like tokens can in principle do the same. CAP is therefore a C-a/C-b diagnostic, not a clean "state beats position" test.
- The official Apnea-ECG 35/35 split is not subject-independent. In the official per-record metadata, 23 of 35 test records share the exact (age, sex, height, weight) tuple with at least one learning record. The 70 records have only 32 distinct tuples, and c05/c06 are documented as one recording. Context gains on Apnea-ECG (k = 1 → 5 minutes, F1 +9.3 pp) come from centred windows that include future minutes. No order test exists. Total 47, so it is excluded as a history benchmark.
- Sleep staging (SHHS) context gains saturate: 20 → 200 epochs gives +0.3 pp accuracy for SeqSleepNet, and SleepTransformer loses 1.4 pp. Glucose forecasting shows "driver blindness": zero-order hold beats linear regression on all 10 public CGM datasets, and removing the insulin/meal channels improved TFT RMSE on OhioT1DM. ICU hypotension prediction has a documented current-MAP shortcut. Each of these weakens the C-a case in its subdomain.
- Three candidates reach the 50-59 auxiliary band. Seizure detection under SzCORE scores 56: a same-model ablation shows past-only 64 s context raising event F1 by +4.9 to +7.9 pp on three datasets. Glucose (OhioT1DM and others) scores 51 as a C-b candidate with access and shortcut problems. CTU-UHB intrapartum CTG, missed by the earlier reports, sits at the band edge (50) as a C-b/C-c candidate with an accumulated-deceleration rationale and few positives (40 with pH < 7.05).
- The Long-Term ST Database scores 47 (Pending). It is a C-c-shaped task the earlier reports missed: whether an ST deviation is ischaemic or heart-rate-related depends on the preceding heart-rate trajectory. It is small and has no standard split.

---

## KQ1. Sleep microstructure: CAP Sleep DB — official CAP.m rule, matched order examples, subject IDs and splits

### Takeaway
CAP.m defines a sequence as at least two consecutive A-to-A gaps under 60 s, with each gap measured from the end of one A-phase to the next onset. The label is order-dependent, and real matched examples are plentiful: 7,649 order-critical A-phases in all 108 records, at least 53 in every healthy record. The rule is also offline, since sequence membership needs the next gap. The causal (past-only) variant agrees with the official label for 84.9 % of A-phases.

The bad news: order-free nested recency counts of A-phase onsets explain 96.6 % of the order-critical labels. A single exponential trace explains 64.3 % and four traces explain 75.2 %. Published CAP studies use 16-19-subject LOSO without listing record IDs. CAP-cycle-level public baselines are scarce, the main one being LSTM+FSM at 76.3 % accuracy.

### Cited Findings
**Official rule (CAP.m), fetched verbatim**
- B-gap definition: `startB = time_tot+duration; %B phase start`, `durationB = startA(2:end)-startB(1:end-1);`. The gap runs from A-phase end to the next A-phase onset — [CAP.m](https://physionet.org/content/capslpdb/1.0.0/CAP.m)
- Link test `if durationB(k)<60,`. A sequence is recorded only when `if count>=2,`, i.e. ≥ 2 consecutive sub-60 s gaps, which means ≥ 3 A-phases. A gap ≥ 60 s ends the run. No A-phase duration threshold is applied (`upto60` is computed but unused). CAP time is the sum of onset differences, `CAPtime=sum(startA(CAPf)-startA(CAPs))`, and the rate is CAPtime / NREM time — [CAP.m](https://physionet.org/content/capslpdb/1.0.0/CAP.m)
- Membership is not causal. Whether a run is a sequence is known only after the next long gap, and the code processes whole arrays offline — [CAP.m](https://physionet.org/content/capslpdb/1.0.0/CAP.m)

**Dataset facts**
- 108 PSG recordings, Ospedale Maggiore of Parma: 16 healthy (n1-n16), 40 NFLE, 22 RBD, 10 PLM, 9 insomnia, 5 narcolepsy, 4 SDB, 2 bruxism.
- At least 3 EEG channels (F3/F4, C3/C4, O1/O2 referenced to A1/A2), plus EOG, chin and tibial EMG, airflow, effort, SaO2 and ECG.
- Sleep stages are scored per R&K. CAP A1/A2/A3 phases are scored per Terzano 2001.
- The page says a CAP sequence requires at least two CAP cycles.
- 40.1 GB, ODC-By 1.0, open access, v1.0.0 (2012), DOI 10.13026/C2VC79. Sampling rates are not stated on the page — [PhysioNet CAP Sleep DB](https://physionet.org/content/capslpdb/1.0.0/)

**Published splits and subject IDs (the AA question)**
- Mendonça et al. 2019 (Entropy):
  - Data: 19 recordings (15 without neurological disorder, 4 SDB), one C4-A1 or C3-A2 channel, decimated to 100 Hz, 1-s epochs.
  - Split: LOSO, 18 train / 1 test, each round repeated 50×.
  - A-phase results (Table 2): LSTM Acc 76.0 %, AUC 0.752; GRU 80.7 / 0.742; 1D-CNN 74.4 / 0.729.
  - CAP-cycle results with a finite-state machine (Table 3): LSTM+FSM Acc 76.3 %, Sen 71.4, Spe 84.2, AUC 0.778.
  - Subject IDs are not given. The FSM rules are not listed beyond "Terzano 2001". Whether the LSTM is uni- or bidirectional is not stated — [Mendonça et al. 2019](https://www.mdpi.com/1099-4300/21/12/1203)
- Mendonça et al. 2022 (Sensors, multichannel LSTM fusion):
  - Data: 16 subjects (8 free of neurological disorder, 8 NFLE). IDs are not listed.
  - Split: subject-independent 2-fold for GA/PSO tuning, then LOSO.
  - Model: bidirectional LSTM with 10 or 25 one-second steps and neighbour-flip post-processing (010→000, 101→111).
  - Results (Table 3): epoch-level A-phase Acc 76.52-79.43 %, AUC 82.25-82.37 %. CAP cycles and sequences are not evaluated — [PMC9518445](https://pmc.ncbi.nlm.nih.gov/articles/PMC9518445/)
- Hartmann & Baumert 2019 (IEEE TNSRE 27(9):1695-1703): an RNN improved A-phase detection accuracy by 3-5 % and F1 by about 7 % over a feed-forward net, with subtype sensitivities of A1 60-63 %, A2 42-45 % and A3 71-74 %. These come from abstract-level metadata only; split and IDs were not seen — [Adelaide repository](https://digital.library.adelaide.edu.au/items/94ca7a16-bb75-45b5-b7c3-25af83c8e107)
- Other A-phase work trains per-subject ("ad-hoc classifiers for each subject") with 25 % of A-phases: 80.31 % A vs non-A. This is not subject-independent — [Arce-Santana et al., arXiv 1907.09296](https://arxiv.org/abs/1907.09296)

**Own training-free diagnostic on the official annotations (all 108 `*.txt` scoring files)**
- Data source: [PhysioNet CAP files](https://physionet.org/content/capslpdb/1.0.0/), parsed as RemLogic exports. Rule: CAP.m reimplemented exactly (gap = next onset − (onset + duration); link if < 60 s; sequence if ≥ 2 consecutive links). Sleep stage is ignored, as in CAP.m.
- Counts:
  - 51,822 A-phases. 47,091 (90.9 %) are official sequence members, in 3,964 sequences.
  - 51,714 gaps, of which 85.8 % are < 60 s. Gap quantiles: p10 4 s, p25 9 s, p50 19 s, p75 38 s, p90 77 s. 6.6 % of gaps lie in [50, 70) s, i.e. near the threshold.
  - One negative gap (overlapping A-phases) occurs in the healthy group.
- Causal derived label, defined at each A-phase onset as "both preceding gaps < 60 s": positive rate 0.759 (A-phases with index ≥ 3). It agrees with the official offline membership for 84.9 % of A-phases.
- Order-critical A-phases: last gap < 60 s and exactly one of the two earlier gaps < 60 s. Swapping the two earlier gaps then keeps the multiset, the sum and the last gap, but flips the label.
  - 7,649 in total (3,896 positive, 3,753 negative).
  - Healthy n1-n16: 1,229 (610 positive / 619 negative), 53-106 per record. Every one of the 108 records has ≥ 10.
- Natural matched swapped pairs (another instance with (h1, h2, h3) ≈ (g2, g1, g3) and the opposite label): 5,828 pairs at ±2 s, 5,714 of them cross-record; 72,103 pairs at ±5 s.
- Real examples from healthy records (gaps in s, oldest → newest):

| Record, A-phase # | Gap 1 | Gap 2 | Last gap | Gap sum | Causal label | Official CAP.m membership |
|---|---:|---:|---:|---:|---|---|
| n1 #88 | 125 | 9 | 5 | 139 | 1 | 1 |
| n13 #304 | 9 | 126 | 5 | 140 | 0 | 0 |
| n1 #159 | 64 | 51 | 17 | 132 | 1 | 1 |
| n7 #11 | 51 | 65 | 16 | 132 | 0 | 0 |
| n1 #378 | 103 | 21 | 18 | 142 | 1 | 1 |
| n8 #215 | 20 | 103 | 19 | 142 | 0 | 1 (linked by future gaps) |

- Shortcut checks (best single threshold, or a lookup table with record-grouped 2-fold CV; inputs are oracle annotation times):

| Feature (order-free unless stated) | All A-phases (n = 51,498) | Order-critical subset (n = 7,649, pos rate 0.509) |
|---|---:|---:|
| Last gap alone | 0.900 | 0.516 |
| Sum of last 3 gaps | 0.892 | 0.515 |
| Count of A-onsets in last 60 / 90 / 120 / 180 s | 0.882 / 0.928 / 0.925 / 0.876 | 0.749 / 0.893 / 0.813 / 0.641 |
| Nested counts (30, 60, 90, 120, 180 s), lookup table, 2-fold CV | 0.956 | 0.966 |
| Single exponential trace of onsets (τ = 45 s), 2-fold CV | 0.893 | 0.643 |
| Four exponential traces (τ = 10, 20, 45, 90 s), 2-fold CV | 0.927 | 0.752 |
| Exact two-gap indicators (sanity check, the rule itself) | 1.000 | 1.000 |

- Core logic, for reproducibility:
  - `gaps[i] = onset[i+1] - (onset[i] + dur[i])`
  - `causal[i] = gaps[i-2] < 60 and gaps[i-1] < 60`
  - Official membership marks A-phases k..j whenever links k..j-1 are all < 60 and j-k ≥ 2.

### Inferences
- The CAP rule is a counter with reset: count consecutive short gaps, reset on a long gap. That is exactly an accumulated, ordered state (C-a). Permutation-invariant pooling, the last gap and the total cannot solve the order-critical subset; all are near chance (0.515-0.516).
- But nested recency windows (≤ 180 s) solve 96.6 % of it. This is bounded-recency information. A relative-position attention whose content keys mark A-phase-like tokens can represent it, as could a model with several box-car integrators. The "state beats position" thesis therefore has little room on CAP: at most about 3.4 % of order-critical cases need exact sequential logic, and that is under oracle event times.
- C-b evidence of a specific kind: on the order-critical subset, four exponential traces beat one by +10.9 pp (0.752 vs 0.643). Multiple decays are distinguishable from a single decay on this rule, though box windows do better than exponentials.
- Under raw EEG, A-phase detection (Acc about 76-80 %, AUC about 0.75-0.82 in LOSO) will dominate errors. The strongest competitor is "local A-phase detector + CAP.m FSM", and any end-to-end model must beat it.
- Proposed tasks:
  - T1, official: offline CAP-membership detection, centred context allowed.
  - T2, derived and diagnostic only: at each A-phase onset, using EEG up to that time, classify whether the two preceding gaps were < 60 s. A-phase annotations are never given as input; onsets only define query times.

### Gaps
- Exact record IDs of the 19-subject (2019) and 16-subject (2022) studies: not listed in either article. Hartmann & Baumert's split was not accessed.
- Inter-scorer reliability of A-phase boundaries in this DB, and EEG sampling rates per record: not verified (the page does not state them).
- Whether matched pairs survive when A-phases are detected from EEG rather than taken from annotations: not run.

---

## KQ2. Sleep macro-structure: SHHS, MASS, DREAMS, ISRUC, CinC 2018 arousals, PLM series — transitions and long context under subject-independent splits

### Takeaway
Bad news: on SHHS the published same-model context ablations show saturating, small gains. SeqSleepNet goes from 87.2 to 87.5 % accuracy over 20 → 200 epochs, and SleepTransformer drops from 87.7 to 86.3 %. L-SeqSleepNet gains ≤ 0.3 pp between 100 and 400 epochs. No shuffle or transition-specific analysis was found.

Sleep staging stays a supplementary smoothing-prone task, already covered by the Sleep-EDF trials. CinC 2018 arousal labels exclude apnea-related arousals from scoring rather than labelling them negative, so the "selective" distinction is not tested. Periodic-limb-movement series use a CAP-like rule (≥ 4 consecutive movements at 5/10-90 s intervals), but public annotations and access were not verified.

### Cited Findings
- L-SeqSleepNet (IEEE JBHI 2023), SHHS (5,463 subjects after exclusions, random 70/30 subject split, 100 validation subjects, C4-A1):
  - Table I: SeqSleepNet 87.2 / 87.4 / 87.5 % at 20 / 100 / 200 epochs; SleepTransformer 87.7 / 86.6 / 86.3 %.
  - Table IV: L-SeqSleepNet 88.1 (L = 100) to 88.4 (L = 200 or 400), κ 0.833-0.838, MF1 80.7-81.6. The text says "the sequential information in one sleep cycle is probably all we need".
  - Fig. 3 / Table III: errors fall most in N3 and REM. No transition-epoch analysis — [ar5iv 2301.03441](https://ar5iv.labs.arxiv.org/html/2301.03441)
- IITNet studies sequence length on Sleep-EDF, MASS and SHHS. Best reported: MASS L = 9 (86.5 %, MF1 80.7, κ 0.80) and SHHS L = 10 (86.7 %, MF1 79.8, κ 0.81). Search snippet only — [arXiv 1902.06562](https://arxiv.org/pdf/1902.06562)
- SHHS on NSRR: 6,441 enrolled in Visit 1 (1995-1998) and 3,295 with a second PSG. The header says 5,804 adults, which the page does not reconcile. Access goes through a "Request Data Access" page, and the repository is "under review for potential modification" — [NSRR SHHS](https://sleepdata.org/datasets/shhs)
- MASS: 200 nights from 8 protocols. Per the 2014 paper, access requires research-institution affiliation and local ethics approval. Snippet only; current terms unverified — [MASS paper page](https://lina-usc.github.io/publication/2014-01-01-Montreal-Archive-of-Sleep-Studies-an-open-access-resource-for-instrument-benchmarking-and-exploratory-research)
- CinC 2018:
  - Targets: from 2 s before a RERA arousal to 10 s after it, and from 2 s before to 2 s after other non-apnea arousals.
  - Regions within 10 s of waking, or associated with apnea or hypopnea arousals, are labelled −1 (not scored).
  - Scoring: gross AUPRC. Data: 994 training / 989 test subjects, signals at 200 Hz — [CinC 2018 challenge page](https://moody-challenge.physionet.org/2018/)
- PLM:
  - deepPLM used 52 MrOS subjects with single-lead ECG.
  - Olesen et al. drew leg-movement and arousal events from 2,907 visit-1 PSGs on NSRR.
  - Series rule as quoted in a cited study: inter-movement interval not shorter than 5 s and not longer than 90 s, with ≥ 4 successive movements. Snippet level — [deepPLM, PMC9497702](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9497702/); [Olesen et al., arXiv 1905.08059](https://arxiv.org/pdf/1905.08059)

### Inferences
- Sleep staging gains beyond about one sleep cycle are within 0.3 pp on SHHS, and part of the gain may be smoothing. The earlier Sleep-EDF verdict (+0.18 pp from 4 → 16 epochs in-house) is consistent with this. No new evidence lifts SHHS, MASS or ISRUC above "supplementary".
- Time-of-night is a strong position shortcut for staging: N3 is concentrated early and REM late. Any staging test needs time-of-night-matched controls.
- PLM series detection from tibial EMG has the same counter-with-reset structure as CAP, and probably the same bounded-recency shortcut (4 movements × ≤ 90 s ≈ 6 min). It is worth noting as a second instance of the rule type, not as a new main candidate.

### Gaps
- No public sleep-staging study with per-sample epoch-order shuffle retraining was found.
- DREAMS was not re-fetched. It is listed as excluded because its tasks are local spindle and K-complex events.
- ISRUC licence and current MASS terms: not verified.
- Exact PLM annotation fields per NSRR cohort and the official WASM 2016 rule text: not fetched.

---

## KQ3. Sleep apnea: Apnea-ECG official 35/35 split and its caveats; SHHS AHI

### Takeaway
The official 35/35 split is record-wise, not subject-wise. My metadata analysis finds only 32 distinct (age, sex, height, weight) tuples among 70 records, and 23 of 35 test records share a tuple with a learning record. Combined with the documented c05/c06 duplication, the official split leaks subject identity.

Context helps with centred windows: participant-grouped CV gives F1 71.48 → 80.77 for k = 1 → 5 minutes. The published controls (repeated centre epoch; distant same-record epochs) do not test order, and no past-only versus centred comparison was verified. Record-level AHI is a count over the night and is excluded as a sum-pooling task.

### Cited Findings
- 70 records (a01-a20, b01-b05, c01-c10 learning; x01-x35 test). Records run just under 7 to nearly 10 h at 100 Hz, with per-minute apnea labels from respiration signals.
- A 2013 report found that c05 and c06 come from the same original recording (c05 starts 80 s later).
- ODC-By 1.0, 580.6 MB, open — [PhysioNet Apnea-ECG](https://physionet.org/content/apnea-ecg/1.0.0/)
- Challenge 2000 classes:
  - A: ≥ 1 h with AI ≥ 10 and ≥ 100 apnea minutes.
  - B: ≥ 1 h with AI ≥ 5 and 5-99 apnea minutes.
  - C: < 5 apnea minutes.
  - 20/5/10 records per set; hypopnea minutes count as apnea.
- Challenge scores: Event 2 top 15,994 / 17,268 minutes (92.62 %). The page also says "approximately 16800", which conflicts. Event 1 top 30/30 by four teams. Test labels withheld until the end — [Challenge 2000](https://physionet.org/content/challenge-2000/1.0.0/)
- Own check on [additional-information.txt](https://physionet.org/files/apnea-ecg/1.0.0/additional-information.txt), the official per-record AI, HI, AHI, age, sex, height and weight:
  - 70 records map to 32 distinct tuples: 25 in the learning set, 25 in the test set.
  - 18 tuples span both sets. 23 of 35 test records share a tuple with ≥ 1 learning record, e.g. a07/a16/x01/x30, a19/x05/x08/x25, c05/x33.
  - c06 (28 F 171 65) differs from c05/x33 (28 F 169 57) although c05/c06 are documented as one recording, so the tuple is not a perfect identity key.
  - Apnea minutes: 6,514 / 17,125 in learning, 6,552 / 17,303 in test.
- Ryu et al. 2026 (Diagnostics 16(18):2939):
  - Data and split: 69 recordings (c05 excluded) "conservatively organized into 31 participant groups", with participant-grouped 5-fold CV. The grouping links c05 to x33 by participant metadata.
  - k = 1 → best k results:
    - r = 100 %: F1 71.48 ± 8.85 → 80.77 ± 5.10 (k = 5).
    - r = 10 %: F1 65.48 → 75.50 (k = 9).
    - r = 5 %: F1 64.66 → 71.84 (k = 7).
  - Windows are centred, so they include future minutes.
  - Controls at k = 9: adjacent context beats a repeated centre epoch by 9.44-12.31 pp, and beats "neighbours replaced by same-record epochs ≥ 5 min away" by 18.90-21.55 pp.
  - No order-shuffle, HMM or smoothing baseline — [Ryu et al. 2026](https://www.mdpi.com/2075-4418/16/18/2939)
- A modified LeNet-5 with adjacent segments argued that earlier studies ignored adjacent segments. Snippet only; the full text returned HTTP 403 — [PeerJ 7731](https://peerj.com/articles/7731)
- Snippet: an apnea event of about 10 s may straddle two adjacent minutes. Another paper says the effect of future information "has not been analyzed". Its full text needs a login — [Springer s11325-025-03316-0](https://link.springer.com/article/10.1007/s11325-025-03316-0/fulltext.html)

### Inferences
- The official split cannot support subject-independent claims. Identity-grouped CV is required. The tuple-based grouping is an inference from metadata, not confirmed identity.
- The context gain is consistent with temporal clustering of apnea minutes (smoothing) and with the ECG signature arriving after the event (post-apnoeic tachycardia). Centred windows exploit future minutes. A causal, past-only comparison and an HMM/smoothing control are needed before any C-a claim.
- No evidence exists that order (rather than amount of nearby context) matters. A2 is scored E1.
- SHHS AHI is a total per hour, i.e. sum pooling, and falls under AA's fixed exclusion for total/mean tasks.

### Gaps
- Confirmed subject identities (the Ryu supplementary methods were not read).
- Whether any published Apnea-ECG model was evaluated past-only versus centred on identity-grouped folds: not found.

---

## KQ4. Cardiac rhythm with history: AF onset and termination, PAF 2001, LTAFDB, AFDB, IRIDIA-AF, Icentia11k, CPSC 2018/2021, LTST

### Takeaway
Bad news: none of the AF tasks has verified evidence that ordered history, as opposed to pooled precursor statistics, is needed.
- The PAF 2001 and AF-termination 2004 challenges are small (≤ 100 records), and their inputs are 30-min or 1-min windows.
- Recent AF-onset forecasters (1-h RR input, subject-wise CV, AUROC about 0.97) report no history-length ablation in their abstracts.
- CPSC 2021 onset localisation is beat-local (±1-2 beats).
- Icentia11k is huge (1.1 TB), has no official split, and is used with 60-s windows.

The most history-shaped task found is the Long-Term ST Database's separation of ischaemic from heart-rate-related ST episodes. It is C-c-like, because the meaning of an ST shift depends on the preceding heart-rate trajectory, but it is small and has no standard split.

### Cited Findings
- **PAF Prediction Challenge DB (2001):**
  - Part 1 screens subjects for PAF. Part 2 identifies which 30-min record of a pair immediately precedes PAF onset; the distant record has no PAF within 45 min before or after.
  - Data: 128 Hz, 2 channels. The description gives 50 learning sets from 48 subjects, but the listing shows p01-p50 and n01-n50, a conflict. Test: 50 sets from 50 subjects.
  - ODC-By, 191 MB — [PhysioNet AFPDB](https://physionet.org/content/afpdb/1.0.0/)
  - Final scores: Event 1 top official 41/50 (Schreier et al.); unofficial 40/50 (Zong & Mark). Event 2 top 22/28 adjusted (79 %, Zong & Mark, unofficial). Snippet of the official page — [Challenge 2001 top scores](https://physionet.org/content/challenge-2001/1.0.0/top-scores.html)
- **AF Termination Challenge DB (2004):**
  - Groups: N (no termination for ≥ 1 h), S (terminates 1 min after the record) and T (terminates within 1 s).
  - Records: 1-min, 2-channel, 128 Hz. Learning set 30 records from 20 subjects; test A 30 from 30 subjects; test B 20 from 10 subjects. Test subjects are not in the learning set. ODC-By — [PhysioNet AFTDB](https://physionet.org/content/aftdb/1.0.0/)
- **LTAFDB:** 84 two-lead recordings, typically 24-25 h, 128 Hz. atr annotations (rhythm changes including AF onset/offset) are automated and then technician-verified; qrs labels are automated. ODC-By, 3.4 GB — [PhysioNet LTAFDB](https://physionet.org/content/ltafdb/1.0.0/)
- **IRIDIA-AF:** 167 records from 152 patients, 19-95 h, 200 Hz. AF episodes annotated by a cardiologist and a cardiac nurse. Zenodo 10.5281/zenodo.8405941. Snippet; the licence was not verified — [IRIDIA-AF, Sci Data 2023](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10584890/)
- **AF-Mamba (arXiv, extended BSN 2025):**
  - Setup: 1-h RR windows, 1-h-ahead onset, subject-wise 5-fold.
  - Results: Se 0.889, Sp 0.943, F1 0.813, AUROC 0.974, AUPRC 0.933.
  - Datasets are not named in the abstract, and no history-length ablation is mentioned — [arXiv 2609.06984](https://arxiv.org/abs/2609.06984)
- A related TCN-Mamba model (RR only) reports AUROC 0.972 (snippet) — [arXiv 2508.19361](https://arxiv.org/pdf/2508.19361). WARN (Patterns 2024) used 24-h Holter from 280 + 70 patients and predicted SR→AF about 30.8 min ahead at 83 % accuracy. Snippet; the PDF returned 403 — [WARN PDF](https://air.unimi.it/retrieve/3fdad029-940a-414b-8d16-72ada27a7d98/%5b73%5d_Patterns_2024_in_press.pdf)
- **Icentia11k:**
  - Data: 11,000 patients, up to 2 weeks each, 250 Hz, segments of 2^20 + 1 samples (about 70 min).
  - Rhythm labels: NSR 16.08 M, AFib 0.85 M, AFlutter 0.31 M. Annotations are technologist-reviewed.
  - CC BY-NC-SA 4.0, 1.1 TB uncompressed, no official split — [PhysioNet Icentia11k](https://physionet.org/content/icentia11k-continuous-ecg/1.0/)
  - One preprint uses patient-level splits (8,800 / 1,100 / 550 / 550) with 60-s windows (snippet) — [arXiv 2608.30367](https://arxiv.org/pdf/2608.30367)
- **CPSC 2021:**
  - Classes: N / AFf / AFp. Onset and offset score +1 within ±1 beat and +0.5 within ±2 beats. Episodes have ≥ 5 beats.
  - Data: Training I has 730 records from 12 AF + 42 non-AF patients; Training II has 706 records from 37 AF + 14 non-AF patients. 200 Hz, leads I and II.
  - The test set will never be released. CC BY 4.0, 1.3 GB — [PhysioNet CPSC 2021](https://physionet.org/content/cpsc2021/1.0.0/)
- CPSC 2018 records run 6-60 s (per AA's correction) — [PhysioNet Challenge 2020 page](https://physionet.org/content/challenge-2020/1.0.2/) (as cited in AA; not re-fetched).
- **LTST DB:**
  - Data: 86 recordings from 80 subjects, 21-24 h, 2-3 leads, 250 Hz. Includes ST-level series (.16a) and three episode annotation sets: 75 µV/30 s, 100 µV/30 s and 100 µV/60 s.
  - Episode types (abstract): ischaemic, axis-related non-ischaemic, slow drift.
  - ODC-By, 9.5 GB — [PhysioNet LTSTDB](https://physionet.org/content/ltstdb/1.0.0/)
  - Ischaemic vs heart-rate-related ST episode classification: Faganeli & Jager 2008 reached Se 77.9 % and Sp 73.9 % with features of heart-rate and morphology change. Zaunseder et al. 2010 used 623 ischaemic and 112 heart-rate-related episodes. Snippets — [CinC 2008](https://www.cinc.org/old/Proceedings/2008/pdf/0381.pdf); [BIOSIGNALS 2010](https://scitepress.org/Papers/2010/27228/pdf/index.html)

### Inferences
- PAF 2001 Part 2 has an attractive within-subject design: the same subject, both records in sinus rhythm, labels differing by proximity to a future AF onset. But the classic winning features are precursor counts (PAC counts, HRV), which pool without order. With 50 test pairs it is far too small. AF termination uses 1-min local windows by construction.
- AF-onset forecasting on IRIDIA-AF or LTAFDB is plausible for C-a/C-b: atrial ectopy burden and autonomic drift accumulate over minutes to hours. No published history-length or order ablation was verified. Leakage risks include time-of-recording and circadian position shortcuts, and negatives sampled far from onsets.
- LTST ischaemic vs heart-rate-related classification is the most C-c-shaped cardiac task. The same ST depression is labelled differently depending on whether it tracks a preceding heart-rate increase (lead/lag). The HR channel's relevance is history-conditioned. Small HR-related episode counts (about 112 in one study) and no standard split keep it Pending.

### Gaps
- AF-Mamba datasets and any context-length ablation: the full paper was not read.
- IRIDIA-AF licence: not verified.
- PAF 2001 learning-set count conflict and test answer availability: unresolved.
- LTST official episode counts per type (.cnt files not parsed), and whether a "heart-rate-related" label is defined in the official annotation protocol: not verified on the PhysioNet page, which lists axis-related and drift types.

---

## KQ5. EEG seizure detection and prediction under SzCORE: causal context ablations

### Takeaway
SzCORE provides a standard subject-independent protocol and event scoring for CHB-MIT (24 subjects), TUSZ (675) and Siena (14). LookAroundNet (arXiv 2026) gives the only same-model context ablation found. Past-only 64 s context raises event F1 from 64.4 to 69.5 on TUSZ, from 54.5 to 59.4 on Siena and from 16.6 to 24.5 on SeizeIT1. Gains saturate by about ±64 s, and Siena is noisy.

The ACNS seizure definition includes "definite evolution", an ordered pattern. However, no shuffle or order test exists, and seizure forecasting datasets with multiday cycles have no public access route found.

### Cited Findings
- SzCORE:
  - Splits: subject-independent via LOSO, K-fold or fixed train/test; personalised models via time-series CV.
  - Event scoring: any overlap; 30 s pre / 60 s post tolerance; merge events < 90 s apart; split events > 5 min.
  - Metrics: sensitivity, precision, F1, FP/day. Input: 19-channel 10-20 common average at 256 Hz.
  - Datasets: CHB-MIT 24 subjects / 982 h / 198 seizures; TUSZ v2.0.0 675 / 1,476 h / 4,029; Siena 14 / 128 h / 47 — [SzCORE framework](https://epilepsybenchmarks.com/framework/)
- LookAroundNet:
  - Table 6, event F1 (16-s target), context in s → TUSZ / Siena / SeizeIT1 / Kvikna:

    | Context | TUSZ | Siena | SeizeIT1 | Kvikna |
    |---|---|---|---|---|
    | None | 64.4 ± 2.9 | 54.5 ± 6.3 | 16.6 ± 2.5 | 16.1 ± 0.8 |
    | ±32 s | 72.1 ± 1.0 | 54.9 ± 5.1 | 26.4 ± 2.4 | 21.8 ± 0.6 |
    | ±64 s | 73.8 ± 2.7 | 52.1 ± 4.9 | 27.1 ± 3.7 | 21.6 ± 1.3 |
    | Past-only 64 s | 69.5 ± 1.0 | 59.4 ± 1.7 | 24.5 ± 2.6 | 23.1 ± 1.4 |
    | Future-only 64 s | 76.0 ± 1.6 | 54.4 ± 5.0 | 27.1 ± 3.7 | 22.0 ± 1.1 |
    | Ensemble of three | 77.8 | 68.5 | 47.0 | 31.2 |

  - Section 4.3: no consistent placement advantage.
  - Table 1 splits: TUSZ 579/53/43 patients; Siena and SeizeIT1 test-only. Learnable positional encodings; no shuffle ablation — [LookAroundNet, arXiv 2601.06016](https://arxiv.org/html/2601.06016v1)
- ACNS 2021: an electrographic seizure is epileptiform discharges averaging > 2.5 Hz for ≥ 10 s, or any pattern with definite evolution lasting ≥ 10 s. Public-comment reference chart, snippet level — [ACNS 2021 reference chart](https://acns.org/UserFiles/file/ACNSNomenclature2021_ReferenceChart_2020_0725ForPublicComment.pdf)
- SzCORE paper cross-dataset table: a TUH-trained transformer reaches event F1 32.2 on CHB-MIT. Snippet with a garbled table; unverified — [arXiv 2402.13005](https://arxiv.org/pdf/2402.13005)
- Multiday seizure cycles are documented with NeuroVista intracranial data and wearables (10 subjects, mean 232 days), but no public data-access route was found. Snippets — [Karoly et al. / Melbourne repository](https://minerva-access.unimelb.edu.au/server/api/core/bitstreams/c7bd3879-8e11-567c-9618-d133166c0954/content); [Frontiers Neurol 2021](https://www.doi.org/10.3389/fneur.2021.704060)

### Inferences
- Seizure detection is the strongest biosignal case for A1: a same-model, same-split context ablation with causal (past-only) context is published under a standard event metric. Whether the gain is ordered evolution or accumulated contrast against the pre-ictal background (C-a order vs amount) is untested. A per-sample block-shuffle retraining of the past context is the decisive cheap test.
- The pathway-A half-lives at 1-s tokens (2.4 / 5.2 / 10.7 / 21.8 s) cover the 10 s - 1 min range where gains appear. That is reasonable alignment for C-b.

### Gaps
- TUSZ access terms, CHB-MIT and Siena licences (PhysioNet pages not re-fetched this session).
- The SzCORE paper's own baseline tables (only a garbled snippet seen).
- Seizure-prediction (pre-ictal) public benchmarks with subject-independent splits: none verified.

---

## KQ6. Accumulated physiological state: glucose (insulin/carbohydrate history), ICU sepsis and hypotension, EMG fatigue, workload/stress (WESAD), intrapartum CTG, heart rate under exercise load

### Takeaway
Bad news first:
- **Glucose.** Forecasting is dominated by CGM autocorrelation. Zero-order hold beats linear regression at 30 min on all 10 public CGM datasets. On OhioT1DM a TFT's RMSE improved by about 0.3 mg/dL when insulin, meal and exercise channels were removed. OhioT1DM also needs a DUA and splits chronologically within patients.
- **ICU.** Hypotension prediction carries a documented current-MAP shortcut and selection-bias issue. Sepsis 2019 is hourly sparse clinical data whose labels are shifted 6 h earlier and derived from SOFA changes that may occur up to 12 h after suspicion.
- **EMG fatigue and WESAD.** Both are small (13 and 15 subjects). Elapsed-time and current-window shortcuts are likely: fatigue grows with trial time and shows in the current spectrum; WESAD labels are protocol condition blocks.

The best accumulated-state candidate the earlier reports missed is CTU-UHB intrapartum CTG. It is open (552 recordings, 4 Hz FHR + UC, 60-90 min before birth), its target (umbilical pH) reflects accumulated hypoxic stress, and cumulative deceleration area is a known predictor. But it has 40 positives at pH < 7.05 and no standard split.

### Cited Findings
**Glucose**
- Glucose-ML collection (10 public datasets):
  - Datasets and access: OhioT1DM 12 T1D (controlled); T1DEXI 497 T1D with insulin and carb logs (controlled); DiaTrend 54 (controlled); ShanghaiT1DM 12 (open); ShanghaiT2DM 100 (open); T1DiabetesGranada 736 (controlled); CGMacros 45 (open, PhysioNet); UCHTT1DM 20 (open); BIG IDEAs 16 (open); AI-READI 1,067 (controlled).
  - Table 2: at 30 min, zero-order hold RMSE runs from 16.11 (BIG IDEAs) to 28.14 mg/dL (DiaTrend), and zero-order hold beats linear regression on all 10 datasets — [Glucose-ML, arXiv 2507.14077v2](https://arxiv.org/html/2507.14077v2)
- Shakeri, "Driver-Blindness" (arXiv 2511.20601, Section 1):
  - Studies "consistently report modest or negligible gains over strong CGM-only baselines when insulin and meal channels are added".
  - Zhu et al. 2023 (TFT, OhioT1DM): CGM and time-of-day carry "over ninety percent" of learned feature importance, and removing all driver channels "improved RMSE by about 0.3 mg/dL".
  - Cross-subject RMSE was "more than four times higher than within-subject RMSE" (citing Muñoz-Organero 2020).
  - Insulin has a characteristic onset, peak and tail; meal absorption raises glucose over 60-120 min — [arXiv 2511.20601](https://www.arxiv.org/pdf/2511.20601)
- MetaboNet-Bench (arXiv 2026): the benefit of insulin and carb modalities depends on model complexity, and ridge regression gains hardly anything. Abstract only; no numbers — [arXiv 2606.18640](https://arxiv.org/abs/2606.18640)
- OhioT1DM:
  - Access requires a DUA; a 2024 note says the Ohio server was taken down.
  - 8 weeks per subject. One training XML and one test XML per contributor, i.e. a chronological split within subject.
  - Search snippet of the official pages — [OhioT1DM dataset page](https://webpages.charlotte.edu/rbunescu/data/ohiot1dm/OhioT1DM-dataset.html)

**ICU**
- Sepsis 2019:
  - Data: 40,336 patients (A 20,336, B 20,000), hourly rows; 8 vitals, 26 labs, 6 demographic/time fields including ICULOS.
  - Label: SepsisLabel = 1 for t ≥ t_sepsis − 6. t_sepsis uses Sepsis-3 with a SOFA change allowed up to 12 h after suspicion.
  - Utility reward window −12 h to +3 h. Hidden test set, CC BY 4.0 — [PhysioNet Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/)
- CinC 2009 AHE:
  - Task: an AHE (≥ 90 % of MAP ≤ 60 mmHg over 30 min) in the hour after T0.
  - Data: ≥ 10 h of history before T0; ABP/ECG at 125 Hz and 1/min numerics; 60 training and 10 + 40 test records.
  - Best Event 2 score 37/40; answers published. ODC-By — [PhysioNet Challenge 2009](https://physionet.org/content/challenge-2009/1.0.0/)
- Enevoldsen & Vistisen 2022: selection bias overrepresents current MAP, and in simulation it inflates MAP-alone AUC from 0.75 to 0.93. Abstract-level — [Anesthesiology 2022](https://asa2.silverchair.com/anesthesiology/article-pdf/137/3/283/674583/20220900.0-00009.pdf); [record](https://ouci.dntb.gov.ua/works/45oGEmk9)
- VitalDB-based hypotension models exist (e.g., STEP-OP, 5-min-ahead), but no MAP-only baseline AUROC beside a waveform model was found — [STEP-OP](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8517810/)

**EMG fatigue and stress**
- Cerqueira et al. 2024 (Sensors):
  - Data: 13 participants, 12 upper-limb movements to exhaustion, 8 Delsys sEMG sensors at 1,259 Hz, 800 min in total.
  - Labels: self-perceived fatigue on 3 levels (0 / 1 transition / 2), entered with push buttons.
  - Zenodo 10.5281/zenodo.13937111, with no dataset licence stated. No baseline classifier; only MNF/MDF decline is shown — [PMC11678945](https://pmc.ncbi.nlm.nih.gov/articles/PMC11678945/)
- A shoulder-rotation fatigue dataset (Sci Data 2024; sEMG, IMU, PPG, self-report; CC BY 4.0) exists. Snippet only; the full text redirected to a login — [Sci Data 2024](https://link.springer.com/10.1038/s41597-024-03254-8)
- WESAD: 15 subjects; chest RespiBAN (ECG, EDA, EMG, respiration, temperature, accelerometer, all 700 Hz) and wrist E4 (BVP 64 Hz, EDA and temperature 4 Hz, accelerometer 32 Hz); neutral, stress and amusement states — [UCI WESAD](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection)
- A 2025 WESAD paper notes that the single-session structure makes it hard to separate personalisation from temporal effects. Snippet — [arXiv 2502.18733](https://arxiv.org/pdf/2502.18733)

**Intrapartum CTG (CTU-UHB)**
- 552 CTGs from 9,164 (Brno, 2010-2012), FHR + UC at 4 Hz, ≤ 90 min before delivery. Stage 2 is ≤ 30 min.
- Outcomes: umbilical artery pH, BDecf, Apgar, etc.
- ODC-By, 38 MB, open — [PhysioNet CTU-UHB](https://physionet.org/content/ctu-uhb-ctgdb/1.0.0/)
- Own count over the 552 official headers (`#pH`, `#BDecf`, `#Apgar5` fields), same source:
  - pH < 7.05: 40 (≤ 7.05: 44). < 7.10: 56. < 7.15: 105. < 7.20: 177.
  - BDecf ≥ 12: 18. Apgar5 < 7: 19.
  - Recording length 60.0-90.1 min (median 71.7).
- Cahill et al. 2018 (prospective cohort, not CTU-UHB): total deceleration area discriminated acidaemia (pH ≤ 7.10) best, AUC 0.76. Snippet — [PMC5916338](https://pmc.ncbi.nlm.nih.gov/articles/PMC5916338)
- A last-30-min study (204 tracings) found total deceleration area AUC 0.83. A cumulative-area study found a higher area over the last 2 h in acidaemic cases. A sheep study found deceleration area predicting hypotension a median 103 min before final occlusion. Search-summary level; the individual sources were not opened.
- DeepCTG 1.0: logistic regression on 4 features from the last 30 min, including acceleration/deceleration area, AUC 0.74 on CTU-UHB and Beaujon. Snippet — [PMC10311205](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10311205/)
- iPREFACE (Japanese single centre): the 30-min window scored better than 10 or 60 min for pH < 7.2. Snippet — [Sci Rep 2022](https://www.nature.com/articles/s41598-022-17364-z)
- A CinC 2016 abstract found a weak inverse correlation between deceleration area in the last 60 min and pH on CTU-UHB. Snippet — [CinC 2016](https://cinc.org/archives/2016/pdf/260-352.pdf)

**Heart rate under exercise load**
- FitRec / Endomondo: HR, speed and GPS sequences, 250k+ workouts (about 100k after cleaning), LSTM-based models. Academic use only, no redistribution. Snippet — [FitRec datasets](https://cseweb.ucsd.edu/~jmcauley/datasets/fitrec.html)

### Inferences
- Glucose has the clearest physical multi-timescale structure in this domain (C-b): insulin action over hours, carb absorption over 60-120 min, CGM lag over minutes. Insulin-on-board is a textbook accumulated state (C-a). But the empirical record shows models default to CGM autocorrelation, and fixed IOB/COB curves (single decays per input) are strong hand-crafted competitors.
  - The driver inputs are sparse event impulses (boluses, carbs). A pure continuous-signal reading of the constraint keeps only CGM, which removes most of the C-a rationale.
  - The official OhioT1DM split is within-subject chronological, not subject-independent. Pending at best.
- CTG fits C-b (decelerations of 30-120 s, contraction cycles of 2-3 min, hypoxic accumulation and recovery over tens of minutes), and possibly C-c. Whether a FHR drop is "late" depends on its timing relative to the preceding contraction, a cross-channel lagged relation. The clinical definition was not fetched (E1).
  - Position confound: the end of every recording is delivery, so recency equals time-to-birth. Published window studies favour the last 30 min, i.e. recency, not longer history.
  - 40-105 positives make the statistics fragile.
- Hypotension and sepsis fail the "current observation insufficient" test (current MAP) or the "continuous raw signal" condition (hourly labs/vitals with heavy missingness). ICULOS (time in ICU) is a position variable in the sepsis inputs.
- EMG fatigue: the accumulated state is directly visible in the current window's spectrum (MNF/MDF), and fatigue is monotone in elapsed trial time. Both are A1/A3 failures. WESAD condition labels are block-wise, and current EDA/HR levels largely carry them.

### Gaps
- OhioT1DM current access route, BrisT1D licence, T1DEXI access terms: not verified.
- Whether any CGM study runs a history-shuffle or IOB-ablation with subject-independent splits: not found.
- CTG late-deceleration definition (FIGO/ACOG) and CTU-UHB published window ablations: not fetched.
- WESAD protocol order (two protocol versions?): not verified on the UCI page.
- VitalDB licence and size, and MIMIC waveform access terms: not fetched this session.

---

## KQ7. Survey record: (1) search log, (2) screened-candidate table, (3) AA templates for Eligible or Pending ≥ 50, (4) exclusions, (5) unverified items

### Takeaway
I made 27 web searches through one general web-search tool and 40 page fetches. Nine fetches failed or returned unreadable binary (paywall/login, 403, bot check, PDF stream); two of those were recovered via ar5iv and local `pdftotext`. Three local annotation and metadata diagnostics were run.

25 candidates were screened: 1 Eligible (auxiliary band), 7 Pending (CAP's official task counted here; its derived task is Diagnostic-only), 1 further Diagnostic-only (hypotension) and 16 Excluded. Four reach ≥ 50 and get full templates: CAP 61, SzCORE seizure detection 56, glucose 51, CTU-UHB CTG 50. None meets a main or specialised bar.

PubMed, IEEE Xplore, Google Scholar, Semantic Scholar, OpenNeuro, Scopus and Web of Science were **not** searched directly. Their pages appear only when the general search engine returned them.

### Cited Findings

#### (1) Search log (all 2026-12-16; tool = general web search, US index, no filters; "Results" = links returned; "Screened" = titles and snippets read; fetches listed separately)

| # | Query string | Results | Screened | Dup. removed | Opened / notes |
|---|---|---:|---:|---:|---|
| 1 | cyclic alternating pattern detection deep learning leave-one-subject-out CAP sleep database | 10 | 10 | 1 (DOAJ mirror) | Mendonça 2019 fetched; LOSO confirmed |
| 2 | Hartmann Baumert CAP A-phase detection LSTM sleep EEG CAP sequence classification | 10 | 10 | 3 (repository mirrors) | Abstract-level only |
| 3 | Apnea-ECG per-minute apnea detection adjacent segments context length ablation | 10 | 10 | 1 (arXiv v2) | PeerJ 403; Springer login wall |
| 4 | OhioT1DM dataset blood glucose prediction benchmark 30 minute RMSE carbohydrate insulin history | 10 | 10 | 0 | Snippets only |
| 5 | atrial fibrillation onset prediction long-term AF database RR interval history deep learning subject-independent | 10 | 10 | 2 (medRxiv versions) | AF-Mamba abstract fetched; WARN PDF 403 |
| 6 | PAF prediction challenge 2001 results onset prediction score Schreier Zong | 10 | 10 | 4 (PhysioNet mirrors) | Snippet of the top-scores page |
| 7 | IRIDIA-AF paroxysmal atrial fibrillation long-term ECG database Scientific Data 167 patients | 10 | 10 | 4 | Snippet only |
| 8 | "Icentia11k" rhythm classification benchmark subset patient split context length | 10 | 10 | 4 (PhysioNet record pages) | PhysioNet page fetched |
| 9 | L-SeqSleepNet whole-cycle long sequence modelling sleep staging sequence length ablation SHHS | 10 | 10 | 5 (institutional mirrors) | arXiv PDF unreadable → ar5iv fetched |
| 10 | sleep staging context length transition epochs shuffle ablation "temporal context" subject-independent SHHS MASS | 10 | 10 | 4 (arXiv versions) | No shuffle ablation found |
| 11 | seizure detection EEG context length ablation SzCORE subject-independent transformer CHB-MIT Siena | 10 | 10 | 3 | LookAroundNet identified |
| 12 | glucose prediction ablation insulin carbohydrate inputs no improvement CGM-only OhioT1DM | 10 | 10 | 2 | Driver-blindness PDF → pdftotext |
| 13 | Enevoldsen Vistisen hypotension prediction index mean arterial pressure alone selection bias | 10 | 10 | 2 | Abstract-level |
| 14 | CTU-UHB intrapartum cardiotocography acidemia prediction deceleration area cumulative deep learning | 10 | 10 | 3 (Springer mirrors) | Snippets |
| 15 | LookAroundNet temporal context seizure detection window length results future context | 10 | 10 | 6 (aggregators) | arXiv HTML fetched (Table 6) |
| 16 | intraoperative hypotension prediction VitalDB deep learning arterial waveform compared with current MAP baseline AUROC | 10 | 10 | 1 | No MAP-only baseline found |
| 17 | public surface EMG muscle fatigue dataset sustained contraction time-to-exhaustion regression open access | 10 | 10 | 1 | PMC11678945 fetched; Sci Data login wall |
| 18 | heart rate prediction from exercise workload history dataset FitRec Endomondo cardiac drift recurrent model | 10 | 10 | 4 (press releases) | Snippets |
| 19 | WESAD leave-one-subject-out stress detection window length context ablation protocol order baseline amusement stress | 10 | 10 | 0 | UCI page fetched |
| 20 | CTG acidemia prediction segment length last 30 minutes versus 60 90 minutes CTU-UHB comparison window duration | 10 | 10 | 3 | Snippets |
| 21 | deceleration area fetal heart rate acidemia cumulative burden Cahill time-dependent predictor | 10 | 10 | 3 | Snippets |
| 22 | OhioT1DM dataset data use agreement request access 12 patients training test split last days | 20 | 20 | 3 | Snippets |
| 23 | seizure forecasting multiday cycles circadian public dataset long-term EEG wearable epilepsy ecosystem access | 10 | 10 | 3 | No public access route found |
| 24 | MASS Montreal Archive of Sleep Studies access request CEAMS data use agreement ISRUC-Sleep license download | 18 | 18 | 4 | ISRUC licence not found |
| 25 | Long-Term ST Database ischemic versus heart-rate related ST episodes automatic distinguishing classification | 10 | 10 | 3 | Snippets; PhysioNet page fetched |
| 26 | periodic limb movements detection public polysomnography dataset leg movement annotations deep learning PLMS series rule | 10 | 10 | 3 | Snippets |
| 27 | ACNS 2021 critical care EEG terminology electrographic seizure definition definite evolution 10 seconds | 10 | 10 | 2 | Snippet (public-comment chart) |

**Direct fetches (succeeded):**
- PhysioNet pages: CAP.m; capslpdb; apnea-ecg; challenge-2000; afpdb; cpsc2021; ltafdb; icentia11k; aftdb; ltstdb; challenge-2019; challenge-2009; ctu-uhb-ctgdb.
- Benchmark and challenge pages: SzCORE framework; moody-challenge 2018; NSRR SHHS; UCI WESAD.
- Papers: Mendonça 2019 (MDPI); Ryu 2026 (MDPI, 2 passes); PMC9518445; PMC11678945; LookAroundNet HTML; ar5iv L-SeqSleepNet.
- arXiv pages: AF-Mamba abstract; MetaboNet abstract; Glucose-ML abstract and HTML v2; arXiv 1907.09296 abstract.
- Lookup service: Europe PMC.

**Access failures:**
- PeerJ 7731 returned 403.
- Login redirects: Springer s11325-025-03316-0, Nature/Springer s41597-024-03254-8 (two attempts), BMC/Springer CTU paper.
- WARN Patterns PDF returned 403.
- PMC3898997 showed a browser-verification page.
- arXiv PDFs of 2301.03441 and 2511.20601 were unreadable as binary; resolved via ar5iv and local `pdftotext`.

**Local data pulls (official open files):**
- 108 CAP `*.txt` scoring files.
- Apnea-ECG `additional-information.txt`.
- CTU-UHB ZIP (40.1 MB; only the headers were parsed).

**Databases not searched directly:** PubMed, IEEE Xplore, ACM DL, Google Scholar, Semantic Scholar, OpenAlex, Scopus, Web of Science, OpenNeuro, Zenodo search, Kaggle. Not reported as searched.

#### (2) Screened-candidate table

Scores follow AA §4e. Each item is capped by its evidence level (E3 100 %, E2 75 %, E1 40 %, E0 0). A = A1 + A2 + A3 (30), B = B1 + B2 (20), C = C1 + C2 (20), D = D1-D5 (30). The "Evidence" column gives the dominant level. Scores rest only on sources and data conditions; no NSMT result was used.

| # | Dataset · task | Status | Primary | A | B | C | D | Total | Evidence | One-line reason |
|---|---|---|---|---:|---:|---:|---:|---:|---|---|
| 1 | CAP Sleep DB · official CAP membership (T1) and derived causal two-gap label (T2) | Pending (T1, no standard split / IDs); Diagnostic-only (T2) | C-a | 21 (8/9/4) | 10 (6/4) | 10 (4/6) | 20 (4/4/4/5/3) | 61 | E3 rule + E2 own diagnostic | Order-dependent by rule with many matched pairs, but nested recency windows recover 96.6 % |
| 2 | SzCORE (TUSZ / CHB-MIT / Siena) · event-based seizure detection with past-only context | Eligible (auxiliary band); TUSZ access unverified | C-a | 18 (8/5/5) | 7 (5/2) | 6 (4/2) | 25 (8/5/3/4/5) | 56 | E2-E3 | Same-model past-context ablation +4.9 to +7.9 F1; order untested |
| 3 | OhioT1DM (+ T1DEXI, ShanghaiT1DM, CGMacros) · 30/60-min CGM forecasting with insulin/carb history | Pending (DUA; within-subject chronological split; event-type drivers) | C-b | 10 (3/4/3) | 12 (8/4) | 7 (4/3) | 22 (4/3/5/5/5) | 51 | E2 | Physical multi-timescale state, but driver-blind models and zero-order-hold strength |
| 4 | CTU-UHB intrapartum CTG · pH < 7.05 / 7.15 from 60-90 min FHR + UC | Pending | C-b (C-c secondary) | 12 (6/3/3) | 10 (7/3) | 7 (4/3) | 21 (4/3/5/5/4) | 50 | E2 (snippets) / E1 | Cumulative deceleration area predicts acidaemia; recency-aligned; 40 positives |
| 5 | Apnea-ECG · per-minute apnea | Excluded as history benchmark | C-a (smoothing) | 13 (7/2/4) | 7 (5/2) | 5 (3/2) | 22 (5/3/5/5/4) | 47 | E2 | Official split leaks identity (23/35 test records); centred context; no order test |
| 6 | LTST DB · ischaemic vs HR-related ST episodes | Pending (C-c diagnostic) | C-c | 13 (5/5/3) | 6 (4/2) | 10 (7/3) | 18 (3/3/4/5/3) | 47 | E1-E2 | ST meaning depends on preceding HR trajectory; small HR-related class, no split |
| 7 | PLM series (NSRR MrOS/MESA leg EMG) | Pending (annotations and access unverified) | C-a | 14 | 5 | 5 | 16 | 40 | E1 | CAP-like counter rule (≥ 4 movements, 5/10-90 s); same recency shortcut expected |
| 8 | AF-onset forecasting (IRIDIA-AF, LTAFDB, AFDB) | Pending (history ablation unverified) | C-a/C-b | 10 (4/3/3) | 6 (4/2) | 4 (2/2) | 18 (3/4/3/4/4) | 38 | E1 | Precursor burden plausible; no order or length evidence; position/circadian risks |
| 9 | PAF Prediction Challenge 2001 · Part 2 pre-PAF vs distant | Excluded | C-a | 11 (4/2/5) | 5 (3/2) | 5 (2/3) | 22 (7/2/5/5/3) | 43 | E2 | ≤ 100 record sets; order-free PAC counts; 79 % top |
| 10 | CinC 2018 · non-apnea arousal detection | Excluded (cost; local) | C-a | 10 | 5 | 4 | 21 | 40 | E2 | Apnea arousals not scored (−1); local ≥ 3 s EEG shift; 266.6 GB |
| 11 | SHHS · sleep staging long context | Excluded (history) | C-a | 8 (3/3/2) | 7 (5/2) | 3 (2/1) | 23 (8/5/2/4/4) | 41 | E3 | 20 → 200 epochs +0.3 pp; time-of-night shortcut |
| 12 | ISRUC-Sleep · staging | Excluded | C-a | 7 | 5 | 3 | 23 | 38 | E2 (via Z) | 3 → 15 → 20 epochs 78.09 → 79.94 → 79.55 MF1 (Z, not re-verified) |
| 13 | MASS · staging | Excluded | C-a | 7 | 5 | 3 | 21 | 36 | E1-E2 | Same structure as SHHS; access by application |
| 14 | Hypotension (VitalDB; CinC 2009 AHE) | Diagnostic-only | C-a | 8 | 5 | 3 | 19 | 35 | E2 | Current-MAP shortcut (0.75 → 0.93 AUC under selection bias); CinC 2009 n = 60/50 |
| 15 | CPSC 2021 · PAF episode detection | Excluded | C-a | 7 | 3 | 2 | 20 | 32 | E2 | ±1-2-beat onset scoring is local; hidden test; subject overlap unknown |
| 16 | EMG fatigue (Cerqueira 2024; shoulder Sci Data 2024) | Excluded | C-b | 7 | 6 | 2 | 18 | 33 | E1 | 13 subjects; elapsed-time and current-spectrum shortcuts; no baselines |
| 17 | FitRec / Endomondo · HR from workload | Pending-low | C-b | 8 | 6 | 4 | 15 | 33 | E1 | Academic-use licence; HR kinetics plausible; unverified split |
| 18 | Icentia11k · long-context rhythm / AF onset | Excluded (cost; no split) | C-a | 6 | 4 | 3 | 18 | 31 | E1 | 1.1 TB; 60-s windows in use; no history evidence |
| 19 | WESAD · stress/amusement/neutral | Excluded | C-a | 6 | 4 | 3 | 17 | 30 | E1 | 15 subjects; block labels; current EDA/HR |
| 20 | PhysioNet Sepsis 2019 | Excluded | C-a | — | — | — | — | — | E3 (official page) | Not raw continuous signals; label shifted 6 h with future SOFA window; ICULOS position |
| 21 | SHHS AHI (record level) | Excluded | — | — | — | — | — | — | E1 | Total/count task (sum pooling) |
| 22 | AF Termination 2004 | Excluded | — | — | — | — | — | — | E3 | 1-min segments; 50 test records; local by construction |
| 23 | CPSC 2018 | Excluded | — | — | — | — | — | — | E2 (AA) | 6-60 s 12-lead; local rhythm |
| 24 | DREAMS spindles / K-complexes | Excluded | — | — | — | — | — | — | E1 | Local events (current window determines) |
| 25 | Seizure forecasting (NeuroVista; wearable multiday cycles) | Excluded (access) | C-b | — | — | — | — | — | E1 | No public access route found |

### Inferences

#### (3) AA per-candidate templates (Eligible or Pending ≥ 50)

Pathway-A half-lives below use the per-step decay (1 − 1/τ). This matches the project log statement that τ = 16 reaches 50.83 % in 11 steps (commit 6de61f99b). Half-life in tokens = ln 0.5 / ln(1 − 1/τ): τ = 4 → 2.41, τ = 8 → 5.19, τ = 16 → 10.74, τ = 32 → 21.83 tokens. Runtimes are not estimated because there is no measured basis; data volumes are given instead, per AA M7.

**Template 1 — CAP Sleep Database (T1 official CAP detection; T2 derived causal two-gap label)**

```text
Dataset / version: CAP Sleep Database v1.0.0 (PhysioNet, 2012, DOI 10.13026/C2VC79)
Primary task and target: T1 offline CAP-sequence membership per A-phase (or per second) under CAP.m; T2 (derived,
  diagnostic only) at each annotated A-phase onset, from EEG up to that time, classify whether the two preceding
  A-to-A gaps (end -> next onset) were both < 60 s
Official dataset URL: https://physionet.org/content/capslpdb/1.0.0/  (rule: https://physionet.org/content/capslpdb/1.0.0/CAP.m)
Original benchmark paper URL: Terzano et al. 2001 (rules; cited on the PhysioNet page); detection baseline
  https://www.mdpi.com/1099-4300/21/12/1203
Official baseline code URL: none for detection; CAP.m is the official rule implementation
License and access status: ODC-By 1.0, open, 40.1 GB

Signal modality and sampling frequency: multichannel PSG (>= 3 EEG, EOG, EMG, respiration, SaO2, ECG); per-record rates
  not stated on the page; studies resample 100-512 Hz -> 100 Hz
Number of subjects / profiles / sessions: 108 recordings (16 healthy n1-n16; 40 NFLE; 22 RBD; 10 PLM; 9 ins; 5 narco;
  4 SDB; 2 brux)
Recording length distribution: whole nights; 220-574 min in the 19-subject study (per audit Z, not re-verified)
Standard train / validation / test split: none official; published LOSO on 19 or 16 subjects without listed IDs
Independent statistical unit: subject / recording
Published metrics and baseline scores: LSTM+FSM CAP-cycle Acc 76.3 %, Se 71.4, Sp 84.2, AUC 0.778 (Table 3, 19-subject LOSO);
  A-phase Acc 74.4-80.7 %, AUC 0.729-0.752 (Table 2); BLSTM multichannel A-phase Acc 76.5-79.4 %, AUC 0.82 (PMC9518445
  Table 3, 16-subject LOSO)

C-a hypothesis and supporting evidence: label is a counter-with-reset over ordered gaps (CAP.m; E3). Own diagnostic:
  7,649 order-critical A-phases (swap keeps set / sum / last gap, flips label); 5,828 cross-record matched pairs at ±2 s;
  last gap or sum alone ~0.515 on that subset
C-b hypothesis and supporting evidence: A-phase 2-60 s, gaps median 19 s (p90 77 s), rule spans ~1-3 min; four
  exponential traces beat one by +10.9 pp on the order-critical subset (0.752 vs 0.643, record-grouped 2-fold)
C-c hypothesis and supporting evidence: whether the current A-phase "counts" depends on retrieving the previous two
  A-phase events at variable time offsets (content-based selection); E1
Strongest likely shortcut: bounded-recency counts of A-phase activity (nested 30-180 s windows: 0.966 on the
  order-critical subset, 0.956 overall; single 90 s window 0.893 / 0.928); high base rate (0.759 positive causal label;
  90.9 % official members)
Strongest competing model: local A-phase detector + CAP.m finite-state machine; position-aware attention with relative
  bias over the last ~3 min
Evidence from context-length or shuffle ablations: none published; only the annotation-level diagnostic above

Proposed patch length / stride / token count: single EEG (C4-A1 or C3-A2) at 100 Hz; patch 200 samples (2 s), stride 2 s,
  128 tokens (256 s) ending at the query time (T2); centred 128 tokens for T1
Physical duration per token: 2 s
Branch half-lives in physical units: 4.8 / 10.4 / 21.5 / 43.7 s (tau 4/8/16/32)
Non-overlapping history lags: [0-30), [30-60), [60-120), [120-256) s before the query
Required input and head changes: per-query-time sample construction from annotated onsets (labels only, never inputs);
  binary head; record-grouped CV; no NSMT code change needed for single-channel input
Estimated runtime / memory and basis: not estimated (no measured basis). Data volume: ~51.5 k query points (all records)
  x 25,600 samples = ~1.3 G samples (~5.3 GB float32 if materialised; slice on the fly)

Training-free diagnostics: done here (gap distribution, order-critical counts, matched pairs, recency / EWMA shortcuts);
  still to do: repeat with detector-derived (not oracle) A-phases; per-group (healthy vs disorder) imbalance
Low-cost screening models: local-only CNN on the current 2-4 s; nested-window count of detector outputs; single / multi
  EWMA of detector outputs; small GRU; position-aware Transformer with relative bias; per-sample block-shuffle retrain
Primary falsification condition: on the order-critical subset (record-grouped folds), the full model F does not exceed
  the nested-recency-count baseline on detector outputs and the position-aware Transformer by >= +1 pp balanced accuracy
Failure statement: "The neuronal pathway retained historical information, but its incremental predictive value over
  position-aware controls was not established." (AA V1)

Eligibility status: T1 Pending (no standard split / IDs); T2 Diagnostic-only (derived task)
A / B / C / D scores: 21 / 10 / 10 / 20
Total score and evidence level: 61; E3 (rule) + E2 (own annotation diagnostic)
Unverified items: study subject IDs; Hartmann & Baumert split; per-record sampling rates; inter-scorer reliability;
  whether matched pairs survive EEG-based A-phase detection
```

**Template 2 — SzCORE seizure detection with past-only context (TUSZ v2.0.0, CHB-MIT v1.0.0, Siena v1.0.0)**

```text
Dataset / version: TUH EEG Seizure Corpus v2.0.0; CHB-MIT v1.0.0; Siena Scalp EEG v1.0.0 (as listed by SzCORE)
Primary task and target: event-based seizure detection (1 Hz labels; SzCORE event scoring), causal (past-only) context
Official dataset URL: https://epilepsybenchmarks.com/framework/ (framework and dataset list)
Original benchmark paper URL: SzCORE https://arxiv.org/pdf/2402.13005; context ablation https://arxiv.org/html/2601.06016v1
Official baseline code URL: not verified
License and access status: CHB-MIT and Siena on PhysioNet (licences not re-fetched this session); TUSZ by registration
  (not verified)

Signal modality and sampling frequency: scalp EEG, 19-channel 10-20 common average, stored at 256 Hz
Number of subjects / profiles / sessions: TUSZ 675 / 1,476 h / 4,029 seizures; CHB-MIT 24 / 982 h / 198; Siena 14 / 128 h / 47
Recording length distribution: not verified per record
Standard train / validation / test split: SzCORE subject-independent (LOSO, K-fold or fixed); LookAroundNet TUSZ 579/53/43
  patients, Siena and SeizeIT1 test-only
Independent statistical unit: patient
Published metrics and baseline scores: event F1 TUSZ no-context 64.4, past-only 64 s 69.5, ±64 s 73.8, ensemble 77.8;
  Siena 54.5 / 59.4 / 52.1 / 68.5; SeizeIT1 16.6 / 24.5 / 27.1 / 47.0 (LookAroundNet Table 6)

C-a hypothesis and supporting evidence: seizure labels depend on evolution over >= 10 s (ACNS definition, E2); causal
  64 s context improves event F1 by +4.9 to +7.9 on three datasets (E3, same model)
C-b hypothesis and supporting evidence: seizures last 10 s to minutes; gains appear by ±16-32 s and saturate by
  ±64-128 s (E2)
C-c hypothesis and supporting evidence: the relevant channels (onset zone, spread) could be selected by earlier
  evolution; E1
Strongest likely shortcut: local spectral power / line length in the current segment (no-context F1 64.4 on TUSZ);
  SzCORE event merging (< 90 s) acting as smoothing
Strongest competing model: LookAroundNet (transformer with learnable PE) and its three-placement ensemble
Evidence from context-length or shuffle ablations: length and placement yes (Table 6); shuffle none

Proposed patch length / stride / token count: 1 s per token (256 samples x 19 channels), 64 past tokens + 16 target tokens = 80
Physical duration per token: 1 s
Branch half-lives in physical units: 2.4 / 5.2 / 10.7 / 21.8 s
Non-overlapping history lags: [0-8), [8-16), [16-32), [32-64) s before the target segment
Required input and head changes: multichannel patch embedding (19 channels), per-second detection head, SzCORE
  post-processing and scoring
Estimated runtime / memory and basis: not estimated; data volume TUSZ 1,476 h x 19 ch x 256 Hz ~ 2.6e10 samples
  (~52 GB int16); segment sampling as in LookAroundNet (60 k segments per epoch)

Training-free diagnostics: seizure-duration and inter-event-interval distributions; line-length-only detector with and
  without causal median smoothing
Low-cost screening models: local-only (16 s) CNN; same plus 64 s past context; past context block-shuffled and
  retrained; permutation-invariant pooled past + local; small GRU
Primary falsification condition: past-context gain over the shuffled-past retrain < +1 pp event F1 on TUSZ test and not
  same-signed on CHB-MIT / Siena
Failure statement: AA V1 sentence
Eligibility status: Eligible (auxiliary band 50-59); TUSZ access pending
A / B / C / D scores: 18 / 7 / 6 / 25
Total score and evidence level: 56; E2-E3
Unverified items: TUSZ access terms; CHB-MIT / Siena licences; SzCORE paper baseline tables; LookAroundNet code
```

**Template 3 — CGM forecasting with insulin/carbohydrate history (OhioT1DM; open alternatives ShanghaiT1DM, CGMacros; controlled T1DEXI)**

```text
Dataset / version: OhioT1DM (2018 + 2020 cohorts, 12 subjects); T1DEXI (497, controlled); ShanghaiT1DM (12, open);
  CGMacros (45, open, PhysioNet)
Primary task and target: 30 / 60-min-ahead CGM value given CGM + insulin + carbohydrate history
Official dataset URL: https://webpages.charlotte.edu/rbunescu/data/ohiot1dm/OhioT1DM-dataset.html ; collection
  https://arxiv.org/html/2507.14077v2
Original benchmark paper URL: OhioT1DM dataset paper (BGLP challenge) — not opened this session
Official baseline code URL: not verified
License and access status: OhioT1DM by DUA (2024 note: server taken down; email route); T1DEXI controlled;
  ShanghaiT1DM and CGMacros open (licences not verified)

Signal modality and sampling frequency: CGM every 5 min (Medtronic / Dexcom) or 15 min (Libre); insulin and carbs as
  event logs
Number of subjects / profiles / sessions: OhioT1DM 12 (8 weeks each); others per the Glucose-ML table
Recording length distribution: 8 weeks per OhioT1DM subject
Standard train / validation / test split: OhioT1DM chronological within subject (one training and one test XML per
  contributor); no subject-independent official split
Independent statistical unit: subject
Published metrics and baseline scores: zero-order-hold 30-min RMSE 16.11-28.14 mg/dL across 10 datasets (Glucose-ML
  Table 2); TFT without driver channels 0.3 mg/dL better than with them on OhioT1DM (Zhu 2023 via Shakeri)

C-a hypothesis and supporting evidence: insulin-on-board / carbs-on-board are accumulated states; the same CGM level and
  trend imply different futures under different dosing history (physiology E2; empirical utility negative)
C-b hypothesis and supporting evidence: distinct time constants — insulin onset, peak and tail over hours; meal rise over
  60-120 min; CGM lag over minutes (E2)
C-c hypothesis and supporting evidence: relevance of meal and insulin inputs depends on recent events; E1
Strongest likely shortcut: CGM persistence and recent slope (zero-order hold); time of day
Strongest competing model: CGM-only deep forecaster; physiological IOB/COB-feature models; TFT
Evidence from context-length or shuffle ablations: driver ablations only (negative); no history-shuffle found

Proposed patch length / stride / token count: 6 CGM samples (30 min) per token; 48 tokens = 24 h history
Physical duration per token: 30 min
Branch half-lives in physical units: 72 / 156 / 322 / 655 min
Non-overlapping history lags: [0-1), [1-3), [3-6), [6-24) h
Required input and head changes: multivariate input (CGM + insulin + carbs; the current ETT wrapper is channel-
  independent), regression head; event channels as sparse impulse series (constraint flag: event-type inputs)
Estimated runtime / memory and basis: tiny data (12 x 8 weeks x 288 samples/day ~ 194 k CGM samples); no runtime measured

Training-free diagnostics: zero-order hold, linear extrapolation, IOB/COB curves vs residuals; count of matched
  (CGM level, slope) states with different IOB
Low-cost screening models: CGM-only GRU; CGM + IOB/COB linear; full multivariate GRU; per-sample shuffle of the driver
  history (retrain); single- vs multi-EWMA of insulin and carbs
Primary falsification condition: driver history improves RMSE < 3 % over CGM-only under leave-subject-out and under the
  official chronological split
Failure statement: AA V2 sentence
Eligibility status: Pending (access; split; event-type inputs)
A / B / C / D scores: 10 / 12 / 7 / 22
Total score and evidence level: 51; E2
Unverified items: OhioT1DM current access route; ShanghaiT1DM / CGMacros licences and whether they carry insulin and carbs;
  Crossformer / DRNN numbers (snippet-only, not used)
```

**Template 4 — CTU-UHB intrapartum CTG acidaemia**

```text
Dataset / version: CTU-UHB Intrapartum Cardiotocography Database v1.0.0 (DOI 10.13026/C22013)
Primary task and target: recording-level classification of umbilical artery pH < 7.05 (or < 7.15) from FHR + UC up to delivery
Official dataset URL: https://physionet.org/content/ctu-uhb-ctgdb/1.0.0/
Original benchmark paper URL: Chudáček et al. 2014, BMC Pregnancy Childbirth 14:16 (not opened: login / bot walls)
Official baseline code URL: none found
License and access status: ODC-By 1.0, open, 38 MB

Signal modality and sampling frequency: FHR and UC at 4 Hz
Number of subjects / profiles / sessions: 552 births (independent)
Recording length distribution: 60.0-90.1 min, median 71.7 (own header count); stage 2 <= 30 min
Standard train / validation / test split: none; studies use CV
Independent statistical unit: birth (mother-fetus pair)
Published metrics and baseline scores: DeepCTG 1.0 AUC 0.74 (CTU-UHB + Beaujon; snippet); cumulative deceleration area
  AUC 0.76 for pH <= 7.10 (Cahill 2018, other cohort; snippet)

C-a hypothesis and supporting evidence: acidaemia reflects accumulated hypoxic stress; total / cumulative deceleration
  area is the best single predictor in external cohorts (E2, snippets)
C-b hypothesis and supporting evidence: decelerations 30-120 s, contraction cycles 2-3 min, accumulation and recovery
  over tens of minutes; animal data with deceleration area preceding hypotension by ~103 min (E2, snippet)
C-c hypothesis and supporting evidence: a deceleration's meaning (late vs early / variable) depends on its timing
  relative to the preceding contraction (cross-channel lag) — clinical definition not fetched (E1)
Strongest likely shortcut: recency (last 30 min performs best in published window studies); total deceleration area
  (order-free sum); baseline FHR
Strongest competing model: logistic regression on last-30-min features (DeepCTG); CNNs on CWT images
Evidence from context-length or shuffle ablations: iPREFACE 10 / 30 / 60 min favours 30 min (other cohort, pH < 7.2);
  no shuffle

Proposed patch length / stride / token count: 120 samples (30 s) per token; 180 tokens = 90 min
Physical duration per token: 30 s
Branch half-lives in physical units: 72 s / 2.6 min / 5.4 min / 10.9 min
Non-overlapping history lags: last [0-10), [10-30), [30-60), [60-90) min before delivery
Required input and head changes: two-channel input (FHR, UC) with cross-channel interaction (not channel-independent);
  missing-signal masking; recording-level head
Estimated runtime / memory and basis: trivial data (552 x 21,600 x 2 samples); no runtime measured

Training-free diagnostics: deceleration area per window vs pH; recency-only (last 30 min) vs full-length features;
  late-deceleration counts relative to UC peaks
Low-cost screening models: last-30-min logistic features; full-length pooled features; GRU; block-shuffle retrain;
  single vs multi-EWMA of deceleration area
Primary falsification condition: full 60-90 min context does not beat last-30-min features by AUROC >= 0.02 under
  repeated stratified CV
Failure statement: AA V2 sentence
Eligibility status: Pending (no standard split; few positives)
A / B / C / D scores: 12 / 10 / 7 / 21
Total score and evidence level: 50; E2 (snippet-level) / E1
Unverified items: Chudáček 2014 tables; FIGO / ACOG deceleration definitions; full texts of DeepCTG, Cahill 2018, iPREFACE
```

#### (4) Excluded candidates and reasons

- **Apnea-ECG (47).** The official split leaks identity: 23/35 test records share an (age, sex, height, weight) tuple with a learning record, and c05/c06 are a documented duplicate. Published context gains use centred windows that include future minutes. No order or smoothing control exists. Usable only as external physiological validation with identity-grouped folds and a past-only window.
- **SHHS / MASS / ISRUC staging (36-41).** Context gains saturate (≤ 0.3 pp from 20 to 200 epochs on SHHS). Time-of-night is a position shortcut, and smoothing explains part of the gain. SHHS and MASS need applications.
- **CinC 2018 arousals (40).** Local ≥ 3 s events. Apnea arousals are not scored (−1), so selective attribution is not tested. 266.6 GB.
- **PAF 2001 (43).** At most 100 record sets. Order-free precursor counts win.
- **AF termination 2004.** One-minute local windows; tiny test sets.
- **CPSC 2021 (32) and CPSC 2018.** Beat-local onset scoring; short records.
- **Icentia11k (31).** 1.1 TB, no split, no history evidence.
- **Sepsis 2019.** Hourly sparse clinical values rather than continuous raw signals; label shifted 6 h earlier, with a SOFA window extending up to 12 h after suspicion; ICULOS is a position variable.
- **SHHS AHI.** A count/total task.
- **DREAMS.** Local events.
- **EMG fatigue (33).** 13 subjects; state visible in the current spectrum; elapsed-time shortcut.
- **WESAD (30).** 15 subjects; block labels.
- **Seizure forecasting.** No public access route found.
- **Hypotension (35).** Diagnostic-only because of the current-MAP shortcut and tiny CinC 2009 sets.

### Gaps

#### (5) Unverified items

- CAP: record IDs used by Mendonça 2019 and 2022, and Hartmann & Baumert 2019; per-record EEG sampling rates; scorer agreement.
- Apnea-ECG: true subject identities. Tuple matching is an inference, and c06's tuple differs from c05's although they are one recording. The PeerJ and Springer context studies were not read (403 / login).
- AF: AF-Mamba datasets and ablations; the WARN dataset and its public availability; the IRIDIA-AF licence; the PAF 2001 learning-set count conflict and test answers.
- LTST: official counts of heart-rate-related episodes, and whether "heart-rate-related" is an official annotation class on the current PhysioNet page.
- Seizure: TUSZ access terms; CHB-MIT and Siena licences; SzCORE baseline tables; ACNS final-version wording (only the public-comment chart was seen).
- Glucose: the current OhioT1DM access route; BrisT1D, ShanghaiT1DM and CGMacros licences and input channels; T1DEXI terms; the original Zhu et al. 2023 numbers, seen only as quoted by Shakeri.
- CTG: Chudáček 2014 tables; deceleration definitions; full texts of DeepCTG, Cahill 2018 and iPREFACE.
- Sleep: the ISRUC licence; current MASS terms; NSRR PLM annotation fields; the WASM rule text.
- Identified but not screened (no source opened): SEED-VIG vigilance regression (EEG/EOG, PERCLOS target; EOG-label overlap risk); I-CARE post-arrest outcome (PhysioNet 2023; time-since-ROSC position variable); VitalDB licence and size; the MIMIC-IV waveform access tier; QT-RR hysteresis datasets (THEW, request-based).
- Snippet-level numbers were used only with E2 or lower caps and are labelled "snippet" above. None was used as an E3 basis.
