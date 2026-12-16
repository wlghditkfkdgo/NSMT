# Cue-conditioned (history-conditioned) selection tasks on real signals — strict re-scoring for C-c (membrane-guided spiking attention)

Scoping review, 2026-12-16/17. Not exhaustive. Rubric, mandatory conditions M1–M10, evidence caps and selection rules: `/home/yschoi/codex_audit_qa16_20261215/AA/out_contrib_AA.md` §4a (lines 816–866), §4e (lines 1067–1160) and the operating rules §4g (lines 1316–1379). Audit applied: `/home/yschoi/codex_audit_qa16_20261215/AB/out_review_AB.md` items 2, 3, 8, 9, 11, 13, 15, 16 and §§4–5. No result of the requester's own model is used anywhere in this note. No model was trained. Only small official metadata/annotation files were downloaded, into `/tmp/claude-1001/-home-yschoi-CLS-spiking-transformer-Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning-NSMT/29521dc8-0b33-46a4-a392-cfde9e653c36/scratchpad/cue_dl/`; every script that read them was run with `python3 -I` from `/tmp/claude-1001/-home-yschoi-CLS-spiking-transformer-Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning-NSMT/29521dc8-0b33-46a4-a392-cfde9e653c36/scratchpad/cue_scripts/` (`dcase_recue_count.py`, `realt_pairs.py`, `remote_zip.py`, `api_search.py`, `retry_oa_dblp.py`). Scores of the earlier notes were not copied; everything below was re-scored from original sources.

Conventions used throughout:
- Score cell = `score / evidence level / source (section, table) / protocol it applies to`. Caps applied exactly: E3 100 %, E2 75 %, E1 40 %, E0 0. One decimal; caps never rounded up (so an E2 item worth 5 points can get at most 3.7, an E1 5-point item at most 2.0, an E1 8-point item at most 3.2, an E1 12-point item at most 4.8).
- "Status" is the M1–M10 verdict (Eligible / Pending / Diagnostic only / Excluded). "Band" is the separate score verdict (AA §4e step 3: C-c specialised needs C ≥ 16 and total ≥ 60; auxiliary = 50–59).
- Survival in the slowest branch (τ = 32 tokens) after k tokens = (31/32)^k (22 → 49.7 %, 44 → 24.7 %, 69 → 11.2 %, 100 → 4.2 %; recomputed). The decay interval is the patch stride, not the patch length.
- "Confirmed leakage", "split leakage risk", "same-person inference" and "licence not confirmed" are kept separate. "Licence not found" means I did not find one, not that none exists.

## Q1. For each candidate: official task, split, licence (data and code separately), size, metric, published baselines, strongest cue-free or similarity shortcut

### Takeaway
Every candidate in scope has an official or published task, but the licences, splits and baselines differ a lot. Three findings matter most for C-c. REAL-T's designated target is the most active speaker in 90.9 % of DEV samples (my count), so a cue-free dominant-speaker rule is a strong shortcut. TS-SUPERB's PVAD recipe code is under an NTT/BUT evaluation-only licence that forbids modification, separate from its Apache-2.0 file. In the open Personal VAD reproduction, the training-free speaker-cosine baseline (SC) is at least as good as learned enrollment conditioning.

### Cited Findings

**DCASE Few-shot Bioacoustic Event Detection (Task 5, 2021–2024; 2024 edition used)**
- Task: in each validation/evaluation file only one class of interest is annotated (POS/UNK). Systems may use only the first five POS events as support and must detect later events of that class. Training files carry multi-class POS/NEG/UNK annotations. Files must be processed independently and prototypes may not be saved between files — [DCASE 2024 Task 5](https://dcase.community/challenge2024/task-few-shot-bioacoustic-event-detection).
- Size (task page): training 174 files, 21 h, 47 classes, 14,229 events (BV 5 files / 10 h / 9,026 events; HT 5 / 5 h / 611; JD 1 / 10 min / 357; MT 2 / 1 h 10 min / 1,294; WMW 161 / 4 h 40 min / 2,941). Validation 43 files, 49 h 57 min, 7 classes, 3,504 events. Evaluation 66 files in 8 subsets — [DCASE 2024 Task 5](https://dcase.community/challenge2024/task-few-shot-bioacoustic-event-detection). My parse of the official training annotation zip also gives 174 files and 14,229 rows — [Zenodo 10829604, Development_set_annotations.zip](https://zenodo.org/records/10829604).
- Source conflicts recorded. (1) The task page lists HT with 3 classes, but the official class CSV and every HT annotation header list 5 HT classes (GRN, GIG, SQT, RUM, WHP) — [Zenodo 10829604, DCASE2024_task5_training_set_classes.csv](https://zenodo.org/records/10829604). (2) The task page says the development set is 4.8 GB, but the Zenodo API lists `Development_set.zip` at 21,890,063,576 bytes — [task page](https://dcase.community/challenge2024/task-few-shot-bioacoustic-event-detection); [Zenodo 10829604](https://zenodo.org/records/10829604).
- Metric: event-based, macro-averaged F-measure (IoU, then bipartite matching). It ignores everything up to the end of the fifth POS and treats UNK separately — [task page](https://dcase.community/challenge2024/task-few-shot-bioacoustic-event-detection). The earlier note's "IoU ≥ 0.3, harmonic mean over subsets" (taken from the 2022 paper) was not found in my read of the 2024 page; not verified for 2024.
- Licences. Development set CC BY 4.0 — [Zenodo 10829604](https://zenodo.org/records/10829604). 2023/2024 evaluation set CC BY 4.0 (Zenodo API `license: cc-by-4.0`), which resolves the earlier note's "unverified" — [Zenodo 7879692](https://zenodo.org/records/7879692). Baseline code MIT (GitHub API) — [c4dm/dcase-few-shot-bioacoustic](https://github.com/c4dm/dcase-few-shot-bioacoustic).
- 2024 evaluation results (event F, 95 % CI): template matching 14.9 (14.0–15.3); prototypical baseline 41.6 (41.0–42.1) with validation 52.1. The best system is XF_NUDT_task5_2 at **65.2** (64.9–65.5; validation 70.6). XF_NUDT_task5_1 scored 64.1, so the earlier note's "best 64.1" is a correction. The cue-free-looking cosine-similarity submissions score 30.3–46.9 — [DCASE 2024 Task 5 results](https://dcase.community/challenge2024/task-few-shot-bioacoustic-event-detection-results).
- Strongest shortcut: prototype or template similarity to the five supports, plus thresholding and post-processing. This is order-free. Template matching is an official baseline — [results page](https://dcase.community/challenge2024/task-few-shot-bioacoustic-event-detection-results). Nolasco et al. describe UNK as uncertain cases that are excluded from evaluation — [Nolasco et al. 2023, §3](https://arxiv.org/pdf/2305.13210).

**TS-SUPERB PVAD (personalised / target-speaker VAD)**
- Task: frame-level 3-class labels (tss, ntss, ns) for a target speaker given an enrollment utterance; metric mAP and m.tss — [TS-SUPERB §III-E](https://arxiv.org/pdf/2505.06660).
- Data: Noisy SparseLibri2Mix (LibriSpeech + WHAM! noise), train/val/test 70.1 / 6.1 / 5.8 h (Table I). The training set has 24,000 mixtures (about 70 h) with 0–40 % overlap; the test set has four overlap conditions (0, 20, 40, 60 %) — [TS-SUPERB Table I, §III-A](https://arxiv.org/pdf/2505.06660). The SparseLibriMix test set has 500 mixtures per condition and is built from LibriSpeech test-clean — [SparseLibriMix README](https://github.com/popcornell/SparseLibriMix).
- Published baselines use frozen SSL upstreams with an MHFA speaker encoder and a small decoder. PVAD mAP ranges from 0.928 (HuBERT Base) to 0.966 (WavLM Large) (Table II). A PVAD-only model has 0.7 M trainable parameters and mAP 0.942 (Table IV). The README's per-overlap mAP is 94.0–95.9 — [TS-SUPERB Tables II, IV, VIII](https://arxiv.org/pdf/2505.06660); [README](https://github.com/BUTSpeechFIT/TS_SUPERB). The recipe config uses a 2-layer **bidirectional** RNN decoder (hidden 64), so it is non-causal — [downstream/pvad/config.yaml](https://github.com/BUTSpeechFIT/TS_SUPERB/blob/main/downstream/pvad/config.yaml).
- The authors observe that PVAD correlates weakly with speaker verification, "suggesting that PVAD does not require strict speaker representations" — [TS-SUPERB §IV](https://arxiv.org/pdf/2505.06660).
- Licences. The code repository has two licence files: `LICENSE.Apache` (GitHub API: Apache-2.0) and `LICENSE.NTT`, a "SOFTWARE LICENSE AGREEMENT FOR EVALUATION" that grants internal use "for the purposes of testing, analyzing, and evaluating the methods" and forbids distributing, copying or modifying the software. The PVAD scripts (`run_pvad.sh`, `local/prepare_data.sh`, `local/sparselibrimix/create_mix2enr_with_map.py`) and the NTT/BUT modifications in `downstream/pvad/expert.py` and `dataset.py` are declared under the NTT licence — [LICENSE.NTT](https://github.com/BUTSpeechFIT/TS_SUPERB/blob/main/LICENSE.NTT); [run_pvad.sh](https://github.com/BUTSpeechFIT/TS_SUPERB/blob/main/run_pvad.sh). Data licences: LibriSpeech CC BY 4.0 — [OpenSLR 12](https://www.openslr.org/12/); WHAM! noise CC BY-NC 4.0 — [WHAM!](http://wham.whisper.ai/); SparseLibriMix scripts MIT — [GitHub API, popcornell/SparseLibriMix](https://github.com/popcornell/SparseLibriMix). Licence not confirmed for reusing the `metadata/` map files, which sit in the dual-licence repository without a per-file header.
- No cue-free (no-enrollment) baseline is reported in TS-SUPERB (Tables II–IV, VIII).

**Personal VAD (original derived-data protocol and open reproduction)**
- Original: LibriSpeech utterances concatenated with n ∼ Uniform(1, 3), "randomly select one of the speakers as the target speaker", and multistyle augmentation; 300,000 training / 5,000 test concatenations — [Personal VAD §3.1–3.2](https://arxiv.org/pdf/1908.04284). The authors note that no public dataset has both natural speaker turns and enrollment (§3.1).
- ET concatenates the 256-dim target embedding to every frame's 40-dim log-mel features and feeds a **2-layer, 64-cell LSTM** — [§2.2.3, §3.3, Fig. 2](https://arxiv.org/pdf/1908.04284). This confirms AB item 9: ET is a recurrent, framewise enrollment-concatenation model, not memoryless late fusion.
- Results with MTR, tss AP (Table 1): SC (training-free score combination) 0.777, ST 0.905, ET-CE 0.878, SET 0.938, ET-WPL 0.916. In the open 8-language MLS reproduction (98 / 9 / 35 speaker-disjoint train/dev/test; 140 concatenated test mixtures; 23,310 test frames), SC reaches tss AP **0.9435** against ET 0.9362 (CE) / 0.9432 (WPL) (Table 4) — [Personal VAD v7, Appendix C, Table 4](https://arxiv.org/pdf/1908.04284). Code licence Apache-2.0 (GitHub API) — [wq2012/personal_vad](https://github.com/wq2012/personal_vad).

**REAL-T (real conversational target-speaker extraction; evaluation-only)**
- DEV 1,991 / EVAL1 2,000 / EVAL2 3,000 mix–enroll samples; 64 / 49 / 77 target speakers; mean mixture length 17.26 s and mean enrollment 9.65 s in DEV; mean target ratio 0.75. DEV is the 2025 paper's PRIMARY set. Metrics: TER, speaker similarity, DNSMOS, timing F1 — [REAL-T dataset card](https://huggingface.co/datasets/REAL-TSE/REAL-T).
- Terms: "public evaluation benchmark, not a training set". DEV may be used for model selection, but not for training, fine-tuning or augmentation. EVAL1/EVAL2 are for final reporting only. Package licence CC BY-SA 4.0; source corpora are AISHELL-4, AliMeeting and CHiME-6 (CC BY-SA 4.0), AMI (CC BY 4.0) and DiPCo (CDLA-Permissive-1.0) — [dataset card, "License and terms of use"](https://huggingface.co/datasets/REAL-TSE/REAL-T). Code: [REAL-TSE-Challenge](https://github.com/REAL-TSE/REAL-TSE-Challenge); code licence not checked.
- Known label error: an AMI IB4002 channel mapping fault left speaker labels permuted, and 70 EVAL1 samples are excluded from the corrected rankings — [dataset card](https://huggingface.co/datasets/REAL-TSE/REAL-T). This is a label error, not leakage.
- PRIMARY is defined as "the speaker with the maximum duration proportion" in each mixture — [Li et al., Interspeech 2025, §3.3](https://www.isca-archive.org/interspeech_2025/li25da_interspeech.pdf). Published baselines report TER (%) on PRIMARY: for example BSRNN trained on VoxCeleb1, zh 57.61 / en 69.63; USEF-TFGridnet trained on Libri2Mix-100, 67.98 / 87.27 (Table 5) — [same, Table 5](https://www.isca-archive.org/interspeech_2025/li25da_interspeech.pdf).
- **My count (DEV only, `realt_pairs.py` over the official `*_meta.csv` and `overlap_records.json`; EVAL never read)**: the target has the maximum activity ratio among all listed speakers in **1,809 / 1,991 = 90.9 %** of DEV samples (ties counted as maximum). I did not explain why this is not 100 % given the PRIMARY definition. Enrollment comes from the same session ID prefix in 1,438 / 1,991 samples. Mixtures contain 2 / 3 / 4 / 5 speakers in 153 / 677 / 1,156 / 5 samples — [REAL-T DEV files](https://huggingface.co/datasets/REAL-TSE/REAL-T/tree/main/REAL-T-dev/DEV).

**Targeted sound detection (Urban-TSD-Strong / Strong+; AudioSet-Strong external test)**
- Construction follows the TSDNet protocol on URBAN-SED: 10,000 *synthetic* 10-s soundscapes (1–9 events, 10 classes, 6,000 / 2,000 / 2,000) with UrbanSound8K references. Urban-TSD-Strong pairs a mixture with a reference of a class present in it ("for mixtures containing N target events, up to N positive reference–mixture pairs are formed"). Strong+ adds absent-class negatives. Pairs (Strong / Strong+): train 23,106 / 29,106, validation 7,681 / 9,681, test 7,702 / 9,702 (Table 1) — [arXiv 2603.17025v1, §4.1, Table 1](https://arxiv.org/html/2603.17025v1).
- Metric: segment-based F1 with 200-ms segments plus class-wise accuracy (sed_eval). Baselines (Table 2): Multi-Branch 61.60, CDur 64.75, "Supervised SED" 64.70, CTrans 65.14, TSDNet 76.3, unified ConvNeXt 83.15 (accuracy 95.17). AudioSet-Strong curated subset: F1 76.62 (Table 4) — [same, Tables 2–4](https://arxiv.org/html/2603.17025v1).
- Licences: URBAN-SED v2.0.0 CC BY 4.0 (6.6 GB tarball) — [Zenodo 1324404](https://zenodo.org/records/1324404); UrbanSound8K CC BY-NC 4.0 — [Zenodo 1203745](https://zenodo.org/records/1203745). Code licence not found (GitHub API `license: null`) — [Reference-Guided-Targeted-Sound-Detection](https://github.com/ArigalaAdarsh/Reference-Guided-Targeted-Sound-Detection). I did not find the list defining the curated AudioSet-Strong subset.

**Auditory attention decoding: the KU Leuven record named in the brief (Zenodo 4518754)**
- The record is the "Ultra high-density 255-channel EEG-AAD dataset", v1.1.0, CC BY-NC 4.0. It has 30 male subjects, a 1-kHz SynAmps RT recording, and two Dutch stories, each split into two 6-min parts and presented dichotically through HRTF filtering (left/right). There are four 6-min trials per subject, "in which each story part is used twice", attending left in one and right in the other (1L/1R, 2L/2R) — [Zenodo 4518754](https://zenodo.org/records/4518754). This is not the widely used 16-subject KUL AAD set, which I did not examine.
- Label-table correction: an "Edit 2026/08/11" says the stimulus table previously "encoded the unattended speaker" and has been inverted — [Zenodo 4518754](https://zenodo.org/records/4518754). Any labels derived before that date are suspect. This is a label error, not leakage.
- Known split risk in this task family: even linear spatial-AAD decoders can overfit to eye gaze and trial-specific EEG fingerprints, which inflates within-trial accuracy — [Rotaru et al., "What are we *really* decoding?", J. Neural Eng. 2024 (bioRxiv)](https://www.biorxiv.org/content/10.1101/2023.07.13.548824.full.pdf).

**MS-AASD (self-initiated attention switching, mixed speech)**
- 13 native Chinese adults; 64-channel EEG at 500 Hz; 60 trials of 60 s; 0-dB unspatialised male+female mixtures. Switches are self-initiated and reported by keypress, with a mean of 3.37 per trial (about 1.1–6.6). Windows are labelled by their dominant state. "This initial release contains a randomly selected subset from four of the thirteen participants for research use only" — [Zenodo 17149387](https://zenodo.org/records/17149387). The Zenodo licence field is CC BY 4.0, which conflicts in wording with "research use only" (licence not confirmed for reuse).
- Published protocols on all 13 subjects (SGAD): 1.0-s windows with a 0.2-s step; six protocols (LOTO, LOAO, LOSpO as 3-fold; LOSO, LOSAO, LOSSO as 39-fold). Accuracies range from 72.1 % (CNNT, WD, LOSSO) to 85.6 % (FCTNet, SGAD, LOTO). Under LOSSO, removing the causal sequential-decision module (multi-window history) changes Acc 74.5 → 73.1 and Sw-F1 59.4 → 46.8 (CNNT), and Acc 76.7 → 75.2, Sw-F1 62.3 → 48.5 (FCTNet). Trained on NVIDIA V100 — [SGAD, arXiv 2608.01618, §3, Tables 1–3](https://arxiv.org/pdf/2608.01618).

**ESA-ADB (telecommand-dependent event semantics)**
- Mission1 statistics: 76 channels (58 target), 698 telecommands (priority 0/1/2/3 = 345/323/19/11), 1,594,722 executions, 774.9 M data points, 200 annotated events (118 anomalies, 78 rare nominal events, 4 communication gaps). "Resets caused by telecommands are rare nominal events, but unexpected and non-commanded resets are anomalies." The split is chronological halves, with the last 3 months of the training half used for validation. **The lightweight subsets do not include any telecommands** — [ESA-ADB, Table 1, "Dataset division", "Lightweight subsets"](https://arxiv.org/pdf/2406.17826). Rare nominal events: "only the first occurrence ... may be alarmed" — [Supplementary Table 1, §1.6](https://arxiv.org/pdf/2406.17826).
- Licences: data "under CC BY 3.0 IGO" (paper §5), although the Zenodo API licence field is empty — [ESA-ADB §5](https://arxiv.org/pdf/2406.17826); [Zenodo 12528696](https://zenodo.org/records/12528696). Code MIT (paper §6; GitHub API) — [kplabs-pl/ESA-ADB](https://github.com/kplabs-pl/ESA-ADB). The Mission1 84-month split point is 2007-01-01 (`split_at`) — [data/preprocessed/datasets.csv](https://github.com/kplabs-pl/ESA-ADB/blob/main/data/preprocessed/datasets.csv).

**TS-Haystack v6 (2026-06-30)**
- Four domains. Capture24 (wrist accelerometer, 3 channels, 100 Hz) and UK-DALE are semi-synthetic insertions. **Sleep PSG** (13 channels, 100 Hz, from the PhysioNet/CinC 2018 release, 994 subjects) and **LTAF** (2-lead ECG, 128 Hz, 84 records) are built from natural segments. Ten QA tasks are grouped as Direct Retrieval, Temporal Reasoning (Ordering, State Query, Antecedent), Multi-Step and Anomaly Retrieval — [TS-Haystack v6, §3, Tables 1–3](https://arxiv.org/html/2602.14200v6).
- Definitions (Appendix C.13): Ordering asks "Did {activity_a} occur before {activity_b}?", with the order assigned 50/50. State Query asks "What was the activity level when {event} occurred?", with a seconds-scale needle inside a minutes-scale regime. Antecedent asks "What activity occurred immediately before {target}?" — [v6 Appendix C.13](https://arxiv.org/html/2602.14200v6).
- Splits: 1000 / 150 / 150 samples per (task, length) cell. Sleep is split 695 / 149 / 150 subjects (seed 42). LTAF is split 67 / 8 / 9 records (seed 4242; other sections say 42, an internal inconsistency). LTAF 100-s Antecedent has 133 test samples — [v6 Appendix B.1, Table 11](https://arxiv.org/html/2602.14200v6).
- Metric: exact match, or IoU ≥ 0.25 for interval tasks. Baselines are only time-series language models (ChatTS, ChatTime, OpenTSLM-Flamingo, ITFormer, ARTS) plus random and a text oracle. For example, LTAF State Query: Flamingo 0.90–0.97, random 0.14–0.33. Sleep Antecedent: Flamingo 0.73–0.75, random 0.20. LTAF Ordering: Flamingo 0.77–0.83, random 0.50. "Our experiments are conducted on a single NVIDIA H100 GPU" — [v6 Tables 7–8](https://arxiv.org/html/2602.14200v6).
- Code: "Our code and datasets are publicly available" (abstract). The repository LICENSE text is CC BY-NC 4.0, although the GitHub API reports `NOASSERTION` — [LICENSE](https://github.com/AI-X-Labs/TS-Haystack/blob/main/LICENSE). Source-data licences: LTAF ODC-By 1.0 — [PhysioNet LTAFDB](https://physionet.org/content/ltafdb/1.0.0/); CinC 2018 ODC-By 1.0, with 994 training / 989 test subjects whose test labels are not used — [PhysioNet challenge-2018](https://physionet.org/content/challenge-2018/1.0.0/). Licence of the derived Haystack data: not stated (licence not confirmed).

**Other items screened but not scored**
- An ear-EEG three-speaker dataset with "dynamic attention switching": no dataset URL in the abstract, accuracies 37.6–41.5 % — [arXiv 2510.19174](https://arxiv.org/abs/2510.19174). Not scored (availability not found).

### Inferences
- Strongest cue-free or similarity shortcut per candidate:
  - DCASE: prototype or template cosine.
  - TS-SUPERB / Personal VAD: VAD × framewise speaker cosine (SC). It already matches or beats learned ET in the open reproduction.
  - REAL-T: dominant speaker (90.9 % by my count).
  - URBAN-TSD: class-agnostic SED plus reference-class matching.
  - AAD: memoryless stimulus-reconstruction correlation.
  - MS-AASD: window-wise decoding plus non-neural smoothing.
  - ESA-ADB: telecommand lookup at the event time.
  - TS-Haystack State Query: the majority regime of the whole context. Ordering: the absolute positions of the two needles.
- REAL-T cannot test C-c as it stands. When the designated target is the dominant speaker 9 times in 10, a model that ignores the enrollment can extract the right speaker in most samples.

### Gaps
- TS-SUPERB does not report how many test speakers there are. I took the LibriSpeech test-clean source from the SparseLibriMix README; the speaker count was not verified here.
- REAL-T challenge timing-F1 baselines ([arXiv 2607.15198](https://arxiv.org/abs/2607.15198)) were not opened, and the REAL-TSE-Challenge code licence was not checked.
- KUL 255-ch: I did not find published decoding accuracies on a fixed split in this session. The dataset paper (Mundanad Narayanan et al., J. Neural Eng. 2021) was not opened.
- AudioSet-Strong curated TSD subset: definition not found.
- DBLP returned a bot-challenge page and was not bypassed ("not verified"). OpenAlex and Semantic Scholar returned HTTP 429 (see Q6).

## Q2. Which candidates allow a paired cue-switch (current observation, its position and K/V fixed; only the earlier cue changes), and how many eligible pairs exist?

### Takeaway
Paired cue-switches exist *in the official protocol* only for TS-SUPERB PVAD: every test mixture is scored twice, once with each speaker as target. That gives 500 pairs per overlap condition (2,000 test pairs) and 1,500 dev pairs. DCASE training files contain 124 natural re-cue pairs (my training-only count), concentrated in 11 recordings (110 pairs come from 5 BirdVox files). REAL-T DEV has only 3. AAD "pairs" keep the stimulus but not the EEG, so K/V cannot be held fixed.

### Cited Findings
- **TS-SUPERB.** `create_mix2enr.py` loops `for tgt_spk in ["s1", "s2"]` for each mixture, and the enrollment is the same speaker's source taken from a *different* mixture — [create_mix2enr.py](https://github.com/BUTSpeechFIT/TS_SUPERB/blob/main/local/sparselibrimix/create_mix2enr.py). The dev and test maps used by `prepare_data.sh` (lines 150–157) apply one test map to all four overlap directories — [prepare_data.sh](https://github.com/BUTSpeechFIT/TS_SUPERB/blob/main/local/prepare_data.sh). **My count** of the official maps: dev `map_mixture2enrollment` has 3,000 rows = 1,500 mixtures, each with both s1 and s2 as targets; the test map has 1,000 rows = 500 mixtures, each with both targets. Applied to four overlap conditions, that is 2,000 test mixture pairs — [test map](https://github.com/BUTSpeechFIT/TS_SUPERB/blob/main/local/sparselibrimix/metadata/test/map_mixture2enrollment); [dev map](https://github.com/BUTSpeechFIT/TS_SUPERB/blob/main/local/sparselibrimix/metadata/dev/map_mixture2enrollment). The maps contain no activity labels. Labels are generated per target: tss for target segments, ntss for others, ns otherwise — [downstream/pvad/dataset.py](https://github.com/BUTSpeechFIT/TS_SUPERB/blob/main/downstream/pvad/dataset.py). Training uses 3-s random crops of mixture and enrollment (`SEGMENT = 3`, same file).
- **DCASE 2024 training files only** (`dcase_recue_count.py`; rules fixed before counting; validation and evaluation annotations never read) — [Zenodo 10829604, Development_set_annotations.zip](https://zenodo.org/records/10829604):
  - Rules: a support-eligible class has ≥ 5 POS in the file. For a pair (A, B), T = max(end of A's 5th POS, end of B's 5th POS). L2 = at least one POS of A or B starting at or after T. L3 = POS of both after T.
  - Files by number of support-eligible classes: 1 class in 162 files, 2 in 3, 3 in 4, and 5, 6, 7, 8, 9 in one file each. So 12 of 174 files have ≥ 2 eligible classes.
  - Pairs: L1 = 125, **L2 = 124 in 11 files**, **L3 = 121 in 10 files**. By subset (L1/L2/L3): BV 110/110/108 (5 files), HT 7/7/7, MT 6/6/6, WMW 2/1/0.
  - In all 124 L2 pairs, switching the cue turns at least one probe event from POS to NEG. Across pairs, 15,681 event-label flips are counted with multiplicity, and no POS→UNK flips occur. In 122 of the 124 pairs there are also UNK-labelled rows for A or B after T; these are excluded regions under the official metric.
  - Caveat: annotation completeness of the training files is not verified.
- **REAL-T DEV** (my count): 528 mixtures; 525 have one designated target and **3 mixtures have 2 targets**, giving **3 natural pairs** (29 samples). Building more pairs would need enrollments for non-designated speakers, which the package does not ship — [REAL-T DEV](https://huggingface.co/datasets/REAL-TSE/REAL-T/tree/main/REAL-T-dev/DEV). Constructed pairs: not counted.
- **URBAN-TSD**: same-mixture multi-reference positives exist by construction (Table 1: 23,106 positive pairs over 6,000 training mixtures). The number of *distinct-class* pairs per mixture is not counted, because the annotations sit inside the 6.6-GB URBAN-SED tarball — [arXiv 2603.17025v1, Table 1](https://arxiv.org/html/2603.17025v1); [Zenodo 1324404](https://zenodo.org/records/1324404).
- **KUL 255-ch AAD**: the official table gives 2 stimulus-matched opposite-attention trial pairs per subject × 30 subjects = 60 pairs — [Zenodo 4518754](https://zenodo.org/records/4518754). The EEG is the observation, and it differs between the two trials of a pair.
- **MS-AASD**: no paired cue-switch; switches are endogenous — [Zenodo 17149387](https://zenodo.org/records/17149387).
- **ESA-ADB Mission1** (my count from the official `anomaly_types.csv` and `labels.csv`, read by HTTP range requests from the official zip; events starting before 2007-01-01 only): 109 events (104 training, 5 validation), of which 63 are anomalies, 42 rare events and 4 communication gaps. Two anonymised classes have both categories in this period: class_22 (15 rare events / 17 anomalies) and class_2 (1 / 1) — [Zenodo 12528696, ESA-Mission1.zip](https://zenodo.org/records/12528696). Whether a category difference is *caused* by a telecommand cannot be read from the anonymised metadata. The telecommand execution files are Python pickles; I did not deserialise them (unsafe for untrusted data). Status: not counted.
- **TS-Haystack**: one queried needle per sample; no released same-haystack/different-query pairs (Appendix C.13). Pairs could be built with the public generator (CC BY-NC); not counted — [v6](https://arxiv.org/html/2602.14200v6).
- **Personal VAD**: same-concatenation/other-target pairs can be built for n ≥ 2 (n ∼ U{1, 3}). The released reproduction test set is 140 mixtures; not counted — [Personal VAD §3.2.1, Appendix C](https://arxiv.org/pdf/1908.04284).

### Inferences
- Only TS-SUPERB offers the full intervention: same mixture, same positions, labels that change with the cue, and an official scoring of both targets. The cue is an external enrollment, though, not an earlier part of the same stream. To make it "history", the enrollment has to be prefixed (or streamed) before the mixture, and the mixture's K/V cached so they stay fixed.
- DCASE gives the most *natural* within-recording re-cue, but the counted pairs are concentrated. Splitting by pair would leak: two pairs from one file share audio. Splitting by file leaves 11 files, too few for a confirmatory test.

### Gaps
- Distinct-class pair counts for URBAN-TSD; constructed pair counts for REAL-T, Personal VAD and TS-Haystack: not counted.
- The ESA-ADB telecommand-to-event lag needs a safe pickle reader in an isolated environment (not done).

## Q3. Cue-to-probe distance in tokens for plausible strides, and the fraction of the cue that survives in the slowest branch

### Takeaway
For enrollment-prefixed short mixtures (TS-SUPERB about 10 s, URBAN-TSD 10 s), a 0.16–0.2-s stride keeps 13–45 % of the cue signal at mid to end of the mixture. At ≤ 0.1-s strides it drops to about 2–20 %. REAL-T (17 s) and DCASE streaming probes are far longer than the slowest branch at audio-rate strides. DCASE's median first probe event lies 17.7 s after both supports (177 tokens at 0.1 s, 0.36 % left), and the median over all probe events is 3,086 s.

### Cited Findings
- Distances and survival are my arithmetic, with (31/32)^k evaluated at the listed strides. Inputs: TS-SUPERB mean test mixture about 10.4 s (5.8 h / 2,000 mixtures, assuming Table I's 5.8 h covers the four 500-mixture conditions) — [TS-SUPERB Table I](https://arxiv.org/pdf/2505.06660); REAL-T mean mixture 17.26 s and enrollment 9.65 s — [dataset card](https://huggingface.co/datasets/REAL-TSE/REAL-T); URBAN-SED 10-s soundscapes — [arXiv 2603.17025v1 §4.1](https://arxiv.org/html/2603.17025v1); DCASE distances from my training-file count; MS-AASD mean dwell 60 / (3.37 + 1) ≈ 13.7 s — [Zenodo 17149387](https://zenodo.org/records/17149387).

| Case (distance from cue end) | 0.08 s | 0.1 s | 0.16 s | 0.2 s | 0.5 s | 1.0 s |
|---|---|---|---|---|---|---|
| TS-SUPERB mid-mixture (5.2 s) | k=65, 12.7 % | 52, 19.2 % | 32, 35.6 % | 26, 43.8 % | 10, 71.9 % | 5, 84.8 % |
| TS-SUPERB mixture end (10.4 s) | 130, 1.6 % | 104, 3.7 % | 65, 12.7 % | 52, 19.2 % | 21, 51.7 % | 10, 71.9 % |
| REAL-T mid (8.6 s) | 108, 3.3 % | 86, 6.5 % | 54, 18.0 % | 43, 25.4 % | 17, 57.8 % | 9, 76.0 % |
| REAL-T end (17.3 s) | 216, 0.11 % | 173, 0.42 % | 108, 3.3 % | 86, 6.5 % | 35, 33.4 % | 17, 57.8 % |
| URBAN-TSD mid (5 s) | 62, 13.7 % | 50, 20.4 % | 31, 37.1 % | 25, 45.2 % | 10, 72.8 % | 5, 85.3 % |
| URBAN-TSD end (10 s) | 125, 1.9 % | 100, 4.2 % | 62, 13.7 % | 50, 20.4 % | 20, 53.0 % | 10, 72.8 % |
| DCASE pairs, p25 first probe event (6.1 s) | 76, 9.0 % | 61, 14.6 % | 38, 30.0 % | 30, 38.2 % | 12, 68.1 % | 6, 82.5 % |
| DCASE pairs, median first probe event (17.7 s) | 221, 0.09 % | 177, 0.36 % | 111, 3.0 % | 89, 6.0 % | 35, 32.5 % | 18, 57.0 % |
| DCASE pairs, median of all probe events (3,086 s) | ≈ 0 | ≈ 0 | ≈ 0 | ≈ 0 | 6,173, ≈ 0 | 3,086, ≈ 0 |
| MS-AASD mean dwell since last switch (13.7 s) | 172, 0.43 % | 137, 1.3 % | 86, 6.6 % | 69, 11.3 % | 27, 41.8 % | 14, 64.7 % |
| KUL trial midpoint since instruction (180 s) | ≈ 0 | ≈ 0 | ≈ 0 | ≈ 0 | 360, 0.001 % | 180, 0.33 % |

- DCASE distance distribution (my count, 124 L2 pairs): first probe event after T is min 0.15 s, p25 6.06, median 17.72, p75 68.18, max 2,373 s. All probe events: p25 1,114, median 3,086, p75 5,616, max 7,093 s. Probe length lower bound (last annotation end − T): median 5,223 s — [Zenodo 10829604 annotations](https://zenodo.org/records/10829604).
- Plausible strides: SED segment metric 200 ms — [arXiv 2603.17025v1 §5](https://arxiv.org/html/2603.17025v1); PVAD label frame shift 256 samples at 16 kHz (16 ms) — [dataset.py](https://github.com/BUTSpeechFIT/TS_SUPERB/blob/main/downstream/pvad/dataset.py); MS-AASD SGAD step 0.2 s — [SGAD §3.1](https://arxiv.org/pdf/2608.01618). DCASE call durations range from 0.06 to 11.67 s by subset (2022 data) — [Nolasco et al. 2023, Table 1](https://arxiv.org/pdf/2305.13210). A 0.5-s stride would be coarser than many calls.

### Inferences
- Survival in one linear branch is an upper bound on what reaches the query. Branch mixing, soma reset, intervening input and normalisation all reduce it (AB item 9). Conversely, the attention can still read K/V of the current window, so a decayed cue does not mean zero selection.
- For DCASE streaming, the slowest branch cannot carry the cue to most probe events at any audio-scale stride. Only a prefix-packed design (supports placed right before a short probe window) keeps the distance within about 22–69 tokens. That design is a derived task, not the official protocol.

### Gaps
- Actual enrollment lengths in the TS-SUPERB test map: not measured (the enrollment audio was not downloaded).

## Q4. Which shortcut controls must be required?

### Takeaway
Require all controls below for any C-c claim. Three are non-negotiable because published or counted evidence shows they are strong here: the dominant-speaker rule (REAL-T 90.9 %), training-free speaker cosine or SC (≥ learned ET in the open Personal VAD reproduction), and prototype/template similarity (an official DCASE baseline).

### Cited Findings
- Dominant speaker: the REAL-T PRIMARY target is defined as the maximum-duration speaker — [Li et al. 2025 §3.3](https://www.isca-archive.org/interspeech_2025/li25da_interspeech.pdf); 90.9 % of DEV samples by my count.
- Speaker cosine / SC: SC tss AP 0.9435 vs ET 0.9362 / 0.9432 (MLS reproduction, Table 4); 0.777 vs 0.878 / 0.916 in the original with MTR (Table 1) — [Personal VAD](https://arxiv.org/pdf/1908.04284).
- Framewise enrollment concatenation: ET = enrollment embedding concatenated per frame into a 2-layer LSTM — [Personal VAD §2.2.3, §3.3](https://arxiv.org/pdf/1908.04284). A memoryless framewise version has to be built separately; it is not the published ET.
- Prototype similarity / template matching: official DCASE baselines (41.6 / 14.9 evaluation F) — [results](https://dcase.community/challenge2024/task-few-shot-bioacoustic-event-detection-results).
- Fusion-strategy controls on TSD: element-wise multiplication, FiLM and cross-attention were compared — [arXiv 2603.17025v1 §5](https://arxiv.org/html/2603.17025v1).
- Position-only: the AA table rates "first vs last event" tasks as solvable by absolute PE (low value) — AA §4a, lines 868–880. This applies to TS-Haystack Ordering.
- Trial fingerprint / gaze control for AAD — [Rotaru et al. 2024](https://www.biorxiv.org/content/10.1101/2023.07.13.548824.full.pdf).

### Inferences
Required control set for a C-c test, each matched in parameters and energy where trainable:
1. Cue-free model: same architecture, with the cue zeroed and separately shuffled across items.
2. Dominant-source rule (most active speaker or loudest/longest event).
3. Training-free similarity: SC for speech, prototype cosine for DCASE, reference-class matching for TSD.
4. Framewise enrollment concatenation, memoryless (MLP / 1-D conv) and recurrent (LSTM ET) as separate controls.
5. Late fusion L (memoryless) and the AB §5 controls: U, a matched analog EMA query, and a same-capacity recurrent query.
6. Position-only / progress-only (absolute and relative position of the probe).
7. Task-specific rules: majority regime for TS-Haystack State Query; telecommand lookup within Δt for ESA-ADB; non-neural temporal smoothing (HMM / majority) for MS-AASD.
8. For AAD: a trial-held-out split and a gaze/EOG regression control.

### Gaps
- No published cue-free (no-enrollment) PVAD result was found for TS-SUPERB.

## Q5. Re-scored candidate table (strict rubric), status and cheapest falsifying diagnostic

### Takeaway
No candidate is Eligible, and none reaches the C-c specialised band (C ≥ 16 *and* total ≥ 60). TS-SUPERB PVAD scores highest (published protocol 56.5, auxiliary band, C 19). DCASE official scores 49.0 and the DCASE training-file re-cue derivation 47.0 (C 17). REAL-T falls to 26.5 because of the counted dominant-speaker shortcut. TS-Haystack Ordering, the C-a order task found along the way, scores 41.5 and is limited by the position shortcut (A3).

### Cited Findings
- Rubric, caps, mandatory conditions and selection rules: AA §4a, §4e, §4g (local file above). E2 on 5-point items is capped at 3.7 (one decimal, no rounding up).
- Cost lower bounds for M7 (computed; not measured). Assumptions: width 384, 2 blocks, T = 4 spiking steps, training ≈ 3 × forward, 2 FLOPs per MAC, linear patch embedding. Throughput 2–10 TFLOP/s effective:
  - TS-SUPERB PVAD: 48,000 training items × 6 s at 80 ms → 3.6 M tokens and 3.6e14 FLOP per epoch → 0.6–3.0 min per epoch.
  - URBAN-TSD-Strong+: 29,106 × 14 s at 100 ms → 4.1 M tokens, 3.9e14 FLOP → 0.7–3.3 min.
  - DCASE training: 21 h at 100 ms → 0.76 M tokens, 8.5e13 FLOP → 0.1–0.7 min.
  - LTAF-Haystack 2-h cell: 1-s tokens, N = 7,200 → 2.5e15 FLOP → 4–21 min.
  - Sleep-Haystack 9-h cell: 10-s tokens, N = 3,240 → 1.1e15 FLOP → 2–9 min.
  - ESA-ADB Mission1 84-month training set (7,364,161 rows × 87 dimensions, per [datasets.csv](https://github.com/kplabs-pl/ESA-ADB/blob/main/data/preprocessed/datasets.csv)): patch 8 → 0.92 M tokens, 8.7e13 FLOP → 0.1–0.7 min.
  - These bounds ignore a sequential per-token neuron loop, audio decoding and I/O, which can dominate by orders of magnitude. They meet M7's "computed estimate" wording only, so every D3 is scored E1 (≤ 2.0) and a 1-epoch smoke run is required before any plan. The only comparable published hardware statements give no runtimes: TS-Haystack "single NVIDIA H100" — [v6](https://arxiv.org/html/2602.14200v6); SGAD "NVIDIA V100" — [SGAD §3.3](https://arxiv.org/pdf/2608.01618).

### Inferences

#### 5a. Summary table

| # | Row (task / protocol) | Status (M1–M10) | Unconfirmed M | A /30 | B /20 | C /20 | D /30 | Total | Band |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| R1 | DCASE 2024 Task 5, official few-shot protocol | Pending | M5 (no position/content-matched pairs in official eval) | 10.5 | 4.0 | 11.5 | 23.0 | **49.0** | below 50 |
| R2 | DCASE derived: training-file natural re-cue (124 counted pairs, 11 files) | Pending | M3 (no independent split; 11 files), M9 (pair-level split would leak) | 14.0 | 3.0 | 17.0 | 13.0 | **47.0** | below 50 (C ≥ 16) |
| R3 | TS-SUPERB PVAD, published protocol (both-target maps) | Pending | M2 (NTT evaluation-only licence on recipe code; WHAM! NC; map-file licence not confirmed), M6 (dominant-speaker rate not counted) | 15.5 | 2.0 | 19.0 | 20.0 | **56.5** | auxiliary (C ≥ 16, total < 60) |
| R4 | TS-SUPERB-derived causal cue-prefixed PVAD, K/V-fixed intervention, no SSL upstream | Pending | M2 as R3; no published baseline | 15.5 | 2.0 | 19.0 | 14.0 | **50.5** | auxiliary |
| R5 | REAL-T official (evaluation-only TSE) | Excluded for C-c (training forbidden; dominant-speaker shortcut 90.9 %); external check only | — | 3.5 | 1.5 | 4.5 | 17.0 | **26.5** | below 50 |
| R6 | REAL-T derived: non-designated target cue-switch | Diagnostic only (pairs not counted; enrollments not shipped) | M3, M5 | 7.5 | 1.5 | 7.8 | 8.0 | **24.8** | below 50 |
| R7 | Urban-TSD-Strong / Strong+ (TSDNet protocol) | Diagnostic only (synthetic soundscapes; code licence not found) | M1 (synthetic mixing), M2 (code) | 10.5 | 1.5 | 13.5 | 18.0 | **43.5** | below 50 |
| R8 | AudioSet-Strong curated TSD external test | Excluded (subset definition not found) | M2, M3 | 5.5 | 1.5 | 6.0 | 6.0 | **19.0** | below 50 |
| R9 | KU Leuven 255-ch EEG-AAD (Zenodo 4518754) | Excluded for C-c (cue not in the input; K/V cannot be fixed) | M3 (no official split found), M5 | 3.5 | 1.5 | 6.0 | 13.0 | **24.0** | below 50 |
| R10 | MS-AASD (SGAD protocols) | Pending (4/13 participants public; licence wording conflict) | M2, M3 | 6.5 | 3.0 | 7.0 | 10.0 | **26.5** | below 50 |
| R11 | Personal VAD (LibriSpeech concatenation; MLS reproduction) | Diagnostic only (original data unreleased; reproduction small) | M2 (original data), M3 | 9.5 | 1.5 | 10.0 | 14.0 | **35.0** | below 50 |
| R12 | ESA-ADB Mission1 official (full channels + priority-3 TCs) | Pending | M5 (no matched pairs), M7 (computed only) | 11.0 | 4.0 | 6.0 | 18.5 | **39.5** | below 50 |
| R13 | ESA-ADB derived commanded vs non-commanded events | Diagnostic only (cause of category not identifiable) | M4, M5 | 7.0 | 3.0 | 5.0 | 7.0 | **22.0** | below 50 |
| R14 | TS-Haystack v6 Sleep / LTAF State Query (official QA) | Pending | M2 (derived-data licence not stated; code NC), M5 | 10.0 | 8.0 | 10.0 | 16.5 | **44.5** | below 50 |
| R15 | TS-Haystack v6 Sleep / LTAF Ordering + Antecedent (C-a) | Pending | M5/M6 (position shortcut uncontrolled) | 16.0 | 3.0 | 6.0 | 16.5 | **41.5** | below 50 |
| R16 | TS-Haystack-derived paired-cue State Query (exemplar prefix) | Diagnostic only (not counted) | M3, M5 | 8.0 | 5.0 | 7.8 | 8.0 | **28.8** | below 50 |

Condition notes common to all rows: M1 is satisfied by continuous waveforms (audio, EEG, ECG, PSG, telemetry); synthetic *mixing* of real recordings is flagged where relevant. M10: every row's primary hypothesis is C-c, except R15 (C-a).

#### 5b. Item-level scores (score / E / source / protocol)

**R1 DCASE 2024 Task 5 — official protocol (validation / evaluation, single class per file)**

| Item | Score / E | Source | Protocol |
|---|---|---|---|
| A1 10 | 7.0 / E3 | [task page](https://dcase.community/challenge2024/task-few-shot-bioacoustic-event-detection) rule: target defined only by the first 5 POS | official eval |
| A2 12 | 1.5 / E1 | [Nolasco 2023, p. 29](https://arxiv.org/pdf/2305.13210) non-stationarity (hypothesis, not an order effect) | official eval |
| A3 8 | 2.0 / E1 | no position-matched control in official eval | official eval |
| B1 12 | 3.0 / E1 | [Nolasco Table 1](https://arxiv.org/pdf/2305.13210) event lengths 0.06–11.67 s across subsets | official eval |
| B2 8 | 1.0 / E1 | none | official eval |
| C1 12 | 10.0 / E3 | official rule: only the cued class is positive; other sounds are not targets | official eval |
| C2 8 | 1.5 / E1 | one class per eval file, so no paired cue-switch | official eval |
| D1 10 | 9.0 / E3 | official split; baselines 41.6 / 14.9; best 65.2 ([results](https://dcase.community/challenge2024/task-few-shot-bioacoustic-event-detection-results)); MIT code; CC BY 4.0 data | official |
| D2 5 | 3.5 / E3 | 66 eval files / 8 subsets; 43 validation files / 6 subsets | official |
| D3 5 | 2.0 / E1 | computed lower bound (Q5 Cited Findings) | derived training setup |
| D4 5 | 4.0 / E3 | 372-KB annotation zip; training-free count done; template matching is official | official |
| D5 5 | 4.5 / E3 | four editions 2021–2024; bioacoustic monitoring | official |

**R2 DCASE derived — training-file natural re-cue**

| Item | Score / E | Source | Protocol |
|---|---|---|---|
| A1 | 8.0 / E3 | my count: all 124 L2 pairs flip ≥ 1 probe label with the cue (official annotations) | derived, training files |
| A2 | 1.0 / E1 | none | derived |
| A3 | 5.0 / E3 | pairs share the probe audio and absolute position; the cue supports sit at different times (cue-position confound) | derived |
| B1 | 2.0 / E1 | as R1 | derived |
| B2 | 1.0 / E1 | none | derived |
| C1 | 11.0 / E3 | 124 pairs; 15,681 flipped event labels | derived |
| C2 | 6.0 / E3 | natural pairs counted, but 110/124 come from 5 BV files; 122/124 contain UNK regions | derived |
| D1 | 3.0 / E1 | no published result on this derivation; official code reusable | derived |
| D2 | 1.0 / E3 | 11 files (10 with both directions) | derived |
| D3 | 2.0 / E1 | computed lower bound | derived |
| D4 | 5.0 / E3 | count already done training-free | derived |
| D5 | 2.0 / E1 | community value of this derivation unknown | derived |

**R3 TS-SUPERB PVAD — published protocol**

| Item | Score / E | Source | Protocol |
|---|---|---|---|
| A1 | 8.0 / E3 | official maps score each mixture with both targets (counted), so cue-free output cannot be right for both on single-speaker frames | official test / dev maps |
| A2 | 0.5 / E1 | no order dependence | official |
| A3 | 7.0 / E3 | paired trials share the mixture and its positions | official |
| B1 | 1.5 / E1 | none | official |
| B2 | 0.5 / E1 | none | official |
| C1 | 11.0 / E3 | [§III-E](https://arxiv.org/pdf/2505.06660) tss/ntss by target identity; 0–60 % overlap (§III-A) | official |
| C2 | 8.0 / E3 | 2,000 test + 1,500 dev official pairs (my count of the maps) | official |
| D1 | 7.0 / E3 | official split; Tables II, IV, VIII; reduced because the recipe code is under the NTT evaluation-only licence and the baselines rely on frozen SSL upstreams | official |
| D2 | 3.0 / E2 | test from LibriSpeech test-clean (speaker count not verified here); 500 mixtures per condition | official |
| D3 | 2.0 / E1 | computed lower bound | derived training setup |
| D4 | 4.0 / E3 | maps counted training-free; SC needs only a pretrained speaker encoder | official |
| D5 | 4.0 / E3 | ICASSP benchmark; PVAD task (Ding et al. 2020) | official |

**R4 TS-SUPERB-derived causal cue-prefixed PVAD, K/V-fixed intervention** — A1–C2 identical to R3 (same official pairs and rule).

| Item | Score / E | Source | Protocol |
|---|---|---|---|
| A1, A2, A3 | 8.0 / E3; 0.5 / E1; 7.0 / E3 | as R3 | derived causal |
| B1, B2 | 1.5 / E1; 0.5 / E1 | as R3 | derived |
| C1, C2 | 11.0 / E3; 8.0 / E3 | as R3; intervention = enrollment-prefix swap with the mixture's K/V cached | derived |
| D1 | 3.0 / E1 | no published causal or non-SSL baseline | derived |
| D2 | 3.0 / E2 | as R3 | derived |
| D3 | 2.0 / E1 | computed | derived |
| D4 | 4.0 / E3 | as R3 | derived |
| D5 | 2.0 / E1 | new protocol | derived |

**R5 REAL-T official**

| Item | Score / E | Source | Protocol |
|---|---|---|---|
| A1 | 2.0 / E3 | my count: target = dominant speaker in 90.9 % of DEV samples; PRIMARY definition ([§3.3](https://www.isca-archive.org/interspeech_2025/li25da_interspeech.pdf)) | DEV (= PRIMARY) |
| A2 | 0.5 / E1 | none | official |
| A3 | 1.0 / E1 | only 3 natural pairs | official |
| B1 | 1.0 / E1 | none | official |
| B2 | 0.5 / E1 | none | official |
| C1 | 4.0 / E3 | rule says extract the designated target, but designation ≈ dominance | official |
| C2 | 0.5 / E3 | 3 pairs in 528 DEV mixtures (counted) | DEV |
| D1 | 4.0 / E3 | official splits and toolkit; TER baselines (Table 5); training forbidden | official |
| D2 | 3.0 / E3 | 64 / 49 / 77 target speakers; EVAL1 session-disjoint from DEV | official |
| D3 | 2.0 / E1 | inference only: 1,991 × about 27 s | official |
| D4 | 4.0 / E3 | dominance and pair counts done from metadata | DEV |
| D5 | 4.0 / E3 | real conversations; SLT 2026 challenge | official |

**R6 REAL-T derived (non-designated target)** — A1 4.0/E1; A2 0.5/E1; A3 3.0/E1; B1 1.0/E1; B2 0.5/E1; C1 4.8/E1; C2 3.0/E1; D1 1.0/E1; D2 2.0/E1; D3 1.0/E1; D4 2.0/E1; D5 2.0/E1. Sources: the REAL-T card (enrollments only for designated targets; per-speaker activity in `overlap_records.json`). Protocol: derived, would need enrollments cut from AMI / CHiME-6 / AISHELL-4 / AliMeeting / DiPCo. The REAL-T terms forbid training on DEV/EVAL.

**R7 Urban-TSD-Strong / Strong+**

| Item | Score / E | Source | Protocol |
|---|---|---|---|
| A1 | 6.0 / E3 | reference defines the target; Strong+ absent-class negatives ([§4.1](https://arxiv.org/html/2603.17025v1)) | published |
| A2 | 0.5 / E1 | none | published |
| A3 | 4.0 / E2 | multiple references per mixture (Table 1); distinct-class pairs not counted | published |
| B1 | 1.0 / E1 | none | published |
| B2 | 0.5 / E1 | none | published |
| C1 | 9.0 / E3 | rule: detect the reference class among 1–9 events of 10 classes | published |
| C2 | 4.5 / E2 | same-mixture multi-reference structure (Table 1), not counted | published |
| D1 | 7.0 / E3 | URBAN-SED split 6,000 / 2,000 / 2,000; Table 2 baselines; code licence not found | published |
| D2 | 3.0 / E3 | 2,000 test soundscapes / 9,702 Strong+ test pairs; synthetic, from a finite clip pool | published |
| D3 | 2.0 / E1 | computed | derived training setup |
| D4 | 3.0 / E2 | counting needs the 6.6-GB tarball | published |
| D5 | 3.0 / E2 | active but niche task | published |

**R8 AudioSet-Strong curated TSD external test** — A1 4.0/E1; A2 0.5/E1; A3 1.0/E1; B1 1.0/E1; B2 0.5/E1; C1 6.0/E2 ([Table 4](https://arxiv.org/html/2603.17025v1), real recordings); C2 0.0/E0 (subset not found); D1 2.0/E1; D2 0.0/E0 (size not found); D3 1.0/E1; D4 1.0/E1; D5 2.0/E1. Protocol: published external evaluation.

**R9 KUL 255-ch EEG-AAD**

| Item | Score / E | Source | Protocol |
|---|---|---|---|
| A1 | 2.0 / E1 | attention is reflected in the current EEG; no history-necessity evidence | dataset |
| A2 | 0.5 / E1 | none | dataset |
| A3 | 1.0 / E1 | none | dataset |
| B1 | 1.0 / E1 | none | dataset |
| B2 | 0.5 / E1 | none | dataset |
| C1 | 4.0 / E2 | which stimulus envelope matters depends on the instructed side ([Zenodo](https://zenodo.org/records/4518754)) | dataset |
| C2 | 2.0 / E3 | 60 stimulus-matched opposite-attention trial pairs, but the EEG observation changes | dataset |
| D1 | 2.0 / E1 | no official split or baseline found in this session | — |
| D2 | 3.0 / E3 | 30 subjects | dataset |
| D3 | 2.0 / E1 | computed | — |
| D4 | 3.0 / E2 | stimuli plus label table; label table corrected 2026-08-11 | dataset |
| D5 | 3.0 / E2 | neuro-steered hearing aids | — |

**R10 MS-AASD** — A1 4.0/E2 (SGAD Table 3, history module ablation; all 13 subjects, not reproducible on the 4-participant release); A2 1.5/E1 (current state = last switch: recency, not order); A3 1.0/E1; B1 2.0/E1 (1.1–6.6 switches per trial); B2 1.0/E1; C1 6.0/E2 (which stream to track depends on the latest endogenous switch); C2 1.0/E1; D1 2.0/E1 (published protocols need unreleased subjects); D2 1.0/E3 (4 public participants); D3 2.0/E1; D4 2.0/E1; D5 3.0/E2. Protocol: SGAD six protocols.

**R11 Personal VAD** — A1 6.0/E3 (random target selection rule, §3.2.1); A2 0.5/E1; A3 3.0/E1 (pairs constructible, not counted); B1 1.0/E1; B2 0.5/E1; C1 7.0/E3 (rule; but concatenated speech has no overlap, so selection reduces to per-frame verification, and SC ≥ ET in Table 4); C2 3.0/E1; D1 3.0/E2 (original data unreleased; open MLS reproduction, Apache-2.0); D2 2.0/E3 (35 test speakers, 140 mixtures); D3 2.0/E1; D4 4.0/E3 (SC is training-free given a speaker encoder); D5 3.0/E2. Protocol: original concatenation and MLS reproduction.

**R12 ESA-ADB Mission1 official** — A1 5.0/E3 (Supp. Table 1 annotation rule: commanded vs non-commanded); A2 4.0/E3 (first-occurrence-only alarming rule; solvable partly by order position); A3 2.0/E1; B1 3.0/E1; B2 1.0/E1; C1 5.0/E3 (rule; 2 mixed-category classes in train+val by my count); C2 1.0/E1; D1 8.0/E3 (official chronological split, Table 2 baselines, MIT code, CC BY 3.0 IGO data per §5); D2 1.5/E3 (one spacecraft; 91 test events); D3 2.0/E1; D4 3.0/E3 (metadata CSVs read training-free; TC pickles not read); D5 4.0/E3. Protocol: full channels with priority-3 TCs (the lightweight subsets have none).

**R13 ESA-ADB derived commanded vs non-commanded** — A1 4.0/E1; A2 1.0/E1; A3 2.0/E1; B1 2.0/E1; B2 1.0/E1; C1 4.0/E1; C2 1.0/E1; D1 1.0/E1; D2 1.0/E1; D3 1.0/E1; D4 2.0/E1; D5 2.0/E1. Source: my train+val count (class_22: 15 rare / 17 anomaly; class_2: 1 / 1); the cause is not identifiable.

**R14 TS-Haystack v6 State Query (Sleep, LTAF)** — A1 6.0/E3 (Appendix C.13 rule; Tables 7–8 random vs model); A2 2.0/E1; A3 2.0/E1 (no position-only baseline); B1 6.0/E3 (rule: seconds-scale needle inside a minutes-scale regime); B2 2.0/E1; C1 8.0/E3 (the queried event determines the region to read; but the cue is text, not signal history); C2 2.0/E1; D1 6.0/E3 (participant/record splits, TSLM-only baselines, CC BY-NC code); D2 2.5/E3 (LTAF 9 test records; 150 test samples per cell); D3 2.0/E1; D4 3.0/E3 (public generator); D5 3.0/E2 (new benchmark). Protocol: official QA.

**R15 TS-Haystack v6 Ordering + Antecedent (C-a, found along the way)** — A1 6.0/E3; A2 9.0/E3 (Ordering 50/50 order assignment, Appendix C.13); A3 1.0/E1 (solvable from the two needles' absolute positions: AA §4a "first vs last → absolute PE, low value"); B1 2.0/E1; B2 1.0/E1; C1 5.0/E3 (the question names the events); C2 1.0/E1; D1 6.0/E3; D2 2.5/E3; D3 2.0/E1; D4 3.0/E3; D5 3.0/E2. Protocol: official QA.

**R16 TS-Haystack-derived paired-cue State Query** — A1 4.0/E1; A2 1.0/E1; A3 3.0/E1; B1 4.0/E1; B2 1.0/E1; C1 4.8/E1; C2 3.0/E1; D1 1.0/E1; D2 2.0/E1; D3 1.0/E1; D4 2.0/E1; D5 2.0/E1. Protocol: derived (same haystack, two queried needles in different regimes, exemplar cue prefixed); not counted.

#### 5c. Cheapest falsifying diagnostic per row (training-free where possible; train/validation only, never test)

| Row | Cheapest diagnostic | Falsified if |
|---|---|---|
| R1 | Score a cue-free salient-event detector (PCEN energy + official post-processing) on the *validation* set against the official prototypical baseline (52.1 validation F) | the cue-free detector reaches the prototype baseline: the cue is not needed for the official task |
| R2 | On the 124 counted pairs, score training-free prototype cosine (5 supports → probe events) on flip events, per file | prototype cosine already separates flip events near ceiling (e.g. AUROC ≥ 0.95 in most files): selection reduces to similarity |
| R3 | SC (VAD × framewise cosine to a pretrained speaker embedding) on the *dev* map pairs; dominant-speaker rate per SparseLibri2Mix dev mixture from its metadata | SC tss AP ≈ trained conditioning (as in Personal VAD Table 4), or dominant-speaker rate ≫ 50 % |
| R4 | After R3: swap the cue prefix with the mixture's K/V cached; measure key-ranking reversal and margin, F vs L / ET / analog EMA query (validation only) | no ranking reversal, or F ≤ L, ET and analog query at matched cost (AA V3 failure sentence) |
| R5 | Already done: dominant-speaker rule = designated target in 90.9 % of DEV | already triggered: REAL-T cannot test C-c |
| R6 | Count mixtures where a non-designated speaker has a ≥ 5-s non-overlapped segment in the source corpus | too few counted pairs to support a test |
| R7 | From URBAN-SED annotations: share of positive pairs whose target class is the loudest/longest event; distinct-class pairs per mixture | dominant-event share high, or few distinct-class pairs |
| R8 | Locate the curated subset list | not findable: stays Excluded |
| R9 | Memoryless linear stimulus reconstruction on trial-held-out splits | it matches history-based models (no history needed) |
| R10 | Window decoder + HMM/majority smoothing vs learned history on the 4 public participants | non-neural smoothing matches learned history on Sw-F1 |
| R11 | SC vs ET on constructed same-concatenation/other-target pairs | SC ≈ ET (already the case in Table 4 on standard items) |
| R12 / R13 | Telecommand-lookup rule (priority-3 TC within Δt before event start) on train+val class_22 events, once TC times are extracted safely | the lookup separates rare-event vs anomaly perfectly: lookup, not history-conditioned selection |
| R14 / R16 | Majority regime of the full context (ignore the query) and position-only answer, from generator metadata | majority-regime accuracy ≈ model accuracy |
| R15 | Oracle on needle onset positions only | position oracle ≈ 1.0 (then Ordering tests position, not state) |

#### 5d. Leakage and licence ledger (kept separate)
- **Confirmed leakage**: none confirmed in this session.
- **Label errors (corrected, not leakage)**: KUL 255-ch stimulus table inverted until 2026-08-11; REAL-T AMI IB4002 permutation (70 EVAL1 samples excluded).
- **Split leakage risk**:
  - DCASE derived pairs: pair-level splitting within a file leaks audio.
  - AAD within-trial splitting: trial fingerprints (Rotaru 2024).
  - MS-AASD LOTO: random trial partitioning.
  - URBAN-TSD: whether UrbanSound8K reference clips from the same source recording cross splits was not verified.
- **Same-person inference**:
  - REAL-T: AMI participants recur across meetings (e.g. enrollment EN2002c, mixture EN2002a), so DEV/EVAL1 speaker overlap is possible but not verified.
  - KUL: every pair is within-subject by design.
  - TS-SUPERB: the enrollment is the same speaker from another mixture of the same split, by design.
- **Licence not confirmed**:
  - TS-SUPERB map files in a dual-licence repository; PVAD code under NTT evaluation-only terms.
  - MS-AASD: CC BY 4.0 vs "research use only".
  - TS-Haystack derived data (not stated).
  - ESA-ADB: Zenodo API licence field empty, while the paper states CC BY 3.0 IGO.
  - TSD code: licence not found.

### Gaps
- None of the E1 items was upgraded by new counts beyond those listed. The scores would change only with the counts named in 5c.
- M7 runtime for any NSMT configuration: not measured.

## Q6. Search log (scoping review, not exhaustive) and corrections to the earlier notes

### Takeaway
Academic API coverage was partial. arXiv, Crossref and OpenReview worked. OpenAlex (HTTP 429 on every attempt, including a slow retry), Semantic Scholar (429) and DBLP (bot-challenge page; not bypassed, "not verified") failed. Out of 3,011 retrieved records (1,852 unique titles), 101 passed the title screen. No new in-scope dataset was found beyond those scored above, except an ear-EEG switching dataset without a public URL and AAD datasets that were not scored.

### Cited Findings
Search log (2026-12-16; generic client name; no requester details in any query):

| DB | Query (8 families) | Total hits | Retrieved | Pagination | Failures |
|---|---|---|---|---|---|
| arXiv API | q1 target speaker voice activity detection | 65 | 65 | 1 page, max 200 | — |
| arXiv | q2 target speech extraction benchmark | 83 | 83 | 1 | — |
| arXiv | q3 targeted sound detection | 570 | 200 | 1 | — |
| arXiv | q4 auditory attention decoding dataset | 48 | 48 | 1 | — |
| arXiv | q5 few-shot bioacoustic event detection | 16 | 16 | 1 | — |
| arXiv | q6 query-by-example detection | 0 | 0 | 1 | — |
| arXiv | q7 time series question answering | 381 | 200 | 1 | — |
| arXiv | q8 needle in a haystack time series | 3 | 3 | 1 | — |
| Crossref | q1–q8 (bibliographic query; totals count any-term matches) | 3,460,851 / 1,090,130 / 1,965,834 / 918,591 / 1,900,253 / 1,807,681 / 3,966,739 / 3,882,321 | 196–200 each | cursor, 2 pages × 100 | — |
| OpenReview v2 | q1–q8 | 10,000 each (capped count) | 100 each | 1 page | — |
| OpenAlex | q1–q8 | — | 0 | cursor planned, 2 pages | HTTP 429 on every query, in the first pass and in a slow retry (5 tries with backoff) |
| DBLP | q1–q8 | — | 0 | — | first pass non-JSON; retry returned a "Making sure you're not a bot!" page; not bypassed (not verified) |
| Semantic Scholar | q1 only | — | 0 | — | HTTP 429 after 3 tries |
| Web search | AAD trial bias; MS-AASD | — | 10 links each | — | — |

- Screening: 3,011 records → 1,852 unique titles → 101 title-screen hits (title contains dataset/benchmark/corpus/challenge/haystack/database/suite *and* a topic word). By family: q7 27, q3 24, q8 22, q1 11, q4 9, q2 6, q5 4, q6 1.
- Opened (full text, data cards or metadata):
  - Papers: TS-Haystack v6 (2 passes), TS-SUPERB, REAL-T paper, arXiv 2603.17025, Personal VAD v7, ESA-ADB, Nolasco 2023, SGAD.
  - Pages: DCASE 2024 task and results pages, Zenodo API records (4518754, 17149387, 10829604, 7879692, 12528696, 1324404, 1203745), PhysioNet LTAF and CinC 2018, OpenSLR 12, WHAM!.
  - Repositories (GitHub API and raw files): TS_SUPERB, TS-Haystack, ESA-ADB, dcase-few-shot-bioacoustic, SparseLibriMix, personal_vad, the TSD repository.
  - Abstract only: arXiv 2510.19174.
- Title-screened hits **not opened** (possible further C-c or AAD sources): REAL-TSE challenge paper ([arXiv 2607.15198](https://arxiv.org/abs/2607.15198)), M2MeT cross-channel TS-VAD ([arXiv 2202.02687](https://arxiv.org/abs/2202.02687)), MISP 2023 AV-TSE ([arXiv 2309.08348](https://arxiv.org/abs/2309.08348)), MOV-AAD ([arXiv 2610.04180](https://arxiv.org/abs/2610.04180)), multi-scenario AAD EEG ([arXiv 2610.09539](https://arxiv.org/abs/2610.09539)), KU Leuven AV-GC-AAD ([arXiv 2412.01401](https://arxiv.org/abs/2412.01401)), MAD-EEG (OpenReview), DCASE 2022/2023 few-shot overviews ([2207.07911](https://arxiv.org/abs/2207.07911), [2306.09223](https://arxiv.org/abs/2306.09223)), TS-QA benchmarks (MTBench, TSAQA, TRQA).
- Raw results: `/tmp/claude-1001/-home-yschoi-CLS-spiking-transformer-Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning-NSMT/29521dc8-0b33-46a4-a392-cfde9e653c36/scratchpad/cue_api/api_results.json`, `api_results_retry.json`, `search_log.txt`, `retry_log.txt`.

Corrections to the earlier notes (`기여별 필요 데이터셋 전수 탐색/wearable_cue_selection.md`, `snn_benchmarks_order_evidence.md`):
- DCASE best 2024 evaluation system is 65.2 (XF_NUDT_task5_2), not 64.1 — [results](https://dcase.community/challenge2024/task-few-shot-bioacoustic-event-detection-results).
- DCASE 2023/2024 evaluation-set licence: CC BY 4.0 confirmed — [Zenodo 7879692](https://zenodo.org/records/7879692).
- DCASE "C2 natural re-cue E2" was not counted before. Now: 124 pairs in 11 of 174 training files; 162 files have a single support-eligible class.
- DCASE 4.8 GB vs Zenodo 21.9 GB, and HT 3 vs 5 classes: source conflicts recorded (Q1).
- The earlier DCASE design (0.1-s tokens, 30–60-s probes) puts most probe frames 300–600 tokens from the cue, 7.3e-5 to 5.3e-9 survival ((31/32)^300 and (31/32)^600; recomputed).
- Personal VAD ET is an LSTM over framewise enrollment concatenation, not memoryless late fusion. Training-free SC ≥ ET in the open reproduction — [Personal VAD §2.2.3, Table 4](https://arxiv.org/pdf/1908.04284).
- TS-Haystack: code is public (v6 abstract) under CC BY-NC 4.0 (LICENSE file). Sleep/LTAF are natural-segment domains (Sleep from CinC 2018, not Capture-24). The earlier "code only upon acceptance" referred to the OpenReview version.
- ESA-ADB: the lightweight subsets include no telecommands, so a telecommand C-c task needs the full channel set. Train+val mixed-category classes counted. The Zenodo API licence field is empty, while the paper states CC BY 3.0 IGO.
- TS-SUPERB (previously "Pending, details unread"): now read. Official both-target pairs counted; NTT evaluation-only code licence found.
- DWC licence wording: "licence not found" (AB item 15), not "no licence".

### Inferences
- Coverage limitations matter most for AAD and target-speaker families: OpenAlex/DBLP failed, and several screened AAD datasets were not opened. A follow-up should retry OpenAlex at a later time (no bypass) and open the "not opened" list above before declaring any gap.

### Gaps
- Google Scholar, Scopus, Web of Science, IEEE Xplore, ACM DL, PubMed: not searched. Citation chasing: not done.
