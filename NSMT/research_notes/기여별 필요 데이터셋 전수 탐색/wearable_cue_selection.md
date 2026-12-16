# Wearable / IMU / audio / multivariate-sensor tasks with cue-, exemplar- or state-conditioned selection (C-c, also C-a)

Search date: 2026-12-16. Scope: continuous-valued wearable, IMU, audio and multivariate-sensor tasks in which an earlier cue, exemplar or state changes which current observations are relevant, plus long-context activity tasks. Rubric, evidence levels E0-E3 and template: AA section 4 (`/home/yschoi/codex_audit_qa16_20261215/AA/out_contrib_AA.md`, lines 784-1379). Already-covered lists skimmed: audit Z (`/home/yschoi/codex_audit_qa16_20261215/Z/out_datasets_Z.md`) and the 11-26 report (`NSMT/reports/순서와 축적이 중요한 시계열 과제 후보.md`). Scores are mine, made under the AA caps (E3 100 %, E2 75 %, E1 40 %, E0 0). No NSMT result was used in scoring.

Bottom line first (bad news first):
- No candidate in this domain reaches the AA "C-c specialised" bar (C >= 16/20 and total >= 60). The best is the DCASE few-shot bioacoustic event detection task (C 16, total 59).
- DWC / ExRAC, the audit's C-c priority, scores 48 and stays Pending. Each recording has one target action and one total count. No recording carries labels for a second exemplar. The repository has no data licence. The cue is always the first three repetitions, and in 1,356 of 1,502 recordings the target fills 50-90 % of the time.
- In every exemplar task found, the cue sits at a fixed early position. It lies tens of seconds to hours before the observations it governs, while the pathway-A half-lives are at most about 22 token steps. A membrane query cannot carry the cue identity that far. A C-c test therefore needs a derived "cue + probe" format, with the cue kept within roughly 10-20 tokens of the probe or presented again before it.

---

## KQ1. Exemplar- or cue-conditioned counting and retrieval on real wearable sensors (DWC / ExRAC, other IMU counting datasets)

### Takeaway
DWC is still the only public wearable dataset built around exemplar-conditioned counting. Its real-sensor C-c value is weaker than audits Z and AA assumed:
- No data licence is stated anywhere.
- Each recording has a single target and a single total count. There are no per-repetition timestamps and no counts for a second exemplar, so the "swap the exemplar, keep later observations fixed" test has no ground truth.
- The speech cue only marks where the exemplar is. It does not say which action to count.
- Synthetic pre-training is the largest single ablation effect.

The other IMU counting datasets (RecGym, MM-Fit, CaRaCount's dataset, the Nishino data, the Heavymatic cohorts) count without a cue. At best they allow a derived exemplar task, and their licences or labels are partly unverified.

### Cited Findings
**DWC / ExRAC (AAAI 2024)**

Dataset ([paper, "The DWC dataset" section, p. 5](https://arxiv.org/pdf/2312.17330)):
- 1,502 entries from 37 subjects and 50 action classes in 7 broad categories.
- Samsung Galaxy Watch 4: 3-axis accelerometer and 3-axis gyroscope at 100 Hz, audio at 16 kHz.
- Mean duration 68.9 s (about 29 h in total); 3-210 repetitions per entry, about 32 on average; 49,258 repetitions in total.

Collection protocol (same section):
- Subjects said "one", "two", "three" during the first three repetitions.
- They "could perform other types of action or take intermittent breaks".
- Annotators "annotated each sample with the number of repetitions of the action of interest".

Two collection phases (same section):
- Phase 1: 31 subjects, 1,356 entries, with the action of interest filling 50 %-90 % of the duration.
- Phase 2: 6 subjects, 146 entries of 6 actions (picking up, shaking clothes, slicing, tennis racket swinging, drinking/eating, stretching), with the action filling only 10 %-20 % of the duration.

Split ([paper, Experiments, p. 6](https://arxiv.org/pdf/2312.17330)):
- Training = 35 action classes × 25 subjects.
- Test = the other 15 classes × the other 12 subjects.
- Validation = the remaining combinations.
- The Table 1 caption states that the test set shares no subjects and no action categories with training.

Results (MAE / RMSE):

| Source | Setting | Value |
|---|---|---|
| [Table 1, p. 6](https://arxiv.org/pdf/2312.17330) | Mean predictor, val / test | 17.18 / 21.91; 14.80 / 17.49 |
| Table 1 | Frequency-based, val / test | 28.10 / 45.31; 28.65 / 45.39 |
| Table 1 | RepNet, val / test | 11.95 / 17.33; 10.82 / 14.75 |
| Table 1 | TransRAC, val / test | 14.51 / 20.40; 12.97 / 16.82 |
| Table 1 | ExRAC, val / test | 7.66 / 12.25; 7.47 / 13.09 |
| [Table 2, p. 6](https://arxiv.org/pdf/2312.17330) | Validation MAE, components added cumulatively (similarity estimation → constrained detection → distance-preserving loss → pretraining) | 11.30 → 10.87 → 10.32 → 10.05 → 7.66 |
| [Table 3, p. 7](https://arxiv.org/pdf/2312.17330) | One / two / three exemplars, validation | 9.08 / 14.88; 8.74 / 14.29; 7.66 / 12.25 |

- Table 2: pretraining gives the largest single step. The paper calls it "the most crucial component".

Role of the speech cue ([paper, "Exemplar Extraction", p. 3](https://arxiv.org/pdf/2312.17330)):
- A frozen BC-ResNet trained on Speech Commands scores 1-s audio windows (0.1-s step).
- A dynamic program enforces the order and proximity of "one, two, three".
- Only the two most confident positions are kept. Six exemplars are cut at ±10, ±20 and ±40 samples around them.
- The speech therefore localises the exemplar. It carries no class information.

Model and training ([paper, method and implementation sections, pp. 3-6](https://arxiv.org/pdf/2312.17330)):
- Pipeline: a similarity map between the exemplars and the whole sequence (correlation × Soft-DTW), then exemplar-infused features and a convolutional density head.
- Count = sum of the density values.
- Sensor input padded to 28,000 samples. Batch size 1 on an RTX A5000.
- Pretraining uses synthetic sequences built from mined templates, 10× the real training volume, for 30 epochs.

Code release ([`Dataset/DWC.py`](https://raw.githubusercontent.com/cvlab-stonybrook/ExRAC/HEAD/Dataset/DWC.py), [`Config/vanilla.yaml`](https://raw.githubusercontent.com/cvlab-stonybrook/ExRAC/HEAD/Config/vanilla.yaml)):
- The loader reads one `count` and one `action_category` per sample from `metadata_v1.json`.
- Split files exist for `subject`, `action`, `action_plus` (the default) and `extreme`. The `extreme` split has train and val only.
- Each recording is z-scored with a StandardScaler fitted on that whole recording.
- Recordings longer than 28,000 samples are max-pooled with stride 2.
- [`Utils/density_map.py`](https://raw.githubusercontent.com/cvlab-stonybrook/ExRAC/HEAD/Utils/density_map.py) builds the density target from signal peaks plus the count. The loader's docstring marks `density` as "not be used". No per-repetition timestamps are shipped.

Licence and access:
- The [GitHub API](https://api.github.com/repos/cvlab-stonybrook/ExRAC) returns `license: null`. The repository tree has no LICENSE file, and the [README](https://github.com/cvlab-stonybrook/ExRAC) states no licence for the code or the data.
- The data link in [`Data/Readme.MD`](https://raw.githubusercontent.com/cvlab-stonybrook/ExRAC/HEAD/Data/Readme.MD) is a Google Drive file. A HEAD request returned HTTP 303, a redirect to the download host. The archive was not downloaded.
- The arXiv HTML is marked CC BY 4.0 ([search result](https://arxiv.org/html/2312.17330v1)). That is the paper's licence, not the data's.

**CaRaCount ([IEEE TPAMI 2025, DOI 10.1109/TPAMI.2025.3548131](https://doi.org/10.1109/tpami.2025.3548131); [PubMed 40042960](https://pubmed.ncbi.nlm.nih.gov/40042960/))**
- Few-shot class-agnostic counting from "a short exemplar sequence".
- New smartwatch dataset: 10 subjects, 50 activities. Also evaluated on CrossFit, RecoFit and MM-Fit.
- Abstract-level only, from a search summary. No download link was found ([Stony Brook page](https://researchconnect.stonybrook.edu/en/publications/class-agnostic-repetitive-action-counting-using-wearable-devices/)).

**Counting in continuous strength workouts ("Heavymatic", [arXiv 2612.11464, 7 Dec 2026](https://arxiv.org/abs/2612.11464), abstract page)**
- 7 cohorts from 6 datasets: MM-Fit, RecoFit (2 participant-disjoint splits), BigThree100, Soro CrossFit, uLift, and VU Amsterdam Barbell. 4,560 sets from 215 participants.
- Counting is class-agnostic. No exemplar conditioning is stated.
- Complete-session pass rates were low: 8/37 for Heavymatic vs 7/37 for a BiGRU-TCN segmenter on 6-axis sessions; 0/158 on accelerometer-only sessions.
- The author concludes that "full-session boundary and pause fidelity, not isolated counting" is "the primary unsolved frontier".

**RecGym ([UCI 1128](https://archive.ics.uci.edu/dataset/1128))**
- CC BY 4.0. 10 volunteers × 5 sessions of about 1 h each (50 sessions).
- 11 workouts plus Null ("hangs around between different workouts").
- IMU plus body capacitance at wrist, pocket and calf; 20 Hz. 453 MB CSV.
- The UCI page states neither repetition labels nor a recommended split.
- Search summary of the [companion paper arXiv 2503.06311](https://arxiv.org/pdf/2503.06311), not fetched: counting accuracy 0.800 (capacitance), 0.756 (IMU), 0.780 (fused).

**MM-Fit ([project page](https://mmfit.github.io/))**
- Over 800 min of data from 5 devices.
- Earbud IMU at 90 Hz; two smartwatches at 100 Hz; phones at up to 500 Hz.
- 10 exercises.
- The page states no licence, subject count, split or annotation format. Data: [zip on S3](https://s3.eu-west-2.amazonaws.com/vradu.uk/mm-fit.zip); RGB-D on [Zenodo 7672767](https://zenodo.org/records/7672767).

**Nishino et al., WeakCounterF ([Frontiers in Computer Science 2022](https://www.frontiersin.org/articles/10.3389/fcomp.2022.925108))**
- Few-shot weakly supervised counting; data from 9 participants (search summary).
- I did not find a public data release.

**[arXiv 2410.00407](https://arxiv.org/abs/2410.00407), abstract**
- Counting peaks with a Siamese network over 28 exercises.
- 86.8 % probability of counting ≥ 10 repetitions correctly within a set.
- The abstract names no dataset and states no public release.

### Inferences
**DWC**
- Natural matched examples for C2 do not exist. Each recording carries one target and one count.
- Pairing exemplar B with recording A's body has a known label only when A and B are the same action. Recording A's other activities are unannotated, so count(B in A) is unknown, not zero.
- A cross-action swap therefore needs either per-repetition annotations, which do not exist, or a synthetic body.

**Position shortcut**
- The exemplar is always the first three repetitions. "Whatever happens first" is a position pointer to the cue.
- A position-aware model (the P control) can find the cue by position. Only the content match must be learned.

**Strongest shortcut for DWC**
- Exemplar similarity (correlation or DTW) plus order-free density summation. ExRAC itself is essentially this.
- For phase-1 entries, class-agnostic dominant-period counting also works. RepNet reached a test MAE of 10.82 with no exemplar.
- Pretraining confounds the published "exemplar-based vs class-agnostic" contrast: ExRAC without pretraining scores 10.05 on validation vs RepNet's 11.95.

**Structural mismatch with pathway A**
- Assuming the per-step decay is (1 − 1/τ) (consistent with the project log's "τ = 16 reaches 50.83 % in 11 steps"), the branch half-lives are 2.41 / 5.19 / 10.74 / 21.83 token steps.
- With 1-s tokens that is 2.4-21.8 s, against a mean cue-to-end distance of about 69 s and up to 280 s.
- The cue must reach late queries through the key/value path, not through the membrane state. A C-c claim on DWC would rest on attention retrieval, which the U / L controls also have.

**Derived tasks that would give exact labels** (not built or run):
- Concatenate same-subject recordings [cue_A, body_A, cue_B, body_B]. The target is "count of the most recently cued action within the current segment". This adds variable cue timing and mid-stream cue switches.
- MM-Fit or RecGym sessions with several exercise types, if per-set labels and repetition counts exist (unverified): exemplar X + the whole session → count of X. Swapping in exemplar Y leaves the session fixed and gives an exact new label. This would be a stronger C2 design than DWC.

### Gaps
- DWC data licence: no statement in the repository, README or paper. The authors would need to be asked.
- DWC archive size: unknown, not downloaded.
- How many phase-2 (10-20 %) recordings fall in the `action_plus` test split: not determinable without the split JSON.
- MM-Fit: licence, subject count, split and annotation format unverified.
- RecGym: repetition labels and multi-workout session structure unverified.
- CaRaCount: dataset availability and licence not found.
- RecoFit, BigThree100, uLift and the Soro CrossFit data: not individually checked.

---

## KQ2. Action segmentation and long-context activity (Opportunity, Hang-Time, WEAR, OpenPack, composite and daily activity)

### Takeaway
There is real but confounded evidence that whole-timeline models beat 1-s window classifiers under subject-independent (LOSO) splits. The confound is that a temporal action localisation (TAL) objective also enforces segment coherence.

| Dataset | TAL F1 vs window-model F1 | Reading |
|---|---|---|
| Opportunity | 51.93 vs 34.41 | large gain |
| SBHAR | 84.43 vs 62.31 | large gain |
| Hang-Time | 51.23 vs 35.25 | large gain |
| WEAR | 72.43 vs 75.78 | gain only in mAP |
| RWHAR | 61.24 vs 77.56 | worse |

No order-shuffle retraining or matched-history ablation was found for any of these datasets.
- OpenPack is the only dataset whose authors say outright that operations "look similar in movement", so long-term context is needed. It has LOSO protocols and a CC BY-NC-SA 4.0 licence.
- Hang-Time shows context-dependent label meaning (game vs drill) and a large train-on-drills, test-on-games drop.

### Cited Findings
**Bock et al., "Temporal Action Localization for Inertial-based HAR" ([arXiv 2311.15831v2](https://arxiv.org/html/2311.15831v2))**

Setup (Sec. 3, Sec. 4.2, Table 1):
- 6 datasets: Opportunity (4 subjects, 113 axes, 30 Hz), SBHAR (30, 3, 50 Hz), Wetlab (22, 3, 50 Hz), WEAR (18, 12, 50 Hz), Hang-Time (24, 3, 50 Hz), RWHAR (15).
- LOSO; 3 seeds.
- Inputs are 1-s windows with 50 % overlap. TAL models see a whole participant timeline as a sequence of window embeddings.

Table 2 (F1 / mAP):

| Dataset | DeepConvLSTM | TinyHAR | ActionFormer | TriDet |
|---|---|---|---|---|
| Opportunity | 34.41 / 13.97 | 47.09 / 19.78 | 51.93 / 51.24 | 48.79 / 49.70 |
| SBHAR | 62.31 / 49.60 | — | 84.43 / 95.46 | — |
| Wetlab | 37.87 / 11.88 | — | 40.71 / 33.53 | 42.85 / 34.05 |
| WEAR | 75.78 / 61.03 | 80.56 / 63.33 | 72.43 / 73.80 | — |
| Hang-Time | 35.25 / 5.44 | — | 51.23 / 29.26 | — |
| RWHAR | 77.56 / 0.11 | — | 61.24 / 65.40 | — |

- Table 3 (Sec. 5.2): performance falls when the timeline is cut into 1/5/30/60-s chunks, and TriDet fails on chunked input.
- The paper credits whole-timeline models with more coherent segments, better NULL separation and better transitional activities. It reports no shuffle ablation.

**Hang-Time HAR ([PMC article](https://pmc.ncbi.nlm.nih.gov/articles/PMC10346876/); [Zenodo 7920485](https://zenodo.org/record/7920485))**
- Licence and size: CC BY 4.0, 100.8 MB.
- Participants (Sec. 4.1, Table 6): 24 players, 13 from Germany (FIBA rules) and 11 from the USA (NBA rules). Bangle.js wrist accelerometer, about 50 Hz, ±8 g.
- Sessions: warm-up, drill and game.
- Labels (Sec. 4.3, Table 7): four layers — coarse, basketball, locomotion and in/out.
- Protocols (Sec. 5.2):
  - LOSO on drills and warm-ups.
  - Session-independent: train on drills and warm-ups, test on games. Performance drops by about 24 % (DeepConvLSTM) and 19 % (Attend-and-Discriminate).
  - Window size 0.5 / 1 / 2 s made little difference (macro-F1 std 0.4-1.2 %).
- The paper notes that "standing" in games differs from "standing" in drills because players move defensively (Sec. 5.2).

**WEAR ([arXiv 2304.05088](https://arxiv.org/abs/2304.05088), abstract page)**
- 22 participants, 18 workout activities, 11 outdoor locations. Inertial plus egocentric video.
- CC BY-NC-SA 4.0. Accepted at IMWUT.
- Channel-enhanced ActionFormer on WEAR ([arXiv 2505.20739, Table 1](https://arxiv.org/html/2505.20739v1)):
  - Average mAP 57.26 → 73.27 at clip length 0.5.
  - Its "1D-ActionFormer" baseline (57.26) differs from Bock's ActionFormer mAP of 73.80, so the protocols differ.
  - Channel weights are pooled over the whole time axis.

**OpenPack ([arXiv 2212.11152v2](https://arxiv.org/html/2212.11152v2); [Zenodo 11059235](https://zenodo.org/records/11059235))**

Data (Sec. III):
- 16 subjects, 104 sessions, 53.8 h.
- 20 order sheets (packing "periods") per session, following a standard work instruction. Period length about 96.4 s on average, 70.1 s for the fastest worker.
- Four IMUs on the wrists and upper arms (acc / gyro / quaternion at 30 Hz), plus E4 wristbands, depth cameras and IoT logs.
- Labels: 10 operation classes (20,161 instances) and 32 action classes.
- Scenarios 1-4 range from strict procedure to altered procedure, irregular actions and rushed work.

Benchmark (Sec. V):
- Left-wrist acceleration at 1-Hz resolution. LOSO ("data-rich") and data-scarce protocols. Five seeds.
- Best Scenario-1 F1 0.83 with LOS-Net(-R), which has a long-term-context module. Data-scarce: 0.67.
- Text: long-term context is needed "because operations look similar in movement". No quantitative context-length ablation.

Release (Zenodo 11059235): CC BY-NC-SA 4.0, v1.1.0 (24 Apr 2024). IMU zip 524.1 MB; 8.7 GB in total.

**SIGHT, test-time adaptation for wearable HAR ([arXiv 2605.04617, App. A2.4, Table A4](https://arxiv.org/html/2605.04617v1))**
- Macro-F1 for chronological / block-permuted / fully shuffled test streams:

| Dataset | Chronological | Block-permuted | Fully shuffled | Source-only |
|---|---|---|---|---|
| CAPTURE-24 | 48.77 | 47.39 | 44.86 | 41.42 |
| HARTH | 76.73 | 76.18 | 75.12 | 66.93 |

- This is an order effect on a test-time adaptation rule, not on a trained sequence model.

**SHL transportation-mode challenge**
- Training frames are consecutive, but validation and test frames are "randomly permuted" 5-s frames, so the standard protocol removes history by design ([2019 summary](https://webspace.eecs.qmul.ac.uk/lin.wang/paper/WangGjoreskiCiliberto_2019.pdf); [2020 summary](https://webspace.eecs.qmul.ac.uk/lin.wang/paper/WangGjoreskiCiliberto_2020.pdf); search summary, not fetched).
- The licence is an attachment on [IEEE DataPort](https://ieee-dataport.org/node/1073) that I could not read.

**50 Salads ([dataset page](https://cvip.computing.dundee.ac.uk/?p=968); search summary)**
- CC BY-NC-SA 4.0. 25 people × 2 salads; over 4 h.
- 3-axis accelerometers at 50 Hz on kitchen utensils.
- Many segmentation papers use only the video, e.g. [TCN, arXiv 1608.08242](https://arxiv.org/pdf/1608.08242).

**Composite-activity datasets (search summary only)**
- CogAge: 61 atomic and 7 composite activities; the split needs checking ([PMC7349219](https://pmc.ncbi.nlm.nih.gov/articles/PMC7349219)).
- A cooking dataset with macro and micro activities ([arXiv 2006.10681](https://arxiv.org/abs/2006.10681)).
- HARMES (2026): over 80 h of household activities with a cross-subject benchmark ([arXiv 2605.02596](https://arxiv.org/pdf/2605.02596)).

### Inferences
- **C-a evidence in this group is "whole timeline beats a 1-s window" (A1).** It is not evidence of order or path dependence (A2).
  - A TAL model's gain can come from segment smoothing and boundary regression, which a position-aware Transformer or a GRU would also get.
  - Each dataset needs its own Stage-1 controls: block-shuffle retraining, a local-suffix model and HMM-style label smoothing.
- **OpenPack is the cleanest C-a case.**
  - Same motion, different operation, depending on how far the packing period has progressed.
  - Strongest shortcut: progress within the period, i.e. a position code reset at each period boundary. Period boundaries come from scanner / IoT logs, so they must not be fed in. A position-aware control must be matched on period-relative position.
  - Scenarios 2-4 (altered procedures) give natural counterexamples to a fixed-order shortcut.
- **Hang-Time's context dependence is session level (game vs drill).** A coarse slow variable that the longest branch (about 22 s with 1-s tokens) or the attention window can carry. It is closer to C-a / C-b than to C-c.
- **WEAR and RWHAR are not good history tests.** The whole-timeline model did not improve F1 on either.
- **SHL's official protocol shuffles the test set, so it cannot test history.** A continuous re-split of the full data would be a derived task with no published baseline.

### Gaps
- OpenPack: per-model macro-F1 table (shown only in figures), OpenPack Challenge 2022 results and the exact LOSO fold list: not extracted.
- WEAR: official split definition and v4 changes: not read.
- 50 Salads accelerometer-only baselines and protocol: not found.
- Opportunity++, Skoda, CMU-MMAC, PAMAP2, ExtraSensory, Ego4D / Ego-Exo4D IMU and Nymeria: not screened from primary sources in this pass.
- SHL licence, participant count and access to the complete (not preview) dataset: unverified.
- HARMES: not screened beyond the search summary.

---

## KQ3. Context-dependent channel relevance, in-context sensor tasks, and audio tasks where an earlier cue changes what must be detected

### Takeaway
I found no public wearable benchmark that defines or tests activity- or mode-dependent channel relevance. The closest work, channel-enhanced ActionFormer, pools channel weights over time. No in-context-learning benchmark on raw wearable signals turned up either.

The strongest finds are in audio:

| Task | Cue mechanism | C-c status |
|---|---|---|
| DCASE few-shot bioacoustic event detection (2021-2024) | The first 5 annotated events in each long recording define the target class; other calls are present. Training files carry multi-class annotations, so the same recording can be cued with different classes against exact labels. | Real benchmark, natural swaps |
| Personal VAD | An enrollment embedding decides which speech frames are "target". The data are derived by concatenating LibriSpeech / MLS utterances, so swapping the enrollment speaker over a fixed mixture gives exact labels. | Cleanest diagnostic; no standard public benchmark |
| Arrival-order speaker diarization (Sortformer) | Labels are ordered by first speaking time, so identical speech gets different labels depending on who spoke earlier. | C-a / C-c by labelling rule; very costly |

Query-by-example keyword spotting (LibriPhrase, few-shot MSWC) conditions on a cue, but uses isolated pairs or 1-s clips rather than long streams.

### Cited Findings
**DCASE 2024 Task 5 ([task page](https://dcase.community/challenge2024/task-few-shot-bioacoustic-event-detection))**

Protocol:
- 5-shot. On validation files only the first five POS annotations may be used. The metric ignores everything before the end of the fifth POS event.
- Each evaluation recording has one class of interest, though "other calls and background noise may be present".
- "Each audio file should be treated separately"; no prototypes may be saved between files.

Data:
- Training: 174 recordings, 21 h, 47 classes, 14,229 events, with multi-class POS / NEG / UNK annotations.
- Validation: 43 recordings, 49 h 57 min, 7 classes, 3,504 events.
- Evaluation: 66 files in 8 subsets.
- Sampling rates 6-96 kHz.

Metric and results:
- Event-based macro F-measure using IoU and bipartite matching.
- Baseline prototypical network: F 52.14 % (the page does not name the set).
- 2024 evaluation leaderboard: prototypical baseline 41.6, template matching 14.9, best system 64.1.

Downloads:
- [development set, Zenodo 10829604](https://doi.org/10.5281/zenodo.10829604), 4.8 GB. CC BY 4.0 per search summary.
- [evaluation set, Zenodo 7879692](https://doi.org/10.5281/zenodo.7879692), 3.2 GB. Licence not checked.
- [baseline code](https://github.com/c4dm/dcase-few-shot-bioacoustic/tree/main/baselines/dcase2024_task5).
- [metric code](https://github.com/c4dm/dcase-few-shot-bioacoustic/tree/main/evaluation_metrics).
- The 2021 evaluation set is CC BY 4.0 ([Zenodo 5413149](https://zenodo.org/record/5413149), search summary).

**Nolasco et al. 2023, "Learning to detect an animal sound from five examples" ([arXiv 2305.13210](https://arxiv.org/pdf/2305.13210); Ecological Informatics 77:102258)**

Design (Sec. 2.1, p. 7):
- The system "is prompted with the first five occurrences" of the target.
- The first events are used deliberately, at the risk that they are unrepresentative "if the acoustic environment or animal behaviours exhibit non stationary characteristics".

Annotations (Sec. 2.2, pp. 7-8):
- Training set: "multi-class temporal annotations ... one per class".
- Validation set: single-class annotations.

Table 1 (p. 8), 2022 data:

| Dataset | Files | Duration | Labels | Mean event length |
|---|---|---|---|---|
| BV | 5 | 10 h | 11 | 0.15 s |
| HT | 5 | 5 h | 5 | 1.42 s |
| MT | 2 | 70 min | 4 | 0.15 s |
| WMW | 161 | 5 h | 26 | — |
| HB (validation) | 10 | 2.4 h | 1 | 11.67 s |

- Event density ranges from 0.003 to 0.67. Mean event lengths range from 0.06 s (QU) to 11.67 s (HB).

Metric (Sec. 2.5, p. 21): IoU ≥ 30 %; harmonic mean over datasets.

Table 2 (p. 22), 2022 results (evaluation / validation F):

| System | Evaluation | Validation |
|---|---|---|
| Best (Du NERCSLIP) | 60.22 | 74.4 |
| Template-matching baseline | 12.35 | 3.37 |
| ProtoNet baseline | 5.3 | 28.45 |

- Non-stationarity is described as "a prototype gradually drifting rather than remaining fixed" (p. 29).

**Personal VAD ([arXiv 1908.04284v7](https://arxiv.org/pdf/1908.04284))**
- Frame classes: non-speech, target-speaker speech (tss), non-target speech (ntss).
- Data (Sec. 3.1, p. 4): "no public dataset in the community really satisfies both requirements" (natural speaker turns plus enrollment utterances). The authors concatenate n ~ U(1, 3) LibriSpeech utterances, pick one speaker as the target and get frame labels by forced alignment. 300,000 training and 5,000 test concatenations.
- Features: 40-d log-mel, 25-ms windows, 10-ms step. Model: 2-layer LSTM with 64 units.

Table 1 (p. 5), tss AP without / with noise augmentation (MTR):

| Variant | tss AP | Parameters |
|---|---|---|
| Score combination (baseline) | 0.886 / 0.777 | 4.88 M speaker model + 0.06 M |
| Embedding conditioning (ET, cross-entropy) | 0.932 / 0.878 | 0.13 M |
| Score + embedding conditioning (SET) | 0.970 / 0.938 | 4.88 M + 0.13 M |

Open-source reproduction (v7 appendix, Tables 3-4, pp. 8-9):
- Built on Multilingual LibriSpeech: speaker-disjoint 98 / 9 / 35 speakers; 140 concatenated test mixtures.
- tss AP: score combination 0.9435; ET 0.9362 (cross-entropy) and 0.9432 (weighted pairwise loss).
- Models are on Hugging Face (`wq2012`).

**Target-speech benchmark TS-SUPERB ([arXiv 2505.06660](https://arxiv.org/abs/2505.06660), abstract)**
- 4 target-speaker tasks conditioned on an enrollment embedding.
- Datasets not stated on the abstract page.

**Query-by-example keyword spotting**
- LibriPhrase: built from LibriSpeech; Easy and Hard evaluation splits; matches enrolled audio or text against short query utterances ([arXiv 2206.15400](https://arxiv.org/abs/2206.15400), search summary).
- A 2026 paper reports that LibriPhrase pairs mostly share their first 0-4 phonemes, and proposes the POB benchmarks ([arXiv 2602.08930](https://arxiv.org/html/2602.08930v1), search summary).
- Few-shot keyword spotting on MSWC: 5-shot streaming accuracy 85.2 % with a 1.2 % false-acceptance rate across 440 keywords in 22 languages (v1 abstract; numbers differ between versions) ([arXiv 2104.01454](https://arxiv.org/abs/2104.01454), search summary).

**Arrival-order diarization (search summaries, not fetched)**
- Sortformer's Sort Loss compares "the arrival-time-sorted version of speaker activity outputs" ([arXiv 2409.06656v3](https://arxiv.org/html/2409.06656v3)).
- Streaming Sortformer keeps an "Arrival-Order Speaker Cache" ([arXiv 2507.18446](https://arxiv.org/pdf/2507.18446)).
- LS-EEND reports an online DER of 20.76 % on AMI and an average AMI recording length of 33 min ([arXiv 2410.06670](https://arxiv.org/pdf/2410.06670)).

**Channel relevance and in-context learning**
- Channel-enhanced ActionFormer uses squeeze-and-excitation channel weights pooled over the sequence. It does not test whether relevance varies with activity ([arXiv 2505.20739](https://arxiv.org/html/2505.20739v1)).
- The in-context search surfaced only parameter-efficient adaptation or foundation-model work, not an in-context benchmark:
  - [DeepSenseMoE, AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/36990/40952): few-shot HAR with < 1 % extra trainable parameters.
  - [NormWear](https://arxiv.org/html/2412.09758v2).
  - [PRIMUS](https://arxiv.org/html/2411.15127v2).
- Wrist gesture customisation from 1 / 3 / 5 examples reached 55.3 / 83.1 / 87.2 % accuracy at 0.6 false positives per hour. The model was pretrained on data from over 500 users; I found no public dataset ([arXiv 2203.15239](https://arxiv.org/pdf/2203.15239v2.pdf), search summary).

### Inferences
**DCASE few-shot bioacoustic detection is the most defensible real-signal C-c benchmark found.**
- The target is defined only by the cue (task rule, E3).
- Distractors are present.
- The training files' multi-class annotations allow a fixed recording to be re-cued with a different class against exact labels (C2, E2).

Its caveats:
- The cue is always at the start (position shortcut).
- The strongest baselines are order-free prototype similarity.
- The leaderboard is highly variable: ProtoNet scored 5.3 on evaluation vs 28.45 on validation (2022).

**Personal VAD is the cleanest C-c intervention, but its shortcut is very strong.**
- The swap is exact by construction: same mixture, any of its n speakers as the enrolled target.
- Per-frame cosine similarity to the enrollment embedding already gives tss AP 0.94 in the open-source reproduction.
- Explicit embedding concatenation (ET, 0.13 M parameters) is a memoryless conditioning route equivalent to late fusion (the L control).
- So the AA V3 failure sentence is the likely outcome unless the membrane query beats ET at matched cost.

**Arrival-order diarization gives C-a / C-c by labelling rule.**
- Identical speech gets label k depending on how many distinct speakers spoke before.
- An order-free equivalent exists: cluster speaker embeddings, then sort the clusters by first appearance. The order dependence lies in the labelling convention, not in the acoustics.
- Recordings average 33 min, and state-of-the-art systems use large pretrained encoders. Cost puts it outside the shared-server bound under AA's exclusion rule unless a small simulated-conversation protocol is used.

**Query-by-example keyword spotting cannot test token-wise history.** Cue and query are separate short clips; the task is a pair-matching problem.

### Gaps
- Licence of the DCASE 2023/2024 evaluation sets, and the full per-file class lists of the training files (needed to count natural re-cue pairs): not verified.
- No public Personal VAD corpus with natural conversations plus enrollment found; the authors state none exists.
- TS-SUPERB datasets: not read.
- AMI licence and official splits: not verified.
- Spoken-term detection (QUESST, MediaEval) and target-speaker extraction corpora: not screened. The WSJ0-2mix licence is presumed to be LDC-restricted, unverified.
- No benchmark with activity- or mode-dependent sensor relevance found.

---

## KQ4. Can C-c be tested with fixed current observations and a swapped cue? Shortcuts, units, splits, token mapping, cost

### Takeaway
Natural or exactly derivable cue swaps exist only for:
1. DCASE training files (multi-class annotations: re-cue the same recording).
2. Personal VAD mixtures (re-enrol a different speaker of the same mixture).
3. Possibly MM-Fit / RecGym sessions (re-cue another exercise of the same session, if per-set labels exist; unverified).

DWC allows same-action swaps only. In all of them the cue sits at a fixed early position and the strongest shortcut is exemplar similarity plus order-free aggregation or thresholding.

Because the pathway-A half-lives span only about 2.4-22 token steps, a fair C-c test needs a "cue + probe window" format. In it, either the cue lies within about 10-20 tokens of the probe, or the cue reaches the probe through attention, which the U / L controls share.

### Cited Findings
- Half-life arithmetic assumes a per-step decay of (1 − 1/τ); the project log states that τ = 16 reaches 50.83 % of steady state in 11 steps, which this matches. Half-lives: τ = 4 → 2.41 steps, 8 → 5.19, 16 → 10.74, 32 → 21.83.
- DWC unit and timing facts: 100 Hz, 28,000-sample padding, cue = first three repetitions, mean 68.9 s ([paper, pp. 3-6](https://arxiv.org/pdf/2312.17330); [vanilla.yaml](https://raw.githubusercontent.com/cvlab-stonybrook/ExRAC/HEAD/Config/vanilla.yaml)).
- DCASE event lengths and file durations: [Nolasco Table 1, p. 8](https://arxiv.org/pdf/2305.13210). Use of only the first five POS events: [DCASE 2024 task page](https://dcase.community/challenge2024/task-few-shot-bioacoustic-event-detection).
- Personal VAD frame rate, mixture construction and model size: [arXiv 1908.04284v7, Secs. 3.1-3.3](https://arxiv.org/pdf/1908.04284).
- OpenPack period length and 1-Hz benchmark resolution: [arXiv 2212.11152v2, Secs. III and V](https://arxiv.org/html/2212.11152v2).
- Hang-Time session lengths: Germany 2 games of about 10 min; USA 1 game of about 22 min ([PMC, Sec. 4.3](https://pmc.ncbi.nlm.nih.gov/articles/PMC10346876/)).

### Inferences
| Candidate | Fixed-probe cue swap with exact labels? | Strongest shortcut | Independent unit / split | Token proposal (Δ) | Half-lives in physical units | Head / input change |
|---|---|---|---|---|---|---|
| DCASE few-shot bioacoustic detection | Yes, on training files (re-cue with another class); not on validation / evaluation files (single class) | Prototype or template similarity + threshold (order-free) | Recording / source dataset; official dev/eval split by source | Log-mel frames; token 0.1 s; probe window 30-60 s = 300-600 tokens, with the 5 shots placed before every probe window (allowed) | 0.24 / 0.52 / 1.07 / 2.18 s | Per-token binary detection head + event post-processing; cue-prefix input |
| Personal VAD (derived) | Yes, exactly (any speaker of the mixture as target) | Frame-wise cosine to enrollment embedding; ET concatenation | Speaker; speaker-disjoint split (MLS reproduction 98 / 9 / 35) | 40-d log-mel; token 80-100 ms; enrollment (a few seconds) + 1-3 concatenated utterances (lengths unverified) | about 0.19-2.2 s | 3-class per-token head; enrollment prefix |
| DWC | Same-action only; cross-action labels unknown | Exemplar similarity + density sum; class-agnostic dominant period | Subject × action; official subject- and action-disjoint test | 1-s tokens (100 samples): about 69 mean, 280 max | 2.4 / 5.2 / 10.7 / 21.8 s; cue-to-end about 69-280 s | Scalar count head (or per-token density summed); 6-channel input |
| MM-Fit / RecGym (derived counting) | Possibly (re-cue another exercise in the same session), if per-set labels exist | As DWC | Subject (10 in RecGym; MM-Fit unverified) | 1-s tokens | as DWC | as DWC |
| Arrival-order diarization | Yes, by prepending or removing earlier speaker turns (labels shift exactly) | Clustering + sort by first appearance | Meeting / speaker | 80 ms tokens → about 25k tokens per 33-min AMI meeting; chunking + cache needed | 0.19-1.75 s | Multi-label per-token head |
| OpenPack (C-a) | No cue; natural contrasts from Scenarios 2-4 | Progress within the period; procedure prior | Subject; LOSO | 1-s tokens; period about 96 tokens | 2.4-21.8 s | 10-class per-token head; multichannel IMU |
| Hang-Time (C-a) | No | Session-type prior; segment smoothing | Subject; LOSO + drill→game | 1-s tokens; games 600-1,300 tokens | 2.4-21.8 s | Per-token multi-class head |

Non-overlapping history lags (lag bands to probe with the probe window fixed):

| Token length | Bands |
|---|---|
| Δ = 1 s | [0, 2.4), [2.4, 5.2), [5.2, 10.7), [10.7, 21.8), ≥ 21.8 s |
| Δ = 0.1 s | [0, 0.24), [0.24, 0.52), [0.52, 1.07), [1.07, 2.18), ≥ 2.18 s |

Runtime and memory:
- I have no basis for NSMT runtime on these tasks. Only scale facts are reported.
- ExRAC trained with batch size 1 on an RTX A5000 for 30 + 30 epochs ([paper, implementation details, p. 6](https://arxiv.org/pdf/2312.17330)).
- Archive sizes:

| Data | Size | Source |
|---|---|---|
| DCASE development set | 4.8 GB | [task page](https://dcase.community/challenge2024/task-few-shot-bioacoustic-event-detection) |
| DCASE evaluation set | 3.2 GB | same |
| OpenPack IMU zip | 524.1 MB | [Zenodo 11059235](https://zenodo.org/records/11059235) |
| Hang-Time | 100.8 MB | [Zenodo 7920485](https://zenodo.org/record/7920485) |
| RecGym CSV | 453 MB | [UCI 1128](https://archive.ics.uci.edu/dataset/1128) |

- Any per-run time estimate would need a 1-epoch smoke run, which was not performed.

General point:
- With the cue at a fixed prefix, a position-aware attention control (P) can always address the cue tokens by position.
- The C-c contrast that remains informative is "the membrane query carries what to look for" vs "explicit cue embedding fused late" (L, or Personal VAD's ET), with the same K/V.
- Variable cue timing would remove the position pointer. Mid-stream re-cueing, or concatenated cue / probe segments in DCASE training files, Personal VAD or DWC, would provide it.

### Gaps
- Whether MM-Fit / RecGym sessions contain several exercise types with per-set repetition labels (needed for exact cross-exercise swaps): unverified.
- Exact number of natural re-cue pairs in DCASE training files (classes per file): not counted.
- Personal VAD concatenated-utterance length distribution: not extracted.
- No published runtime of any spiking or Transformer model on these protocols at the proposed token counts.

---

## KQ5. Survey record: search log, screened candidates, AA templates, exclusions, unverified items

### Takeaway
The survey used 23 web-search queries and about 25 direct fetches of primary sources (arXiv PDF/HTML, the GitHub API and raw files, Zenodo, UCI, PMC, DCASE, project pages) on 2026-12-16. Google Scholar, Semantic Scholar, OpenAlex, ACM DL, IEEE Xplore, OpenReview and PMLR were not queried directly and are not reported as searched.

| Status | Count |
|---|---|
| Eligible | 3 |
| Pending | 7 |
| Diagnostic-only | 5 |
| Excluded | 11 |

Scores ≥ 50:

| Candidate | Score | Primary | Status |
|---|---|---|---|
| DCASE few-shot bioacoustic detection | 59 | C-c | Eligible (dev set) |
| Arrival-order diarization | 58 | C-a/C-c | Pending: cost, licence |
| Personal VAD | 51 | C-c | Diagnostic-only |
| OpenPack | 50 | C-a | Eligible |
| Hang-Time | 50 | C-a | Eligible |

- DWC scores 48 and stays Pending on its missing licence.
- None meets the AA thresholds for a "comprehensive main candidate" or a "C-c / C-a specialised candidate" (total ≥ 60).

### Cited Findings

#### (1) Search log (all on 2026-12-16)
The general web-search tool is US-only. "Returned" = links listed by the tool; "Screened" = links I read or assessed; "Dup" = duplicates or versions of the same item.

| # | DB / tool | Query or target | Filters | Returned | Screened | Dup | Access failures / notes |
|---|---|---|---|---|---|---|---|
| S1 | WebSearch (extended) | `DWC dataset exemplar wearable repetition counting smartwatch 2025` | none | 9 | 9 | 2 | — |
| S2 | WebSearch | `RecGym dataset IMU capacitive gym repetition counting UCI` | none | 10 | 6 | 5 | — |
| S3 | WebSearch | `Hang-Time HAR basketball dataset subject-independent long context ISWC` | none | 10 | 5 | 6 | no ISWC long-context paper found |
| S4 | WebSearch | `CaRaCount class-agnostic repetitive action counting wearable exemplar CaRa dataset` | none | 10 | 6 | 4 | — |
| S5 | WebSearch | `DCASE few-shot bioacoustic event detection task 5 dataset first five events development evaluation set license` | none | 10 | 8 | 3 | dev-2021 licence text truncated |
| S6 | WebSearch | `personal voice activity detection target speaker enrollment dataset benchmark frame-level` | none | 10 | 7 | 3 | — |
| S7 | WebSearch | `query-by-example keyword spotting benchmark dataset enrollment open-vocabulary LibriPhrase` | none | 10 | 6 | 4 | — |
| S8 | WebSearch | `temporal action localization inertial human activity recognition WEAR Hang-Time Opportunity ActionFormer IMWUT` | none | 10 | 6 | 5 | — |
| S9 | WebSearch | `OpenPack dataset packaging work operation recognition IMU procedure license` | none | 10 | 4 | 7 | — |
| S10 | WebSearch (extended) | `human activity recognition temporal order shuffled windows ablation long-range context sequence model wearable` | none | 9 | 9 | 2 | no trained-model shuffle ablation found |
| S11 | WebSearch | `in-context learning wearable sensor time series few-shot new activities IMU foundation model benchmark` | none | 10 | 8 | 3 | no in-context benchmark found |
| S12 | WebSearch | `few-shot weakly supervised repetition counting body-worn accelerometers Nishino Maekawa dataset` | none | 10 | 3 | 8 | full text not read |
| S13 | WebSearch | `SHL challenge transportation mode recognition test frames shuffled user-independent Sussex-Huawei Locomotion dataset license` | none | 10 | 6 | 3 | licence not found |
| S14 | WebSearch | `50 Salads dataset accelerometer kitchen utensils action segmentation license sensor-based` | none | 10 | 6 | 2 | — |
| S15 | WebSearch | `MM-Fit multimodal exercise dataset license subjects split repetition counting IMWUT 2020 download` | none | 10 | 6 | 2 | licence not found |
| S16 | WebSearch | `Nolasco "Learning to detect an animal sound from five examples" few-shot bioacoustic results prototypical template matching` | none | 10 | 3 | 7 | — |
| S17 | WebSearch | `Sussex-Huawei Locomotion dataset terms of use download complete dataset 2812 hours license shl-dataset.org` | none | 10 | 5 | 3 | licence attachment unreadable |
| S18 | WebSearch | `few-shot keyword spotting streaming continuous speech Multilingual Spoken Words Corpus 5-shot enrollment detection benchmark` | none | 10 | 5 | 5 | — |
| S19 | WebSearch | `CaRaCount github dataset smartwatch 10 subjects 50 activities few-shot counting download` | none | 10 | 4 | 6 | no data link |
| S20 | WebSearch | `complex composite activity recognition wearable long temporal context dataset subject-independent hierarchical atomic activities benchmark` | none | 10 | 7 | 2 | — |
| S21 | WebSearch | `online speaker diarization speaker labels order of first appearance continuous audio benchmark AMI license streaming EEND` | none | 10 | 6 | 3 | AMI licence not found |
| S22 | WebSearch | `one-shot user-defined gesture spotting wearable IMU continuous stream exemplar enrollment public dataset` | none | 10 | 6 | 3 | no public benchmark |
| S23 | WebSearch | `Sortformer arrival-time sort loss speaker diarization speakers ordered by arrival time` | none | 10 | 5 | 4 | — |

Direct fetches:

| # | Source | Result |
|---|---|---|
| F1 | GitHub ExRAC README | OK |
| F2 | arXiv PDF 2312.17330 | binary via WebFetch → extracted with `pdftotext` |
| F3 | GitHub REST API tree + raw `DWC.py`, `density_map.py`, `vanilla.yaml`, `Data/Readme.MD`, `id_category.csv` | OK (`gh` CLI not installed; used curl) |
| F4 | Google Drive data link, HEAD only | HTTP 303; not downloaded |
| F5 | arXiv abs 2612.11464 | OK |
| F6 | DCASE 2024 Task 5 page | OK |
| F7 | arXiv abs 2505.06660 | abstract lacked details |
| F8 | arXiv HTML 2311.15831v2 | OK; last 1,149 characters unread |
| F9 | arXiv HTML 2212.11152v2 | OK |
| F10 | PMC10346876 | redirect → OK; second half unread |
| F11 | arXiv abs 2304.05088 | OK, abstract-level only |
| F12 | Zenodo 11059235 | OK |
| F13 | arXiv HTML 2505.20739v1 | OK |
| F14 | mmfit.github.io | OK, sparse |
| F15 | arXiv PDF 2305.13210 | OK via curl + pdftotext |
| F16 | arXiv abs 2406.09443 | abstract lacked details |
| F17 | Zenodo 7920485 | OK |
| F18 | arXiv HTML 2605.04617v1 | OK, 2 passes |
| F19 | arXiv PDF 1908.04284v7 | OK via curl + pdftotext |
| F20 | UCI 1128 | OK |
| F21 | arXiv abs 2410.00407 | abstract only |

Not searched (no direct query issued): Google Scholar, Semantic Scholar, OpenAlex, ACM Digital Library, IEEE Xplore, OpenReview, PMLR / NeurIPS proceedings search, Zenodo search UI, Hugging Face Datasets search. Items from these sources appear only where the general search engine indexed them.

#### (2) Screened-candidate table
- A/B/C/D maxima are 30/20/20/30.
- Primary = primary contribution.
- Evidence = dominant evidence level of the scored items.

| # | Dataset / task | Status | Primary | A | B | C | D | Total | Evidence |
|---|---|---|---|---|---|---|---|---|---|
| 1 | DCASE few-shot bioacoustic event detection (2021-2024; 5-shot detection in long recordings) | Eligible (dev set; eval-set licence unverified) | C-c | 11 | 7 | 16 | 25 | **59** | C1 E3, C2 E2, A/B E1-E2, D E3 |
| 2 | Streaming diarization with arrival-order labels (AMI etc.; Sortformer-style) | Pending (cost, licence, splits) | C-a (+C-c) | 22 | 8 | 11 | 17 | **58** | A E3 (labelling rule), rest E1-E2 |
| 3 | Personal VAD (derived from LibriSpeech / MLS concatenation) | Diagnostic-only (no standard public corpus) | C-c | 12 | 3 | 18 | 18 | **51** | C E3 (generation rule), D E2 |
| 4 | OpenPack operation recognition (IMU) | Eligible | C-a | 15 | 6 | 6 | 23 | **50** | E2 |
| 5 | Hang-Time HAR (LOSO; drill→game) | Eligible | C-a | 14 | 5 | 6 | 25 | **50** | A1 E3 (confounded), rest E1-E2 |
| 6 | DWC / ExRAC exemplar-conditioned counting | Pending (no data licence) | C-c | 11 | 5 | 12 | 20 | 48 | C1 E3 (rule), C2 E1 |
| 7 | Opportunity (LOSO TAL; Task B) | Diagnostic-only (4 subjects) | C-a | 14 | 5 | 6 | 23 | 48 | A1 E3, rest E1 |
| 8 | Query-by-example keyword spotting, LibriPhrase | Diagnostic-only (pairs, no stream) | C-c | 9 | 2 | 15 | 21 | 47 | E2 |
| 9 | SBHAR / HAPT (transitions) | Diagnostic-only (scripted order) | C-a | 12 | 3 | 2 | 26 | 43 | A1 E3 |
| 10 | CAPTURE-24 (re-scored; covered in earlier reports) | Pending | C-a / C-b | 11 | 6 | 3 | 23 | 43 | E1-E2 |
| 11 | MSWC few-shot streaming keyword spotting | Excluded (< 50) | C-c | 8 | 2 | 12 | 20 | 42 | E1-E2 |
| 12 | 50 Salads utensil accelerometers | Pending (sensor protocol unverified) | C-a | 10 | 5 | 6 | 21 | 42 | E1 |
| 13 | WEAR (inertial TAL) | Excluded for this question (< 50); a valid HAR benchmark | C-a | 9 | 3 | 3 | 25 | 40 | E3 (no F1 gain) |
| 14 | MM-Fit (derived exemplar counting) | Pending (licence, labels) | C-c | 9 | 5 | 7 | 19 | 40 | E1 |
| 15 | SHL continuous re-split (derived) | Pending (licence, participants) | C-a | 11 | 5 | 5 | 16 | 37 | E1 |
| 16 | RecGym (derived exemplar counting) | Excluded (< 50) | C-c | 6 | 3 | 6 | 21 | 36 | E1 |
| 17 | Wetlab (protocol steps) | Pending (licence unverified) | C-a | 10 | 4 | 3 | 18 | 35 | E1-E3 |
| 18 | Google Speech Commands (re-scored) | Excluded | — | 3 | 2 | 1 | 26 | 32 | E2 |
| 19 | RWHAR | Excluded | — | 4 | 2 | 1 | 23 | 30 | E3 (TAL worse) |
| 20 | CaRaCount 10-subject smartwatch dataset | Pending (availability) | C-c | — | — | — | — | n/s | E0 |
| 21 | Nishino WeakCounterF data (9 participants) | Excluded (no public release found) | C-c | — | — | — | — | n/s | E0 |
| 22 | Wrist gesture customisation (Xu 2022; 500+ users) | Excluded (no public dataset found) | C-c | — | — | — | — | n/s | E0 |
| 23 | TS-SUPERB target-speech tasks | Pending (details unread) | C-c | — | — | — | — | n/s | E0 |
| 24 | CogAge / cooking macro-micro dataset | Excluded (small; split unverified) | C-a | — | — | — | — | n/s | E0-E1 |
| 25 | WISDM, UCI-HAR, HHAR (re-check of earlier lists) | Excluded (window-split leakage / short local windows per AA 4f) | — | — | — | — | — | n/s | — |
| 26 | Heavymatic cohorts (MM-Fit, RecoFit, BigThree100, CrossFit, uLift, VU Barbell) | Diagnostic evidence only (class-agnostic) | — | — | — | — | — | n/s | E2 |

Item-level scores for the top six (A1 A2 A3 | B1 B2 | C1 C2 | D1 D2 D3 D4 D5):

| Candidate | A | B | C | D |
|---|---|---|---|---|
| DCASE few-shot bioacoustic | 6 2 3 | 5 2 | 10 6 | 9 3 3 5 5 |
| Arrival-order diarization | 9 8 5 | 6 2 | 7 4 | 4 3 1 4 5 |
| Personal VAD | 8 1 3 | 2 1 | 11 7 | 4 3 3 4 4 |
| OpenPack | 6 6 3 | 4 2 | 4 2 | 7 4 4 4 4 |
| Hang-Time | 8 3 3 | 3 2 | 4 2 | 9 4 5 4 3 |
| DWC | 6 2 3 | 3 2 | 9 3 | 6 3 4 4 3 |

### Inferences

#### (3) AA per-candidate templates (Eligible or Pending ≥ 50; DWC included because it was a key question; Personal VAD included because it is the cleanest C-c diagnostic)

**T1. DCASE Few-shot Bioacoustic Event Detection (Task 5, 2021-2024)**

Identity and access:
- Dataset / version: 2024 development set (training + validation) and 2023 evaluation set v1.0. The earlier 2021-2022 sets have the same format.
- Primary task and target: detect onset and offset of every later event of the class defined by the first 5 POS events in each recording.
- Official URL: [DCASE 2024 Task 5](https://dcase.community/challenge2024/task-few-shot-bioacoustic-event-detection).
- Original benchmark paper: [Nolasco et al. 2023](https://arxiv.org/pdf/2305.13210).
- Baseline code: [c4dm/dcase-few-shot-bioacoustic](https://github.com/c4dm/dcase-few-shot-bioacoustic/tree/main/baselines/dcase2024_task5); metric in `evaluation_metrics`.
- Licence / access: development set on [Zenodo 10829604](https://doi.org/10.5281/zenodo.10829604) (4.8 GB; CC BY 4.0 per search summary). Evaluation set on [Zenodo 7879692](https://doi.org/10.5281/zenodo.7879692) (3.2 GB; licence unverified). 2021 evaluation set CC BY 4.0 ([Zenodo 5413149](https://zenodo.org/record/5413149)).

Data:
- Modality and sampling: audio at 6-96 kHz by subset (task page).
- Size: training 174 recordings / 21 h / 47 classes; validation 43 / 49 h 57 min / 7; evaluation 66 files in 8 subsets.
- Recording lengths: about 10 min to 2 h per file (Table 1 of [Nolasco, p. 8](https://arxiv.org/pdf/2305.13210), 2022 data).
- Standard split: official training / validation / evaluation by source dataset. Each file is treated independently.
- Independent statistical unit: recording, grouped by source dataset. Scores are a harmonic mean over datasets.

Published results:
- Event F (IoU ≥ 0.3), 2022 ([Table 2, p. 22](https://arxiv.org/pdf/2305.13210)):

| System | Evaluation | Validation |
|---|---|---|
| Best | 60.22 | 74.4 |
| Template matching | 12.35 | 3.37 |
| ProtoNet | 5.3 | 28.45 |

- 2024 evaluation leaderboard: prototypical baseline 41.6, template matching 14.9, best 64.1 (task page).

Hypotheses and evidence:
- C-a: drift of the target prototype over long recordings ("non-stationarity", [p. 29](https://arxiv.org/pdf/2305.13210)). A state that adapts its notion of the target as the recording proceeds could help. E2, untested.
- C-b: event lengths of 0.06-11.67 s and densities of 0.003-0.67 vary by orders of magnitude across subsets. Several decays might match several event scales. E1.
- C-c: the class of interest is defined only by the cue, and other calls are present (task rule, E3). Training files carry multi-class annotations, so one recording can be re-cued with another class (C2 natural, E2).
- Strongest shortcut: prototype or template similarity plus threshold and post-processing, which is order-free. Also the assumption that gaps between the first five shots are negative.
- Strongest competing model: top 2024 system (64.1 evaluation F); a transductive prototypical network.
- Context-length or shuffle ablation evidence: none found.

Proposed design:
- Tokens: log-mel at 10-ms hop (assumed, not prescribed), 0.1-s tokens (10 frames).
- Cue-prefixed probe windows: 5 shot segments + about 1 s of shot-gap negatives, then a 30-60-s probe (about 300-600 tokens).
- Half-lives: 0.24 / 0.52 / 1.07 / 2.18 s.
- Non-overlapping lag bands: [0, 0.24), [0.24, 0.52), [0.52, 1.07), [1.07, 2.18), ≥ 2.18 s.
- Input / head changes: mel front end into the patch encoder; per-token binary detection head; event post-processing; cue-prefix packing. The current classification wrapper is not sufficient.
- Runtime / memory: no basis; requires a 1-epoch smoke run. Validation audio alone is about 50 h.

Diagnostics and decision rules:
- Training-free: per-file event density and duration statistics; template matching; prototype cosine vs probe-window position; count of natural re-cue pairs in training files.
- Low-cost screening: ProtoNet; frame classifier with the cue embedding concatenated (L-type); GRU over the probe with a cue prefix; block-shuffle retraining of the probe; position-aware Transformer with the cue prefix.
- Primary falsification condition: in re-cued training files (same probe, different cue), the membrane-query model's detection F is not above the late-fused cue-embedding model's F at matched parameters and energy.
- Failure statement: "The membrane state directly conditioned attention queries, while alternative fusion mechanisms remained competitive under the tested conditions."

Assessment:
- Eligibility: Eligible for development-set experiments; the evaluation-set licence is unverified.
- Scores: A 11 / B 7 / C 16 / D 25; total 59 (auxiliary band; C-c is strongest in this domain).
- Unverified: licences of the 2023 / 2024 evaluation sets; the 52.14 % baseline's set; per-file class lists; exact feature settings of the baseline.

**T2. Streaming speaker diarization with arrival-order speaker labels (AMI-type meetings; Sortformer convention)**

Identity and access:
- Dataset / version: AMI meeting corpus (version unverified), possibly simulated LibriSpeech conversations.
- Task: per-frame multi-label speaker activity, with speaker indices ordered by first speaking time ([Sortformer](https://arxiv.org/html/2409.06656v3); [Streaming Sortformer](https://arxiv.org/pdf/2507.18446)).
- Official URL: unverified (AMI site not fetched).
- Benchmark papers: Sortformer, LS-EEND ([arXiv 2410.06670](https://arxiv.org/pdf/2410.06670)).
- Baseline code: NVIDIA NeMo Sortformer (docs per search summary).
- Licence / access: unverified.

Data:
- Modality: 16-kHz audio, presumed (unverified).
- Subjects / recordings: AMI meeting count unverified; mostly 4 active speakers ([benchmark summary](https://arxiv.org/html/2509.26177v1)).
- Length: AMI recordings average 33 min (LS-EEND, search summary).
- Split and unit: official AMI split unverified; the unit is the meeting.
- Published metric: LS-EEND online DER 20.76 % on AMI without oracle speech activity (search summary).

Hypotheses and evidence:
- C-a: identical speech receives a different label index depending on how many distinct speakers came earlier (labelling rule, E3). Order-free equivalent: clustering + sort by first appearance.
- C-b: turn-scale (seconds) vs meeting-scale (tens of minutes) speaker memory. E1-E2.
- C-c: the current segment must be matched against remembered speaker profiles. E2.
- Strongest shortcut: embedding clustering + first-appearance sort.
- Strongest competing model: Streaming Sortformer / LS-EEND.
- Shuffle / context ablations: none found.

Proposed design:
- 80-ms tokens; chunked windows with a speaker cache (about 25k tokens per meeting otherwise).
- Half-lives 0.19-1.75 s.
- Head change: multi-label per-token head with arrival-order targets.
- Runtime: beyond the shared-server envelope without a small simulated protocol (no measured basis).

Diagnostics and decision rules:
- Training-free: first-appearance statistics; DER of oracle-embedding clustering.
- Screening: clustering baseline; GRU; position-aware Transformer on short simulated conversations.
- Falsification: on short simulated conversations with prepended or removed earlier turns, the membrane-query model does not beat clustering + sort or the L-type fusion.
- Failure statement: the AA V1 sentence.

Assessment:
- Eligibility: Pending (cost, licence, splits).
- Scores: A 22 / B 8 / C 11 / D 17; total 58.
- Unverified: AMI licence, splits, sampling rate, number of meetings.

**T3. Personal VAD (target-speaker VAD), derived task — Diagnostic-only**

Identity and access:
- Dataset / version: LibriSpeech concatenations (original) or the Multilingual LibriSpeech reproduction (v7 appendix).
- Task: 3-class per-frame label (ns / tss / ntss) given an enrollment.
- URLs: [arXiv 1908.04284v7](https://arxiv.org/pdf/1908.04284); models on Hugging Face `wq2012`.
- Baseline code: the open-source `personal_vad` package described in the v7 appendix (p. 8).
- Licence: LibriSpeech / MLS licences not re-verified here. The paper page links CC BY-SA 4.0 for the comparison paper [arXiv 2406.09443](https://arxiv.org/abs/2406.09443).

Data:
- Features: 40-d log-mel, 10-ms step.
- Size: original 300k / 5k concatenations. MLS reproduction: speaker-disjoint 98 / 9 / 35 speakers; 140 test mixtures, 23,310 test frames.
- Unit: speaker.
- Published metrics: tss AP, original with MTR — score combination 0.777, ET 0.878, SET 0.938 ([Table 1, p. 5](https://arxiv.org/pdf/1908.04284)). MLS reproduction — score combination 0.9435, ET 0.9362 / 0.9432 ([Table 4, p. 9](https://arxiv.org/pdf/1908.04284)).

Hypotheses and evidence:
- C-a: weak (1-3 utterances).
- C-b: weak.
- C-c: exact by generation rule. The swap (same mixture, a different enrolled speaker) gives exact labels (E3).
- Strongest shortcut: frame-wise cosine to the enrollment embedding. The 0.13 M ET concatenation equals memoryless late conditioning.

Proposed design:
- Tokens: 80-100 ms; enrollment prefix + mixture.
- Half-lives about 0.2-2.2 s.
- Head: 3-class per-token.

Diagnostics and decision rules:
- Screening: score combination; ET; GRU with enrollment prefix; position-aware Transformer.
- Falsification: the membrane query does not beat ET at matched cost on enrollment-swapped mixtures.
- Failure statement: the AA V3 sentence.

Assessment:
- Status: Diagnostic-only.
- Scores: A 12 / B 3 / C 18 / D 18; total 51.
- Unverified: utterance-length distribution; licences; concatenation-artefact effects.

**T4. OpenPack (operation recognition)**

Identity and access:
- Version: v1.1.0 ([Zenodo 11059235](https://zenodo.org/records/11059235)).
- Task: 10 operation classes per time step (1-Hz benchmark resolution).
- URLs: [open-pack.github.io](https://open-pack.github.io); paper [arXiv 2212.11152v2](https://arxiv.org/html/2212.11152v2).
- Baseline code: not checked.
- Licence: CC BY-NC-SA 4.0. Access is public (8.7 GB in total; IMU zip 524.1 MB).

Data:
- Sensors: four IMUs at 30 Hz (wrists and upper arms), plus E4 (BVP 64 Hz, EDA 4 Hz, accelerometer 32 Hz).
- Size: 16 subjects, 104 sessions, 53.8 h. Each session has 20 periods; periods average 96.4 s.
- Split: LOSO (data-rich); within-subject data-scarce protocol; cross-user data-amount protocol.
- Unit: subject.
- Published metrics: LOS-Net(-R) Scenario-1 F1 0.83 (data-rich) and 0.67 (data-scarce); other values only in figures.

Hypotheses and evidence:
- C-a: same motion, different operation, depending on procedural stage. The authors' statement is the evidence (E2).
- C-b: operation (seconds) vs period (about 96 s) vs session. E1.
- C-c: the relevant wrist or channel may change with stage. E1.
- Strongest shortcut: progress within the period / position since the period start, which is learnable if period boundaries leak through IoT logs; plus the procedure prior.
- Strongest competing model: LOS-Net(-R).
- Context ablations: none quantitative.

Proposed design:
- 1-s tokens (30 samples × 4 IMUs × channels); windows of about 96-192 tokens.
- Half-lives 2.4 / 5.2 / 10.7 / 21.8 s.
- Lag bands: [0, 2.4), [2.4, 5.2), [5.2, 10.7), [10.7, 21.8), ≥ 21.8 s.
- Head and input: per-token 10-class head; multivariate input. The channel-independent wrapper must change.
- Runtime: no basis.

Diagnostics and decision rules:
- Training-free: operation-transition matrix; per-period position vs label mutual information; Scenario-1 vs Scenarios 2-4 transition entropy.
- Screening: local-only CNN; GRU; position-aware Transformer with period-relative position; block-shuffle retraining; HMM smoothing.
- Falsification: full-window state-carrying model ≤ period-relative-position Transformer + smoothing on Scenarios 2-4.
- Failure statement: the AA V1 sentence.

Assessment:
- Eligibility: Eligible.
- Scores: A 15 / B 6 / C 6 / D 23; total 50 (E2).
- Unverified: full per-model table; Challenge 2022 protocol and results; mismatch between 21 per-worker archives on Zenodo and the 16-subject count.

**T5. Hang-Time HAR**

Identity and access:
- Version 1.0 ([Zenodo 7920485](https://zenodo.org/record/7920485)): CC BY 4.0, 100.8 MB.
- Task: activity per time step in 4 label layers.
- Paper: [Sensors 2023, PMC10346876](https://pmc.ncbi.nlm.nih.gov/articles/PMC10346876/).
- Code: GitHub (per paper; not checked).
- Also used in the [Bock TAL benchmark](https://arxiv.org/html/2311.15831v2).

Data:
- Sensor: 3-axis wrist accelerometer, about 50 Hz.
- Participants: 24 (13 Germany, 11 USA).
- Recording time: Germany 110 min, USA 76 min (Table 5). Games: about 10 min (×2) in Germany, about 22 min in the USA.
- Splits: LOSO; session-independent (drill → game).
- Unit: player.

Published results:
- LOSO macro-F1 above 50 %; session-independent drop of about 24 % / 19 % (Sec. 5.2).
- Bock Table 2: ActionFormer F1 51.23 vs DeepConvLSTM 35.25.

Hypotheses and evidence:
- C-a: a timeline model gains about 16 F1, and chunking hurts ([Bock Table 3](https://arxiv.org/html/2311.15831v2)). E3, confounded by the TAL objective.
- C-b: rule set (FIBA / NBA) and session type are slow variables. E1.
- C-c: context-dependent meaning of "standing" in games (Sec. 5.2). E2.
- Strongest shortcut: segment smoothing; session-type prior.
- Strongest competing model: ActionFormer / TriDet.
- Order ablation: none.

Proposed design:
- 1-s tokens; games 600-1,300 tokens, chunked.
- Half-lives 2.4-21.8 s.
- Head: per-token multi-class.
- Runtime: no basis.

Diagnostics and decision rules:
- Training-free: label persistence; drill vs game class priors.
- Screening: shallow DeepConvLSTM; GRU; position-aware Transformer; block-shuffle retraining; HMM smoothing.
- Falsification: the state-carrying gain disappears against smoothing plus a position-aware Transformer.
- Failure statement: the AA V1 sentence.

Assessment:
- Eligibility: Eligible.
- Scores: A 14 / B 5 / C 6 / D 25; total 50.
- Unverified: exact F1 values in Figs. 11-12; the in-game F1 inconsistency (Sec. 5.2 says ≤ 20 %, Sec. 6 says about 25 %).

**T6. DWC / ExRAC (below 50; included for the key question)**

Identity and access:
- Version: DWC_v1.
- Task: total repetition count of the action shown by the first three repetitions, which are marked by speech.
- URLs: [GitHub ExRAC](https://github.com/cvlab-stonybrook/ExRAC); [paper](https://arxiv.org/pdf/2312.17330).
- Licence: none stated (repository has no LICENSE; GitHub API `license: null`). Data on Google Drive (HEAD 303; not downloaded).

Data:
- Modality: 6-axis smartwatch IMU at 100 Hz plus 16-kHz audio.
- Size: 37 subjects, 50 actions, 1,502 recordings; mean 68.9 s; 3-210 repetitions.
- Split: official subject- and action-disjoint test (12 subjects × 15 actions).
- Unit: subject × action.
- Published metrics: test MAE — ExRAC 7.47, RepNet 10.82, TransRAC 12.97, Mean 14.80 (Table 1, p. 6).

Hypotheses and evidence:
- C-a: none for order (the count is permutation-invariant). E1.
- C-b: repetition period vs recording length. E1.
- C-c: count only the cued action (rule, E3). But 1,356/1,502 recordings have a dominant target, and no cross-exemplar labels exist (C2, E1).
- Strongest shortcut: exemplar similarity + density sum; class-agnostic dominant period.
- Strongest competing model: ExRAC with synthetic pretraining.
- Ablations: 1→3 exemplars, val MAE 9.08 → 7.66; pretraining 10.05 → 7.66 (Tables 2-3).

Proposed design:
- 1-s tokens (100 samples); about 69 mean, 280 max.
- Half-lives 2.4-21.8 s vs a cue-to-end distance of about 69-280 s.
- Head: count regression plus exemplar or audio-localised cue input. Use annotated cue positions (`audio_index_dict.json`) to remove the speech module.
- Runtime: no basis; ExRAC used batch size 1 on an A5000.

Diagnostics and decision rules:
- Training-free: Mean / frequency baselines; exemplar-correlation counting.
- Screening: as audit Z's 25-fit plan (Z, lines 310-323).
- Falsification: the membrane-query model is not ≥ 5 % below the exemplar-similarity aggregation model.
- Failure statement: the AA V3 sentence.

Assessment:
- Eligibility: Pending (licence).
- Scores: A 11 / B 5 / C 12 / D 20; total 48.
- Unverified: licence; archive size; test-split composition; whether `audio_index_dict.json` covers all samples.

#### (4) Excluded candidates and reasons

| Candidate | Reason |
|---|---|
| WEAR (for this question) | Whole-timeline model did not improve F1 (72.43 vs DeepConvLSTM 75.78, [Bock Table 2](https://arxiv.org/html/2311.15831v2)); no cue structure. |
| RWHAR | Timeline model worse (61.24 vs 77.56 F1, same table). |
| MSWC few-shot streaming keyword spotting | 1-s clips; cue is separate from the stream; score 42. |
| RecGym (derived counting) | No repetition or cue labels confirmed on [UCI](https://archive.ics.uci.edu/dataset/1128); score 36. |
| Google Speech Commands | 1-s clips; covered by earlier reports; no cue-conditioned structure. |
| Nishino WeakCounterF data | No public release found. |
| Xu 2022 gesture customisation | No public dataset found ([arXiv 2203.15239](https://arxiv.org/pdf/2203.15239v2.pdf)). |
| CogAge / cooking macro-micro | Small subject counts; splits unverified (search summary). |
| WISDM, UCI-HAR, HHAR | AA 4f exclusions (leaky window splits / short local windows); nothing new found. |
| SHL official challenge protocol | Test frames are randomly permuted by design, so it cannot test history ([2019](https://webspace.eecs.qmul.ac.uk/lin.wang/paper/WangGjoreskiCiliberto_2019.pdf) / [2020](https://webspace.eecs.qmul.ac.uk/lin.wang/paper/WangGjoreskiCiliberto_2020.pdf) summaries). A continuous re-split stays Pending. |
| Spike / event audio (SHD, SSC) | Fixed exclusion (pre-converted spikes, per AA 4f). |

### Gaps

#### (5) Unverified items
- DWC: data licence (none found); archive size; composition of the `action_plus` test split, including how many phase-2 recordings it holds; coverage of `audio_index_dict.json`.
- CaRaCount: dataset name, availability and licence.
- MM-Fit: licence, subject count, split, per-set labels and repetition annotation format.
- RecGym: repetition labels; workout sequencing per session. The counting accuracies 0.800 / 0.756 / 0.780 come from a search summary only.
- DCASE: licences of the 2023 / 2024 evaluation sets; the set behind the 52.14 % baseline; per-file class lists in training data; 2023 / 2024 evaluation-set durations.
- Personal VAD: LibriSpeech / MLS licence (not re-fetched); concatenated-utterance lengths.
- Diarization: AMI licence, official splits, sampling rate, meeting count. The LS-EEND numbers come from a search summary.
- OpenPack: per-model F1 table; Challenge 2022 results; meaning of the 21 per-worker archives vs 16 subjects.
- Hang-Time: exact F1 values (figures only); the Sec. 5.2 vs Sec. 6 in-game F1 discrepancy.
- WEAR: official split; v4 changes. The CE-ActionFormer vs Bock baseline mAP mismatch (57.26 vs 73.80) is unexplained.
- SHL: licence; participant count; complete vs preview data access.
- 50 Salads: accelerometer-only protocol and baselines.
- LibriPhrase prefix-bias numbers (87.6 → 96.8 %) and MSWC few-shot numbers: search summaries only.
- Not screened from primary sources: Opportunity++, Skoda, CMU-MMAC, PAMAP2, ExtraSensory, Ego4D / Ego-Exo4D IMU, Nymeria, HARMES, RecoFit, BigThree100, uLift, Soro CrossFit, QUESST, target-speaker extraction corpora.
- Databases not queried directly: Google Scholar, Semantic Scholar, OpenAlex, ACM DL, IEEE Xplore, OpenReview, PMLR / NeurIPS search, Zenodo search, Hugging Face Datasets.
- Runtime and memory for any NSMT configuration: no basis; needs a 1-epoch smoke run, which was not performed.
