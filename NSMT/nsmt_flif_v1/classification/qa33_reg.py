"""MODI 2026-12-24 (qa33 / E35; pre-registered in docs/MODI_PROJECT_LOG.md): the registration constants shared by the qa33 judges
(summarize_qa33_shd.py, summarize_qa33_mitbih.py, summarize_qa33.py) and checks (check_qa33_build.py, scripts/check_qa33_cmd.sh).
No computation here. User decision 12-24 ~10:4x: the six pending items pasted back as the reply (T_h 1 / 2, SHD bias-on D / F, Codex
BP C-i / C-ii, K_ms on MIT-BIH, stage 2, contribution review); this batch holds the four retraining parts A / B / C / K (C-i = qa34,
stage 2 = qa35, contribution review = Codex BU are separate).

Conditions (bias off unless stated; seeds 42 7 2026 123 1024; d_s = 100 (metric_A,s - metric_B,s) %p; SHD metric = test accuracy as
exact counts k / 2,264, MIT-BIH metric = last-epoch test macro-F1 (6 decimals)):
  F4 / D4  stored: F = pop LIF (na) memd query (T_h 4), D = Spikformer(DE) (T_h 4)
  F1 F2 D1 D2   T_h 1 / 2 of F and D (part A)
  Fb Db    SHD with the relative position bias (part B)
  Fc Dc    SHD with the causal attention mask (part C, Codex BP C-ii)
  Km Kms   MIT-BIH keys from the Neocortex membrane (part K; = qa32 on MIT-BIH)
Comparisons: pair = d of two conditions; inter = d of two pairs seed by seed ((A1 - B1) - (A2 - B2)), the 5-seed verdict only (no bar,
no energy). Labels are registered in the judges (docstrings) from these comparisons only.
"""
SEEDS = ('42', '7', '2026', '123', '1024')
BASE_SHA = 'e6169f471'                                   # the qa32 results commit = the code base of this change
TAG = 'exp/nsmt-flif-neo-20261224-qa33-prereg'
REL = 'NSMT/nsmt_flif_v1/classification/'
TRAIN_CHANGED = {REL + f for f in ('config.py', 'load_model.py', 'model.py', 'train_shd_qa30.py', 'scripts/run_shd_qa30.sh',
                                   'scripts/run_mitbih4.sh')}
NONTRAIN = {REL + f for f in (
    'qa33_reg.py', 'summarize_qa33_shd.py', 'test_summarize_qa33_shd.py', 'summarize_qa33_mitbih.py', 'test_summarize_qa33_mitbih.py',
    'summarize_qa33.py', 'test_summarize_qa33.py', 'check_qa33_build.py', 'make_qa33_manifest.py', 'qa33_shd_config_manifest.json',
    'qa33_mitbih_config_manifest.json', 'scripts/qa33_driver.sh', 'scripts/check_qa33_cmd.sh')}
# MODI 2026-12-24: qa34 / E36 (C-i, evaluation only; commit 25d08bfb8 = tag exp/nsmt-flif-neo-20261224-qa34-prereg) was committed
# between BASE_SHA and this registration; its new files import no qa33 training change and are not imported by training
QA34_FILES = {REL + f for f in ('causal_diag_qa34.py', 'summarize_qa34.py', 'test_summarize_qa34.py', 'scripts/qa34_driver.sh',
                                 'results/flif-v1-qa34/recompute_qa34.py')}   # + the qa34 results commit cbaf3f207 (the recompute script)
NONTRAIN = NONTRAIN | QA34_FILES
REG_DOCS = {'docs/MODI_PROJECT_LOG.md', 'NSMT/docs/PAPER_DRAFT_FOR_NSMT_POP_LIF_MEM_QUERY.md'}
# suites
SHD_GATE, SHD_MAIN = 'flif-v1-shd-qa33-gate', 'flif-v1-shd-qa33'
MIT_GATE, MIT_MAIN = 'flif-v1-mitbih-qa33-repro', 'flif-v1-mitbih-qa33t'
OUT_SHD, OUT_MIT, OUT_JOINT = 'flif-v1-shd-qa33', 'flif-v1-qa33-mitbih', 'flif-v1-qa33'
WEIGHTS = 'flif-v1-qa33-weights.sha256'
N_WEIGHTS = 329                                          # 42 SHD runs x 4 + 32 MIT-BIH runs x 5 + the re-evaluation json (Codex BV P1-1;
                                                         # was 232 = 42 x 4 + 32 x 2 before BV)
# SHD runner rows: key -> (COND, pe, hippo_T token or None, causal token or None)
SHD_NEW = {'F1': ('F', '0', '1', None), 'F2': ('F', '0', '2', None), 'D1': ('D', '0', '1', None), 'D2': ('D', '0', '2', None),
           'Fb': ('F', '1', None, None), 'Db': ('D', '1', None, None), 'Fc': ('F', '0', None, '1'), 'Dc': ('D', '0', None, '1')}
SHD_STORED = {'F4': ('flif-v1-shd-qa30', 'F', '0'), 'D4': ('flif-v1-shd-qa30', 'D', '0')}
SHD_GATES = {'F': ('F', '0'), 'D': ('D', '0')}           # 1 epoch, against results/flif-v1-shd-qa30-smoke/raw.txt (35 fields)
# MIT-BIH runner rows: key -> (cond token, ht token or None)
MIT_NEW = {'F1': ('rd_pop_lif_memd', '1'), 'F2': ('rd_pop_lif_memd', '2'), 'D1': ('spkall_lif', '1'), 'D2': ('spkall_lif', '2'),
           'Km': ('rd_pop_lif_memd_nkm', None), 'Kms': ('rd_pop_lif_memd_nkms', None)}
MIT_STORED = {'F4': [('flif-v1-mitbih-rd', 'rd_pop_lif_memd', 'ebcf18399', ('42', '7', '2026')),
                     ('flif-v1-mitbih-qa15t', 'rd_pop_lif_memd', '6de61f99b', ('123', '1024'))],
              'D4': [('flif-v1-mitbih-r1', 'spkall_lif', '546d16ba5', ('42', '7', '2026')),
                     ('flif-v1-mitbih-qa15t', 'spkall_lif', '6de61f99b', ('123', '1024'))]}
MIT_GATES = {'F': 'rd_pop_lif_memd', 'D': 'spkall_lif'}  # seed 42, 30 epochs, against the stored seed-42 rows (all fields but time_s / sha / dir)
# comparisons: (id, kind, A, B) for pair; (id, 'inter', (A1, B1), (A2, B2)) for inter; main = the part's main question
SHD_CMP = [
    ('A1', 'pair', 'F4', 'F1'), ('A2', 'pair', 'F4', 'F2'), ('A3', 'pair', 'D4', 'D1'), ('A4', 'pair', 'D4', 'D2'),
    ('A5', 'pair', 'F1', 'D1'), ('A6', 'pair', 'F2', 'D2'), ('A7', 'inter', ('F1', 'D1'), ('F4', 'D4')), ('A8', 'inter', ('F2', 'D2'), ('F4', 'D4')),
    ('B1', 'pair', 'Fb', 'Db'), ('B2', 'pair', 'F4', 'Db'), ('B3', 'pair', 'Db', 'D4'), ('B4', 'pair', 'Fb', 'F4'),
    ('B5', 'inter', ('Fb', 'Db'), ('F4', 'D4')),
    ('C1', 'pair', 'F4', 'Dc'), ('C2', 'pair', 'Dc', 'D4'), ('C3', 'pair', 'Fc', 'F4'), ('C4', 'pair', 'Fc', 'Dc'),
    ('C5', 'inter', ('Fc', 'F4'), ('Dc', 'D4')),
]
MIT_CMP = [
    ('A1', 'pair', 'F4', 'F1'), ('A2', 'pair', 'F4', 'F2'), ('A3', 'pair', 'D4', 'D1'), ('A4', 'pair', 'D4', 'D2'),
    ('A5', 'pair', 'F1', 'D1'), ('A6', 'pair', 'F2', 'D2'), ('A7', 'inter', ('F1', 'D1'), ('F4', 'D4')), ('A8', 'inter', ('F2', 'D2'), ('F4', 'D4')),
    ('H1', 'pair', 'F4', 'Km'), ('H2', 'pair', 'Km', 'Kms'), ('H3', 'pair', 'F4', 'Kms'),
]
MAIN = {'A': 'A1', 'B': 'B1', 'C': 'C1', 'K': 'H1'}
# registered structural values (1-epoch smokes at the registering code; parameters do not depend on T_h or the mask)
SHD_PARAMS = {'F': 390144, 'D': 192256, 'Fb': 391736, 'Db': 193848}
SHD_MAC_M = {'F4': '45.5270', 'F1': '18.1786', 'F2': '27.2947', 'Fb': '45.5270', 'Fc': '45.5270',
             'D4': '36.5670', 'D1': '9.1418', 'D2': '18.2835', 'Db': '36.5670', 'Dc': '36.5670'}
MIT_PARAMS = {'F': 1083264, 'D': 904320, 'Km': 1083264, 'Kms': 1083264}
MIT_MAC_M = {'F4': '0.92', 'F1': '0.36', 'F2': '0.54', 'D4': '0.78', 'D1': '0.20', 'D2': '0.39', 'Km': '2.52', 'Kms': '2.52'}
# the 5-seed rule and bars (as qa30 - qa32)
NEED, MIN_ABS = 4, 0.5
BAR_D, BAR_E = 0.1, 1.5
KEY_LIF_MIN = 0.001                                      # K_ms key-LIF test firing (neuron_energy.csv rho), every seed
# ---- added by the judge fork (2026-12-24; new constants only, nothing above changed) ----
# git blob ids of the TRAIN_CHANGED files as reviewed (`git hash-object` on the dev worktree wt-qa31 before the registration commit;
# the judges' code check: the code at the tag = BASE_SHA + exactly these contents + NONTRAIN)
TRAIN_BLOBS = {
    REL + 'config.py': '7e5afa9de553b5698d4662febeb1d1cafab155a0',
    REL + 'load_model.py': 'db059b09e54da275575f9c5ee87819cefb56ff92',
    REL + 'model.py': '1d2fc069d5918605903ae12ec5f20b9820b8888a',
    REL + 'train_shd_qa30.py': '6ceeed3c13d87190d22b58027fa7b4f68528bfc0',
    REL + 'scripts/run_shd_qa30.sh': '55764bc68343d19c00de56e91c06322bdf30ba76',      # runner after the coordinator's BV edits (was 772fa8c1)
    REL + 'scripts/run_mitbih4.sh': 'ae35e23d369e8f5ec8e0f8648cd4c942ca3345bc',       # runner after the coordinator's BV edits (was 49411b13)
}
# parameters used without the weak decoder (SHD smoke rows; = created for D / Db)
SHD_PARAMS_USED = {'F': 300544, 'D': 192256, 'Fb': 302136, 'Db': 193848}
# sha256 of the reviewed config manifests (make_qa33_manifest.py output; the judges refuse any other file)
SHD_MANIFEST_SHA = '275149a20d47ac5d69a43b6d68e17f25e8705fe1f2ba893e456fa62b376155a5'
MIT_MANIFEST_SHA = '327c35df4f8b92ee51f87bc178bd65cb2632d287bce8aa0cbfc595e424823c28'   # BV P1-3: root_path = MIT_DATA (was 89123710...)
# ---- Codex plan audit BV fixes (2026-12-24, judge fork; registered before any result) ----
# P1-1: the MIT-BIH re-evaluation of the tested weights (reeval_qa33_mitbih.py, run by the driver after stage 2, before the weight list)
REEVAL_FILES = {REL + 'reeval_qa33_mitbih.py'}
NONTRAIN = NONTRAIN | REEVAL_FILES
REEVAL = 'flif-v1-qa33-mitbih-reeval.json'               # results/<REEVAL>; listed in the weight list
MIT_RUN_FILES = ('model_state/config.pt', 'model_state/best+model.pt', 'log/best_log_0.csv', 'log/final+result.csv',
                 'log/neuron_energy.csv')                # per MIT-BIH run in the weight list (32 x 5 = 160)
SHD_RUN_FILES = ('model_state/config.pt', 'model_state/checkpoint.pth', 'model_state/best+model.pt', 'log/run_hashes.sha256')
REEVAL_BATCH = 512                                       # = the stored config batch_size; eval mode, reset_net per batch
F1_TOL = 1e-6                                            # |re-evaluated - final+result.csv| for macro-F1, per-class F1 / acc, overall acc
RHO_TOL = 1e-6                                           # |re-evaluated rho - neuron_energy.csv rho| per spiking module (same definition:
                                                         # energy.FiringRateRecorder); smoke measurement 2026-12-24 (8 runs of
                                                         # log/scratch-qa33-smoke-m, one GPU): max 0 (bit-identical), max |dF1| 4.2e-7,
                                                         # confusion matrices equal; 1e-6 = float-order slack only (0.1 % of KEY_LIF_MIN)
# P1-3: read-only data snapshot used by every qa33 run (files 0444, folders 0555)
DATA_ROOT = '/dev/shm/claude_scratch_29521dc8/qa33_data'
MIT_DATA = DATA_ROOT + '/mitbih'                          # = the MIT-BIH manifest root_path (both families)
MIT_CSV_SHA = {'5class_mitbih_train_7_187.csv': '211f0902ea83543081575b26f22df9e1815257e3b464760311062ec867358906',
               '5class_mitbih_test_3_187.csv': '39a4b250246133bf8d8c19d020912c52cb3daf44babbaed34dbd69c0654a81e2'}
SHD_NPZ_REAL = DATA_ROOT + '/dataset/shd/shd_bin10ms_1s.npz'   # the real path of classification/dataset/shd/shd_bin10ms_1s.npz
SHD_NPZ_SHA = '91b2b096f0da3a27f7c56a67e1603444bb1b2d4c3099599f2bfb7c81d909bfc9'
# P2 (Codex BV / BU P2): direct pair comparisons of the two shortened settings, both tasks; reading only, no label
CMP_AUX = [('A9', 'pair', 'F2', 'F1'), ('A10', 'pair', 'D2', 'D1')]
# P2: seed concentration (report only) of MIT-BIH H2 and H3: (d_123 + d_1024) / sum_s d_s (NA if the sum is 0; may exceed 100 %)
CONC_SEEDS = ('123', '1024')
# P2 (BV Q5): the predictions file (written 10:55 KST before the qa33 code changes); scored by summarize_qa33.py
PRED_FILE = 'results/flif-v1-qa33-prereg/predictions_qa33.md'
PRED_SHA = '6768d24e135d126c73bf54ddd13e3c2fc191a13063a01bd825c7f9156734d8ef'
