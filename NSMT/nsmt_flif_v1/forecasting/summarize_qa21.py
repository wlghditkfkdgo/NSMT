"""MODI 2026-12-21 (qa21 / E23; user request 12-21 "2. ETT 남은 12칸과 AD를 (b)로 재학습해줘. (아직 (b)가 확정은 아님. 결과를 보고 다시
논의)"; pre-registered in docs/MODI_PROJECT_LOG.md 2026-12-21). Judge of qa21_driver.sh; nothing trained here. Rule (b) is not
adopted by this judge: it produces the main tables under rule (b) for the user's decision.

Rule (b) = the original NSMT stop / test procedure.
  forecasting (nsmt_base/forecasting: train.py, utils.EarlyStopping, scripts/run_ett.sh): early stopping on the end-of-epoch
    validation L1 with the paper's per-dataset patience (ETTh1 3, ETTh2 2, ETTm1 3, ETTm2 2), one validation per epoch, the test on
    the weights where training stopped (RESULT last_*). Final ETT recipe otherwise (HWD 10, DROP 0.1, patch 8 / stride 4, bias off).
  anomaly detection (nsmt_base/anomaly_detection/train.py): EarlyStopping patience 3 on the validation loss, one validation per epoch,
    the final model tested (RESULT last_*; train_ad.py --test_last 1). NSMT epoch caps (SMD / MSL / PSM 100, SMAP 50).

Runs.
  ETT  suite flif-v1-ett-qa21orig, 72 = F8 (rd_pop_lif_memd) and D8 (spkall_lif, Spikformer(DE)) x the 12 cells not run in qa20
       (ETTh1 / ETTm1 x H96 / 192 / 336 / 720, ETTh2 / ETTm2 x H192 / 336) x seeds 42 / 7 / 2026; HWD=10 DROP=0.1 VPE=1 PATIENCE=<ds>.
       The other 4 cells (ETTh2 / ETTm2 x H96 / 720) = the stored qa20 F8 / D8 rows of seeds 42 / 7 / 2026 (qa20orig, file hash fixed).
  gate suite flif-v1-ett-qa21-repro, 2: G1 F8 rule (b) ETTh2 H96 seed 42 = the stored qa20orig row; G2 F8 rule (a) (PATIENCE / VPE
       unset) ETTh1 H96 seed 42 = the stored flif-v1-ett-hdrop0.1h96 row; every field but time_s / sha / dir, same field order.
  AD   suite flif-v1-ad-qa21orig (anomaly_detection/results), 24 = rd_pop_lif_memd and spkall_lif x SMD / MSL / SMAP / PSM x seeds
       42 / 7 / 2026, PATIENCE 3, LASTW=1. Reproduction check: the best-weight fields of every row equal the stored row of the same
       run (pop LIF: flif-v1-ad-ep100 SMD, flif-v1-ad-nsmtcap others; Spikformer(DE): flif-v1-ad-ep100 SMD, flif-v1-ad-sfdecap
       others; file hashes fixed) in every field but time_s / sha / dir, and the row adds exactly lastw=1 and the last_* fields.

Registered outputs (values of rule (b) = the last weights).
  T1  ETT main table under rule (b): pop LIF (na), 16 cells, cell = mean of the 3 seeds; the 8 published rows of the rule (a) table
      (summarize_hd01.refs: refs16.json on origin/exp/f-lif-pop-v3, read only); rank among the 9 rows (ties counted for ours, as
      summarize_hd01); 16-cell means; per row the margins row - ours and the 11-24 'line' (both >= 0.001), cells where ours is lower;
      energy rule = ours (last_syn_energy_uJ, seed mean) below SpikF in every cell. The stored rule (a) cells beside.
  C1  Neocortex ablation under rule (b): F8 vs D8, 48 pairs (16 cells x 3 seeds). r = MSE_F8 / MSE_D8 - 1, R = mean r; better = R <=
      -1 % and >= 32 / 48 lower; worse = R >= +1 % and >= 32 / 48 higher; else no clear difference. Bar = mean MSE and mean MAE
      (48 rows) of D8 minus F8 >= 0.001 each and energy ratio of means <= 1.5 -> pass / energy over / below. 4-corner rounding
      withholding and the recent-mean collapse check of summarize_qa20 (MEAN0 below, all 16 cells). Per dataset and per horizon
      (12 pairs, >= 8 / 12) report only.
  C2  rule (b) vs rule (a) for pop LIF (na): 48 pairs, (b) last weights vs the stored (a) main-table rows (best weights, patience 10,
      VPE 4); the C1 labels (energy: (b) last_syn_energy_uJ vs (a) syn_energy_uJ). Reported for the user's choice; per dataset and per
      horizon beside. Not a model comparison.
  T2  AD table under rule (b): PA-F1 and AUC-PR of the last weights per dataset and 4-dataset mean, both models; beside: the best
      weights (= the stored rule (a) rows), the 5 DNN PA-F1 rows and NSMT Table 9 (flif-v1-ad-dnnref.json), uniform random scores
      (flif-v1-ad-random.json).
  C3  AD pop LIF (na) vs Spikformer(DE) under rule (b): 12 pairs (4 datasets x 3 seeds), AUC-PR (main) and PA-F1, d = A - B; the
      12-02 A1 rule: better = mean d >= +0.01 and d > 0 in >= 8 / 12, worse = mean d <= -0.01 and d < 0 in >= 8 / 12, else no clear
      difference; bar = mean d >= 0.001 and energy ratio of means (last_syn_energy_uJ) <= 1.5 -> pass / energy over / below; 4-corner
      rounding (metric of A +/- h, B -/+ h; energy of A +/- h, B -/+ h). The same on the best weights beside (= the stored N26 S1).
  C4  AD last - best per model, 12 pairs (report).
Fail-closed (exit 1, nothing judged): a missing / duplicate / extra RESULT, any SKIP or other line, a field order other than the
registered one, a fixed value off, a sha other than the tag commit, n other than the test size, a non-finite / non-positive metric,
epochs_run != min(E, best + 1 + patience), last != best values when the best epoch is the last epoch, a run folder outside its suite
or without the registered name parts, a csv / json artifact that differs from RESULT, a logargs value off, a stored file whose hash
differs, a failed gate or AD reproduction check.

usage: python -I -B summarize_qa21.py --sha <short sha> [--gate-only | --precheck] [--no-artifacts] [--root <test folder>]
                                      [--out <folder>]

MODI 2026-12-21 18:xx -- judge v2 after the Codex AJ plan audit ('approve after fixes'), written while the pools ran and before any
judged output existed (the registered v1 output is kept beside the v2 output; docs/MODI_PROJECT_LOG.md 2026-12-21 correction entry):
  P1-1  every AD field from val_mse_best to check, best and last, has a type / range rule (AD_SPEC; AUC-PR, AUC-ROC and the PA
        metrics in (0, 1]); total = synaptic + neuron energy; last structure fields = best ones. No field without a rule.
  P2-1  wording: rule (b) = NSMT's per-dataset patience and the test on the end-of-training weights (the original test path was
        traced on 12-21: no --saved_epoch in the scripts -> test(args) -> best+model.pt = model.state_dict() at the stop, strict
        load); not a replica of every original training detail (AD stop / scheduler inputs, aggregation, ties, min_lr differ).
  P2-4  artifacts: exact csv headers, every csv column against RESULT, AD log/best_epoch.txt, AD logargs = the stored run's logargs
        but date / save paths (+ the registered neutral values of the options added later), checkpoints non-empty zip files.
  P2-5  gate folders: absolute normalised existing paths without links, model / seed / dataset / horizon names, four distinct
        folders on disk with the stored ones, the gate csv and logargs (G1 patience 2 / VPE 1 / 100 epochs, G2 10 / 4 / 50).
  P2-6  data: the pool-log ETT hashes and the current files = DATA_SHA; AD reference json hashes in the judged run as well; the
        published rows and SpikF energy read from the pinned commit PIN (hash-checked), not the moving branch.
  P2-7  the recent-mean collapse withholding on every split comparison (per dataset / horizon, new 12, qa20 4 cells).
  P2-8  T1 means, ranks, lower-cell counts, margins, line and energy rule in exact Decimal from the printed strings.
  P2-9  pool log: every registered job (2 / 24 / 72) has exactly one START and one DONE(rc=0) in its own pool, nothing else.
  P3    md wording: random PA-F1 compared with each row (not 'above every row'); C1 = the F8 / D8 structure comparison.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import statistics as stt
import sys
import zipfile
from decimal import Decimal, getcontext

getcontext().prec = 60
HERE = os.path.dirname(os.path.abspath(__file__))
V1 = os.path.dirname(HERE)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


Q20 = _load('summarize_qa20_for_qa21', os.path.join(HERE, 'summarize_qa20.py'))
sys.path.insert(0, HERE)              # summarize_hd01 imports summarize_hdrop / summarize_hwd from this folder
H01 = _load('summarize_hd01_for_qa21', os.path.join(HERE, 'summarize_hd01.py'))
Stop = Q20.Stop
stop = Q20.stop

TAG = 'exp/nsmt-flif-neo-20261221-qa21-prereg'
SB, GE, SA = 'flif-v1-ett-qa21orig', 'flif-v1-ett-qa21-repro', 'flif-v1-ad-qa21orig'
QA20 = 'flif-v1-ett-qa20orig'
OUTN = 'flif-v1-qa21'
SEEDS = ('42', '7', '2026')
DSS = ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2')
PL4 = ('96', '192', '336', '720')
OLD = tuple((ds, pl) for ds in ('ETTh2', 'ETTm2') for pl in ('96', '720'))
NEWC = tuple((ds, pl) for ds in DSS for pl in PL4 if (ds, pl) not in OLD)
EPOCHS = {'ETTh1': 50, 'ETTh2': 100, 'ETTm1': 50, 'ETTm2': 50}
PATIENCE = {'ETTh1': 3, 'ETTh2': 2, 'ETTm1': 3, 'ETTm2': 2}     # nsmt_base/forecasting/scripts/run_ett.sh
COND = {'F8': 'rd_pop_lif_memd', 'D8': 'spkall_lif'}
EXP = {'rd_pop_lif_memd': 'nsmt_flif_v1_ett_dual', 'spkall_lif': 'nsmt_flif_v1_gen_ett'}
# test elements and recent-mean forecast test MSE / MAE per cell (standard split, train-fitted StandardScaler; each channel's mean of
# the last 96 input samples repeated over the horizon), computed 2026-12-21 at registration; the 4 qa20 cells equal summarize_qa20
NTEST = {('ETTh1', '96'): '1871520', ('ETTh1', '192'): '3614016', ('ETTh1', '336'): '5985840', ('ETTh1', '720'): '10891440',
         ('ETTh2', '96'): '1871520', ('ETTh2', '192'): '3614016', ('ETTh2', '336'): '5985840', ('ETTh2', '720'): '10891440',
         ('ETTm1', '96'): '7677600', ('ETTm1', '192'): '15226176', ('ETTm1', '336'): '26307120', ('ETTm1', '720'): '54437040',
         ('ETTm2', '96'): '7677600', ('ETTm2', '192'): '15226176', ('ETTm2', '336'): '26307120', ('ETTm2', '720'): '54437040'}
MEAN0 = {('ETTh1', '96'): ('0.700839', '0.558088'), ('ETTh1', '192'): ('0.718324', '0.570475'), ('ETTh1', '336'): ('0.722939', '0.580888'),
         ('ETTh1', '720'): ('0.711641', '0.595262'), ('ETTh2', '96'): ('0.352984', '0.387216'), ('ETTh2', '192'): ('0.427542', '0.429115'),
         ('ETTh2', '336'): ('0.454495', '0.454569'), ('ETTh2', '720'): ('0.450991', '0.460395'), ('ETTm1', '96'): ('0.693040', '0.547588'),
         ('ETTm1', '192'): ('0.709970', '0.557367'), ('ETTm1', '336'): ('0.721911', '0.566238'), ('ETTm1', '720'): ('0.745697', '0.581086'),
         ('ETTm2', '96'): ('0.229412', '0.307089'), ('ETTm2', '192'): ('0.284176', '0.337404'), ('ETTm2', '336'): ('0.337964', '0.368774'),
         ('ETTm2', '720'): ('0.433103', '0.418852')}
DATA_SHA = {'ETTh1.csv': 'f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066',
            'ETTh2.csv': 'a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b',
            'ETTm1.csv': '6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e',
            'ETTm2.csv': 'db973ca252c6410a30d0469b13d696cf919648d0f3fd588c60f03fdbdbadd1fd'}
# stored files (whole-file sha256, computed 2026-12-21 from the committed copies at 110cd32ce)
STORED_ETT = {QA20: 'f55775b222f6d1c043781cd080114f8ee5fbbe7f70186380ba5b2e8b8c380765',
              'flif-v1-ett-hdrop0.1h96': '1c46f70667c2998610e1bab70fb74558def72bf235797637a9cfe207fae84f16',
              'flif-v1-ett-hd01-mid': '36fe791f7da1ffc173697fed85d54d871b809f04d6037ba5c80a962f72b0c099',
              'flif-v1-ett-hdrop0.1': 'e7d620e526fd34991d3ba1bb4ef3187365fe606d0a9ebe20a73beb02c58425df'}
A_SRC = {'96': 'flif-v1-ett-hdrop0.1h96', '192': 'flif-v1-ett-hd01-mid', '336': 'flif-v1-ett-hd01-mid', '720': 'flif-v1-ett-hdrop0.1'}
STORED_AD = {'flif-v1-ad-ep100': '178301c19d8e43d279d041d70860cbce8134041bdf46d14ab7b9deb14b859fbb',
             'flif-v1-ad-nsmtcap': 'e018b2f4f4f544059352a8ca4a6d3d4c412e535c7b98b5c1d06946449243c4bf',
             'flif-v1-ad-sfdecap': 'eaacc3c319ee00fb179381556de9075b30528dd05d1b826c3fbfbe689e041886'}
AD_REF = {'flif-v1-ad-dnnref.json': 'ba81a23bcea4db63649f2ed0736df88208ff345a2d1f7c939caa460c44ad8d01',
          'flif-v1-ad-random.json': 'f1514bfcf96e112a34ddc4011d592c356dd50d588b5656b5edd8128f8790b6c1'}
ADS = ('SMD', 'MSL', 'SMAP', 'PSM')
AD_E = {'SMD': '100', 'MSL': '100', 'SMAP': '50', 'PSM': '100'}
AD_SRC = {('rd_pop_lif_memd', 'SMD'): 'flif-v1-ad-ep100', ('spkall_lif', 'SMD'): 'flif-v1-ad-ep100'}
AD_SRC.update({('rd_pop_lif_memd', ds): 'flif-v1-ad-nsmtcap' for ds in ('MSL', 'SMAP', 'PSM')})
AD_SRC.update({('spkall_lif', ds): 'flif-v1-ad-sfdecap' for ds in ('MSL', 'SMAP', 'PSM')})
AD_NAME = {'rd_pop_lif_memd': 'pop LIF (na)', 'spkall_lif': 'Spikformer(DE)'}
FREE = ('time_s', 'sha', 'dir')
REL = ('memoff_', 'neoshuf_', 'neozero_')
AD_EQ = ('aucpr', 'aucroc', 'thr', 'raw_p', 'raw_r', 'raw_f1', 'pa_p', 'pa_r', 'pa_f1', 'syops_firing_rate', 'syn_energy_uJ',
         'total_fft_uJ', 'total_direct_uJ')
AD_UNIT = ('aucpr', 'aucroc', 'raw_p', 'raw_r', 'raw_f1', 'pa_p', 'pa_r', 'pa_f1', 'syops_firing_rate', 'anomaly_frac')
H = Q20.H
SIX = Q20.SIX
LOGARGS_DS = {'ETTh1': {'num_heads': '2', 'mlp_ratios': '1.0', 'time_num_layers': '2', 'embed_dim': '32', 'lr': '0.0005'},
              'ETTh2': {'num_heads': '8', 'mlp_ratios': '0.5', 'time_num_layers': '1', 'embed_dim': '64', 'lr': '0.0005'},
              'ETTm1': {'num_heads': '8', 'mlp_ratios': '1.0', 'time_num_layers': '2', 'embed_dim': '64', 'lr': '0.001'},
              'ETTm2': {'num_heads': '16', 'mlp_ratios': '1.0', 'time_num_layers': '2', 'embed_dim': '64', 'lr': '0.0005'}}
LOGARGS_COMMON = {k: v for k, v in Q20.LOGARGS_COMMON.items() if k not in ('lr', 'embed_dim')}
ROOTS = {'ett': HERE, 'ad': os.path.join(V1, 'anomaly_detection')}   # tests point these elsewhere
Q20.MEAN0 = MEAN0                     # summarize_qa20.degenerate reads its module MEAN0: all 16 cells here

# ---- judge v2 (Codex AJ) constants
PIN = '2f82e2a2d4615865b2300ebf48603fb4fc24448e'   # origin/exp/f-lif-pop-v3 on 2026-12-21 (commit of 2026-12-04); read only
PIN_SHA = {H01.REFS: '31f32c7a20e6d0fa22aaeaad67d130d443fd599ed4ffc5510faa7819c6f91be6',
           H01.SPIKF_E.format('ETTh1'): '15b1d2b66f8d911138d972e213801067d6747732070a81500369e105f32f164d',
           H01.SPIKF_E.format('ETTh2'): 'ba2c8fc8479ee9e08d6ac59c56e5ac405063f3ad3169ee805fe23578900aa663',
           H01.SPIKF_E.format('ETTm1'): 'fb5c7f15157883f734391422b505c7278f283bcfb7736daf89d66eee29c0824e',
           H01.SPIKF_E.format('ETTm2'): 'c04e4619674656ed17f621d5b2ff1ada2be25fb7d8494d3f3fd19cd64f85437c'}
H01.BRANCH = PIN                      # summarize_hd01.git_show reads its module BRANCH
ETT_CSV = ('weights mse mae val_loss_best n total_op_M AC_op_M MAC_op_M params_M syops_firing_rate syn_energy_uJ neuron_lif_uJ '
           'neuron_model_fft_uJ neuron_model_direct_uJ total_fft_uJ total_direct_uJ rho_neo rho_hippo n_spiking_layers kappa').split()
ETT_LAST_SAME = ('n', 'val_loss_best', 'params_M', 'n_spiking_layers', 'kappa')    # last csv = RESULT best fields
ETT_LAST_RES = {'mse': 'last_mse', 'mae': 'last_mae', 'syn_energy_uJ': 'last_syn_energy_uJ', 'total_fft_uJ': 'last_total_fft_uJ',
                'total_direct_uJ': 'last_total_direct_uJ', 'syops_firing_rate': 'last_syops_firing_rate'}
# AD field rules: p01 = 6 decimals in (0, 1]; u01 = 6 decimals in [0, 1]; pos6 / nn6 = 6 decimals > 0 / >= 0; nn4 = 4 decimals >= 0;
# int = digits; ok = 'ok'; rho_neo = u01 for pop LIF, 'None' for Spikformer(DE)
AD_SPEC = {'val_mse_best': 'pos6', 'best_epoch': 'int', 'epochs_run': 'int', 'aucpr': 'p01', 'aucroc': 'p01', 'thr': 'pos6',
           'raw_p': 'u01', 'raw_r': 'u01', 'raw_f1': 'u01', 'pa_p': 'p01', 'pa_r': 'p01', 'pa_f1': 'p01', 'n_points': 'int',
           'anomaly_frac': 'p01', 'total_op_M': 'nn4', 'AC_op_M': 'nn4', 'MAC_op_M': 'nn4', 'params_M': 'pos6',
           'syops_firing_rate': 'u01', 'syn_energy_uJ': 'pos6', 'neuron_lif_uJ': 'nn6', 'neuron_model_fft_uJ': 'nn6',
           'neuron_model_direct_uJ': 'nn6', 'total_fft_uJ': 'pos6', 'total_direct_uJ': 'pos6', 'rho_neo': 'rho_neo',
           'rho_hippo': 'u01', 'n_spiking_layers': 'int', 'kappa': 'pos6', 'check': 'ok'}
for _p in REL:
    AD_SPEC.update({f'{_p}aucpr': 'p01', f'{_p}aucroc': 'p01', f'{_p}dmax': 'nn6', f'{_p}fchg': 'u01'})
AD_LAST_SAME = ('val_mse_best', 'best_epoch', 'epochs_run', 'n_points', 'anomaly_frac', 'params_M', 'n_spiking_layers', 'kappa')
FOUR = re.compile(r'\d+\.\d{4}')
# logargs: the stored run's logargs must match but these keys; options added to the code after the stored runs must hold these
# neutral values (read from the 12-21 smoke runs of both models at the registered code)
AD_ARGS_FREE = ('date', 'save_log_path', 'save_model_state_path', 'save_result_path')
AD_ARGS_NEW = {'head_wd': 'None', 'cls_head_dropout': '0.0', 'neo_query_u0': '0', 'neo_late_fuse': '0', 'neo_qpos': '0',
               'neo_init': 'zero', 'neo_from_hippo': '0', 'neo_kd_w': '0.0', 'neo_kd_rank': '0', 'neo_kd_drop': '0.1',
               'neo_kd_wd': '1.0', 'neo_tau_eps': 'none', 'neo_trep': '0', 'token_lpad': '0', 'attn_scale_mult': '1.0',
               'head_dropout': '0.0', 'nsmt_aux_w': '0.0', 'test_last': '1'}
POOL_LOG = 'flif-v1-qa21-pool.log'
RD, RX = 'nsmt_flif_v1/forecasting/scripts/run_ett_dual.sh', 'nsmt_flif_v1/forecasting/scripts/run_ett_mixer.sh'
RA = 'nsmt_flif_v1/anomaly_detection/scripts/run_ad_dual.sh'


def queues():
    """the registered job lines per pool (qa21_driver.sh queue())"""
    fr = 'HWD=10 DROP=0.1'
    s1 = [f'COND=rd_pop_lif_memd {fr} PATIENCE=2 VPE=1 SUITE={GE} bash {RD} ETTh2 96 42',
          f'COND=rd_pop_lif_memd {fr} SUITE={GE} bash {RD} ETTh1 96 42']
    ad = [f'COND={c} SUITE={SA} EPOCHS={AD_E[ds]} PATIENCE=3 LASTW=1 bash {RA} {ds} {s}'
          for c in AD_NAME for ds in ('SMAP', 'PSM', 'MSL', 'SMD') for s in SEEDS]
    ett = [f'COND={c} {fr} PATIENCE={PATIENCE[ds]} VPE=1 SUITE={SB} bash {r} {ds} {pl} {s}'
           for ds, pl in NEWC for s in SEEDS for c, r in (('rd_pop_lif_memd', RD), ('spkall_lif', RX))]
    return {'pool': s1, 'AD pool': ad, 'ETT pool': ett}


def pool_check():
    """P2-9: every registered job has exactly one START and one DONE(rc=0) in its own pool; no other job line, no nonzero rc"""
    p = os.path.join(ROOTS['ett'], 'results', POOL_LOG)
    if not os.path.isfile(p):
        stop(f'{p}: missing')
    want = queues()
    seen = {(pool, ev, cmd): 0 for pool, cs in want.items() for cmd in cs for ev in ('START', 'DONE')}
    pat = re.compile(r'^\[(pool|AD pool|ETT pool) gpu\d+ \d\d:\d\d:\d\d\] (START|DONE\(rc=(-?\d+)\))\s+(.*?)\s*$')
    for i, ln in enumerate(open(p), 1):
        m = pat.match(ln)
        if not m:
            if re.match(r'^\[(pool|AD pool|ETT pool) gpu', ln) and not re.match(r'^\[(pool|AD pool|ETT pool) gpu\d+\] queue drained, '
                                                                                 r'worker exit\s*$', ln):
                stop(f'{POOL_LOG}:{i}: unparsed job line {ln[:100]!r}')
            continue
        pool, ev, rc, cmd = m.group(1), m.group(2), m.group(3), m.group(4)
        ev = 'START' if ev == 'START' else 'DONE'
        if ev == 'DONE' and rc != '0':
            stop(f'{POOL_LOG}:{i}: nonzero rc {rc}: {cmd[:100]}')
        if (pool, ev, cmd) not in seen:
            stop(f'{POOL_LOG}:{i}: unregistered job in {pool}: {cmd[:120]}')
        seen[(pool, ev, cmd)] += 1
    bad = [k for k, v in seen.items() if v != 1]
    if bad:
        stop(f'{POOL_LOG}: {len(bad)} job events not seen exactly once, e.g. {bad[0][0]} {bad[0][1]} x{seen[bad[0]]}: {bad[0][2][:100]}')
    return f'pool log: {sum(len(v) for v in want.values())} registered jobs (2 / 24 / 72), each one START and one DONE(rc=0): PASS'


def data_check():
    """P2-6: the ETT hashes the driver printed at the start and the current files equal DATA_SHA"""
    p = os.path.join(ROOTS['ett'], 'results', POOL_LOG)
    ln = [x for x in open(p) if '] data sha256: ' in x]
    if len(ln) != 1:
        stop(f'{POOL_LOG}: {len(ln)} data sha256 lines')
    got = {f: h for h, f in re.findall(r'([0-9a-f]{64})\s+(ETT\w+\.csv)', ln[0])}
    if got != DATA_SHA:
        stop(f'{POOL_LOG}: ETT data hashes at the start differ from the registered ones')
    dd = os.path.join(ROOTS['ett'], '..', '..', 'forecasting', 'dataset', 'ETT-small')
    for f, h in DATA_SHA.items():
        if sha_file(os.path.join(dd, f)) != h:
            stop(f'{dd}/{f}: content differs from the registered hash')
    return 'ETT data: the 4 hashes printed at the start and the current files equal the registered ones: PASS'


def pinned_check():
    for f, h in PIN_SHA.items():
        if hashlib.sha256(H01.git_show(f).encode()).hexdigest() != h:
            stop(f'{PIN[:9]}:{f}: content differs from the pinned hash')
    for f, h in AD_REF.items():
        if sha_file(os.path.join(ROOTS['ad'], 'results', f)) != h:
            stop(f'{f}: content differs from the file fixed at the qa21 registration')


def spec_ok(kind, v, cond):
    if kind == 'rho_neo':
        return v == 'None' if cond == 'spkall_lif' else spec_ok('u01', v, cond)
    if kind == 'ok':
        return v == 'ok'
    if kind == 'int':
        return v.isdigit()
    if kind == 'nn4':
        return bool(FOUR.fullmatch(v))
    if not SIX.fullmatch(v):
        return False
    x = Decimal(v)
    return {'p01': Decimal(0) < x <= 1, 'u01': x <= 1, 'pos6': x > 0, 'nn6': True}[kind]


def ad_fields(d, keys, prefix, where):
    """P1-1: type / range of every AD field from val_mse_best to check (prefix '' = best weights, 'last_' = last weights)"""
    for k in keys:
        if k not in AD_SPEC:
            stop(f'{where}: field {k} has no registered rule')
        v = d.get(prefix + k)
        if v is None or not spec_ok(AD_SPEC[k], v, d['cond']):
            stop(f'{where}: {prefix}{k}={v!r} fails the {AD_SPEC[k]} rule')
    for t, nm in (('total_fft_uJ', 'neuron_model_fft_uJ'), ('total_direct_uJ', 'neuron_model_direct_uJ')):
        gap = abs(Decimal(d[prefix + t]) - Decimal(d[prefix + 'syn_energy_uJ']) - Decimal(d[prefix + nm]))
        if gap > Decimal('0.0000016'):
            stop(f'{where}: {prefix}{t} != {prefix}syn_energy_uJ + {prefix}{nm} (gap {gap})')


def real_dir(p, where):
    """P2-5 / P2-4: an absolute normalised existing folder that is not and does not pass through a symbolic link"""
    if not (os.path.isabs(p) and os.path.normpath(p) == p):
        stop(f'{where}: run folder is not an absolute normalised path: {p}')
    if not os.path.isdir(p):
        stop(f'{where}: run folder missing on disk: {p}')
    if os.path.realpath(p) != p:
        stop(f'{where}: run folder is or passes through a symbolic link: {p}')
    s = os.stat(p)
    return (s.st_dev, s.st_ino)


def zip_ok(p, where):
    if not os.path.isfile(p) or os.path.getsize(p) == 0 or not zipfile.is_zipfile(p):
        stop(f'{where}: {p} missing, empty or not a torch zip file')


def sha_file(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def raw_lines(task, suite, hashes=None):
    p = os.path.join(ROOTS[task], 'results', suite, 'raw.txt')
    if not os.path.isfile(p):
        stop(f'{p}: missing')
    if hashes is not None and sha_file(p) != hashes[suite]:
        stop(f'{p}: content differs from the file fixed at the qa21 registration')
    rows = []
    for i, ln in enumerate(open(p), 1):
        if not ln.strip():
            continue
        if ln.startswith('SKIP'):
            stop(f'{suite}:{i}: SKIP line: {ln.strip()[:120]}')
        if not ln.startswith('RESULT '):
            stop(f'{suite}:{i}: unexpected line {ln[:60]!r}')
        rows.append(Q20.parse_line(ln, f'{suite}:{i}'))
    return rows


# ---------------------------------------------------------------- ETT
def qa20_rows():
    """stored qa20 F8 / D8 rows (no step loss), {(name, ds, pl, seed): row} for all 5 seeds; the order templates per condition"""
    out, order = {}, {}
    for d in raw_lines('ett', QA20, STORED_ETT):
        if 'sync' in d:
            continue
        name = {v: k for k, v in COND.items()}.get(d.get('cond'))
        if name is None:
            stop(f'{QA20}: unexpected condition {d.get("cond")}')
        k = (name, d['ds'], d['pl'], d['seed'])
        if k in out:
            stop(f'{QA20}: {k} twice')
        out[k] = d
        o = order.setdefault(d['cond'], d['_order'])
        if o != d['_order']:
            stop(f'{QA20}: two field orders for {d["cond"]}')
    if len(out) != 2 * 4 * 5:
        stop(f'{QA20}: {len(out)} F8 / D8 rows (want 40)')
    return out, order


def stored_a():
    """rule (a) main-table rows of pop LIF (na), {(ds, pl, seed): row}, 48 (summarize_hd01's sources and recipe filter)"""
    out = {}
    for pl, su in A_SRC.items():
        for d in raw_lines('ett', su, STORED_ETT):
            if d.get('pl') != pl or not H01.recipe(d, H01.POP, '96'):
                continue
            k = (d['ds'], pl, d['seed'])
            if d['ds'] not in DSS or d['seed'] not in SEEDS:
                stop(f'{su}: cell outside the grid {k}')
            if k in out:
                stop(f'{su}: rule (a) row {k} twice')
            out[k] = d
    if set(out) != {(ds, pl, s) for ds in DSS for pl in PL4 for s in SEEDS}:
        stop(f'rule (a) rows: {len(out)} (want 48)')
    return out


def read_logargs(p, where):
    if not os.path.isfile(p):
        stop(f'{where}: logargs.txt missing')
    args = {}
    for ln in open(p):
        m = re.match(r'^(\w+)-+(.*)$', ln.rstrip('\n'))
        if m:
            if m.group(1) in args:
                stop(f'{where}: logargs key {m.group(1)} twice')
            args[m.group(1)] = m.group(2)
    return args


def ett_csvs(d, where, last=True):
    """v2 (P2-4): exact headers; every best column = the RESULT field of that name; the last csv = RESULT last_* / structure fields,
    the rest typed and in range"""
    b = Q20.read_csv(os.path.join(d['dir'], 'log', 'final+result.csv'), where)
    if list(b) != ETT_CSV:
        stop(f'{where}: log/final+result.csv header {list(b)} != registered')
    if b['weights'] != 'best':
        stop(f'{where}: log/final+result.csv weights={b["weights"]}')
    for k in ETT_CSV[1:]:
        if b[k] != d[k]:
            stop(f'{where}: log/final+result.csv {k}={b[k]} != RESULT {d[k]}')
    if not last:
        return b, None
    la = Q20.read_csv(os.path.join(d['dir'], 'log', 'last', 'final+result.csv'), where)
    if list(la) != ETT_CSV or la['weights'] != 'last':
        stop(f'{where}: log/last/final+result.csv header {list(la)} / weights {la.get("weights")}')
    for k in ETT_LAST_SAME:
        if la[k] != d[k]:
            stop(f'{where}: log/last/final+result.csv {k}={la[k]} != RESULT {d[k]}')
    for k, rk in ETT_LAST_RES.items():
        if la[k] != d[rk]:
            stop(f'{where}: log/last/final+result.csv {k}={la[k]} != RESULT {rk}={d[rk]}')
    for k in ('total_op_M', 'AC_op_M', 'MAC_op_M'):
        if not FOUR.fullmatch(la[k]):
            stop(f'{where}: log/last/final+result.csv {k}={la[k]!r}')
    for k in ('neuron_lif_uJ', 'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'rho_hippo') + \
            (('rho_neo',) if d['cond'] == 'rd_pop_lif_memd' else ()):
        if not SIX.fullmatch(la[k]) or (k.startswith('rho') and Decimal(la[k]) > 1):
            stop(f'{where}: log/last/final+result.csv {k}={la[k]!r}')
    if d['cond'] == 'spkall_lif' and la['rho_neo'] != 'None':
        stop(f'{where}: log/last/final+result.csv rho_neo={la["rho_neo"]} (Spikformer(DE): None)')
    return b, la


def ett_artifacts(d, where):
    b, la = ett_csvs(d, where)
    for sub, cs in (('log', b), (os.path.join('log', 'last'), la)):
        fp = os.path.join(d['dir'], sub, 'full_precision.json')
        try:
            j = json.load(open(fp))
        except (OSError, ValueError) as ex:
            stop(f'{where}: {fp}: {ex}')
        for k in ('mse', 'mae', 'val_loss_best', 'syn_energy_uJ', 'total_fft_uJ', 'total_direct_uJ', 'syops_firing_rate'):
            if not isinstance(j.get(k), float) or f'{j[k]:.6f}' != cs.get(k):
                stop(f'{where}: {fp} {k}={j.get(k)} does not round to the csv {cs.get(k)}')
        if j.get('n') != int(cs.get('n', -1)) or j.get('weights') != cs.get('weights'):
            stop(f'{where}: {fp} n / weights differ from the csv')
    be = os.path.join(d['dir'], 'log', 'best_epoch.txt')
    bt = open(be).read().split() if os.path.isfile(be) else None
    if bt != d['best_epoch_val_epochs'].split(':'):
        stop(f'{where}: log/best_epoch.txt {bt} != RESULT best_epoch_val_epochs {d["best_epoch_val_epochs"]}')
    args = read_logargs(os.path.join(d['dir'], 'logargs.txt'), where)
    ds = d['ds']
    want = {'patience': str(PATIENCE[ds]), 'val_per_epoch': '1', 'head_wd': '10.0', 'head_dropout': '0.1', 'step_loss': '0',
            'seed': d['seed'], 'pred_len': d['pl'], 'seq_len': '96', 'data': ds, 'epoch': str(EPOCHS[ds])}
    want.update(LOGARGS_COMMON)
    want.update(LOGARGS_DS[ds])
    want.update(Q20.LOGARGS_MODEL[d['cond']])
    for k, v in want.items():
        if args.get(k) != v:
            stop(f'{where}: logargs {k}={args.get(k)!r} (want {v})')


def ett_check(d, sha, order, where, artifacts=True):
    name = {v: k for k, v in COND.items()}.get(d.get('cond'))
    if name is None or 'sync' in d:
        stop(f'{where}: unregistered condition cond={d.get("cond")} sync={d.get("sync")}')
    c = COND[name]
    if d['_order'] != order[c]:
        stop(f'{where}: field order differs from the registered (qa20 {c}) one (missing {sorted(set(order[c]) - set(d["_order"]))}, '
             f'extra {sorted(set(d["_order"]) - set(order[c]))})')
    if d['exp'] != EXP[c]:
        stop(f'{where}: exp={d["exp"]}')
    ds, pl, s = d['ds'], d['pl'], d['seed']
    if (ds, pl) not in NEWC or s not in SEEDS:
        stop(f'{where}: cell {ds} {pl} {s} not registered')
    P, E = PATIENCE[ds], EPOCHS[ds]
    for k, v in {'seq_len': '96', 'drop': '0.1', 'wdx': '1', 'vpe': '1', 'hwd': '10', 'pe': '0', 'patience': str(P)}.items():
        if d[k] != v:
            stop(f'{where}: {k}={d[k]} (registered {v})')
    if d['sha'] != sha:
        stop(f'{where}: sha {d["sha"]} is not the registered commit {sha}')
    if d['n'] != NTEST[(ds, pl)]:
        stop(f'{where}: n={d["n"]}')
    for k in Q20.POS:
        if Q20.fnum(d, k, where) <= 0:
            stop(f'{where}: {k} <= 0')
    for k in Q20.SIXF:
        if not SIX.fullmatch(d[k]):
            stop(f'{where}: {k}={d[k]!r} is not printed with 6 decimals')
    for k in ('total_op_M', 'AC_op_M', 'MAC_op_M', 'neuron_lif_uJ', 'neuron_model_fft_uJ', 'neuron_model_direct_uJ', 'rho_hippo'):
        if Q20.fnum(d, k, where) < 0:
            stop(f'{where}: {k} < 0')
    for k in ('syops_firing_rate', 'last_syops_firing_rate', 'rho_hippo') + (('rho_neo',) if c == 'rd_pop_lif_memd' else ()):
        if not 0 <= Q20.fnum(d, k, where) <= 1:
            stop(f'{where}: {k}={d[k]} outside [0, 1]')
    if c == 'spkall_lif' and d['rho_neo'] != 'None':
        stop(f'{where}: rho_neo={d["rho_neo"]} (Spikformer(DE): None)')
    m = re.fullmatch(r'(\d+):(\d+\.\d{6}):(\d+)', d['best_epoch_val_epochs'])
    if not m:
        stop(f'{where}: best_epoch_val_epochs={d["best_epoch_val_epochs"]!r} (VPE=1: best:val:epochs)')
    b, v, e = int(m.group(1)), m.group(2), int(m.group(3))
    if v != d['val_loss_best']:
        stop(f'{where}: best epoch val {v} != val_loss_best {d["val_loss_best"]}')
    if not 0 <= b < e <= E:
        stop(f'{where}: best epoch {b} / epochs run {e} outside 0 <= best < run <= E')
    if e != min(E, b + 1 + P):
        stop(f'{where}: epochs_run {e} != min(E, best {b} + 1 + {P})')
    if b == e - 1 and any(d[f'last_{k}'] != d[k] for k in ('mse', 'mae', 'syn_energy_uJ', 'total_fft_uJ', 'total_direct_uJ',
                                                         'syops_firing_rate')):
        stop(f'{where}: best epoch = last epoch but last != best values')
    if not d['params'].isdigit() or abs(int(d['params']) / 1e6 - float(d['params_M'])) > 1e-6:
        stop(f'{where}: params {d["params"]} vs params_M {d["params_M"]}')
    part = f'+{c}_hwd10_pat{P}+seed{s}+'
    root = os.path.join(ROOTS['ett'], 'log', SB, ds, f'p{pl}') + os.sep
    rr = os.path.realpath(root) + os.sep
    if (not d['dir'].startswith(root) or not os.path.realpath(d['dir']).startswith(rr) or '..' in d['dir'].split(os.sep)
            or part not in d['dir'] or f'+epoch+{E}+' not in d['dir']):
        stop(f'{where}: run folder {d["dir"]} is not a {SB} folder with {part}')
    if artifacts:
        d['_ino'] = real_dir(d['dir'], where)
        ett_artifacts(d, where)
    return name, b, e


def load_ett(sha, artifacts=True):
    q20, order = qa20_rows()
    got, meta = {}, {}
    dirs = set()
    for i, d in enumerate(raw_lines('ett', SB)):
        name, b, e = ett_check(d, sha, order, f'{SB} row {i + 1}', artifacts)
        k = (name, d['ds'], d['pl'], d['seed'])
        if k in got:
            stop(f'{SB}: {k} twice')
        if d['dir'] in dirs or d.get('_ino', d['dir']) in dirs:
            stop(f'{SB}: run folder reused {d["dir"]}')
        dirs.add(d['dir'])
        dirs.add(d.get('_ino', d['dir']))
        got[k] = d
        meta[k] = (b, e)
    want = {(n, ds, pl, s) for n in COND for (ds, pl) in NEWC for s in SEEDS}
    if set(got) != want:
        stop(f'{SB}: {len(got)} rows; missing {sorted(want - set(got))[:4]} extra {sorted(set(got) - want)[:4]}')
    A = stored_a()
    for (ds, pl) in NEWC:                            # parameter counts: one per (model, cell); F8 = the rule (a) rows
        for n in COND:
            ps = {got[(n, ds, pl, s)]['params'] for s in SEEDS}
            if len(ps) != 1:
                stop(f'{SB}: params differ within {n} {ds} {pl}: {sorted(ps)}')
        pa = {A[(ds, pl, s)]['params'] for s in SEEDS}
        if pa != {got[('F8', ds, pl, '42')]['params']}:
            stop(f'{SB}: F8 {ds} {pl} params {got[("F8", ds, pl, "42")]["params"]} != rule (a) rows {sorted(pa)}')
    for (ds, pl) in OLD:                             # the 4 qa20 cells, seeds 42 / 7 / 2026
        for n in COND:
            for s in SEEDS:
                got[(n, ds, pl, s)] = q20[(n, ds, pl, s)]
                bb, vv, ee = q20[(n, ds, pl, s)]['best_epoch_val_epochs'].split(':')
                meta[(n, ds, pl, s)] = (int(bb), int(ee))
    return got, meta, A


GATE_DIR = {'G1': ('ETTh2', '+rd_pop_lif_memd_hwd10_pat2+seed42+', '+epoch+100+', '_wdx_hwd10',
                   {'patience': '2', 'val_per_epoch': '1', 'epoch': '100', 'seed': '42', 'data': 'ETTh2', 'pred_len': '96'}),
            'G2': ('ETTh1', '+rd_pop_lif_memd_hwd10+seed42+', '+epoch+50+', '_wdx_hwd10_vpe4',
                   {'patience': '10', 'val_per_epoch': '4', 'epoch': '50', 'seed': '42', 'data': 'ETTh1', 'pred_len': '96'})}


def gate_dir(g, a, ref, artifacts):
    """v2 (P2-5): name parts always; on disk (exists, no link, distinct from the stored folder), csv and logargs with artifacts"""
    ds, part, ep, end, la = GATE_DIR[g]
    p = a['dir']
    root = os.path.join(ROOTS['ett'], 'log', GE, ds, 'p96') + os.sep
    if not (os.path.isabs(p) and os.path.normpath(p) == p and p.startswith(root) and part in p and ep in p and p.endswith(end)):
        stop(f'gate {g}: run folder is not a normalised {GE}/{ds}/p96 folder with {part}, {ep} and ending {end}: {p}')
    if not artifacts:
        return None
    ino = real_dir(p, f'gate {g}')
    sp = ref['dir']
    if os.path.isdir(sp) and (os.stat(sp).st_dev, os.stat(sp).st_ino) == ino:
        stop(f'gate {g}: run folder is the stored folder on disk: {p}')
    ett_csvs(a, f'gate {g}', last=(g == 'G1'))
    args = read_logargs(os.path.join(p, 'logargs.txt'), f'gate {g}')
    for k, v in la.items():
        if args.get(k) != v:
            stop(f'gate {g}: logargs {k}={args.get(k)!r} (want {v})')
    return ino


def gate_check(sha, artifacts=True):
    q20, _ = qa20_rows()
    st_g1 = q20[('F8', 'ETTh2', '96', '42')]
    st_g2 = [d for d in raw_lines('ett', 'flif-v1-ett-hdrop0.1h96', STORED_ETT)
             if H01.is_g1(d)]
    if len(st_g2) != 1:
        stop(f'flif-v1-ett-hdrop0.1h96: {len(st_g2)} stored G2 rows (want 1)')
    st_g2 = st_g2[0]
    rows = raw_lines('ett', GE)
    if len(rows) != 2:
        stop(f'{GE}: {len(rows)} rows (want 2)')
    got = {}
    for d in rows:
        if d.get('cond') != COND['F8'] or d.get('seed') != '42' or 'sync' in d:
            stop(f'{GE}: not a gate row ({d.get("cond")} {d.get("ds")} {d.get("pl")} {d.get("seed")})')
        g = 'G1' if (d.get('ds'), d.get('pl'), d.get('patience'), d.get('vpe')) == ('ETTh2', '96', '2', '1') else \
            ('G2' if (d.get('ds'), d.get('pl'), d.get('vpe')) == ('ETTh1', '96', '4') and 'patience' not in d else None)
        if g is None or g in got:
            stop(f'{GE}: unexpected or repeated gate row {d.get("ds")} {d.get("pl")} patience={d.get("patience")} vpe={d.get("vpe")}')
        if d['sha'] != sha:
            stop(f'{GE} {g}: sha {d["sha"]} != {sha}')
        got[g] = d
    out, inos = [], {}
    for g, ref in (('G1', st_g1), ('G2', st_g2)):
        a = got[g]
        if a['_order'] != ref['_order']:
            stop(f'gate {g}: field order differs from the stored row')
        diff = [k for k in a['_order'] if k not in FREE and a[k] != ref[k]]
        if diff:
            stop(f'gate {g}: differs from the stored row in {diff}: ' + ', '.join(f'{k} {a[k]} vs {ref[k]}' for k in diff[:6]))
        root = os.path.join(ROOTS['ett'], 'log', GE) + os.sep
        if not a['dir'].startswith(root) or os.path.realpath(a['dir']) == os.path.realpath(ref['dir']):
            stop(f'gate {g}: run folder {a["dir"]} outside {GE} or the stored folder')
        inos[g] = gate_dir(g, a, ref, artifacts)
        out.append(f'gate {g} {a["ds"]} H96 seed 42: PASS ({len(a["_order"]) - len(FREE)} fields equal to the stored row, sha '
                   f'{ref["sha"]} -> {a["sha"]})')
    if got['G1']['dir'] == got['G2']['dir'] or (artifacts and inos['G1'] == inos['G2']):
        stop('gates share one run folder')
    return out


# ---------------------------------------------------------------- AD
def ad_stored():
    out = {}
    for su in STORED_AD:
        for d in raw_lines('ad', su, STORED_AD):
            c = d.get('cond')
            if c not in AD_NAME:
                continue
            k = (c, d['ds'], d['seed'])
            if AD_SRC.get((c, d['ds'])) != su or d['seed'] not in SEEDS:
                continue
            if k in out:
                stop(f'{su}: stored AD row {k} twice')
            out[k] = d
    want = {(c, ds, s) for c in AD_NAME for ds in ADS for s in SEEDS}
    if set(out) != want:
        stop(f'stored AD rows: {len(out)} (want 24); missing {sorted(want - set(out))[:4]}')
    return out


def ad_lastkeys(order):
    i, j = order.index('val_mse_best'), order.index('check')
    return ['last_' + k for k in order[i:j + 1] if not k.startswith(REL)]


def ad_check(d, ref, sha, where, artifacts=True):
    c, ds, s = d['cond'], d['ds'], d['seed']
    lk = ad_lastkeys(ref['_order'])
    j = ref['_order'].index('sha')
    want = ref['_order'][:j] + ['lastw'] + lk + ref['_order'][j:]
    if d['_order'] != want:
        stop(f'{where}: field order differs from stored row + lastw + last_* (missing {sorted(set(want) - set(d["_order"]))}, '
             f'extra {sorted(set(d["_order"]) - set(want))})')
    diff = [k for k in ref['_order'] if k not in FREE and d[k] != ref[k]]
    if diff:
        stop(f'{where}: AD reproduction check failed, best-weight fields differ from the stored row ({AD_SRC[(c, ds)]}) in {diff[:8]}: '
             + ', '.join(f'{k} {d[k]} vs {ref[k]}' for k in diff[:4]))
    if d['lastw'] != '1' or d['sha'] != sha or d['epochs'] != AD_E[ds] or d['patience'] != '3':
        stop(f'{where}: lastw / sha / epochs / patience = {d["lastw"]} / {d["sha"]} / {d["epochs"]} / {d["patience"]}')
    b, e = int(d['best_epoch']), int(d['epochs_run'])
    if not 0 <= b < e <= int(AD_E[ds]) or e != min(int(AD_E[ds]), b + 1 + 3):
        stop(f'{where}: best epoch {b} / epochs run {e} (want epochs_run = min(E, best + 4))')
    for k in AD_LAST_SAME:
        if d[f'last_{k}'] != d[k]:
            stop(f'{where}: last_{k}={d["last_" + k]} != {k}={d[k]}')
    if d['last_check'] != 'ok':
        stop(f'{where}: last_check={d["last_check"]}')
    i0, j0 = ref['_order'].index('val_mse_best'), ref['_order'].index('check')
    bkeys = ref['_order'][i0:j0 + 1]
    ad_fields(d, bkeys, '', where)                          # v2 P1-1: best weights
    ad_fields(d, [k[5:] for k in lk], 'last_', where)       # v2 P1-1: last weights
    for k in AD_EQ:
        x = Q20.fnum(d, f'last_{k}', where)
        if x < 0 or (k in AD_UNIT and x > 1):
            stop(f'{where}: last_{k}={d["last_" + k]} out of range')
        if not SIX.fullmatch(d[f'last_{k}']):
            stop(f'{where}: last_{k}={d["last_" + k]!r} is not printed with 6 decimals')
    if Q20.fnum(d, 'last_syn_energy_uJ', where) <= 0:
        stop(f'{where}: last_syn_energy_uJ <= 0')
    if b == e - 1 and any(d[f'last_{k}'] != d[k] for k in AD_EQ):
        stop(f'{where}: best epoch = last epoch but last != best values')
    part = f'+{c}_ep{AD_E[ds]}_pt3_lw+seed{s}+'
    root = os.path.join(ROOTS['ad'], 'log', SA, ds) + os.sep
    rr = os.path.realpath(root) + os.sep
    if (not d['dir'].startswith(root) or not os.path.realpath(d['dir']).startswith(rr) or '..' in d['dir'].split(os.sep)
            or part not in d['dir'] or f'+epoch+{AD_E[ds]}+' not in d['dir']):
        stop(f'{where}: run folder {d["dir"]} is not a {SA} folder with {part}')
    if artifacts:
        d['_ino'] = real_dir(d['dir'], where)
        bcsv = Q20.read_csv(os.path.join(d['dir'], 'log', 'final+result.csv'), where)
        lcsv = Q20.read_csv(os.path.join(d['dir'], 'log', 'last', 'final+result.csv'), where)
        if bcsv.get('weights') != 'best' or lcsv.get('weights') != 'last':
            stop(f'{where}: csv weights labels {bcsv.get("weights")} / {lcsv.get("weights")}')
        if list(bcsv) != ['weights'] + bkeys:                 # v2 P2-4: exact header and order
            stop(f'{where}: log/final+result.csv header differs from weights + the stored fields val_mse_best .. check')
        for k, v in bcsv.items():
            if k != 'weights' and d.get(k) != v:
                stop(f'{where}: log/final+result.csv {k}={v} != RESULT {d.get(k)}')
        if ['last_' + k for k in lcsv if k != 'weights'] != lk:
            stop(f'{where}: log/last/final+result.csv columns differ from the last_* fields')
        for k, v in lcsv.items():
            if k != 'weights' and d.get('last_' + k) != v:
                stop(f'{where}: log/last/final+result.csv {k}={v} != RESULT last_{k}={d.get("last_" + k)}')
        be = os.path.join(d['dir'], 'log', 'best_epoch.txt')     # v2 P2-4
        bt = open(be).read().split() if os.path.isfile(be) else None
        if bt != [d['best_epoch'], d['val_mse_best'], d['epochs_run']]:
            stop(f'{where}: log/best_epoch.txt {bt} != best_epoch / val_mse_best / epochs_run {d["best_epoch"]} {d["val_mse_best"]} '
                 f'{d["epochs_run"]}')
        for f in ('last+model.pt', 'best+model.pt', 'config.pt'):  # v2 P2-4: non-empty torch zip files
            zip_ok(os.path.join(d['dir'], 'model_state', f), where)
        args = read_logargs(os.path.join(d['dir'], 'logargs.txt'), where)
        for k, v in {'test_last': '1', 'patience': '3', 'epoch': AD_E[ds], 'seed': s, 'data': ds}.items():
            if args.get(k) != v:
                stop(f'{where}: logargs {k}={args.get(k)!r} (want {v})')
        sa = read_logargs(os.path.join(ref['dir'], 'logargs.txt'), f'{where} stored run')   # v2 P2-4: the stored run's logargs
        if set(args) != set(sa) | set(AD_ARGS_NEW):
            stop(f'{where}: logargs keys differ from the stored run + the registered new options (missing '
                 f'{sorted(set(sa) | set(AD_ARGS_NEW) - set(args))[:4]}, extra {sorted(set(args) - set(sa) - set(AD_ARGS_NEW))[:4]})')
        diff = [k for k in sa if k not in AD_ARGS_FREE and args[k] != sa[k]]
        diff += [k for k, v in AD_ARGS_NEW.items() if k not in sa and args[k] != v]
        if diff:
            stop(f'{where}: logargs differ from the stored run in {diff[:6]}: ' + ', '.join(f'{k} {args[k]!r}' for k in diff[:3]))


def load_ad(sha, artifacts=True):
    ref = ad_stored()
    got = {}
    dirs = set()
    for i, d in enumerate(raw_lines('ad', SA)):
        k = (d.get('cond'), d.get('ds'), d.get('seed'))
        if k not in ref:
            stop(f'{SA} row {i + 1}: unregistered run {k}')
        if k in got:
            stop(f'{SA}: {k} twice')
        if d.get('exp') != 'nsmt_flif_v1_ad':
            stop(f'{SA} row {i + 1}: exp={d.get("exp")}')
        ad_check(d, ref[k], sha, f'{SA} {k}', artifacts)
        if d['dir'] in dirs or d['dir'] == ref[k]['dir'] or d.get('_ino', d['dir']) in dirs:
            stop(f'{SA}: run folder reused {d["dir"]}')
        if artifacts and os.path.isdir(ref[k]['dir']) and (os.stat(ref[k]['dir']).st_dev, os.stat(ref[k]['dir']).st_ino) == d['_ino']:
            stop(f'{SA}: run folder is the stored folder on disk {d["dir"]}')
        dirs.add(d['dir'])
        dirs.add(d.get('_ino', d['dir']))
        got[k] = d
    if set(got) != set(ref):
        stop(f'{SA}: {len(got)} rows; missing {sorted(set(ref) - set(got))[:4]}')
    return got, ref


def ad_labels(xa, xb, ea, eb, need=8):
    n = len(xa)
    d = [a - b for a, b in zip(xa, xb)]
    md = sum(d) / n
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    v = 'better' if (md >= Decimal('0.01') and pos >= need) else ('worse' if (md <= Decimal('-0.01') and neg >= need)
                                                                   else 'no clear difference')
    ex = (sum(ea) / n) / (sum(eb) / n)
    acc = md >= Decimal('0.001')
    bar = 'pass' if (acc and ex <= Decimal('1.5')) else ('energy over' if acc else 'below')
    return {'verdict': v, 'bar': bar}, {'mean_d_pct': float(100 * md), 'pos': pos, 'neg': neg, 'n': n, 'need': need,
                                        'energy_ratio': float(ex), 'd_pct': [float(100 * x) for x in d]}


def ad_compare(A, B, keys, metric, ek):
    g = lambda X, k: [Q20.dec(X, q, k) for q in keys]  # noqa: E731
    xa, xb, ea, eb = g(A, metric), g(B, metric), g(A, ek), g(B, ek)
    lab, num = ad_labels(xa, xb, ea, eb)
    out = dict(lab)
    for sm in (1, -1):
        for se in (1, -1):
            c, _ = ad_labels([x + sm * H for x in xa], [x - sm * H for x in xb], [x + se * H for x in ea], [x - se * H for x in eb])
            for k in lab:
                if c[k] != lab[k]:
                    out[k] = f'withheld (rounding; nominal {lab[k]})'
    num.update(out)
    num['per_dataset_pct'] = {ds: float(100 * sum(Decimal(A[q][metric]) - Decimal(B[q][metric]) for q in keys if q[0] == ds) /
                                        sum(1 for q in keys if q[0] == ds)) for ds in ADS}
    return num


# ---------------------------------------------------------------- tables
def mean(v):
    return stt.mean(v)


def dmean(v):
    """exact mean of printed decimal strings (v2 P2-8)"""
    v = [Decimal(x) for x in v]
    return sum(v) / len(v)


def refs_dec():
    """the published rows as Decimal from the json text (v2 P2-8), pinned commit"""
    j = json.loads(H01.git_show(H01.REFS), parse_float=Decimal, parse_int=Decimal)['models']
    out = {m: {(ds, pl): tuple(Decimal(str(x)) for x in j[m]['rows'][f'{ds} {pl}']) for ds in DSS for pl in PL4} for m in H01.BASE}
    fl = H01.refs()
    if any(float(out[m][c][i]) != fl[m][c][i] for m in H01.BASE for c in out[m] for i in (0, 1)):
        stop('published rows: Decimal and float readings differ')
    return out


def spikf_energy_dec():
    out = {}
    for ds in DSS:
        for d in H01.csv.DictReader(H01.io.StringIO(H01.git_show(H01.SPIKF_E.format(ds)))):
            out[(d['ds'], d['pl'])] = Decimal(d['energy_uJ'])
    fl = H01.spikf_energy()
    if set(out) != set(fl) or any(float(out[k]) != fl[k] for k in fl):
        stop('SpikF energy: Decimal and float readings differ')
    return out


def ett_build(got, meta, A):
    ref, se = refs_dec(), spikf_energy_dec()
    cells = {}
    for ds in DSS:
        for pl in PL4:
            F = [got[('F8', ds, pl, s)] for s in SEEDS]
            D = [got[('D8', ds, pl, s)] for s in SEEDS]
            a = [A[(ds, pl, s)] for s in SEEDS]
            c = dict(mse=dmean(r['last_mse'] for r in F), mae=dmean(r['last_mae'] for r in F),
                     mse_sd=stt.stdev(float(r['last_mse']) for r in F), mae_sd=stt.stdev(float(r['last_mae']) for r in F),
                     energy=dmean(r['last_syn_energy_uJ'] for r in F), spikf_energy=se[(ds, pl)],
                     seeds_mse=[float(r['last_mse']) for r in F], seeds_mae=[float(r['last_mae']) for r in F],
                     a_mse=dmean(r['mse'] for r in a), a_mae=dmean(r['mae'] for r in a),
                     a_energy=dmean(r['syn_energy_uJ'] for r in a),
                     d8_mse=dmean(r['last_mse'] for r in D), d8_mae=dmean(r['last_mae'] for r in D),
                     d8_energy=dmean(r['last_syn_energy_uJ'] for r in D),
                     best_epoch=mean(meta[('F8', ds, pl, s)][0] for s in SEEDS), epochs=mean(meta[('F8', ds, pl, s)][1] for s in SEEDS),
                     d8_epochs=mean(meta[('D8', ds, pl, s)][1] for s in SEEDS),
                     a_epochs=mean(int(r['best_epoch_val_epochs'].split(':')[2]) for r in a),   # (a): best:val:epochs:step/steps
                     source='qa20 (stored)' if (ds, pl) in OLD else 'qa21 (new)')
            for i, x in enumerate(('mse', 'mae')):
                c[f'rank_{x}'] = 1 + sum(ref[m][(ds, pl)][i] < c[x] for m in H01.BASE)
                c[f'a_rank_{x}'] = 1 + sum(ref[m][(ds, pl)][i] < c[f'a_{x}'] for m in H01.BASE)
                c[f'rank_snn_{x}'] = 1 + sum(ref[m][(ds, pl)][i] < c[x] for m in H01.SNN)
            cells[f'{ds} {pl}'] = c
    dm = lambda v: sum(v) / len(v)  # noqa: E731  (exact for the Decimal cell values)
    m16 = {x: dm([c[x] for c in cells.values()]) for x in ('mse', 'mae', 'energy', 'a_mse', 'a_mae', 'a_energy', 'd8_mse', 'd8_mae')}
    avg = {ds: {x: dm([cells[f'{ds} {pl}'][x] for pl in PL4]) for x in ('mse', 'mae', 'a_mse', 'a_mae', 'd8_mse', 'd8_mae')}
           for ds in DSS}
    rows_ = {}
    T = Decimal('0.001')
    for m in H01.BASE:
        r16 = [dm([ref[m][(ds, pl)][i] for ds in DSS for pl in PL4]) for i in (0, 1)]
        mg = [r16[0] - m16['mse'], r16[1] - m16['mae']]
        mga = [r16[0] - m16['a_mse'], r16[1] - m16['a_mae']]
        rows_[m] = dict(mse=r16[0], mae=r16[1], margin=mg, line='pass' if mg[0] >= T and mg[1] >= T else 'fail',
                        a_margin=mga, a_line='pass' if mga[0] >= T and mga[1] >= T else 'fail',
                        lower_mse=sum(cells[f'{ds} {pl}']['mse'] < ref[m][(ds, pl)][0] for ds in DSS for pl in PL4),
                        lower_mae=sum(cells[f'{ds} {pl}']['mae'] < ref[m][(ds, pl)][1] for ds in DSS for pl in PL4),
                        a_lower_mse=sum(cells[f'{ds} {pl}']['a_mse'] < ref[m][(ds, pl)][0] for ds in DSS for pl in PL4),
                        a_lower_mae=sum(cells[f'{ds} {pl}']['a_mae'] < ref[m][(ds, pl)][1] for ds in DSS for pl in PL4),
                        avg={ds: [dm([ref[m][(ds, pl)][i] for pl in PL4]) for i in (0, 1)] for ds in DSS},
                        cells={f'{ds} {pl}': list(ref[m][(ds, pl)]) for ds in DSS for pl in PL4})
    e_ok = all(c['energy'] < c['spikf_energy'] for c in cells.values())
    T1 = dict(cells=cells, mean16=m16, avg=avg, rows=rows_, energy_rule='pass' if e_ok else 'fail',
              energy_x_spikf=m16['energy'] / dm(list(se.values())),
              all_rows='pass' if e_ok and all(r['line'] == 'pass' for r in rows_.values()) else 'fail',
              best_cells_mse=sum(c['rank_mse'] == 1 for c in cells.values()), best_cells_mae=sum(c['rank_mae'] == 1 for c in cells.values()),
              a_best_cells_mse=sum(c['a_rank_mse'] == 1 for c in cells.values()),
              a_best_cells_mae=sum(c['a_rank_mae'] == 1 for c in cells.values()),
              best_snn_cells_mse=sum(c['rank_snn_mse'] == 1 for c in cells.values()),
              best_snn_cells_mae=sum(c['rank_snn_mae'] == 1 for c in cells.values()))
    # C1 / C2
    keys = [(ds, pl, s) for ds in DSS for pl in PL4 for s in SEEDS]
    Fd = {k: got[('F8',) + k] for k in keys}
    Dd = {k: got[('D8',) + k] for k in keys}
    Ad = {k: {'last_mse': A[k]['mse'], 'last_mae': A[k]['mae'], 'last_syn_energy_uJ': A[k]['syn_energy_uJ'],
              'ds': k[0], 'pl': k[1]} for k in keys}
    C = {}
    for cname, X, Y in (('C1', Fd, Dd), ('C2', Fd, Ad)):
        x = Q20.compare(X, Y, keys)
        x = Q20.with_degen(x, X, Y, keys, 'last_mse', 'last_mae')
        # v2 P2-7: the collapse withholding on every split as well (no seed excluded)
        sp = lambda ks: Q20.with_degen(Q20.compare(X, Y, ks), X, Y, ks, 'last_mse', 'last_mae')  # noqa: E731
        x['per_dataset'] = {ds: sp([k for k in keys if k[0] == ds]) for ds in DSS}
        x['per_horizon'] = {pl: sp([k for k in keys if k[1] == pl]) for pl in PL4}
        C[cname] = x
    # report: the C1 comparison on the 12 new cells only and on the 4 qa20 cells only; the rule (a) ablation is not available for
    # all cells (only H720 was run with Spikformer(DE) under rule (a)), so none is computed here
    for nm, ks in (('C1_new12', [k for k in keys if (k[0], k[1]) in NEWC]), ('C1_qa20cells', [k for k in keys if (k[0], k[1]) in OLD])):
        C[nm] = Q20.with_degen(Q20.compare(Fd, Dd, ks), Fd, Dd, ks, 'last_mse', 'last_mae')
    return T1, C


def ad_build(got, ref):
    J = json.load(open(os.path.join(ROOTS['ad'], 'results', 'flif-v1-ad-dnnref.json')))['rows']
    R = json.load(open(os.path.join(ROOTS['ad'], 'results', 'flif-v1-ad-random.json')))
    T = {}
    for c in AD_NAME:
        rows = {ds: [got[(c, ds, s)] for s in SEEDS] for ds in ADS}
        T[c] = {w: {m: {ds: mean(float(r[p + m]) for r in rows[ds]) for ds in ADS}
                    for m in ('pa_f1', 'aucpr', 'syn_energy_uJ')}
                for w, p in (('last', 'last_'), ('best', ''))}
        for w in T[c]:
            for m in T[c][w]:
                T[c][w][m]['mean'] = mean(T[c][w][m][ds] for ds in ADS)
        T[c]['epochs'] = {ds: mean(int(r['epochs_run']) for r in rows[ds]) for ds in ADS}
        T[c]['best_epoch'] = {ds: mean(int(r['best_epoch']) for r in rows[ds]) for ds in ADS}
    dnn = {m: {**{ds: v[ds] / 100 for ds in ADS}, 'mean': mean(v[ds] for ds in ADS) / 100} for m, v in J.items()}
    rnd = {m: {**{ds: R[ds][m]['mean'] for ds in ADS}, 'mean': mean(R[ds][m]['mean'] for ds in ADS)} for m in ('pa_f1', 'aucpr')}
    keys = [(ds, s) for ds in ADS for s in SEEDS]
    P = {k: got[('rd_pop_lif_memd',) + k] for k in keys}
    S = {k: got[('spkall_lif',) + k] for k in keys}
    C = {}
    for m in ('aucpr', 'pa_f1'):
        C[f'C3 {m}'] = ad_compare(P, S, keys, f'last_{m}', 'last_syn_energy_uJ')
        C[f'C3 best {m}'] = ad_compare(P, S, keys, m, 'syn_energy_uJ')
        for c, X in (('rd_pop_lif_memd', P), ('spkall_lif', S)):
            L = {k: {'a': X[k][f'last_{m}'], 'b': X[k][m], 'ea': X[k]['last_syn_energy_uJ'], 'eb': X[k]['syn_energy_uJ']} for k in keys}
            C[f'C4 {c} {m}'] = ad_compare({k: {'v': L[k]['a'], 'e': L[k]['ea']} for k in keys},
                                          {k: {'v': L[k]['b'], 'e': L[k]['eb']} for k in keys}, keys, 'v', 'e')
    return dict(table=T, dnn=dnn, random=rnd), C


# ---------------------------------------------------------------- markdown
def f4(x):
    return f'{x:.4f}'


def f3(x):
    return f'{x:.3f}'


def pc(x):
    return f'{100 * x:.2f}'


def md(o):
    T1, C, AD, CA = o['T1'], o['ett_comparisons'], o['ad_tables'], o['ad_comparisons']
    L = [f'# qa21 / E23: main tables under rule (b) (generated by summarize_qa21.py judge {o.get("judge", "v1")}; sha {o["sha"]})', '',
         "Rule (b) = NSMT's per-dataset patience (ETT: ETTh1 3, ETTh2 2, ETTm1 3, ETTm2 2; AD 3), one validation per epoch and the "
         'test on the weights where training stopped (the original NSMT test path, traced 12-21); our training loop otherwise, not a '
         'replica of every original training detail. Rule (a) = our earlier rule (ETT: patience 10, 4 validations per epoch, '
         "best-validation weights; AD: patience 3, best-validation weights). Not adopted here: the choice is the user's.", '']
    L += [f'Gates: {g}' for g in o['gates']]
    L += [f'Checks: {x}' for x in o.get('checks', [])]
    L += [f'AD reproduction check: {o["ad_repro"]}', '']
    L += ['## T1. ETT main table under rule (b) (input 96; pop LIF (나), last weights, mean of seeds 42 / 7 / 2026)', '',
          '| cell | ours (b) mean ± std | ours (a) | ' + ' | '.join(H01.BASE) + ' | rank (b) MSE / MAE | rank (a) | energy (b) / (a) / SpikF (µJ) | epochs (b) / (a) | source of (b) |',
          '|---|---|---|' + '---|' * len(H01.BASE) + '---|---|---|---|---|']
    for ds in DSS:
        for pl in PL4:
            c = T1['cells'][f'{ds} {pl}']
            L.append(f"| {ds} {pl} | {f4(c['mse'])} ± {f4(c['mse_sd'])} / {f4(c['mae'])} ± {f4(c['mae_sd'])} | {f4(c['a_mse'])} / {f4(c['a_mae'])} | "
                     + ' | '.join(f"{f3(T1['rows'][m]['cells'][f'{ds} {pl}'][0])} / {f3(T1['rows'][m]['cells'][f'{ds} {pl}'][1])}" for m in H01.BASE)
                     + f" | {c['rank_mse']} / {c['rank_mae']} | {c['a_rank_mse']} / {c['a_rank_mae']} | {c['energy']:.2f} / {c['a_energy']:.2f} / "
                     f"{c['spikf_energy']:.1f} | {c['epochs']:.1f} / {c['a_epochs']:.1f} | {c['source']} |")
        a = T1['avg'][ds]
        L.append(f"| **{ds} Avg** | {f4(a['mse'])} / {f4(a['mae'])} | {f4(a['a_mse'])} / {f4(a['a_mae'])} | "
                 + ' | '.join(f"{f3(T1['rows'][m]['avg'][ds][0])} / {f3(T1['rows'][m]['avg'][ds][1])}" for m in H01.BASE) + ' | | | | | |')
    m = T1['mean16']
    L.append(f"| **16-cell mean** | {f4(m['mse'])} / {f4(m['mae'])} | {f4(m['a_mse'])} / {f4(m['a_mae'])} | "
             + ' | '.join(f"{T1['rows'][x]['mse']:.4f} / {T1['rows'][x]['mae']:.4f}" for x in H01.BASE)
             + f" | | | {m['energy']:.2f} / {m['a_energy']:.2f} | | |")
    L += ['', f"Best of 9 rows, rule (b): MSE {T1['best_cells_mse']} / 16 cells, MAE {T1['best_cells_mae']} / 16 (rule (a): "
          f"{T1['a_best_cells_mse']} / {T1['a_best_cells_mae']}); best among ours + 3 SNN rows (b): MSE {T1['best_snn_cells_mse']} / 16, "
          f"MAE {T1['best_snn_cells_mae']} / 16. Energy rule (ours below SpikF in every cell): {T1['energy_rule']}; 16-cell mean energy "
          f"{m['energy']:.2f} µJ = {T1['energy_x_spikf']:.4f} x SpikF.", '',
          '| row | 16-cell MSE / MAE | margin (b) row - ours | line (b) | cells ours lower (b) MSE / MAE | margin (a) | line (a) | cells lower (a) |',
          '|---|---|---|---|---|---|---|---|']
    for x in H01.BASE:
        r = T1['rows'][x]
        L.append(f"| {x} | {r['mse']:.4f} / {r['mae']:.4f} | {r['margin'][0]:+.5f} / {r['margin'][1]:+.5f} | {r['line']} | "
                 f"{r['lower_mse']} / {r['lower_mae']} | {r['a_margin'][0]:+.5f} / {r['a_margin'][1]:+.5f} | {r['a_line']} | "
                 f"{r['a_lower_mse']} / {r['a_lower_mae']} |")
    L += ['', f"All rows' line + energy rule (b): {T1['all_rows']}.", '',
          '## C1 / C2. ETT comparisons (48 pairs = 16 cells x 3 seeds; rule (b) values = last weights)', '',
          '| comparison | R (%) | A lower / higher (need) | verdict | margin MSE / MAE (B - A) | energy x | bar |', '|---|---|---|---|---|---|---|']
    names = {'C1': 'C1 F8 vs D8 (registered F8 / D8 structure comparison, rule (b); registered)',
             'C2': 'C2 F8 rule (b) vs F8 rule (a) (report for the choice)',
             'C1_new12': 'C1 on the 12 new cells only (report)', 'C1_qa20cells': 'C1 on the 4 qa20 cells, 3 seeds (report)'}
    for k in ('C1', 'C2', 'C1_new12', 'C1_qa20cells'):
        x = C[k]
        L.append(f"| {names[k]} | {x['R_pct']:+.3f} | {x['n_lower']} / {x['n_higher']} ({x['need']}) | {x['verdict']} | "
                 f"{x['mse_margin']:+.5f} / {x['mae_margin']:+.5f} | {x['energy_ratio']:.3f} | {x['bar']} |")
    for k in ('C1', 'C2'):
        L += ['', f'{names[k]}: per dataset and per horizon (12 pairs each, need 8; report)', '',
              '| part | R (%) | lower / higher | verdict | margin MSE / MAE | energy x | bar |', '|---|---|---|---|---|---|---|']
        for part, x in list(C[k]['per_dataset'].items()) + [(f'H{p}', v) for p, v in C[k]['per_horizon'].items()]:
            L.append(f"| {part} | {x['R_pct']:+.3f} | {x['n_lower']} / {x['n_higher']} | {x['verdict']} | {x['mse_margin']:+.5f} / "
                     f"{x['mae_margin']:+.5f} | {x['energy_ratio']:.3f} | {x['bar']} |")
    L += ['', '## T2. AD table under rule (b) (PA-F1 / AUC-PR %, mean of seeds 42 / 7 / 2026; NSMT epoch caps, patience 3)', '',
          '| row | weights | ' + ' | '.join(f'{ds} PA-F1' for ds in ADS) + ' | PA-F1 mean | AUC-PR mean | energy (µJ, mean) | epochs run (SMD / MSL / SMAP / PSM) |',
          '|---|---|' + '---|' * len(ADS) + '---|---|---|---|']
    for c in AD_NAME:
        for w in ('last', 'best'):
            t = AD['table'][c][w]
            lab = 'last (rule (b))' if w == 'last' else 'best validation (rule (a); = stored rows)'
            L.append(f"| {AD_NAME[c]} | {lab} | " + ' | '.join(pc(t['pa_f1'][ds]) for ds in ADS) + f" | {pc(t['pa_f1']['mean'])} | "
                     f"{pc(t['aucpr']['mean'])} | {t['syn_energy_uJ']['mean']:.2f} | "
                     + ' / '.join(f"{AD['table'][c]['epochs'][ds]:.1f}" for ds in ADS) + ' |')
    for x, v in AD['dnn'].items():
        L.append(f"| {x} | published | " + ' | '.join(pc(v[ds]) for ds in ADS) + f" | {pc(v['mean'])} | – | – | |")
    r = AD['random']
    L.append('| uniform random scores (5 draws; reference) | – | ' + ' | '.join(pc(r['pa_f1'][ds]) for ds in ADS)
             + f" | {pc(r['pa_f1']['mean'])} | {pc(r['aucpr']['mean'])} | – | |")
    L += ['', '| ' + ' | '.join(['row', 'weights'] + [f'{ds} AUC-PR' for ds in ADS]) + ' |', '|---|---|' + '---|' * len(ADS)]
    for c in AD_NAME:
        for w in ('last', 'best'):
            L.append(f"| {AD_NAME[c]} | {w} | " + ' | '.join(pc(AD['table'][c][w]['aucpr'][ds]) for ds in ADS) + ' |')
    L.append('| uniform random scores | – | ' + ' | '.join(pc(r['aucpr'][ds]) for ds in ADS) + ' |')
    L += ['', '## C3 / C4. AD comparisons (12 pairs; d in %p)', '',
          '| comparison | mean d | d > 0 / d < 0 (need 8) | verdict | energy x | bar | ' + ' | '.join(f'{ds} d' for ds in ADS) + ' |',
          '|---|---|---|---|---|---|' + '---|' * len(ADS)]
    nm = {'C3 aucpr': 'C3 pop LIF - Spikformer(DE), rule (b), AUC-PR (registered, main)',
          'C3 pa_f1': 'C3 pop LIF - Spikformer(DE), rule (b), PA-F1 (registered)',
          'C3 best aucpr': 'same, best weights (rule (a); = N26), AUC-PR', 'C3 best pa_f1': 'same, best weights (rule (a); = N26), PA-F1'}
    for c in AD_NAME:
        for m_ in ('aucpr', 'pa_f1'):
            nm[f'C4 {c} {m_}'] = f'C4 {AD_NAME[c]} last - best, {m_} (report)'
    for k, x in CA.items():
        L.append(f"| {nm[k]} | {x['mean_d_pct']:+.2f} | {x['pos']} / {x['neg']} | {x['verdict']} | {x['energy_ratio']:.3f} | {x['bar']} | "
                 + ' | '.join(f"{x['per_dataset_pct'][ds]:+.2f}" for ds in ADS) + ' |')
    rm = r['pa_f1']['mean']
    below = [f"{AD_NAME[c]} {w}" for c in AD_NAME for w in ('last', 'best') if AD['table'][c][w]['pa_f1']['mean'] < rm]
    below_ds = [f"{AD_NAME[c]} {w} {ds}" for c in AD_NAME for w in ('last', 'best') for ds in ADS
                if AD['table'][c][w]['pa_f1'][ds] < r['pa_f1'][ds]]
    L += ['', f"PA-F1 of uniform random scores (4-dataset mean {pc(rm)} %): our rows with a lower 4-dataset mean: "
          f"{', '.join(below) if below else 'none'}; per dataset lower: {', '.join(below_ds) if below_ds else 'none'}. "
          'PA-F1 alone does not rank AD detectors.', '',
          'Limits: one test split per dataset; seeds are training noise on a fixed test set; the published rows were trained by '
          'their authors under their own protocols (3-decimal ETT values, PA-F1 from TimesNet Table 15 / One Fits All Table 27); '
          'C1 compares the two registered structures (F8: Neocortex and its cross-attention query; D8: hippo SSA), not one '
          'component in isolation; energy is the syops synaptic estimate; run times (not tabulated) include the extra last-weight '
          'test and syops; AD validation windows overlap the training windows and the threshold uses train and test scores.', '']
    return '\n'.join(L)


def precheck():
    out = []
    qa20_rows()
    stored_a()
    ad_stored()
    for f, h in AD_REF.items():
        p = os.path.join(ROOTS['ad'], 'results', f)
        if sha_file(p) != h:
            stop(f'{p}: content differs from the file fixed at the qa21 registration')
    H01.refs()
    H01.spikf_energy()
    pinned_check()
    out.append('precheck: stored ETT (qa20 F8 / D8 40 rows, rule (a) 48 rows), stored AD (24 rows), AD references and the ETT '
               'published rows / SpikF energy read: PASS')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sha', required=True)
    ap.add_argument('--gate-only', action='store_true')
    ap.add_argument('--precheck', action='store_true')
    ap.add_argument('--no-artifacts', action='store_true')
    ap.add_argument('--root', default=None, help='folder holding forecasting/ and anomaly_detection/ (tests; or the run worktree)')
    ap.add_argument('--out', default=None, help='output folder (default <forecasting>/results/flif-v1-qa21)')
    a = ap.parse_args()
    if a.root:
        ROOTS['ett'] = os.path.join(a.root, 'forecasting')
        ROOTS['ad'] = os.path.join(a.root, 'anomaly_detection')
    checks = []
    try:
        if a.precheck:
            print('\n'.join(precheck()))
            return 0
        gates = gate_check(a.sha, not a.no_artifacts)
        if a.gate_only:
            print('\n'.join(gates))
            return 0
        pinned_check()
        checks.append(f'published rows / SpikF energy at {PIN[:9]} and the AD reference json: hashes PASS')
        if not a.no_artifacts:
            checks.append(data_check())
            checks.append(pool_check())
        got, meta, A = load_ett(a.sha, not a.no_artifacts)
        T1, C = ett_build(got, meta, A)
        adg, adr = load_ad(a.sha, not a.no_artifacts)
        AD, CA = ad_build(adg, adr)
    except Stop as e:
        print(f'STOP: {e}')
        return 1
    o = dict(sha=a.sha, tag=TAG, judge='v2 (Codex AJ corrections)', gates=gates, checks=checks,
             ad_repro=f'PASS (24 / 24 rows: best-weight fields equal the stored rows)',
             T1=T1, ett_comparisons=C, ad_tables=AD, ad_comparisons=CA)
    od = a.out or os.path.join(ROOTS['ett'], 'results', OUTN)
    os.makedirs(od, exist_ok=True)
    text = md(o)
    open(os.path.join(od, 'summary.md'), 'w').write(text)
    json.dump(o, open(os.path.join(od, 'decision.json'), 'w'), indent=1, default=str)
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
