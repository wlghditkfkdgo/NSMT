"""MODI 2026-12-27 (qa36 / E38; pre-registered in docs/MODI_PROJECT_LOG.md): command check of the qa36 job table, nothing trained.

usage (from NSMT/): python -I -B nsmt_flif_v1/classification/scripts/check_qa36_cmd.py <manifest.json>
  k1  every training line the manifest derives from (F / S / M / D at the 5 MIT-BIH cells, F on ETTh1 / ETTm1; 3 seeds) is produced
      identically by the current runners and by the runners of the reference commits (MIT-BIH: QA15 6de61f99b, ETT: QA21 d717b462c;
      git archive, read only); tree prefixes normalised
  k2  every manifest argv = edit(the captured line): MIT-BIH without '--test', '--val_only 1' (+ the rr options) before '--tag', the
      placeholders for the log root and the data folders; nothing else differs
  k3  twins: every rr job = its F twin (same cell / dataset and seed) + exactly '--rr_mode m --rr_r r --rr_alpha 0.25'
  k4  the table: 93 jobs, the registered counts per task / condition, seeds 42 / 7 / 2026 each, distinct ids, the gates, the
      registered analyses, the QA15 / QA21 overlap flags (MIT-BIH c16s8 F, c8s8 and c32s8 F / S / M / D; ETT F)
  k5  the training parser reads every manifest argv (placeholders filled) without an unknown option; the effective options have
      val_only 1, test False (MIT-BIH), mitbih_val True (MIT-BIH), the registered rr options, patch / stride / lpad and seed; for every
      QA15 / QA21 overlap job, the effective options equal the stored run's model_state/config.pt apart from paths, the qa36 options
      (val_only, rr_*; at their defaults for F / S / M / D) and run-time fields written after training
  k6  (v2, Codex CC-13) F / fb / nou / inj: the effective neuron settings of F's form that retrieval.check_model also requires
      (v3, correction 2, CE-07: + attn_scale_mult 1.0 and val_per_epoch 1; k5a: every job attn_scale_mult 1.0, val_per_epoch 1,
      ETT token_step / token_pad / token_lpad 0 and features M)
      (neuron_all lif, neo_neuron pop_lif, neo_where both, neo_init zero, fixed Neocortex time constants, neo_res ms, readout memd);
      v2b (CD-12): also neo_grad 1.0, hippo_T 4, 2 Neocortex layers, 1 hippocampus block, neo_dh 0, hippo_xattn query, ssa_pe 0, iand,
      no hippo_ssa / neo_memoryless / neo_shuffle
Prints PASS / FAIL per check and 'ALL PASS' (exit 0) or 'FAILED n' (exit 1).
"""
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qa36_jobs as QJ                                                # noqa: E402
import qa36_driver as drv                                             # noqa: E402

BASE = {'mitbih': '6de61f99b', 'ett': 'd717b462c'}
RES = []


def rec(name, ok, msg=''):
    RES.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'} {name}{(' -- ' + msg) if msg else ''}", flush=True)


def norm(argv, tree):
    return [x.replace(tree, '<TREE>') for x in argv]


def base_tree(commit, tmp):
    d = os.path.join(tmp, commit)
    os.makedirs(d)
    top = subprocess.run(['git', 'rev-parse', '--show-toplevel'], cwd=QJ.NSMT, stdout=subprocess.PIPE, text=True, check=True).stdout.strip()
    data = subprocess.run(['git', '-C', top, 'archive', commit, 'NSMT/scripts', 'NSMT/nsmt_flif_v1/classification/scripts',
                           'NSMT/nsmt_flif_v1/forecasting/scripts'], stdout=subprocess.PIPE, check=True).stdout
    tarfile.open(fileobj=io.BytesIO(data)).extractall(d)
    return os.path.join(d, 'NSMT')


def capture_in(tree, env_line, runner, args, tmp):
    old = QJ.NSMT
    QJ.NSMT = tree
    try:
        return QJ.capture(env_line, runner, args, tmp)
    finally:
        QJ.NSMT = old


def parse(j, argv):
    """the training parser on argv (placeholders filled) -> the effective options (dict)."""
    import importlib
    cdir = os.path.join(QJ.NSMT, 'nsmt_flif_v1', 'classification')
    if cdir not in sys.path:
        sys.path.insert(0, cdir)
    old = sys.argv
    sys.argv = list(argv)
    try:
        import config
        if j['task'] == 'ett':
            tf = importlib.import_module('train_forecast')
            fc = tf.split_args()
            cfg = config.parse_arguments()
            a = config.Config(); a.set_args(cfg)
            for k, v in vars(fc).items():
                setattr(a, k, v)
            a.num_classes, a.num_channels = 1, 1                      # as train_forecast.main does after parsing
        else:
            cfg = config.parse_arguments()
            a = config.Config(); a.set_args(cfg)
    finally:
        sys.argv = old
    return {k: v for k, v in vars(a).items()}


SKIP = {'log_dir', 'save_log_path', 'save_model_state_path', 'save_result_path', 'root_path', 'device', 'model_params', 'saved_epoch', 'best_epoch',
        'best_val_loss', 'epochs_run', 'val_only', 'rr_mode', 'rr_r', 'rr_alpha', 'test', 'time', 'date', 'save_path', 'log_path'}


def main():
    man = json.load(open(sys.argv[1]))
    jobs = man['jobs']
    byid = {j['id']: j for j in jobs}
    ph = man['placeholders']
    # k4
    cnt = {}
    for j in jobs:
        cnt[f"{j['task']}/{j['cond']}"] = cnt.get(f"{j['task']}/{j['cond']}", 0) + 1
    want = {'ett/F': 6, 'ett/fb': 6, 'ett/inj': 6, 'ett/nou': 6, 'mitbih/D': 15, 'mitbih/F': 15, 'mitbih/M': 15, 'mitbih/S': 15,
            'mitbih/fb': 3, 'mitbih/inj': 3, 'mitbih/nou': 3}
    seeds_ok = all(sorted(j['seed'] for j in jobs if (j['task'], j['cond'], j['cell'], j['dataset']) == key) == [7, 42, 2026]
                   for key in {(j['task'], j['cond'], j['cell'], j['dataset']) for j in jobs})
    an_ok = all(j['analyses'] == QJ.ANALYSES[(j['task'], j['cond'])] + (',zeroshot' if j['task'] == 'mitbih' and j['cond'] == 'F'
                                                                          and j['cell'] in QJ.ZEROSHOT_MIT else '') for j in jobs)
    ov_ok = all(bool(j.get('qa15_same')) == (j['task'] == 'mitbih' and (j['cell'], j['cond']) in QJ.QA15_SAME) for j in jobs) and \
        all(bool(j.get('qa21_same')) == (j['task'] == 'ett' and j['cond'] == 'F') for j in jobs)
    gates_ok = sorted(j['id'] for j in jobs if j.get('gate')) == sorted(QJ.GATES) and man['gates'] == list(QJ.GATES)
    rec('k4 job table', len(jobs) == 93 and cnt == want and len(byid) == 93 and seeds_ok and an_ok and ov_ok and gates_ok,
        f'{len(jobs)} jobs {cnt}; seeds {seeds_ok} analyses {an_ok} overlap flags {ov_ok} gates {gates_ok}')
    with tempfile.TemporaryDirectory(prefix='qa36cmd.') as tmp:
        trees = {k: base_tree(c, tmp) for k, c in BASE.items()}
        cur = {}
        n_same = n_all = 0
        bad = []
        for cell, P, S, L, ntok in QJ.CELLS:
            for k, cond in QJ.MIT_COND.items():
                for s in QJ.SEEDS:
                    env = f'COND={cond} PATCH={P} STRIDE={S}' + (f' LPAD={L}' if L else '') + ' VAL=1 SUITE=flif-v1-mitbih-qa36cap'
                    a1 = capture_in(QJ.NSMT, env, QJ.RM, [s, 0], tmp)
                    a0 = capture_in(trees['mitbih'], env, QJ.RM, [s, 0], tmp)
                    n_all += 1
                    same = norm(a1, QJ.NSMT) == norm(a0, trees['mitbih'])
                    n_same += same
                    if not same:
                        bad.append((cell, k, s))
                    cur[('mitbih', cell, k, s)] = a1
        for ds in QJ.ETT_DS:
            for s in QJ.SEEDS:
                env = QJ.ETT_ENV + ' SUITE=flif-v1-ett-qa36cap'
                a1 = capture_in(QJ.NSMT, env, QJ.RD, [ds, 96, s, 0], tmp)
                a0 = capture_in(trees['ett'], env, QJ.RD, [ds, 96, s, 0], tmp)
                n_all += 1
                same = norm(a1, QJ.NSMT) == norm(a0, trees['ett'])
                n_same += same
                if not same:
                    bad.append((ds, s))
                cur[('ett', ds, 'F', s)] = a1
        rec('k1 current runners = reference-commit runners (MIT-BIH QA15 6de61f99b, ETT QA21 d717b462c)', n_same == n_all and n_all == 66,
            f'{n_same} / {n_all} identical; differing {bad[:4]}')
    # k2 / k3
    k2bad, k3bad = [], []
    for j in jobs:
        rr = None if j['cond'] in ('F', 'S', 'M', 'D') else j['cond']
        key = ('mitbih', j['cell'], 'F' if rr else j['cond'], j['seed']) if j['task'] == 'mitbih' else ('ett', j['dataset'], 'F', j['seed'])
        if QJ.edit_argv(cur[key], j['task'], rr) != j['argv']:
            k2bad.append(j['id'])
        if rr:
            tw = byid[j['id'].replace(f'-{rr}-', '-F-')]
            t = tw['argv'].index('--tag')
            if j['argv'] != tw['argv'][:t] + QJ.RR[rr] + tw['argv'][t:]:
                k3bad.append(j['id'])
    rec('k2 manifest argv = edit(captured line)', not k2bad, f'differing {k2bad[:5]}')
    rec('k3 rr twins = F + the rr options only', not k3bad, f'differing {k3bad[:5]}')
    # k5
    import torch
    k5bad, cmp_bad, n_cmp = [], [], 0
    k6bad, n6 = [], 0
    K6 = dict(neuron_all='lif', neo_neuron='pop_lif', neo_where='both', neo_init='zero', neo_learn_tau=0, neo_tau_eps='none',
              neo_res='ms', neo_readout='memd',
              # MODI 2026-12-27 (Codex audit CD-12): the rest of F's form (query-form dual path, one hippocampus block, T_h 4,
              # 2 Neocortex layers, neo_grad 1.0, no DH-SNN, no relative position bias, iand)
              neo_grad=1.0, hippo_T=4, time_num_layers=2, num_layers=1, neo_dh=0, hippo_xattn=True, hippo_xattn_mode='query', ssa_pe=0,
              res_mode='iand', hippo_ssa=False, neo_memoryless=False, neo_shuffle=False,
              # MODI 2026-12-27 (correction 2, Codex audit CE-07): the stored attention scale and one validation per epoch
              attn_scale_mult=1.0, val_per_epoch=1)
    ltmp = tempfile.mkdtemp(prefix='qa36cmd_log.')                    # Config.set_args creates the run folders (removed below)
    for j in jobs:
        argv = [x.replace('{LOG}', os.path.join(ltmp, j['id'])).replace('{MITDATA}', ph['{MITDATA}']).replace('{ETTDATA}', ph['{ETTDATA}'])
                for x in j['argv']]
        try:
            o = parse(j, argv)
        except SystemExit as e:
            k5bad.append((j['id'], f'parser exit {e}'))
            continue
        rr = None if j['cond'] in ('F', 'S', 'M', 'D') else j['cond']
        exp = dict(val_only=1, rr_mode=rr or 'none', rr_r=int(QJ.RR[rr][3]) if rr else 1, rr_alpha=0.25, seed=j['seed'], patch_size=j['patch'])
        if j['task'] == 'mitbih':
            exp.update(test=False, mitbih_val=True, token_step=j['stride'], token_lpad=j['lpad'] or 0, epoch=30)
        else:                                                          # correction 2 (CE-07): no token-grid options for ETT
            exp.update(epoch=50, patience=3, pred_len=96, seq_len=96, token_step=0, token_pad=0, token_lpad=0, features='M')
        exp.update(attn_scale_mult=1.0, val_per_epoch=1)
        wrong = {k: (o.get(k), v) for k, v in exp.items() if o.get(k) != v}
        if wrong:
            k5bad.append((j['id'], wrong))
        if j['cond'] in ('F', 'fb', 'nou', 'inj'):                     # k6 (CC-13)
            n6 += 1
            w6 = {k: (o.get(k), v) for k, v in K6.items() if o.get(k) != v}
            if w6:
                k6bad.append((j['id'], w6))
        if j.get('qa15_same') or j.get('qa21_same'):
            sd = drv.stored_dir(j)
            if sd in (None, 'AMBIGUOUS'):
                cmp_bad.append((j['id'], f'stored run {sd}'))
                continue
            st = torch.load(os.path.join(sd, 'model_state', 'config.pt'), map_location='cpu')
            n_cmp += 1
            diff = {k: (repr(o[k])[:40], repr(st[k])[:40]) for k in set(o) & set(st) if k not in SKIP and repr(o[k]) != repr(st[k])}
            new = {k: o[k] for k in set(o) - set(st) if k not in SKIP}
            if diff:
                cmp_bad.append((j['id'], diff))
            j['_new_keys'] = sorted(new)
            off = {k: v for k, v in new.items() if v not in (None, False, 0, 0.0, 'none', '')}
            if off:
                cmp_bad.append((j['id'], f'options added since the reference commit not at an off value: {off}'))
    import shutil
    shutil.rmtree(ltmp)
    rec('k5a parser reads every line; registered effective options', not k5bad, f'{k5bad[:3]}')
    nk = sorted({k for j in jobs for k in j.get('_new_keys', [])})
    rec('k5b QA15 / QA21 overlap jobs: effective options = the stored config.pt (paths, qa36 options and run-time fields aside)',
        not cmp_bad and n_cmp == 33, f'{n_cmp} compared; differing {cmp_bad[:3]}; keys not in the stored configs: {nk}')
    n6w = sum(1 for j in jobs if j['cond'] in ('F', 'fb', 'nou', 'inj'))
    rec("k6 F / fb / nou / inj: the neuron settings of F's form (CC-13)", not k6bad and n6 == n6w and n6 > 0,
        f'{n6} / {n6w} jobs; differing {k6bad[:3]}')
    nf = sum(1 for ok in RES if not ok)
    print('ALL PASS' if nf == 0 else f'FAILED {nf}')
    sys.exit(0 if nf == 0 else 1)


if __name__ == '__main__':
    main()
