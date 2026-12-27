"""MODI 2026-12-28 (qa36 / E38, correction 3 after Codex audit CF): the judge (summarize_qa36.py with the real completion checks of
qa36_driver.py and the re-evaluation rules of qa36_reeval.py) against the independent recomputation (recompute_qa36.py) on complete
planted raw files of all 93 registered jobs. No real run, data row or stored result is read: every metric is random (fixed seed), the
stored QA15 / QA21 histories are planted copies, and only the git heads of the planted checkouts are replaced.

Why: Codex CF-02 found that the recomputation excluded every normal fb / nou job. Unit tests of single functions had not shown it.

scenarios (each: both sides use the same jobs, no difference in any value or reading):
  1 all 93 jobs normal (some ETT fb / nou jobs FAILED by the v2b energy check with a firing rate above 1 = re-certified): 93 used,
    58 prediction units, the blind certification 69 / 69 and 24 / 24 on both sides
  2 one reproduction line differs from the stored history in one byte: every verdict withheld on both sides, no prediction score
  3 one MIT-BIH job with a final re-evaluation failure hidden behind a later success (CF-01), one ETT job whose energy items do not
    match (CF-12): both sides exclude the same two jobs
  4 zero ETT denominators (CF-06): withheld on both sides, no exception
  5 a changed verdict / number / used job in decision.json: the recomputation reports the difference, exits 1 and gives no score
usage: python -I -B nsmt_flif_v1/classification/scripts/test_qa36_e2e.py   -> 'ALL PASS n' (exit 0) or 'FAILED n'"""
import contextlib
import copy
import io
import json
import os
import random
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qa36_driver as drv                                             # noqa: E402
import qa36_reeval as rv                                              # noqa: E402
import recompute_qa36 as RC                                           # noqa: E402
import summarize_qa36 as J                                            # noqa: E402

N = [0, 0]
MAN = os.path.realpath(os.path.join(HERE, '..', 'results', 'flif-v1-qa36', 'qa36_manifest.json'))
man = json.load(open(MAN))
TM, TT, C4 = '29956f7e8ed1656d6bea3824987c20a0bca099f4', 'bc4aa3939bd9059bd216665a25864281b537575e', 'c4' * 20
TOP_V2 = ('eval_version', 'job', 'source', 'manifest_sha', 'eval_sha', 'trained_depth', 'seed', 'data_read', 'val_result_files', 'reeval')
E_WHY = {k: f'{k}: missing fields / samples / non-finite / non-positive / params' for k in ('energy', 'energy_r0')}


def t(name, got, want):
    ok = got == want
    N[0 if ok else 1] += 1
    if not ok:
        print(f'FAIL {name}: got {got!r}, want {want!r}')


def w(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(obj if isinstance(obj, str) else json.dumps(obj))


# ------------------------------------------------------------------------------------------------ planted values
def rconf(g, err):
    """a confusion matrix with the registered class counts and about err errors per class sample."""
    C = drv.VAL_CLASS_COUNTS
    m = [[0] * 5 for _ in range(5)]
    for c in range(5):
        k = min(C[c], int(C[c] * err * g.uniform(0.5, 1.5)) + g.randint(0, 3))
        for _ in range(k):
            m[c][g.choice([x for x in range(5) if x != c])] += 1
        m[c][c] = C[c] - sum(m[c])
    return m


def metric(cf):
    f1c, acc = drv.per_class(cf)
    return dict(f1=drv.f1_from_conf(cf), f1_c=f1c, acc_c=acc, tot_acc=sum(cf[i][i] for i in range(5)) / drv.VAL_N, n=drv.VAL_N, conf=cf)


def energy(g, n, scale, rate, cond, params):
    ac, mac = scale * g.uniform(1.8e6, 2.2e6), g.uniform(2.8e5, 3.2e5)
    nr = {k: g.uniform(0.1, 1.) for k in drv.NEURON_KEYS}
    if cond == 'D':
        nr['rho_neo'] = 'None'
    return dict(total_op=ac + mac, ac_op=ac, mac_op=mac, params=float(params), syops_firing_rate=rate,
                syn_energy_uJ=(0.9 * 1e-12 * ac + 4.6 * 1e-12 * mac) / 1e-6, n_samples=n, neuron=nr)


def evaluation(g, j, run, base, over=(), zero=False):
    """a complete v2 evaluation of job j (base = its base metric); over: the energy items with a firing rate above 1."""
    mode, r, al, depth = drv.rr_expect(j)
    mit, cond = j['task'] == 'mitbih', j['cond']
    ns = drv.VAL_N if mit else drv.ETT_WINDOWS[j['dataset']]
    if mit:
        near = lambda: metric(rconf(g, 0.02))                          # noqa: E731
    else:
        near = lambda: dict(mse=0. if zero else base['mse'] * g.uniform(0.95, 1.05), mae=base['mae'] * g.uniform(0.95, 1.05), n=base['n'])   # noqa: E731
    params = 100000 + 7 * j['n_tokens'] + len(cond)
    an = j['analyses'].split(',')
    ev = dict(eval_version='v2', job=j['id'], source=C4 if mit else TT, manifest_sha=drv.REG_MANIFEST_SHA, eval_sha=drv.REG_EVAL_SHA,
              run=os.path.realpath(run), task='mitbih' if mit else 'ett', rr_mode=mode, rr_r=r, rr_alpha=al, trained_depth=depth,
              seed=j['seed'], data_read=None, n_tokens=j['n_tokens'], params=params, analyses=an, val_split='planted',
              base=dict(base, self_check_equal=(None if cond == 'D' else True)))
    sc = dict(F=1., S=1.01, M=.93, D=.75, fb=1.2, nou=1.1, inj=1.05)[cond]
    if 'energy' in an:
        ev['energy'] = energy(g, ns, sc, 1.2 if 'energy' in over else g.uniform(0.05, 0.3), cond, params)
        if mode in ('fb', 'nou'):
            ev['energy_r0'] = energy(g, ns, 1., 1.1 if 'energy_r0' in over else g.uniform(0.05, 0.3), cond, params)
    if 'rsweep' in an:
        ev['rsweep'] = {str(q): (dict(ev['base']) if q == depth else near()) for q in range(6)}
    if 'zeroshot' in an:
        ev['zeroshot_fb'] = {str(q): near() for q in range(1, 6)}
    if 'events' in an:
        rows = int(drv.argv_last(j['argv'], '--hippo_T')) * ns * (1 if mit else 7) * int(drv.argv_last(j['argv'], '-nh')) * j['n_tokens']
        nA, nB = (0 if g.random() < 0.7 else g.randint(1, 9)), g.randint(5, 50)
        cnt = dict(rows=rows, eligible=nA + nB + g.randint(100, 900), A=nA, B=nB, rows_with_A=min(nA, 3), rows_with_B=min(nB, 4), A_nz=nA, B_nz=nB)
        e = dict(counts=cnt, base=copy.deepcopy(base), ctl_mass={}, current={},
                 change=dict(mem_rel=g.random(), score_rel=g.random(), feedback_rms=g.random(), U_rms=1. + g.random()))
        for kd, n in (('A', nA), ('B', nB)):
            tot = n * 0.25
            e[f'restore_{kd}'] = near() if n else copy.deepcopy(base)
            e[f'ctl_{kd}'] = {str(q): (near() if n else copy.deepcopy(base)) for q in range(3)}
            for q in range(3):
                e['ctl_mass'][f'{kd}{q}'] = dict(applied_abs=tot, total_abs=tot, applied_n=n, total_n=n)
            e['current'][kd] = dict(restore_abs=tot, restore_rel=0.01 * bool(n), ctl_rel={str(q): 0.02 * bool(n) for q in range(3)})
        ev['events'] = e
    if 'dep' in an:
        n_pre, z = j['n_tokens'] // 2, cond == 'M'
        ev['dep'] = dict(n_tokens=j['n_tokens'], n_pre=n_pre, base=copy.deepcopy(base), perms=[
            dict(perm=p, metric=copy.deepcopy(base) if z else near(), **{k: 0. if z else g.random() for k in ('mem_rel', 'score_rel', 'attn_rel')},
                 **({'flip': 0. if z else 0.1 * g.random()} if mit else {})) for p in drv.reg_perms(n_pre)])
    if mit and 'energy' in an:
        ev['val_result_files'] = 'identical'
    if not mit:
        rows, d0, d1 = drv.ETT_READS[j['dataset']][1]
        b = drv.ETT_BYTES[j['dataset']][1]
        ev['data_read'] = [dict(path=os.path.join(drv.REG_ETT_ROOT, j['dataset'] + '.csv'), rows=rows, bytes=b, rchar=b, first_date=d0, last_date=d1)]
        ev['val_result_files'] = 'written'
    ev.update(time_s=g.uniform(50, 90), reeval=int(mit))
    return ev


def first_version(ev, g):
    """the first evaluation (the registered v1 code): without the fields its second version added (written out here again)."""
    o = {k: copy.deepcopy(v) for k, v in ev.items() if k not in TOP_V2}
    if 'events' in o:
        o['events'].pop('current')
        for k in ('A_nz', 'B_nz'):
            o['events']['counts'].pop(k)
    o['time_s'] = g.uniform(50, 90)
    return o


def config(j, argv):
    mode, r, al, _ = drv.rr_expect(j)
    c = dict(seed=j['seed'], val_only=1, rr_mode=mode, rr_r=r, rr_alpha=al, patch_size=j['patch'], neo_shuffle=j['cond'] == 'S',
             neo_memoryless=j['cond'] == 'M', hippo_ssa=j['cond'] == 'D', neo_dh=0, val_per_epoch=1, attn_scale_mult=1.0,
             hippo_T=int(drv.argv_last(argv, '--hippo_T')), num_heads=int(drv.argv_last(argv, '-nh')), root_path=drv.argv_last(argv, '--root_path'))
    if j['task'] == 'mitbih':
        c.update(mitbih_val=1, test=0, token_step=j['stride'], token_lpad=j['lpad'] or 0, token_pad=1, data='UEA', data_path='ECG', seq_len=187)
    else:
        c.update(data=j['dataset'], data_path=j['dataset'] + '.csv', seq_len=96, pred_len=96, token_step=0, token_pad=0, token_lpad=0, features='M')
    return c


def plant(root, seed=36, over=None, zero=()):
    """all 93 jobs below root; over: {ETT job id: energy items above 1} (FAILED by the v2b driver); zero: ETT job ids with a zero MSE."""
    import torch
    g, over = random.Random(seed), over or {}
    P = {k: os.path.join(root, k) for k in ('nsmt_m', 'nsmt_e', 'nsmt_r', 'state_m', 'state_e', 'reeval', 'st15', 'st21')}
    for v in P.values():
        os.makedirs(v)
    for k in ('nsmt_e', 'nsmt_r'):
        os.makedirs(os.path.join(P[k], 'nsmt_flif_v1', 'classification'))
        shutil.copy(drv.EVAL, os.path.join(P[k], 'nsmt_flif_v1', 'classification', 'eval_qa36.py'))
    for j in man['jobs']:
        mit = j['task'] == 'mitbih'
        nsmt, state = P['nsmt_m' if mit else 'nsmt_e'], P['state_m' if mit else 'state_e']
        lr = os.path.join(nsmt, drv.SUITE[j['task']], j['id'], 'a1')
        run, jd = os.path.join(lr, 'MITBIH' if mit else j['dataset'], 'run'), os.path.join(state, 'jobs', j['id'])
        att = os.path.join(jd, 'a1')
        argv = drv.fill_argv(man, j, lr)
        w(os.path.join(att, 'cmd.json'), dict(cwd=os.path.join(nsmt, 'nsmt_flif_v1', 'classification' if mit else 'forecasting'), source=TM if mit else TT))
        for f in ('train.rc', 'eval.rc'):
            w(os.path.join(att, f), '0\n')
        w(os.path.join(att, 'run_dir.txt'), run + '\n')
        os.makedirs(os.path.join(run, 'model_state'))
        torch.save(config(j, argv), os.path.join(run, 'model_state', 'config.pt'))
        w(os.path.join(run, 'model_state', 'best+model.pt'), 'planted')
        start = dict(mode='val_only', argv=argv, seed=j['seed'], epochs=30 if mit else 50)
        end = dict(mode='val_only', weights=os.path.join(run, 'model_state', 'best+model.pt'))
        if mit:
            err = dict(F=.018, S=.020, M=.021, D=.022, fb=.018, nou=.024, inj=.019)[j['cond']]
            cf = [rconf(g, err) for _ in range(30)]
            f1 = [f'{drv.f1_from_conf(c):.6f}' for c in cf]
            csv_ = 'epoch,train_loss,val_f1\n' + ''.join(f'{e},{g.random():.6f},{f1[e]}\n' for e in range(30))
            w(os.path.join(att, 'train.stdout'), ''.join('[CONFUSION] ' + ' | '.join(' '.join(map(str, r)) for r in c) + '\n' for c in cf))
            end['epochs_run'] = 30
            ec = copy.deepcopy(cf[-1])
            if g.random() < 0.3:                                       # the evaluation may differ by single samples (float batching)
                ec[0][0] -= 1; ec[0][1] += 1
            ev = evaluation(g, j, run, metric(ec))
            w(os.path.join(run, 'log', 'final+result.csv'), f'dataset,f1\nMITBIH,{ev["base"]["f1"]!r}\n')
            w(os.path.join(run, 'log', 'full_precision.json'), dict(split='val', base=ev['base']))
            w(os.path.join(att, 'eval.json'), first_version(ev, g))
            w(os.path.join(att, 'check.json'), dict(ok=True))
            d = os.path.join(P['reeval'], j['id'], 'r1')
            w(os.path.join(d, 'eval.json'), ev)
            w(os.path.join(d, 'eval.rc'), '0\n')
            if rv.do_compare(att, d):
                raise SystemExit(f'planted {j["id"]}: the first evaluation and the re-evaluation disagree')
        else:
            n, vals = drv.ETT_WINDOWS[j['dataset']] * 96 * 7, []
            while True:                                                # a validation history that the registered rule ends
                vals.append(0.5 + 0.2 * 0.7 ** len(vals) + g.uniform(-0.01, 0.01))
                n_rule, be, stopped, tr = drv.replay_stop(vals, 3, 50)
                if stopped or len(vals) == 50:
                    break
            H = [dict(epoch=e, val_l1=v, val_mse=v * 0.9, val_mae=v * 1.1, train_l1=v * 0.8, lr=1e-3 * 0.9 ** e, best_epoch=tr[e][0], wait=tr[e][1],
                      stop=stopped and e == n_rule - 1) for e, v in enumerate(vals)]
            csv_ = 'epoch,train_loss,val_loss,val_mse,val_mae\n' + ''.join(
                f'{h["epoch"]},{h["train_l1"]:.6f},{h["val_l1"]:.6f},{h["val_mse"]:.6f},{h["val_mae"]:.6f}\n' for h in H)
            w(os.path.join(run, 'log', 'qa36_val_hist.json'), dict(epochs=H, patience=3, max_epochs=50))
            w(os.path.join(run, 'log', 'best_epoch.txt'), f'{be} {vals[be]:.6f} {n_rule}\n')
            w(os.path.join(att, 'train.stdout'), ''.join(
                f'epoch {e} (lr={h["lr"]:.3e}) train L1 {h["train_l1"]:.5f} val L1 {h["val_l1"]:.5f} (best {vals[tr[e][0]]:.5f} @ {tr[e][0]})\n'
                for e, h in enumerate(H)) + ('Early stopping\n' if stopped else ''))
            start['data_read'] = [dict(path=os.path.join(drv.REG_ETT_ROOT, j['dataset'] + '.csv'), rows=r_, bytes=b_, rchar=b_, first_date=d0, last_date=d1)
                                  for (r_, d0, d1), b_ in zip(drv.ETT_READS[j['dataset']], drv.ETT_BYTES[j['dataset']])]
            end.update(epochs_run=n_rule, best_epoch=be, stop='early' if stopped else 'cap', wait=tr[-1][1], patience=3)
            z = j['id'] in zero
            mse = 0. if z else dict(F=.4, fb=.396, nou=.41, inj=.401)[j['cond']] * g.uniform(0.99, 1.01)
            for sub, wt, k in (('last', 'last', 1.), ('', 'best', g.uniform(0.98, 1.0))):
                w(os.path.join(run, 'log', sub, 'full_precision.json'), dict(split='val', weights=wt, mse=mse * k, mae=0.42 * k, n=n))
            ev = evaluation(g, j, run, dict(mse=mse * (1 + g.uniform(-1, 1) * 1e-6), mae=0.42, n=n), over=over.get(j['id'], ()), zero=z)
            w(os.path.join(att, 'eval.json'), ev)
        w(os.path.join(run, 'log', 'best_log_0.csv'), csv_)
        w(os.path.join(run, 'log', 'qa36_run.json'), dict(start=start, end=end))
        if j['id'] in over:                                           # what the v2b driver records for a firing rate above 1
            w(os.path.join(jd, 'FAILED'), dict(attempt='a1', why='evaluation: ' + '; '.join(E_WHY[k] for k in over[j['id']]), time='t'))
        else:
            w(os.path.join(jd, 'DONE'), dict(attempt='a1'))
        if j.get('qa15_same') or j.get('qa21_same'):                   # the stored history = a byte copy
            tag = j['argv'][j['argv'].index('--tag') + 1]
            sd = os.path.join(P['st15'], 'g', f'm+{tag}+seed{j["seed"]}+model+x', f'seed{j["seed"]}_run', 'log') if mit else \
                os.path.join(P['st21'], j['dataset'], 'p96', 'g', f'm+{tag}+seed{j["seed"]}+x', f'seed{j["seed"]}_run', 'log')
            w(os.path.join(sd, 'best_log_0.csv'), csv_)
            if not mit:
                shutil.copy(os.path.join(run, 'log', 'best_epoch.txt'), os.path.join(sd, 'best_epoch.txt'))
    src = dict(mitbih=dict(state=P['state_m'], nsmt=P['nsmt_m'], train_source=TM, reeval=P['reeval'], reeval_nsmt=P['nsmt_r'], eval_source=C4),
               ett=dict(state=P['state_e'], nsmt=P['nsmt_e'], train_source=TT, eval_source=TT), judge_source=C4)
    w(os.path.join(root, 'sources.json'), src)
    return P


# ------------------------------------------------------------------------------------------------ both sides
def quiet(fn, *a):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            r = fn(*a)
        except SystemExit as e:
            r = e.code
    return r, buf.getvalue()


def both(root, P, name, tamper=None):
    """the judge's main() and the recomputation's main() -> (decision, recomputation exit code, its text)."""
    out = os.path.join(root, f'out_{name}')
    heads = {P['nsmt_m']: TM, P['nsmt_e']: TT, P['nsmt_r']: C4, drv.NSMT: C4}
    saved = J.git_head, drv.QA15_LOG, drv.QA21_LOG, RC.STORED, sys.argv
    J.git_head = lambda path: (heads.get(path), True)
    drv.QA15_LOG, drv.QA21_LOG = P['st15'], P['st21']
    RC.STORED = dict(mitbih=P['st15'], ett=P['st21'])
    try:
        common = ['x', '--manifest', MAN, '--sources', os.path.join(root, 'sources.json')]
        sys.argv = common + ['--check_only', '1']
        cj = quiet(J.main)
        sys.argv = common + ['--check_only']
        cr = quiet(RC.main)
        sys.argv = common + ['--out', out]
        rj, _ = quiet(J.main)
        if rj not in (None, 0):
            return None, rj, '', cj, cr
        dp = os.path.join(out, 'decision.json')
        if tamper:
            D = json.load(open(dp))
            tamper(D)
            w(dp, D)
        sys.argv = common + ['--decision', dp, '--out', os.path.join(out, 'recompute.txt')]
        rr, _ = quiet(RC.main)
        return json.load(open(dp)), rr, open(os.path.join(out, 'recompute.txt')).read(), cj, cr
    finally:
        J.git_head, drv.QA15_LOG, drv.QA21_LOG, RC.STORED, sys.argv = saved


def verdicts(o, out=None):
    """every verdict / bar / label string of a decision."""
    out = [] if out is None else out
    if isinstance(o, dict):
        for k, v in o.items():
            if k in ('verdict', 'bar', 'largest_at_8', 'monotone', 'mean_8_positive') and isinstance(v, str):
                out.append(v)
            else:
                verdicts(v, out)
    elif isinstance(o, list):
        for v in o:
            verdicts(v, out)
    return out


def tail(txt):
    return [x for x in txt.splitlines() if x.startswith(('ALL SAME', 'DIFFERENCES', 'prediction scoring', '  total', 'compared values', 'my recomputation'))]


OVER = {'ett-ETTm1-fb-s42': ('energy',), 'ett-ETTm1-nou-s7': ('energy', 'energy_r0'), 'ett-ETTh1-fb-s2026': ('energy_r0',)}
tmp = tempfile.mkdtemp(prefix='qa36e2e.', dir='/dev/shm' if os.access('/dev/shm', os.W_OK) else None)
try:
    # 1 -- everything normal
    r1 = os.path.join(tmp, 's1'); os.makedirs(r1)
    P1 = plant(r1, over=OVER)
    D, rc, txt, cj, cr = both(r1, P1, 'a')
    t('1 the judge uses 93 jobs', (D['n_used'], D['missing'], D['failed']), (93, [], {}))
    t('1 re-certified ETT jobs', sorted(D['recertified']), sorted(OVER))
    t('1 33 reproduction lines identical', (D['stored_identity']['identical'], D['stored_identity']['all_identical'], 'verdicts_withheld' in D), (33, True, False))
    t('1 the recomputation agrees (exit 0, ALL SAME)', (rc, 'ALL SAME (my recomputation = the judge)' in txt), (0, True))
    t('1 the recomputation uses 93 jobs', 'jobs used 93 / 93; excluded 0' in txt, True)
    t('1 58 prediction units', 'units 58' in txt, True)
    nval = [x for x in txt.splitlines() if x.startswith('compared values')]
    t('1 values and readings compared', (len(nval), int(nval[0].split()[2].rstrip(',')) > 300, int(nval[0].split()[4]) > 150), (1, True, True))
    t('1 blind certification (judge)', cj, (None, 'mitbih: certified 69 / 69\nett: certified 24 / 24\n'))
    t('1 blind certification (recomputation)', cr, (0, 'mitbih: used 69 / 69\nett: used 24 / 24\n'))
    print('scenario 1:', *tail(txt), sep='\n  ')
    t('1 several different verdicts occur (the planted values are not degenerate)',
      len({v for v in verdicts({k: D[k] for k in ('study1_mitbih', 'study1_ett', 'study2_mitbih')})}) >= 6, True)
    # more random values: 4 further seeds of the planted metrics
    for sd in (1, 2, 3, 4):
        rs = os.path.join(tmp, f's1_{sd}'); os.makedirs(rs)
        Ps = plant(rs, seed=sd, over=OVER)
        D_, rc_, txt_, _, _ = both(rs, Ps, 'a')
        t(f'1 planted seed {sd}: 93 jobs, no difference', (D_['n_used'], rc_, 'ALL SAME' in txt_), (93, 0, True))
        shutil.rmtree(rs)
    # 5 -- a decision that is not what the raw files give
    def setv(path, v):
        def fn(D):
            o = D
            for k in path[:-1]:
                o = o[k]
            o[path[-1]] = v
        return fn
    v0 = D['study2_mitbih']['c8s8']['F-S']['verdict']
    for nm, tam, where in (('a verdict', setv(('study2_mitbih', 'c8s8', 'F-S', 'verdict'), 'worse' if v0 != 'worse' else 'better'), 'S2 c8s8 F-S verdict'),
                           ('a mean', setv(('study1_ett', 'fb-F', 'R_exact'), '1/1000'), 'study1_ett fb-F R'),
                           ('a used job', lambda D: D['provenance'].pop('mit-c24s8-S-s7'), 'used jobs, attempts and evaluation folders (per id)'),
                           ('another attempt', setv(('provenance', 'mit-c24s8-S-s7', 'attempt'), 'a2'), 'used jobs, attempts and evaluation folders (per id)'),
                           ('a dependency mean (last digit)', lambda D: D['study2_mitbih']['c8s8']['dep F'].__setitem__(
                               'mem_rel_mean', __import__('math').nextafter(D['study2_mitbih']['c8s8']['dep F']['mem_rel_mean'], 9.)), 'S2 c8s8 dep F mem_rel_mean')):
        _, rc5, txt5, _, _ = both(r1, P1, f'tamper_{nm.replace(" ", "_")}', tamper=tam)
        t(f'5 {nm} changed in the decision: a difference, exit 1, no score',
          (rc5, f'DIFFERENCES 1: [{where!r}]' in txt5, 'prediction scoring: WITHHELD' in txt5, 'units 58' in txt5), (1, True, True, False))
    # 2 -- one reproduction line differs in one byte
    p = os.path.join(P1['st15'], 'g', os.listdir(os.path.join(P1['st15'], 'g'))[0])
    p = os.path.join(p, os.listdir(p)[0], 'log', 'best_log_0.csv')
    keep = open(p).read()
    w(p, keep[:-2] + ('1' if keep[-2] != '1' else '2') + '\n')
    D2, rc2, txt2, _, _ = both(r1, P1, 'ident')
    vs = verdicts({k: D2[k] for k in ('study1_mitbih', 'study1_ett', 'study2_mitbih')})
    t('2 the judge withholds every verdict', (D2['stored_identity']['identical'], len(vs) > 100, all(v.startswith('withheld') for v in vs)), (32, True, True))
    t('2 no difference, but no score and exit 1', (rc2, 'ALL SAME' in txt2, 'ALL VERDICTS WITHHELD' in txt2, 'prediction scoring: WITHHELD' in txt2),
      (1, True, True, True))
    w(p, keep)
    # 3 -- a hidden final re-evaluation failure, an ETT energy item mismatch
    bad_m, bad_e = 'mit-c24s8-F-s7', 'ett-ETTm1-fb-s42'
    dm = os.path.join(P1['reeval'], bad_m)
    shutil.copytree(os.path.join(dm, 'r1'), os.path.join(dm, 'r2'))
    ev = json.load(open(os.path.join(dm, 'r1', 'eval.json')))
    w(os.path.join(dm, 'r1', 'eval.json'), dict(ev, val_result_files='differs'))
    w(os.path.join(dm, 'r1', 'eval.rc'), '137\n')
    os.remove(os.path.join(dm, 'r1', 'compare.json'))
    w(os.path.join(P1['state_e'], 'jobs', bad_e, 'FAILED'), dict(attempt='a1', why='evaluation: ' + E_WHY['energy_r0'], time='t'))
    D3, rc3, txt3, cj3, cr3 = both(r1, P1, 'excluded')
    t('3 both sides exclude the same two jobs', (D3['n_used'], sorted(D3['failed']), 'jobs used 91 / 93; excluded 2' in txt3), (91, sorted((bad_m, bad_e)), True))
    t('3 no difference', (rc3, 'ALL SAME' in txt3), (0, True))
    t('3 the group of the excluded MIT-BIH job is withheld', D3['study2_mitbih']['c24s8']['F-S']['verdict'].startswith('withheld (missing'), True)
    t('3 blind certification names the jobs, no digits in the reasons',
      ([x.split(':')[0].strip() for x in cj3[1].splitlines() if x.startswith('  ')], [x.split(':')[0].strip() for x in cr3[1].splitlines() if x.startswith('  ')],
       any(ch.isdigit() for x in (cj3[1] + cr3[1]).splitlines() if x.startswith('  ') for ch in x.split(':', 1)[1])), ([bad_m, bad_e], [bad_m, bad_e], False))
    shutil.rmtree(r1)
    # 4 -- zero ETT denominators
    r4 = os.path.join(tmp, 's4'); os.makedirs(r4)
    P4 = plant(r4, seed=9, over=OVER, zero=('ett-ETTh1-F-s7', 'ett-ETTm1-nou-s42'))
    D4, rc4, txt4, _, _ = both(r4, P4, 'zero')
    t('4 zero denominators: both sides withhold, no exception', (D4['n_used'], rc4, 'ALL SAME' in txt4, D4['study1_ett']['fb-F']['verdict']),
      (93, 0, True, 'withheld (zero denominator)'))
finally:
    shutil.rmtree(tmp, ignore_errors=True)
print(f'ALL PASS {N[0]}' if N[1] == 0 else f'FAILED {N[1]} (passed {N[0]})')
sys.exit(0 if N[1] == 0 else 1)
