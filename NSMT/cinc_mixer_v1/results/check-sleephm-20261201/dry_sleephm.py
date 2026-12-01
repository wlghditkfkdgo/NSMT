"""Dry run of summarize_sleepspk.py and summarize_etthmean.py on fake rows (2026-12-01, exp/f-lif-pop-v3; PROJECT_LOG pre-registration
"Sleep-EDF SpkMixer order test (가) + ETT token-mean head (나)"; no training, no GPU). Every case runs the summarizer as a subprocess
on a fresh temporary res_root / out_dir and checks the verdicts against hand-set values, or that it stops (exit 2).
usage (from cinc_mixer_v1/): python -B results/check-sleephm-20261201/dry_sleephm.py <tmp dir>
"""
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
TMP = os.path.abspath(sys.argv[1])
n_pass = 0


def ok(c, m):
    global n_pass
    if not c:
        print('FAIL ' + m); sys.exit(1)
    n_pass += 1
    print('PASS ' + m, flush=True)


def fresh(name):
    d = os.path.join(TMP, name)
    if os.path.isdir(d):
        shutil.rmtree(d)
    os.makedirs(d)
    return d


def run(script, args):
    p = subprocess.run([PY, '-B', os.path.join(HERE, script)] + args, capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


# ------------------------------------------------------------------ Sleep
S_ARMS = ('base', 'memoryless', 'cshuf', 'sfde', 'sfde_pe0')


def sleep_rows(f1, val, en, sha='abc1234'):
    """f1[(arm, lr)] = list of 5 macro-F1, val[(arm, lr)] = validation score, en[arm] = energy."""
    L = []
    for arm in S_ARMS:
        for lr in ('0.001', '0.003'):
            for fo in range(5):
                m = f1[(arm, lr)][fo]
                L.append(f'RESULT exp=cinc_mixer_v1_sleep data=SLEEPEDF arm={arm} tag=sl_{arm}_lr{lr} fold={fo} seed=42 lr={lr} bs=64 epochs=30 '
                         f'score={m:.6f} acc={m + 0.05:.6f} macro_f1={m:.6f} f1_0=0.8 f1_1=0.3 f1_2=0.85 f1_3=0.85 f1_4=0.7 n=9000 '
                         f'syn_energy_uJ={en[arm]:.6f} best_epoch_val=12:{val[(arm, lr)]:.6f} params=1 time_s=1 sha={sha} dir=/x/{arm}{lr}{fo}')
    return L


def sleep_order(out, sel_lr, f1, rho):
    for arm in ('base', 'memoryless', 'sfde', 'sfde_pe0'):
        runs = []
        for fo in range(5):
            m = round(f1[(arm, sel_lr[arm])][fo], 6)
            sh = [m - rho[arm][fo] / 100] * 3
            runs.append(dict(fold=str(fo), seed='42', tag=f'sl_{arm}_lr{sel_lr[arm]}', macro_f1=m, shuffled=sh, d_pp=100 * (sum(sh) / 3 - m)))
        json.dump(dict(suite='flif-v1-sleep-spk', tag=f'sl_{arm}_lr{sel_lr[arm]}', runs=runs), open(os.path.join(out, f'order_{arm}.json'), 'w'))


def sleep_case(name, f1, val, en, rho, extra=None, mutate=None):
    root = fresh(name); res = os.path.join(root, 'res'); out = os.path.join(root, 'out')
    os.makedirs(os.path.join(res, 'flif-v1-sleep-spk')); os.makedirs(out)
    L = sleep_rows(f1, val, en)
    if mutate:
        L = mutate(L)
    open(os.path.join(res, 'flif-v1-sleep-spk', 'raw.txt'), 'w').write('\n'.join(L + (extra or [])) + '\n')
    rc, o = run('summarize_sleepspk.py', ['--stage', 'select', '--res_root', res, '--out_dir', out])
    if rc != 0:
        return rc, o, None
    sel = {k: v['lr'] for k, v in json.load(open(os.path.join(out, 'selected.json')))['selected'].items()}
    sleep_order(out, sel, f1, rho)
    rc, o = run('summarize_sleepspk.py', ['--stage', 'final', '--res_root', res, '--out_dir', out])
    return rc, o, (json.load(open(os.path.join(out, 'summary_sleepspk.json'))) if rc == 0 else None)


base = [0.74, 0.72, 0.76, 0.70, 0.75]
f1 = {}
for arm, sh in (('base', 0.0), ('memoryless', -0.05), ('cshuf', -0.005), ('sfde', -0.002), ('sfde_pe0', -0.012)):
    f1[(arm, '0.001')] = [x + sh - 0.01 for x in base]
    f1[(arm, '0.003')] = [x + sh for x in base]
val = {(arm, lr): (0.78 if lr == '0.003' else 0.77) for arm in S_ARMS for lr in ('0.001', '0.003')}
val[('sfde', '0.001')] = 0.79                                   # sfde selects lr 0.001 (its 0.003 test value is the base shape - 0.002)
en = {'base': 10.0, 'memoryless': 9.9, 'cshuf': 10.0, 'sfde': 9.0, 'sfde_pe0': 9.0}
rho = {'base': [3, 2, 1, 2, 2], 'memoryless': [0] * 5, 'sfde': [0.5, 0.2, -0.1, 0.3, 0.1], 'sfde_pe0': [0] * 5}
rc, o, S = sleep_case('s_main', f1, val, en, rho)
ok(rc == 0, 'sleep main case runs' + ('' if rc == 0 else ': ' + o[-300:]))
sel = dict((k, v[0]) for k, v in S['selected'].items())
ok(sel == {'base': '0.003', 'memoryless': '0.003', 'cshuf': '0.003', 'sfde': '0.001', 'sfde_pe0': '0.003'}, f'sleep lr selection {sel}')
c = S['comparisons']
ok(c['C1 base vs memoryless']['verdict'] == 'A better' and abs(c['C1 base vs memoryless']['mean'] - 5.0) < 1e-6, 'sleep C1 +5.00 %p A better')
ok(c['C2 base vs cshuf']['verdict'] == 'no clear difference' and abs(c['C2 base vs cshuf']['mean'] - 0.5) < 1e-6 and c['C2 base vs cshuf']['adoption'],
   'sleep C2 +0.50 %p no clear difference, adoption pass')
ok(abs(c['C3 base vs sfde']['mean'] - 1.2) < 1e-6 and c['C3 base vs sfde']['verdict'] == 'A better' and abs(c['C3 base vs sfde']['energy'] - 10 / 9) < 1e-9,
   'sleep C3 at the selected lrs (sfde 0.001: base - (base - 0.012)) +1.20 %p A better, energy 1.111')
ok(S['same_lr']['0.003']['C3 base vs sfde']['verdict'] == 'no clear difference' and abs(S['same_lr']['0.003']['C3 base vs sfde']['mean'] - 0.2) < 1e-6,
   'sleep same-lr 0.003 C3 +0.20 %p no clear difference')
ok(S['D1'] == 'order used' and abs(S['order']['base']['mean'] - 2.0) < 1e-6, 'sleep D1 order used (rho 2.00)')
ok(S['D2']['verdict'] == 'SpkMixer depends more' and abs(S['D2']['mean'] - 1.8) < 1e-6, 'sleep D2 +1.80 %p SpkMixer depends more')
ok(S['claim'] == 'supported with accuracy', 'sleep claim supported with accuracy')
f1b = dict(f1); f1b[('cshuf', '0.003')] = [x + 0.0005 for x in base]
rc, o, S = sleep_case('s_mech', f1b, val, en, rho)
ok(rc == 0 and S['claim'] == 'supported by mechanism only' and not S['comparisons']['C2 base vs cshuf']['adoption'],
   'sleep claim supported by mechanism only when C2 fails the adoption bar (-0.05 %p)')
rho2 = dict(rho); rho2['base'] = [3, 2, -1, -0.5, 0.2]
rc, o, S = sleep_case('s_none', f1, val, en, rho2)
ok(rc == 0 and S['D1'] == 'no evidence' and S['claim'] == 'not supported', 'sleep D1 no evidence (3/5 folds) -> not supported')
for nm, kw in (('skip', dict(extra=['SKIP(rc=1, no result) arm=base fold=0'])),
               ('missing', dict(mutate=lambda L: L[1:])),
               ('dup', dict(mutate=lambda L: L + L[:1])),
               ('nan', dict(mutate=lambda L: [L[0].replace('macro_f1=', 'macro_f1=nan x=')] + L[1:])),
               ('sha', dict(mutate=lambda L: [L[0].replace('sha=abc1234', 'sha=def5678')] + L[1:]))):
    rc, o, _ = sleep_case('s_' + nm, f1, val, en, rho, **kw)
    ok(rc == 2 and 'STOP' in o, f'sleep stops on {nm} ({o.strip().splitlines()[-1][:80] if o.strip() else ""})')

# ------------------------------------------------------------------ ETT
E_ARMS = {'base': ('spkmx_lif_muxlin_iand', ''), 'memoryless': ('spkmx_lif_muxlin_iand', '_tmoff'), 'sfde': ('spk_ssa', '_nalif'),
          'sfde_pe0': ('spk_ssa', '_nalif_pe0')}
LR = {'ETTh1': '0.0005', 'ETTm1': '0.001'}
CELLS = (('ETTh1', '96'), ('ETTh1', '720'), ('ETTm1', '96'), ('ETTm1', '720'))
SEEDS = ('42', '7', '2026')


def tag(arm, h, ds):
    c, s = E_ARMS[arm]
    return f'{c}_lr{LR[ds]}_L2{s}_nsmt' + ('_hmean' if h == 'mean' else '')


def ett_case(name, mult, en, dmix, extra=None, mutate=None):
    """mse = 0.5 * mult[(arm, head)] per cell / seed (mae = 0.6 * mult); dmix[(arm, head)] = mixer-shuffle d % per run."""
    root = fresh(name); res = os.path.join(root, 'res'); out = os.path.join(root, 'out')
    os.makedirs(os.path.join(res, 'flif-v1-ett-hmean')); os.makedirs(out)
    L = []
    for arm in E_ARMS:
        for h in ('flat', 'mean'):
            for ds, pl in CELLS:
                for s in SEEDS:
                    m = 0.5 * mult[(arm, h)]
                    L.append(f'RESULT exp=cinc_mixer_v1_fc_spkmux ds={ds} pl={pl} cond=x tag={tag(arm, h, ds)} lr={LR[ds]} layers=2 seed={s} '
                             f'mse={m:.6f} mae={0.6 * mult[(arm, h)]:.6f} val_loss_best=0.4 syn_energy_uJ={en[arm]:.6f} sha=abc1234 dir=/x')
    if mutate:
        L = mutate(L)
    open(os.path.join(res, 'flif-v1-ett-hmean', 'raw.txt'), 'w').write('\n'.join(L + (extra or [])) + '\n')
    for arm in E_ARMS:
        for h in ('flat', 'mean'):
            runs = []
            for ds, pl in CELLS:
                for s in SEEDS:
                    m = float(f'{0.5 * mult[(arm, h)]:.6f}')
                    v = lambda d: dict(mse=m, mae=m, d_mse_pct=d, d_mae_pct=d / 2, mse_by_seed=[m] * 3)
                    runs.append(dict(ds=ds, pl=pl, seed=s, tag=tag(arm, h, ds), fc_head=h, mse=m, mae=m,
                                     mixer=v(dmix[(arm, h)]), head=v(0.0), full=v(dmix[(arm, h)])))
            json.dump(dict(suite='flif-v1-ett-hmean', tags=sorted({tag(arm, h, ds) for ds in LR}), runs=runs),
                      open(os.path.join(out, f'order_{arm}_{h}.json'), 'w'))
    rc, o = run('summarize_etthmean.py', ['--res_root', res, '--out_dir', out])
    return rc, o, (json.load(open(os.path.join(out, 'summary_etthmean.json'))) if rc == 0 else None)


mult = {(arm, h): 1.0 for arm in E_ARMS for h in ('flat', 'mean')}
mult[('memoryless', 'mean')] = 1.1; mult[('sfde_pe0', 'mean')] = 1.08; mult[('sfde', 'mean')] = 1.005; mult[('base', 'mean')] = 1.02
en = {'base': 20.0, 'memoryless': 20.0, 'sfde': 18.0, 'sfde_pe0': 18.0}
dmix = {(arm, h): 0.0 for arm in E_ARMS for h in ('flat', 'mean')}
dmix[('base', 'mean')] = 5.0; dmix[('sfde', 'mean')] = 1.5; dmix[('base', 'flat')] = -2.0
rc, o, S = ett_case('e_main', mult, en, dmix)
ok(rc == 0, 'ett main case runs' + ('' if rc == 0 else ': ' + o[-400:]))
c = S['comparisons']
m1 = c['M1 base vs memoryless (mean head)']
ok(abs(m1['mse']['R_pct'] - 100 * (1.02 / 1.1 - 1)) < 1e-3 and m1['mse']['verdict'] == 'A better' and m1['adoption'],
   f'ett M1 R {m1["mse"]["R_pct"]:+.3f} % A better, adoption pass (d {m1["mse"]["d_mean"]:+.4f})')
m3 = c['M3 base vs sfde (mean head)']
ok(m3['mse']['verdict'] == 'A worse' and not m3['adoption'] and abs(m3['energy'] - 20 / 18) < 1e-9, f'ett M3 R {m3["mse"]["R_pct"]:+.3f} % A worse, energy 1.111')
hb = c['H base: mean head vs flat head']
ok(abs(hb['mse']['R_pct'] - 2.0) < 1e-3 and hb['mse']['verdict'] == 'A worse', 'ett head effect base +2.00 % A worse')
ok(c['F1 base vs memoryless (flat head)']['mse']['verdict'] == 'no clear difference', 'ett flat-head F1 no clear difference')
ok(S['D1'] == 'order used' and abs(S['order']['base|mean|mixer']['R_pct'] - 5.0) < 1e-9, 'ett D1 order used (+5.00 %)')
ok(S['D2']['verdict'] == 'SpkMixer depends more' and abs(S['D2']['mean_D'] - 3.5) < 1e-9, 'ett D2 +3.50 %p SpkMixer depends more')
ok(S['order']['base|flat|mixer']['verdict'] == 'no evidence', 'ett base flat mixer -2 % no evidence')
ok(S['claim'] == 'supported with accuracy', 'ett claim supported with accuracy')
mult2 = dict(mult); mult2[('memoryless', 'mean')] = 1.021
rc, o, S = ett_case('e_mech', mult2, en, dmix)
ok(rc == 0 and S['claim'] == 'supported by mechanism only' and not S['comparisons']['M1 base vs memoryless (mean head)']['adoption'],
   'ett claim supported by mechanism only when M1 fails the adoption bar')
dmix2 = dict(dmix); dmix2[('base', 'mean')] = 0.5
rc, o, S = ett_case('e_none', mult, en, dmix2)
ok(rc == 0 and S['D1'] == 'no evidence' and S['claim'] == 'not supported', 'ett D1 no evidence (+0.5 %) -> not supported')
for nm, kw in (('skip', dict(extra=['SKIP(rc=1, no result) ds=ETTh1 pl=96'])),
               ('missing', dict(mutate=lambda L: L[1:])),
               ('dup', dict(mutate=lambda L: L + L[:1])),
               ('nan', dict(mutate=lambda L: [L[0].replace('mse=', 'mse=nan x=', 1)] + L[1:])),
               ('sha', dict(mutate=lambda L: [L[0].replace('sha=abc1234', 'sha=def5678')] + L[1:])),
               ('lr', dict(mutate=lambda L: [L[0].replace('lr=0.0005 ', 'lr=0.001 ')] + L[1:]))):
    rc, o, _ = ett_case('e_' + nm, mult, en, dmix, **kw)
    ok(rc == 2 and 'STOP' in o, f'ett stops on {nm} ({o.strip().splitlines()[-1][:80] if o.strip() else ""})')
print(f'ALL {n_pass} CHECKS PASSED')
