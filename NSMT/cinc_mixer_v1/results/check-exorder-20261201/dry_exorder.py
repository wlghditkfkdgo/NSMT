"""Dry run of summarize_exorder.py / recheck_exorder.py on planted rows (2026-12-01, exp/f-lif-pop-v3; no training).
Planted answers: validation best at lr 5e-4 (base), 1e-4 (memoryless), 1e-3 (sfde), 2.5e-4 (sfde_pe0), with a tie on sfde_pe0 broken by
energy; test MSE / MAE at the selected lr = m0(H) x factor: base 1, memoryless 1.05 (C1 'A better', R -4.76 %, adoption pass),
sfde_pe0 1.002 (no clear difference), sfde 0.9 / 0.9 / 1.3 by seed (no clear difference: R -0.28 % < 1, 6 lower); energy base /
memoryless 10, sfde 20 / sfde_pe0 20 uJ. Order JSONs: base mixer +3 % (order used), sfde mixer +0.2 % (D2 +2.8 %p, muxlin depends
more) -> claim 'supported with accuracy'; scenario 2 (memoryless 1.0) -> 'supported by mechanism only'; scenario 3 (base mixer
+0.5 %) -> 'not supported'. Stop cases: SKIP line, missing row, duplicate row, nan, second sha, order JSON with a wrong tag.
usage (from cinc_mixer_v1/): python -B results/check-exorder-20261201/dry_exorder.py <scratch dir>
"""
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.abspath(sys.argv[1])
LRS, PLS, SEEDS = ('0.0001', '0.00025', '0.0005', '0.001'), ('96', '192', '336', '720'), ('42', '7', '2026')
TAG = {'base': 'spkmx_lif_muxlin_iand_lr{}_L2', 'memoryless': 'spkmx_lif_muxlin_iand_lr{}_L2_tmoff', 'sfde': 'spk_ssa_lr{}_L2_nalif',
       'sfde_pe0': 'spk_ssa_lr{}_L2_nalif_pe0'}
COND = {'base': 'spkmx_lif_muxlin_iand', 'memoryless': 'spkmx_lif_muxlin_iand', 'sfde': 'spk_ssa', 'sfde_pe0': 'spk_ssa'}
SEL = {'base': '0.0005', 'memoryless': '0.0001', 'sfde': '0.001', 'sfde_pe0': '0.00025'}
M0 = {'96': 0.09, '192': 0.18, '336': 0.33, '720': 0.85}
FAIL = []


def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg)
    if not ok:
        FAIL.append(msg)


def rows(fac, mutate=None):
    L = []
    for arm in TAG:
        for lr in LRS:
            for pl in PLS:
                for i, s in enumerate(SEEDS):
                    f = fac[arm][i] if lr == SEL[arm] else 1.5
                    val = 0.5 if lr == SEL[arm] else 0.6
                    if arm == 'sfde_pe0' and lr == '0.0005':
                        val = 0.5                                     # tie with 2.5e-4, broken by energy (2.5e-4 lower)
                    en = (10. if arm in ('base', 'memoryless') else 20.) + (0.5 if (arm == 'sfde_pe0' and lr == '0.0005') else 0.)
                    L.append(dict(ds='Exchange', pl=pl, cond=COND[arm], tag=TAG[arm].format(lr), seed=s, mse=repr(M0[pl] * f),
                                  mae=repr(2 * M0[pl] * f), val_loss_best=repr(val * M0[pl]), syn_energy_uJ=repr(en), sha='dry0000'))
    return mutate(L) if mutate else L


def write(root, L, extra=''):
    d = os.path.join(root, 'flif-v1-fc-exchange')
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'raw.txt'), 'w') as f:
        for x in L:
            f.write('RESULT exp=cinc_mixer_v1_fc_spkmux ' + ' '.join(f'{k}={v}' for k, v in x.items()) + '\n')
        f.write(extra)


def orders(root, fac, dmix):
    for arm in TAG:
        runs = []
        for pl in PLS:
            for i, s in enumerate(SEEDS):
                mse = M0[pl] * fac[arm][i]
                d = {'base': dmix, 'sfde': 0.2}.get(arm, 0.0)
                runs.append(dict(ds='Exchange', pl=pl, seed=s, tag=TAG[arm].format(SEL[arm]), mse=mse, mae=2 * mse,
                                 **{v: dict(mse=mse * (1 + d / 100), mae=0., d_mse_pct=d if v == 'mixer' else 50., d_mae_pct=0.) for v in ('mixer', 'head', 'full')}))
        json.dump(dict(suite='flif-v1-fc-exchange', tag=TAG[arm].format(SEL[arm]), runs=runs), open(os.path.join(root, 'out', f'order_{arm}.json'), 'w'))


def run(root, *extra):
    return subprocess.run([sys.executable, '-B', os.path.join(HERE, extra[0])] + list(extra[1:]) + ['--res_root', root, '--out_dir', os.path.join(root, 'out')],
                          capture_output=True, text=True)


def scenario(name, fac, dmix, want_claim):
    root = os.path.join(TMP, name)
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(os.path.join(root, 'out'))
    write(root, rows(fac))
    r = run(root, 'summarize_exorder.py', '--stage', 'select')
    sel = json.load(open(os.path.join(root, 'out', 'selected.json')))['selected'] if r.returncode == 0 else {}
    check(r.returncode == 0 and {k: v['lr'] for k, v in sel.items()} == SEL, f'{name}: selection {({k: v["lr"] for k, v in sel.items()})} (want {SEL})')
    orders(root, fac, dmix)
    r = run(root, 'summarize_exorder.py', '--stage', 'final')
    check(r.returncode == 0, f'{name}: final summary runs (rc {r.returncode}) {r.stdout[-300:] if r.returncode else ""}')
    if r.returncode:
        return root
    S = json.load(open(os.path.join(root, 'out', 'summary_exorder.json')))
    check(S['claim'] == want_claim, f'{name}: claim {S["claim"]} (want {want_claim})')
    rc = run(root, 'recheck_exorder.py')
    check(rc.returncode == 0 and 'ALL CHECKS PASSED' in rc.stdout, f'{name}: recheck passes (rc {rc.returncode})')
    return root


FAC = {'base': (1., 1., 1.), 'memoryless': (1.05,) * 3, 'sfde_pe0': (1.002,) * 3, 'sfde': (0.9, 0.9, 1.3)}
root = scenario('s1', FAC, 3.0, 'supported with accuracy')
S = json.load(open(os.path.join(root, 'out', 'summary_exorder.json')))
c1, c3, c2 = S['comparisons']['C1 base vs memoryless'], S['comparisons']['C3 base vs sfde'], S['comparisons']['C2 base vs sfde_pe0']
check(c1['mse']['verdict'] == 'A better' and abs(c1['mse']['R_pct'] - (100 / 1.05 - 100)) < 1e-9 and c1['adoption'] and abs(c1['energy'] - 1) < 1e-12,
      f'C1 {c1["mse"]["verdict"]} R {c1["mse"]["R_pct"]:+.4f} adoption {c1["adoption"]}')
Rf = (2 * (100 / 0.9 - 100) + (100 / 1.3 - 100)) / 3
check(c3['mse']['verdict'] == 'no clear difference' and abs(c3['mse']['R_pct'] - Rf) < 1e-9 and c3['mse']['higher'] == 8 and abs(c3['energy'] - 0.5) < 1e-12,
      f'C3 R {c3["mse"]["R_pct"]:+.4f} (want {Rf:+.4f}, A higher on 8 pairs but R < 1) {c3["mse"]["verdict"]}, energy {c3["energy"]}')
check(c2['mse']['verdict'] == 'no clear difference' and not c2['adoption'], f'C2 {c2["mse"]["verdict"]} adoption {c2["adoption"]}')
check(S['D2']['verdict'] == 'muxlin depends more' and abs(S['D2']['mean_D'] - 2.8) < 1e-9 and S['D1'] == 'order used', f'D1 {S["D1"]}, D2 {S["D2"]["verdict"]}')
scenario('s2', dict(FAC, memoryless=(1.,) * 3), 3.0, 'supported by mechanism only')
scenario('s3', FAC, 0.5, 'not supported')
cases = {'SKIP line': (None, 'SKIP(rc=1, no result) ds=Exchange pl=96 cond=spk_ssa\n'), 'missing row': (lambda L: L[1:], ''),
         'duplicate row': (lambda L: L + [L[0]], ''), 'nan value': (lambda L: [dict(L[0], mse='nan')] + L[1:], ''),
         'second sha': (lambda L: [dict(L[0], sha='other00')] + L[1:], '')}
for name, (mut, extra) in cases.items():
    root = os.path.join(TMP, 'bad_' + name.replace(' ', '_'))
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(os.path.join(root, 'out'))
    write(root, rows(FAC, mut), extra)
    r = run(root, 'summarize_exorder.py', '--stage', 'select')
    check(r.returncode == 2 and 'STOP' in r.stdout, f'{name}: summarizer stops (rc {r.returncode}) {r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""}')
root = scenario('bad_order_tag', FAC, 3.0, 'supported with accuracy')
j = json.load(open(os.path.join(root, 'out', 'order_base.json'))); j['tag'] = 'spkmx_lif_muxlin_iand_lr0.001_L2'
json.dump(j, open(os.path.join(root, 'out', 'order_base.json'), 'w'))
r = run(root, 'summarize_exorder.py', '--stage', 'final')
check(r.returncode == 2 and 'STOP' in r.stdout, f'order JSON with a wrong tag: summarizer stops (rc {r.returncode})')
print('ALL DRY CHECKS PASSED' if not FAIL else f'{len(FAIL)} DRY CHECK(S) FAILED')
sys.exit(2 if FAIL else 0)
