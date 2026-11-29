"""Dry run of summarize_addnn.py / recheck_addnn.py on planted DNN rows (2026-11-29, exp/f-lif-pop-v3; no training).
A temporary results root links the real SpkMixer / SF-de suites and holds a planted flif-v1-ad-dnn/raw.txt: every DNN row copies the
SpkMixer tuned (OR) row of the same dataset / seed with its metrics scaled (ETSformer x 0.9 -> tuned 'A better' R +11.11 %,
PatchTST x 1.1 -> 'A worse' R -9.09 %, Informer x 1 -> no clear difference R 0, Autoformer x 0.99 -> no clear difference R +1.01 %,
FEDformer x 0.9 on seeds 42 / 7 and x 1.3 on 2026 -> R -0.28 % (< 2) with 6 of 9 higher -> no clear difference) and its energy x 10
(energy ratio 0.1). Checks the verdicts, R, the energy ratio, the counts, the recheck, and that each of SKIP / missing seed / duplicate
/ nan / energy_check FAIL / a second sha stops the summarizer (exit 2).
usage (from cinc_mixer_v1/): python -B results/check-addnn-20261129/dry_addnn.py <scratch dir>
"""
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
C = os.path.dirname(os.path.dirname(HERE))
TMP = os.path.abspath(sys.argv[1])
SUITES = ('flif-v1-ad-energy', 'flif-v1-ad-iand', 'flif-v1-ad-tune2', 'flif-v1-ad-tune3', 'flif-v1-ad-sfde', 'check-adtune3-20261129')
METR = ('pa_p', 'pa_r', 'pa_f1', 'raw_p', 'raw_r', 'raw_f1', 'aucpr', 'aucroc')
SCALE = {'ETSformer': (0.9, 0.9, 0.9), 'PatchTST': (1.1, 1.1, 1.1), 'Informer': (1., 1., 1.), 'Autoformer': (0.99, 0.99, 0.99),
         'FEDformer': (0.9, 0.9, 1.3)}
SEEDS = ('42', '7', '2026')
FAIL = []


def check(ok, m):
    print(('PASS ' if ok else 'FAIL ') + m)
    if not ok:
        FAIL.append(m)


def fresh(tag):
    root = os.path.join(TMP, tag)
    shutil.rmtree(root, ignore_errors=True)
    os.makedirs(os.path.join(root, 'flif-v1-ad-dnn'))
    for s in SUITES:
        os.symlink(os.path.join(C, 'results', s), os.path.join(root, s))
    return root


rr = json.load(open(os.path.join(C, 'results', 'check-adtune3-20261129', 'res_rule_adtune3.json')))
tun = {ds: rr['arms']['selection'][ds]['tag'] for ds in ('MSL', 'SMAP', 'PSM')}
src = {}
for l in open(os.path.join(C, 'results', 'flif-v1-ad-tune3', 'raw.txt')):
    if l.startswith('RESULT'):
        r = dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)
        if r['tag'] == tun[r['ds']]:
            src[(r['ds'], r['seed'])] = r


def planted(mutate=None):
    L = []
    for n, sc in SCALE.items():
        for (ds, s), r in sorted(src.items()):
            x = dict(ds=ds, cond=f'dnn_{n}', tag=f'dnn_{n}_tslib2665a31', holdout='0', seed=s, sha='dryrun0', energy_check='ok',
                     epochs_run='3', best_epoch='2', time_s='100', params='300000')
            f = sc[SEEDS.index(s)]
            for k in METR:
                x[k] = repr(float(r[k]) * f)
            x['syn_energy_uJ'] = repr(float(r['syn_energy_uJ']) * 10)
            L.append(x)
    if mutate:
        L = mutate(L)
    return L


def write(root, L, extra=''):
    with open(os.path.join(root, 'flif-v1-ad-dnn', 'raw.txt'), 'w') as f:
        for x in L:
            f.write('RESULT exp=cinc_mixer_v1_ad_dnn ' + ' '.join(f'{k}={v}' for k, v in x.items()) + '\n')
        f.write(extra)


def run(root, script):
    env = dict(os.environ, ADD_ROOT=root, ADD_OUT=os.path.join(root, 'out'))
    return subprocess.run([sys.executable, '-B', os.path.join(HERE, script)], cwd=C, env=env, capture_output=True, text=True)


root = fresh('ok')
write(root, planted())
r = run(root, 'summarize_addnn.py')
check(r.returncode == 0, f'summarizer runs on 45 planted rows (rc {r.returncode}) {r.stdout[-300:] if r.returncode else ""}')
if r.returncode == 0:
    S = json.load(open(os.path.join(root, 'out', 'summary_addnn.json')))
    cs = {(c['A'], c['B'], c['metric']): c for c in S['comparisons']}
    TU = 'SpkMixer tuned (OR, test-selected)'
    want = {'ETSformer': ('A better', 100 / 0.9 - 100), 'PatchTST': ('A worse', 100 / 1.1 - 100), 'Informer': ('no clear difference', 0.),
            'Autoformer': ('no clear difference', 100 / 0.99 - 100)}
    for k in ('aucpr', 'pa_f1'):
        for n, (v, R) in want.items():
            c = cs[(TU, f'DNN {n}', k)]
            check(c['verdict'] == v and abs(c['R'] - R) < 1e-6 and abs(c['energy'] - 0.1) < 1e-9,
                  f'{k} tuned vs {n}: {c["verdict"]} R {c["R"]:+.4f} (want {v} {R:+.4f}), energy {c["energy"]:.4f}')
        c = cs[(TU, 'DNN FEDformer', k)]
        Rf = (2 * (100 / 0.9 - 100) + (100 / 1.3 - 100)) / 3
        check(c['verdict'] == 'no clear difference' and c['hi'] == 6 and abs(c['R'] - Rf) < 1e-6,
              f'{k} tuned vs FEDformer: R {c["R"]:+.4f} (< 2), 6 higher -> {c["verdict"]}')
    cnt = S['count'][f'{TU} | aucpr']
    check(cnt['better'] == 1 and cnt['worse'] == 1 and cnt['mean_higher'] >= 2, f'count tuned aucpr {cnt}')
    check(len(S['comparisons']) == 40, f'{len(S["comparisons"])} comparisons (want 40)')
    rc = run(root, 'recheck_addnn.py')
    check(rc.returncode == 0 and 'ALL CHECKS PASSED' in rc.stdout, f'recheck passes on the planted rows (rc {rc.returncode})')
    # recheck must catch a tampered summary
    S['comparisons'][0]['verdict'] = 'A worse' if S['comparisons'][0]['verdict'] != 'A worse' else 'A better'
    json.dump(S, open(os.path.join(root, 'out', 'summary_addnn.json'), 'w'))
    rc = run(root, 'recheck_addnn.py')
    check(rc.returncode == 2, f'recheck fails on a tampered verdict (rc {rc.returncode})')

cases = {'SKIP line': (None, 'SKIP(rc=1, no result) ds=MSL cond=dnn_PatchTST\n'),
         'missing seed': (lambda L: L[1:], ''),
         'duplicate row': (lambda L: L + [L[0]], ''),
         'nan value': (lambda L: [dict(L[0], aucpr='nan')] + L[1:], ''),
         'energy_check FAIL': (lambda L: [dict(L[0], energy_check='FAIL')] + L[1:], ''),
         'second sha': (lambda L: [dict(L[0], sha='other00')] + L[1:], '')}
for name, (mut, extra) in cases.items():
    root = fresh('bad_' + name.replace(' ', '_'))
    write(root, planted(mut), extra)
    r = run(root, 'summarize_addnn.py')
    check(r.returncode == 2 and 'STOP' in r.stdout, f'{name}: summarizer stops (rc {r.returncode}) {r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""}')
print('ALL DRY CHECKS PASSED' if not FAIL else f'{len(FAIL)} DRY CHECK(S) FAILED')
sys.exit(2 if FAIL else 0)
