"""dry_fcrest.py (2026-12-03): dry test of summarize_fcrest.py on synthetic refit JSONs and a synthetic raw.txt (no model, no real result).
ours (wd 3) = SpikF's published cell + delta per dataset: Weather -0.003 / -0.003 (ours better), Electricity +0.010 / +0.010 (SpikF
better), Traffic -0.003 / +0.003 (mixed), Exchange 0 / 0 (within); trained head = wd 3 + 0.002 everywhere. Checks K1 verdicts and
margins, cells lower, K2 rows beaten for Weather by hand, K4 sign and counts, table 1st counts are integers, and exit 2 on: a missing
JSON, a duplicate, a NaN, keep != logged, a forward-path mismatch, a wrong sha, a missing RESULT line.
usage (from cinc_mixer_v1/): python -B results/check-fcrest-20261202/dry_fcrest.py > results/check-fcrest-20261202/dry_fcrest.txt
"""
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile

D = os.path.dirname(os.path.abspath(__file__))
refs = json.load(open(os.path.join(D, 'refs_rest.json')))['models']
NEW = ('Weather', 'Electricity', 'Traffic', 'Exchange')
HS = ('96', '192', '336', '720')
SEEDS = ('42', '7', '2026')
DNN = ('Informer', 'FEDformer', 'PatchTST', 'ETSformer', 'Autoformer')
DELTA = {'Weather': (-0.003, -0.003), 'Electricity': (0.010, 0.010), 'Traffic': (-0.003, 0.003), 'Exchange': (0.0, 0.0)}
SHA = 'abc1234'
n_ok = n_bad = 0


def check(name, cond):
    global n_ok, n_bad
    print(('PASS ' if cond else 'FAIL ') + name)
    n_ok += bool(cond); n_bad += not cond


def build(tmp, mutate=None):
    rd = os.path.join(tmp, 'refit'); os.makedirs(rd, exist_ok=True)
    raw = []
    objs = {}
    for d in NEW:
        su = 'flif-v1-fc-exchange-nsmt' if d == 'Exchange' else 'flif-v1-fc-rest-nsmt'
        for h in HS:
            sm, sa = refs['SpikF']['rows'][f'{d} {h}']
            for s in SEEDS:
                w3 = dict(val_mae=1.0, val_mse=1.0, test_mse=sm + DELTA[d][0], test_mae=sa + DELTA[d][1], train_mae=0.5, best_epoch=1, epochs=4, head_rms=0.03)
                w3['fwd_test_mse'], w3['fwd_test_mae'] = w3['test_mse'], w3['test_mae']
                kp = dict(w3, test_mse=w3['test_mse'] + 0.002, test_mae=w3['test_mae'] + 0.002)
                kp.pop('fwd_test_mse'); kp.pop('fwd_test_mae')
                o = dict(suite=su, ds=d, pl=h, seed=s, tag=f'tag_{d}', logged_mse=kp['test_mse'], logged_mae=kp['test_mae'], syn_energy_uJ=10.0 + int(h) / 100,
                         arms={'keep': kp, '3': w3})
                objs[(d, h, s)] = o
                if d != 'Exchange':
                    raw.append(f'RESULT exp=x ds={d} pl={h} cond=c tag=tag_{d} seed={s} mse={kp["test_mse"]!r} mae={kp["test_mae"]} sha={SHA} dir=/x bs=4')
    if mutate:
        mutate(objs, raw)
    for (d, h, s), o in objs.items():
        if o is not None:
            json.dump(o, open(os.path.join(rd, f'{d}_H{h}_seed{s}.json'), 'w'))
    open(os.path.join(tmp, 'raw.txt'), 'w').write('\n'.join(raw) + '\n')
    return rd


def run(mutate=None, sha=SHA):
    tmp = tempfile.mkdtemp()
    rd = build(tmp, mutate)
    cp = subprocess.run([sys.executable, '-B', os.path.join(D, 'summarize_fcrest.py'), '--sha', sha, '--refit_dir', rd, '--raw', os.path.join(tmp, 'raw.txt'),
                         '--out_dir', tmp], capture_output=True, text=True)
    res = json.load(open(os.path.join(tmp, 'summary_fcrest.json'))) if cp.returncode == 0 else None
    shutil.rmtree(tmp)
    return cp.returncode, res, cp.stdout


rc, res, txt = run()
check('normal run exit 0', rc == 0)
k1 = res['K1']
check('K1 Weather ours better', k1['Weather']['verdict'] == 'ours better')
check('K1 Electricity SpikF better', k1['Electricity']['verdict'] == 'SpikF better')
check('K1 Traffic mixed', k1['Traffic']['verdict'] == 'within 0.001 / mixed')
check('K1 Exchange within', k1['Exchange']['verdict'] == 'within 0.001 / mixed')
mW = sum(refs['SpikF']['rows'][f'Weather {h}'][0] + DELTA['Weather'][0] for h in HS) / 4
check(f'K1 Weather margin MSE {k1["Weather"]["margin_mse"]:.6f} = hand {refs["SpikF"]["rows"]["Weather Avg"][0] - mW:.6f}',
      abs(k1['Weather']['margin_mse'] - (refs['SpikF']['rows']['Weather Avg'][0] - mW)) < 1e-12)
check('K1 cells lower Weather 4 / 4, Electricity 0 / 0, Traffic 4 / 0', k1['Weather']['cells_lower'] == [4, 4] and k1['Electricity']['cells_lower'] == [0, 0]
      and k1['Traffic']['cells_lower'] == [4, 0])
hand = 0
for m in DNN:
    rm, ra = refs[m]['rows']['Weather Avg']
    hand += (rm - mW) >= 0.001 - 1e-12 and (ra - sum(refs['SpikF']['rows'][f'Weather {h}'][1] - 0.003 for h in HS) / 4) >= 0.001 - 1e-12
check(f'K2 Weather rows beaten {res["K2"]["Weather"]["rows_beaten"]} = hand {hand}', res['K2']['Weather']['rows_beaten'] == hand)
k4 = res['K4']
check('K4 wd 3 lower than keep in 12 / 12 pairs for every dataset (MSE and MAE)', all(k4[d]['mse'][1] == 12 and k4[d]['mae'][1] == 12 for d in NEW))
check('K4 Avg d MSE = -0.002 everywhere', all(abs(k4[d]['d_avg'][0] + 0.002) < 1e-12 for d in NEW))
check('first counts are integers summing to 2 x rows or more (ties)', sum(res['first_count']['table_D'].values()) >= 40 and sum(res['first_count']['table_E'].values()) >= 16)
check('energy Weather H720 = 17.2', abs(res['energy']['Weather']['h720'] - 17.2) < 1e-12)


def drop(o, r): o[('Traffic', '96', '7')] = None


def dup(o, r): o[('Weather', '96', '42')] = dict(o[('Weather', '96', '42')]); o[('Weather', '96', '42')]['pl'] = '192'


def nan(o, r): o[('Electricity', '336', '2026')]['arms']['3']['test_mae'] = float('nan')


def keep(o, r): o[('Exchange', '720', '7')]['logged_mse'] += 0.01


def fwd(o, r): o[('Weather', '720', '7')]['arms']['3']['fwd_test_mse'] += 0.01


def noraw(o, r): del r[3]


for name, mu in [('missing JSON', drop), ('duplicate (two files for one key)', dup), ('NaN', nan), ('keep != logged', keep), ('forward mismatch', fwd),
                 ('missing RESULT line', noraw)]:
    check(f'{name} -> exit 2', run(mu)[0] == 2)
check('wrong sha -> exit 2', run(sha='zzz')[0] == 2)
print(f'{n_ok} passed, {n_bad} failed')
sys.exit(0 if n_bad == 0 else 1)
