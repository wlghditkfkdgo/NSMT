"""hreg_dry.py (2026-12-02): dry test of hreg_summary.py on synthetic refit JSONs (no model): selection, J1 and J2 against values computed
here by hand, and exit 2 on a missing run, a duplicated run, a NaN and a keep row that does not match the logged MSE.
usage (from cinc_mixer_v1/): python -B results/check-hreg-20261202/hreg_dry.py > results/check-hreg-20261202/hreg_dry.txt
"""
import copy
import json
import os
import subprocess
import sys
import tempfile

D = os.path.dirname(os.path.abspath(__file__))
REFS = json.load(open(os.path.join(os.path.dirname(D), 'ett-full16-20261124', 'refs16.json')))['models']
DS = ('ETTh1', 'ETTh2', 'ETTm1', 'ETTm2'); HS = ('96', '192', '336', '720'); SEEDS = ('42', '7', '2026')
ARMS = ['keep', 'wd_run', '0.3', '1', '3', '10', '30']
n_ok = n_bad = 0


def check(name, cond):
    global n_ok, n_bad
    print(('PASS ' if cond else 'FAIL ') + name)
    n_ok += cond; n_bad += not cond


def make(case):
    runs = []
    for ds in DS:
        for h in HS:
            sm, sa = REFS['SpikF']['rows'][f'{ds} {h}']
            for s in SEEDS:
                keep = dict(val_mae=1.0, val_mse=1.0, test_mse=sm + 0.002, test_mae=sa + 0.0, train_mae=0.5, best_epoch=None, epochs=0, head_rms=0.03)
                arms = {'keep': keep}
                for arm in ARMS[1:]:
                    arms[arm] = dict(keep, val_mae=1.02)
                if case == 1:                                     # arm '1' better on validation for ETTh1 only
                    arms['1'] = dict(keep, val_mae=0.99 if ds == 'ETTh1' else 1.01, test_mse=keep['test_mse'] - 0.005, test_mae=keep['test_mae'] - 0.002)
                else:                                             # arm '3' better everywhere, test clearly better
                    arms['3'] = dict(keep, val_mae=0.99, test_mse=sm - 0.002, test_mae=sa - 0.0015)
                runs.append(dict(ds=ds, pl=h, seed=s, logged_mse=keep['test_mse'], arms=arms))
    return dict(runs=runs, arms=ARMS)


def run(obj):
    with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False) as f:
        json.dump(obj, f); p = f.name
    o = p + '.out.json'
    cp = subprocess.run([sys.executable, '-B', os.path.join(D, 'hreg_summary.py'), '--json', p, '--out', o], capture_output=True, text=True)
    res = json.load(open(o)) if cp.returncode == 0 else None
    return cp.returncode, res, cp.stdout


spikf16 = (sum(REFS['SpikF']['rows'][f'{ds} {h}'][0] for ds in DS for h in HS) / 16, sum(REFS['SpikF']['rows'][f'{ds} {h}'][1] for ds in DS for h in HS) / 16)
# case 1
rc, res, _ = run(make(1))
check('case 1 runs', rc == 0)
check('case 1 selection ETTh1 = 1, others keep', res['selected'] == {'ETTh1': '1', 'ETTh2': 'keep', 'ETTm1': 'keep', 'ETTm2': 'keep'})
exp_mse = spikf16[0] + 0.002 - 0.005 * 4 / 16
check(f'case 1 selected 16-cell MSE {res["means"]["selected"]["test_mse"]:.6f} = {exp_mse:.6f}', abs(res['means']['selected']['test_mse'] - exp_mse) < 1e-9)
check('case 1 J1 NOT PASSED (SpikF MSE margin negative)', res['J1'] == 'NOT PASSED' and res['J1_rows']['SpikF']['margin_mse'] < 0)
check('case 1 J2 MSE no clear difference (12 / 48 lower)', res['J2']['mse'][1] == 12 and res['J2']['mse'][3] == 'no clear difference')
check('case 1 adoption bar not passed (d MSE -0.00125 but d MAE -0.0005)', abs(res['J2']['d_mse'] + 0.00125) < 1e-9 and abs(res['J2']['d_mae'] + 0.0005) < 1e-9 and not res['J2']['adoption'])
# case 2
rc, res, _ = run(make(2))
check('case 2 selection all 3', res['selected'] == {ds: '3' for ds in DS})
check('case 2 J1 margins vs SpikF +0.002 / +0.0015', abs(res['J1_rows']['SpikF']['margin_mse'] - 0.002) < 1e-9 and abs(res['J1_rows']['SpikF']['margin_mae'] - 0.0015) < 1e-9)
check('case 2 J1 PASS', res['J1'] == 'PASS')
R = sum(sum(100 * ((REFS['SpikF']['rows'][f'{ds} {h}'][0] - 0.002) - (REFS['SpikF']['rows'][f'{ds} {h}'][0] + 0.002)) / (REFS['SpikF']['rows'][f'{ds} {h}'][0] + 0.002)
            for _ in SEEDS) / 3 for ds in DS for h in HS) / 16
check(f'case 2 J2 MSE R {res["J2"]["mse"][0]:.4f} = hand {R:.4f}, 48 lower, verdict', abs(res['J2']['mse'][0] - R) < 1e-9 and res['J2']['mse'][1] == 48
      and res['J2']['mse'][3] == ('A better' if R <= -1 else 'no clear difference'))
check('case 2 adoption bar passed', res['J2']['adoption'])
# fail-closed cases
base = make(1)
x = copy.deepcopy(base); x['runs'].pop(5)
check('missing run -> exit 2', run(x)[0] == 2)
x = copy.deepcopy(base); x['runs'].append(copy.deepcopy(x['runs'][0]))
check('duplicated run -> exit 2', run(x)[0] == 2)
x = copy.deepcopy(base); x['runs'][3]['arms']['10']['test_mae'] = float('nan')
check('NaN -> exit 2', run(x)[0] == 2)
x = copy.deepcopy(base); x['runs'][7]['logged_mse'] += 0.01
check('keep != logged -> exit 2', run(x)[0] == 2)
x = copy.deepcopy(base); del x['runs'][9]['arms']['0.3']
check('missing arm -> exit 2', run(x)[0] == 2)
print(f'{n_ok} passed, {n_bad} failed')
sys.exit(0 if n_bad == 0 else 1)
