"""MODI 2026-12-01: tests of summarize_m1.py on a fake root with planted answers (no training, no repository file touched).
Planted: A1 pass, A2 below, A3 pass -> DA1 shown, DA2 not shown, DA3 shown; B1 pass on ETTm1 / below on ETTm2, B3 pass on ETTm1 ->
DB1 / DB2 shown on ETTm1 only, DB3 supported; C 8/4 pass (candidate), 16/8 equal (not adopted), 32/8 margin with 2x energy (energy over,
not adopted); the learned-tau table reads planted checkpoints. Then 10 broken copies must stop: missing row, duplicate, NaN, SKIP,
unexpected cond, second sha, reproduction differs, setting mismatch (pe=1), missing neuron_energy.csv, missing checkpoint.
usage (forecasting folder, snn_recall python): python test_summarize_m1.py
"""
import contextlib
import io
import math
import os
import shutil
import sys
import tempfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_m1 as S  # noqa: E402

SEEDS = ('42', '7', '2026')
FAILS = []


def ok(name, cond, info=''):
    print(f'{"PASS" if cond else "FAIL"} {name} {info}', flush=True)
    if not cond:
        FAILS.append(name)


def row(root, suite, ds, pl, cond, seed, mse, energy=8.0, sha='abc1234', extra='', ltau=False):
    d = os.path.join(root, 'runs', suite, f'{ds}_{pl}_{cond}_{seed}_{abs(hash(extra)) % 10 ** 6}')
    os.makedirs(os.path.join(d, 'log'), exist_ok=True)
    with open(os.path.join(d, 'log', 'neuron_energy.csv'), 'w') as f:
        f.write('module,rho\n')
        for m in ('encoding_neo.emb_lif.neuron', 'time_block.Mem.0.lif.neuron', 'time_block.Mem.1.lif.neuron'):
            f.write(f'{m},0.05\n')
    if ltau:
        os.makedirs(os.path.join(d, 'model_state'), exist_ok=True)
        sd = {'inner.encoding_neo.emb_lif.neuron.tau_rho': torch.log(torch.tensor([[3., 7., 15., 31.]] * 4)),
              'inner.encoding_neo.emb_lif.neuron.soma.tau_s_rho': torch.log(torch.tensor([1.] * 4)),
              'inner.time_block.Mem.0.lif.neuron.tau_rho': torch.log(torch.tensor([[3.5, 7., 15., 31.]] * 4))}
        torch.save(sd, os.path.join(d, 'model_state', 'checkpoint.pth'))
    return (f'RESULT exp=x ds={ds} pl={pl} cond={cond} seed={seed} mse={mse!r} mae={mse * 0.9!r} syn_energy_uJ={energy} '
            f'best_epoch_val_epochs=3:0.1:13:x time_s=100 seq_len=96 wdx=1 vpe=4{extra} pe=0 sha={sha} dir={d}\n')


def build(root):
    R = {}

    def put(suite, line):
        R.setdefault(suite, []).append(line)
    base = {'ETTh1': 0.40, 'ETTm1': 0.36, 'ETTh2': 0.30, 'ETTm2': 0.25}
    for ds in ('ETTh1', 'ETTm1'):
        for pl in ('96', '720'):
            for s in SEEDS:
                b = base[ds] + (0.01 if pl == '720' else 0)
                for c, v in (('rd_pop_lif_memd', b), ('rd_pop_lif_memd_nshuf', b + 0.01), ('rd_pop_lif_memd_nml', b + 0.0005), ('spkall_lif', b + 0.005)):
                    put('flif-v1-ett-m1', row(root, 'flif-v1-ett-m1', ds, pl, c, s, v, extra=' patch=32'))
    for ds, gap, sfgap in (('ETTm1', 0.02, 0.03), ('ETTm2', 0.0005, 0.0005)):
        for pl in ('96', '720'):
            for s in SEEDS:
                b = base[ds] + 0.1
                for c, v in (('rd_pop_lif_memd', b), ('rd_pop_lif_memd_nshuf', b + gap), ('rd_pop_lif_memd_nml', b + gap), ('spkall_lif', b + sfgap)):
                    put('flif-v1-ett-m1', row(root, 'flif-v1-ett-m1', ds, pl, c, s, v, extra=' patch=32 head=mean'))
    for ds in ('ETTh2', 'ETTm2'):
        for pl in ('96', '720'):
            for s in SEEDS:
                b = base[ds]
                put('flif-v1-ett-memdtune', row(root, 'md', ds, pl, 'rd_pop_lif_memd', s, b, sha='old1', extra=' patch=32'))
                put('flif-v1-ett-memdtune', row(root, 'md', ds, pl, 'rd_pop_lif_memd', s, b + 0.01, sha='old1', extra=' patch=16'))
                put('flif-v1-ett-memdtune', row(root, 'md', ds, pl, 'rd_pop_lif_memd', s, b + 0.5, sha='old1', extra=' emb=32 patch=32'))
                for c in ('rd_pop_lif_memd_nml', 'rd_pop_lif_memd_nshuf', 'spkall_lif', 'rd_pop_lif_memd_acc'):
                    put('flif-v1-ett-p32', row(root, 'p32', ds, pl, c, s, b + 0.001, sha='old2', extra=' patch=32'))
                put('flif-v1-ett-rd', row(root, 'rd', ds, pl, 'rd_pop_lif_memd', s, b + 0.02, sha='old3'))
                put('flif-v1-ett-rd', row(root, 'rd', ds, pl, 'rd_pop_lif_memd_acc', s, b + 0.02, sha='old3'))
                put('flif-v1-ett-pgrid', row(root, 'pg', ds, pl, 'rd_pop_lif_memd', s, b + 0.03, sha='old4', extra=' patch=32 stride=8'))
                put('flif-v1-ett-pgrid', row(root, 'pg', ds, pl, 'rd_pop_lif_memd', s, b + 0.03, sha='old4', extra=' patch=8 stride=8'))
                put('flif-v1-ett-bdlt', row(root, 'bd', ds, pl, 'rd_pop_lif_memd_ltau', s, b, sha='old5', extra=' patch=32', ltau=True))
                put('flif-v1-ett-ltaup', row(root, 'lt', ds, pl, 'rd_pop_lif_memd_ltau', s, b + 0.018, ltau=True))
                put('flif-v1-ett-ltaup', row(root, 'lt', ds, pl, 'rd_pop_lif_memd_ltau', s, b + 0.01, extra=' patch=16', ltau=True))
                put('flif-v1-ett-ltaup', row(root, 'lt', ds, pl, 'rd_pop_lif_memd_ltau', s, b + 0.028, energy=16.0, extra=' patch=32 stride=8', ltau=True))
    for l in list(R['flif-v1-ett-rd']) + list(R['flif-v1-ett-pgrid']) + list(R['flif-v1-ett-memdtune']):
        d = S.kv(l)
        if d['cond'] == 'rd_pop_lif_memd' and (d['ds'], d['pl'], d['seed']) == ('ETTh2', '96', '42') and \
                (d.get('patch'), d.get('stride')) in ((None, None), ('32', '8'), ('32', None)) and 'emb' not in d:
            put('flif-v1-ett-m1-repro', l.replace(f"sha={d['sha']}", 'sha=abc1234').replace('time_s=100', 'time_s=99'))
    return R


def write(root, R):
    for suite, lines in R.items():
        p = os.path.join(root, 'forecasting', 'results', suite)
        os.makedirs(p, exist_ok=True)
        open(os.path.join(p, 'raw.txt'), 'w').writelines(lines)


def run(root):
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            out = S.main(['--root', root])
        return out, None
    except SystemExit as e:
        return None, str(e)


def main():
    tmp = tempfile.mkdtemp(prefix='m1test_')
    try:
        R = build(tmp)
        write(tmp, R)
        out, err = run(tmp)
        ok('clean fake root runs', out is not None, err or '')
        if out:
            D = out['decisions']; C = out['comparisons']
            ok('DA1 shown', D['DA1 order gain (ETTh1 / ETTm1)'] == 'shown', str(C['A1']))
            ok('DA2 not shown', D['DA2 memory gain (ETTh1 / ETTm1)'] == 'not shown', str(C['A2']['adoption']))
            ok('DA3 shown', D['DA3 Neocortex contribution (ETTh1 / ETTm1)'] == 'shown')
            ok('A1 clear better 12/12', C['A1']['verdict'] == 'better' and C['A1']['lower'] == 12 and C['A1']['n'] == 12)
            ok('A1 per dataset 6 pairs', C['A1 ETTm1']['n'] == 6 and C['A1 ETTm1']['verdict'] == 'better')
            ok('DB1 ETTm1 shown, ETTm2 not', D['DB1 order use pays off, order-blind head (ETTm1)'] == 'shown'
               and D['DB1 order use pays off, order-blind head (ETTm2)'] == 'not shown')
            ok('DB2 ETTm1 shown, ETTm2 not', D['DB2 Neocortex contribution, order-blind head (ETTm1)'] == 'shown'
               and D['DB2 Neocortex contribution, order-blind head (ETTm2)'] == 'not shown')
            ok('DB3 supported', D['DB3 ETTm1 needs the body order more than ETTm2 (descriptive)'] == 'supported')
            ok('B4 mean vs flat compared on ETTm1 rows of part A (flat 0.365, mean 0.46)', abs(C['B4 ETTm1']['margin_mse'] - (-0.095)) < 1e-9, str(C['B4 ETTm1']['margin_mse']))
            ok('C 8/4 candidate', D['DC learnable tau at patch / stride 8/4'].startswith('candidate'), str(C['C 8/4']))
            ok('C 16/8 not adopted (equal)', D['DC learnable tau at patch / stride 16/8'] == 'not adopted' and abs(C['C 16/8']['R']) < 1e-9)
            ok('C 32/8 energy over', C['C 32/8']['adoption'] == 'energy over' and D['DC learnable tau at patch / stride 32/8'] == 'not adopted')
            ok('C 32/16 report from bdlt', abs(C['C 32/16']['R']) < 1e-9)
            t = [r for r in out['taus'] if r['point'] == '8/4' and r['part'] == 'layer 0' and r['tau'] == 'branch 0']
            ok('tau table reads checkpoints', len(t) == 1 and abs(t[0]['median'] - 4.5) < 1e-6 and t[0]['longer'] == 1.0, str(t))
            ok('tau table coverage: 12 runs x 4 units per row', all(r['runs'] == 12 and r['units'] == 48 for r in out['taus']), str({(r['runs'], r['units']) for r in out['taus']}))
            ok('summary.md written', os.path.isfile(os.path.join(tmp, 'forecasting', 'results', 'flif-v1-ett-m1', 'summary.md')))
        breaks = {
            'missing row': lambda R: R['flif-v1-ett-m1'].pop(5),
            'duplicate row': lambda R: R['flif-v1-ett-m1'].append(R['flif-v1-ett-m1'][0]),
            'NaN mse': lambda R: R['flif-v1-ett-m1'].__setitem__(3, R['flif-v1-ett-m1'][3].replace(' mse=', ' mse=nan x=')),
            'SKIP line': lambda R: R['flif-v1-ett-ltaup'].append('SKIP(rc=1, no result) ds=ETTh2\n'),
            'unexpected cond': lambda R: R['flif-v1-ett-m1'].append(R['flif-v1-ett-m1'][0].replace('cond=rd_pop_lif_memd ', 'cond=rd_lif_memd ')),
            'second sha': lambda R: R['flif-v1-ett-ltaup'].__setitem__(0, R['flif-v1-ett-ltaup'][0].replace('sha=abc1234', 'sha=def5678')),
            'reproduction differs': lambda R: R['flif-v1-ett-m1-repro'].__setitem__(1, R['flif-v1-ett-m1-repro'][1].replace(' mae=', ' mae=9 x=')),
            'setting mismatch pe=1': lambda R: R['flif-v1-ett-m1'].__setitem__(7, R['flif-v1-ett-m1'][7].replace(' pe=0 ', ' pe=1 ')),
            'non-default wd (audit 200 counterexample)': lambda R: R['flif-v1-ett-m1'].__setitem__(0, R['flif-v1-ett-m1'][0].replace(' pe=0 ', ' wd=0.1 pe=0 ')),
            'non-default wd in part C': lambda R: R['flif-v1-ett-ltaup'].__setitem__(2, R['flif-v1-ett-ltaup'][2].replace(' pe=0 ', ' wd=0.1 pe=0 ')),
        }
        for name, f in breaks.items():
            R2 = {k: list(v) for k, v in R.items()}
            f(R2)
            shutil.rmtree(os.path.join(tmp, 'forecasting', 'results'))
            write(tmp, R2)
            out, err = run(tmp)
            ok(f'stops: {name}', out is None and err is not None and err.startswith('STOP'), (err or 'no stop')[:120])
        shutil.rmtree(os.path.join(tmp, 'forecasting', 'results')); write(tmp, R)
        d = S.kv(R['flif-v1-ett-m1'][2])['dir']
        os.rename(os.path.join(d, 'log', 'neuron_energy.csv'), os.path.join(d, 'log', 'x.csv'))
        out, err = run(tmp)
        ok('stops: missing neuron_energy.csv', out is None and err is not None and 'neuron_energy' in err, (err or '')[:120])
        os.rename(os.path.join(d, 'log', 'x.csv'), os.path.join(d, 'log', 'neuron_energy.csv'))
        d = S.kv(R['flif-v1-ett-ltaup'][4])['dir']
        os.remove(os.path.join(d, 'model_state', 'checkpoint.pth'))
        out, err = run(tmp)
        ok('stops: missing checkpoint', out is None and err is not None and 'checkpoint' in err, (err or '')[:120])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print('ALL PASS' if not FAILS else f'FAILED: {FAILS}')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
