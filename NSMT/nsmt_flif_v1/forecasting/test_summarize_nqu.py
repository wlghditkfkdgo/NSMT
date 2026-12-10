"""MODI 2026-12-10: tests of summarize_nqu.py on a planted tree (temporary folders; nothing in results/ is read or written).
Planted answers: ETT input 96: U = F x 1.03, D = F x 1.04, M = U x 1.02 -> N1 better, N2 no clear difference (U - D about -1 % but
only by construction R = 1.03 / 1.04 - 1 = -0.96 %), N3 worse; input 336: U = F x 1.01 -> N1 no clear difference, N4 shrinks.
MIT-BIH: F 0.92, U 0.91, D 0.912, M 0.904 -> N5 better, N6 no clear difference, N7 worse. Then every STOP case.
usage (forecasting folder): python test_summarize_nqu.py"""
import copy
import math
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_nqu as Q  # noqa: E402

FAIL = []
SEEDS, DSS = Q.SEEDS, Q.DSS
BASE = {'ETTh1': 0.46, 'ETTh2': 0.40, 'ETTm1': 0.45, 'ETTm2': 0.35}
SJ = {'42': 1.0, '7': 1.002, '2026': 0.998}


def ok(name, cond, msg=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  {msg}' if msg else ''), flush=True)
    if not cond:
        FAIL.append(name)


def ett_row(root, suite, cond, ds, s, seq, mse, sha, e=20.0):
    d = os.path.join(root, 'flog', suite, ds, 'p720', '261210', f'261210+{cond}_hwd10+seed{s}+model+x',
                     f'seed{s}_x_wdx_hwd10_vpe4')
    return dict(exp='x', ds=ds, pl='720', cond=cond, seed=s, mse=f'{mse:.6f}', mae=f'{mse * 0.95:.6f}', val_loss_best='0.8',
                syn_energy_uJ=f'{e:.4f}', rho_neo='0.05', best_epoch_val_epochs='3:0.8:13', params='1', time_s='99', seq_len=seq,
                wdx='1', vpe='4', hwd='10', drop='0.1', pe='0', sha=sha, dir=d)


def cls_row(root, suite, cond, s, f1, sha, e=9.0):
    d = os.path.join(root, 'clog', suite, 'MITBIH', '261210', f'261210+{cond}_lr0.01_v0_wdx+seed{s}+model+x', f'seed{s}_x_wdx')
    r = dict(exp='x', cond=cond, dataset='MITBIH', seed=s, lr='0.01', val='0', overall_acc='0.98', f1=f'{f1:.6f}',
             syn_energy_uJ=f'{e:.2f}', rho_neo='0.07', rho_hippo='0.1', epochs='30', epochs_run='30', time_s='600', pe='0', wdx='1',
             sha=sha, dir=d)
    r.update({f'acc{i}': '0.9' for i in range(5)})
    return r


def plant():
    """{('ett'|'cls', suite): [rows]}"""
    T = {}

    def add(kind, suite, r):
        T.setdefault((kind, suite), []).append(r)
    R = '@ROOT@'
    for L, uf in (('96', 1.03), ('336', 1.01)):
        for ds in DSS:
            for s in SEEDS:
                f = BASE[ds] * SJ[s] * (1.0 if L == '96' else 1.05)
                u, dd, m = f * uf, f * 1.04, f * uf * 1.02
                fs = Q.ST['F96'] if L == '96' else (Q.ST['F336a'] if ds in Q.D1 else Q.ST['F336b'])
                ds_ = Q.ST['D96'] if L == '96' else (Q.ST['D336a'] if ds in Q.D1 else Q.ST['D336b'])
                ms = (Q.ST['M96a'] if ds in Q.D1 else Q.NEW['M96b']) if L == '96' else Q.NEW['M336']
                us = Q.NEW['U96'] if L == '96' else Q.NEW['U336']
                part = '' if L == '96' else ('a' if ds in Q.D1 else 'b')      # one stored suite (one sha) at 96, two at 336
                add('ett', fs, ett_row(R, fs, Q.POP, ds, s, L, f, 'sF' + L + part))
                add('ett', ds_, ett_row(R, ds_, Q.WO, ds, s, L, dd, 'sD' + L + part))
                add('ett', ms, ett_row(R, ms, Q.NML, ds, s, L, m, 'sOrd' if ms == Q.ST['M96a'] else 'NEW'))
                add('ett', us, ett_row(R, us, Q.NQU, ds, s, L, u, 'NEW', e=19.5))
    # other rows in the stored multi-condition ordctl suite (must be skipped)
    add('ett', Q.ST['M96a'], ett_row(R, Q.ST['M96a'], 'rd_pop_lif_memd_nshuf', 'ETTh1', '42', '96', 0.47, 'sOrd'))
    r = ett_row(R, Q.ST['M96a'], Q.NML, 'ETTh1', '42', '96', 0.38, 'sOrd'); r['pl'] = '96'
    r['dir'] = r['dir'].replace('/p720/', '/p96/'); add('ett', Q.ST['M96a'], r)
    # gates: copies of the stored ETTh1 seed 42 rows
    for suite, items in ((Q.GE, ((Q.ST['F96'], Q.POP), (Q.ST['D96'], Q.WO), (Q.ST['M96a'], Q.NML))),
                         (Q.GE3, ((Q.ST['F336a'], Q.POP), (Q.ST['D336a'], Q.WO)))):
        for ref, cond in items:
            src = [x for x in T[('ett', ref)] if x['cond'] == cond and x['ds'] == 'ETTh1' and x['seed'] == '42' and x['pl'] == '720'][0]
            g = dict(src); g['sha'] = 'NEW'; g['time_s'] = '101'
            g['dir'] = src['dir'].replace(f'/flog/{ref}/', f'/flog/{suite}/')
            add('ett', suite, g)
    for s in SEEDS:
        add('cls', Q.STM['F'][0], cls_row(R, Q.STM['F'][0], Q.POP, s, 0.92 + 0.001 * SEEDS.index(s), 'cF'))
        add('cls', Q.STM['D'][0], cls_row(R, Q.STM['D'][0], Q.WO, s, 0.912 + 0.001 * SEEDS.index(s), 'cD'))
        add('cls', Q.STM['M'][0], cls_row(R, Q.STM['M'][0], Q.NML, s, 0.904 + 0.001 * SEEDS.index(s), 'cM'))
        add('cls', Q.NEWM, cls_row(R, Q.NEWM, Q.NQU, s, 0.91 + 0.001 * SEEDS.index(s), 'NEW', e=8.0))
    add('cls', Q.STM['M'][0], cls_row(R, Q.STM['M'][0], Q.POP, '42', 0.93, 'cM'))      # other cond in ctl (skipped)
    for key in ('F', 'D', 'M'):
        suite, cond = Q.STM[key]
        src = [x for x in T[('cls', suite)] if x['cond'] == cond and x['seed'] == '42'][0]
        g = dict(src); g['sha'] = 'NEW'; g['time_s'] = '700'; g['dir'] = src['dir'].replace(f'/clog/{suite}/', f'/clog/{Q.GM}/')
        add('cls', Q.GM, g)
    return T


def write(T, root, skip_dirs=()):
    res, cls = os.path.join(root, 'res'), os.path.join(root, 'cls')
    for (kind, suite), rs in T.items():
        d = os.path.join(res if kind == 'ett' else cls, suite)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, 'raw.txt'), 'w') as f:
            for r in rs:
                if r.get('_skip'):
                    f.write(r['_skip'] + '\n')
                    continue
                r = {k: (v.replace('@ROOT@', root) if isinstance(v, str) else v) for k, v in r.items()}
                f.write('RESULT ' + ' '.join(f'{k}={v}' for k, v in r.items()) + '\n')
                if r['dir'] not in skip_dirs:
                    os.makedirs(r['dir'], exist_ok=True)
    return res, cls


def run(T, gate_only=False, prep=None):
    root = os.path.realpath(tempfile.mkdtemp(prefix='tnqu_', dir='/dev/shm' if os.path.isdir('/dev/shm') else None))
    try:
        res, cls = write(T, root)
        if prep:
            prep(root)
        try:
            o = Q.gate(res, cls) if gate_only else Q.build(res, cls)
            return o, None
        except SystemExit as e:
            return None, str(e)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def expect_stop(name, T, frag, gate_only=False, prep=None):
    o, err = run(T, gate_only, prep)
    ok(f'stop: {name}', err is not None and err.startswith('STOP') and frag in err, (err or 'no STOP')[:200])


def main():
    T0 = plant()
    # ---------------- planted answers
    o, err = run(T0)
    ok('planted tree builds', o is not None, err or '')
    if o is None:
        print(f'FAILED {len(FAIL)}'); raise SystemExit(1)
    e96, e336 = o['ett']['96'], o['ett']['336']
    ok('gate: 8 runs, sha NEW', o['gate']['sha'] == 'NEW' and all(k in o['gate'] for k in ('G1', 'G2', 'G3', 'G4', 'G5', 'G6', 'G7', 'G8')))
    ok('N1(96) F - U better, R = 100 (1 / 1.03 - 1), 12 lower', e96['N1']['verdict'] == 'better' and e96['N1']['lower'] == 12
       and abs(e96['N1']['R'] - 100 * (1 / 1.03 - 1)) < 1e-6, f'R {e96["N1"]["R"]:.4f}')
    ok('N2(96) U - D: R = 100 (1.03 / 1.04 - 1) = -0.96 -> no clear difference', e96['N2']['verdict'] == 'no clear difference'
       and abs(e96['N2']['R'] - 100 * (1.03 / 1.04 - 1)) < 1e-6, f'R {e96["N2"]["R"]:.4f}')
    ok('N3(96) M - U worse, R = +2 %', e96['N3']['verdict'] == 'worse' and abs(e96['N3']['R'] - 2.0) < 1e-6)
    ok('N1(336) F - U no clear difference (R -0.99 %)', e336['N1']['verdict'] == 'no clear difference'
       and abs(e336['N1']['R'] - 100 * (1 / 1.01 - 1)) < 1e-6)
    g = 100 * (1 / 1.01 - 1) - 100 * (1 / 1.03 - 1)
    ok('N4 g(F - U) = r(336) - r(96) = +1.92 %p -> shrinks', o['ett']['N4']['verdict'] == 'shrinks' and abs(o['ett']['N4']['g'] - g) < 1e-6,
       f'g {o["ett"]["N4"]["g"]:.4f}')
    sp = e96['split']
    ok('split: ln(F / D) = ln(F / U) + ln(U / D) exactly; values planted', abs(sp['FD'] - sp['FU'] - sp['UD']) < 1e-9
       and abs(sp['FD'] - 100 * math.log(1 / 1.04)) < 1e-6 and abs(sp['FU'] - 100 * math.log(1 / 1.03)) < 1e-6)
    ok('bar: U - D margins and energy (19.5 / 20)', abs(e96['N2']['energy_x'] - 19.5 / 20) < 1e-9 and e96['N1']['energy_x'] == 20 / 19.5)
    ok('report F - D (96) better (R -3.85 %)', e96['FD']['verdict'] == 'better' and abs(e96['FD']['R'] - 100 * (1 / 1.04 - 1)) < 1e-6)
    m = o['mit']
    ok('N5 MIT-BIH F - U +1.0 %p better', m['N5']['verdict'] == 'better' and all(abs(x - 1.0) < 1e-6 for x in m['N5']['d']))
    ok('N6 MIT-BIH U - D -0.2 %p no clear difference', m['N6']['verdict'] == 'no clear difference' and abs(m['N6']['mean_d'] + 0.2) < 1e-6)
    ok('N7 MIT-BIH M - U -0.6 %p worse', m['N7']['verdict'] == 'worse' and abs(m['N7']['mean_d'] + 0.6) < 1e-6)
    ok('MIT-BIH energy U / D = 8 / 9', abs(m['N6']['energy_x'] - 8 / 9) < 1e-9)
    ok('markdown renders', 'N1 F - U (input 96)' in Q.markdown(o) and 'N7 M - U' in Q.markdown(o))
    o2, err = run({k: v for k, v in T0.items() if k[1] not in Q.NEW.values() and k[1] != Q.NEWM}, gate_only=True)
    ok('gate-only passes before the stage-2 suites exist', o2 is not None and o2['sha'] == 'NEW', err or '')
    # ---------------- STOP cases
    def mod(f):
        T = copy.deepcopy(T0); f(T); return T
    expect_stop('SKIP line in a new suite', mod(lambda T: T[('ett', Q.NEW['U96'])].append({'_skip': 'SKIP x'})), 'SKIP')
    expect_stop('missing U 96 row', mod(lambda T: T[('ett', Q.NEW['U96'])].pop()), 'missing')
    expect_stop('NaN MSE', mod(lambda T: T[('ett', Q.NEW['M336'])][0].update(mse='nan')), 'non-finite')
    expect_stop('gate G1 MSE differs from the stored row', mod(lambda T: T[('ett', Q.GE)][0].update(mse='0.111111')), 'gate G1')
    expect_stop('gate suite with an extra row', mod(lambda T: T[('ett', Q.GE3)].append(dict(T[('ett', Q.GE3)][0]))), 'rows, want 2')
    expect_stop('new suite at another sha than the gate', mod(lambda T: [r.update(sha='OTHER') for r in T[('ett', Q.NEW['U336'])]]), 'gate sha')
    expect_stop('two shas inside a new suite', mod(lambda T: T[('ett', Q.NEW['U336'])][0].update(sha='OTHER')), 'code versions')
    expect_stop('foreign cond in a new suite', mod(lambda T: T[('ett', Q.NEW['U96'])].append(
        ett_row('@ROOT@', Q.NEW['U96'], Q.POP, 'ETTh1', '42', '96', 0.4, 'NEW'))), 'unexpected row')
    expect_stop('override field (lr) in a new row', mod(lambda T: T[('ett', Q.NEW['U96'])][0].update(lr='0.001')), 'unexpected row')
    expect_stop('wrong seq_len in a U 336 row', mod(lambda T: T[('ett', Q.NEW['U336'])][0].update(seq_len='96')), 'unexpected row')
    expect_stop('ordctl M row outside ETTh1 / ETTm1', mod(lambda T: T[('ett', Q.ST['M96a'])].append(
        ett_row('@ROOT@', Q.ST['M96a'], Q.NML, 'ETTh2', '42', '96', 0.4, 'sOrd'))), 'outside the grid')
    expect_stop('run folder without the model tag', mod(lambda T: T[('ett', Q.NEW['U96'])][0].update(
        dir=T[('ett', Q.NEW['U96'])][0]['dir'].replace('_nqu_hwd10', '_hwd10'))), 'tag')
    expect_stop('duplicate cell (same dataset and seed twice)', mod(lambda T: T[('ett', Q.NEW['U96'])].append(dict(T[('ett', Q.NEW['U96'])][0]))),
                'duplicate row')
    expect_stop('a row pointing at another seed\'s folder', mod(lambda T: T[('ett', Q.NEW['U96'])][1].update(dir=T[('ett', Q.NEW['U96'])][0]['dir'])),
                'tag')

    def symlink_prep(root):
        r = [x for x in T0[('ett', Q.NEW['U96'])]][2]
        p = r['dir'].replace('@ROOT@', root)
        shutil.rmtree(p)
        tgt = os.path.join(root, 'elsewhere'); os.makedirs(tgt, exist_ok=True)
        os.symlink(tgt, p)
    expect_stop('symbolic-link run folder', T0, 'symbolic link', prep=symlink_prep)

    def missing_prep(root):
        shutil.rmtree(T0[('ett', Q.NEW['M336'])][0]['dir'].replace('@ROOT@', root))
    expect_stop('run folder missing on disk', T0, 'missing on disk', prep=missing_prep)

    def alias_prep(root):        # a new run folder that is the same folder on disk as a stored one (hard to fake: bind by rename)
        a = T0[('ett', Q.NEW['U96'])][0]['dir'].replace('@ROOT@', root)
        b = [x for x in T0[('ett', Q.ST['F96'])] if x['ds'] == 'ETTh1' and x['seed'] == '42'][0]['dir'].replace('@ROOT@', root)
        shutil.rmtree(a); os.symlink(b, a)
    expect_stop('new folder aliasing a stored folder', T0, 'symbolic link', prep=alias_prep)
    expect_stop('MIT-BIH U missing seed', mod(lambda T: T[('cls', Q.NEWM)].pop()), 'seeds')
    expect_stop('MIT-BIH U f1 not finite', mod(lambda T: T[('cls', Q.NEWM)][0].update(f1='inf')), 'not finite')
    expect_stop('MIT-BIH gate G7 differs', mod(lambda T: T[('cls', Q.GM)][1].update(f1='0.5')), 'gate G7')
    expect_stop('MIT-BIH gate with 2 rows', mod(lambda T: T[('cls', Q.GM)].pop()), 'rows, want 3')
    expect_stop('MIT-BIH U row with a patch field', mod(lambda T: T[('cls', Q.NEWM)][0].update(patch='8')), 'unexpected patch')
    expect_stop('MIT-BIH U at 29 epochs', mod(lambda T: T[('cls', Q.NEWM)][0].update(epochs_run='29')), 'epochs_run')
    expect_stop('MIT-BIH U at another sha', mod(lambda T: [r.update(sha='OTHER') for r in T[('cls', Q.NEWM)]]), 'gate sha')
    expect_stop('stored F 336 grid incomplete', mod(lambda T: T[('ett', Q.ST['F336b'])].pop()), 'missing')
    print(f'FAILED {len(FAIL)}: {FAIL}' if FAIL else 'ALL PASS', flush=True)
    raise SystemExit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
