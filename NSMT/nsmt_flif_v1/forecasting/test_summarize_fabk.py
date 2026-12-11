"""MODI 2026-12-11: tests of summarize_fabk.py on a planted tree (temporary folders; nothing in results/ is read or written).
Planted answers (MSE written with 6 decimals, so R is checked to 1e-3 %), ETT (vs base): fill = base x 0.985 -> better, bar pass; hq = base x 1.02 at 1.6x energy -> worse, bar fail;
kd = base x 0.995 -> no clear difference but bar pass (margins >= 0.001: the two rules can disagree); spt = base -> R 0, bar fail.
Spikformer(DE) = base x 1.04. MIT-BIH (vs base 0.920 / 0.921 / 0.922): fill +0.6 %p better; hq -0.3 no clear difference; kd -0.5
worse; spt +0.15 no clear difference, bar pass. Then every STOP case.
usage (forecasting folder): python test_summarize_fabk.py"""
import copy
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_fabk as Z  # noqa: E402

FAIL = []
SEEDS, DSS = Z.SEEDS, Z.DSS
BASE = {'ETTh1': 0.46, 'ETTh2': 0.40, 'ETTm1': 0.45, 'ETTm2': 0.35}
SJ = {'42': 1.0, '7': 1.002, '2026': 0.998}
FAC = dict(fill=(0.985, 20.0), hq=(1.02, 32.0), kd=(0.995, 20.0), spt=(1.0, 20.0))
MF = dict(fill=0.006, hq=-0.003, kd=-0.005, spt=0.0015)


def ok(name, cond, msg=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  {msg}' if msg else ''), flush=True)
    if not cond:
        FAIL.append(name)


def tags(x, ds):
    ptx = ('_pt' + Z.PTS.replace(',', '-')) if x == 'spt' else ''
    kdx = f'_kdw{Z.KDW[ds]}' if x == 'kd' else ''
    isx = Z.iso(x, ds) if x in Z.CH else '_'
    return ptx, kdx, isx


def ett_row(root, suite, x, ds, s, mse, sha, e=20.0):
    cond = Z.COND.get(x, x)
    ptx, kdx, isx = tags(x, ds)
    d = os.path.join(root, 'flog', suite, ds, 'p720', '261211', f'261211+{cond}{ptx}_hwd10{kdx}+seed{s}+model+x',
                     f'seed{s}_x{isx}nresms_wdx_hwd10_vpe4')
    r = dict(exp='x', ds=ds, pl='720', cond=cond, seed=s, mse=f'{mse:.6f}', mae=f'{mse * 0.95:.6f}', val_loss_best='0.8',
             syn_energy_uJ=f'{e:.4f}', rho_neo='0.05', best_epoch_val_epochs='3:0.8:13', params='1', time_s='99', seq_len='96',
             wdx='1', vpe='4', hwd='10', drop='0.1', pe='0', sha=sha, dir=d)
    if x == 'spt':
        r['pt'] = Z.PTS
    if x == 'kd':
        r['kdw'] = Z.KDW[ds]
    return r


def cls_row(root, suite, x, s, f1, sha, e=9.0):
    cond = Z.COND.get(x, x)
    ptx, kdx, isx = tags(x, 'MITBIH')
    d = os.path.join(root, 'clog', suite, 'MITBIH', '261211', f'261211+{cond}_lr0.01_v0_wdx{ptx}{kdx}+seed{s}+model+x',
                     f'seed{s}_x{isx}nresms_wdx')
    r = dict(exp='x', cond=cond, dataset='MITBIH', seed=s, lr='0.01', val='0', overall_acc='0.98', f1=f'{f1:.6f}',
             syn_energy_uJ=f'{e:.2f}', rho_neo='0.07', rho_hippo='0.1', epochs='30', epochs_run='30', params='1083264', time_s='600',
             pe='0', wdx='1', sha=sha, alpha='0.5', aux='0', dir=d)
    r.update({f'acc{i}': '0.9' for i in range(5)})
    r.update({f'f1_{i}': '0.9' for i in range(5)})
    if x == 'spt':
        r['pt'] = Z.PTS
    if x == 'kd':
        r['kdw'] = Z.KDW['MITBIH']
    return r


def plant():
    T = {}

    def add(kind, suite, r):
        T.setdefault((kind, suite), []).append(r)
    R = '@ROOT@'
    for ds in DSS:
        for s in SEEDS:
            b = BASE[ds] * SJ[s]
            add('ett', Z.ST['base'][0], ett_row(R, Z.ST['base'][0], Z.POP, ds, s, b, Z.ST['base'][2]))
            add('ett', Z.ST['D'][0], ett_row(R, Z.ST['D'][0], Z.WO, ds, s, b * 1.04, Z.ST['D'][2]))
            for x in Z.CH:
                f, e = FAC[x]
                add('ett', f'flif-v1-ett-{x}', ett_row(R, f'flif-v1-ett-{x}', x, ds, s, b * f, 'NEW', e=e))
    for i, s in enumerate(SEEDS):
        b = 0.92 + 0.001 * i
        add('cls', Z.STM['base'][0], cls_row(R, Z.STM['base'][0], Z.POP, s, b, Z.STM['base'][2]))
        add('cls', Z.STM['D'][0], cls_row(R, Z.STM['D'][0], Z.WO, s, b - 0.008, Z.STM['D'][2]))
        for x in Z.CH:
            add('cls', f'flif-v1-mitbih-{x}', cls_row(R, f'flif-v1-mitbih-{x}', x, s, b + MF[x], 'NEW'))
    add('cls', Z.STM['base'][0], cls_row(R, Z.STM['base'][0], 'rd_lif_memd', '42', 0.93, Z.STM['base'][2]))   # other cond (skipped)
    src = [x for x in T[('ett', Z.ST['base'][0])] if x['ds'] == 'ETTh1' and x['seed'] == '42'][0]
    g = dict(src); g['sha'] = 'NEW'; g['time_s'] = '101'; g['dir'] = src['dir'].replace(f'/flog/{Z.ST["base"][0]}/', f'/flog/{Z.GE}/')
    add('ett', Z.GE, g)
    src = [x for x in T[('cls', Z.STM['base'][0])] if x['cond'] == Z.POP and x['seed'] == '42'][0]
    g = dict(src); g['sha'] = 'NEW'; g['time_s'] = '700'; g['dir'] = src['dir'].replace(f'/clog/{Z.STM["base"][0]}/', f'/clog/{Z.GM}/')
    add('cls', Z.GM, g)
    return T


def write(T, root):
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
                os.makedirs(r['dir'], exist_ok=True)
    return res, cls


def run(T, gate_only=False, prep=None):
    root = os.path.realpath(tempfile.mkdtemp(prefix='tfabk_', dir='/dev/shm' if os.path.isdir('/dev/shm') else None))
    try:
        res, cls = write(T, root)
        if prep:
            prep(root)
        try:
            return (Z.gate(res, cls) if gate_only else Z.build(res, cls)), None
        except SystemExit as e:
            return None, str(e)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def expect_stop(name, T, frag, gate_only=False, prep=None):
    o, err = run(T, gate_only, prep)
    ok(f'stop: {name}', err is not None and err.startswith('STOP') and frag in err, (err or 'no STOP')[:200])


def main():
    T0 = plant()
    o, err = run(T0)
    ok('planted tree builds', o is not None, err or '')
    if o is None:
        print(f'FAILED {len(FAIL)}'); raise SystemExit(1)
    e, m = o['ett'], o['mit']
    ok('gate: 2 runs, sha NEW', o['gate']['sha'] == 'NEW' and 'G1' in o['gate'] and 'G2' in o['gate'])
    c = e['fill']['vs_base']
    ok('ETT fill better (R -1.5 %, 12 lower), bar pass', c['verdict'] == 'better' and abs(c['R'] + 1.5) < 1e-3 and c['lower'] == 12
       and c['bar'] == 'pass', f'R {c["R"]:.4f} bar {c["bar"]}')
    c = e['hq']['vs_base']
    ok('ETT hq worse (R +2 %), energy 1.6x, bar fail', c['verdict'] == 'worse' and abs(c['R'] - 2) < 1e-3 and abs(c['energy_x'] - 1.6) < 1e-9
       and c['bar'] == 'fail')
    c = e['kd']['vs_base']
    ok('ETT kd no clear difference (R -0.5 %) but bar pass (margins >= 0.001)', c['verdict'] == 'no clear difference'
       and abs(c['R'] + 0.5) < 1e-3 and c['bar'] == 'pass' and c['margin'][0] >= 0.001 and c['margin'][1] >= 0.001,
       f'margins {c["margin"]}')
    c = e['spt']['vs_base']
    ok('ETT spt R 0, bar fail', c['verdict'] == 'no clear difference' and abs(c['R']) < 1e-9 and c['bar'] == 'fail')
    c = e['fill']['vs_D']
    ok('report fill - Spikformer(DE): R = 100 (0.985 / 1.04 - 1)', abs(c['R'] - 100 * (0.985 / 1.04 - 1)) < 1e-3)
    c = m['fill']['vs_base']
    ok('MIT-BIH fill +0.6 %p better', c['verdict'] == 'better' and all(abs(x - 0.6) < 1e-6 for x in c['d']))
    ok('MIT-BIH hq -0.3 no clear difference', m['hq']['vs_base']['verdict'] == 'no clear difference' and abs(m['hq']['vs_base']['mean_d'] + 0.3) < 1e-6)
    ok('MIT-BIH kd -0.5 worse', m['kd']['vs_base']['verdict'] == 'worse' and abs(m['kd']['vs_base']['mean_d'] + 0.5) < 1e-6)
    c = m['spt']['vs_base']
    ok('MIT-BIH spt +0.15 no clear difference, bar pass', c['verdict'] == 'no clear difference' and c['bar'] == 'pass')
    ok('MIT-BIH base - Spikformer(DE) +0.8 %p', abs(m['base_vs_D']['mean_d'] - 0.8) < 1e-6)
    md = Z.markdown(o)
    ok('markdown renders', 'fill - base' in md and 'report spt - Spikformer(DE)' in md)
    o2, err = run({k: v for k, v in T0.items() if not any(k[1] == f'flif-v1-{t}-{x}' for t in ('ett', 'mitbih') for x in Z.CH)}, gate_only=True)
    ok('gate-only passes before the stage-2 suites exist', o2 is not None and o2['sha'] == 'NEW', err or '')

    def mod(f):
        T = copy.deepcopy(T0); f(T); return T
    E = lambda x: ('ett', f'flif-v1-ett-{x}')
    M = lambda x: ('cls', f'flif-v1-mitbih-{x}')
    expect_stop('SKIP line in a new suite', mod(lambda T: T[E('hq')].append({'_skip': 'SKIP x'})), 'SKIP')
    expect_stop('missing ETT row', mod(lambda T: T[E('fill')].pop()), 'missing')
    expect_stop('missing MIT-BIH seed', mod(lambda T: T[M('kd')].pop()), 'seeds')
    expect_stop('NaN MSE', mod(lambda T: T[E('spt')][0].update(mse='nan')), 'finite')
    expect_stop('NaN f1', mod(lambda T: T[M('spt')][0].update(f1='nan')), 'not finite')
    expect_stop('NaN in an unjudged ETT column (last_mse)', mod(lambda T: T[E('hq')][0].update(last_mse='nan')), 'not finite')
    expect_stop('NaN in an unjudged MIT-BIH column (f1_0)', mod(lambda T: T[M('fill')][1].update(f1_0='nan')), 'not finite')
    expect_stop('inf inside a compound field', mod(lambda T: T[E('kd')][0].update(best_epoch_val_epochs='3:inf:13')), 'not finite')
    expect_stop('NaN in a stored base row', mod(lambda T: T[('ett', Z.ST['base'][0])][3].update(rho_neo='nan')), 'not finite')
    expect_stop('gate-only: stored ETT base at another training sha',
                mod(lambda T: [r.update(sha='xxx') for r in T[('ett', Z.ST['base'][0])]]), 'gate G1: stored row training sha', gate_only=True)
    expect_stop('gate-only: stored MIT-BIH base at another training sha',
                mod(lambda T: [r.update(sha='xxx') for r in T[('cls', Z.STM['base'][0])] if r['cond'] == Z.POP]),
                'gate G2: stored row training sha', gate_only=True)
    expect_stop('gate ETT MSE differs', mod(lambda T: T[('ett', Z.GE)][0].update(mse='0.111111')), 'gate G1')
    expect_stop('gate MIT-BIH f1 differs', mod(lambda T: T[('cls', Z.GM)][0].update(f1='0.900000')), 'gate G2')
    expect_stop('gate suite with an extra row', mod(lambda T: T[('ett', Z.GE)].append(dict(T[('ett', Z.GE)][0]))), 'rows, want 1')
    expect_stop('gate runs at two shas', mod(lambda T: T[('cls', Z.GM)][0].update(sha='OTHER')), 'two code versions')
    expect_stop('new suite at another sha than the gate', mod(lambda T: [r.update(sha='OTHER') for r in T[E('kd')]]), 'gate sha')
    expect_stop('two shas inside a new suite', mod(lambda T: T[E('kd')][0].update(sha='OTHER')), 'code versions')
    expect_stop('stored base suite at another training sha', mod(lambda T: [r.update(sha='xxx') for r in T[('ett', Z.ST['base'][0])]]), 'training sha')
    expect_stop('stored MIT-BIH Spikformer(DE) at another training sha', mod(lambda T: [r.update(sha='xxx') for r in T[('cls', Z.STM['D'][0])]]),
                'training sha')
    expect_stop('foreign cond in a new suite', mod(lambda T: T[E('fill')].append(ett_row('@ROOT@', 'flif-v1-ett-fill', 'hq', 'ETTh1', '42', 0.4, 'NEW'))),
                'unexpected row')
    expect_stop('override field (lr) in a new row', mod(lambda T: T[E('hq')][0].update(lr='0.001')), 'unexpected row')
    expect_stop('kd row with another kd weight', mod(lambda T: T[E('kd')][0].update(kdw='3')), 'unexpected row')
    expect_stop('spt row with another pt', mod(lambda T: T[E('spt')][0].update(pt='2,4,8,16')), 'unexpected row')
    expect_stop('kdw on a fill row', mod(lambda T: T[E('fill')][0].update(kdw='1')), 'unexpected row')
    expect_stop('MIT-BIH kd row with another kd weight', mod(lambda T: T[M('kd')][0].update(kdw='1')), 'kdw=')
    expect_stop('MIT-BIH fill row with pt', mod(lambda T: T[M('fill')][0].update(pt=Z.PTS)), 'kdw=')
    expect_stop('MIT-BIH row with patch', mod(lambda T: T[M('hq')][0].update(patch='8')), 'unexpected patch')
    expect_stop('run folder without the change marker', mod(lambda T: T[E('fill')][0].update(dir=T[E('fill')][0]['dir'].replace('_nifirst_', '_'))),
                'tag')
    expect_stop('MIT-BIH run folder without the change marker', mod(lambda T: T[M('hq')][0].update(dir=T[M('hq')][0]['dir'].replace('_nfh_', '_'))),
                'tag')
    expect_stop('duplicate cell', mod(lambda T: T[E('hq')].append(dict(T[E('hq')][0]))), 'duplicate row')
    expect_stop('a row pointing at another seed\'s folder', mod(lambda T: T[E('hq')][1].update(dir=T[E('hq')][0]['dir'])), 'tag')

    def symlink_prep(root):
        p = T0[E('spt')][2]['dir'].replace('@ROOT@', root)
        shutil.rmtree(p)
        tgt = os.path.join(root, 'elsewhere'); os.makedirs(tgt, exist_ok=True)
        os.symlink(tgt, p)
    expect_stop('symbolic-link run folder', T0, 'symbolic link', prep=symlink_prep)

    def missing_prep(root):
        shutil.rmtree(T0[M('fill')][0]['dir'].replace('@ROOT@', root))
    expect_stop('run folder missing on disk', T0, 'missing on disk', prep=missing_prep)
    print(f'FAILED {len(FAIL)}: {FAIL}' if FAIL else 'ALL PASS', flush=True)
    raise SystemExit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
