"""MODI 2026-12-16 (qa17): tests of summarize_qa17.py on planted rows. The registered tables below are typed here, not derived from the
judge (Codex U P2: independent test tables). Stored rows are the real committed raw.txt files, copied into a scratch tree; new rows and
gate rows are planted with folder names from qa17_config_manifest.json. No GPU, no training.
usage (forecasting folder): python test_summarize_qa17.py
"""
import contextlib
import copy
import io
import math
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_qa17 as J  # noqa: E402

FAIL, CNT = [], [0, 0]


def ok(name, cond, msg=''):
    CNT[0 if cond else 1] += 1
    if not cond:
        FAIL.append(name)
        print(f'FAIL {name}  {msg}')


SEEDS = ('42', '7', '2026')
P, SF = 'rd_pop_lif_memd', 'spkall_lif'
# ---- independent registered tables
E18T = {'F': (P, 'neo', 'real'), 'FR': (P, 'none', 'real'), 'L': (P + '_lf', 'neo', 'real'), 'LR': (P + '_lf', 'none', 'real'),
        'M': (P + '_nml', 'none', 'real'), 'P': (P + '_npos', 'none', 'real'), 'FC': (P, 'neo', 'blank'), 'FS': (P, 'neo', 'shuffle'),
        'D24': (SF, 'none', 'real'), 'D83': (SF, 'all', 'real')}
WANT = {f'E18:{k}': ('ett', 'flif-v1-ett-qa17e18', c, 'ETTh2', '96', '336', '1', None, '240', u, m) for k, (c, u, m) in E18T.items()}
for ds in ('ETTh2', 'ETTm2'):
    for pl in ('96', '720'):
        WANT[f'P32:F32:{ds}:{pl}'] = ('ett', 'flif-v1-ett-qa17p32', P, ds, pl, '96', '0', '32', None, None, None)
        WANT[f'P32:D32:{ds}:{pl}'] = ('ett', 'flif-v1-ett-qa17p32', SF, ds, pl, '96', '0', '32', None, None, None)
    WANT[f'P32:D8:{ds}:96'] = ('ett', 'flif-v1-ett-qa17p32', SF, ds, '96', '96', '0', None, None, None, None)
WANT.update({'MIT:F32:0': ('mit', 'flif-v1-mitbih-qa17v', P, None, None, None, '0', '32', None, None, None),
             'MIT:F32:1': ('mit', 'flif-v1-mitbih-qa17vb', P, None, None, None, '1', '32', None, None, None),
             'MIT:F16:1': ('mit', 'flif-v1-mitbih-qa17vb', P, None, None, None, '1', None, None, None, None),
             'MIT:D32:1': ('mit', 'flif-v1-mitbih-qa17vb', SF, None, None, None, '1', '32', None, None, None),
             'MIT:D16:1': ('mit', 'flif-v1-mitbih-qa17vb', SF, None, None, None, '1', None, None, None, None)})
WSTORED = {'P32:F8:ETTh2:96': ('flif-v1-ett-hdrop0.1h96', '8b386324b'), 'P32:F8:ETTm2:96': ('flif-v1-ett-hdrop0.1h96', '8b386324b'),
           'P32:F8:ETTh2:720': ('flif-v1-ett-hdrop0.1', '1bc86ed99'), 'P32:F8:ETTm2:720': ('flif-v1-ett-hdrop0.1', '1bc86ed99'),
           'P32:D8:ETTh2:720': ('flif-v1-ett-hd01-wo96', '024e4ef91'), 'P32:D8:ETTm2:720': ('flif-v1-ett-hd01-wo96', '024e4ef91'),
           'MIT:F16:0': ('flif-v1-mitbih-tok', '6ea4f79c1')}
# training batches per epoch (batch 64): ceil(train windows / 64); train windows = 8640 (ETTh2) or 34560 (ETTm2) - seq_len - pl + 1
WSTEPS = {('ETTh2', '96', '96'): 133, ('ETTh2', '720', '96'): 123, ('ETTm2', '96', '96'): 538, ('ETTm2', '720', '96'): 528,
          ('ETTh2', '96', '336'): 129}
# recent-mean forecast on the test windows (registered; recomputed independently at registration)
WMEAN0 = {('ETTh2', '96'): (0.352984, 0.387216), ('ETTh2', '720'): (0.450991, 0.460395), ('ETTm2', '96'): (0.229412, 0.307089),
          ('ETTm2', '720'): (0.433103, 0.418852)}
WGATES = {'G:F:ETTh2:96': 'P32:F8:ETTh2:96', 'G:F:ETTh2:720': 'P32:F8:ETTh2:720', 'G:D:ETTh2:720': 'P32:D8:ETTh2:720',
          'G:MIT:F16:0': 'MIT:F16:0'}


def t_tables():
    got = {k: (x['task'], x['suite'], x['cond'], x.get('ds'), x.get('pl'), x.get('seq'), x['pe'], x['patch'], x.get('prefix'),
               x.get('puse'), x.get('pmode')) for k, x in J.NEW.items()}
    ok('tables: new cells = the registered table (25 cells, 75 runs)', got == WANT and len(got) * 3 == 75,
       str(set(got.items()) ^ set(WANT.items()))[:300])
    ok('tables: stored cells', {k: (v[0]['suite'], v[1]) for k, v in J.STORED.items()} == WSTORED)
    ok('tables: gates', {k: v[1] for k, v in J.GATES.items()} == WGATES and all(v[0]['suite'] in (J.GE, J.GM) for v in J.GATES.values()))
    ok('tables: suites', (J.GE, J.GM, J.SE, J.SP, J.MV, J.MVB) == ('flif-v1-ett-qa17-repro', 'flif-v1-mitbih-qa17-repro',
                                                                   'flif-v1-ett-qa17e18', 'flif-v1-ett-qa17p32', 'flif-v1-mitbih-qa17v',
                                                                   'flif-v1-mitbih-qa17vb'))
    ok('tables: base commit / tag', J.BASE_SHA == 'f8edac271' and J.TAG == 'exp/nsmt-flif-neo-20261216-qa17-prereg')
    ok('tables: steps per epoch', J.STEPS == WSTEPS and all(WSTEPS[(ds, pl, sq)] == math.ceil(((8640 if ds == 'ETTh2' else 34560) - int(sq)
                                                                                                 - int(pl) + 1) / 64)
                                                          for ds, pl, sq in WSTEPS))
    ok('tables: recent-mean forecast', J.MEAN0 == WMEAN0 and J.DEGEN_TOL == 1e-3)
    m = J.manifest()
    ok('manifest: 29 cells = new + gates', len(m['cells']) == 29 and set(m['cells']) == set(WANT) | set(WGATES))


# ---- scratch tree
class Tree:
    def __init__(self):
        self.d = tempfile.mkdtemp(prefix='tq17_')
        self.roots = {'ett': os.path.join(self.d, 'ett'), 'mit': os.path.join(self.d, 'mit')}
        for k, v in WSTORED.items():
            task = 'mit' if k.startswith('MIT') else 'ett'
            src = os.path.join(HERE if task == 'ett' else J.CLSR, 'results', v[0], 'raw.txt')
            dst = os.path.join(self.roots[task], 'results', v[0], 'raw.txt')
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst))
                shutil.copy(src, dst)
        J.ROOTS = dict(self.roots)
        J._RAW.clear()
        self.rows = {}                                    # suite -> list of row dicts (new and gate suites)

    def close(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def path(self, x, k, s):
        c = J.manifest()['cells'][k]
        loc = [x['suite'], x['ds'], f'p{x["pl"]}'] if x['task'] == 'ett' else [x['suite'], 'MITBIH']
        return os.path.join(self.roots[x['task']], 'log', *loc, '261216', '261216+' + c['run_dir'].replace('{seed}', s),
                            c['base'].replace('{seed}', s))

    def write(self):
        J._RAW.clear()
        for su, rows in self.rows.items():
            task = 'mit' if 'mitbih' in su else 'ett'
            p = os.path.join(self.roots[task], 'results', su, 'raw.txt')
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, 'w') as f:
                for r in rows:
                    f.write(r if isinstance(r, str) else 'RESULT ' + ' '.join(f'{a}={b}' for a, b in r.items()) + '\n')


SHA = 'abc1234'


def stored(key, s):
    J._RAW.clear()
    return dict(J.load_stored(key)[s])


def new_row(T, k, s, metric, energy, mae=None):
    """a planted row of cell k, seed s: the field layout of a stored row of the same runner, the cell's identity fields"""
    x = J.NEW[k] if k in J.NEW else J.GATES[k][0]
    if x['task'] == 'ett':
        tpl = stored('P32:D8:ETTh2:720' if x['cond'] == SF else 'P32:F8:ETTh2:96', '42')
        d = {kk: v for kk, v in tpl.items() if kk not in ('pe', 'sha', 'dir')}
        n = WSTEPS[(x['ds'], x['pl'], x['seq'])]
        d.update(ds=x['ds'], pl=x['pl'], cond=x['cond'], seed=s, seq_len=x['seq'], n=J.NTEST[(x['ds'], x['pl'])],
                 mse=f'{metric:.6f}', mae=f'{(mae if mae is not None else metric * 1.1):.6f}', syn_energy_uJ=f'{energy:.6f}',
                 params=str(J.manifest()['cells'][k]['params']), time_s='100', val_loss_best='0.312345',
                 best_epoch_val_epochs=f'5:0.312345:16:{math.ceil(n * 3 / 4)}/{n}')
        if x['patch']:
            d.update(patch=x['patch'], stride=x['stride'])
        if x['prefix']:
            d.update(prefix=x['prefix'], puse=x['puse'], pmode=x['pmode'])
        d.update(pe=x['pe'], sha=SHA, dir=T.path(x, k, s))
    else:
        tpl = stored('MIT:F16:0', '42')
        d = {kk: v for kk, v in tpl.items() if kk not in ('pe', 'wdx', 'sha', 'alpha', 'aux', 'dir')}
        d.update(cond=x['cond'], seed=s, val_f1=f'{metric:.6f}', syn_energy_uJ=f'{energy:.2f}', params=str(J.manifest()['cells'][k]['params']),
                 time_s='100', rho_neo='None' if x['cond'] == SF else '0.1')
        d.update(pe=x['pe'], wdx='1')
        if x['patch']:
            d.update(patch=x['patch'], stride=x['stride'])
        d.update(sha=SHA, alpha='0.5', aux='0.1' if x['cond'] == SF else '0', dir=T.path(x, k, s))
    if x['cond'] == SF:
        d['rho_neo'] = 'None'
    return d


def gate_rows(T):
    for gk, (x, key) in J.GATES.items():
        r = stored(key, '42')
        r.update(time_s='1', sha=SHA, dir=T.path(x, gk, '42'))
        T.rows.setdefault(x['suite'], []).append(r)


BASE = {'42': 0.300000, '7': 0.302000, '2026': 0.298000}


def plant(T, e18=None, p32=None, mit=None):
    """default scenario: E18 A and HU pass, direct not shown, order shown; P32 F better (8 / 12), D worse; MIT E1 no clear difference"""
    f = dict(D24=1.0, D83=0.98, F=0.97, FR=1.0, L=0.975, LR=1.0, M=1.01, P=1.0, FC=0.995, FS=0.99)
    f.update(e18 or {})
    for c, v in f.items():
        for s in SEEDS:
            m = v(s) if callable(v) else BASE[s] * v
            T.rows.setdefault(J.SE, []).append(new_row(T, f'E18:{c}', s, m, 10.0 if c.startswith('D') else 11.0))
    # P32: F32 = F8 x factor (8 pairs 0.98, 4 pairs 1.005), D32 = D8 x 1.02; D8 H96 planted
    fac = p32 or {}
    i = 0
    for ds in ('ETTh2', 'ETTm2'):
        for s in SEEDS:
            T.rows.setdefault(J.SP, []).append(new_row(T, f'P32:D8:{ds}:96', s, 0.25 + 0.001 * i, 12.0))
            i += 1
    J._RAW.clear()
    T.write()
    j = 0
    for ds in ('ETTh2', 'ETTm2'):
        for pl in ('96', '720'):
            for s in SEEDS:
                f8 = stored(f'P32:F8:{ds}:{pl}', s)
                d8 = (next(r for r in T.rows[J.SP] if r['ds'] == ds and r['pl'] == '96' and r['seed'] == s and r['cond'] == SF)
                      if pl == '96' else stored(f'P32:D8:{ds}:{pl}', s))
                fr = fac.get('F', lambda jj: 0.98 if jj < 8 else 1.005)(j)
                er = fac.get('FE', 1.0)
                T.rows[J.SP].append(new_row(T, f'P32:F32:{ds}:{pl}', s, float(f8['mse']) * fr, float(f8['syn_energy_uJ']) * er,
                                            mae=float(f8['mae']) * fr))
                T.rows[J.SP].append(new_row(T, f'P32:D32:{ds}:{pl}', s, float(d8['mse']) * 1.02, float(d8['syn_energy_uJ']),
                                            mae=float(d8['mae']) * 1.02))
                j += 1
    # MIT: F16:0 stored; F32:0 = F16:0 + delta; others planted
    md = mit or {}
    for i, s in enumerate(SEEDS):
        f16 = stored('MIT:F16:0', s)
        b = float(f16['val_f1'])
        T.rows.setdefault(J.MV, []).append(new_row(T, 'MIT:F32:0', s, b + md.get('d', (0.007, 0.006, -0.001))[i],
                                                   float(f16['syn_energy_uJ']) * md.get('e', 1.0)))
        for k, off in (('F32:1', 0.004), ('F16:1', 0.003), ('D32:1', 0.0), ('D16:1', 0.001)):
            T.rows.setdefault(J.MVB, []).append(new_row(T, f'MIT:{k}', s, b + off, 8.0))
    gate_rows(T)
    T.write()


def run(T, **kw):
    J._RAW.clear()
    return J.build(SHA, check_code=False, check_art=False, **kw)


def stops(T, fn, want):
    """fn stops (J.Stop) and the STOP message contains want (12-16, Codex W P2-10: the intended reason, not any stop)"""
    J._RAW.clear()
    if T is not None:
        T.write()
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            fn()
    except J.Stop:
        msg = buf.getvalue()
        if want and want not in msg:
            print(f'  stopped for another reason: {msg.strip()[:200]} (want {want!r})')
            return False
        return True
    except Exception as e:               # noqa: BLE001
        print(f'  unexpected {type(e).__name__}: {e}')
        return False
    return False


def t_default():
    T = Tree()
    try:
        plant(T)
        o = run(T)
        E = o['E18']
        ok('E18 default: A better (R -2 %, 3 / 3)', E['A']['verdict'] == 'better' and abs(E['A']['R'] + 2) < 1e-6 and E['A']['lower'] == 3)
        ok('E18 default: HU all better', all(c['verdict'] == 'better' for c in E['HU'].values()))
        ok('E18 default: label = passed, direct not shown', E['label'].startswith('E18 passed') and 'direct superiority (F vs L) not shown'
           in E['label'], E['label'])
        ok('E18 default: order-sensitive', E['order'].startswith('order-sensitive'))
        ok('E18 default: F-M reported (F 0.97 vs M 1.01)', E['report']['F-M']['verdict'] == 'better')
        ok('E18 default: margins = mean over seeds', abs(E['HU']['F-FR']['margin_mse'] - 0.03 * st_mean(BASE.values())) < 2e-6)
        C1 = o['P32']['cmp']['C1 F32-F8']
        ok('P32 default: C1 better with 8 / 12 lower', C1['verdict'] == 'better' and C1['lower'] == 8 and C1['n'] == 12, str(C1['R']))
        ok('P32 default: C2 worse (12 / 12 higher)', o['P32']['cmp']['C2 D32-D8']['verdict'] == 'worse')
        ok('P32 default: label F', 'clearly better' in o['P32']['label_F'])
        E1 = o['MIT']['cmp']['E1 F32-F16 bias off']
        ok('MIT default: E1 mean +0.40, no clear difference', E1['verdict'] == 'no clear difference' and abs(E1['mean_d'] - 0.4) < 1e-6,
           str(E1['mean_d']))
        ok('MIT default: label off', 'no basis to switch' in o['MIT']['label_off'])
        ok('gates: 4 rows', len(o['gates']) == 4)
        ok('rows: 75', o['rows'] == 75)
        md = J.markdown(o)
        ok('markdown renders', '## E18' in md and 'E18 label' in md and '## cells' in md)
    finally:
        T.close()


def st_mean(v):
    v = list(v)
    return sum(v) / len(v)


def t_scenarios():
    # HU fail: F not lower than FR in seed 7
    T = Tree()
    try:
        plant(T, e18=dict(FR=lambda s: BASE[s] * (0.96 if s == '7' else 1.0)))
        o = run(T)
        ok('E18 HU fail -> (라)', o['E18']['HU']['F-FR']['verdict'] != 'better' and 'history utility failed' in o['E18']['label']
           and '(라)' in o['E18']['label'], o['E18']['label'])
    finally:
        T.close()
    T = Tree()
    try:
        plant(T, e18=dict(D83=1.0))
        o = run(T)
        ok('E18 A fail + HU pass -> recorded, (라)', 'history utility passed without stage A' in o['E18']['label'], o['E18']['label'])
    finally:
        T.close()
    T = Tree()
    try:
        plant(T, e18=dict(D83=1.0, F=1.0))
        o = run(T)
        ok('E18 both fail -> (라)', o['E18']['label'].startswith('stage A and history utility both failed'), o['E18']['label'])
    finally:
        T.close()
    T = Tree()
    try:                                  # direct shown: L clearly above F
        plant(T, e18=dict(L=1.0))
        o = run(T)
        ok('E18 pass with direct shown: no caveat', o['E18']['label'].startswith('E18 passed') and 'not shown' not in o['E18']['label'])
    finally:
        T.close()
    T = Tree()
    try:                                  # rounding boundary: F = 0.99 FR exactly, printed values -> R = -1 % at the corner
        fr = {'42': 0.300000, '7': 0.400000, '2026': 0.500000}
        plant(T, e18=dict(FR=lambda s: fr[s], F=lambda s: fr[s] * 0.99))
        o = run(T)
        ok('E18 rounding boundary -> withheld', o['E18']['HU']['F-FR']['rounding'] != 'stable' and o['E18']['label'].startswith('withheld')
           and any('HU F-FR' in f for f in o['rounding_flags']), o['E18']['label'])
    finally:
        T.close()
    T = Tree()
    try:                                  # 7 of 12 lower -> no clear difference
        plant(T, p32=dict(F=lambda j: 0.98 if j < 7 else 1.005))
        o = run(T)
        ok('P32 7 / 12 lower -> no clear difference', o['P32']['cmp']['C1 F32-F8']['verdict'] == 'no clear difference')
    finally:
        T.close()
    T = Tree()
    try:                                  # efficiency: +0.3 % everywhere at 0.6x energy
        plant(T, p32=dict(F=lambda j: 1.003, FE=0.6))
        o = run(T)
        c = o['P32']['cmp']['C1 F32-F8']
        ok('P32 efficiency met', c['verdict'] == 'no clear difference' and c['efficiency'] == 'met' and 'efficiency criterion' in o['P32']['label_F'],
           f"{c['efficiency']} {c['energy_x']}")
    finally:
        T.close()
    T = Tree()
    try:                                  # efficiency not met at 0.75x
        plant(T, p32=dict(F=lambda j: 1.003, FE=0.75))
        o = run(T)
        ok('P32 efficiency not met at 0.75x', o['P32']['cmp']['C1 F32-F8']['efficiency'] == 'not met')
    finally:
        T.close()
    T = Tree()
    try:                                  # MIT E1 better: +0.7 / +0.6 / +0.4
        plant(T, mit=dict(d=(0.007, 0.006, 0.004)))
        o = run(T)
        ok('MIT E1 better', o['MIT']['cmp']['E1 F32-F16 bias off']['verdict'] == 'better' and 'clearly better' in o['MIT']['label_off'])
    finally:
        T.close()
    T = Tree()
    try:                                  # MIT efficiency: -0.1 %p everywhere at 0.5x energy
        plant(T, mit=dict(d=(-0.001, -0.001, -0.001), e=0.5))
        o = run(T)
        c = o['MIT']['cmp']['E1 F32-F16 bias off']
        ok('MIT efficiency met', c['efficiency'] == 'met' and 'efficiency criterion' in o['MIT']['label_off'], f"{c['efficiency']} {c['energy_x']}")
    finally:
        T.close()


def t_withholding():
    """12-16 (Codex W P1-1, P1-4): collapsed runs withhold the labels; rounding boundaries reach order / practicality"""
    T = Tree()
    try:                                  # D83 collapsed at the recent-mean forecast in one seed
        m0, a0 = WMEAN0[('ETTh2', '96')]
        plant(T, e18=dict(D83=lambda s: m0 if s == '7' else BASE[s] * 0.98))
        for r in T.rows[J.SE]:
            if r['cond'] == SF and r['puse'] == 'all' and r['seed'] == '7':
                r['mae'] = f'{a0:.6f}'
        T.write()
        o = run(T)
        E = o['E18']
        ok('E18 collapsed D83 seed 7 -> label withheld (recipe failure)', E['label'].startswith('withheld: recipe failure')
           and 'E18:D83 seed 7' in E['label'] and E['degenerate'] == ['E18:D83 seed 7'], E['label'])
        ok('E18 collapsed -> order and practicality withheld', E['order'].startswith('withheld') and E['practicality'].startswith('withheld'))
        ok('markdown lists the collapsed run', 'E18:D83 seed 7' in J.markdown(o))
    finally:
        T.close()
    T = Tree()
    try:                                  # within 0.1 % but not both metrics -> not collapsed
        m0, a0 = WMEAN0[('ETTh2', '96')]
        plant(T, e18=dict(D83=lambda s: m0 * 1.0009 if s == '7' else BASE[s] * 0.98))
        o = run(T)
        ok('E18 MSE near the recent-mean forecast but MAE not -> not collapsed', o['E18']['degenerate'] == [])
    finally:
        T.close()
    T = Tree()
    try:                                  # P32 F32 collapsed in one pair
        plant(T, p32=dict(F=lambda j: (WMEAN0[('ETTh2', '96')][0] / 0.2895) if j == 0 else 0.98))
        r0 = next(r for r in T.rows[J.SP] if r['cond'] == P and r['ds'] == 'ETTh2' and r['pl'] == '96' and r['seed'] == '42')
        r0.update(mse=f"{WMEAN0[('ETTh2', '96')][0]:.6f}", mae=f"{WMEAN0[('ETTh2', '96')][1]:.6f}")
        T.write()
        o = run(T)
        ok('P32 collapsed F32 -> label_F withheld, label_D not', o['P32']['label_F'].split(': ', 1)[1].startswith('withheld: recipe failure')
           and 'recipe failure' not in o['P32']['label_D'], o['P32']['label_F'])
    finally:
        T.close()
    T = Tree()
    try:                                  # Codex W example: F - FR bar flips within rounding -> label withheld, practicality withheld
        plant(T, e18=dict(F=lambda s: 0.290000, FR=lambda s: 0.300000))
        for r in T.rows[J.SE]:
            if r['cond'] == P and r['puse'] in ('neo', 'none') and r['pmode'] == 'real':
                r['mae'] = '0.329000' if r['puse'] == 'neo' else '0.330000'
                r['syn_energy_uJ'] = '10.000000'
        T.write()
        o = run(T)
        c = o['E18']['HU']['F-FR']
        ok('F-FR bar boundary: both readings kept', c['rounding'] != 'stable' and c['alt'].get('bar') == ['below', 'pass'], str(c.get('alt')))
        ok('F-FR bar boundary: E18 label withheld, practicality withheld', o['E18']['label'].startswith('withheld (rounding')
           and 'withheld' in o['E18']['practicality'], o['E18']['practicality'])
        ok('markdown shows both readings', 'boundary: bar below / pass' in J.markdown(o))
    finally:
        T.close()
    T = Tree()
    try:                                  # F - FS verdict boundary -> order withheld (not 'not shown')
        fs = {'42': 0.300000, '7': 0.400000, '2026': 0.500000}
        plant(T, e18=dict(FS=lambda s: fs[s], F=lambda s: fs[s] * 0.99))
        o = run(T)
        ok('F-FS boundary -> order withheld', o['E18']['report']['F-FS']['rounding'] != 'stable' and o['E18']['order'].startswith('withheld'),
           o['E18']['order'])
    finally:
        T.close()
    T = Tree()
    try:                                  # A nominally not better but at the boundary -> withheld
        plant(T, e18=dict(D83=lambda s: {'42': 0.300000, '7': 0.400000, '2026': 0.500000}[s] * 0.990001,
                          D24=lambda s: {'42': 0.300000, '7': 0.400000, '2026': 0.500000}[s]))
        o = run(T)
        ok('A nominally no clear difference at the boundary -> withheld', o['E18']['A']['verdict'] != 'better'
           and o['E18']['A']['rounding'] != 'stable' and o['E18']['label'].startswith('withheld'), o['E18']['label'])
    finally:
        T.close()
    T = Tree()
    try:                                  # MIT E1 worse: -0.7 / -0.6 / -0.3 (mean -0.533)
        plant(T, mit=dict(d=(-0.007, -0.006, -0.003)))
        o = run(T)
        ok('MIT E1 worse', o['MIT']['cmp']['E1 F32-F16 bias off']['verdict'] == 'worse' and 'clearly worse' in o['MIT']['label_off'])
    finally:
        T.close()
    T = Tree()
    try:                                  # MIT E1 mean exactly at -0.5 after rounding -> withheld
        plant(T, mit=dict(d=(-0.005, -0.005, -0.005)))
        o = run(T)
        ok('MIT E1 boundary -> withheld', 'withheld' in o['MIT']['label_off'], o['MIT']['label_off'])
    finally:
        T.close()


def t_stops():
    cases = []

    def mut(name, f, want=''):
        cases.append((name, f, want))

    mut('non-RESULT line in a new suite', lambda T: T.rows[J.SE].append('SKIP(rc=1, no result) ds=ETTh2 pl=96 cond=x seed=42\n'),
        'not a RESULT line')
    mut('duplicate seed', lambda T: T.rows[J.SE].append(dict(T.rows[J.SE][0])), 'duplicate seed')
    mut('missing seed', lambda T: T.rows[J.SE].pop(0), "seeds ['2026', '7'] (want")
    mut('unregistered condition', lambda T: T.rows[J.SE].append(dict(T.rows[J.SE][0], cond=P + '_nqu')), 'unexpected row (0 registered')
    mut('wrong sha', lambda T: T.rows[J.SE][0].update(sha='deadbee'), 'training sha deadbee')
    mut('wrong run folder base', lambda T: T.rows[J.SE][0].update(dir=T.rows[J.SE][0]['dir'] + 'x'), 'run folder is not the registered name')
    mut('run folder in another suite', lambda T: T.rows[J.SE][0].update(dir=T.rows[J.SE][0]['dir'].replace(J.SE, J.SP)),
        'run folder is not the registered name')
    mut('params', lambda T: T.rows[J.SE][0].update(params='1'), 'params=1')
    mut('field missing', lambda T: T.rows[J.SE][0].pop('kappa'), 'fields differ from the registered set')
    mut('extra registered-option field', lambda T: T.rows[J.SE][0].update(lr='0.001'), 'unexpected row (0 registered')
    mut('test-set size', lambda T: T.rows[J.SE][0].update(n='1871519'), 'registered test-set size')
    mut('rho_neo None on a dual-path row', lambda T: next(r for r in T.rows[J.SE] if r['cond'] == P).update(rho_neo='None'),
        'rho_neo=None is not a number')
    mut('rho_neo on Spikformer(DE)', lambda T: next(r for r in T.rows[J.SE] if r['cond'] == SF).update(rho_neo='0.1'), 'want None')
    mut('mse <= 0', lambda T: T.rows[J.SE][0].update(mse='0.000000'), 'mse=0.000000 <= 0')
    mut('mse nan', lambda T: T.rows[J.SE][0].update(mse='nan'), 'not finite')
    mut('best epoch >= epochs run', lambda T: T.rows[J.SE][0].update(best_epoch_val_epochs='16:0.312345:16:97/129'),
        'best_epoch_val_epochs')
    mut('best-epoch loss != val_loss_best', lambda T: T.rows[J.SE][0].update(best_epoch_val_epochs='5:0.312346:16:97/129'),
        'best_epoch_val_epochs')
    mut('steps per epoch of another input length', lambda T: T.rows[J.SE][0].update(best_epoch_val_epochs='5:0.312345:16:100/133'),
        'best_epoch_val_epochs')
    mut('step not a validation point', lambda T: T.rows[J.SE][0].update(best_epoch_val_epochs='5:0.312345:16:96/129'),
        'best_epoch_val_epochs')
    mut('MIT val_f1 > 1', lambda T: T.rows[J.MV][0].update(val_f1='1.200000'), 'val_f1=1.200000 outside')
    mut('MIT epochs_run 29', lambda T: T.rows[J.MV][0].update(epochs_run='29'), 'unexpected row (0 registered')
    mut('gate differs from stored (mse)', lambda T: T.rows[J.GE][0].update(mse='0.290778'), "differs from the stored row in ['mse']")
    mut('gate sha', lambda T: T.rows[J.GE][0].update(sha='deadbee'), 'training sha deadbee')
    mut('gate extra row', lambda T: T.rows[J.GE].append(dict(T.rows[J.GE][0])), '4 rows, want 3')
    mut('MIT gate differs (val_f1)', lambda T: T.rows[J.GM][0].update(val_f1='0.912216'), "differs from the stored row in ['val_f1']")
    for name, f, want in cases:
        T = Tree()
        try:
            plant(T)
            f(T)
            ok(f'stop: {name} (reason: {want})', want and stops(T, lambda: run(T), want))
        finally:
            T.close()
    T = Tree()                            # a stored row changed -> content hash
    try:
        plant(T)
        p = os.path.join(T.roots['ett'], 'results', 'flif-v1-ett-hdrop0.1h96', 'raw.txt')
        s = open(p).read()
        open(p, 'w').write(s.replace('mse=0.290516', 'mse=0.290517', 1))
        ok('stop: stored row changed (hash)', 'mse=0.290516' in s and stops(T, lambda: run(T), 'differ from the content fixed at registration'))
    finally:
        T.close()


def t_partial():
    """12-16 (Codex W P2-14): --partial passes on an incomplete set of rows and stops on a bad one"""
    T = Tree()
    try:
        plant(T)
        T.rows[J.SE] = T.rows[J.SE][:4]
        del T.rows[J.MV]
        T.write()
        p = os.path.join(T.roots['mit'], 'results', J.MV, 'raw.txt')
        if os.path.exists(p):
            os.remove(p)
        J._RAW.clear()
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                n = J.partial(SHA, check_art=False)
            ok('partial: 4 E18 rows + P32 + MIT vb rows, a missing suite -> PARTIAL PASS', 'PARTIAL PASS' in buf.getvalue()
               and n == 4 + len(T.rows[J.SP]) + len(T.rows[J.MVB]), buf.getvalue().strip()[:120])
        except J.Stop:
            ok('partial: incomplete rows pass', False, buf.getvalue().strip()[:200])
        T.rows[J.SE][1] = dict(T.rows[J.SE][1], sha='deadbee')
        ok('partial: a row with another sha stops', stops(T, lambda: J.partial(SHA, check_art=False), 'training sha deadbee'))
        T.rows[J.SE][1] = dict(T.rows[J.SE][0])
        ok('partial: a repeated row stops', stops(T, lambda: J.partial(SHA, check_art=False), 'unexpected, unregistered or repeated row'))
    finally:
        T.close()


def t_code_and_cfg():
    ok('outside_change: an unregistered training file is reported', J.outside_change(['NSMT/nsmt_flif_v1/classification/layers.py']) != [])
    ok('outside_change: registered files and results pass', J.outside_change(
        ['NSMT/nsmt_flif_v1/classification/model.py', 'NSMT/nsmt_flif_v1/forecasting/scripts/run_ett_dual.sh',
         'NSMT/nsmt_flif_v1/forecasting/summarize_qa17.py', 'NSMT/nsmt_flif_v1/forecasting/results/flif-v1-qa17/x.md',
         'NSMT/nsmt_flif_v1/classification/results/flif-v1-mitbih-qa17v/raw.txt',
         'NSMT/nsmt_flif_v1/forecasting/qa_20261216/codex/out_plan_W.md']) == [])
    for f in ('NSMT/nsmt_flif_v1/forecasting/results/a/b/c.py', 'NSMT/nsmt_flif_v1/classification/qa_20261216/x.py',
              'NSMT/nsmt_flif_v1/classification/layers_qa_2026.py', 'NSMT/scripts/results/x/y'):
        ok(f'outside_change: {f} is reported (narrowed exceptions)', J.outside_change([f]) == [f])
    import torch
    T = Tree()
    droot = os.path.join(T.d, 'co', 'NSMT', 'nsmt_flif_v1', 'forecasting', 'dataset', 'ETT-small')
    other = os.path.join(T.d, 'other', 'NSMT', 'nsmt_flif_v1', 'forecasting', 'dataset', 'ETT-small')
    os.makedirs(droot)
    os.makedirs(other)
    old_root = J.ETT_ROOT
    J.ETT_ROOT = droot
    try:
        plant(T)
        for k in ('E18:F', 'E18:D83', 'P32:F32:ETTm2:720', 'MIT:D32:1', 'G:MIT:F16:0'):
            x = J.cell(k)
            r = next(d for d in T.rows[x['suite']] if (k in J.GATES or J.match(d, x)) and d['seed'] == '42')
            c = J.manifest()['cells'][k]['config']
            cfg = {kk: (torch.device(v['__device__']) if isinstance(v, dict) else copy.deepcopy(v)) for kk, v in c.items()}
            cfg.update(seed=42, save_result_path=r['dir'], save_log_path=r['dir'] + '/log', save_model_state_path=r['dir'] + '/model_state',
                       date='261216', model_params=int(r['params']))
            if x['task'] == 'ett':
                be = r['best_epoch_val_epochs'].split(':')
                cfg.update(root_path=droot, best_val_loss=float(r['val_loss_best']),
                           best_epoch=int(be[0]), epochs_run=int(be[2]))
            ok(f'cfg {k}: the planted config passes', J.cfg_problems(cfg, r, x, '42', k) == {}, str(J.cfg_problems(cfg, r, x, '42', k))[:300])
            for name, ch in (('value', lambda g: g.update(lr=g['lr'] * 2)), ('type', lambda g: g.update(epoch=float(g['epoch']))),
                             ('missing key', lambda g: g.pop('weight_decay')), ('extra key', lambda g: g.update(zzz=1)),
                             ('seed', lambda g: g.update(seed=7)), ('date', lambda g: g.update(date='261215')),
                             ('save path', lambda g: g.update(save_log_path='/x')), ('model_params', lambda g: g.update(model_params=1))):
                g = dict(cfg)
                ch(g)
                ok(f'cfg {k}: {name} change is reported', J.cfg_problems(g, r, x, '42', k) != {})
            if x['task'] == 'ett':
                g = dict(cfg, epochs_run=cfg['epochs_run'] + 1)
                ok(f'cfg {k}: epochs_run vs the row', J.cfg_problems(g, r, x, '42', k) != {})
                g = dict(cfg, root_path='/elsewhere')
                ok(f'cfg {k}: root_path', J.cfg_problems(g, r, x, '42', k) != {})
                g = dict(cfg, root_path=other)
                ok(f'cfg {k}: root_path of another checkout with the same suffix', 'root_path' in J.cfg_problems(g, r, x, '42', k))
                for name, v in (('best >= run', '16:{l}:16:{st}'), ('loss', '5:9.999999:16:{st}'), ('steps', '5:{l}:16:1/1'),
                                ('run > registered epochs', '5:{l}:999:{st}')):
                    be = r['best_epoch_val_epochs'].split(':')
                    rr = dict(r, best_epoch_val_epochs=v.format(l=be[1], st=be[3]))
                    ok(f'cfg {k}: best_epoch_val_epochs {name} reported', 'best_epoch_val_epochs' in J.cfg_problems(cfg, rr, x, '42', k))
            if k == 'E18:F':
                g = dict(cfg, prefix_use='none')
                ok('cfg E18:F: prefix_use none reported (manifest and registered value)', 'prefix_use' in J.cfg_problems(g, r, x, '42', k)
                   and 'expect:prefix_use' in J.cfg_problems(g, r, x, '42', k))
                g = dict(cfg, hippo_xattn_mode='replace')
                ok('cfg E18:F: hippo_xattn_mode reported (registered value)', 'expect:hippo_xattn_mode' in J.cfg_problems(g, r, x, '42', k))
            # artifacts: a real run folder with config.pt, the two weight files and the log files
            if k in ('E18:F', 'MIT:D32:1'):
                t_artifacts(T, k, x, r, cfg, torch)
    finally:
        J.ETT_ROOT = old_root
        T.close()


def t_artifacts(T, k, x, r, cfg, torch):
    """12-16 (Codex W P1-3): the weight files the metrics come from and the log files must exist and match"""
    d = r['dir']
    ms, lg = os.path.join(d, 'model_state'), os.path.join(d, 'log')
    os.makedirs(ms, exist_ok=True)
    os.makedirs(os.path.join(lg, 'last'), exist_ok=True)
    torch.save(cfg, os.path.join(ms, 'config.pt'))
    for f in ('checkpoint.pth', 'best+model.pt'):
        open(os.path.join(ms, f), 'wb').write(b'w-' + f.encode())
    if x['task'] == 'ett':
        head = 'weights,mse,mae,val_loss_best,syn_energy_uJ\n'
        open(os.path.join(lg, 'final+result.csv'), 'w').write(head + f"best,{r['mse']},{r['mae']},{r['val_loss_best']},{r['syn_energy_uJ']}\n")
        open(os.path.join(lg, 'last', 'final+result.csv'), 'w').write(head + f"last,{r['last_mse']},{r['last_mae']},x,y\n")
        open(os.path.join(lg, 'best_epoch.txt'), 'w').write(r['best_epoch_val_epochs'].replace(':', ' ') + '\n')
    where = f'artifacts {k}'
    try:
        h = J.artifacts(r, x, '42', k, where)
        ok(f'{where}: a complete run folder passes, hashes of the judged weight files',
           set(h) == ({'checkpoint.pth', 'best+model.pt'} if x['task'] == 'ett' else {'best+model.pt'}), str(h))
    except J.Stop:
        ok(f'{where}: a complete run folder passes', False)
    if x['task'] != 'ett':
        return
    for name, f, want in (
            ('best-validation weights missing', lambda: os.remove(os.path.join(ms, 'checkpoint.pth')), 'checkpoint.pth'),
            ('final+result.csv mse differs', lambda: open(os.path.join(lg, 'final+result.csv'), 'w').write(
                'weights,mse,mae,val_loss_best,syn_energy_uJ\n' + f"best,0.111111,{r['mae']},{r['val_loss_best']},{r['syn_energy_uJ']}\n"),
             'final+result.csv does not match'),
            ('last final+result.csv differs', lambda: open(os.path.join(lg, 'last', 'final+result.csv'), 'w').write(
                'weights,mse,mae\nlast,0.1,0.2\n'), 'final+result.csv does not match'),
            ('best_epoch.txt differs', lambda: open(os.path.join(lg, 'best_epoch.txt'), 'w').write('0 0 0 0\n'), 'best_epoch.txt'),
            ('weight file is a link', lambda: (os.remove(os.path.join(ms, 'best+model.pt')),
                                               os.symlink(os.path.join(ms, 'config.pt'), os.path.join(ms, 'best+model.pt'))), 'linked')):
        snap = {p: open(p, 'rb').read() for p in (os.path.join(lg, 'final+result.csv'), os.path.join(lg, 'last', 'final+result.csv'),
                                                  os.path.join(lg, 'best_epoch.txt'))}
        f()
        ok(f'{where}: {name} stops', stops(None, lambda: J.artifacts(r, x, '42', k, where), want))
        for p, b in snap.items():                          # restore
            open(p, 'wb').write(b)
        for ff in ('checkpoint.pth', 'best+model.pt'):
            q = os.path.join(ms, ff)
            if os.path.islink(q):
                os.remove(q)
            if not os.path.exists(q):
                open(q, 'wb').write(b'w-' + ff.encode())


def t_labels():
    def c(v, rnd='stable'):
        return dict(verdict=v, rounding=rnd)
    ok('label: withheld in A', J.e18_label(c('better', 'x'), {'a': c('better')}, c('better')).startswith('withheld'))
    ok('label: pass with direct', J.e18_label(c('better'), {'a': c('better')}, c('better')).startswith('E18 passed')
       and 'not shown' not in J.e18_label(c('better'), {'a': c('better')}, c('better')))
    ok('label: worse A counts as fail', '(라)' in J.e18_label(c('worse'), {'a': c('better')}, c('better')))
    ok('p32 label worse', 'clearly worse' in J.p32_label(dict(verdict='worse', rounding='stable'), 'x'))
    ok('p32 label withheld', 'withheld' in J.p32_label(dict(verdict='better', rounding='y'), 'x'))
    ok('half: 0.290777 -> 5e-7', math.isclose(J.half('0.290777'), 5e-7 * J.OUTWARD) and math.isclose(J.half('7.86'), 0.005 * J.OUTWARD))


if __name__ == '__main__':
    t_tables()
    t_labels()
    t_code_and_cfg()
    t_default()
    t_scenarios()
    t_withholding()
    t_stops()
    t_partial()
    print(f'{CNT[0]} PASS, {CNT[1]} FAIL')
    print('ALL PASS' if not FAIL else f'FAILED {len(FAIL)}')
    sys.exit(1 if FAIL else 0)
