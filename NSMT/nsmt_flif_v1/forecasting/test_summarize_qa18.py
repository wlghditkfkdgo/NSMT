"""MODI 2026-12-16 (qa18): tests of summarize_qa18.py on planted rows. The registered tables below are typed here, not derived from the
judge (independent test tables, as test_summarize_qa17.py). Stored rows are the real committed raw.txt files, copied into a scratch tree;
new rows and gate rows are planted with folder names from qa18_config_manifest.json. No GPU, no training.
usage (forecasting folder): python test_summarize_qa18.py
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
import summarize_qa18 as J  # noqa: E402

FAIL, CNT = [], [0, 0]


def ok(name, cond, msg=''):
    CNT[0 if cond else 1] += 1
    if not cond:
        FAIL.append(name)
        print(f'FAIL {name}  {msg}')


SEEDS = ('42', '7', '2026')
P, SF = 'rd_pop_lif_memd', 'spkall_lif'
STR = ('16', '8', '4', '2', '1')
# ---- independent registered tables: key -> (suite, cond, ds, pl, patch, stride, sync)
WANT = {}
for ds in ('ETTh2', 'ETTm2'):
    for pl in ('96', '720'):
        for s in STR:
            WANT[f'PS:F32s{s}:{ds}:{pl}'] = ('flif-v1-ett-qa18pstr', P, ds, pl, '32', None if s == '16' else s, None)
            WANT[f'PS:D32s{s}:{ds}:{pl}'] = ('flif-v1-ett-qa18pstr', SF, ds, pl, '32', None if s == '16' else s, None)
        WANT[f'SY:F8y:{ds}:{pl}'] = ('flif-v1-ett-qa18sync', P, ds, pl, None, None, '1')
        WANT[f'SY:D8y:{ds}:{pl}'] = ('flif-v1-ett-qa18sync', SF, ds, pl, None, None, '1')
WSTORED = {}
for ds in ('ETTh2', 'ETTm2'):
    WSTORED[f'F8:{ds}:96'] = ('flif-v1-ett-hdrop0.1h96', '8b386324b', None, None)
    WSTORED[f'F8:{ds}:720'] = ('flif-v1-ett-hdrop0.1', '1bc86ed99', None, None)
    WSTORED[f'D8:{ds}:96'] = ('flif-v1-ett-qa17p32', '713b3c335', None, None)
    WSTORED[f'D8:{ds}:720'] = ('flif-v1-ett-hd01-wo96', '024e4ef91', None, None)
    for pl in ('96', '720'):
        WSTORED[f'F32s32:{ds}:{pl}'] = ('flif-v1-ett-qa17p32', '713b3c335', '32', '32')
        WSTORED[f'D32s32:{ds}:{pl}'] = ('flif-v1-ett-qa17p32', '713b3c335', '32', '32')
WGATES = {'G:F8:ETTh2:96': 'F8:ETTh2:96', 'G:D8:ETTh2:96': 'D8:ETTh2:96', 'G:F32s32:ETTh2:96': 'F32s32:ETTh2:96'}
WSTEPS = {('ETTh2', '96', '96'): 133, ('ETTh2', '720', '96'): 123, ('ETTm2', '96', '96'): 538, ('ETTm2', '720', '96'): 528}
WMEAN0 = {('ETTh2', '96'): (0.352984, 0.387216), ('ETTh2', '720'): (0.450991, 0.460395), ('ETTm2', '96'): (0.229412, 0.307089),
          ('ETTm2', '720'): (0.433103, 0.418852)}


def t_tables():
    got = {k: (x['suite'], x['cond'], x['ds'], x['pl'], x['patch'], x['stride'], x['sync']) for k, x in J.NEW.items()}
    ok('tables: new cells = the registered table (48 cells, 144 runs)', got == WANT and len(got) * 3 == 144,
       str(set(got.items()) ^ set(WANT.items()))[:300])
    ok('tables: every new cell input 96, bias off', all(x['seq'] == '96' and x['pe'] == '0' for x in J.NEW.values()))
    ok('tables: stored cells', {k: (v[0]['suite'], v[1], v[0]['patch'], v[0]['stride']) for k, v in J.STORED.items()} == WSTORED,
       str(set((k, (v[0]['suite'], v[1], v[0]['patch'], v[0]['stride'])) for k, v in J.STORED.items()) ^ set(WSTORED.items()))[:300])
    ok('tables: gates', {k: v[1] for k, v in J.GATES.items()} == WGATES and all(v[0]['suite'] == 'flif-v1-ett-qa18-repro'
                                                                                 for v in J.GATES.values()))
    ok('tables: gate F32s32 cell = patch 32 / stride 32', J.GATES['G:F32s32:ETTh2:96'][0]['patch'] == '32'
       and J.GATES['G:F32s32:ETTh2:96'][0]['stride'] == '32')
    ok('tables: suites', (J.GE, J.SPS, J.SSY) == ('flif-v1-ett-qa18-repro', 'flif-v1-ett-qa18pstr', 'flif-v1-ett-qa18sync'))
    ok('tables: base commit / tag', J.BASE_SHA == '9565bfd18' and J.TAG == 'exp/nsmt-flif-neo-20261216-qa18-prereg')
    ok('tables: strides', J.STRIDES == STR)
    ok('tables: tokens = (96 - 32) / S + 2', all(J.TOKENS[s] == (96 - 32) // int(s) + 2 for s in STR + ('32',)))
    ok('tables: steps per epoch', J.STEPS == WSTEPS and all(WSTEPS[(ds, pl, sq)] == math.ceil(((8640 if ds == 'ETTh2' else 34560) - int(sq)
                                                                                                 - int(pl) + 1) / 64)
                                                          for ds, pl, sq in WSTEPS))
    ok('tables: recent-mean forecast', J.MEAN0 == WMEAN0 and J.DEGEN_TOL == 1e-3)
    m = J.manifest()
    ok('manifest: 51 cells = new + gates', len(m['cells']) == 51 and set(m['cells']) == set(WANT) | set(WGATES))
    for k in WANT:
        c = m['cells'][k]['config']
        x = J.NEW[k]
        ok(f'manifest {k}: patch / token step / pad / step_loss', c['patch_size'] == int(x['patch'] or 8)
           and c['token_step'] == int(x['stride'] or 0) and c['token_pad'] == int(bool(x['stride'])) and c['step_loss'] == int(bool(x['sync'])),
           str({kk: c.get(kk) for kk in ('patch_size', 'token_step', 'token_pad', 'step_loss')}))


# ---- scratch tree
class Tree:
    def __init__(self):
        self.d = tempfile.mkdtemp(prefix='tq18_')
        self.roots = {'ett': os.path.join(self.d, 'ett')}
        for k, v in WSTORED.items():
            src = os.path.join(HERE, 'results', v[0], 'raw.txt')
            dst = os.path.join(self.roots['ett'], 'results', v[0], 'raw.txt')
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst))
                shutil.copy(src, dst)
        J.ROOTS = dict(self.roots)
        J._RAW.clear()
        self.rows = {}

    def close(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def path(self, x, k, s):
        c = J.manifest()['cells'][k]
        return os.path.join(self.roots['ett'], 'log', x['suite'], x['ds'], f'p{x["pl"]}', '261216', '261216+' + c['run_dir'].replace('{seed}', s),
                            c['base'].replace('{seed}', s))

    def write(self):
        J._RAW.clear()
        for su, rows in self.rows.items():
            p = os.path.join(self.roots['ett'], 'results', su, 'raw.txt')
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, 'w') as f:
                for r in rows:
                    f.write(r if isinstance(r, str) else 'RESULT ' + ' '.join(f'{a}={b}' for a, b in r.items()) + '\n')


SHA = 'abc1234'


def stored(key, s):
    J._RAW.clear()
    return dict(J.load_stored(key)[s])


def new_row(T, k, s, metric, energy, mae, val):
    x = J.NEW[k] if k in J.NEW else J.GATES[k][0]
    tpl = stored('D8:ETTh2:720' if x['cond'] == SF else 'F8:ETTh2:96', '42')
    d = {kk: v for kk, v in tpl.items() if kk not in ('pe', 'sha', 'dir')}
    n = WSTEPS[(x['ds'], x['pl'], '96')]
    d.update(ds=x['ds'], pl=x['pl'], cond=x['cond'], seed=s, n=J.NTEST[(x['ds'], x['pl'])], mse=f'{metric:.6f}', mae=f'{mae:.6f}',
             syn_energy_uJ=f'{energy:.6f}', params=str(J.manifest()['cells'][k]['params']), time_s='100', val_loss_best=f'{val:.6f}',
             best_epoch_val_epochs=f'5:{val:.6f}:16:{math.ceil(n * 3 / 4)}/{n}')
    if x['patch']:
        d['patch'] = x['patch']
    if x['stride']:
        d['stride'] = x['stride']
    if x['sync']:
        d['sync'] = x['sync']
    d.update(pe='0', sha=SHA, dir=T.path(x, k, s))
    return d


def gate_rows(T):
    for gk, (x, key) in J.GATES.items():
        r = stored(key, '42')
        r.update(time_s='1', sha=SHA, dir=T.path(x, gk, '42'))
        T.rows.setdefault(x['suite'], []).append(r)


# default scenario (per stride: F32/S = F8 x f, energy F8 x e, validation F8 x v; D32/S = F8 x 1.0 at the F8 energy x 0.9 except S1)
DEF = {'16': (lambda j: 1.0, 0.30, 1.002), '8': (lambda j: 0.985, 0.50, 0.990), '4': (lambda j: 0.995, 0.75, 0.995),
       '2': (lambda j: 1.02, 1.40, 1.010), '1': (lambda j: 0.985, 2.75, 0.992)}
DDEF = {'16': 1.0, '8': 1.0, '4': 1.0, '2': 1.0, '1': 1.0}


def plant(T, ps=None, dps=None, fy=None, dy=None):
    """default: T1 S8 better + bar (candidate), S4 bar only (candidate), S16 efficiency met, S2 worse, S1 better but energy over;
    named by validation: S8; SY: F8y better (8 / 12 x 0.98, 4 x 1.005), D8y no clear difference"""
    pf = dict(DEF)
    pf.update(ps or {})
    df = dict(DDEF)
    df.update(dps or {})
    fyf = fy or (lambda j: 0.98 if j < 8 else 1.005)
    dyf = dy or (lambda j: 1.0)
    j = 0
    for ds in ('ETTh2', 'ETTm2'):
        for pl in ('96', '720'):
            for s in SEEDS:
                f8, d8 = stored(f'F8:{ds}:{pl}', s), stored(f'D8:{ds}:{pl}', s)
                fm, fa, fe, fv = (float(f8[k]) for k in ('mse', 'mae', 'syn_energy_uJ', 'val_loss_best'))
                for st_ in STR:
                    f, e, v = pf[st_]
                    T.rows.setdefault(J.SPS, []).append(new_row(T, f'PS:F32s{st_}:{ds}:{pl}', s, fm * f(j), fe * e, fa * f(j), fv * v))
                    T.rows[J.SPS].append(new_row(T, f'PS:D32s{st_}:{ds}:{pl}', s, fm * df[st_], fe * 0.9, fa * df[st_], fv))
                T.rows.setdefault(J.SSY, []).append(new_row(T, f'SY:F8y:{ds}:{pl}', s, fm * fyf(j), fe, fa * fyf(j), fv))
                dm, da, de, dv = (float(d8[k]) for k in ('mse', 'mae', 'syn_energy_uJ', 'val_loss_best'))
                T.rows[J.SSY].append(new_row(T, f'SY:D8y:{ds}:{pl}', s, dm * dyf(j), de, da * dyf(j), dv))
                j += 1
    gate_rows(T)
    T.write()


def run(T, **kw):
    J._RAW.clear()
    return J.build(SHA, check_code=False, check_art=False, check_data=False, **kw)


def stops(T, fn, want):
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
        P_ = o['PS']
        T1 = P_['T1']
        ok('PS default: T1 S8 better, 12 / 12, bar pass', T1['8']['verdict'] == 'better' and T1['8']['lower'] == 12 and T1['8']['bar'] == 'pass'
           and abs(T1['8']['R'] + 1.5) < 1e-3, str((T1['8']['R'], T1['8']['bar'])))
        ok('PS default: T1 S4 no clear difference, bar pass', T1['4']['verdict'] == 'no clear difference' and T1['4']['bar'] == 'pass',
           str((T1['4']['R'], T1['4']['margin_mse'], T1['4']['bar'])))
        ok('PS default: T1 S16 efficiency met', T1['16']['efficiency'] == 'met' and T1['16']['verdict'] == 'no clear difference')
        ok('PS default: T1 S2 worse', T1['2']['verdict'] == 'worse')
        ok('PS default: T1 S1 better, energy over', T1['1']['verdict'] == 'better' and T1['1']['bar'] == 'energy over')
        lab = P_['label']
        ok('PS default: candidates S8, S4; named S8 by validation', 'adoption candidate(s) P32 / S8, S4' in lab and 'named by validation: P32 / S8 '
           in lab and 'not a new default' in lab, lab)
        ok('PS default: label: S8 better (candidate), S1 better but not a candidate (energy), efficiency S16, follow-up S8 / S4 / S1',
           'clearly better than P8 / S4 at S8 (performance improvement)' in lab and 'clearly better than P8 / S4 at S1 (performance improvement), '
           'not an adoption candidate there (bar energy over, energy 2.750x)' in lab and 'efficiency criterion met at S16' in lab
           and 'mechanism follow-up (tau controls) triggered at S8, S4, S1' in lab and 'withheld' not in lab, lab)
        ok('PS default: candidacy states', P_['state']['cand'] == {'16': 'not eligible', '8': 'eligible', '4': 'eligible', '2': 'not eligible',
                                                                   '1': 'not eligible'} and P_['state']['named'] == '8', str(P_['state']))
        ok('PS default: validation ratios', abs(P_['val_ratio']['8'] + 1.0) < 1e-3 and abs(P_['val_ratio']['4'] + 0.5) < 1e-3,
           str(P_['val_ratio']))
        T2 = P_['T2']
        ok('PS default: T2 S8 F better than D (0.985)', T2['8']['verdict'] == 'better' and T2['16']['verdict'] == 'no clear difference')
        ok('PS default: neo label', P_['label_neo'].startswith('F better than D at S8, S1 (10, 66 tokens)') and 'worse than D at S2' in P_['label_neo'],
           P_['label_neo'])
        ok('PS default: trend tokens', P_['trend']['tokens'] == [6, 10, 18, 34, 66])
        ok('PS default: report rows present', set(P_['report']) == {'F32/S32 - F8 (qa17, report)', 'F32/S32 - D32/S32 (qa17, report)',
                                                                    'F8 - D8 (report)'} | {f'F32/S{s} - F32/S32 (report)' for s in STR})
        # T3 recomputed here from the stored rows (D32/S planted at F8 MSE x 1.0 / MAE x 1.0, energy F8 x 0.9; Codex AC P2-9)
        f8 = [stored(f'F8:{ds}:{pl}', q) for ds in ('ETTh2', 'ETTm2') for pl in ('96', '720') for q in SEEDS]
        d8 = [stored(f'D8:{ds}:{pl}', q) for ds in ('ETTh2', 'ETTm2') for pl in ('96', '720') for q in SEEDS]
        r3 = [float(a['mse']) / float(b['mse']) - 1 for a, b in zip(f8, d8)]
        e3 = sum(float(f'{float(a["syn_energy_uJ"]) * 0.9:.6f}') for a in f8) / sum(float(b['syn_energy_uJ']) for b in d8)
        R3 = 100 * sum(r3) / 12
        w3 = 'better' if R3 <= -1 and sum(v < 0 for v in r3) >= 8 else 'worse' if R3 >= 1 and sum(v > 0 for v in r3) >= 8 else 'no clear difference'
        e_ok = 'met' if (R3 <= 0.5 and sum(v <= 0.01 for v in r3) >= 8 and e3 <= 0.70) else 'not met'
        ok('PS default: T3 S16 = the independent recomputation (R, energy, verdict, efficiency)',
           abs(P_['T3']['16']['R'] - R3) < 1e-9 and abs(P_['T3']['16']['energy_x'] - e3) < 1e-9 and P_['T3']['16']['verdict'] == w3
           and P_['T3']['16']['efficiency'] == e_ok, f"{P_['T3']['16']['R']} {R3} {P_['T3']['16']['energy_x']} {e3}")
        ok('PS default: worst cell next to efficiency', 'worst' in P_['T1']['16'] and len(P_['T1']['16']['cell_R']) == 4)
        pz = o['predictions']['items']
        want = {'P1': 'right', 'P2': 'wrong', 'P3': 'wrong', 'P4': 'wrong', 'P5': 'wrong', 'P6': 'wrong', 'P7': 'wrong', 'P8': 'wrong',
                'P10': 'wrong', 'P11': 'wrong', 'P12': 'wrong', 'P13': 'right', 'P14': 'wrong', 'P15': 'wrong'}
        ok('predictions default: scored as planted (P11 tie is not >)', all(pz[k]['result'] == v for k, v in want.items()) and len(pz) == 15
           and o['predictions']['excluded'] == 0, str({k: v['result'] for k, v in pz.items()}))
        ok('PS default: 20 per-cell readings (5 strides x 4 cells)', len(P_['per_cell']) == 20)
        S = o['SY']
        ok('SY default: S1 better (R -1.17)', S['cmp']['S1 F8y - F8']['verdict'] == 'better' and abs(S['cmp']['S1 F8y - F8']['R'] - (-16 + 2) / 12) < 1e-3,
           str(S['cmp']['S1 F8y - F8']['R']))
        ok('SY default: S2 no clear difference', S['cmp']['S2 D8y - D8']['verdict'] == 'no clear difference')
        ok('SY default: labels', 'clearly better' in S['label_F'] and 'every compared arm is re-run' in S['label_F']
           and 'no basis' in S['label_D'], S['label_F'] + ' | ' + S['label_D'])
        ok('SY default: interaction', abs(S['interaction_R'] - (-14 / 12)) < 1e-3)
        ok('gates: 3 rows', len(o['gates']) == 3)
        ok('rows: 144', o['rows'] == 144)
        md = J.markdown(o)
        ok('markdown renders', '## PS' in md and '## SY' in md and 'item 3 label' in md and 'item 1 label' in md and '## cells' in md)
    finally:
        T.close()


def t_scenarios():
    T = Tree()
    try:                                  # nothing passes the bar
        plant(T, ps={s: (lambda j: 1.0, 1.2, 1.0) for s in STR})
        o = run(T)
        ok('PS none -> keep P8 / S4', o['PS']['label'].startswith('no eligible adoption candidate -> keep P8 / S4'), o['PS']['label'])
    finally:
        T.close()
    T = Tree()
    try:                                  # one candidate only (S1 at 1.4x energy)
        plant(T, ps={'8': (lambda j: 1.0, 0.5, 1.0), '4': (lambda j: 1.0, 0.75, 1.0), '1': (lambda j: 0.985, 1.4, 0.99)})
        o = run(T)
        ok('PS one candidate S1', 'adoption candidate(s) P32 / S1 (bar pass, not worse);' in o['PS']['label'] and 'named by validation: P32 / S1 ' in o['PS']['label'],
           o['PS']['label'])
    finally:
        T.close()
    for nw, want in ((7, 'no clear difference'), (8, 'better')):   # Codex AC P2-9: R passes (-3 % x n, +0.5 % x rest); the win count decides
        T = Tree()
        try:
            plant(T, ps={'8': (lambda j, nw=nw: 0.97 if j < nw else 1.005, 0.5, 0.99)})
            o = run(T)
            c = o['PS']['T1']['8']
            ok(f'PS S8 {nw} / 12 lower at R {c["R"]:+.2f} -> {want}', c['verdict'] == want and c['lower'] == nw and c['R'] <= -1.2
               and not c['held'], str((c['R'], c['lower'], c['verdict'])))
        finally:
            T.close()
    T = Tree()
    try:                                  # predictions mostly as written (Codex AC P1-4 scoring rules, the 'right' paths)
        plant(T, ps={'16': (lambda j: 1.0, 0.30, 1.0), '8': (lambda j: 1.0, 0.50, 1.0), '4': (lambda j: 1.0, 0.85, 1.0),
                     '2': (lambda j: 1.003, 1.45, 1.0), '1': (lambda j: 1.004, 3.0, 1.0)}, fy=lambda j: 1.0)
        o = run(T)
        pz = o['predictions']['items']
        want = {k: 'right' for k in ('P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P10', 'P12', 'P13', 'P14', 'P15')}
        want.update(P7='wrong', P11='wrong')
        ok('predictions as written: right where planted', all(pz[k]['result'] == v for k, v in want.items()),
           str({k: (v['result'], v['why'][:90]) for k, v in pz.items() if k in want and v['result'] != want[k]}))
    finally:
        T.close()
    T = Tree()
    try:                                  # SY worse
        plant(T, fy=lambda j: 1.02)
        o = run(T)
        ok('SY worse', 'clearly worse' in o['SY']['label_F'], o['SY']['label_F'])
    finally:
        T.close()
    T = Tree()
    try:                                  # SY bar only: 0.996 everywhere
        plant(T, fy=lambda j: 0.996)
        o = run(T)
        c = o['SY']['cmp']['S1 F8y - F8']
        ok('SY bar only', c['verdict'] == 'no clear difference' and c['bar'] == 'pass' and 'adoption bar only' in o['SY']['label_F'],
           f"{c['margin_mse']} {c['margin_mae']} {o['SY']['label_F']}")
    finally:
        T.close()
    T = Tree()
    try:                                  # efficiency not met at 0.75x
        plant(T, ps={'16': (lambda j: 1.003, 0.75, 1.0)})
        o = run(T)
        ok('PS S16 efficiency not met at 0.75x', o['PS']['T1']['16']['efficiency'] == 'not met')
    finally:
        T.close()


def collapse(T, suite, cond, ds, pl, seed, stride=None, sync=None):
    r0 = next(r for r in T.rows[suite] if r['cond'] == cond and r['ds'] == ds and r['pl'] == pl and r['seed'] == seed
              and r.get('stride') == stride and r.get('sync') == sync and (suite != J.SPS or r.get('patch') == '32'))
    r0.update(mse=f"{WMEAN0[(ds, pl)][0]:.6f}", mae=f"{WMEAN0[(ds, pl)][1]:.6f}")
    T.write()


def t_withholding():
    T = Tree()
    try:                                  # collapsed F32/S1 run -> T1 / T2 at S1 withheld only; S1 (energy > 1.5x) not eligible; S8 named
        plant(T)
        collapse(T, J.SPS, P, 'ETTh2', '96', '7', stride='1')
        o = run(T)
        P_ = o['PS']
        ok('PS collapsed F32/S1 -> T1 / T2 S1 failed, T3 S1 and other strides not',
           P_['T1']['1']['failed'] and P_['T2']['1']['failed'] and not P_['T3']['1']['failed']
           and not any(P_['T1'][s]['failed'] or P_['T2'][s]['failed'] for s in ('16', '8', '4', '2')), str(P_['T1']['1']['failed']))
        ok('PS collapsed F32/S1 -> S1 not eligible (energy), S8 still named, S1 withheld listed',
           P_['state']['cand']['1'].startswith('not eligible (energy > 1.5x') and P_['state']['named'] == '8'
           and 'S1 withheld: recipe failure: F32s1:ETTh2:96 seed 7 (collapsed)' in P_['label']
           and 'at S1 (performance improvement)' not in P_['label'], P_['label'])
        ok('PS collapsed F32/S1 -> neo label over the non-withheld strides', P_['label_neo'].startswith('F better than D at S8 (10 tokens)')
           and 'S1 withheld' in P_['label_neo'], P_['label_neo'])
        ok('PS collapsed run listed in markdown', 'F32s1:ETTh2:96 seed 7' in J.markdown(o))
        ok('PS collapsed F32/S1 -> P5 excluded', o['predictions']['items']['P5']['result'] == 'excluded'
           and o['predictions']['items']['P10']['result'] == 'excluded' and o['predictions']['items']['P11']['result'] == 'excluded')
    finally:
        T.close()
    T = Tree()
    try:                                  # collapsed F32/S4 (a candidate at 0.75x) -> its candidacy withheld -> the name withheld
        plant(T)
        collapse(T, J.SPS, P, 'ETTm2', '720', '2026', stride='4')
        o = run(T)
        ok('PS collapsed F32/S4 -> candidacy withheld, name withheld', o['PS']['state']['cand']['4'] == 'withheld (recipe failure)'
           and o['PS']['state']['named'] is None and 'candidate name withheld (candidacy withheld at S4)' in o['PS']['label'], o['PS']['label'])
    finally:
        T.close()
    T = Tree()
    try:                                  # collapsed D32/S8 -> T2 / T3 at S8 withheld, T1 S8 and the other T2 strides kept
        plant(T)
        collapse(T, J.SPS, SF, 'ETTh2', '720', '42', stride='8')
        o = run(T)
        P_ = o['PS']
        ok('PS collapsed D32/S8 -> T2 / T3 S8 failed, T1 S8 not', P_['T2']['8']['failed'] and P_['T3']['8']['failed']
           and not P_['T1']['8']['failed'] and P_['state']['named'] == '8')
        ok('PS collapsed D32/S8 -> neo label: better at S1 only, S8 withheld', P_['label_neo'].startswith('F better than D at S1 (66 tokens)')
           and 'S8 withheld: recipe failure' in P_['label_neo'], P_['label_neo'])
    finally:
        T.close()
    T = Tree()
    try:                                  # collapsed F8 (stored rows are protected: plant the failure through a judge-side copy)
        plant(T)
        p = os.path.join(T.roots['ett'], 'results', 'flif-v1-ett-hdrop0.1', 'raw.txt')
        J._RAW.clear()
        rows = J.strict_raw(p)
        tgt = next(d for d in rows if J.match(d, J.STORED['F8:ETTm2:720'][0]) and d['seed'] == '2026')
        tgt.update(mse=f"{WMEAN0[('ETTm2', '720')][0]:.6f}", mae=f"{WMEAN0[('ETTm2', '720')][1]:.6f}")
        old = J.STORED_HASH['F8:ETTm2:720']
        J.STORED_HASH['F8:ETTm2:720'] = J.row_hash({d['seed']: d for d in rows if J.match(d, J.STORED['F8:ETTm2:720'][0])}, SEEDS)
        try:
            o = J.build(SHA, check_code=False, check_art=False, check_data=False)
        finally:
            J.STORED_HASH['F8:ETTm2:720'] = old
        P_, S_ = o['PS'], o['SY']
        ok('collapsed F8 -> every T1 and SY S1 failed; T2, T3 and SY S2 not', all(P_['T1'][s]['failed'] for s in STR)
           and not any(P_['T2'][s]['failed'] or P_['T3'][s]['failed'] for s in STR) and S_['cmp']['S1 F8y - F8']['failed']
           and not S_['cmp']['S2 D8y - D8']['failed'])
        ok('collapsed F8 -> no eligible candidate among the decided strides (S1: energy), SY F withheld, D not',
           P_['label'].startswith('no eligible adoption candidate among the decided strides; candidacy withheld at S16, S8, S4, S2')
           and 'recipe failure' in S_['label_F'] and 'recipe failure' not in S_['label_D'] and S_['interaction_withheld'],
           P_['label'] + ' | ' + S_['label_F'])
    finally:
        J._RAW.clear()
        T.close()
    T = Tree()
    try:                                  # collapsed D8y -> SY D label withheld, F label not
        plant(T)
        collapse(T, J.SSY, SF, 'ETTm2', '720', '42', sync='1')
        o = run(T)
        ok('SY collapsed D8y -> D label withheld, F not', 'recipe failure' in o['SY']['label_D'] and 'recipe failure' not in o['SY']['label_F']
           and o['SY']['state_D'] == 'withheld')
    finally:
        T.close()
    T = Tree()
    try:                                  # rounding boundary on T1 S8 (MSE = F8 x 0.99 exactly): the verdict alone withheld; S8 stays eligible
        plant(T, ps={'8': (lambda j: 0.99, 0.5, 0.99)})
        o = run(T)
        c = o['PS']['T1']['8']
        ok('PS T1 S8 at R = -1 % -> verdict withheld, eligibility kept, named S8, not listed as better',
           'verdict' in c['held'] and 'eligible' not in c['held'] and o['PS']['state']['named'] == '8'
           and 'S8 withheld: verdict within the output rounding' in o['PS']['label'] and '8' not in o['PS']['state']['better'],
           f"{c['R']} {c['held']} | {o['PS']['label']}")
        ok('markdown shows the withheld verdict, not a decision', 'withheld (better / no clear difference)' in J.markdown(o))
    finally:
        T.close()
    # MEAN0 at the printed boundary (Codex AC P1-2): ETTh2 H96 upper edge 0.352984 x 1.001 = 0.353336984
    x = J.NEW['PS:F32s16:ETTh2:96']
    ins = f"{WMEAN0[('ETTh2', '96')][1]:.6f}"
    ok('MEAN0: 0.353337 -> possibly collapsed (rounding)', J.degenerate(dict(mse='0.353337', mae=ins), x) == 'possibly collapsed (rounding)')
    ok('MEAN0: 0.353336 -> collapsed', J.degenerate(dict(mse='0.353336', mae=ins), x) == 'collapsed')
    ok('MEAN0: 0.353338 -> not collapsed', J.degenerate(dict(mse='0.353338', mae=ins), x) is None)
    ok('MEAN0: MAE far -> not collapsed', J.degenerate(dict(mse='0.352984', mae='0.400000'), x) is None)


def t_stops():
    cases = []

    def mut(name, f, want=''):
        cases.append((name, f, want))

    mut('non-RESULT line in a new suite', lambda T: T.rows[J.SPS].append('SKIP(rc=1, no result) ds=ETTh2 pl=96 cond=x seed=42\n'),
        'not a RESULT line')
    mut('duplicate seed', lambda T: T.rows[J.SPS].append(dict(T.rows[J.SPS][0])), 'duplicate seed')
    mut('missing seed', lambda T: T.rows[J.SPS].pop(0), "seeds ['2026', '7'] (want")
    mut('unregistered stride 3', lambda T: T.rows[J.SPS].append(dict(T.rows[J.SPS][2], stride='3')), 'unexpected row (0 registered')
    mut('sync on a PS row', lambda T: T.rows[J.SPS].append(dict(T.rows[J.SPS][2], sync='1')), 'unexpected row (0 registered')
    mut('wrong sha', lambda T: T.rows[J.SPS][0].update(sha='deadbee'), 'training sha deadbee')
    mut('wrong run folder base', lambda T: T.rows[J.SPS][0].update(dir=T.rows[J.SPS][0]['dir'] + 'x'), 'run folder is not the registered name')
    mut('run folder in another suite', lambda T: T.rows[J.SPS][0].update(dir=T.rows[J.SPS][0]['dir'].replace(J.SPS, J.SSY)),
        'run folder is not the registered name')
    mut('params', lambda T: T.rows[J.SPS][0].update(params='1'), 'params=1')
    mut('field missing', lambda T: T.rows[J.SPS][0].pop('kappa'), 'fields differ from the registered set')
    mut('extra registered-option field', lambda T: T.rows[J.SPS][0].update(lr='0.001'), 'unexpected row (0 registered')
    mut('bias on', lambda T: T.rows[J.SSY][0].update(pe='1'), 'unexpected row (0 registered')
    mut('test-set size', lambda T: T.rows[J.SPS][0].update(n='1871519'), 'registered test-set size')
    mut('rho_neo None on a dual-path row', lambda T: next(r for r in T.rows[J.SPS] if r['cond'] == P).update(rho_neo='None'),
        'rho_neo=None is not a number')
    mut('rho_neo on Spikformer(DE)', lambda T: next(r for r in T.rows[J.SPS] if r['cond'] == SF).update(rho_neo='0.1'), 'want None')
    mut('mse <= 0', lambda T: T.rows[J.SPS][0].update(mse='0.000000'), 'mse=0.000000 <= 0')
    mut('mse nan', lambda T: T.rows[J.SPS][0].update(mse='nan'), 'not finite')
    mut('best epoch >= epochs run', lambda T: T.rows[J.SPS][0].update(
        best_epoch_val_epochs='16:' + T.rows[J.SPS][0]['val_loss_best'] + ':16:100/133'), 'best_epoch_val_epochs')
    mut('best-epoch loss != val_loss_best', lambda T: T.rows[J.SPS][0].update(best_epoch_val_epochs='5:9.999999:16:100/133'),
        'best_epoch_val_epochs')
    mut('epochs run != min(E, best + 11) (Codex AC P2-11)', lambda T: T.rows[J.SPS][0].update(
        best_epoch_val_epochs='5:' + T.rows[J.SPS][0]['val_loss_best'] + ':17:100/133'), 'best_epoch_val_epochs')
    mut('early end at best + 1 (Codex AC P2-11: best 0, run 1 of 100)', lambda T: T.rows[J.SPS][0].update(
        best_epoch_val_epochs='0:' + T.rows[J.SPS][0]['val_loss_best'] + ':1:100/133'), 'best_epoch_val_epochs')
    mut('gate differs from stored (mse)', lambda T: T.rows[J.GE][0].update(mse='0.290778'), "differs from the stored row in ['mse']")
    mut('gate sha', lambda T: T.rows[J.GE][0].update(sha='deadbee'), 'training sha deadbee')
    mut('gate extra row', lambda T: T.rows[J.GE].append(dict(T.rows[J.GE][0])), '4 rows, want 3')
    mut('gate F32s32 differs (energy)', lambda T: T.rows[J.GE][2].update(syn_energy_uJ='9.999999'),
        "differs from the stored row in ['syn_energy_uJ']")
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
        p = os.path.join(T.roots['ett'], 'results', 'flif-v1-ett-qa17p32', 'raw.txt')
        s = open(p).read()
        tok = next(t for t in s.split() if t.startswith('mse='))
        open(p, 'w').write(s.replace(tok, tok[:-1] + ('0' if tok[-1] != '0' else '1'), 1))
        ok('stop: stored qa17 row changed (hash)', stops(T, lambda: run(T), 'differ from the content fixed at registration'))
    finally:
        T.close()


def t_partial():
    T = Tree()
    try:
        plant(T)
        T.rows[J.SPS] = T.rows[J.SPS][:7]
        del T.rows[J.SSY]
        T.write()
        p = os.path.join(T.roots['ett'], 'results', J.SSY, 'raw.txt')
        if os.path.exists(p):
            os.remove(p)
        J._RAW.clear()
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                n = J.partial(SHA, check_art=False)
            ok('partial: 7 rows, a missing suite -> PARTIAL PASS', 'PARTIAL PASS' in buf.getvalue() and n == 7, buf.getvalue().strip()[:120])
        except J.Stop:
            ok('partial: incomplete rows pass', False, buf.getvalue().strip()[:200])
        T.rows[J.SPS][1] = dict(T.rows[J.SPS][1], sha='deadbee')
        ok('partial: a row with another sha stops', stops(T, lambda: J.partial(SHA, check_art=False), 'training sha deadbee'))
        T.rows[J.SPS][1] = dict(T.rows[J.SPS][0])
        ok('partial: a repeated row stops', stops(T, lambda: J.partial(SHA, check_art=False), 'unexpected, unregistered or repeated row'))
    finally:
        T.close()


def t_code_and_cfg():
    ok('outside_change: an unregistered training file is reported', J.outside_change(['NSMT/nsmt_flif_v1/classification/layers.py']) != [])
    ok('outside_change: model.py is not registered for qa18', J.outside_change(['NSMT/nsmt_flif_v1/classification/model.py']) != [])
    ok('outside_change: registered files and results pass', J.outside_change(
        ['NSMT/nsmt_flif_v1/classification/forecast_wrap.py', 'NSMT/nsmt_flif_v1/classification/train_forecast.py',
         'NSMT/nsmt_flif_v1/forecasting/scripts/run_ett_dual.sh', 'NSMT/nsmt_flif_v1/forecasting/scripts/run_ett_mixer.sh',
         'NSMT/nsmt_flif_v1/forecasting/summarize_qa18.py', 'NSMT/nsmt_flif_v1/forecasting/results/flif-v1-qa18/x.md',
         'NSMT/nsmt_flif_v1/classification/check_qa18_build.py', 'NSMT/nsmt_flif_v1/forecasting/qa_20261216/codex/out_plan_AC.md']) == [])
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
        for k in ('PS:F32s1:ETTm2:720', 'PS:D32s16:ETTh2:96', 'SY:F8y:ETTh2:720', 'SY:D8y:ETTm2:96', 'G:F32s32:ETTh2:96'):
            x = J.cell(k)
            r = next(d for d in T.rows[x['suite']] if (k in J.GATES or J.match(d, x)) and d['seed'] == '42'
                     and (k not in J.GATES or d['dir'] == T.path(x, k, '42')))
            c = J.manifest()['cells'][k]['config']
            cfg = {kk: (torch.device(v['__device__']) if isinstance(v, dict) else copy.deepcopy(v)) for kk, v in c.items()}
            be = r['best_epoch_val_epochs'].split(':')
            cfg.update(seed=42, save_result_path=r['dir'], save_log_path=r['dir'] + '/log', save_model_state_path=r['dir'] + '/model_state',
                       date='261216', model_params=int(r['params']), root_path=droot, best_val_loss=float(r['val_loss_best']),
                       best_epoch=int(be[0]), epochs_run=int(be[2]))
            ok(f'cfg {k}: the planted config passes', J.cfg_problems(cfg, r, x, '42', k) == {}, str(J.cfg_problems(cfg, r, x, '42', k))[:300])
            for name, ch in (('value', lambda g: g.update(lr=g['lr'] * 2)), ('type', lambda g: g.update(epoch=float(g['epoch']))),
                             ('missing key', lambda g: g.pop('weight_decay')), ('extra key', lambda g: g.update(zzz=1)),
                             ('seed', lambda g: g.update(seed=7)), ('date', lambda g: g.update(date='261215')),
                             ('save path', lambda g: g.update(save_log_path='/x')), ('model_params', lambda g: g.update(model_params=1)),
                             ('step_loss flipped', lambda g: g.update(step_loss=1 - g['step_loss'])),
                             ('token_step', lambda g: g.update(token_step=g['token_step'] + 1)),
                             ('root_path elsewhere', lambda g: g.update(root_path='/elsewhere')),
                             ('root_path of another checkout', lambda g: g.update(root_path=other)),
                             ('epochs_run', lambda g: g.update(epochs_run=g['epochs_run'] + 1))):
                g = dict(cfg)
                ch(g)
                ok(f'cfg {k}: {name} change is reported', J.cfg_problems(g, r, x, '42', k) != {})
            if k == 'SY:F8y:ETTh2:720':
                g = dict(cfg, step_loss=0)
                ok('cfg SY:F8y: step_loss 0 reported by the registered values', 'expect:step_loss' in J.cfg_problems(g, r, x, '42', k))
            if k == 'PS:F32s1:ETTm2:720':
                t_artifacts(T, k, x, r, cfg, torch)
    finally:
        J.ETT_ROOT = old_root
        T.close()


def fp_json(r, w):
    """a full_precision.json whose values round to the planted row (as train_forecast.write_full_precision would write)"""
    if w == 'best':
        m, a = float(r['mse']), float(r['mae'])
    else:
        m, a = float(r['last_mse']), float(r['last_mae'])
    f = lambda k: None if r[k] == 'None' else float(r[k])                  # noqa: E731
    return dict(weights=w, mse=m, mae=a, n=int(r['n']), test_l1_batch_mean=a, val_loss_best=float(r['val_loss_best']),
                ops=[float(r['total_op_M']) * 1e6, float(r['AC_op_M']) * 1e6, float(r['MAC_op_M']) * 1e6], params=float(r['params_M']) * 1e6,
                syops_firing_rate=float(r['syops_firing_rate']), syn_energy_uJ=float(r['syn_energy_uJ']), neuron_lif_uJ=float(r['neuron_lif_uJ']),
                neuron_model_fft_uJ=float(r['neuron_model_fft_uJ']), neuron_model_direct_uJ=float(r['neuron_model_direct_uJ']),
                total_fft_uJ=float(r['total_fft_uJ']), total_direct_uJ=float(r['total_direct_uJ']), rho_neo=f('rho_neo'), rho_hippo=f('rho_hippo'),
                n_spiking_layers=int(r['n_spiking_layers']))


def write_logs(lg, r):
    import json
    cols = list(J.CSV_COLS)
    open(os.path.join(lg, 'final+result.csv'), 'w').write('weights,' + ','.join(cols) + '\n' + 'best,' + ','.join(r[c] for c in cols) + '\n')
    lr = dict(r, mse=r['last_mse'], mae=r['last_mae'])
    open(os.path.join(lg, 'last', 'final+result.csv'), 'w').write('weights,' + ','.join(cols) + '\n' + 'last,' + ','.join(lr[c] for c in cols) + '\n')
    json.dump(fp_json(r, 'best'), open(os.path.join(lg, 'full_precision.json'), 'w'))
    json.dump(fp_json(r, 'last'), open(os.path.join(lg, 'last', 'full_precision.json'), 'w'))
    open(os.path.join(lg, 'best_epoch.txt'), 'w').write(r['best_epoch_val_epochs'].replace(':', ' ') + '\n')
    b, v, run_, sp = r['best_epoch_val_epochs'].split(':')
    step, per = sp.split('/')
    lines = ['epoch,step,steps_per_epoch,val_loss,val_mse,val_mae']
    for e in range(int(run_)):
        for j in range(1, 5):
            st_ = str(math.ceil(int(per) * j / 4))
            vl = v if (str(e), st_) == (b, step) else f'{float(v) + 0.01 + 0.001 * e:.6f}'
            lines.append(f'{e},{st_},{per},{vl},0.1,0.2')
    open(os.path.join(lg, 'val_inner.csv'), 'w').write('\n'.join(lines) + '\n')


def t_artifacts(T, k, x, r, cfg, torch):
    import json
    d = r['dir']
    ms, lg = os.path.join(d, 'model_state'), os.path.join(d, 'log')
    os.makedirs(ms, exist_ok=True)
    os.makedirs(os.path.join(lg, 'last'), exist_ok=True)
    torch.save(cfg, os.path.join(ms, 'config.pt'))
    for f in ('checkpoint.pth', 'best+model.pt'):
        open(os.path.join(ms, f), 'wb').write(b'w-' + f.encode())
    write_logs(lg, r)
    where = f'artifacts {k}'
    try:
        h = J.artifacts(r, x, '42', k, where)
        ok(f'{where}: a complete run folder passes (csv, full_precision.json, val_inner.csv)', set(h) == {'checkpoint.pth', 'best+model.pt'}
           and r['dir'] in J.FULL, str(h))
    except J.Stop:
        ok(f'{where}: a complete run folder passes', False)
    jb, jl = os.path.join(lg, 'full_precision.json'), os.path.join(lg, 'last', 'full_precision.json')
    vi = os.path.join(lg, 'val_inner.csv')

    def jset(p, **kw):
        j = json.load(open(p))
        j.update(kw)
        json.dump(j, open(p, 'w'))

    def csv_set(col, val):
        p = os.path.join(lg, 'final+result.csv')
        h_, v_ = open(p).read().splitlines()
        hs, vs = h_.split(','), v_.split(',')
        vs[hs.index(col)] = val
        open(p, 'w').write(h_ + '\n' + ','.join(vs) + '\n')
    for name, f, want in (
            ('best-validation weights missing', lambda: os.remove(os.path.join(ms, 'checkpoint.pth')), 'checkpoint.pth'),
            ('final+result.csv mse differs', lambda: csv_set('mse', '0.111111'), 'final+result.csv does not match'),
            ('final+result.csv rho_neo differs (Codex AC P2-11)', lambda: csv_set('rho_neo', '0.999999'), 'final+result.csv does not match'),
            ('final+result.csv MAC ops differ', lambda: csv_set('MAC_op_M', '1.0000'), 'final+result.csv does not match'),
            ('best_epoch.txt differs', lambda: open(os.path.join(lg, 'best_epoch.txt'), 'w').write('0 0 0 0\n'), 'best_epoch.txt'),
            ('weight file is a link', lambda: (os.remove(os.path.join(ms, 'best+model.pt')),
                                               os.symlink(os.path.join(ms, 'config.pt'), os.path.join(ms, 'best+model.pt'))), 'linked'),
            ('full_precision.json missing (Codex AC P1-5)', lambda: os.remove(jb), 'missing / linked'),
            ('full_precision.json mse off by 1e-6', lambda: jset(jb, mse=float(r['mse']) + 1e-6), 'does not round to'),
            ('last full_precision.json mae off', lambda: jset(jl, mae=float(r['last_mae']) + 2e-6), 'does not round to'),
            ('full_precision.json energy off', lambda: jset(jb, syn_energy_uJ=float(r['syn_energy_uJ']) * 1.001), 'does not round to'),
            ('full_precision.json mse an int', lambda: jset(jb, mse=1), 'does not round to'),
            ('full_precision.json val_loss_best != config.pt best_val_loss', lambda: jset(jb, val_loss_best=float(r['val_loss_best']) + 1e-9),
             'config.pt best_val_loss'),
            ('full_precision.json without a key', lambda: (lambda j: (j.pop('ops'), json.dump(j, open(jb, 'w'))))(json.load(open(jb))),
             'not the registered layout'),
            ('val_inner.csv one validation short', lambda: open(vi, 'w').write(''.join(open(vi).readlines()[:-1])), 'validations'),
            ('val_inner.csv a lower validation elsewhere', lambda: open(vi, 'a').write('0,1,1,0.000001,0,0\n'), 'validations'),
            ('val_inner.csv best not at the row epoch', lambda: open(vi, 'w').write(open(vi).read().replace(
                f"\n{r['best_epoch_val_epochs'].split(':')[0]},", '\nX,', 1)), 'validations')):
        snap = {p: open(p, 'rb').read() for p in (os.path.join(lg, 'final+result.csv'), os.path.join(lg, 'last', 'final+result.csv'),
                                                  os.path.join(lg, 'best_epoch.txt'), jb, jl, vi)}
        f()
        ok(f'{where}: {name} stops', stops(None, lambda: J.artifacts(r, x, '42', k, where), want))
        for p, b in snap.items():
            open(p, 'wb').write(b)
        for ff in ('checkpoint.pth', 'best+model.pt'):
            q = os.path.join(ms, ff)
            if os.path.islink(q):
                os.remove(q)
            if not os.path.exists(q):
                open(q, 'wb').write(b'w-' + ff.encode())
    try:
        J.artifacts(r, x, '42', k, where)
        ok(f'{where}: restored folder passes again', True)
    except J.Stop:
        ok(f'{where}: restored folder passes again', False)


def rows_(ms, es=None, vs=None, mas=None):
    es = es or [1.0] * len(ms)
    vs = vs or [0.2] * len(ms)
    mas = mas or ms
    return [dict(mse=f'{m:.6f}', mae=f'{a:.6f}', syn_energy_uJ=f'{e:.6f}', val_loss_best=f'{v:.6f}') for m, a, e, v in zip(ms, mas, es, vs)]


def cc(v, bar='below', eff='not met', held=(), failed=(), ex=1.0, R=0.0):
    el = 'yes' if (bar == 'pass' and v != 'worse') else 'no'
    return dict(verdict=v, bar=bar, efficiency=eff, held=list(held), failed=list(failed), energy_x=ex, R=R, eligible=el,
                energy='<= 1.5x' if ex <= 1.5 else '> 1.5x', alt={l: ['x', 'y'] for l in held}, where='t')


def t_labels():
    del J.FLAGS[:]
    B = [0.3] * 12
    c = J.ecmp(rows_([0.299] * 12), rows_(B), 'bar edge', need=8, eff=True)
    ok('ecmp: MSE / MAE margin exactly 0.001 -> margin and bar withheld, verdict not', {'margin', 'bar'} <= set(c['held'])
       and 'verdict' not in c['held'], str(c['held']))
    c = J.ecmp(rows_(B, es=[0.7] * 12), rows_(B), 'eff edge', need=8, eff=True)
    ok('ecmp: energy exactly 0.70x -> efficiency alone withheld', c['held'] == ['efficiency'] and c['verdict'] == 'no clear difference', str(c['held']))
    c = J.ecmp(rows_([0.3, 0.3], es=[1, 3]), rows_([0.3, 0.3], es=[1, 9]), 'energy', need=1)
    ok('ecmp: energy = ratio of the means (0.4), not the mean ratio (0.667)', math.isclose(c['energy_x'], 0.4), str(c['energy_x']))
    for nw, want in ((7, 'no clear difference'), (8, 'better')):
        c = J.ecmp(rows_([0.291] * nw + [0.3015] * (12 - nw)), rows_(B), 'wins', need=8)
        ok(f'ecmp: {nw} wins at -3 % / +0.5 % -> {want} (R {c["R"]:+.3f})', c['verdict'] == want and c['R'] < -1.2)
    lo, hi = J.vr_diff_bounds(rows_(B, vs=[0.2] * 12), rows_(B, vs=[0.2] * 12), rows_(B, vs=[0.25] * 12))
    ok('vr bounds: equal printed values -> the order can flip', lo < 0 < hi, str((lo, hi)))
    lo, hi = J.vr_diff_bounds(rows_(B, vs=[0.199] * 12), rows_(B, vs=[0.2] * 12), rows_(B, vs=[0.25] * 12))
    ok('vr bounds: 0.199 vs 0.200 / 0.25 -> -0.4 % +- 0.0004, order holds', hi < 0 and math.isclose((lo + hi) / 2, -0.4, abs_tol=1e-4), str((lo, hi)))
    T1 = {s: cc('no clear difference') for s in STR}
    nob = lambda a, b: (-1.0, -0.5)                         # noqa: E731
    ok('ps label: none', J.ps_label(T1, {s: 0. for s in STR}, nob)[0].startswith('no eligible adoption candidate -> keep P8 / S4'))
    T1b = dict(T1, **{'2': cc('worse', bar='pass', R=1.5)})
    ok('ps label: worse with a bar pass is not a candidate', J.ps_label(T1b, {s: 0. for s in STR}, nob)[0].startswith('no eligible adoption'))
    T1c = dict(T1, **{'4': cc('no clear difference', bar='pass'), '8': cc('better', bar='pass', R=-1.5)})
    vr2 = dict({s: 0. for s in STR}, **{'4': -0.2, '8': -0.1})
    lab, stt = J.ps_label(T1c, vr2, lambda a, b: (-0.15, -0.05))
    ok('ps label: two candidates, validation names S4', 'named by validation: P32 / S4 ' in lab and stt['named'] == '4', lab)
    lab, stt = J.ps_label(T1c, vr2, lambda a, b: (-0.15, 0.02))
    ok('ps label: validation order flips within rounding -> name withheld', stt['named'] is None and 'flips within the printed half unit' in lab, lab)
    T1d = dict(T1c, **{'2': cc('no clear difference', bar='pass', held=('eligible', 'bar'))})
    lab, stt = J.ps_label(T1d, vr2, lambda a, b: (-0.15, -0.05))
    ok('ps label: another stride\'s candidacy withheld -> name withheld', stt['named'] is None and 'candidacy withheld at S2' in lab, lab)
    T1e = dict(T1c, **{'1': cc('better', bar='energy over', failed=['F32s1:x seed 7 (collapsed)'], ex=3.0, R=-2)})
    lab, stt = J.ps_label(T1e, vr2, lambda a, b: (-0.15, -0.05))
    ok('ps label: a failed stride above 1.5x at every corner does not block the name', stt['named'] == '4'
       and stt['cand']['1'].startswith('not eligible') and '1' not in stt['better'], lab)
    T1f = dict(T1, **{'1': cc('better', bar='energy over', ex=3.0, R=-2.0)})
    lab, stt = J.ps_label(T1f, {s: 0. for s in STR}, nob)
    ok('ps label: better at S1 but energy over -> both stated', lab.startswith('no eligible adoption candidate -> keep P8 / S4')
       and 'clearly better than P8 / S4 at S1 (performance improvement), not an adoption candidate there (bar energy over, energy 3.000x)' in lab
       and stt['followup'] == ['1'], lab)
    T2 = {s: cc('no clear difference', held=('verdict',)) for s in STR}
    ok('neo label: every stride withheld -> no decision', J.neo_label(T2)[0].startswith('no decision'))
    T2b = dict(T2, **{'8': cc('no clear difference')})
    ok('neo label: some withheld -> over the non-withheld strides', J.neo_label(T2b)[0].startswith(
        'F not clearly better than D at any non-withheld patch-32 stride'))
    ok('sy label: verdict withheld', J.sy_label(cc('better', held=('verdict',)), 'x')[1] == 'withheld')
    ok('sy label: worse with a bar pass -> worse first', J.sy_label(cc('worse', bar='pass'), 'x')[1] == 'worse')
    ok('sy label: failure first', J.sy_label(cc('better', bar='pass', failed=['F8y:x']), 'x')[1] == 'withheld')
    ok('sy label: bar only', J.sy_label(cc('no clear difference', bar='pass'), 'x')[1] == 'bar only')
    ok('half: 0.290777 -> 5e-7', math.isclose(J.half('0.290777'), 5e-7 * J.OUTWARD) and math.isclose(J.half('7.86'), 0.005 * J.OUTWARD))
    ok('spearman: monotone', math.isclose(J.spearman([1, 2, 3], [3, 5, 9]), 1.0) and math.isclose(J.spearman([1, 2, 3], [3, 2, 1]), -1.0))
    del J.FLAGS[:]


def t_data():
    d = tempfile.mkdtemp(prefix='tq18d_')
    old = J.ETT_ROOT
    try:
        J.ETT_ROOT = d
        ok('data: missing file stops', stops(None, J.data_check, 'missing'))
        for f in ('ETTh2.csv', 'ETTm2.csv'):
            shutil.copy(os.path.join(old, f), os.path.join(d, f))
        try:
            ok('data: the registered files pass', set(J.data_check()) == {'ETTh2.csv', 'ETTm2.csv'})
        except J.Stop:
            ok('data: the registered files pass', False)
        open(os.path.join(d, 'ETTm2.csv'), 'a').write('\n')
        ok('data: a changed ETTm2.csv stops', stops(None, J.data_check, 'ETTm2.csv: sha256'))
    finally:
        J.ETT_ROOT = old
        shutil.rmtree(d, ignore_errors=True)
    ok('data: registered hashes', J.DATA_SHA == {'ETTh2.csv': 'a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b',
                                                  'ETTm2.csv': 'db973ca252c6410a30d0469b13d696cf919648d0f3fd588c60f03fdbdbadd1fd'})


if __name__ == '__main__':
    t_tables()
    t_labels()
    t_data()
    t_code_and_cfg()
    t_default()
    t_scenarios()
    t_withholding()
    t_stops()
    t_partial()
    print(f'{CNT[0]} PASS, {CNT[1]} FAIL')
    print('ALL PASS' if not FAIL else f'FAILED {len(FAIL)}')
    sys.exit(1 if FAIL else 0)
