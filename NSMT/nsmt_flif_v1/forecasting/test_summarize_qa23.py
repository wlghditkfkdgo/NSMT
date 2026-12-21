"""MODI 2026-12-22 (qa23 / E25): tests of summarize_qa23.py with planted rows (temporary folders; no real run is read). The fixture
is the registered form (Codex audit AQ P1-3: the earlier fixture used gate.val ['x', 'x'] and 40 test fields): run folders at the
registered paths, swa_result.json with every identifying / hash / gate field, the manifests SOURCES and S3_PINS.
usage (forecasting/): python test_summarize_qa23.py
"""
import copy
import json
import os
import sys
import tempfile
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_qa23 as S                                     # noqa: E402

R = []
SHA = 'abc1234'
S1R = '/x/s1/raw.txt'


def ok(name, cond, note=''):
    R.append((name, bool(cond)))
    print(f"{'PASS' if cond else 'FAIL'} {name}{(' -- ' + note) if note else ''}")


def entry(task, k):
    c, ds, pl, s = k
    if task == 'ett':
        raw, ls, b = S.QA21_ETT, S.SRC_PINS.get(k, '1' * 64), 4
    elif c == S.F:
        raw, ls, b = (S.Q22G if s == '42' else S.Q22V), S.S3F_PINS.get(k, '1' * 64), 29
    else:
        raw, ls, b = S1R, '2' * 64, 29
    N = 30 if task == 'mit' else min(b + 4, 50)
    files = {rel: format(i + 3, 'x') * 64 for i, rel in enumerate(S.SRC_FILES[task])}
    return {'raw': raw, 'line_sha': ls, 'dir': f'/x/src/{S.mkey(task, k)}', 'files': files, 'cfg_core': 'c' * 64, 'b': b, 'N': N}


def manifests(root, mut=None):
    m = {S.mkey(t, k): entry(t, k) for t in ('ett', 'mit') for k in S.keys(t) if not (t == 'mit' and k[0] == S.SF)}
    s3 = {S.mkey('mit', k): entry('mit', k) for k in S.keys('mit') if k[0] == S.SF}
    if mut:
        mut(m, s3)
    S.SOURCES = os.path.join(root, 'qa23_sources.json')
    S.S3_PINS = os.path.join(root, 'qa23_pins_s3.json')
    json.dump(m, open(S.SOURCES, 'w'))
    json.dump(s3, open(S.S3_PINS, 'w'))
    return m, s3


def mkrow(task, key, root, val, fft=None):
    """val: {arm: float} validation values; fft: {arm: float} (default 100 each)."""
    c, ds, pl, s = key
    e = entry(task, key)
    fft = fft or {a: 100.0 for a in S.ARMS}
    b, N = e['b'], e['N']
    K = -(-N // 4)
    nb = S.BN_BATCHES['mit' if task == 'mit' else (ds, pl)]
    d = os.path.join(root, S.RUNS[task], *([ds, f'p{pl}'] if task == 'ett' else []), f'{c}_seed{s}')
    r = {'exp': 'nsmt_flif_v1_swa', 'task': task, 'cond': c, 'seed': s}
    if task == 'ett':
        r.update(ds=ds, pl=pl)
    r.update(b=str(b), N=str(N), B=str(N), K=str(K), n_models=str(K + 1), steps=str(K * nb), lr_frac='0.1', swa_frac='0.25')
    vk = S.VK[task]
    for a in S.ARMS:
        r[f'{vk}_{a}'] = f'{val[a]:.6f}'
    for a in S.ARMS:
        r[f'fft_{a}'] = f'{fft[a]:.6f}'
    rn = 'None' if c == S.SF else '0.050000'
    r.update(rho_neo_A0=rn, rho_neo_SWA=rn, rho_hippo_A0='0.080000', rho_hippo_SWA='0.081000', move_last='1.000000e-03',
             move_swa='5.000000e-04', bn_batches=str(nb), gate='PASS', src_line_sha=e['line_sha'],
             w_sha=e['files'][S.SRC_FILES[task][1]], time_s='1', sha=SHA, dir=d)
    return r


def mkjson(task, r):
    k = (r['cond'], r.get('ds'), r.get('pl'), r['seed'])
    e = entry(task, k)
    vk = 'f1' if task == 'mit' else 'mae'
    nb = int(r['bn_batches'])
    base = S.BASE_LR['mit' if task == 'mit' else r['ds']]
    j = {'task': task, 'cond': r['cond'], 'seed': int(r['seed']), 'ds': r.get('ds'), 'pl': int(r['pl']) if task == 'ett' else None,
         'key': S.mkey(task, k), 'source_dir': e['dir'], 'source_raw': e['raw'], 'source_cfg_core': e['cfg_core'],
         'source_hash': {**e['files'], 'raw_line': e['line_sha']}, 'swa_frac': 0.25, 'swa_lr_frac': 0.1}
    j.update({x: int(r[x]) for x in ('b', 'N', 'B', 'K', 'n_models', 'steps')})
    j['arms'] = {a: {'val': {vk: float(r[f'{S.VK[task]}_{a}'])}, 'energy': {'total_fft_uJ': r[f'fft_{a}'], 'firing_rate': '0.5'}}
                 for a in S.ARMS}
    j['gate'] = {'val': [r[f'{S.VK[task]}_A0']] * 2, 'test_row_fields_equal': S.TEST_FIELDS[task]}
    j['groups'] = [{'base_lr': base, 'lr': base * 0.1, 'steps': int(r['steps']), 'tensors_never_updated': 0}]
    j['bn'] = {a: {'batches': nb, 'modules': 7, 'min_seen': nb, 'max_seen': nb} for a in ('LASTBN', 'SWA', 'A0BN')}
    j['phase_s'] = {'swa_train': 1.0}
    return j


def write_root(root, rows, jmut=None):
    """rows: {task: [row dict or str]}; writes raw files and swa_result.json (jmut(task, i, json) may change a json)."""
    for task, rs in rows.items():
        p = os.path.join(root, S.RAW[task])
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'w') as f:
            for i, r in enumerate(rs):
                if isinstance(r, str):
                    f.write(r + '\n')
                    continue
                f.write('RESULT ' + ' '.join(f'{k}={v}' for k, v in r.items()) + '\n')
                os.makedirs(os.path.join(r['dir'], 'log'), exist_ok=True)
                j = mkjson(task, r)
                if jmut:
                    jmut(task, i, j)
                jp = os.path.join(r['dir'], 'log', 'swa_result.json')
                if not os.path.exists(jp):
                    json.dump(j, open(jp, 'w'))


def base_rows(root, mit_val=None, ett_val=None, mit_fft=None, ett_fft=None):
    rows = {'mit': [], 'ett': []}
    for k in S.keys('mit'):
        rows['mit'].append(mkrow('mit', k, root, mit_val(k) if mit_val else {a: 0.9 for a in S.ARMS}, mit_fft(k) if mit_fft else None))
    for k in S.keys('ett'):
        rows['ett'].append(mkrow('ett', k, root, ett_val(k) if ett_val else {a: 0.4 for a in S.ARMS}, ett_fft(k) if ett_fft else None))
    return rows


def run(rows, mmut=None, jmut=None, out=None, sha3=None):
    with tempfile.TemporaryDirectory() as root:
        manifests(root, mmut)
        rr = copy.deepcopy(rows(root))
        write_root(root, rr, jmut)
        try:
            o = S.judge(root, SHA, sha3=sha3)
            if out is not None:
                S.write(root, *o, SHA)
                out['decision'] = json.load(open(os.path.join(root, 'decision.json')))
            return o
        except S.Fail as e:
            return 'FAIL: ' + str(e)


def screen_of(out, c):
    return out[1][c]['screen'][0] if not isinstance(out, str) else out


# ---- verdicts ------------------------------------------------------------------------------------------------------------------
o = run(lambda root: base_rows(root))
ok('t1 all arms equal: both models stop, no clear difference', screen_of(o, S.F) == 'stop' and o[1][S.F]['mit']['label'] == 'no clear difference'
   and o[1][S.SF]['ett']['label'] == 'no clear difference', o if isinstance(o, str) else '')


def mv(d):                                                      # MIT-BIH: SWA = A0 + d (fraction of F1)
    return lambda k: {**{a: 0.9 for a in S.ARMS}, 'SWA': 0.9 + d(k)}


o = run(lambda root: base_rows(root, mit_val=mv(lambda k: 0.01)))
ok('t2 MIT +1 %p every seed, energy 1: better, bar met -> pass (both models)',
   screen_of(o, S.F) == 'pass' and o[1][S.F]['mit']['label'] == 'better' and screen_of(o, S.SF) == 'pass')
o = run(lambda root: base_rows(root, mit_val=mv(lambda k: 0.005)))
ok('t3 MIT exactly +0.5 %p: label withheld -> withheld', screen_of(o, S.F) == 'withheld' and o[1][S.F]['mit']['label_withheld'])
o = run(lambda root: base_rows(root, mit_val=mv(lambda k: 0.002)))
ok('t4 MIT +0.2 %p: no clear difference, bar met -> pass', screen_of(o, S.F) == 'pass' and o[1][S.F]['mit']['label'] == 'no clear difference')
o = run(lambda root: base_rows(root, mit_val=mv(lambda k: 0.002), mit_fft=lambda k: {**{a: 100. for a in S.ARMS}, 'SWA': 151.}))
ok('t5 bar met but energy 1.51 -> stop (energy over)', screen_of(o, S.F) == 'stop' and o[1][S.F]['screen'][2]['mit'][1] == 'over')
o = run(lambda root: base_rows(root, mit_val=mv(lambda k: 0.002), mit_fft=lambda k: {**{a: 100. for a in S.ARMS}, 'SWA': 150.}))
ok('t6 energy exactly 1.5: the box straddles -> withheld', screen_of(o, S.F) == 'withheld' and o[1][S.F]['screen'][2]['mit'][1] == 'withheld')
o = run(lambda root: base_rows(root, mit_val=mv(lambda k: 0.01 if k[3] != '7' else -0.001)))
ok('t7 MIT 2 / 3 seeds up, mean +0.63: better', o[1][S.F]['mit']['label'] == 'better')
o = run(lambda root: base_rows(root, mit_val=mv(lambda k: -0.01)))
ok('t8 MIT worse -> stop', screen_of(o, S.F) == 'stop' and o[1][S.F]['mit']['label'] == 'worse')


def ev(rf):                                                     # ETT: SWA = A0 (1 + rf(k))
    return lambda k: {**{a: 0.4 for a in S.ARMS}, 'SWA': 0.4 * (1 + rf(k))}


o = run(lambda root: base_rows(root, ett_val=ev(lambda k: -0.02)))
ok('t9 ETT R -2 % all pairs: better, bar met -> pass', screen_of(o, S.F) == 'pass' and o[1][S.F]['ett']['label'] == 'better')
o = run(lambda root: base_rows(root, ett_val=ev(lambda k: 0.02), mit_val=mv(lambda k: 0.01)))
ok('t10 ETT worse with MIT better -> stop (a worse label stops)', screen_of(o, S.F) == 'stop' and o[1][S.F]['ett']['label'] == 'worse')
o = run(lambda root: base_rows(root, ett_val=lambda k: {**{a: 0.4 for a in S.ARMS}, 'SWA': 0.398}))
ok('t11 ETT R exactly -0.5 %: bar withheld -> withheld', screen_of(o, S.F) == 'withheld' and o[1][S.F]['ett']['bar_withheld'])
o = run(lambda root: base_rows(root, ett_val=ev(lambda k: -0.02 if k[3] in ('42', '7') and k[1] == 'ETTh1' or (k[1] == 'ETTm1' and k[3] == '42') or (k[1], k[2], k[3]) == ('ETTm1', '96', '7') else 0.004)))
ok('t12 ETT 7 / 12 negative pairs count', sum(x < 0 for x in o[1][S.F]['ett']['r']) == 7)
o = run(lambda root: base_rows(root, mit_val=lambda k: {'A0': 0.9, 'A0BN': 0.901, 'LAST': 0.88, 'LASTBN': 0.903, 'SWA': 0.907},
                               ett_val=lambda k: {'A0': 0.4, 'A0BN': 0.401, 'LAST': 0.41, 'LASTBN': 0.399, 'SWA': 0.396}))
p = o[1][S.F]['parts mit']
pe = o[1][S.F]['parts ett']
ok('t13 MIT parts: averaging + extra + BN = total (exact)', p['averaging'][0] + p['restart + extra training'][0] + p['BN recomputation'][0] == p['total'][0]
   and p['total'][0] == Fraction(7, 10))
ok('t14 ETT parts over A0: averaging + extra + BN = total = r', pe['averaging'][0] + pe['restart + extra training'][0] + pe['BN recomputation'][0] == pe['total'][0]
   and pe['total'][0] == o[1][S.F]['ett']['R'])
ok('t15 interaction F - SF = 0 when both models are equal', o[2]['mit'][0] == 0 and o[2]['ett'][0] == 0)
o = run(lambda root: base_rows(root, mit_val=mv(lambda k: 0.001)))
ok('t16 MIT exactly +0.1 %p every seed: bar withheld -> withheld (independent boundary)',
   screen_of(o, S.F) == 'withheld' and o[1][S.F]['mit']['bar_withheld'] and o[1][S.F]['mit']['label'] == 'no clear difference')
o = run(lambda root: base_rows(root, ett_val=lambda k: {**{a: 0.4 for a in S.ARMS}, 'SWA': 0.396}))
ok('t17 ETT exactly -1 % every pair: label withheld -> withheld (independent boundary)',
   screen_of(o, S.F) == 'withheld' and o[1][S.F]['ett']['label_withheld'])
box = {}
o = run(lambda root: base_rows(root, mit_val=mv(lambda k: 0.005)), out=box)
dF = box.get('decision', {}).get('F', {})
ok('t18 decision.json keeps the withheld flags and the bar / energy status (A0 0.900000, SWA 0.905000)',
   dF.get('screen') == 'withheld' and dF['settings']['mit']['label'] == 'better' and dF['settings']['mit']['label_withheld'] is True
   and dF['settings']['mit']['energy_status'] == 'ok' and 'bar_status' in dF['settings']['ett'], json.dumps(dF)[:200])

# ---- fail-closed ---------------------------------------------------------------------------------------------------------------


def fails(name, fn=None, text='', mmut=None, jmut=None):
    def rows(root):
        r = base_rows(root)
        if fn:
            fn(r)
        return r
    o = run(rows, mmut=mmut, jmut=jmut)
    ok(name, isinstance(o, str) and o.startswith('FAIL') and text in o, o if isinstance(o, str) else 'no failure')


fails('f1 a missing MIT row', lambda r: r['mit'].pop(), 'missing rows')
fails('f2 a duplicate ETT row', lambda r: r['ett'].append(copy.deepcopy(r['ett'][0])), 'duplicate')
fails('f3 a SKIP line', lambda r: r['ett'].append('SKIP(rc=1) cond=rd_pop_lif_memd seed=42'), 'SKIP')
fails('f4 an ETT source sha that is not its pin', lambda r: r['ett'][3].update(src_line_sha='f' * 64), 'pin')
fails('f5 field order changed', lambda r: r['mit'].__setitem__(0, dict(reversed(list(r['mit'][0].items())))), 'field list')
fails('f6 K != ceil(B / 4)', lambda r: r['ett'][0].update(K='9', n_models='10'), 'ceil')
fails('f7 n_models != K + 1', lambda r: r['mit'][0].update(n_models='3'), 'n_models')
fails('f8 b / N not the source run', lambda r: r['ett'][0].update(b='3', N='7', B='7', K='2', n_models='3'), 'source run')
fails('f9 a judged value with 5 decimals', lambda r: r['mit'][0].update(vf1_SWA='0.90000'), '6 decimals')
fails('f10 gate not PASS', lambda r: r['ett'][0].update(gate='FAIL'), 'gate')
fails('f11 run sha differs', lambda r: r['mit'][1].update(sha='zzz'), 'sha')
fails('f12 lr_frac differs', lambda r: r['mit'][1].update(lr_frac='0.2'), 'lr_frac')
fails('f13 an unexpected row (other seed)', lambda r: r['mit'].append({**r['mit'][0], 'seed': '123'}), 'unexpected')
fails('f14 MIT b not 29', lambda r: r['mit'][0].update(b='28'), 'source run')
fails('f15 swa_result.json arm value differs from RESULT', jmut=lambda t, i, j: t == 'mit' and i == 0 and j['arms']['SWA']['val'].update(f1=0.1),
      text='arm SWA')
fails('f16 S3 pin file with the wrong keys', mmut=lambda m, s3: (s3.clear(), s3.update({'x': entry('mit', (S.SF, None, None, '42'))})),
      text='qa23_pins_s3.json')
fails('f17 S3 pins present but the row sha differs', mmut=lambda m, s3: [e.update(line_sha='3' * 64) for e in s3.values()], text='pin')


def run_link():
    with tempfile.TemporaryDirectory() as root:
        manifests(root)
        rr = base_rows(root)
        write_root(root, rr)
        real = rr['ett'][0]['dir']
        ln = real + '_ln'
        os.symlink(real, ln)
        rr['ett'][0]['dir'] = ln
        write_root(root, rr)
        try:
            S.judge(root, SHA)
            return 'no failure'
        except S.Fail as e:
            return 'FAIL: ' + str(e)


o = run_link()
ok('f18 a run folder through a link (not the registered path)', o.startswith('FAIL') and ('link' in o or 'registered path' in o), o)
ok('f19 registered field list: MIT 35 / ETT 37 fields', len(S.fields_for('mit')) == 35 and len(S.fields_for('ett')) == 37,
   f"{len(S.fields_for('mit'))} / {len(S.fields_for('ett'))}")


def run_sha3(mit_sha, sha3, task_only=None):     # MIT-BIH rows carry their own part's sha (S3 runs at the pin tag)
    with tempfile.TemporaryDirectory() as root:
        manifests(root)
        rr = base_rows(root)
        for r in rr['mit']:
            r['sha'] = mit_sha
        write_root(root, rr)
        try:
            if task_only:
                return len(S.load(root, task_only, (sha3 or SHA) if task_only == 'mit' else SHA))
            return S.judge(root, SHA, sha3=sha3)
        except S.Fail as e:
            return 'FAIL: ' + str(e)


o = run_sha3('def5678', None)
ok('f20 MIT-BIH rows with another sha and no --sha3 -> fail', isinstance(o, str) and 'sha def5678' in o, o if isinstance(o, str) else '')
o = run_sha3('def5678', 'def5678')
ok('f21 MIT-BIH rows at --sha3, ETT rows at --sha -> judged', not isinstance(o, str) and screen_of(o, S.F) == 'stop', o if isinstance(o, str) else '')
o = run_sha3(SHA, 'def5678')
ok('f22 --sha3 given but the MIT-BIH rows carry --sha -> fail', isinstance(o, str) and 'sha ' + SHA in o, o if isinstance(o, str) else '')
ok('f23 check-only loads one task (ETT 24 rows, MIT-BIH 6 rows at --sha3)',
   run_sha3('def5678', 'def5678', 'ett') == 24 and run_sha3('def5678', 'def5678', 'mit') == 6)


def pin_try(v, with_s3=True):
    with tempfile.TemporaryDirectory() as root:
        manifests(root)
        if not with_s3:
            os.remove(S.S3_PINS)
        try:
            return S.pin_of(v)
        except S.Fail as e:
            return 'FAIL: ' + str(e)


kp = ('rd_pop_lif_memd', 'ETTh1', '96', '42')
ok('f24 --pin ett / mit F return the registered pins; mit F needs no S3 pin file',
   pin_try(['ett', kp[0], kp[3], kp[1], kp[2]]) == S.SRC_PINS[kp]
   and pin_try(['mit', S.F, '7'], with_s3=False) == S.S3F_PINS[(S.F, None, None, '7')])
ok('f25 --pin with an unregistered key / wrong arity / Spikformer(DE) MIT-BIH before the S3 pin file fails',
   pin_try(['ett', kp[0], '43', 'ETTh1', '96']).startswith('FAIL') and pin_try(['mit', kp[0]]).startswith('FAIL')
   and pin_try(['ett', kp[0], '42', 'ETTh2', '96']).startswith('FAIL') and pin_try(['mit', S.SF, '7'], with_s3=False).startswith('FAIL'))
# a real RESULT row of swa_posthoc.py (smoke 2026-12-22, Spikformer(DE) ETTh1 H96 seed 42, K = 2; dir replaced)
REAL = 'RESULT exp=nsmt_flif_v1_swa task=ett cond=spkall_lif seed=42 ds=ETTh1 pl=96 b=4 N=8 B=8 K=2 n_models=3 steps=266 lr_frac=0.1 swa_frac=0.25 vmae_A0=0.551788 vmae_A0BN=0.551425 vmae_LAST=0.550335 vmae_LASTBN=0.550611 vmae_SWA=0.550654 fft_A0=7.220087 fft_A0BN=7.230975 fft_LAST=7.238253 fft_LASTBN=7.238864 fft_SWA=7.235007 rho_neo_A0=None rho_neo_SWA=None rho_hippo_A0=0.087709 rho_hippo_SWA=0.090229 move_last=1.594343e-02 move_swa=8.683583e-03 bn_batches=133 gate=PASS src_line_sha=d1da4333166a9c080e7eb5c2f762708256e91e1d7262f74199c7a18e6b78a55c w_sha=3454aa9ee1ee3e393dc22b1ef5c4a627e044ca65944725dcc17b45499e248dcf time_s=270 sha=4c72bdf0a dir=/x/run'
kr = ('spkall_lif', 'ETTh1', '96', '42')
er = {**entry('ett', kr), 'files': {**entry('ett', kr)['files'], S.SRC_FILES['ett'][1]: '3454aa9ee1ee3e393dc22b1ef5c4a627e044ca65944725dcc17b45499e248dcf'}}
try:
    o = S.check_row(S.Q.parse_line(REAL, 'real'), 'ett', kr, er, '4c72bdf0a', 'real')
except S.Fail as e:
    o = 'FAIL: ' + str(e)
ok('f26 a real swa_posthoc.py RESULT row passes check_row (b 4, N 8, K 2, steps = 2 x 133)', isinstance(o, dict) and (o['b'], o['N'], o['K']) == (4, 8, 2), str(o))

# Codex AQ P1-3 counterexample: one json shared by every row, wrong identity / hash / gate, MIT-BIH F1 0.90 -> 0.91
def shared_json(root_rows):
    def rows(root):
        r = base_rows(root, mit_val=mv(lambda k: 0.01))
        for t in ('mit', 'ett'):
            for x in r[t][1:]:
                x['dir'] = r[t][0]['dir']
        return r
    return rows


def bad_ident(t, i, j):
    j.update(seed=99, cond='wrong')
    j['source_hash']['raw_line'] = 'wrong'
    j['gate'] = {'val': ['0', '1'], 'test_row_fields_equal': 1}


o = run(shared_json(None), jmut=bad_ident)
ok('f27 Codex AQ counterexample (shared json, wrong seed / cond / hash / gate) -> fail, not pass', isinstance(o, str) and o.startswith('FAIL'), o if isinstance(o, str) else 'judged')
o = run(shared_json(None))
ok('f28 rows sharing one run folder / json -> fail', isinstance(o, str) and ('registered path' in o or 'shared' in o), o if isinstance(o, str) else 'judged')
fails('f29 json seed differs', jmut=lambda t, i, j: t == 'ett' and i == 2 and j.update(seed=99), text="['seed']")
fails('f30 json source hash differs', jmut=lambda t, i, j: t == 'mit' and i == 4 and j['source_hash'].update(raw_line='0' * 64), text='source_hash')
fails('f31 gate pair is not the A0 value twice', jmut=lambda t, i, j: t == 'ett' and i == 0 and j['gate'].update(val=['0', '1']), text='validation gate')
fails('f32 test / energy gate field count 1', jmut=lambda t, i, j: t == 'mit' and i == 0 and j['gate'].update(test_row_fields_equal=1), text='test / energy gate')
fails('f33 MIT vf1_SWA = 1.100000', lambda r: r['mit'][0].update(vf1_SWA='1.100000'), 'range')
fails('f34 vmae_A0 = 0.000000', lambda r: r['ett'][0].update(vmae_A0='0.000000'), 'range')
fails('f35 fft_A0 = 0.000000', lambda r: r['ett'][1].update(fft_A0='0.000000'), 'range')
fails('f36 b = 100, N = B = 50, K = 13', lambda r: r['ett'][0].update(b='100', N='50', B='50', K='13', n_models='14'), 'source run')
fails('f37 steps 13 with bn_batches 999', lambda r: r['ett'][0].update(steps='13', bn_batches='999'), 'bn_batches')
fails('f38 move_last = NaN', lambda r: r['mit'][2].update(move_last='NaN'), 'move_last')
fails('f39 rho_hippo_SWA = inf', lambda r: r['ett'][5].update(rho_hippo_SWA='inf'), 'rho_hippo_SWA')
fails('f40 w_sha = x', lambda r: r['ett'][6].update(w_sha='x'), 'w_sha')
fails('f41 F rho_neo = None (only Spikformer(DE) may have None)', lambda r: r['mit'][0].update(rho_neo_A0='None'), 'rho_neo_A0')
fails('f42 a group lr that is not base x 0.1', jmut=lambda t, i, j: t == 'ett' and i == 3 and j['groups'][0].update(lr=1e-3), text='group')
fails('f43 BN batches of an arm differ', jmut=lambda t, i, j: t == 'mit' and i == 1 and j['bn']['SWA'].update(min_seen=1), text='BatchNorm')
fails('f44 manifest without one ETT source', mmut=lambda m, s3: m.pop(S.mkey('ett', S.keys('ett')[0])), text='registered 27')
fails('f45 manifest line_sha differs from the pin in the judge', mmut=lambda m, s3: m[S.mkey('ett', S.keys('ett')[5])].update(line_sha='e' * 64),
      text='pin in this file')
fails('f46 manifest b / N not rule (b)', mmut=lambda m, s3: m[S.mkey('ett', S.keys('ett')[0])].update(N=9), text='registered recipe')
fails('f47 json with a NaN constant', jmut=lambda t, i, j: t == 'mit' and i == 0 and j.update(time_s=float('nan')), text='non-finite')


def skip_count(lines, task, k):
    with tempfile.TemporaryDirectory() as root:
        p = os.path.join(root, 'raw.txt')
        open(p, 'w').write('\n'.join(lines) + '\n')
        return S.src_lines(p, task, k)


good = 'RESULT exp=nsmt_flif_v1_cls cond=spkall_lif dataset=MITBIH seed=7 lr=0.01 val=1 val_f1=0.9 pe=0 dir=/x'
forms = ['SKIP(rc=1, no result) cond=spkall_lif seed=7 lr=0.01 val=1 out=/x/o.stdout',
         'SKIP(result parse failed) cond=spkall_lif seed=7 out=/x/o.stdout',
         'SKIP(validation parse failed) cond=spkall_lif seed=7 out=/x/o.stdout']
ks = (S.SF, None, None, '7')
res = [skip_count([good, f], 'mit', ks) for f in forms]
ok('f48 the three real MIT-BIH SKIP forms of the same cond / seed are counted (Codex AQ P2-1)', all(len(h) == 1 and sk == 1 for h, sk in res), str([(len(h), sk) for h, sk in res]))
h, sk = skip_count([good, 'SKIP(rc=1, no result) cond=spkall_lif seed=7 lr=0.01 val=0 out=/x'], 'mit', ks)
ok('f49 a SKIP that is explicitly another setting (val=0) is not counted', len(h) == 1 and sk == 0)


def run_hardlink():
    with tempfile.TemporaryDirectory() as root:
        manifests(root)
        rr = base_rows(root)
        write_root(root, rr)
        a, b = (os.path.join(rr['ett'][i]['dir'], 'log', 'swa_result.json') for i in (0, 1))
        os.remove(b)
        os.link(a, b)
        try:
            S.judge(root, SHA)
            return 'no failure'
        except S.Fail as e:
            return 'FAIL: ' + str(e)


o = run_hardlink()
ok('f50 two rows whose swa_result.json is one file (hard link, same inode) -> fail', o.startswith('FAIL') and 'shared' in o, o)
n_f = sum(1 for _, c in R if not c)
print(f'{len(R) - n_f} PASS, {n_f} FAIL')
sys.exit(1 if n_f else 0)
