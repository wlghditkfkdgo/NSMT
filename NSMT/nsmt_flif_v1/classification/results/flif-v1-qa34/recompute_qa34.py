"""MODI 2026-12-24 (qa34 / E36, C-i): separate-script recomputation of the registered readings from the raw rows.

Written after the run and after reading the judge output (summary.md, decision.json), from the registered rule text
(docs/MODI_PROJECT_LOG.md 2026-12-24 11:59 entry, sections 5, 6 and 8) and the row files. It does not import or call summarize_qa34.py.
Limited independence (Codex BZ P2-4): the same author wrote the evaluation script, the judge and this file; the six branch lines of
the 5-seed rule in five() and the body of the cell-label function cell() are identical to the judge's code, so a shared misreading of the rule text or a
shared implementation error would not be caught here (Codex results audit BZ, with its own parser, is the outside check).

What it does
  1. Reads the 20 row files with its own strict JSON reader (duplicate keys, NaN / Infinity rejected), checks the file set, the row
     sha256 against rows.sha256 and the per-job hash log, the evaluation commit against the git tag, smoke = False, n / N, the gate
     count (registered: MIT-BIH F 28, D 76; SHD F 30, D 78) and that every gate is True (not the gate names; Codex BZ checked the name
     sets), acc = correct / n, plain = full.
  2. Checks the full condition against stored references: MIT-BIH <stored_dir>/log/final+result.csv (f1, overall_acc) and the suite
     raw.txt RESULT row with the same dir= and sha=; SHD the RESULT row of results/flif-v1-shd-qa30/raw.txt (cond, pe = 0, seed; acc,
     macro_f1) -- the same SHD file the judge reads, parsed here by separate code.
  3. Checks masks / permutation index: identical across the checkpoints of a task, the registered structure, and the canonical JSON
     sha256 (sort_keys, compact separators) = the registered pins. Donor: the row's donor_sha256 (sha256 of the int64 index bytes, not
     canonical JSON; Codex BZ P2-6) = the pin; the donor array is not regenerated here (Codex BZ regenerated it).
  4. Recomputes J1, J2, the cell labels, J4, the report-only J3, per-draw, leave-one-draw-out and F - D of the J1 deltas, and scores
     P1-P7, all from the rule text; SHD accuracy deltas as exact fractions.
  5. Compares the readings and numbers of decision.json (the prediction texts and the full JSON structure are not compared), and the
     printed 5-seed-mean / suffix / reorder tables of summary.md (at the printed precision); the comparison counts include key-set,
     array, position-label and count checks (Codex BZ P2-5). Writes the output next to this file (recompute_qa34_out.txt).
usage (classification folder of the run worktree): python -I -B results/flif-v1-qa34/recompute_qa34.py
"""
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
CLS = os.path.abspath(os.path.join(HERE, '..', '..'))
TAG = 'exp/nsmt-flif-neo-20261224-qa34-prereg'
TASKS, MODELS, SEEDS = ('mb', 'shd'), ('F', 'D'), (42, 7, 2026, 123, 1024)
NTOK = {'mb': 11, 'shd': 100}
NTEST = {'mb': 32833, 'shd': 2264}
CUTS = {'mb': (3, 6, 9), 'shd': (25, 50, 75)}
POS = {'mb': (3, 6, 9, 10), 'shd': (25, 50, 75, 99)}
GATES_N = {('mb', 'F'): 28, ('mb', 'D'): 76, ('shd', 'F'): 30, ('shd', 'D'): 78}
PINS = {'mb': ('bf3883d18644099e57011eaf23d46c699e5d3c54bb37190f87c5f8616ac3914f',
               '7fe3fd590178639ed99ab3d7d7ce20b457cf6d863b5a0d26d7dacf71f7671689',
               '6366478d23840fa9482468682e6a7b09b45587970f3923b565c786e74591757c'),
        'shd': ('a12ba97f58cfe23638d273d6356b79b41d0d07b3abcfaf4befdf2d36e3c4e02e',
                'd0f7a054ab3ccddf7d23e64f3bda280c0367ef872cff301d7d7bd71fdc501cfb',
                'b31db7e6d0bcc14a01e42678b60c17446e76eea32fcee5800c2bf43a0d5baf76')}
SHD_COND = {'F': 'F', 'D': 'D'}
THR, NEED = 0.5, 4

OUT = []
CHECKS = {'pass': 0, 'fail': 0}
CMP = {'match': 0, 'mismatch': 0}


def say(s=''):
    OUT.append(s)
    print(s)


def check(ok, what):
    CHECKS['pass' if ok else 'fail'] += 1
    if not ok:
        say(f'CHECK FAIL: {what}')


def cmp(where, mine, theirs, tol=0.0):
    """mine vs the judge's value; numbers within tol, everything else exact"""
    if isinstance(mine, (int, float, Fraction)) and not isinstance(mine, bool) and isinstance(theirs, (int, float)) and not isinstance(theirs, bool):
        ok = abs(float(mine) - float(theirs)) <= tol
    else:
        ok = mine == theirs
    CMP['match' if ok else 'mismatch'] += 1
    if not ok:
        say(f'MISMATCH {where}: recompute {mine!r} vs judge {theirs!r}')
    return ok


# ------------------------------------------------------------------------------------------------ reading
def strict_load(p):
    def hook(pairs):
        seen = {}
        for k, v in pairs:
            if k in seen:
                raise ValueError(f'{p}: duplicate key {k}')
            seen[k] = v
        return seen

    def bad(x):
        raise ValueError(f'{p}: non-finite constant {x}')

    with open(p, 'rb') as f:
        return json.loads(f.read().decode('utf-8'), object_pairs_hook=hook, parse_constant=bad)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def canon_sha(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def result_rows(path):
    """RESULT key=value lines of a raw.txt (values kept as strings)"""
    out = []
    with open(path) as f:
        for ln in f:
            if not ln.startswith('RESULT '):
                continue
            d = {}
            for tok in ln.split()[1:]:
                if '=' in tok:
                    k, v = tok.split('=', 1)
                    d[k] = v
            out.append(d)
    return out


def final_result(stored_dir):
    p = os.path.join(stored_dir, 'log', 'final+result.csv')
    with open(p) as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    head = [x.strip() for x in lines[0].split(',')]
    vals = [x.strip() for x in lines[-1].split(',')]
    return dict(zip(head, vals))


def load_rows():
    rd = os.path.join(HERE, 'rows')
    want = {f'{t}_{m}_seed{s}.json' for t in TASKS for m in MODELS for s in SEEDS}
    have = set(os.listdir(rd))
    check(have == want, f'row files {sorted(have ^ want)}')
    rl = {}
    with open(os.path.join(HERE, 'rows.sha256')) as f:
        for ln in f:
            h, p = ln.split()
            rl[os.path.basename(p)] = h
    hl = {}
    with open(os.path.join(CLS, 'results', 'flif-v1-qa34-row-hashes.txt')) as f:
        for ln in f:
            h, p = ln.split()
            hl[os.path.basename(p)] = h
    check(set(rl) == want and set(hl) == want, 'rows.sha256 / hash log name sets')
    R = {}
    for fn in sorted(want):
        p = os.path.join(rd, fn)
        check(os.path.isfile(p) and not os.path.islink(p), f'{fn} is a regular file')
        h = sha256(p)
        check(h == rl.get(fn) == hl.get(fn), f'{fn} sha256 = rows.sha256 = hash log')
        r = strict_load(p)
        t, m, s = re.match(r'^(mb|shd)_(F|D)_seed(\d+)\.json$', fn).groups()
        R[(t, m, int(s))] = r
    return R


# ------------------------------------------------------------------------------------------------ row checks
def row_checks(R, tag_sha):
    for (t, m, s), r in sorted(R.items()):
        k = f'{t}:{m}:{s}'
        check(r['key'] == k and r['task'] == t and r['model'] == m and r['seed'] == s, f'{k} key fields')
        check(r['smoke'] is False, f'{k} smoke False')
        check(r['eval_sha'] == tag_sha, f'{k} eval_sha = tag commit')
        check(r['n'] == NTEST[t] and r['N'] == NTOK[t], f'{k} n / N')
        g = r['gates']
        check(len(g) == GATES_N[(t, m)] and all(v is True for v in g.values()), f'{k} gates {len(g)} all True')
        check(r['state_sha256_before'] == r['state_sha256_after'], f'{k} state hash unchanged')
        met = r['metrics']
        check(set(met) == {'plain', 'full', 'causal', 'rand0', 'rand1', 'rand2'}, f'{k} metric conditions')
        for c, v in met.items():
            check(v['n'] == NTEST[t] and 0 <= v['correct'] <= v['n'] and abs(v['acc'] - v['correct'] / v['n']) <= 1e-12,
                  f'{k} {c} acc = correct / n')
        check(met['plain'] == met['full'], f'{k} plain = full metrics')
        check(set(r['pred_flip']) == {'full', 'causal', 'rand0', 'rand1', 'rand2'} and r['pred_flip']['full'] == 0, f'{k} full flips 0')
        check(all(v == 0 for v in r['pred_rule_vs_argmax'].values()), f'{k} prediction rule = logit argmax everywhere')
        check(abs(r['future_pair_fraction'] - (NTOK[t] - 1) / (2 * NTOK[t])) <= 1e-15, f'{k} pair fraction')


def stored_checks(R):
    """full condition vs stored references read here (not via the judge)"""
    shd = result_rows(os.path.join(CLS, 'results', 'flif-v1-shd-qa30', 'raw.txt'))
    for (t, m, s), r in sorted(R.items()):
        k = f'{t}:{m}:{s}'
        full = r['metrics']['full']
        if t == 'mb':
            fr = final_result(r['stored_dir'])
            check(int(fr['n_test']) == NTEST['mb'], f'{k} final+result n_test')
            check(abs(full['f1'] - float(fr['f1'])) <= 1e-6 and abs(full['acc'] - float(fr['overall_acc'])) <= 1e-6,
                  f'{k} full f1 / acc vs final+result.csv ({full["f1"]:.6f} / {fr["f1"]}, {full["acc"]:.6f} / {fr["overall_acc"]})')
            suite = r['stored_dir'].split('/log/')[1].split('/')[0]
            rows = [d for d in result_rows(os.path.join(CLS, 'results', suite, 'raw.txt')) if d.get('dir') == r['stored_dir']]
            check(len(rows) >= 1 and all(d.get('sha') == r['stored_sha'] and d.get('seed') == str(s) and d.get('val') == '0'
                                         and d.get('f1') == fr['f1'] and d.get('overall_acc') == fr['overall_acc'] for d in rows),
                  f'{k} suite {suite} raw.txt RESULT row(s) with this dir: {len(rows)}, sha / seed / val / metrics')
            check(abs(r['stored_metric']['f1'] - float(fr['f1'])) <= 1e-12 and abs(r['stored_metric']['acc'] - float(fr['overall_acc'])) <= 1e-12,
                  f'{k} row stored_metric = final+result')
        else:
            rows = [d for d in shd if d.get('cond') == SHD_COND[m] and d.get('pe') == '0' and d.get('seed') == str(s)]
            check(len(rows) == 1, f'{k} SHD raw.txt rows {len(rows)}')
            d = rows[0]
            check(d.get('dir') == r['stored_dir'] and d.get('sha') == r['stored_sha'] == '72a795f44', f'{k} SHD dir / sha')
            check(full['correct'] == round(float(d['acc']) * NTEST['shd']) and abs(full['acc'] - float(d['acc'])) <= 5e-7
                  and abs(full['macro_f1'] - float(d['macro_f1'])) <= 5e-7 + 1e-12, f'{k} SHD full vs RESULT acc / macro_f1')


def pin_checks(R):
    for t in TASKS:
        rs = [R[(t, m, s)] for m in MODELS for s in SEEDS]
        for name, i in (('masks', 0), ('perm_index', 1)):
            hs = {canon_sha(r[name]) for r in rs}
            check(hs == {PINS[t][i]}, f'{t} {name} canonical sha256 = pin (got {sorted(h[:12] for h in hs)})')
        check({r['donor_sha256'] for r in rs} == {PINS[t][2]}, f'{t} donor sha256 = pin')
        N = NTOK[t]
        M = rs[0]['masks']
        check(set(M) == {'rand0', 'rand1', 'rand2'}, f'{t} mask set')
        for nm, a in M.items():
            ok = len(a) == N and all(len(row) == N and set(row) <= {0, 1} and sum(row) == i + 1 and row[i] == 1 for i, row in enumerate(a))
            causal = all(a[i][j] == (1 if j <= i else 0) for i in range(N) for j in range(N))
            check(ok and not causal, f'{t} {nm} structure (row sum i + 1, diagonal, not causal)')
        check(len({json.dumps(M[x]) for x in M}) == 3, f'{t} three distinct draws')
        P = rs[0]['perm_index']
        for d in POS[t]:
            p = P[f'perm{d}']
            check(sorted(p[:d]) == list(range(d)) and all(p[i] != i for i in range(d)) and p[d:] == list(range(d, N)),
                  f'{t} perm{d}: prefix derangement + identity suffix')
            w = list(range(N))
            w[d - 2], w[d - 1] = w[d - 1], w[d - 2]
            check(P[f'swap{d}'] == w, f'{t} swap{d}: adjacent exchange')


# ------------------------------------------------------------------------------------------------ rule
def primary(t, met):
    """%p-ready primary metric: MIT-BIH macro-F1 (float), SHD exact accuracy k / 2264"""
    return met['f1'] if t == 'mb' else Fraction(met['correct'], NTEST['shd'])


def five(t, ds):
    """5-seed rule on per-seed deltas (%p): (mean, n_pos, n_neg, code)"""
    if t == 'shd':
        mean = sum(ds, Fraction(0)) / len(ds)
    else:
        mean = math.fsum(ds) / len(ds)
    npos = sum(1 for x in ds if x > 0)
    nneg = sum(1 for x in ds if x < 0)
    if t == 'mb' and abs(abs(mean) - THR) <= 1e-9:
        return mean, npos, nneg, 'withheld'
    if mean <= -THR and nneg >= NEED:
        return mean, npos, nneg, 'neg'
    if mean >= THR and npos >= NEED:
        return mean, npos, nneg, 'pos'
    return mean, npos, nneg, 'none'


LAB = {'J1': {'neg': 'drop shown', 'pos': 'rise shown', 'none': 'not shown', 'withheld': 'withheld (boundary)'},
       'J2': {'neg': 'causal lower shown', 'pos': 'causal higher shown', 'none': 'not shown', 'withheld': 'withheld (boundary)'},
       'J3': {'neg': 'random drop shown', 'pos': 'random rise shown', 'none': 'not shown', 'withheld': 'withheld (boundary)'}}


def cell(j1, j2):
    if j1 == 'withheld' or (j1 == 'neg' and j2 == 'withheld'):
        return 'withheld (boundary)'
    if j1 == 'pos':
        return 'causal mask raised the metric'
    if j1 == 'none':
        return 'causal metric effect not shown'
    return {'neg': 'greater drop under causal than matched random masking', 'none': 'causal drop shown, selectivity not shown',
            'pos': 'causal less harmful than matched random masking'}[j2]


def delta(t, a, b):
    return 100 * (a - b)


def recompute(R):
    out = dict(J1={}, J2={}, J3={}, cell={}, per_draw={}, lodo={}, FD={}, J4={})
    for t in TASKS:
        for m in MODELS:
            c = f'{t}:{m}'
            P = [{k: primary(t, R[(t, m, s)]['metrics'][k]) for k in ('full', 'causal', 'rand0', 'rand1', 'rand2')} for s in SEEDS]
            def rmean(p, which=(0, 1, 2)):
                return sum((p[f'rand{i}'] for i in which), Fraction(0) if t == 'shd' else 0.0) / len(which)
            series = {
                'J1': [delta(t, p['causal'], p['full']) for p in P],
                'J2': [delta(t, p['causal'], rmean(p)) for p in P],
                'J3': [delta(t, rmean(p), p['full']) for p in P],
            }
            for j in ('J1', 'J2', 'J3'):
                mean, npos, nneg, code = five(t, series[j])
                out[j][c] = dict(d=series[j], mean=mean, n_pos=npos, n_neg=nneg, code=code, label=LAB[j][code])
            out['cell'][c] = cell(out['J1'][c]['code'], out['J2'][c]['code'])
            pd = {}
            for i in range(3):
                ds = [delta(t, p['causal'], p[f'rand{i}']) for p in P]
                mean, npos, nneg, code = five(t, ds)
                pd[f'causal-rand{i}'] = dict(d=ds, mean=mean, n_pos=npos, n_neg=nneg, code=code, label=LAB['J2'][code])
                ds = [delta(t, p[f'rand{i}'], p['full']) for p in P]
                mean, npos, nneg, code = five(t, ds)
                pd[f'rand{i}-full'] = dict(d=ds, mean=mean, n_pos=npos, n_neg=nneg, code=code, label=LAB['J3'][code])
            out['per_draw'][c] = pd
            lo = {}
            for i in range(3):
                keep = tuple(x for x in range(3) if x != i)
                ds = [delta(t, p['causal'], rmean(p, keep)) for p in P]
                mean, npos, nneg, code = five(t, ds)
                lo[f'without rand{i}'] = dict(d=ds, mean=mean, n_pos=npos, n_neg=nneg, code=code, label=LAB['J2'][code])
            out['lodo'][c] = lo
        out['FD'][t] = [a - b for a, b in zip(out['J1'][f'{t}:F']['d'], out['J1'][f'{t}:D']['d'])]
        v = [sum(R[(t, 'F', s)]['perm'][f'perm{d}']['rq']['mean'] for d in POS[t]) / len(POS[t]) for s in SEEDS]
        if any(abs(x - 0.05) <= 1e-12 for x in v):
            lab = 'withheld (boundary)'
        else:
            lab = 'shown' if all(x >= 0.05 for x in v) else 'not shown'
        out['J4'][t] = dict(v=v, n_ge=sum(1 for x in v if x >= 0.05), label=lab)
    return out


def predictions(R, X):
    def st(ok, wh=False):
        return 'withheld' if wh else ('right' if ok else 'wrong')

    def ov(u):
        v = list(u.values())
        return 'wrong' if 'wrong' in v else ('withheld' if 'withheld' in v else 'right')

    cells = [f'{t}:{m}' for t in TASKS for m in MODELS]
    P = {}
    u = {c: st(X['J1'][c]['label'] == 'drop shown', X['J1'][c]['code'] == 'withheld') for c in cells}
    P['P1'] = (u, ov(u))
    u = {c: st(X['J2'][c]['label'] == 'not shown', X['J2'][c]['code'] == 'withheld') for c in cells}
    P['P2'] = (u, ov(u))
    u = {t: st(X['J4'][t]['label'] == 'shown', X['J4'][t]['label'].startswith('withheld')) for t in TASKS}
    P['P3'] = (u, ov(u))
    P['P4'] = ({}, 'prerequisite passed (not scored)')
    u = {}
    for t in TASKS:
        ref = Fraction(NTOK[t] - 1, 2 * NTOK[t])
        for s in SEEDS:
            dv = abs(Fraction(R[(t, 'D', s)]['future_score_share']) - ref)
            u[f'{t}:D:{s}'] = st(dv <= Fraction(1, 10), abs(dv - Fraction(1, 10)) <= Fraction(1, 10 ** 12))
    P['P5'] = (u, ov(u))
    u = {}
    for t, lim in (('mb', Fraction(1, 100)), ('shd', Fraction(1, 10))):
        for m in MODELS:
            frac = sum(Fraction(R[(t, m, s)]['pred_flip']['causal'], NTEST[t]) for s in SEEDS) / 5
            u[f'{t}:{m}'] = st(frac > lim)
    P['P6'] = (u, ov(u))
    u = {}
    for t in TASKS:
        for s in SEEDS:
            fz = R[(t, 'D', s)]['firing']
            u[f'{t}:D:{s}'] = st(all(fz[c]['attn'] < fz['full']['attn'] for c in ('causal', 'rand0', 'rand1', 'rand2')))
    P['P7'] = (u, ov(u))
    return P


# ------------------------------------------------------------------------------------------------ comparison
def tol(t):
    return 1e-9 if t == 'mb' else 1e-12


def cmp_series(where, t, mine, theirs):
    cmp(f'{where}.code', mine['code'], theirs['code'])
    cmp(f'{where}.label', mine['label'], theirs['label'])
    cmp(f'{where}.n_pos', mine['n_pos'], theirs['n_pos'])
    cmp(f'{where}.n_neg', mine['n_neg'], theirs['n_neg'])
    cmp(f'{where}.mean', mine['mean'], theirs['mean'], tol(t))
    for i, s in enumerate(SEEDS):
        cmp(f'{where}.d[{s}]', mine['d'][i], theirs['d'][i], tol(t))
    if t == 'shd':
        ex = theirs.get('exact')
        cmp(f'{where}.exact', [str(x) for x in mine['d']], [str(Fraction(x)) for x in ex] if ex else ex)
    else:
        cmp(f'{where}.exact', None, theirs.get('exact'))


def compare_decision(X, P, D):
    rd = D['readings']
    for c in X['J1']:
        t = c.split(':')[0]
        cmp_series(f'J1[{c}]', t, X['J1'][c], rd['J1'][c])
        cmp_series(f'J2[{c}]', t, X['J2'][c], rd['J2'][c])
        cmp(f'cell[{c}]', X['cell'][c], rd['cell'][c])
        cmp_series(f'J3[{c}]', t, X['J3'][c], rd['report']['J3'][c])
        cmp(f'per_draw[{c}] keys', sorted(X['per_draw'][c]), sorted(rd['report']['per_draw'][c]))
        for k in X['per_draw'][c]:
            cmp_series(f'per_draw[{c}][{k}]', t, X['per_draw'][c][k], rd['report']['per_draw'][c][k])
        cmp(f'lodo[{c}] keys', sorted(X['lodo'][c]), sorted(rd['report']['lodo'][c]))
        for k in X['lodo'][c]:
            cmp_series(f'lodo[{c}][{k}]', t, X['lodo'][c][k], rd['report']['lodo'][c][k])
    for t in TASKS:
        for i, s in enumerate(SEEDS):
            cmp(f'F_minus_D_J1[{t}][{s}]', X['FD'][t][i], rd['report']['F_minus_D_J1'][t][i], tol(t))
        a, b = X['J4'][t], rd['J4'][t]
        cmp(f'J4[{t}].label', a['label'], b['label'])
        cmp(f'J4[{t}].n_ge', a['n_ge'], b['n_ge'])
        for i, s in enumerate(SEEDS):
            cmp(f'J4[{t}].v[{s}]', a['v'][i], b['v'][i], 1e-12)
    cmp('cell set', sorted(X['cell']), sorted(rd['cell']))
    jp = {p['id']: p for p in D['predictions']}
    cmp('prediction ids', sorted(P), sorted(jp))
    for k, (u, o) in P.items():
        cmp(f'{k}.overall', o, jp[k]['overall'])
        cmp(f'{k}.units', u, jp[k]['units'])
    cmp('decision.eval_sha', D['eval_sha'], TAG_SHA)
    cmp('decision.tag', D['tag'], TAG)


def m5(R, t, m, f):
    return sum(f(R[(t, m, s)]) for s in SEEDS) / 5


def nums(cell_text):
    return [float(x) for x in re.findall(r'-?\d+\.\d+', cell_text)]


def compare_summary(R, path):
    """the printed report tables at the printed precision (4 decimals)"""
    lines = open(path).read().split('\n')
    sec = None
    rows = {}
    for ln in lines:
        if ln.startswith('### '):
            sec = ln
        if ln.startswith('| ') and not ln.startswith('| ---') and sec:
            parts = [x.strip() for x in ln.strip('|').split('|')]
            rows[(sec.split(' (')[0], parts[0])] = parts[1:]
    q = 5e-5 + 1e-9
    for t in TASKS:
        for m in MODELS:
            c = f'{t}:{m}'
            prim = (lambda r, k: r['metrics'][k]['f1']) if t == 'mb' else (lambda r, k: r['metrics'][k]['acc'])
            mine = [
                m5(R, t, m, lambda r: prim(r, 'full')), m5(R, t, m, lambda r: prim(r, 'causal')),
                m5(R, t, m, lambda r: sum(prim(r, f'rand{i}') for i in range(3)) / 3),
                m5(R, t, m, lambda r: r['pred_flip']['causal'] / r['n']),
                m5(R, t, m, lambda r: sum(r['pred_flip'][f'rand{i}'] for i in range(3)) / 3 / r['n']),
                m5(R, t, m, lambda r: r['firing']['full']['attn']), m5(R, t, m, lambda r: r['firing']['causal']['attn']),
                m5(R, t, m, lambda r: sum(r['firing'][f'rand{i}']['attn'] for i in range(3)) / 3),
                m5(R, t, m, lambda r: r['future_score_share']), (NTOK[t] - 1) / (2 * NTOK[t]),
                m5(R, t, m, lambda r: r['diag_score_share']),
                m5(R, t, m, lambda r: r['future_current_share']['pooled']),
                m5(R, t, m, lambda r: r['future_current_share']['nonzero_row_mean']),
                m5(R, t, m, lambda r: r['future_current_share']['zero_row_fraction']),
            ]
            pr = [x for cc in rows[('### 5-seed means', c)] for x in nums(cc)]
            cmp(f'summary 5-seed means {c} count', len(mine), len(pr))
            for i, (a, b) in enumerate(zip(mine, pr)):
                cmp(f'summary 5-seed means {c} [{i}]', a, b, q)
            for msk in ('full', 'causal'):
                pr = rows[('### Suffix replacement', f'{c} {msk}')]
                for j, cut in enumerate(CUTS[t]):
                    def sv(r, x):
                        return r['suffix'][f'{cut}_{msk}'][x]
                    vals = [R[(t, m, s)]['suffix'][f'{cut}_{msk}']['z_rel'] for s in SEEDS]
                    zr = None if any(v is None for v in vals) else sum(vals) / 5
                    mine = [zr] + [m5(R, t, m, lambda r, x=x: sv(r, x)) for x in
                                   ('attn_flip', 'pred_flip', 'changed_sample_frac', 'changed_token_frac')]
                    txt = pr[j]
                    cmp(f'summary suffix {c} {msk} c={cut} label', txt.split(':')[0], f'c={cut}')
                    got = nums(txt.split(':', 1)[1])
                    if zr is None:
                        cmp(f'summary suffix {c} {msk} c={cut} undefined', 'undefined' in txt, True)
                        mine = mine[1:]
                    cmp(f'summary suffix {c} {msk} c={cut} count', len(mine), len(got))
                    for i, (a, b) in enumerate(zip(mine, got)):
                        cmp(f'summary suffix {c} {msk} c={cut} [{i}]', a, b, q)
            for kd in ('perm', 'swap'):
                pr = rows[('### Predecessor reorder at position d', f'{c} {kd}')]
                for j, d in enumerate(POS[t]):
                    def pv(r, *path):
                        x = r['perm'][f'{kd}{d}']
                        for p_ in path:
                            x = x[p_]
                        return x
                    mine = [m5(R, t, m, lambda r, x=x: pv(r, 'rq', x)) for x in ('mean', 'median', 'p10', 'p90', 'frac_ge_005')]
                    mine += [m5(R, t, m, lambda r: pv(r, 'rq_other', 'mean')), m5(R, t, m, lambda r: pv(r, 'q_norm', 'min')),
                             m5(R, t, m, lambda r: pv(r, 'z_rel', 'mean')), m5(R, t, m, lambda r: pv(r, 'pred_flip')),
                             m5(R, t, m, lambda r: pv(r, 'last_nonzero_pred_dist', 'before_mean')),
                             m5(R, t, m, lambda r: pv(r, 'last_nonzero_pred_dist', 'after_mean'))]
                    if kd == 'swap':
                        mine.append(m5(R, t, m, lambda r: pv(r, 'swap_identical_frac')))
                    txt = pr[j]
                    cmp(f'summary {kd} {c} d={d} label', txt.split(':')[0], f'd={d}')
                    got = nums(txt.split(':', 1)[1])
                    cmp(f'summary {kd} {c} d={d} count', len(mine), len(got))
                    for i, (a, b) in enumerate(zip(mine, got)):
                        cmp(f'summary {kd} {c} d={d} [{i}]', a, b, q)


def fmt(x):
    if isinstance(x, Fraction):
        return f'{float(x):+.3f} ({x})'
    return f'{x:+.3f}'


def report(R, X, P):
    say('')
    say('## Recomputed readings (d = 100 (A - B) %p; seeds 42 / 7 / 2026 / 123 / 1024)')
    for c in X['J1']:
        for j in ('J1', 'J2', 'J3'):
            a = X[j][c]
            say(f'{c} {j}: ' + ' / '.join(f'{float(x):+.3f}' for x in a['d']) + f'  mean {fmt(a["mean"])}  +{a["n_pos"]} / -{a["n_neg"]}  {a["label"]}')
        say(f'{c} cell: {X["cell"][c]}')
    for t in TASKS:
        say(f'{t} J4: ' + ' / '.join(f'{x:.4f}' for x in X['J4'][t]['v']) + f'  {X["J4"][t]["n_ge"]} / 5  {X["J4"][t]["label"]}')
        say(f'{t} F - D of J1: ' + ' / '.join(f'{float(x):+.3f}' for x in X['FD'][t]))
    for k, (u, o) in P.items():
        say(f'{k}: {o}  {json.dumps(u, sort_keys=True)}')
    say('')
    say('## Baseline table data (5-seed mean +- sample SD of the primary metric; MIT-BIH macro-F1, SHD accuracy)')
    for t in TASKS:
        for m in MODELS:
            def col(k):
                if t == 'mb':
                    v = [R[(t, m, s)]['metrics'][k]['f1'] for s in SEEDS]
                else:
                    v = [R[(t, m, s)]['metrics'][k]['correct'] / NTEST[t] for s in SEEDS]
                mu = sum(v) / 5
                sd = math.sqrt(sum((x - mu) ** 2 for x in v) / 4)
                return mu, sd
            parts = []
            for k in ('full', 'causal', 'rand0', 'rand1', 'rand2'):
                mu, sd = col(k)
                parts.append(f'{k} {100 * mu:.2f} +- {100 * sd:.2f}')
            sm = [R[(t, m, s)]['stored_metric']['f1' if t == 'mb' else 'acc'] for s in SEEDS]
            say(f'{t}:{m}  stored {100 * sum(sm) / 5:.2f}  ' + '  '.join(parts))
            if t == 'shd':
                mf = [R[(t, m, s)]['metrics']['full']['macro_f1'] for s in SEEDS]
                mc = [R[(t, m, s)]['metrics']['causal']['macro_f1'] for s in SEEDS]
                say(f'{t}:{m}  macro-F1 (report) full {100 * sum(mf) / 5:.2f}  causal {100 * sum(mc) / 5:.2f}')
            else:
                af = [R[(t, m, s)]['metrics']['full']['acc'] for s in SEEDS]
                ac = [R[(t, m, s)]['metrics']['causal']['acc'] for s in SEEDS]
                say(f'{t}:{m}  accuracy (report) full {100 * sum(af) / 5:.2f}  causal {100 * sum(ac) / 5:.2f}')


def main():
    global TAG_SHA
    TAG_SHA = subprocess.run(['git', '-C', CLS, 'rev-parse', '--verify', f'refs/tags/{TAG}^{{commit}}'], capture_output=True,
                             text=True, check=True).stdout.strip()
    head = subprocess.run(['git', '-C', CLS, 'rev-parse', '--verify', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
    say(f'# qa34 separate-script recompute (recompute_qa34.py; does not import or call summarize_qa34.py; same author as the judge, written after reading its output; the 5-seed branch lines and the cell-label body are identical to the judge code)')
    say(f'tag {TAG} = {TAG_SHA}; HEAD = {head}')
    check(head == TAG_SHA, 'HEAD = tag commit')
    R = load_rows()
    row_checks(R, TAG_SHA)
    stored_checks(R)
    pin_checks(R)
    say(f'row / stored / pin checks: {CHECKS["pass"]} pass, {CHECKS["fail"]} fail')
    X = recompute(R)
    P = predictions(R, X)
    D = strict_load(os.path.join(HERE, 'decision.json'))
    compare_decision(X, P, D)
    n_dec = dict(CMP)
    compare_summary(R, os.path.join(HERE, 'summary.md'))
    n_sum = {k: CMP[k] - n_dec[k] for k in CMP}
    say(f'decision.json comparisons (incl. key-set / array checks; prediction texts not compared): {n_dec["match"]} match, {n_dec["mismatch"]} mismatch')
    say(f'summary.md comparisons, three report tables at the printed precision (incl. position-label / count checks): {n_sum["match"]} match, {n_sum["mismatch"]} mismatch')
    report(R, X, P)
    with open(os.path.join(HERE, 'recompute_qa34_out.txt'), 'w') as f:
        f.write('\n'.join(OUT) + '\n')
    return 0 if CHECKS['fail'] == 0 and CMP['mismatch'] == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
