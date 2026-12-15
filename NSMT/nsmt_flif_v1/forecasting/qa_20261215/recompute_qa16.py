# qa16: independent recomputation of the judge tables from the raw rows, with its own parser and its own row selection (the stored
# parts from the independent table written for test_summarize_qa16.py, not from the judge), then a value-by-value comparison with
# forecasting/results/flif-v1-qa16/flif-v1-qa16-decision.json.
# usage (from NSMT/): python nsmt_flif_v1/forecasting/qa_20261215/recompute_qa16.py > nsmt_flif_v1/forecasting/qa_20261215/recompute_qa16.txt
import os, json
HERE = os.path.dirname(os.path.abspath(__file__))
CLS = os.path.join(HERE, '..', '..', 'classification', 'results')
DEC = os.path.join(HERE, '..', 'results', 'flif-v1-qa16', 'flif-v1-qa16-decision.json')
S5 = ('42', '7', '2026', '123', '1024')
S3, N2 = S5[:3], S5[3:]
P = 'rd_pop_lif_memd'
EXTRA = ('patch', 'stride', 'lpad', 'hwd', 'hdrop', 'taulr', 'bs', 'wu', 'auxs', 'pt', 'kdw', 'asm')
# stored parts: (key, suite, cond, pe, sha, seeds) -- same content as STORED_T in test_summarize_qa16.py, typed again here
STORED = [('F0', 'flif-v1-mitbih-rd', P, '0', 'ebcf18399', S3), ('F0', 'flif-v1-mitbih-qa15t', P, '0', '6de61f99b', N2),
          ('M0', 'flif-v1-mitbih-ctl', P + '_nml', '0', 'c75bce3a9', S3), ('M0', 'flif-v1-mitbih-qa15t', P + '_nml', '0', '6de61f99b', N2),
          ('U0', 'flif-v1-mitbih-nqu', P + '_nqu', '0', '486de068d', S3), ('U0', 'flif-v1-mitbih-qa15t', P + '_nqu', '0', '6de61f99b', N2),
          ('D0', 'flif-v1-mitbih-r1', 'spkall_lif', '0', '546d16ba5', S3), ('D0', 'flif-v1-mitbih-qa15t', 'spkall_lif', '0', '6de61f99b', N2),
          ('F1', 'flif-v1-mitbih-pe1', P, '1', '6ea4f79c1', S3), ('F1', 'flif-v1-mitbih-qa15tb', P, '1', '6de61f99b', N2),
          ('M1', 'flif-v1-mitbih-pe1', P + '_nml', '1', '6ea4f79c1', S3), ('M1', 'flif-v1-mitbih-qa15tb', P + '_nml', '1', '6de61f99b', N2),
          ('U1', 'flif-v1-mitbih-pe1', P + '_nqu', '1', '6ea4f79c1', S3), ('U1', 'flif-v1-mitbih-qa15tb', P + '_nqu', '1', '6de61f99b', N2),
          ('D1', 'flif-v1-mitbih-pe1sf', 'spkall_lif', '1', '6ea4f79c1', S3), ('D1', 'flif-v1-mitbih-qa15tb', 'spkall_lif', '1', '6de61f99b', N2)]
NEWC = {'L': P + '_lf', 'LM': P + '_lfnml', 'P': P + '_npos'}


def rows(suite):
    out = []
    for ln in open(os.path.join(CLS, suite, 'raw.txt')):
        if ln.startswith('RESULT '):
            out.append(dict(t.split('=', 1) for t in ln.split()[1:]))
    return out


def plain(d, cond, pe):
    return (d['cond'] == cond and d['pe'] == pe and d['val'] == '0' and d['dataset'] == 'MITBIH' and d['lr'] == '0.01'
            and d['epochs'] == '30' and d['epochs_run'] == '30' and not any(k in d for k in EXTRA))


X = {}


def put(key, d):
    X.setdefault(key, {})
    assert d['seed'] not in X[key], (key, d['seed'])
    X[key][d['seed']] = (100 * float(d['f1']), float(d['syn_energy_uJ']))


for key, suite, cond, pe, sha, seeds in STORED:
    for s in seeds:
        m = [d for d in rows(suite) if plain(d, cond, pe) and d['seed'] == s and d['sha'] == sha]
        assert len(m) == 1, (key, suite, s, len(m))
        put(key, m[0])
for suite, pe in (('flif-v1-mitbih-qa16t', '0'), ('flif-v1-mitbih-qa16tb', '1')):
    rr = rows(suite)
    assert len(rr) == 15, (suite, len(rr))
    for d in rr:
        assert d['sha'] == 'f96bcf639' and d['seed'] in S5, d
        k = [k for k, c in NEWC.items() if plain(d, c, pe)]
        assert len(k) == 1, d
        put(k[0] + pe, d)
assert all(sorted(v) == sorted(S5) for v in X.values()) and len(X) == 14, {k: sorted(v) for k, v in X.items()}
print('conditions', len(X), 'rows', sum(len(v) for v in X.values()))


def f1(k):
    return [X[k][s][0] for s in S5]


def en(k):
    return sum(X[k][s][1] for s in S5) / 5


def rule(d):
    m = sum(d) / 5
    pos, neg = sum(v > 0 for v in d), sum(v < 0 for v in d)
    return m, pos, neg, ('better' if m >= 0.5 and pos >= 4 else 'worse' if m <= -0.5 and neg >= 4 else 'no clear difference')


def comp(a, b):
    d = [x - y for x, y in zip(f1(a), f1(b))]
    m, pos, neg, v = rule(d)
    ex = en(a) / en(b)
    bar = 'pass' if (m >= 0.1 and ex <= 1.5) else 'below'
    # same definition as the registered judge (Codex V P3): better -> shown whatever the bar
    rd = 'shown' if v == 'better' else 'reversed' if v == 'worse' else 'bar only' if bar == 'pass' else 'not shown'
    return dict(d=d, mean_d=m, pos=pos, neg=neg, verdict=v, energy_x=ex, bar=bar, reading=rd)


def inter(d1, d2):
    d = [x - y for x, y in zip(d1, d2)]
    m, pos, neg, v = rule(d)
    return dict(d=d, mean=m, positive=pos, negative=neg, verdict=v.replace('better', 'interaction').replace('worse', 'interaction')
                .replace('no clear difference', 'no clear interaction'))


R = {}
for pe in '01':
    g = lambda a, b: comp(a + pe, b + pe)
    R[('G1', pe)] = g('F', 'L')
    R[('G2', pe, 'direct')] = g('F', 'M')
    R[('G2', pe, 'late')] = g('L', 'LM')
    R[('G4', pe, 'L_U')] = g('L', 'U')
    R[('G4', pe, 'LM_U')] = g('LM', 'U')
    R[('G4', pe, 'F_U')] = g('F', 'U')
    R[('G5', pe)] = g('M', 'LM')
    R[('P1', pe)] = g('F', 'P')
    R[('P2', pe)] = g('P', 'M')
    R[('REF', pe, 'F_D')] = g('F', 'D')
    R[('REF', pe, 'L_D')] = g('L', 'D')
    R[('REF', pe, 'P_D')] = g('P', 'D')
    R[('G3', pe)] = inter(R[('G2', pe, 'direct')]['d'], R[('G2', pe, 'late')]['d'])
for m in ('F', 'L', 'LM', 'P', 'M', 'U'):
    R[('bias', m)] = comp(m + '1', m + '0')
for k in ('G1', 'P1'):
    R[('bias_inter', k)] = inter(R[(k, '1')]['d'], R[(k, '0')]['d'])

print('\n== cells (test macro-F1 %, seeds 42 / 7 / 2026 / 123 / 1024; mean energy uJ)')
for k in ('F0', 'L0', 'LM0', 'M0', 'P0', 'U0', 'D0', 'F1', 'L1', 'LM1', 'M1', 'P1', 'U1', 'D1'):
    print(f'{k:4s} ' + ' / '.join(f'{v:.2f}' for v in f1(k)) + f' | mean {sum(f1(k)) / 5:.6f} | energy {en(k):.4f}')
print('\n== comparisons (%p per seed | mean | +n -n | verdict | energy | bar | reading)')
for key, r in R.items():
    if 'reading' in r:
        print(f'{" ".join(key):22s} ' + ' / '.join(f'{v:+.4f}' for v in r['d']) + f' | {r["mean_d"]:+.5f} | +{r["pos"]} -{r["neg"]} | '
              f'{r["verdict"]} | {r["energy_x"]:.4f}x | {r["bar"]} | {r["reading"]}')
    else:
        print(f'{" ".join(key):22s} ' + ' / '.join(f'{v:+.4f}' for v in r['d']) + f' | {r["mean"]:+.5f} | +{r["positive"]} -{r["negative"]} | {r["verdict"]}')

# value-by-value comparison with the judge's decision json
J = json.load(open(DEC))
def jget(key):
    if key[0] in ('G1', 'G5', 'P1', 'P2'):
        return J[key[0]][key[1]]
    if key[0] == 'G3':
        return J['G3'][key[1]]
    if key[0] == 'G2':
        return J['G2'][key[1]][key[2]]
    if key[0] in ('G4', 'REF'):
        return J[key[0]][key[1]][key[2]]
    return J[key[0]][key[1]]
n = bad = 0
for key, r in R.items():
    j = jget(key)
    for f, v in r.items():
        if f == 'reading':
            continue
        n += 1
        w = j[f]
        same = (all(abs(a - b) < 1e-9 for a, b in zip(v, w)) and len(v) == len(w)) if isinstance(v, list) else \
            (abs(v - w) < 1e-9 if isinstance(v, float) else v == w)
        if not same:
            bad += 1
            print('MISMATCH', key, f, v, w)
rd = {}
for pe in '01':
    for k, v in J['readings'][pe].items():
        rd[(pe, k)] = v
print(f'\ncompared {n} values with the judge decision json: {n - bad} equal, {bad} different')
MAP = {'G1': ('G1',), 'F_M': ('G2', 'direct'), 'L_LM': ('G2', 'late'), 'L_U': ('G4', 'L_U'), 'LM_U': ('G4', 'LM_U'), 'F_U': ('G4', 'F_U'),
       'M_LM': ('G5',), 'F_P': ('P1',), 'P_M': ('P2',)}
nr = br = 0
for pe in '01':
    for k, v in J['readings'][pe].items():
        t = MAP[k]
        mine = R[(t[0], pe) + t[1:]]['reading']
        nr += 1
        if mine != v:
            br += 1
            print('READING MISMATCH', pe, k, mine, v)
print(f'compared {nr} readings with the judge: {nr - br} equal, {br} different')
print('judge readings:', json.dumps(J['readings'], ensure_ascii=False))
print('rounding flags:', J['rounding_flags'])
