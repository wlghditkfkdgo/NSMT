# qa15: independent recomputation of the judge tables from the raw rows (own parser for the new rows; the stored rows through the
# judge's hash-fixed selection). usage: python forecasting/qa_20261215/recompute_qa15.py > forecasting/qa_20261215/recompute_qa15.txt
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import summarize_qa15 as J
cls = os.path.join(HERE, '..', '..', 'classification', 'results')
S3, N2 = ('42', '7', '2026'), ('123', '1024')
S5 = S3 + N2
def rows(suite):
    out = []
    for ln in open(os.path.join(cls, suite, 'raw.txt')):
        if not ln.startswith('RESULT '):
            continue
        d = dict(t.split('=', 1) for t in ln.split()[1:])
        out.append(d)
    return out
MOD = dict(F='rd_pop_lif_memd', M='rd_pop_lif_memd_nml', S='rd_pop_lif_memd_nshuf', U='rd_pop_lif_memd_nqu', R='rd_pop_lif_memd_ntrep', D='spkall_lif')
CELL = dict(c8=('8', '8', None), c16=('16', '8', '8'), c32=('32', '8', '24'))
X = {}   # key -> {seed: (f1 %, val_f1 %, energy)}
def put(key, d):
    X.setdefault(key, {})
    assert d['seed'] not in X[key], (key, d['seed'])
    X[key][d['seed']] = (100 * float(d['f1']), 100 * float(d['val_f1']) if 'val_f1' in d else None, float(d['syn_energy_uJ']))
# new rows
for suite, pe in (('flif-v1-mitbih-qa15v', '0'), ('flif-v1-mitbih-qa15vb', '1')):
    for d in rows(suite):
        assert d['pe'] == pe and d['val'] == '1' and d['sha'] == '6de61f99b', d
        m = [k for k, v in MOD.items() if v == d['cond']][0]
        c = [k for k, v in CELL.items() if (d.get('patch'), d.get('stride'), d.get('lpad')) == v][0]
        put(f'{c}{m}{pe}', d)
for suite, pe in (('flif-v1-mitbih-qa15t', '0'), ('flif-v1-mitbih-qa15tb', '1')):
    for d in rows(suite):
        assert d['pe'] == pe and d['val'] == '0' and d['sha'] == '6de61f99b' and 'patch' not in d, d
        m = [k for k, v in MOD.items() if v == d['cond']][0]
        put(f'{m}{pe}', d)
for k in J.STORED:
    for s, d in J.load_stored(cls, k).items():
        put(k, d)
n = sum(len(v) for v in X.values())
print('conditions', len(X), 'rows', n)
def arr(key, seeds, col):
    return [X[key][s][col] for s in seeds]
def en(key, seeds):
    return sum(arr(key, seeds, 2)) / len(seeds)
def gap(name, a, b, seeds, col):
    d = [x - y for x, y in zip(arr(a, seeds, col), arr(b, seeds, col))]
    m = sum(d) / len(d)
    pos, neg = sum(v > 0 for v in d), sum(v < 0 for v in d)
    need = 2 if len(d) == 3 else 4
    verdict = 'better' if (m >= 0.5 and pos >= need) else 'worse' if (m <= -0.5 and neg >= need) else 'ncd'
    print(f'{name:58s} ' + ' / '.join(f'{v:+.3f}' for v in d) + f' | mean {m:+.4f} | +{pos} -{neg} | {verdict} | energy {en(a, seeds) / en(b, seeds):.4f}x')
    return d
def mean(key, seeds, col):
    v = arr(key, seeds, col); return sum(v) / len(v)
print('\n== Part B: 11 tokens, test macro-F1, 5 seeds (42 / 7 / 2026 / 123 / 1024)')
for k in ('F0', 'M0', 'S0', 'U0', 'R0', 'D0', 'F1', 'M1', 'S1', 'U1', 'R1', 'D1'):
    print(f'{k}: ' + ' / '.join(f'{v:.3f}' for v in arr(k, S5, 0)) + f' | mean5 {mean(k, S5, 0):.4f} | mean3 {mean(k, S3, 0):.4f} | energy5 {en(k, S5):.4f}')
G = {}
for pe in '01':
    for nm, c in (('order-shuffled', 'S'), ('memoryless', 'M'), ('per-token repeat', 'R'), ('Neocortex removed', 'U'), ('Spikformer(DE)', 'D')):
        G[c + pe] = gap(f'bias {"on" if pe == "1" else "off"}: model - {nm}', 'F' + pe, c + pe, S5, 0)
for nm, c in (('model', 'F'), ('order-shuffled', 'S'), ('memoryless', 'M'), ('per-token repeat', 'R'), ('Neocortex removed', 'U'), ('Spikformer(DE)', 'D')):
    gap(f'bias effect: {nm}', c + '1', c + '0', S5, 0)
for c in 'SMRUD':
    d = [x - y for x, y in zip(G[c + '1'], G[c + '0'])]
    print(f'interaction gap(on) - gap(off) {c}: ' + ' / '.join(f'{v:+.3f}' for v in d) + f' | mean {sum(d)/5:+.4f} | +{sum(v > 0 for v in d)} -{sum(v < 0 for v in d)}')
gap('model no bias - Spikformer(DE) with bias', 'F0', 'D1', S5, 0)
gap('memoryless with bias - model no bias', 'M1', 'F0', S5, 0)
gap('Neocortex removed with bias - model no bias', 'U1', 'F0', S5, 0)
gap('order-shuffled with bias - model no bias', 'S1', 'F0', S5, 0)
gap('per-token repeat with bias - model no bias', 'R1', 'F0', S5, 0)
gap('model with bias - Spikformer(DE) with bias', 'F1', 'D1', S5, 0)
print('\n== Part A: validation macro-F1, 3 seeds (42 / 7 / 2026)')
for k in ('b11', 'n11', 'u11', 'p8', 'lp', 'lpn', 'lpu', 'c16F0') + tuple(f'{c}{m}{pe}' for c in ('c8', 'c32') for pe in '01' for m in 'FMUSD'):
    print(f'{k}: val ' + ' / '.join(f'{v:.3f}' for v in arr(k, S3, 1)) + f' | mean {mean(k, S3, 1):.4f} | test-file mean {mean(k, S3, 0):.4f} | energy {en(k, S3):.4f}')
for nm, a, b in (('c8 - b11', 'c8F0', 'b11'), ('c16 - b11', 'c16F0', 'b11'), ('c32 - b11', 'c32F0', 'b11'), ('c32 - c8', 'c32F0', 'c8F0'), ('c16 - c8', 'c16F0', 'c8F0'),
                 ('c32 - c16', 'c32F0', 'c16F0'), ('lp - p8', 'lp', 'p8'), ('p8 - c8', 'p8', 'c8F0'), ('lp - c32', 'lp', 'c32F0'), ('b11 - c32', 'b11', 'c32F0'),
                 ('c8+bias - b11', 'c8F1', 'b11'), ('c32+bias - b11', 'c32F1', 'b11')):
    gap(nm, a, b, S3, 1)
for c in ('c8', 'c32'):
    for pe in '01':
        for nm, m in (('memoryless', 'M'), ('Neocortex removed', 'U'), ('order-shuffled', 'S'), ('Spikformer(DE) same bias', 'D')):
            gap(f'{c} bias {"on" if pe == "1" else "off"}: model - {nm}', f'{c}F{pe}', f'{c}{m}{pe}', S3, 1)
    gap(f'{c}: model no bias - Spikformer(DE) with bias', f'{c}F0', f'{c}D1', S3, 1)
    for nm, m in (('model', 'F'), ('memoryless', 'M'), ('Neocortex removed', 'U'), ('order-shuffled', 'S'), ('Spikformer(DE)', 'D')):
        gap(f'{c} bias effect: {nm}', f'{c}{m}1', f'{c}{m}0', S3, 1)
    gap(f'{c}: memoryless with bias - model no bias', f'{c}M1', f'{c}F0', S3, 1)
    gap(f'{c}: Neocortex removed with bias - model no bias', f'{c}U1', f'{c}F0', S3, 1)
print('\n== Part A, same comparisons on the test file (report only)')
for c in ('c8', 'c32'):
    for pe in '01':
        for nm, m in (('memoryless', 'M'), ('Neocortex removed', 'U'), ('order-shuffled', 'S'), ('Spikformer(DE) same bias', 'D')):
            gap(f'{c} bias {"on" if pe == "1" else "off"}: model - {nm} [test file]', f'{c}F{pe}', f'{c}{m}{pe}', S3, 0)
    for nm, m in (('model', 'F'), ('memoryless', 'M'), ('Neocortex removed', 'U'), ('order-shuffled', 'S'), ('Spikformer(DE)', 'D')):
        gap(f'{c} bias effect: {nm} [test file]', f'{c}{m}1', f'{c}{m}0', S3, 0)
