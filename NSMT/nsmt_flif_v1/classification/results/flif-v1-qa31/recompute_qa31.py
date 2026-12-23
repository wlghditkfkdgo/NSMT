# qa31 / E33: my own recomputation of the registered comparisons from the raw RESULT lines (own parser, own row selection), written
# before the judges ran. Definitions follow the registration (log 2026-12-24 01:05 §5); I read the judges' rule / rounding functions
# while writing it (disclosed). usage: python recompute_qa31.py <run worktree NSMT/nsmt_flif_v1/classification> <out.json>
import glob, json, math, os, sys
from fractions import Fraction as Fr
from itertools import product

C, OUT = sys.argv[1], sys.argv[2]
SEEDS = ['42', '7', '2026', '123', '1024']


def rows(path):
    out = []
    for ln in open(path):
        if not ln.startswith('RESULT '):
            continue
        kv = {}
        for tok in ln.split()[1:]:
            if '=' in tok:
                k, v = tok.split('=', 1)
                if k in kv:
                    raise SystemExit(f'{path}: repeated field {k}')
                kv[k] = v
        out.append(kv)
    return out


def pick(path, cond, seeds, **want):
    got = {}
    for r in rows(path):
        if r.get('cond') == cond and r.get('seed') in seeds and all(r.get(k) == v for k, v in want.items()):
            if r['seed'] in got:
                raise SystemExit(f'{path}: two rows for {cond} seed {r["seed"]}')
            got[r['seed']] = r
    if sorted(got) != sorted(seeds):
        raise SystemExit(f'{path}: {cond} seeds {sorted(got)} (want {sorted(seeds)})')
    return got


R = os.path.join(C, 'results')
# ------------------------------------------------------------------ MIT-BIH
M = {}
F = pick(f'{R}/flif-v1-mitbih-rd/raw.txt', 'rd_pop_lif_memd', ['42', '7', '2026'], pe='0', val='0', sha='ebcf18399')
F.update(pick(f'{R}/flif-v1-mitbih-qa15t/raw.txt', 'rd_pop_lif_memd', ['123', '1024'], pe='0', val='0', sha='6de61f99b'))
M['F'] = F
M['L'] = pick(f'{R}/flif-v1-mitbih-qa16t/raw.txt', 'rd_pop_lif_memd_lf', SEEDS, pe='0', val='0', sha='f96bcf639')
M['Qs'] = pick(f'{R}/flif-v1-mitbih-qa29t/raw.txt', 'rd_pop_lif_spk', SEEDS, pe='0', val='0', sha='f3b081f37')
new = f'{R}/flif-v1-mitbih-qa31t/raw.txt'
assert len(rows(new)) == 15, len(rows(new))
for c in ('Q0', 'Q1', 'Q2'):
    M[c] = pick(new, f'rd_pop_lif_memd_{c.lower()}', SEEDS, pe='0', val='0', epochs='30', epochs_run='30', dataset='MITBIH')
    assert len({r['sha'] for r in M[c].values()}) == 1


def dec(s, n):
    i, f = s.split('.')
    assert len(f) == n and i.isdigit() and f.isdigit(), s
    return Fr(s)


def seedrule(d):
    m = sum(d, Fr(0)) / len(d)
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    v = 'better' if m >= Fr(1, 2) and pos >= 4 else 'worse' if m <= -Fr(1, 2) and neg >= 4 else 'no clear difference'
    return m, pos, neg, v


def bars(m, ex):
    return ('pass' if m >= Fr(1, 10) and ex <= Fr(3, 2) else 'below'), ('pass' if -m >= Fr(1, 10) and 1 / ex <= Fr(3, 2) else 'below')


def mit(a, b):
    fa = [dec(M[a][s]['f1'], 6) for s in SEEDS]; fb = [dec(M[b][s]['f1'], 6) for s in SEEDS]
    ea = [dec(M[a][s]['syn_energy_uJ'], 2) for s in SEEDS]; eb = [dec(M[b][s]['syn_energy_uJ'], 2) for s in SEEDS]
    d = [100 * (x - y) for x, y in zip(fa, fb)]

    def full(d, ea, eb):
        m, pos, neg, v = seedrule(d)
        ex = (sum(ea, Fr(0)) / 5) / (sum(eb, Fr(0)) / 5)
        ba, bb = bars(m, ex)
        return dict(m=m, pos=pos, neg=neg, v=v, ex=ex, ba=ba, bb=bb)
    r0 = full(d, ea, eb)
    step, he = Fr(1, 10 ** 4), Fr(1, 200)       # one gap moves by at most 2 x 0.5e-6 x 100 %p; energy half unit 0.005
    alts = [full([x + sf * step for x in d], [x + se * he for x in ea], [x - se * he for x in eb]) for sf, se in product((1, -1), (1, -1))]
    unstable = [k for k in ('v', 'ba', 'bb') if any(al[k] != r0[k] for al in alts)]
    reading = ('withheld' if unstable else 'shown' if r0['v'] == 'better' else 'reversed' if r0['v'] == 'worse' else
               'bar only' if r0['ba'] == 'pass' else 'reverse bar only' if r0['bb'] == 'pass' else 'not shown')
    return dict(d=[float(x) for x in d], mean=float(r0['m']), pos=r0['pos'], neg=r0['neg'], verdict=r0['v'], energy_x=float(r0['ex']),
                bar=r0['ba'], bar_rev=r0['bb'], unstable=unstable, reading=reading)


out = dict(mitbih={}, shd={})
for name, a, b in (('G1', 'Q1', 'Q0'), ('G2', 'Q1', 'Q2'), ('G3', 'Q1', 'F'), ('G4', 'Q0', 'F'),
                   ('Q2-F', 'Q2', 'F'), ('Q1-L', 'Q1', 'L'), ('Q2-Qs', 'Q2', 'Qs')):
    out['mitbih'][name] = mit(a, b)
out['mitbih_cells'] = {c: {s: dict(f1=M[c][s]['f1'], e=M[c][s]['syn_energy_uJ'], params=M[c][s].get('params')) for s in SEEDS} for c in M}

# ------------------------------------------------------------------ SHD
N = 2264
S = {c: pick(f'{R}/flif-v1-shd-qa30/raw.txt', c, SEEDS, pe='0', sha='72a795f44') for c in ('F', 'L', 'D')}
snew = f'{R}/flif-v1-shd-qa31/raw.txt'
assert len(rows(snew)) == 15, len(rows(snew))
for c in ('Q0', 'Q1', 'Q2'):
    S[c] = pick(snew, c, SEEDS, pe='0', epochs='50', epochs_run='50', dataset='SHD', n='2264')


def count(acc):
    k = round(float(acc) * N)
    assert abs(Fr(k, N) - Fr(acc)) <= Fr(1, 2 * 10 ** 6), acc
    return k


def shd(a, b, key='acc'):
    if key == 'acc':
        d = [Fr(100 * (count(S[a][s]['acc']) - count(S[b][s]['acc'])), N) for s in SEEDS]
    else:
        d = [100 * (Fr(S[a][s][key]) - Fr(S[b][s][key])) for s in SEEDS]
    m, pos, neg, v = seedrule(d)
    ea = [Fr(S[a][s]['syn_energy_uJ']) for s in SEEDS]; eb = [Fr(S[b][s]['syn_energy_uJ']) for s in SEEDS]
    he = Fr(1, 2 * 10 ** 6)

    def bb_(ea, eb):
        return bars(m, (sum(ea, Fr(0)) / 5) / (sum(eb, Fr(0)) / 5))
    ba, bb = bb_(ea, eb)
    alts = [bb_([x + se * he for x in ea], [x - se * he for x in eb]) for se in (1, -1)]
    unstable = any(al != (ba, bb) for al in alts)
    reading = ('shown' if v == 'better' else 'reversed' if v == 'worse' else 'bar withheld' if unstable else
               'bar only' if ba == 'pass' else 'reverse bar only' if bb == 'pass' else 'not shown')
    ex = (sum(ea, Fr(0)) / 5) / (sum(eb, Fr(0)) / 5)
    return dict(d=[float(x) for x in d], mean=float(m), pos=pos, neg=neg, verdict=v, energy_x=float(ex), bar=ba, bar_rev=bb,
                bar_unstable=unstable, reading=reading)


for name, a, b in (('G1', 'Q1', 'Q0'), ('G2', 'Q1', 'Q2'), ('G3', 'Q1', 'F'), ('G4', 'Q0', 'F'),
                   ('Q2-F', 'Q2', 'F'), ('Q1-L', 'Q1', 'L'), ('Q1-D', 'Q1', 'D')):
    out['shd'][name] = shd(a, b)
for name, a, b in (('G1', 'Q1', 'Q0'), ('G2', 'Q1', 'Q2'), ('G3', 'Q1', 'F'), ('G4', 'Q0', 'F')):
    out['shd'][name + ' macroF1'] = shd(a, b, 'macro_f1')
out['shd_cells'] = {c: {s: dict(acc=S[c][s]['acc'], count=count(S[c][s]['acc']), e=S[c][s]['syn_energy_uJ'],
                                best_epoch=S[c][s].get('best_epoch')) for s in SEEDS} for c in S}

# Q2 activity: diag.csv row of the tested epoch (best_epoch), column fr:data_block.0.ssa.q_lif.neuron
act = {}
for s in SEEDS:
    g = glob.glob(os.path.join(C, 'log', 'flif-v1-shd-qa31', 'SHD', '*', f'*+Q2_pe0+seed{s}+*', f'seed{s}_*', 'log', 'diag.csv'))
    assert len(g) == 1, (s, g)
    import csv
    rr = list(csv.DictReader(open(g[0])))
    be = int(S['Q2'][s]['best_epoch'])
    row = [r for r in rr if int(r['epoch']) == be]
    assert len(row) == 1
    act[s] = float(row[0]['fr:data_block.0.ssa.q_lif.neuron'])
out['shd_q2_activity'] = dict(per_seed=act, result='pass' if all(v >= 0.001 for v in act.values()) else 'low activity')

# ------------------------------------------------------------------ joint direction label (G1 accuracy verdicts)
g1m = out['mitbih']['G1']
mt = 'withheld' if g1m['unstable'] else {'better': 'shown', 'worse': 'reversed'}.get(g1m['verdict'], 'not shown')
st = {'better': 'shown', 'worse': 'reversed'}.get(out['shd']['G1']['verdict'], 'not shown')
out['joint'] = dict(mitbih=mt, shd=st, label='withheld' if mt == 'withheld' else 'not supported' if 'reversed' in (mt, st) else
                    'supported' if 'shown' in (mt, st) else 'not shown')
# Codex BO P2-3 (fixed after the results audit): report-only comparisons carry no verdict, bar, reading or rounding flag
REPORT_ONLY = dict(mitbih=('Q2-F', 'Q1-L', 'Q2-Qs'), shd=('Q2-F', 'Q1-L', 'Q1-D', 'G1 macroF1', 'G2 macroF1', 'G3 macroF1', 'G4 macroF1'))
for t, names in REPORT_ONLY.items():
    for k in names:
        for f in ('verdict', 'bar', 'bar_rev', 'reading', 'unstable', 'bar_unstable'):
            out[t][k].pop(f, None)
        out[t][k]['report_only'] = True
json.dump(out, open(OUT, 'w'), indent=1, allow_nan=False)
for t in ('mitbih', 'shd'):
    for k, v in out[t].items():
        if v.get('report_only'):
            print(f"{t:6s} {k:12s} mean {v['mean']:+.3f} pos {v['pos']} neg {v['neg']} ex {v['energy_x']:.3f} (report only)")
        else:
            print(f"{t:6s} {k:12s} mean {v['mean']:+.3f} pos {v['pos']} neg {v['neg']} {v['verdict']:20s} ex {v['energy_x']:.3f} "
                  f"barA {v['bar']} barB {v['bar_rev']} -> {v['reading']}")
print('Q2 activity', out['shd_q2_activity'])
print('joint', out['joint'])
