"""Independent recomputation of the qa18 comparisons from raw.txt (own parser and row selection, not the judge's code).
Usage: python -I recompute_qa18.py <results_root> <decision.json>"""
import sys, os, json, collections

ROOT, DEC = sys.argv[1], sys.argv[2]
SEEDS = ('42', '7', '2026')
CELLS = [(d, p) for d in ('ETTh2', 'ETTm2') for p in ('96', '720')]
POP, SF = 'rd_pop_lif_memd', 'spkall_lif'


def rows(suite):
    out = []
    for line in open(os.path.join(ROOT, suite, 'raw.txt')):
        line = line.strip()
        if not line:
            continue
        assert line.startswith('RESULT '), line[:40]
        kv = dict(t.split('=', 1) for t in line.split()[1:])
        out.append(kv)
    return out


def pick(rs, cond, ds, pl, seed, patch=None, stride=None, sync=None):
    m = [r for r in rs if r['cond'] == cond and r['ds'] == ds and r['pl'] == pl and r['seed'] == seed
         and r.get('patch') == patch and r.get('stride') == stride and r.get('sync') == sync
         and r['seq_len'] == '96' and r['drop'] == '0.1' and r['hwd'] == '10' and r['pe'] == '0']
    assert len(m) == 1, (cond, ds, pl, seed, patch, stride, sync, len(m))
    return m[0]


R = {s: rows(s) for s in ('flif-v1-ett-hdrop0.1h96', 'flif-v1-ett-hdrop0.1', 'flif-v1-ett-qa17p32', 'flif-v1-ett-hd01-wo96',
                          'flif-v1-ett-qa18pstr', 'flif-v1-ett-qa18sync')}


def arm(name):
    """dict (ds, pl, seed) -> row"""
    out = {}
    for ds, pl in CELLS:
        for sd in SEEDS:
            if name == 'F8':
                out[ds, pl, sd] = pick(R['flif-v1-ett-hdrop0.1h96' if pl == '96' else 'flif-v1-ett-hdrop0.1'], POP, ds, pl, sd)
            elif name == 'D8':
                out[ds, pl, sd] = pick(R['flif-v1-ett-qa17p32' if pl == '96' else 'flif-v1-ett-hd01-wo96'], SF, ds, pl, sd)
            elif name in ('F32s32', 'D32s32'):
                out[ds, pl, sd] = pick(R['flif-v1-ett-qa17p32'], POP if name[0] == 'F' else SF, ds, pl, sd, '32', '32')
            elif name in ('F8y', 'D8y'):
                out[ds, pl, sd] = pick(R['flif-v1-ett-qa18sync'], POP if name[0] == 'F' else SF, ds, pl, sd, sync='1')
            else:  # F32sS / D32sS
                s = name.split('s')[1]
                out[ds, pl, sd] = pick(R['flif-v1-ett-qa18pstr'], POP if name[0] == 'F' else SF, ds, pl, sd, '32', None if s == '16' else s)  # S16 = default token_step (patch / 2), no stride field
    return out


def cmp(A, B):
    a, b = arm(A), arm(B)
    keys = [(ds, pl, sd) for ds, pl in CELLS for sd in SEEDS]
    r = [float(a[k]['mse']) / float(b[k]['mse']) - 1 for k in keys]
    R_ = 100 * sum(r) / len(r)
    low = sum(1 for k in keys if float(a[k]['mse']) < float(b[k]['mse']))
    high = sum(1 for k in keys if float(a[k]['mse']) > float(b[k]['mse']))
    def cm(arm_, f):
        return sum(sum(float(arm_[(ds, pl, sd)][f]) for sd in SEEDS) / 3 for ds, pl in CELLS) / 4
    mm = cm(b, 'mse') - cm(a, 'mse'); ma = cm(b, 'mae') - cm(a, 'mae')
    en = cm(a, 'syn_energy_uJ') / cm(b, 'syn_energy_uJ')
    verdict = 'better' if (R_ <= -1 and low >= 8) else 'worse' if (R_ >= 1 and high >= 8) else 'no clear difference'
    bar = mm >= 0.001 and ma >= 0.001 and en <= 1.5
    le1 = sum(1 for x in r if x <= 0.01)
    eff = R_ <= 0.5 and le1 >= 8 and en <= 0.70
    vr = 100 * sum(float(a[k]['val_loss_best']) / float(b[k]['val_loss_best']) - 1 for k in keys) / len(keys)
    return dict(R=R_, low=low, verdict=verdict, mm=mm, ma=ma, en=en, bar=bar, eff=eff, vr=vr)


def spearman(x, y):
    def rk(v):
        o = sorted(range(len(v)), key=lambda i: v[i]); rr = [0] * len(v)
        for i, j in enumerate(o): rr[j] = i + 1
        return rr
    a, b = rk(x), rk(y); n = len(x)
    return 1 - 6 * sum((p - q) ** 2 for p, q in zip(a, b)) / (n * (n * n - 1))


comps = []
for s in ('16', '8', '4', '2', '1'):
    comps += [(f'T1 S{s}', f'F32s{s}', 'F8'), (f'T2 S{s}', f'F32s{s}', f'D32s{s}'), (f'T3 S{s}', f'D32s{s}', 'D8'),
              (f'F32/S{s} - F32/S32', f'F32s{s}', 'F32s32')]
comps += [('F32/S32 - F8', 'F32s32', 'F8'), ('F32/S32 - D32/S32', 'F32s32', 'D32s32'), ('F8 - D8', 'F8', 'D8'),
          ('SY S1 F8y - F8', 'F8y', 'F8'), ('SY S2 D8y - D8', 'D8y', 'D8'), ('SY S3 F8y - D8y', 'F8y', 'D8y')]
res = {}
print('| comparison | R % | A lower | verdict | margin MSE / MAE | energy | bar | efficiency | val ratio % |')
print('|---|---|---|---|---|---|---|---|---|')
for name, A, B in comps:
    c = cmp(A, B); res[name] = c
    print(f"| {name} | {c['R']:+.3f} | {c['low']} / 12 | {c['verdict']} | {c['mm']:+.4f} / {c['ma']:+.4f} | {c['en']:.3f}x | "
          f"{'pass' if c['bar'] else 'below'} | {'met' if c['eff'] else 'not met'} | {c['vr']:+.3f} |")
toks = [6, 10, 18, 34, 66]
RT1 = [res[f'T1 S{s}']['R'] for s in ('16', '8', '4', '2', '1')]
print('Spearman(tokens, R T1) %+.2f' % spearman(toks, RT1))
print('interaction R(S1) - R(S2) %+.4f %%p' % (res['SY S1 F8y - F8']['R'] - res['SY S2 D8y - D8']['R']))
rho = collections.defaultdict(list)
for k, r in arm('F8').items(): rho['F8'].append(float(r['rho_neo']))
for s in ('16', '8', '4', '2', '1'):
    for k, r in arm(f'F32s{s}').items(): rho[f'F32s{s}'].append(float(r['rho_neo']))
print('rho_neo 12-run mean:', {k: round(sum(v) / len(v), 4) for k, v in rho.items()})

# compare with the judge's decision json (search numerically for R values)
dec = json.load(open(DEC))
blob = json.dumps(dec)
miss = []
for name, c in res.items():
    tag = f"{c['R']:+.2f}"
    if tag not in open(os.path.join(os.path.dirname(DEC), 'flif-v1-qa18-summary.md')).read():
        miss.append((name, tag))
print('R values (2 dp) not found in the judge summary:', miss or 'none')
