"""MODI 2026-12-17 (qa20 / E22): my independent recomputation of the registered verdicts and the reported views from the raw RESULT
rows (own parser, own pairing, exact fractions; the judge's code is not used for any number). The (a) rows are fetched with
summarize_qa18.load_stored (content-hashed at the qa18 registration) and the qa18sync raw file (sha256 fixed in the qa20 entry) only
as inputs. At the end every number is compared with the judge's decision.json.
usage: python -I -B recompute_qa20.py <forecasting dir of the run worktree>"""
import hashlib
import importlib.util
import json
import math
import os
import statistics
import sys
from fractions import Fraction as Fr

F = sys.argv[1]
SEEDS = ['42', '7', '2026', '123', '1024']
CELLS = [(ds, pl) for ds in ('ETTh2', 'ETTm2') for pl in ('96', '720')]
NAMES = {('rd_pop_lif_memd', False): 'F8', ('rd_pop_lif_memd', True): 'F8y', ('spkall_lif', False): 'D8', ('spkall_lif', True): 'D8y'}
EP = {'ETTh2': 100, 'ETTm2': 50}
MEAN0 = {('ETTh2', '96'): ('0.352984', '0.387216'), ('ETTh2', '720'): ('0.450991', '0.460395'), ('ETTm2', '96'): ('0.229412', '0.307089'),
         ('ETTm2', '720'): ('0.433103', '0.418852')}
H = Fr(1, 2_000_000) * (1 + Fr(1, 1_000_000))


def rows(path):
    out = []
    for ln in open(path):
        if ln.startswith('RESULT '):
            d = {}
            for t in ln.split()[1:]:
                k, v = t.split('=', 1)
                assert k not in d, (k, ln[:80])
                d[k] = v
            out.append(d)
        elif ln.strip():
            raise SystemExit(f'non-RESULT line {ln[:60]!r}')
    return out


R = {}
for d in rows(os.path.join(F, 'results', 'flif-v1-ett-qa20orig', 'raw.txt')):
    k = (NAMES[(d['cond'], d.get('sync') == '1')], d['ds'], d['pl'], d['seed'])
    assert k not in R, k
    R[k] = d
assert len(R) == 80 and all((n, ds, pl, s) in R for n in ('F8', 'F8y', 'D8', 'D8y') for ds, pl in CELLS for s in SEEDS)


def verdict(ma, mb, aa, ab, ea, eb):
    n = len(ma)
    Rr = sum(a / b - 1 for a, b in zip(ma, mb)) / n
    lo = sum(a < b for a, b in zip(ma, mb))
    hi = sum(a > b for a, b in zip(ma, mb))
    k = math.ceil(Fr(2 * n, 3))
    v = 'better' if Rr <= Fr(-1, 100) and lo >= k else ('worse' if Rr >= Fr(1, 100) and hi >= k else 'no clear difference')
    dm = (sum(mb) - sum(ma)) / n
    da = (sum(ab) - sum(aa)) / n
    acc = dm >= Fr(1, 1000) and da >= Fr(1, 1000)
    if ea is None:
        bar, er = 'N/A', None
    else:
        er = sum(ea) / sum(eb)
        bar = 'pass' if acc and er <= Fr(3, 2) else ('energy over' if acc else 'below')
    return v, bar, Rr, lo, hi, dm, da, er


def judge_like(A, B, mk, ak, ek):
    g = lambda X, f: [Fr(x[f]) for x in X]  # noqa: E731
    ma, mb, aa, ab = g(A, mk), g(B, mk), g(A, ak), g(B, ak)
    ea, eb = (g(A, ek), g(B, ek)) if ek else (None, None)
    v, bar, Rr, lo, hi, dm, da, er = verdict(ma, mb, aa, ab, ea, eb)
    vv, bb = v, bar
    for sm in (1, -1):
        for se in (1, -1):
            c = verdict([x + sm * H for x in ma], [x - sm * H for x in mb], [x + sm * H for x in aa], [x - sm * H for x in ab],
                        None if ea is None else [x + se * H for x in ea], None if eb is None else [x - se * H for x in eb])
            if c[0] != v:
                vv = f'withheld (rounding; nominal {v})'
            if c[1] != bar:
                bb = f'withheld (rounding; nominal {bar})'
    return dict(verdict=vv, bar=bb, R_pct=float(100 * Rr), n_lower=lo, n_higher=hi, mse_margin=float(dm), mae_margin=float(da),
                energy_ratio=None if er is None else float(er))


def collapsed(d, mk, ak):
    m0, a0 = (Fr(x) for x in MEAN0[(d['ds'], d['pl'])])
    out = []
    for v, ref in ((Fr(d[mk]), m0), (Fr(d[ak]), a0)):
        exact = abs(v / ref - 1) <= Fr(1, 1000)
        near = (v - H <= ref <= v + H) or min(abs(v - H - ref), abs(v + H - ref)) / ref <= Fr(1, 1000)
        out.append((exact, near))
    if out[0][0] and out[1][0]:
        return 'collapsed'
    if out[0][1] and out[1][1]:
        return 'possibly collapsed'
    return None


def comp(a, b, seeds, mk='last_mse', ak='last_mae', ek='last_syn_energy_uJ'):
    A = [R[(a, ds, pl, s)] for ds, pl in CELLS for s in seeds]
    B = [R[(b, ds, pl, s)] for ds, pl in CELLS for s in seeds]
    x = judge_like(A, B, mk, ak, ek)
    bad = [w for X in A + B for w in [collapsed(X, mk, ak)] if w]
    if bad:
        x['verdict'] = 'withheld: recipe failure'
        x['bar'] = 'withheld: recipe failure'
    return x


out = {'registered': {}, 'report': {}}
for s, (a, b) in {'S1': ('F8y', 'F8'), 'S2': ('D8y', 'D8'), 'S4': ('F8', 'D8'), 'S5': ('F8y', 'D8y')}.items():
    x = comp(a, b, SEEDS)
    x['cells'] = {f'{ds} H{pl}': {'mean_r_pct': float(sum(100 * (Fr(R[(a, ds, pl, q)]['last_mse']) / Fr(R[(b, ds, pl, q)]['last_mse']) - 1)
                                                         for q in SEEDS) / 5),
                                  'n_lower': sum(Fr(R[(a, ds, pl, q)]['last_mse']) < Fr(R[(b, ds, pl, q)]['last_mse']) for q in SEEDS)}
                  for ds, pl in CELLS}
    (out['registered'] if s != 'S5' else out['report'])[s] = x
    out['report'][f'{s}_3seed_qa18rule'] = comp(a, b, SEEDS[:3])
    out['report'][f'{s}_newseeds_123_1024'] = comp(a, b, SEEDS[3:])
    out['report'][f'{s}_bestweights'] = comp(a, b, SEEDS, 'mse', 'mae', 'syn_energy_uJ')
out['report']['S3_interaction_pp'] = out['registered']['S1']['R_pct'] - out['registered']['S2']['R_pct']
ep = {}
for n in ('F8', 'F8y', 'D8', 'D8y'):
    for ds, pl in CELLS:
        b_, e_ = [], []
        for s in SEEDS:
            t = R[(n, ds, pl, s)]['best_epoch_val_epochs'].split(':')
            b_.append(int(t[0]))
            e_.append(int(t[2]))
        ep[f'{n} {ds} H{pl}'] = {'best_epoch': b_, 'epochs_run': e_}
out['report']['epochs'] = ep
med = {ds: statistics.median([int(R[(n, ds, pl, s)]['best_epoch_val_epochs'].split(':')[2]) for n in ('F8', 'F8y', 'D8', 'D8y')
                              for pl in ('96', '720') for s in SEEDS]) for ds in ('ETTh2', 'ETTm2')}
cap = sum(int(R[k]['best_epoch_val_epochs'].split(':')[2]) == EP[k[1]] for k in R)

# (a) rows
spec = importlib.util.spec_from_file_location('q18', os.path.join(F, 'summarize_qa18.py'))
Q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(Q)
A = {}
for n in ('F8', 'D8'):
    for ds, pl in CELLS:
        r = Q.load_stored(f'{n}:{ds}:{pl}')
        for s in SEEDS[:3]:
            A[(n, ds, pl, s)] = r[s]
p = os.path.join(F, 'results', 'flif-v1-ett-qa18sync', 'raw.txt')
assert hashlib.sha256(open(p, 'rb').read()).hexdigest().startswith('9befd69f')
for d in rows(p):
    A[(NAMES[(d['cond'], True)], d['ds'], d['pl'], d['seed'])] = d
assert len(A) == 48
prot = {}
for n in ('F8', 'F8y', 'D8', 'D8y'):
    for lab, mb_, ma_ in (('(b) last vs (a) best', 'mse', 'last_mse'), ('(b) last vs (a) last', 'last_mse', 'last_mse'),
                          ('(b) best vs (a) best', 'mse', 'mse')):
        rr = [Fr(R[(n, ds, pl, s)][ma_]) / Fr(A[(n, ds, pl, s)][mb_]) - 1 for ds, pl in CELLS for s in SEEDS[:3]]
        prot[f'{n}: {lab}'] = (float(100 * sum(rr) / 12), sum(x < 0 for x in rr))
for s, (a, b) in {'S1': ('F8y', 'F8'), 'S2': ('D8y', 'D8'), 'S4': ('F8', 'D8'), 'S5': ('F8y', 'D8y')}.items():
    AA = [A[(a, ds, pl, q)] for ds, pl in CELLS for q in SEEDS[:3]]
    BB = [A[(b, ds, pl, q)] for ds, pl in CELLS for q in SEEDS[:3]]
    prot[f'{s} (a) best'] = judge_like(AA, BB, 'mse', 'mae', 'syn_energy_uJ')
    prot[f'{s} (a) last'] = judge_like(AA, BB, 'last_mse', 'last_mae', None)

# ---- print
for s, x in list(out['registered'].items()) + [('S5', out['report']['S5'])]:
    print(f"{s}: {x['verdict']}; bar {x['bar']} | R {x['R_pct']:+.4f} %, lower {x['n_lower']} / 20, higher {x['n_higher']}, "
          f"MSE margin {x['mse_margin']:+.6f}, MAE margin {x['mae_margin']:+.6f}, energy {x['energy_ratio']:.4f}")
    print('   cells: ' + '; '.join(f"{c} {v['mean_r_pct']:+.3f} % ({v['n_lower']}/5)" for c, v in x['cells'].items()))
for k in ('3seed_qa18rule', 'newseeds_123_1024', 'bestweights'):
    for s in ('S1', 'S2', 'S4', 'S5'):
        x = out['report'][f'{s}_{k}']
        print(f"{s}_{k}: {x['verdict']}; bar {x['bar']} | R {x['R_pct']:+.4f} %, lower {x['n_lower']}, MSE {x['mse_margin']:+.6f}, "
              f"MAE {x['mae_margin']:+.6f}, energy {x['energy_ratio']:.4f}")
print(f"S3 {out['report']['S3_interaction_pp']:+.4f} pp; epochs-run medians {med}; runs at the epoch cap {cap}")
for k, v in prot.items():
    if isinstance(v, tuple):
        print(f'{k}: R {v[0]:+.4f} %, lower {v[1]} / 12')
    else:
        print(f"{k}: {v['verdict']}; bar {v['bar']} | R {v['R_pct']:+.4f} %, lower {v['n_lower']} / 12")

# ---- compare with the judge
J = json.load(open(os.path.join(F, 'results', 'flif-v1-qa20', 'decision.json')))
nn = bad = 0


def cmpv(name, mine, theirs):
    global nn, bad
    nn += 1
    ok = (abs(mine - theirs) < 1e-9) if isinstance(mine, float) and isinstance(theirs, float) else (mine == theirs)
    if not ok:
        bad += 1
        print(f'MISMATCH {name}: mine {mine!r} judge {theirs!r}')


for sec in ('registered', 'report'):
    for k, x in out[sec].items():
        if not isinstance(x, dict):
            cmpv(k, x, J[sec][k])
            continue
        if k == 'epochs':
            for c, v in x.items():
                cmpv(f'epochs {c}', v, J['report']['epochs'][c])
            continue
        jx = J[sec][k]
        for f in ('verdict', 'bar', 'R_pct', 'n_lower', 'n_higher', 'mse_margin', 'mae_margin', 'energy_ratio'):
            mv, jv = x[f], jx[f]
            if f in ('verdict', 'bar') and isinstance(jv, str) and jv.startswith('withheld: recipe failure'):
                jv = 'withheld: recipe failure'
            cmpv(f'{k} {f}', mv, jv)
        for c, v in x.get('cells', {}).items():
            cmpv(f'{k} cell {c} r', v['mean_r_pct'], jx['cells'][c]['mean_r_pct'])
            cmpv(f'{k} cell {c} n', v['n_lower'], jx['cells'][c]['n_lower'])
JP = J['report']['protocol']
if 'not computed' in JP:
    print('judge protocol report: not computed ->', JP['not computed'])
else:
    for k, v in prot.items():
        if isinstance(v, tuple):
            n, lab = k.split(': ', 1)
            jk = {'(b) last vs (a) best': f'{n}: (b) last vs (a) best = registered under (a)', '(b) last vs (a) last': f'{n}: (b) last vs (a) last',
                  '(b) best vs (a) best': f'{n}: (b) best vs (a) best'}[lab]
            cmpv(k + ' R', v[0], JP[jk]['R_pct'])
            cmpv(k + ' n', v[1], JP[jk]['n_lower'])
        else:
            s, w = k.split(' (a) ')
            jk = [x for x in JP if x.startswith(f'{s} under (a), {w} weights')]
            assert len(jk) == 1, (k, jk)
            for f in ('verdict', 'bar', 'R_pct', 'n_lower', 'mse_margin', 'mae_margin', 'energy_ratio'):
                cmpv(f'{k} {f}', v[f], JP[jk[0]][f])
P = J['predictions']
cmpv('P5_medians', {k: float(v) for k, v in med.items()}, P['P5_medians'])
cmpv('P5', all(v <= 10 for v in med.values()) and cap == 0, P['P5'])
print(f'compared {nn} values with the judge: {bad} mismatches')
sys.exit(1 if bad else 0)
