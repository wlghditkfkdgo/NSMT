"""MODI 2026-11-29 (patch x stride grid): checks of the 1-epoch smoke runs (suite smoke-pgrid-20261129). Fail closed.
  - RESULT 19, SKIP 0: the default identities (rd_pop_lif_memd and spkall_lif, ETTh2 H96 seed 42, no PATCH / STRIDE), the 15 new grid
    points of rd_pop_lif_memd at ETTh2 H96 seed 42, P8 S2 at ETTm2 H720 seed 42 (memory), spkall_lif PATCH=16 STRIDE=4 at ETTh2 H96
  - logargs: patch_size P, token_step S (0 when S = P/2), token_pad 1 (0 when S = P/2); RESULT patch= / stride= as set
  - stdout token count = floor((96 - P) / S) + 2; energy present; peak GPU memory printed
  - the default identities reproduce epoch 0 of their stored runs exactly (best_log_0.csv row and the 4 val_inner.csv rows of epoch 0):
    rd_pop_lif_memd = flif-v1-ett-rd, spkall_lif = flif-v1-ett-r1
usage (forecasting folder): python check_pgrid_smoke.py
"""
import csv
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SU = 'smoke-pgrid-20261129'
FAILS = []


def ok(name, cond, info=''):
    print(f'{"PASS" if cond else "FAIL"} {name} {info}', flush=True)
    if not cond:
        FAILS.append(name)


def kv(l):
    return dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)


def logargs(d):
    out = {}
    for ln in open(os.path.join(d, 'logargs.txt')):
        m = re.match(r'^(\w+)-+(.*)$', ln.rstrip('\n'))
        if m:
            out[m.group(1)] = m.group(2)
    return out


def epoch0(a, b):
    x = next(csv.DictReader(open(os.path.join(a, 'log', 'best_log_0.csv')))); y = next(csv.DictReader(open(os.path.join(b, 'log', 'best_log_0.csv'))))
    va = [r for r in csv.DictReader(open(os.path.join(a, 'log', 'val_inner.csv'))) if r['epoch'] == '0']
    vb = [r for r in csv.DictReader(open(os.path.join(b, 'log', 'val_inner.csv'))) if r['epoch'] == '0']
    return x == y and va == vb and len(va) == 4


def main():
    raw = open(os.path.join(HERE, 'results', SU, 'raw.txt')).read().splitlines()
    ok('no SKIP lines', not any(l.startswith('SKIP') for l in raw))
    rows = [kv(l) for l in raw if l.startswith('RESULT')]
    ok('19 RESULT lines', len(rows) == 19, str(len(rows)))
    outs = os.listdir(os.path.join(HERE, 'log', SU))
    peak = []
    for r in rows:
        P = int(r.get('patch', 8)); S = int(r.get('stride', P // 2)); tag = f'{r["cond"]} {r["ds"]} H{r["pl"]} P{P} S{S}'
        if 'stride' in r:
            ok(f'{tag}: stride not P/2', int(r['stride']) * 2 != P)
        la = logargs(r['dir'])
        exp = (str(P), str(S) if S * 2 != P else '0', '1' if S * 2 != P else '0')
        got = (la.get('patch_size'), la.get('token_step'), la.get('token_pad'))
        ok(f'{tag}: logargs patch / token_step / token_pad', got == exp, f'{got} vs {exp}')
        pre = f'ett_{r["ds"]}_p{r["pl"]}_{r["cond"]}' + (f'_p{r["patch"]}' if 'patch' in r else '') + (f'_s{r["stride"]}' if 'stride' in r else '') + '_seed42_'
        mine = [f for f in outs if f.startswith(pre) and f.endswith('.stdout')]
        ok(f'{tag}: one stdout file', len(mine) == 1, str(mine))
        if len(mine) != 1:
            continue
        txt = open(os.path.join(HERE, 'log', SU, mine[0])).read()
        nt = re.findall(r'len of tokens in sequence >> (\d+)', txt); n_exp = (96 - P) // S + 2
        ok(f'{tag}: {n_exp} tokens', bool(nt) and all(int(x) == n_exp for x in nt), str(nt[:2]))
        ok(f'{tag}: energy present', all(k in r and math.isfinite(float(r[k])) for k in ('syn_energy_uJ', 'mse', 'mae')))
        pm = re.findall(r'peak_mem_GB ([0-9.]+)', txt)
        ok(f'{tag}: peak memory printed', bool(pm))
        if pm:
            peak.append((float(pm[-1]), tag, r['time_s'], float(r['syn_energy_uJ'])))
    for g, tag, t, e in sorted(peak, reverse=True)[:8]:
        print(f'  peak {g:.2f} GB  {t:>5} s  {e:8.2f} uJ  {tag}')
    for cond, suite in (('rd_pop_lif_memd', 'flif-v1-ett-rd'), ('spkall_lif', 'flif-v1-ett-r1')):
        a = [r for r in rows if r['cond'] == cond and 'patch' not in r and 'stride' not in r and r['ds'] == 'ETTh2' and r['pl'] == '96']
        b = [kv(l) for l in open(os.path.join(HERE, 'results', suite, 'raw.txt')) if l.startswith('RESULT') and f' cond={cond} ' in l
             and ' ds=ETTh2 pl=96 ' in l and ' seed=42 ' in l and ' patch=' not in l and ' lr=' not in l]
        ok(f'{cond}: default smoke and its stored run found', len(a) == 1 and len(b) == 1, f'{len(a)} / {len(b)}')
        if len(a) == 1 and len(b) == 1:
            ok(f'{cond}: epoch 0 identical to {suite} ({b[0]["sha"]})', epoch0(a[0]['dir'], b[0]['dir']))
    print('ALL PASS' if not FAILS else f'FAILED: {FAILS}')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
