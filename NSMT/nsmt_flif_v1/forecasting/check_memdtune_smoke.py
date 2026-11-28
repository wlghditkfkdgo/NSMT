"""MODI 2026-11-29 (ETT tuning, plan 1-snuggly-galaxy.md step 5.4-5.5): checks of the 1-epoch smoke runs (suite smoke-memdtune-20261129).
Per run: RESULT, no SKIP; logargs.txt carries the intended lr / embed_dim / patch_size / time_num_layers (dataset defaults otherwise);
the stdout token count matches the patch (token step = patch / 2, end padding: N = (96 + s - p) / s + 1); energy columns present;
peak GPU memory (peak_mem_GB). The current-setting smoke (ETTh2 H96 seed 42) must reproduce epoch 0 of the rd run exactly
(best_log_0.csv row and the val_inner.csv rows of epoch 0). Fail closed.
usage (forecasting folder): python check_memdtune_smoke.py
"""
import csv
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import select_memdtune as ST  # noqa: E402

SM = os.path.join(HERE, 'results', 'smoke-memdtune-20261129', 'raw.txt')
FAILS = []


def ok(name, cond, info=''):
    print(f'{"PASS" if cond else "FAIL"} {name} {info}', flush=True)
    if not cond:
        FAILS.append(name)


def logargs(d):
    out = {}
    for ln in open(os.path.join(d, 'logargs.txt')):
        m = re.match(r'^(\w+)-+(.*)$', ln.rstrip('\n'))
        if m:
            out[m.group(1)] = m.group(2)
    return out


def main():
    lines = open(SM).read().splitlines()
    ok('no SKIP lines', not any(l.startswith('SKIP') for l in lines))
    rows = [dict(t.split('=', 1) for t in l.split()[1:] if '=' in t) for l in lines if l.startswith('RESULT')]
    ok('21 RESULT lines', len(rows) == 21, str(len(rows)))
    peak = []
    for r in rows:
        ds = r['ds']; key = ST.key_of({a: r[a] for a in ST.AXES if a in r}); c = ST.full(ds, key)
        la = logargs(r['dir'])
        tag = f'{ds} H{r["pl"]} {ST.name(key)}'
        ok(f'{tag}: logargs lr / emb / patch / layers', (la.get('lr'), la.get('embed_dim'), la.get('patch_size'), la.get('time_num_layers'))
           == (c['lr'], c['emb'], c['patch'], c['tl']), str((la.get('lr'), la.get('embed_dim'), la.get('patch_size'), la.get('time_num_layers'))))
        out = [f for f in os.listdir(os.path.join(HERE, 'log', 'smoke-memdtune-20261129')) if f.endswith('.stdout')
               and f.startswith(f'ett_{ds}_p{r["pl"]}_{ST.COND}') and f'_seed{r["seed"]}_' in f]
        tx = ''.join(f'_{p}{dict(key)[a]}' for a, p in (('emb', 'e'), ('patch', 'p'), ('tl', 'tl')) if a in dict(key))
        lr = f'_lr{dict(key)["lr"]}' if 'lr' in dict(key) else ''
        mine = [f for f in out if f.startswith(f'ett_{ds}_p{r["pl"]}_{ST.COND}{tx}{lr}_seed')]
        ok(f'{tag}: one stdout file', len(mine) == 1, str(mine))
        if len(mine) != 1:
            continue
        txt = open(os.path.join(HERE, 'log', 'smoke-memdtune-20261129', mine[0])).read()
        p = int(c['patch']); s = p // 2; n_exp = (96 + s - p) // s + 1
        nt = re.findall(r'len of tokens in sequence >> (\d+)', txt)
        ok(f'{tag}: tokens {n_exp}', nt and all(int(x) == n_exp for x in nt), str(nt[:2]))
        ok(f'{tag}: energy present', all(k in r and math.isfinite(float(r[k])) for k in ('syn_energy_uJ', 'mse', 'mae')), r.get('syn_energy_uJ'))
        pm = re.findall(r'peak_mem_GB ([0-9.]+)', txt)
        ok(f'{tag}: peak memory printed', bool(pm), str(pm))
        if pm:
            peak.append((float(pm[-1]), tag, r['time_s'], r['syn_energy_uJ']))
    for g, tag, t, e in sorted(peak, reverse=True):
        print(f'  peak {g:.2f} GB  {t:>5} s  {float(e):8.2f} uJ  {tag}')
    # epoch-0 reproduction of the current setting
    cur = [r for r in rows if r['ds'] == 'ETTh2' and r['pl'] == '96' and not any(a in r for a in ST.AXES)]
    rd = [l for l in open(os.path.join(HERE, 'results', 'flif-v1-ett-rd', 'raw.txt')) if l.startswith('RESULT') and ' cond=rd_pop_lif_memd ' in l
          and ' ds=ETTh2 pl=96 ' in l and ' seed=42 ' in l]
    ok('current-setting smoke and its rd run found', len(cur) == 1 and len(rd) == 1)
    if len(cur) == 1 and len(rd) == 1:
        rdd = dict(t.split('=', 1) for t in rd[0].split()[1:] if '=' in t)['dir']
        a = next(csv.DictReader(open(os.path.join(cur[0]['dir'], 'log', 'best_log_0.csv'))))
        b = next(csv.DictReader(open(os.path.join(rdd, 'log', 'best_log_0.csv'))))
        ok('epoch 0 best_log_0.csv row identical to the rd run', a == b, f'{a} vs {b}')
        va = [x for x in csv.DictReader(open(os.path.join(cur[0]['dir'], 'log', 'val_inner.csv'))) if x['epoch'] == '0']
        vb = [x for x in csv.DictReader(open(os.path.join(rdd, 'log', 'val_inner.csv'))) if x['epoch'] == '0']
        ok('epoch 0 val_inner.csv rows identical to the rd run', va == vb and len(va) == 4, f'{len(va)} rows')
    print('ALL PASS' if not FAILS else f'FAILED: {FAILS}')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
