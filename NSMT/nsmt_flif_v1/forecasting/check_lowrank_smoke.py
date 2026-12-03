"""MODI 2026-12-02 (S3 low-rank head): checks on the 1-epoch smoke runs (ETTh2 H96 seed 42, patch 8): pop LIF (나) rd_pop_lif_memd and
Spikformer(DE) spkall_lif, flat head and HEAD=lowrank HRANK 16 / 64 (6 runs).
  s1  6 RESULT rows, no SKIP; lowrank rows carry head=lowrank hrank=r, flat rows neither; run folder tag _hlowrank<r>, folder _fhlowrankd<r>;
      stdout name _hlowrank<r>
  s2  logargs: fc_head / fc_head_dim as set (flat rows: fc_head flat), patch_size 8, ssa_pe 0, wd_exclude_1d 1, val_per_epoch 4; 24 tokens
  s3  parameters: lowrank = flat - N*D*H + N*D*r + r*H (N*D = 24 * 64, H = 96)
  s4  default path unchanged: the flat rows' epoch-0 row of log/best_log_0.csv is string-identical to the stored run (flif-v1-ett-rd /
      flif-v1-ett-r1, same cell and seed)
  s5  energy and metrics finite; peak GPU memory reported
usage (forecasting folder): python check_lowrank_smoke.py --res <smoke results folder> --stored <results folder with the stored suites>
"""
import argparse
import csv
import glob
import math
import os
import re

N_OK = [0]


def ok(name, cond):
    print(('PASS ' if cond else 'FAIL ') + name, flush=True)
    if not cond:
        raise SystemExit(f'check failed: {name}')
    N_OK[0] += 1


def kv(l):
    return dict(t.split('=', 1) for t in l.split()[1:] if '=' in t)


def logargs(d):
    out = {}
    for ln in open(os.path.join(d, 'logargs.txt')):
        m = re.match(r'^(\w+)-{2,}(.*)$', ln.rstrip('\n'))
        if m:
            out[m.group(1)] = m.group(2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', required=True)
    ap.add_argument('--log', required=True)
    ap.add_argument('--stored', required=True)
    a = ap.parse_args()
    raw = open(os.path.join(a.res, 'raw.txt')).read().splitlines()
    ok('s1 no SKIP', not any(l.startswith('SKIP') for l in raw))
    rows = [kv(l) for l in raw if l.startswith('RESULT')]
    ok(f's1 6 rows ({len(rows)})', len(rows) == 6)
    flat = {}
    for d in rows:
        if 'head' not in d:
            flat[d['cond']] = d
    stored = {'rd_pop_lif_memd': 'flif-v1-ett-rd', 'spkall_lif': 'flif-v1-ett-r1'}
    for d in rows:
        c, r = d['cond'], d.get('hrank')
        k = f"{c} {'r' + r if r else 'flat'}"
        tag = d['dir'].split('/')[-2].split('+')[1]
        folder = os.path.basename(d['dir'])
        if r:
            ok(f's1 {k}: head=lowrank hrank={r}, tag {tag}, folder _fhlowrankd{r}', d.get('head') == 'lowrank' and tag == f'{c}_hlowrank{r}'
               and f'_fhlowrankd{r}' in folder)
            so = glob.glob(os.path.join(a.log, f'ett_ETTh2_p96_{c}_hlowrank{r}_seed42_*.stdout'))
        else:
            ok(f's1 {k}: no head / hrank key, tag {tag}, no _fh in folder', 'head' not in d and tag == c and '_fh' not in folder)
            so = glob.glob(os.path.join(a.log, f'ett_ETTh2_p96_{c}_seed42_*.stdout'))
        ok(f's1 {k}: one stdout file', len(so) == 1)
        g = logargs(d['dir'])
        ok(f"s2 {k}: logargs fc_head {g.get('fc_head')} fc_head_dim {g.get('fc_head_dim')} patch {g.get('patch_size')} ssa_pe {g.get('ssa_pe')} "
           f"wdx {g.get('wd_exclude_1d')} vpe {g.get('val_per_epoch')}",
           g.get('fc_head') == ('lowrank' if r else 'flat') and (not r or g.get('fc_head_dim') == r) and g.get('patch_size') == '8'
           and g.get('ssa_pe') == '0' and g.get('wd_exclude_1d') == '1' and g.get('val_per_epoch') == '4')
        txt = open(so[0]).read()
        ok(f's2 {k}: 24 tokens', 'tokens 24 ' in txt)
        if r:
            ND, H, rr = 24 * 64, 96, int(r)
            want = int(flat[c]['params']) - ND * H + ND * rr + rr * H
            ok(f"s3 {k}: params {d['params']} = flat {flat[c]['params']} - {ND * H} + {ND * rr + rr * H}", int(d['params']) == want)
        else:
            sd = {(e['ds'], e['pl'], e['seed']): e for e in (kv(l) for l in open(os.path.join(a.stored, stored[c], 'raw.txt')) if l.startswith('RESULT'))
                  if e['cond'] == c and 'patch' not in e and 'head' not in e}[('ETTh2', '96', '42')]
            x = list(csv.reader(open(os.path.join(d['dir'], 'log', 'best_log_0.csv'))))
            y = list(csv.reader(open(os.path.join(sd['dir'], 'log', 'best_log_0.csv'))))
            ok(f's4 {k}: epoch-0 row identical to the stored {stored[c]} run ({x[1]})', x[0] == y[0] and x[1] == y[1])
        ok(f"s5 {k}: mse {d['mse']} mae {d['mae']} syn_energy_uJ {d['syn_energy_uJ']} finite", all(math.isfinite(float(d[f])) for f in ('mse', 'mae', 'syn_energy_uJ')))
        pm = re.findall(r'peak_mem_GB ([0-9.]+)', txt)
        ok(f's5 {k}: peak GPU memory {pm[-1] if pm else None} GB', bool(pm))
    print(f'ALL PASS ({N_OK[0]} checks)')


if __name__ == '__main__':
    main()
