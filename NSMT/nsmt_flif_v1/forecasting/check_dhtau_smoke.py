"""MODI 2026-12-02 (dhtau): checks on the pilot runs (suite pilot-dhtau-20261202: 5 epochs, seed 42, ETTh1 / ETTm1 H96; tau init official
/ br4-32 / taum, DH weight lr model / 0.01) that the pre-registration relies on.
  s1  12 RESULT rows, no SKIP, every (cell, dhtau, dhlr) once; RESULT dhtau= / dhlr= as the env; run folder and stdout carry _dti / _dlr
  s2  logargs: neo_dh 1, tau_lr 0.02, dh_tau_init and dh_lr as the env (official / 0.0 when unset), patch_size 32, ssa_pe 0; stdout
      reports 6 tokens
  s3  default path unchanged: the official-init / model-lr pilot run has the same per-epoch rows (log/best_log_0.csv, epochs 0-4) as the
      stored flif-v1-ett-nswap run of the same cell and seed (string-identical)
usage (forecasting folder): python check_dhtau_smoke.py
"""
import csv
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SU = 'pilot-dhtau-20261202'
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
    raw = open(os.path.join(HERE, 'results', SU, 'raw.txt')).read().splitlines()
    ok('s1 no SKIP line', not any(l.startswith('SKIP') for l in raw))
    rows = [kv(l) for l in raw if l.startswith('RESULT')]
    ok(f's1 12 RESULT rows ({len(rows)})', len(rows) == 12)
    seen = set()
    stored = {(d['ds'], d['pl'], d['seed']): d for d in (kv(l) for l in open(os.path.join(HERE, 'results', 'flif-v1-ett-nswap', 'raw.txt'))
                                                         if l.startswith('RESULT')) if d['cond'] == 'rd_dh_memd'}
    for d in rows:
        t, l = d.get('dhtau', 'official'), d.get('dhlr', '')
        k = (d['ds'], d['pl'], d['seed'], t, l)
        ok(f's1 {k}: unique, rd_dh_memd, patch 32', k not in seen and d['cond'] == 'rd_dh_memd' and d.get('patch') == '32')
        seen.add(k)
        suf = (f'_dti{t}' if t != 'official' else '') + (f'_dlr{l}' if l else '')
        tag = d['dir'].split('/')[-2].split('+')[1]
        ok(f's1 {k}: run folder tag {tag} = rd_dh_memd_p32{suf}', tag == f'rd_dh_memd_p32{suf}')
        so = glob.glob(os.path.join(HERE, 'log', SU, f'ett_{d["ds"]}_p{d["pl"]}_rd_dh_memd_p32{suf}_seed42_*.stdout'))
        ok(f's1 {k}: one stdout file with the suffix', len(so) == 1)
        a = logargs(d['dir'])
        ok(f's2 {k}: logargs neo_dh {a.get("neo_dh")} tau_lr {a.get("tau_lr")} dh_tau_init {a.get("dh_tau_init")} dh_lr {a.get("dh_lr")} '
           f'patch {a.get("patch_size")} ssa_pe {a.get("ssa_pe")}',
           a.get('neo_dh') == '1' and a.get('tau_lr') == '0.02' and a.get('dh_tau_init') == t
           and float(a.get('dh_lr', 'nan')) == (float(l) if l else 0.) and a.get('patch_size') == '32' and a.get('ssa_pe') == '0')
        ok(f's2 {k}: stdout reports 6 tokens', 'tokens 6 ' in open(so[0]).read())
        if t == 'official' and not l:
            s = stored[(d['ds'], d['pl'], d['seed'])]
            a_rows = list(csv.reader(open(os.path.join(d['dir'], 'log', 'best_log_0.csv'))))
            b_rows = list(csv.reader(open(os.path.join(s['dir'], 'log', 'best_log_0.csv'))))
            ok(f's3 {k}: epochs 0-4 identical to the stored nswap run ({len(a_rows) - 1} pilot rows)',
               len(a_rows) == 6 and a_rows == b_rows[:6])
    ok(f's1 all 12 combinations ({len(seen)})', len(seen) == 12)
    print(f'ALL PASS ({N_OK[0]} checks)')


if __name__ == '__main__':
    main()
