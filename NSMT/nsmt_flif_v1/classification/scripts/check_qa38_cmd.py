"""MODI 2026-12-28 (qa38 / E40): run_mitbih4.sh with the _kv suffix produces every earlier command line unchanged.

usage (from NSMT/): python3 -I -B nsmt_flif_v1/classification/scripts/check_qa38_cmd.py
Old = the runner of HEAD (git show; or --old <file>). Both copies run with a fake python that records its argv (qa36_jobs.capture).
  1. every condition that ever wrote a stored MIT-BIH row (results/*/raw.txt) x several environments: old argv == new argv, or both refuse
     with the same text
  2. rd_pop_lif_spk_kv = the rd_pop_lif_spk line with '--hippo_xattn_mode query' -> 'replace' and its own tag; nothing else differs
  3. _kv on any other base is refused before python
  4. TLAST=1 = the same line + '--test_last 1' in the place of --mitbih_val; refused with VAL=1 and for other values
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
CLS = os.path.abspath(os.path.join(HERE, '..'))
FAIL, N = [], 0


def run(runner, env_line, args, tmp):
    fake, rec = os.path.join(tmp, 'fakepy'), os.path.join(tmp, 'argv.jsonl')
    if os.path.exists(rec):
        os.remove(rec)
    if not os.path.exists(fake):
        with open(fake, 'w') as f:
            f.write(f'#!/usr/bin/env python3\nimport json, sys\nopen({rec!r}, "a").write(json.dumps(sys.argv[1:]) + "\\n")\nsys.exit(1)\n')
        os.chmod(fake, 0o755)
    env = {'PATH': '/usr/bin:/bin', 'HOME': '/tmp', 'PY': fake, 'RES': os.path.join(tmp, 'res'), 'LOG': os.path.join(tmp, 'log'), 'DATA': '/data'}
    env.update(kv.split('=', 1) for kv in env_line.split())
    p = subprocess.run(['bash', runner] + args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=tmp)
    calls = [json.loads(l) for l in open(rec)] if os.path.exists(rec) else []
    calls = [c for c in calls if c and c[0] == './train.py']
    out = re.sub(r'line \d+', 'line N', p.stdout) if not calls else ''
    return calls, out.replace(os.path.dirname(runner), '<dir>')


def ok(name, c, msg=''):
    global N
    N += 1
    if not c:
        FAIL.append(name)
        print('FAIL', name, msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--old', default=None)
    a = ap.parse_args()
    conds = set()
    for f in glob.glob(os.path.join(CLS, 'results', '**', 'raw.txt'), recursive=True):
        for l in open(f, errors='ignore'):
            if l.startswith('RESULT') and 'dataset=MITBIH' in l:
                conds.add(re.search(r' cond=(\S+)', l).group(1))
    with tempfile.TemporaryDirectory(prefix='qa38cmd.') as tmp:
        dirs = {}
        for k in ('old', 'new'):
            d = os.path.join(tmp, k, 'NSMT', 'nsmt_flif_v1', 'classification', 'scripts')
            os.makedirs(d)
            src = open(os.path.join(HERE, 'run_mitbih4.sh')).read() if k == 'new' else (open(a.old).read() if a.old else subprocess.run(
                ['git', '-C', CLS, 'show', 'HEAD:./scripts/run_mitbih4.sh'], stdout=subprocess.PIPE, text=True, check=True).stdout)
            with open(os.path.join(d, 'run_mitbih4.sh'), 'w') as f:
                f.write(src)
            dirs[k] = os.path.join(d, 'run_mitbih4.sh')
        envs = ['', 'VAL=1', 'PE=1', 'WDX=0', 'PATCH=8 STRIDE=8 VAL=1', 'PATCH=16 STRIDE=8 LPAD=8 VAL=1 PE=1', 'HWD=10 DROP=0.1', 'KDW=1', 'HT=2', 'LR=0.005 EPOCHS=5']
        nrun = nref = 0
        for c in sorted(conds):
            for e in envs:
                x = [run(dirs[k], f'COND={c} SUITE=flif-v1-mitbih-qa38cmd {e}'.strip(), ['42', '0'], tmp) for k in ('old', 'new')]
                ok(f'{c} [{e}]', x[0] == x[1], f'{x}')
                nrun += bool(x[1][0]); nref += not x[1][0]
        for e in ('', 'PE=1', 'VAL=1', 'PATCH=8 STRIDE=8 VAL=1'):
            for s in ('42', '1024'):
                q = run(dirs['new'], f'COND=rd_pop_lif_spk {e}'.strip(), [s, '0'], tmp)[0]
                kv = run(dirs['new'], f'COND=rd_pop_lif_spk_kv {e}'.strip(), [s, '0'], tmp)[0]
                ok(f'kv runs [{e}] {s}', len(q) == len(kv) == 1)
                b = list(q[0])
                i = b.index('--hippo_xattn_mode')
                ok('query base', b[i + 1] == 'query' and b.count('--hippo_xattn_mode') == 1 and '--neo_readout' not in b)
                b[i + 1] = 'replace'
                t = b.index('--tag') + 1
                b[t] = b[t].replace('rd_pop_lif_spk_', 'rd_pop_lif_spk_kv_', 1)
                ok(f'kv = spk with replace [{e}] {s}', b == kv[0], f'\n{b}\n{kv[0]}')
        for c in ('rd_pop_lif_memd_kv', 'rd_lif_spk_kv', 'rd_flif_spk_kv', 'rd_pop_lif_mem_kv', 'rd_pop_lif_memr_kv', 'rd_pop_lif_spkd_kv', 'rd_pop_lif_spk_acc_kv',
                  'rd_pop_lif_spk_nml_kv', 'rd_pop_lif_spk_kv_nml', 'rd_pop_lif_spk_nqk_kv', 'rd_pop_lif_kv', 'spkall_lif_kv', 'rd_dh_memd_kv'):
            q, o = run(dirs['new'], f'COND={c}', ['42', '0'], tmp)
            ok(f'refused {c}', not q and 'bad cond' in o, f'{q} {o[-200:]}')
        for c in ('rd_pop_lif_spk_kv', 'rd_pop_lif_memd', 'rd_pop_lif_memr', 'rd_pop_lif_spkd', 'rd_lif_memd', 'rd_pop_lif_spk', 'spkall_lif'):
            for e in ('', 'PE=1', 'EPOCHS=2'):
                q = run(dirs['new'], f'COND={c} {e}'.strip(), ['42', '0'], tmp)[0]
                t = run(dirs['new'], f'COND={c} TLAST=1 {e}'.strip(), ['42', '0'], tmp)[0]
                ok(f'TLAST {c} [{e}] runs', len(q) == len(t) == 1)
                b = list(t[0])
                i = b.index('--test_last')
                ok(f'TLAST {c} [{e}] = + --test_last 1', b[i + 1] == '1' and b[:i] + b[i + 2:] == q[0] and '--test' in b)
        for e in ('TLAST=1 VAL=1', 'TLAST=0', 'TLAST=2', 'TLAST=yes'):
            q, o = run(dirs['new'], f'COND=rd_pop_lif_memd {e}', ['42', '0'], tmp)
            ok(f'refused {e}', not q and 'TLAST: 1 with VAL=0 only' in o, o[-200:])
    print(f'{len(conds)} stored conditions x {len(envs)} environments: {nrun} command lines, {nref} refusals')
    print(f'{N} checks, {len(FAIL)} failed')
    sys.exit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
