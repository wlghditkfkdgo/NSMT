"""MODI 2026-12-29 (qa39 / E41): run_mitbih4.sh with the _qpos suffix and HT for the reset models produces every earlier command line unchanged.

usage (from NSMT/): python3 -I -B nsmt_flif_v1/classification/scripts/check_qa39_cmd.py [--old <file>]     (old = the runner of HEAD)
  1. every condition that ever wrote a stored MIT-BIH row x several environments: old argv == new argv, or both refuse with the same text (the
     two refusal texts that now name the new suffix are compared without that name); HT with _nml / _npos is the only line newly accepted
  2. rd_pop_lif_memd_qpos = the rd_pop_lif_memd line + '--neo_qpos 1' and its own tag; _npos = the _nml line + the same option
  3. HT=1 / 2 on _nml / _npos / _qpos = the line without HT, --hippo_T and the tag changed
  4. _qpos on any other base, HT on any other condition and HT=3 are refused before python
"""
import argparse
import glob
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from check_qa38_cmd import run                                         # noqa: E402

CLS = os.path.abspath(os.path.join(HERE, '..'))
FAIL, N = [], 0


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
    text = lambda o: o.replace(' / _npos / _qpos for rd_', ' / _npos for rd_').replace('HT: rd_pop_lif_memd (also _nml / _npos / _qpos) and', 'HT: rd_pop_lif_memd and')
    with tempfile.TemporaryDirectory(prefix='qa39cmd.') as tmp:
        dirs = {}
        for k in ('old', 'new'):
            d = os.path.join(tmp, k, 'NSMT', 'nsmt_flif_v1', 'classification', 'scripts')
            os.makedirs(d)
            src = open(os.path.join(HERE, 'run_mitbih4.sh')).read() if k == 'new' else (open(a.old).read() if a.old else subprocess.run(
                ['git', '-C', CLS, 'show', 'HEAD:./scripts/run_mitbih4.sh'], stdout=subprocess.PIPE, text=True, check=True).stdout)
            dirs[k] = os.path.join(d, 'run_mitbih4.sh')
            with open(dirs[k], 'w') as f:
                f.write(src)
        go = lambda k, c, e='', s='42': run(dirs[k], f'COND={c} SUITE=flif-v1-mitbih-qa39cmd {e}'.strip(), [s, '0'], tmp)
        envs = ['', 'VAL=1', 'PE=1', 'WDX=0', 'PATCH=8 STRIDE=8 VAL=1', 'PATCH=8 STRIDE=8 VAL=1 PE=1', 'PATCH=16 STRIDE=8 LPAD=8 VAL=1 PE=1', 'HWD=10 DROP=0.1', 'KDW=1', 'HT=1', 'HT=2', 'HT=3',
                'TLAST=1', 'LR=0.005 EPOCHS=5']
        nrun = nref = newly = 0
        for c in sorted(conds):
            for e in envs:
                x = [go(k, c, e) for k in ('old', 'new')]
                if e in ('HT=1', 'HT=2') and re.fullmatch('rd_pop_lif_memd_(nml|npos)', c):
                    newly += 1
                    ok(f'{c} [{e}] newly accepted', not x[0][0] and len(x[1][0]) == 1)
                    continue
                ok(f'{c} [{e}]', x[0][0] == x[1][0] and x[0][1] == text(x[1][1]), f'{x}')
                nrun += bool(x[1][0]); nref += not x[1][0]

        def tag(l, c0, c1, tail=''):
            l = list(l)
            i = l.index('--tag') + 1
            l[i] = l[i].replace(f'{c0}_lr', f'{c1}_lr', 1) + tail
            return l
        B = 'rd_pop_lif_memd'
        for e in ('', 'VAL=1', 'PATCH=8 STRIDE=8 VAL=1', 'PATCH=8 STRIDE=8 VAL=1 PE=1'):
            for s in ('42', '7', '2026'):
                for base, c in ((B, B + '_qpos'), (B + '_nml', B + '_npos')):
                    q, o = go('new', base, e, s)[0][0], go('new', c, e, s)[0]
                    i = o[0].index('--neo_qpos')
                    ok(f'{c} = {base} + --neo_qpos 1 [{e}] {s}', len(o) == 1 and o[0][i + 1] == '1' and o[0][:i] + o[0][i + 2:] == tag(q, base, c) and '--neo_qpos' not in q)
                ok(f'_qpos carries the state [{e}] {s}', '--neo_memoryless' not in go('new', B + '_qpos', e, s)[0][0] and '--neo_memoryless' in go('new', B + '_npos', e, s)[0][0])
                for c in (B, B + '_nml', B + '_npos', B + '_qpos', 'spkall_lif'):
                    for t in ('1', '2'):
                        q, o = tag(go('new', c, e, s)[0][0], c, c, f'_ht{t}'), go('new', c, f'{e} HT={t}'.strip(), s)[0]
                        i = q.index('--hippo_T')
                        ok(f'HT={t} {c} [{e}] {s}', len(o) == 1 and q[i + 1] == '4' and q[:i + 1] + [t] + q[i + 2:] == o[0] and q.count('--hippo_T') == 1)
        for c in ('rd_lif_memd_qpos', 'rd_flif_memd_qpos', 'rd_pop_lif_mem_qpos', 'rd_pop_lif_memr_qpos', 'rd_pop_lif_spkd_qpos', 'rd_pop_lif_spk_qpos', 'rd_pop_lif_memd_acc_qpos', 'rd_dh_memd_qpos',
                  'rd_pop_lif_memd_nml_qpos', 'rd_pop_lif_memd_qpos_nml', 'rd_pop_lif_memd_npos_qpos', 'rd_pop_lif_memd_nshuf_qpos', 'rd_pop_lif_qpos', 'spkall_lif_qpos'):
            q, o = go('new', c)
            ok(f'refused {c}', not q and 'bad cond' in o, f'{q} {o[-200:]}')
        for c in ('rd_pop_lif_memd_nshuf', 'rd_pop_lif_memd_nqu', 'rd_pop_lif_memd_lfnml', 'rd_pop_lif_spk', 'rd_lif_memd', 'rd_pop_lif_memd_nmlcal', 'spkall_flif'):
            q, o = go('new', c, 'HT=1')
            ok(f'refused HT=1 {c}', not q and 'HT: ' in o, o[-200:])
        for c in (B + '_nml', B + '_npos', B + '_qpos', B, 'spkall_lif'):
            for t in ('0', '3', '4', 'one'):
                q, o = go('new', c, f'HT={t}')
                ok(f'refused HT={t} {c}', not q and 'HT: 1 or 2' in o, o[-200:])
    print(f'{len(conds)} stored conditions x {len(envs)} environments: {nrun} command lines, {nref} refusals, {newly} newly accepted')
    print(f'{N} checks, {len(FAIL)} failed')
    sys.exit(1 if FAIL else 0)


if __name__ == '__main__':
    main()
