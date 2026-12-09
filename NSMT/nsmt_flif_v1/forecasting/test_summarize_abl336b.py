"""MODI 2026-12-09: planted-answer test of summarize_abl336b.py (no training). The stored suites it reads (flif-v1-ett-hdrop0.1,
flif-v1-ett-hd01-wo96, -full336, -wo336) are copied into a temporary results folder; the gate suite is planted from the stored ETTh1
input-336 seed-42 rows, the two new suites from the stored input-96 ETTh2 / ETTm2 rows (relabelled seq_len 336) with known factors on the
test MSE / MAE. Planted run folders are created under --tmp so that the on-disk checks see them.
  t1  full336 x 0.97, w/o336 x 1.00 (ETTh2 / ETTm2): E1 A(336) R = -3 % + the input-96 ratio, computed by hand; better (6 / 0), bar
      pass, G(336) grows -> E1 supported; E2 means = a hand computation over the 12 pairs
  t2  w/o336 x 0.97: E1 worse / shrinks -> opposite;   t3  all x 1.00: E1 R = the input-96 R, G 0 -> not supported (unless the 96 R
      alone decides)
  t4  gate-only passes
  t5  stops: SKIP, missing row, duplicate row, second sha, gate sha differs from the new suites, gate value differs, third gate row,
      wrong seq_len, no dropout, nan, run folder outside its suite, w/o row with the pop cond, G1 folder = symbolic link to the stored
      folder, new run folder = symbolic link to a stored folder, run folder missing on disk
usage (forecasting folder, snn_recall python): python test_summarize_abl336b.py --tmp <dir>
"""
import argparse
import json
import os
import shutil
import statistics as st
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'results')
NEW = 'abc1234'
POP, WO = 'rd_pop_lif_memd', 'spkall_lif'
SEEDS, D2 = ('42', '7', '2026'), ('ETTh2', 'ETTm2')
COPY = ('flif-v1-ett-hdrop0.1', 'flif-v1-ett-hd01-wo96', 'flif-v1-ett-hd01-full336', 'flif-v1-ett-hd01-wo336')
N = [0]


def ok(name, cond, msg=''):
    print(('PASS ' if cond else 'FAIL ') + name + (f'  {msg}' if msg else ''), flush=True)
    if not cond:
        raise SystemExit(f'test failed: {name}')
    N[0] += 1


def kv(ln):
    return dict(t.split('=', 1) for t in ln.split()[1:] if '=' in t)


def line(d):
    return 'RESULT ' + ' '.join(f'{k}={v}' for k, v in d.items())


def stored(suite):
    return [kv(ln) for ln in open(os.path.join(SRC, suite, 'raw.txt')) if ln.startswith('RESULT')]


def rundir(tmp, suite, ds, cond, s):
    p = os.path.join(tmp, 'log', suite, ds, 'p720', '261209', f'261209+{cond}_hwd10+seed{s}+model+myModel+epoch+50',
                     f'seed{s}_rec0_x_wdx_hwd10_vpe4')
    os.makedirs(p, exist_ok=True)
    return p


def plant(tmp, fx=1.0, wx=1.0, mutate=None):
    tmp = os.path.abspath(tmp)
    res = os.path.join(tmp, 'results'); shutil.rmtree(res, ignore_errors=True); shutil.rmtree(os.path.join(tmp, 'log'), ignore_errors=True)
    os.makedirs(res)
    for s in COPY:
        os.makedirs(os.path.join(res, s)); shutil.copy(os.path.join(SRC, s, 'raw.txt'), os.path.join(res, s, 'raw.txt'))
    S = {}
    g1 = [d for d in stored('flif-v1-ett-hd01-full336') if d['ds'] == 'ETTh1' and d['seed'] == '42'][0]
    g2 = [d for d in stored('flif-v1-ett-hd01-wo336') if d['ds'] == 'ETTh1' and d['seed'] == '42'][0]
    S['flif-v1-ett-abl336b-repro'] = [dict(g, sha=NEW, time_s='1', dir=rundir(tmp, 'flif-v1-ett-abl336b-repro', 'ETTh1', c, '42'))
                                      for g, c in ((g1, POP), (g2, WO))]
    f96 = {(d['ds'], d['seed']): d for d in stored('flif-v1-ett-hdrop0.1') if d['pl'] == '720'}
    w96 = {(d['ds'], d['seed']): d for d in stored('flif-v1-ett-hd01-wo96')}
    for su, src, cond, x in (('flif-v1-ett-abl336b-full', f96, POP, fx), ('flif-v1-ett-abl336b-wo', w96, WO, wx)):
        S[su] = [dict(src[(ds, s)], seq_len='336', sha=NEW, mse=f"{float(src[(ds, s)]['mse']) * x:.8f}", mae=f"{float(src[(ds, s)]['mae']) * x:.8f}",
                      dir=rundir(tmp, su, ds, cond, s)) for ds in D2 for s in SEEDS]
    if mutate:
        mutate(S, tmp)
    for s, rows in S.items():
        os.makedirs(os.path.join(res, s), exist_ok=True)
        with open(os.path.join(res, s, 'raw.txt'), 'w') as f:
            for r in rows:
                f.write((r if isinstance(r, str) else line(r)) + '\n')
    return res, f96, w96


def summ(res, *extra):
    p = subprocess.run([sys.executable, '-B', os.path.join(HERE, 'summarize_abl336b.py'), '--res', res, *extra], capture_output=True, text=True,
                       cwd=HERE)
    js = os.path.join(res, 'flif-v1-ett-abl336b-decision.json')
    return p, (json.load(open(js)) if os.path.exists(js) else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tmp', required=True)
    a = ap.parse_args()
    shutil.rmtree(a.tmp, ignore_errors=True); os.makedirs(a.tmp)
    # t1
    res, f96, w96 = plant(a.tmp, fx=0.97)
    p, J = summ(res)
    ok('t1 runs', p.returncode == 0 and J is not None, (p.stdout + p.stderr)[-400:])
    r96 = [float(f96[(ds, s)]['mse']) / float(w96[(ds, s)]['mse']) - 1 for ds in D2 for s in SEEDS]
    r336 = [0.97 * float(f96[(ds, s)]['mse']) / float(w96[(ds, s)]['mse']) - 1 for ds in D2 for s in SEEDS]
    A, G = J['E1']['A'], J['E1']['G']
    ok(f'E1 A(336) R = hand ({100 * st.mean(r336):+.4f} %)', abs(A['R'] - 100 * st.mean(r336)) < 1e-6 and A['need'] == 4, str(A)[:200])
    ok('E1 A(336) better 6 / 0, bar pass', A['verdict'] == 'better' and A['lower'] == 6 and A['bar'] == 'pass', str(A)[:200])
    gh = st.mean(100 * (x - y) for x, y in zip(r336, r96))
    ok(f'E1 G(336) = hand ({gh:+.4f} %p), grows, claim supported', abs(G['g'] - gh) < 1e-6 and G['verdict'] == 'grows'
       and J['E1']['claim'] == 'supported', str(G)[:200])
    f3 = {(d['ds'], d['seed']): d for d in stored('flif-v1-ett-hd01-full336')}
    w3 = {(d['ds'], d['seed']): d for d in stored('flif-v1-ett-hd01-wo336')}
    r12 = [float(f3[(ds, s)]['mse']) / float(w3[(ds, s)]['mse']) - 1 for ds in ('ETTh1', 'ETTm1') for s in SEEDS]
    r12 = r12[:3] + r336[:3] + r12[3:] + r336[3:]       # order ETTh1, ETTh2, ETTm1, ETTm2
    ok(f'E2 A(336) R over 12 pairs = hand ({100 * st.mean(r12):+.4f} %), need 8', abs(J['E2']['A']['R'] - 100 * st.mean(r12)) < 1e-6
       and J['E2']['A']['need'] == 8 and J['E2']['A']['n'] == 12)
    md = open(os.path.join(res, 'flif-v1-ett-abl336b-summary.md')).read()
    ok('t1 summary written with the claim line and new-cell marks', 'Claim on ETTh2 / ETTm2 (E1): supported' in md and 'full 336 ETTh2 *' in md)
    # t2, t3
    res, *_ = plant(a.tmp, wx=0.97)
    J = summ(res)[1]
    ok('t2 w/o336 x 0.97: E1 worse, shrinks, opposite', J['E1']['A']['verdict'] == 'worse' and J['E1']['G']['verdict'] == 'shrinks'
       and J['E1']['claim'] == 'opposite')
    res, *_ = plant(a.tmp)
    J = summ(res)[1]
    ok('t3 all x 1.00: E1 R = input-96 R, G 0, no change', abs(J['E1']['A']['R'] - 100 * st.mean(r96)) < 1e-6 and abs(J['E1']['G']['g']) < 1e-9
       and J['E1']['G']['verdict'] == 'no change' and J['E1']['claim'] in ('not supported', 'partial', 'opposite'))
    # t4
    res, *_ = plant(a.tmp)
    p, _ = summ(res, '--gate-only')
    ok('t4 gate-only passes', p.returncode == 0 and 'GATE PASS' in p.stdout, (p.stdout + p.stderr)[-300:])

    # t5
    def case(name, mutate, want):
        res, *_ = plant(a.tmp, fx=0.97, mutate=mutate)
        p, J = summ(res)
        ok(f't5 stop: {name}', p.returncode != 0 and J is None and want in (p.stdout + p.stderr), (p.stdout + p.stderr)[-300:])

    FU, WS, GA = 'flif-v1-ett-abl336b-full', 'flif-v1-ett-abl336b-wo', 'flif-v1-ett-abl336b-repro'
    def m_skip(S, t): S[FU].append('SKIP(rc=1) ds=ETTh2 pl=720 cond=rd_pop_lif_memd seed=42')
    def m_missing(S, t): S[WS].pop()
    def m_dup(S, t): S[FU].append(dict(S[FU][0]))
    def m_sha(S, t): S[WS][2]['sha'] = 'fff0000'
    def m_gsha(S, t):
        for g in S[GA]:
            g['sha'] = 'fff0000'
    def m_gval(S, t): S[GA][0]['mse'] = '0.111'
    def m_g3(S, t): S[GA].append(dict(S[GA][0]))
    def m_seq(S, t): S[FU][1]['seq_len'] = '96'
    def m_drop(S, t): S[WS][0].pop('drop')
    def m_nan(S, t): S[FU][4]['mse'] = 'nan'
    def m_out(S, t):
        d = S[FU][0]; d['dir'] = d['dir'].replace('/flif-v1-ett-abl336b-full/', '/flif-v1-ett-abl336b-wo/'); os.makedirs(d['dir'], exist_ok=True)
    def m_cond(S, t): S[WS][0]['cond'] = POP

    def m_galias(S, t):
        g = S[GA][0]
        ref = [d for d in stored('flif-v1-ett-hd01-full336') if d['ds'] == 'ETTh1' and d['seed'] == '42'][0]['dir']
        shutil.rmtree(g['dir']); os.symlink(ref, g['dir'])

    def m_nalias(S, t):
        d = S[FU][0]
        ref = [x for x in stored('flif-v1-ett-hd01-full336') if x['ds'] == 'ETTm1' and x['seed'] == '42'][0]['dir']
        shutil.rmtree(d['dir']); os.symlink(ref, d['dir'])

    def m_gone(S, t): shutil.rmtree(S[WS][3]['dir'])

    case('SKIP line', m_skip, 'SKIP line')
    case('missing row', m_missing, 'missing')
    case('duplicate row', m_dup, 'duplicate row')
    case('second sha in a suite', m_sha, 'code versions')
    case('gate sha differs from the new suites', m_gsha, 'not at the gate sha')
    case('gate value differs', m_gval, 'differs from the stored run')
    case('third gate row', m_g3, 'want 2')
    case('wrong seq_len', m_seq, 'unexpected row')
    case('no dropout', m_drop, 'unexpected row')
    case('nan', m_nan, 'non-finite')
    case('run folder in another suite', m_out, 'outside the suite')
    case('w/o row with the pop cond', m_cond, 'unexpected row')
    case('G1 folder = symbolic link to the stored folder', m_galias, 'symbolic link')
    case('new folder = symbolic link to a stored folder', m_nalias, 'symbolic link')
    case('run folder missing on disk', m_gone, 'missing on disk')
    print(f'ALL PASS ({N[0]})')


if __name__ == '__main__':
    main()
