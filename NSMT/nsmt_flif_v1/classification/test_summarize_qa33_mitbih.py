"""MODI 2026-12-24 (qa33 / E35): tests of summarize_qa33_mitbih.py (nothing trained; CPU, seconds). Parts:
  1. comparisons on planted tables (pair / inter verdicts, bars, exact 4-corner and 2-corner rounding withholding, zero gaps);
  2. every label branch (rep, th1 / th2 cost, split, cost (H1), key (H2), reference (H3), K_ms activity);
  3. a fake result tree: the stored rows are the real committed raw.txt files (copied), the gates and the 30 new rows are planted; the
     unregistered build, a registered build with the code / artifact / weight checks stubbed, and every fail-closed stop on rows
     (missing / extra / duplicate rows, wrong tokens and order, fixed values, folders, stored content hashes, gates);
  4. the real 1-epoch smoke run folders (log/scratch-qa33-smoke-m, read only) and mutated copies (config.pt, KEYSIG, LIF buffers,
     finiteness, csv files, links, K_ms key activity, MAC);
  5. the weight list, the manifest digest, the code check helpers and the command line (outputs, no overwrite, registered folder);
  6. Codex BV fixes: row arithmetic (P1-2, incl. the BV example f1 0.99 / syn 1.00 on the K_m smoke row), DATA snapshot checks (P1-3),
     the re-evaluation json check (P1-1: swapped K_m / K_ms weights, an edited neuron_energy.csv rho, numeric and header cases), the
     effective verdict (P1-7), the MAC scope and failure order (P1-8), A9 / A10, seed concentration, wording;
  7. (optional, QA33_REEVAL_GPU=<gpu index>) reeval_qa33_mitbih.py itself on the smoke folders and on copies with swapped K_m / K_ms
     weights and an edited rho (each must stop).
The smoke folders were written before the data snapshot existed: their config.pt root_path is the main-checkout data folder (the same
two CSV files, sha256 = qa33_reg.MIT_CSV_SHA). The registered manifest holds the snapshot root_path; the smoke run-folder tests below
override that ONE key (J._MAN base F / D root_path -> the smoke value) and restore it afterwards; every other manifest key is checked.
Folder names, parameter counts, stored f1 values and MAC counts below are written out independently of the judge (copied from the
smoke folders / rows and the committed stored rows).
usage (classification folder): python test_summarize_qa33_mitbih.py
"""
import contextlib
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
from decimal import Decimal as Dc
from fractions import Fraction as Fr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_qa33_mitbih as J  # noqa: E402

SHA = 'abcdef123'
REAL_CLS = os.path.join(HERE, 'results')
SMOKE_RAW = os.path.join(HERE, 'results', 'scratch-qa33-smoke-m', 'raw.txt')
SMOKE_LOG = os.path.join(HERE, 'log', 'scratch-qa33-smoke-m')
S5 = ('42', '7', '2026', '123', '1024')
GM, ST = 'flif-v1-mitbih-qa33-repro', 'flif-v1-mitbih-qa33t'
# key -> (cond token, ht token, family, folder key tag)
COND = {'F1': ('rd_pop_lif_memd', '1', 'F', ''), 'F2': ('rd_pop_lif_memd', '2', 'F', ''), 'D1': ('spkall_lif', '1', 'D', ''),
        'D2': ('spkall_lif', '2', 'D', ''), 'Km': ('rd_pop_lif_memd_nkm', None, 'F', '_nkm'),
        'Kms': ('rd_pop_lif_memd_nkms', None, 'F', '_nkms'), 'F4': ('rd_pop_lif_memd', None, 'F', ''), 'D4': ('spkall_lif', None, 'D', '')}
REAL_BASE = {'F': 'seed{s}_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT{t}_nope_xaquery_ng1{k}_nresms_nalif_psi0.5_nromemd_wdx',
             'D': 'seed{s}_rec0_tau2.0_wmfull_ssaT{t}_nope_nalif_wdx'}
REAL_RUN = ('261224+{c}_lr0.01_v0_wdx{h}+seed{s}+model+myModel+keep_ratio+0.15+patch_size+32+time_num_layers+2+embed_dim+384'
            '+num_heads+8+alpha+{a}+mlp_ratios+1.0+epoch+30+lr+0.01+gating+attn')
PARAMS = {'F': '1083264', 'D': '904320'}
MAC = {'F1': '0.36', 'F2': '0.54', 'D1': '0.20', 'D2': '0.39', 'Km': '2.52', 'Kms': '2.52', 'F4': '0.92', 'D4': '0.78'}
F_STORED = dict(zip(S5, ('0.919580', '0.916718', '0.915101', '0.918246', '0.909957')))   # flif-v1-mitbih-rd / -qa15t (written out)
D_STORED = dict(zip(S5, ('0.914525', '0.912604', '0.908882', '0.908367', '0.907474')))   # flif-v1-mitbih-r1 / -qa15t (written out)
STORED_SUITES = (('flif-v1-mitbih-rd', 'rd_pop_lif_memd', ('42', '7', '2026')), ('flif-v1-mitbih-qa15t', 'rd_pop_lif_memd', ('123', '1024')),
                 ('flif-v1-mitbih-r1', 'spkall_lif', ('42', '7', '2026')), ('flif-v1-mitbih-qa15t', 'spkall_lif', ('123', '1024')))
FAILS, NPASS = [], [0]
TMP = tempfile.mkdtemp(prefix='qa33m_test_')


def ok(name, cond, msg=''):
    if cond:
        NPASS[0] += 1
    else:
        print(f'FAIL {name}  {msg}')
        FAILS.append(name)


def stops(fn, *a, **k):
    """the STOP message if fn stops (Stop), else None"""
    buf = io.StringIO()
    J._RAW.clear()
    try:
        with contextlib.redirect_stdout(buf):
            fn(*a, **k)
    except J.Stop:
        return buf.getvalue().strip().splitlines()[-1]
    return None


def quiet(fn, *a, **k):
    J._RAW.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def parse(ln):
    t = ln.split()
    return dict(x.split('=', 1) for x in t[1:])


def fmt(d):
    return 'RESULT ' + ' '.join(f'{k}={v}' for k, v in d.items())


def stored_rows():
    out = {}
    for suite, cond, seeds in STORED_SUITES:
        for ln in open(os.path.join(REAL_CLS, suite, 'raw.txt')):
            if not ln.strip():
                continue
            d = parse(ln)
            if d.get('cond') == cond and d.get('seed') in seeds and d.get('pe') == '0' and d.get('val') == '0' and 'patch' not in d:
                out[('F4' if cond.startswith('rd') else 'D4', d['seed'])] = d
    return out


STO = stored_rows()


def run_dir(log, suite, key, s):
    cond, ht, fam, nk = COND[key]
    return os.path.join(log, suite, 'MITBIH', '261224', REAL_RUN.format(c=cond, h=f'_ht{ht}' if ht else '', s=s, a='0.0' if fam == 'F' else '0.1'),
                        REAL_BASE[fam].format(s=s, t=ht or '4', k=nk))


def new_row(log, key, s, f1, e):
    """a planted row: the stored row of the family as template; the f1 change put on f1_3 (x 5, so f1 = mean(f1_i) still holds) and
    the totals = neuron + the planted syn energy (Codex BV P1-2 row arithmetic)"""
    cond, ht, fam, _ = COND[key]
    t = STO[('F4' if fam == 'F' else 'D4', s)]
    d = {}
    for k, v in t.items():
        d[k] = v
        if k == 'wdx' and ht:
            d['ht'] = ht
    d.update(cond=cond, seed=s, sha=SHA, time_s='2500', params=PARAMS[fam], f1=f1, syn_energy_uJ=e, dir=run_dir(log, ST, key, s))
    d['f1_3'] = f"{Dc(t['f1_3']) + 5 * (Dc(f1) - Dc(t['f1'])):.6f}"
    for kk in ('fft', 'direct'):
        d[f'total_{kk}_uJ'] = f"{Dc(t[f'neuron_model_{kk}_uJ']) + Dc(e):.6f}"
    return d


def gate_row(log, c):
    d = dict(STO[(c, '42')])
    d.update(time_s='999', sha=SHA, dir=run_dir(log, GM, c, '42'))
    return d


def add(x, y):
    return f'{Dc(x) + Dc(y):.6f}'


# planted scenario P1 (offsets of f1 against the stored F4 / D4 rows, energies)
P1 = {'F1': ('F4', '-0.007', '2.50'), 'F2': ('F4', '-0.002', '4.00'), 'D1': ('D4', '-0.001', '1.40'), 'D2': ('D4', '0', '3.00'),
      'Km': ('F4', '0.006', '13.60'), 'Kms': ('F4', '0.005', '13.31')}


def tree(plan=P1, name='t'):
    root = os.path.join(TMP, name)
    cls, log = os.path.join(root, 'results'), os.path.join(root, 'log')
    for suite in ('flif-v1-mitbih-rd', 'flif-v1-mitbih-r1', 'flif-v1-mitbih-qa15t'):
        os.makedirs(os.path.join(cls, suite), exist_ok=True)
        shutil.copy(os.path.join(REAL_CLS, suite, 'raw.txt'), os.path.join(cls, suite, 'raw.txt'))
    G = [gate_row(log, 'F4'), gate_row(log, 'D4')]
    N = [new_row(log, k, s, add(STO[(b, s)]['f1'], off), e) for k, (b, off, e) in plan.items() for s in S5]
    write(cls, GM, G)
    write(cls, ST, N)
    return root, cls, log, G, N


def write(cls, suite, rows, extra=()):
    os.makedirs(os.path.join(cls, suite), exist_ok=True)
    with open(os.path.join(cls, suite, 'raw.txt'), 'w') as f:
        for d in rows:
            f.write(fmt(d) + '\n')
        for ln in extra:
            f.write(ln + '\n')


def M_of(**conds):
    return {c: {s: {'f1': f, 'syn_energy_uJ': e} for s, f, e in zip(S5, fs, es)} for c, (fs, es) in conds.items()}


def rep5(x):
    return [x] * 5


# ============================================================== 1. comparisons on planted tables
ok('stored F f1 table', all(STO[('F4', s)]['f1'] == F_STORED[s] for s in S5))
ok('stored D f1 table', all(STO[('D4', s)]['f1'] == D_STORED[s] for s in S5))
ok('stored D aux 0.1 / F aux 0', all(STO[('D4', s)]['aux'] == '0.1' and STO[('F4', s)]['aux'] == '0' for s in S5))

J.FLAGS.clear()
M = M_of(A=(rep5('0.907000'), rep5('5.00')), B=(rep5('0.900000'), rep5('5.00')))
c = J.cmp_pair(M, 'A', 'B', 't')
ok('pair better', c['verdict'] == 'better' and c['status'] == 'better' and J.reading(c) == 'shown' and c['pos'] == 5, c)
ok('pair exact d', c['d_exact'] == ['7/10'] * 5 and c['mean_exact'] == '7/10', c['d_exact'])
ok('pair bar A pass at 1.0x', c['bar'] == 'pass' and c['bar_rev'] == 'below' and c['energy_x'] == 1.0)
c = J.cmp_pair(M, 'B', 'A', 't')
ok('pair worse -> reversed', c['verdict'] == 'worse' and J.reading(c) == 'reversed' and c['neg'] == 5)
M = M_of(A=(rep5('0.903000'), rep5('5.00')), B=(rep5('0.900000'), rep5('5.00')))
ok('bar only', J.reading(J.cmp_pair(M, 'A', 'B', 't')) == 'bar only')
ok('reverse bar only', J.reading(J.cmp_pair(M, 'B', 'A', 't')) == 'reverse bar only')
M = M_of(A=(rep5('0.903000'), rep5('8.00')), B=(rep5('0.900000'), rep5('5.00')))
ok('bar A below at 1.6x -> not shown', J.reading(J.cmp_pair(M, 'A', 'B', 't')) == 'not shown')
M = M_of(A=(['0.910000'] * 3 + ['0.898000'] * 2, rep5('5.00')), B=(rep5('0.900000'), rep5('5.00')))
c = J.cmp_pair(M, 'A', 'B', 't')
ok('3 of 5 seeds: no clear (mean 0.52)', c['verdict'] == 'no clear difference' and c['pos'] == 3 and abs(c['mean_d'] - 0.52) < 1e-12, c)
M = M_of(A=(['0.910000'] * 3 + ['0.900000'] * 2, rep5('5.00')), B=(rep5('0.900000'), rep5('5.00')))
c = J.cmp_pair(M, 'A', 'B', 't')
ok('zero gaps count for neither sign', c['pos'] == 3 and c['neg'] == 0 and c['nominal']['verdict'] == 'no clear difference', c)
ok('zero printed gaps have no sign within the rounding: a corner gives 5 / 5 -> withheld', c['status'] == 'withheld', c['rounding'])
M = M_of(A=(['0.907000'] * 4 + ['0.900000'], rep5('5.00')), B=(rep5('0.900000'), rep5('5.00')))
c = J.cmp_pair(M, 'A', 'B', 't')
ok('4 of 5 with a zero gap, mean 0.56 -> better', c['verdict'] == 'better' and c['pos'] == 4, c)
M = M_of(A=(rep5('0.900000'), rep5('5.00')), B=(rep5('0.900000'), rep5('5.00')))
c = J.cmp_pair(M, 'A', 'B', 't')
ok('all zero -> not shown', J.reading(c) == 'not shown' and c['pos'] == 0 and c['neg'] == 0 and c['rounding'] == 'stable', c)
# 4-corner withholding: verdict at the 0.5 boundary, bar at the 0.1 boundary, bar at the 1.5x energy boundary
J.FLAGS.clear()
M = M_of(A=(rep5('0.905000'), rep5('5.00')), B=(rep5('0.900000'), rep5('5.00')))
c = J.cmp_pair(M, 'A', 'B', 'W1')
ok('mean exactly 0.5 -> withheld', c['nominal']['verdict'] == 'better' and c['status'] == 'withheld' and c['verdict'] == 'withheld'
   and J.reading(c) == 'withheld' and 'verdict' in c['rounding'], c['rounding'])
ok('withheld: the effective bars are withheld too (P1-7)', c['bar'] == 'withheld' and c['bar_rev'] == 'withheld'
   and c['reading'] == 'withheld' and J.effective(c) == dict(verdict='withheld', reading='withheld', bar='withheld', bar_rev='withheld',
                                                              status='withheld'))
ok('withheld is flagged', any(x.startswith('W1') for x in J.FLAGS), J.FLAGS)
M = M_of(A=(rep5('0.901000'), rep5('5.00')), B=(rep5('0.900000'), rep5('5.00')))
c = J.cmp_pair(M, 'A', 'B', 'W2')
ok('mean exactly 0.1 -> bar withheld', c['status'] == 'withheld' and 'bar' in c['rounding'] and J.reading(c) == 'withheld', c['rounding'])
M = M_of(A=(rep5('0.903000'), rep5('1.50')), B=(rep5('0.900000'), rep5('1.00')))
c = J.cmp_pair(M, 'A', 'B', 'W3')
ok('energy exactly 1.5x -> bar withheld at an energy corner', c['nominal']['bar'] == 'pass' and c['bar'] == 'withheld'
   and c['status'] == 'withheld', c)
M = M_of(A=(rep5('0.903000'), rep5('1.49')), B=(rep5('0.900000'), rep5('1.00')))
ok('energy 1.49x: a corner (1.495 / 0.995) crosses 1.5 -> withheld', J.cmp_pair(M, 'A', 'B', 'W4')['status'] == 'withheld')
M = M_of(A=(rep5('0.903000'), rep5('1.48')), B=(rep5('0.900000'), rep5('1.00')))
ok('energy 1.48x stays stable', J.cmp_pair(M, 'A', 'B', 'W4b')['rounding'] == 'stable')
M = M_of(A=(rep5('0.904999'), rep5('5.00')), B=(rep5('0.900000'), rep5('5.00')))
c = J.cmp_pair(M, 'A', 'B', 'W5')
ok('mean 0.4999 (a corner reaches 0.5) -> withheld', c['nominal']['verdict'] == 'no clear difference' and c['status'] == 'withheld', c['status'])
M = M_of(A=(rep5('0.905001'), rep5('5.00')), B=(rep5('0.900000'), rep5('5.00')))
ok('mean 0.5001 (the lower corner is 0.5 exactly) is stable better', J.cmp_pair(M, 'A', 'B', 'W6')['status'] == 'better')
# Codex BV P1-7 example: F4 0.901000 / F1 0.900000, energies 7.00 / 6.00 -> mean +0.1 exactly: bar A flips at a corner
M = M_of(F4=(rep5('0.901000'), rep5('7.00')), F1=(rep5('0.900000'), rep5('6.00')))
c = J.cmp_pair(M, 'F4', 'F1', 'BV7')
r = J.th_cost_label(c, 'A1', 1, True)
ok('BV P1-7: the label text shows withheld bars, not "bar A pass"', 'bar A withheld' in r['text'] and 'bar A pass' not in r['text']
   and 'verdict withheld' in r['text'] and r['result'] == 'withheld (rounding boundary)', r['text'])
ok('BV P1-7: the table row shows withheld bars', J.crow('A1', c).count('withheld') == 4, J.crow('A1', c))
ok('BV P1-7: the json fields are the effective ones', c['bar'] == 'withheld' and c['nominal']['bar'] == 'pass')
# interactions
M = M_of(A=(rep5('0.910000'), rep5('5.00')), B=(rep5('0.900000'), rep5('5.00')), C=(rep5('0.902000'), rep5('5.00')),
         D=(rep5('0.900000'), rep5('5.00')))
c = J.cmp_inter(M, ('A', 'B'), ('C', 'D'), 'I1')
ok('inter shown', c['verdict'] == 'better' and J.reading(c) == 'shown' and c['d_exact'] == ['4/5'] * 5 and 'bar' not in c, c)
c = J.cmp_inter(M, ('C', 'D'), ('A', 'B'), 'I2')
ok('inter reversed', J.reading(c) == 'reversed')
M2 = M_of(A=(rep5('0.906000'), rep5('5.00')), B=(rep5('0.900000'), rep5('5.00')), C=(rep5('0.901000'), rep5('5.00')),
          D=(rep5('0.900000'), rep5('5.00')))
c = J.cmp_inter(M2, ('A', 'B'), ('C', 'D'), 'I3')
ok('inter exactly 0.5 -> withheld (2 corners, bound 0.0002)', c['status'] == 'withheld' and J.reading(c) == 'withheld' and c['bound'] == 0.0002, c)
M3 = M_of(A=(rep5('0.906003'), rep5('5.00')), B=(rep5('0.900000'), rep5('5.00')), C=(rep5('0.901000'), rep5('5.00')),
          D=(rep5('0.900000'), rep5('5.00')))
ok('inter 0.5003 stable', J.cmp_inter(M3, ('A', 'B'), ('C', 'D'), 'I4')['status'] == 'better')
M4 = M_of(A=(rep5('0.903000'), rep5('5.00')), B=(rep5('0.900000'), rep5('5.00')), C=(rep5('0.900000'), rep5('5.00')),
          D=(rep5('0.900000'), rep5('5.00')))
c = J.cmp_inter(M4, ('A', 'B'), ('C', 'D'), 'I5')
ok('inter: no bar reading (0.3 -> not shown)', J.reading(c) == 'not shown' and 'bar' not in c)
ok('exact(): 5 decimals refused', stops(J.exact, '0.91958', 'f1', 'x') is not None)
ok('exact(): energy with 1 decimal refused', stops(J.exact, '7.7', 'syn_energy_uJ', 'x') is not None)
ok('exact(): exponent refused', stops(J.exact, '1e-3', 'syn_energy_uJ', 'x') is not None)
ok('exact(): value', J.exact('0.919580', 'f1', 'x') == Fr(91958, 100000))

# ============================================================== 2. labels
J.FLAGS.clear()


def C_of(M, plan):
    return {g: (J.cmp_pair(M, x, y, g) if k == 'pair' else J.cmp_inter(M, x, y, g)) for g, k, x, y in plan}


def A1(f4, f1, e4, e1):
    M = M_of(F4=(rep5(f4), rep5(e4)), F1=(rep5(f1), rep5(e1)))
    return J.cmp_pair(M, 'F4', 'F1', 'A1')


r = J.th_cost_label(A1('0.902000', '0.900000', '7.00', '3.00'), 'A1', 1, True)
ok('th1 supported', r['result'] == 'supported' and 'not an equivalence' in r['text'] and 'bar A' in r['text'], r)
r = J.th_cost_label(A1('0.902000', '0.900000', '7.00', '3.00'), 'A1', 1, False)
ok('th1 withheld (MAC count)', r['result'] == 'withheld (MAC count)', r['result'])
r = J.th_cost_label(A1('0.902000', '0.900000', '7.00', '8.00'), 'A1', 1, True)
ok('th1 not supported (cost)', r['result'] == 'not supported (cost)', r['result'])
r = J.th_cost_label(A1('0.902000', '0.900000', '7.00', '7.00'), 'A1', 1, True)
ok('th1 equal energies -> withheld (cost)', r['result'] == 'withheld (cost)', r['result'])
r = J.th_cost_label(A1('0.902000', '0.900000', '7.01', '7.00'), 'A1', 1, True)
ok('th1 ratio < 1 but a corner at 1 -> withheld (cost)', r['result'] == 'withheld (cost)', r['result'])
r = J.th_cost_label(A1('0.902000', '0.900000', '7.03', '7.00'), 'A1', 1, True)
ok('th1 ratio < 1 at both corners -> supported', r['result'] == 'supported', r['result'])
r = J.th_cost_label(A1('0.908000', '0.900000', '7.00', '3.00'), 'A1', 1, True)
ok('th1 not supported (accuracy)', r['result'] == 'not supported (accuracy)', r['result'])
r = J.th_cost_label(A1('0.900000', '0.908000', '7.00', '3.00'), 'A1', 1, True)
ok('th1 supported when T_h 1 clearly more accurate (A1 worse is not a loss)', r['result'] == 'supported', r['result'])
r = J.th_cost_label(A1('0.905000', '0.900000', '7.00', '3.00'), 'A1', 1, True)
ok('th1 withheld (rounding boundary)', r['result'] == 'withheld (rounding boundary)', r['result'])
r = J.th_cost_label(A1('0.902000', '0.900000', '7.00', '3.00'), 'A2', 2, True)
ok('th2 wording', 'T_h 2' in r['text'] and r['result'] == 'supported')
for f4, f1, want in (('0.908000', '0.900000', 'shown'), ('0.900000', '0.908000', 'reversed'), ('0.902000', '0.900000', 'bar only'),
                     ('0.905000', '0.900000', 'withheld')):
    M = M_of(F4=(rep5(f4), rep5('5.00')), F1=(rep5(f1), rep5('5.00')), F2=(rep5('0.900000'), rep5('5.00')),
             D4=(rep5('0.900000'), rep5('5.00')), D1=(rep5('0.900000'), rep5('5.00')), D2=(rep5('0.900000'), rep5('5.00')))
    C = C_of(M, [x for x in J.REG.MIT_CMP if x[0].startswith('A')])
    r = J.rep_label(C)
    ok(f'rep_label {want}', r['result'] == want, r)
    if want == 'shown':
        ok('rep_label shown text', 'repetition helps F at the 5-seed rule' in r['text'])
    if want == 'bar only':
        ok('rep_label bar only text', 'adoption bar A passed only' in r['text'] and 'not an equivalence' in r['text'])
    if want == 'withheld':
        ok('rep_label withheld text', r['text'].startswith('withheld (rounding boundary)'))
for f1, want in (('0.908000', 'supported'), ('0.892000', 'against'), ('0.902000', 'not shown'), ('0.905000', 'withheld')):
    M = M_of(F4=(rep5('0.900000'), rep5('5.00')), F1=(rep5(f1), rep5('5.00')), F2=(rep5('0.900000'), rep5('5.00')),
             D4=(rep5('0.900000'), rep5('5.00')), D1=(rep5('0.900000'), rep5('5.00')), D2=(rep5('0.900000'), rep5('5.00')))
    C = C_of(M, [x for x in J.REG.MIT_CMP if x[0].startswith('A')])
    ok(f'split_label {want}', J.split_label(C)['result'] == want, J.split_label(C)['result'])


def H(f4, km, kms, e4='7.85', ekm='13.60', ekms='13.31'):
    M = M_of(F4=(rep5(f4), rep5(e4)), Km=(rep5(km), rep5(ekm)), Kms=(rep5(kms), rep5(ekms)))
    return C_of(M, [x for x in J.REG.MIT_CMP if x[0].startswith('H')])


C = H('0.901000', '0.902000', '0.902000')
ok('cost_label supported (H1 -0.1, F cheaper)', J.k_cost_label(C['H1'], True)['result'] == 'supported', J.k_cost_label(C['H1'], True))
ok('cost_label withheld (MAC count)', J.k_cost_label(C['H1'], False)['result'] == 'withheld (MAC count)')
C = H('0.900000', '0.908000', '0.908000')
ok('cost_label not supported (accuracy) when K_m clearly better', J.k_cost_label(C['H1'], True)['result'] == 'not supported (accuracy)')
C = H('0.908000', '0.900000', '0.900000')
ok('cost_label supported when F clearly better and cheaper', J.k_cost_label(C['H1'], True)['result'] == 'supported')
C = H('0.900000', '0.902000', '0.902000', e4='14.00')
ok('cost_label not supported (cost)', J.k_cost_label(C['H1'], True)['result'] == 'not supported (cost)')
C = H('0.900000', '0.905000', '0.905000')
ok('cost_label withheld (rounding boundary)', J.k_cost_label(C['H1'], True)['result'] == 'withheld (rounding boundary)')
ext = {('Kms', s): dict(k_fire_test=0.05) for s in S5}
act = J.k_activity(ext)
ok('K_ms activity pass', act['result'] == 'pass' and act['threshold'] == 0.001)
ext[('Kms', '2026')] = dict(k_fire_test=0.001)
ok('K_ms activity at exactly 0.001 passes', J.k_activity(ext)['result'] == 'pass')
ext[('Kms', '2026')] = dict(k_fire_test=0.000999)
bad = J.k_activity(ext)
ok('K_ms activity low in one seed', bad['result'] == 'low activity')
ext[('Kms', '2026')] = dict(k_fire_test=None)
ok('K_ms activity missing -> low', J.k_activity(ext)['result'] == 'low activity')
C = H('0.900000', '0.908000', '0.900000')
ok('key_label shown (K_m above K_ms)', J.key_label(C['H2'], act)['result'] == 'shown' and 'graded membrane key' in J.key_label(C['H2'], act)['text'])
ok('key_label withheld (low activity)', J.key_label(C['H2'], bad)['result'] == 'withheld (low activity)')
ok('reference_label withheld (low activity)', J.ref_label(C['H3'], bad)['result'] == 'withheld (low activity)')
ok('reference_label not shown', J.ref_label(C['H3'], act)['result'] == 'not shown', J.ref_label(C['H3'], act)['result'])
C = H('0.900000', '0.900000', '0.908000')
ok('key_label reversed (K_ms above K_m)', J.key_label(C['H2'], act)['result'] == 'reversed')
ok('reference_label reversed (K_ms above F)', J.ref_label(C['H3'], act)['result'] == 'reversed')
ok('mac_ok', J.mac_ok({('F1', s): dict(mac='0.36') for s in S5}, 'F1') and not J.mac_ok({('F1', s): dict(mac='0.37') for s in S5}, 'F1'))
ok('registered MAC table', J.MAC_REG == MAC, J.MAC_REG)
# Codex BV P1-8: MAC scope and the order when several conditions fail
EXT_OK = {(c, s): dict(mac=MAC[c]) for c in ('F1', 'F2', 'Km', 'Kms') for s in S5}
RUNS_OK = {'gateF seed 42': dict(mac='0.92'), 'gateD seed 42': dict(mac='0.78')}
ok('mac_scope all ok', J.mac_scope(EXT_OK, RUNS_OK) == dict(th1=True, th2=True, cost=True))
ok('mac_scope: the F4 gate run counts for th1 and th2', J.mac_scope(EXT_OK, {'gateF seed 42': dict(mac='0.93')}) == dict(th1=False, th2=False, cost=True))
ok('mac_scope: a K_ms run counts for the H1 cost label', J.mac_scope({**EXT_OK, ('Kms', '123'): dict(mac='2.53')}, RUNS_OK)
   == dict(th1=True, th2=True, cost=False))
ok('mac_scope: an F2 run counts for th2 only', J.mac_scope({**EXT_OK, ('F2', '7'): dict(mac='0.55')}, RUNS_OK)
   == dict(th1=True, th2=False, cost=True))
r = J.th_cost_label(A1('0.908000', '0.900000', '7.00', '3.00'), 'A1', 1, False)
ok('order: accuracy before MAC count', r['result'] == 'not supported (accuracy)', r['result'])
r = J.th_cost_label(A1('0.905000', '0.900000', '7.00', '3.00'), 'A1', 1, False)
ok('order: rounding before accuracy / MAC', r['result'] == 'withheld (rounding boundary)', r['result'])
r = J.th_cost_label(A1('0.902000', '0.900000', '7.00', '8.00'), 'A1', 1, False)
ok('order: MAC count before cost', r['result'] == 'withheld (MAC count)' and 'F4 reproduction-gate run' in r['text'], r)
C = H('0.901000', '0.902000', '0.902000')
r = J.k_cost_label(C['H1'], False)
ok('cost_label MAC note names K_m and K_ms', r['result'] == 'withheld (MAC count)' and 'K_m or K_ms run' in r['text'], r['text'])
# both rho sources (Codex BV P1-1)
ext = {('Kms', s): dict(k_fire_test=0.05, k_fire_reeval=0.05) for s in S5}
a2 = J.k_activity(ext)
ok('K_ms activity: both sources pass', a2['result'] == 'pass' and a2['per_seed_reeval'] == {s: 0.05 for s in S5} and 're-evaluation' in a2['sources'])
ext[('Kms', '42')] = dict(k_fire_test=0.05, k_fire_reeval=0.0005)
ok('K_ms activity: a low re-evaluated rho -> low activity', J.k_activity(ext)['result'] == 'low activity')
ext[('Kms', '42')] = dict(k_fire_test=0.0005, k_fire_reeval=0.05)
ok('K_ms activity: a low csv rho -> low activity', J.k_activity(ext)['result'] == 'low activity')
# wording (Codex BV P2)
C = H('0.900000', '0.900000', '0.900000')
r = J.key_label(C['H2'], act)
ok('key_label: "a key current produced the same way (separately trained models)"', 'a key current produced the same way' in r['text']
   and 'separately trained' in r['text'] and 'the same key current' not in r['text'], r['text'])
M = M_of(F4=(rep5('0.900000'), rep5('5.00')), F1=(rep5('0.908000'), rep5('5.00')), F2=(rep5('0.900000'), rep5('5.00')),
         D4=(rep5('0.900000'), rep5('5.00')), D1=(rep5('0.900000'), rep5('5.00')), D2=(rep5('0.900000'), rep5('5.00')))
C = C_of(M, [x for x in J.REG.MIT_CMP + J.REG.CMP_AUX if x[0].startswith('A')])
r = J.split_label(C)
ok('split_label supported text: A1 scope', r['result'] == 'supported' and 'A1 only compares F at T_h 4 and 1 under this protocol' in r['text']
   and 'that is A1' not in r['text'], r['text'])
ok('A9 = F2 - F1 (direct), A10 = D2 - D1', C['A9']['name'] == 'F2 - F1' and C['A9']['d_exact'] == ['-4/5'] * 5 and C['A9']['reading'] == 'reversed'
   and C['A10']['name'] == 'D2 - D1' and C['A10']['reading'] == 'not shown')
ok('rep_label carries A9 / A10 beside', 'A9 F2 - F1' in J.rep_label(C)['text'] and 'A10 D2 - D1' in J.rep_label(C)['text'])
# seed concentration (report only)
for dd, want in (([1, 1, 1, 1, 1], 0.4), ([0, 0, 0, 1, 1], 1.0), ([1, -1, 1, 1, 0], 1 / 2), ([2, 2, -1, -1, -1], -2.0), ([1, -1, 0, 0, 0], None)):
    sc = J.seed_conc(dict(d_exact=[str(x) for x in dd]))
    ok(f'seed concentration {dd}', sc['value'] == want and (want is not None or sc['text'].startswith('NA')), sc)

# ============================================================== 3. the fake result tree
root, cls, log, G, N = tree()
o, mf = quiet(J.build, cls, SHA, check_code=False, check_art=False)
ok('unregistered build: no label', o['registered_reading'] is False and all(v['result'].startswith('none') for v in o['labels'].values()))
ok('unregistered build: no manifest', mf is None)
want_read = dict(A1='shown', A2='not shown', A3='not shown', A4='not shown', A5='not shown', A6='bar only', A7='reversed', A8='not shown',
                 H1='reversed', H2='withheld', H3='withheld', A9='withheld', A10='not shown')
ok('P1 readings', o['readings'] == want_read, o['readings'])
ok('P1 verdicts', o['verdicts'] == dict(A1='better', A2='no clear difference', A3='no clear difference', A4='no clear difference',
                                        A5='no clear difference', A6='no clear difference', A7='worse', A8='no clear difference',
                                        H1='worse', H2='withheld', H3='withheld', A9='withheld', A10='no clear difference'), o['verdicts'])
ok('P1 comparison order = MIT_CMP + CMP_AUX', list(o['comparisons']) == [x[0] for x in J.REG.MIT_CMP] + ['A9', 'A10'])
ok('P1 A9 at +0.5 exactly: nominal better, effective withheld', o['comparisons']['A9']['nominal']['verdict'] == 'better'
   and o['comparisons']['A9']['bar'] == 'withheld')
ok('P1 seed concentration in the report', set(o['report_only']['seed_concentration']) == {'H2', 'H3'})
ok('P1 energy-to-twin corners', len(o['report_only']['energy_to_twin']['F1 / F4']['corners']) == 2)
ok('P1 A1 d', o['comparisons']['A1']['d_exact'] == ['7/10'] * 5)
fg = {s: Fr(F_STORED[s]) - Fr(D_STORED[s]) for s in S5}
ok('P1 A5 d (independent)', o['comparisons']['A5']['d_exact'] == [str(100 * fg[s] - Fr(6, 10)) for s in S5], o['comparisons']['A5']['d_exact'])
ok('P1 A6 bar A at 4.00 / 3.00', o['comparisons']['A6']['bar'] == 'pass' and abs(o['comparisons']['A6']['energy_x'] - 4 / 3) < 1e-12)
ok('P1 H2 at 0.1 exactly -> withheld flag', any(x.startswith('H2') for x in o['rounding_flags']), o['rounding_flags'])
ok('P1 energy to twin F1 / F4', abs(o['report_only']['energy_to_twin']['F1 / F4']['energy_x'] - 2.5 / 7.85) < 1e-12)
ok('P1 cells', o['cells']['F4']['f1_per_seed'] == [float(F_STORED[s]) for s in S5] and o['cells']['D4']['rho_neo'] is None)
ok('gates', set(o['gates']) == {'gateF', 'gateD'} and o['gates']['gateD']['stored_sha'] == '546d16ba5')
md = J.markdown(o)
ok('markdown renders (not registered)', 'NOT a registered reading' in md and '| A7 (F1 - D1) - (F4 - D4) |' in md)


def stub_run(k_low=None, mac_bad=None):
    def rc(d, key, s, root, epoch=None):
        c = J.GATES[key][0] if key in J.GATES else key
        k = None if c == 'Km' else (0.0005 if (key, s) == k_low else 0.05)
        mac = '9.99' if (key, s) == mac_bad else MAC[c]
        return dict(mac=mac, ac='1.00', k_fire_test=k, rho={}, files={f_: 'h' for f_ in J.RUN_FILES}, dir=d['dir'],
                    result={k_: d[k_] for k_ in ('f1', 'overall_acc')})
    return rc


SAVE = (J.registered_code, J.run_check, J.weights_check, J.reeval_check, J.data_check)


def stub_reeval(re_low=None):
    def f(path, runs, L, sha, root):
        for lab, r in runs.items():
            r['k_fire_reeval'] = 0.0005 if lab == re_low else r['k_fire_test']
        return dict(sha256='0' * 64, runs=len(runs), max_dev=dict(f1=0., f1_cls=0., rho=0.))
    return f


def reg_build(re_low=None, **kw):
    J.registered_code = lambda sha: True
    J.run_check = stub_run(**kw)
    J.weights_check = lambda path, runs, root: (dict(files=329, mit_files=5 * len(runs), sha256='0' * 64), {})
    J.reeval_check = stub_reeval(re_low)
    J.data_check = lambda p: dict(path=p, csv_sha256={}, read_only=True)
    try:
        return quiet(J.build, cls, SHA, check_code=True, check_art=True, weights='w', log=log, data=J.REG.MIT_DATA, reeval='r')
    finally:
        J.registered_code, J.run_check, J.weights_check, J.reeval_check, J.data_check = SAVE


o, mf = reg_build()
L = {k: v['result'] for k, v in o['labels'].items()}
ok('registered build (stubbed checks)', o['registered_reading'] is True and o['registration']['artifacts'] == 32 and len(mf['runs']) == 32)
ok('P1 labels', L == dict(rep_label='shown', th1_cost_label='not supported (accuracy)', th2_cost_label='supported', split_label='against',
                          cost_label='not supported (accuracy)', key_label='withheld', reference_label='withheld'), L)
ok('P1 key_label text: rounding', o['labels']['key_label']['text'].startswith('withheld (rounding boundary)'))
ok('P1 K_ms activity pass', o['kms_activity']['result'] == 'pass')
ok('registered markdown', 'registered reading' in J.markdown(o) and '## registered labels' in J.markdown(o))
o, _ = reg_build(k_low=('Kms', '7'))
ok('low K_ms activity withholds H2 / H3 only', o['labels']['key_label']['result'] == 'withheld (low activity)'
   and o['labels']['reference_label']['result'] == 'withheld (low activity)' and o['labels']['th2_cost_label']['result'] == 'supported')
o, _ = reg_build(re_low='Kms seed 2026')
ok('low re-evaluated K_ms rho withholds H2 / H3', o['labels']['key_label']['result'] == 'withheld (low activity)'
   and o['kms_activity']['per_seed_reeval']['2026'] == 0.0005)
o, _ = reg_build(mac_bad=('F2', '1024'))
ok('F2 MAC mismatch -> th2 withheld (MAC count)', o['labels']['th2_cost_label']['result'] == 'withheld (MAC count)')
o, _ = reg_build(mac_bad=('gateF', '42'))
ok('F4 gate MAC mismatch -> th1 not supported (accuracy) stays first, th2 withheld (MAC count)',
   o['labels']['th1_cost_label']['result'] == 'not supported (accuracy)' and o['labels']['th2_cost_label']['result'] == 'withheld (MAC count)')
o, _ = reg_build(mac_bad=('Kms', '123'))
ok('K_ms MAC mismatch -> H1 cost label: accuracy first (P1 K_m clearly better)', o['labels']['cost_label']['result'] == 'not supported (accuracy)')
ok('registered build needs --weights', stops(J.build, cls, SHA, check_code=False, check_art=True, weights=None, log=log) is not None)
SV = J.registered_code
J.registered_code = lambda sha: True
try:
    ok('registered build needs --data and --reeval', stops(J.build, cls, SHA, check_code=True, check_art=True, weights='w', log=log) is not None
       and stops(J.build, cls, SHA, check_code=True, check_art=True, weights='w', log=log, data=J.REG.MIT_DATA) is not None)
finally:
    J.registered_code = SV
# P2: th1 supported, split supported, cost supported, key / reference readable
P2 = {'F1': ('F4', '-0.001', '2.50'), 'F2': ('F4', '-0.002', '4.00'), 'D1': ('D4', '-0.008', '1.40'), 'D2': ('D4', '0', '3.00'),
      'Km': ('F4', '0.001', '13.60'), 'Kms': ('F4', '-0.006', '13.31')}
root2, cls2, log2, _, _ = tree(P2, 't2')
cls_save = cls
cls, log = cls2, log2
o, _ = reg_build()
cls, log = cls_save, os.path.join(root, 'log')
L = {k: v['result'] for k, v in o['labels'].items()}
ok('P2 labels', L == dict(rep_label='not shown', th1_cost_label='supported', th2_cost_label='supported', split_label='supported',
                          cost_label='supported', key_label='shown', reference_label='shown'), L)
cls, log = cls2, log2
o, _ = reg_build(mac_bad=('Kms', '123'))
ok('P2 + a K_ms MAC mismatch -> cost_label withheld (MAC count)', o['labels']['cost_label']['result'] == 'withheld (MAC count)')
o, _ = reg_build(mac_bad=('gateF', '42'))
ok('P2 + the F4 gate MAC mismatch -> th1 and th2 withheld (MAC count)', o['labels']['th1_cost_label']['result'] == 'withheld (MAC count)'
   and o['labels']['th2_cost_label']['result'] == 'withheld (MAC count)')
cls, log = cls_save, os.path.join(root, 'log')

# fail-closed on rows (each on a fresh copy of the P1 tree)


def bad_tree(name, edit_main=None, edit_gate=None, extra_main=(), edit_stored=None):
    r_, c_, l_, G_, N_ = tree(P1, name)
    if edit_main:
        N_ = edit_main([dict(x) for x in N_])
    if edit_gate:
        G_ = edit_gate([dict(x) for x in G_])
    write(c_, ST, N_, extra_main)
    write(c_, GM, G_)
    if edit_stored:
        p = os.path.join(c_, edit_stored[0], 'raw.txt')
        t = open(p).read()
        assert edit_stored[1] in t
        open(p, 'w').write(t.replace(edit_stored[1], edit_stored[2], 1))
    return stops(J.build, c_, SHA, check_code=False, check_art=False)


def reorder_ht(rows):
    d = rows[0]
    v = d.pop('ht')
    d['ht'] = v
    return rows


def set_(i, **kv):
    def f(rows):
        rows[i].update(kv)
        return rows
    return f


def ins_after(i, after, k, v):
    def f(rows):
        d = rows[i]
        out = {}
        for kk, vv in d.items():
            out[kk] = vv
            if kk == after:
                out[k] = v
        rows[i] = out
        return rows
    return f


F1_0 = 0                                              # rows[0] = F1 seed 42; rows[5] = F2 seed 42; rows[10] = D1; rows[20] = Km; rows[25] = Kms
CASES = [
    ('missing row', dict(edit_main=lambda r: r[1:])),
    ('duplicate row', dict(edit_main=lambda r: r + [dict(r[0])])),
    ('extra seed', dict(edit_main=lambda r: r + [dict(r[0], seed='99')])),
    ('non-RESULT line', dict(extra_main=('hello world',))),
    ('token without value', dict(extra_main=(fmt(N[0]) + ' x=',))),
    ('ht=3', dict(edit_main=set_(0, ht='3'))),
    ('ht=4 token', dict(edit_main=ins_after(20, 'wdx', 'ht', '4'))),
    ('Km with ht=1', dict(edit_main=ins_after(20, 'wdx', 'ht', '1'))),
    ('ht in the wrong place', dict(edit_main=reorder_ht)),
    ('F4 row in the main suite', dict(edit_main=lambda r: r + [dict(STO[('F4', '42')], sha=SHA)])),
    ('extra option token (patch)', dict(edit_main=ins_after(0, 'wdx', 'patch', '32'))),
    ('val_f1 token', dict(edit_main=ins_after(0, 'aux', 'val_f1', '0.9'))),
    ('D aux 0', dict(edit_main=set_(10, aux='0'))),
    ('F aux 0.1', dict(edit_main=set_(0, aux='0.1'))),
    ('alpha 0.1', dict(edit_main=set_(0, alpha='0.1'))),
    ('params', dict(edit_main=set_(0, params='1083265'))),
    ('sha', dict(edit_main=set_(0, sha='1234567'))),
    ('f1 5 decimals', dict(edit_main=set_(0, f1='0.91258'))),
    ('energy 3 decimals', dict(edit_main=set_(0, syn_energy_uJ='2.500'))),
    ('rho_neo of D', dict(edit_main=set_(10, rho_neo='0.01'))),
    ('f1 > 1', dict(edit_main=set_(0, f1='1.200000'))),
    ('epochs 29', dict(edit_main=set_(0, epochs='29', epochs_run='29'))),
    ('folder T_h', dict(edit_main=lambda r: set_(0, dir=r[0]['dir'].replace('xaT1', 'xaT4'))(r))),
    ('folder suite', dict(edit_main=lambda r: set_(0, dir=r[0]['dir'].replace(ST, 'other'))(r))),
    ('folder K tag', dict(edit_main=lambda r: set_(20, dir=r[20]['dir'].replace('_nkm_', '_'))(r))),
    ('folder parent epoch', dict(edit_main=lambda r: set_(0, dir=r[0]['dir'].replace('+epoch+30+', '+epoch+29+'))(r))),
    ('gate f1 differs', dict(edit_gate=set_(0, f1='0.919581'))),
    ('gate sha', dict(edit_gate=set_(1, sha='1234567'))),
    ('gate seed 7', dict(edit_gate=set_(0, seed='7'))),
    ('gate extra row', dict(edit_gate=lambda g: g + [dict(g[0])])),
    ('gate missing D', dict(edit_gate=lambda g: g[:1])),
    ('gate folder', dict(edit_gate=lambda g: set_(0, dir=g[0]['dir'].replace(GM, ST))(g))),
    ('stored row changed (time_s)', dict(edit_stored=('flif-v1-mitbih-r1', 'time_s=606 ', 'time_s=607 '))),
    ('stored row changed (f1)', dict(edit_stored=('flif-v1-mitbih-rd', 'f1=0.919580 ', 'f1=0.919581 '))),
]
for i, (name, kw) in enumerate(CASES):
    ok(f'stop: {name}', bad_tree(f'b{i}', **kw) is not None, 'no stop')
ok('a mutation-free copy builds', bad_tree('b_ok') is None)

# ============================================================== 4. real smoke folders and mutated copies
smoke = {}
for ln in open(SMOKE_RAW):
    if ln.strip():
        d = parse(ln)
        k = [x for x in J.NEWC + J.STOREDC if J.match(d, x, epochs='1')]
        smoke[{'F4': 'gateF', 'D4': 'gateD'}.get(k[0], k[0]) if len(k) == 1 else None] = d
ok('smoke rows: the 8 registered keys', set(smoke) == set(J.NEWC) | {'gateF', 'gateD'}, sorted(map(str, smoke)))
import torch  # noqa: E402
# the ONE stated override (see the docstring): the smoke folders predate the snapshot; their root_path is the main-checkout folder
SNAP_ROOT = quiet(J.manifest)['base']['F']['root_path']
ok('the registered manifest holds the snapshot root_path', SNAP_ROOT == J.REG.MIT_DATA == quiet(J.manifest)['base']['D']['root_path'])
SMOKE_ROOT = torch.load(os.path.join(smoke['Kms']['dir'], 'model_state', 'config.pt'), map_location='cpu')['root_path']
ok('smoke root_path is the pre-snapshot data folder', SMOKE_ROOT != SNAP_ROOT and SMOKE_ROOT.endswith('/ECG/data'), SMOKE_ROOT)
msg = stops(J.run_check, smoke['Kms'], 'Kms', '42', SMOKE_LOG, epoch=1)
ok('without the override the smoke config stops on root_path only', msg is not None and 'root_path' in msg, msg)


def smoke_root(on):
    for f_ in ('F', 'D'):
        J._MAN['base'][f_]['root_path'] = SMOKE_ROOT if on else SNAP_ROOT


smoke_root(True)
for key, d in sorted(smoke.items()):
    c = J.GATES[key][0] if key in J.GATES else key
    msg = stops(J.check_row, d, c, key, epochs='1')
    ok(f'smoke {key}: row', msg is None, msg)
    ok(f'smoke {key}: folder', J.folder_exact(d, c, 'scratch-qa33-smoke-m', '42', epochs=1))
    out = {}
    msg = stops(lambda: out.update(J.run_check(d, key, '42', SMOKE_LOG, epoch=1)))
    ok(f'smoke {key}: run folder', msg is None, msg)
    ok(f'smoke {key}: MAC = registered', out.get('mac') == MAC[c], out.get('mac'))
    ok(f'smoke {key}: key LIF', (out.get('k_fire_test') is None) == (c == 'Km'), out.get('k_fire_test'))
    ok(f'smoke {key}: the five listed files hashed', sorted(out.get('files', {})) == sorted(J.RUN_FILES)
       and all(out['files'][f_] == hashlib.sha256(open(os.path.join(d['dir'], f_), 'rb').read()).hexdigest() for f_ in J.RUN_FILES))
ok('smoke: run_check refuses the 30-epoch default', stops(J.run_check, smoke['Kms'], 'Kms', '42', SMOKE_LOG) is not None)
ok('smoke: run_check refuses another condition', stops(J.run_check, smoke['Kms'], 'Km', '42', SMOKE_LOG, epoch=1) is not None)
ok('smoke: run_check refuses another root', stops(J.run_check, smoke['Kms'], 'Kms', '42', os.path.join(HERE, 'log', 'other'), epoch=1) is not None)


def copy_run(key, name):
    d = dict(smoke[key])
    src = d['dir']
    q = src.split('/')
    lr = os.path.join(TMP, name, 'log', 'sx')
    dst = os.path.join(lr, 'MITBIH', q[-3], q[-2], q[-1])
    shutil.copytree(src, dst, symlinks=True)
    cp = os.path.join(dst, 'model_state', 'config.pt')
    cfg = torch.load(cp, map_location='cpu')
    cfg.update(save_result_path=dst, save_log_path=dst + '/log', save_model_state_path=dst + '/model_state')
    torch.save(cfg, cp)
    d['dir'] = dst
    return d, lr, dst


def csv_edit(p, col, val, row=-1, sep=', '):
    L = [ln.rstrip('\n') for ln in open(p) if ln.strip()]
    h = [x.strip() for x in L[0].split(',')]
    r = [x.strip() for x in L[row].split(',')]
    r[h.index(col)] = val
    L[row if row >= 0 else len(L) + row] = sep.join(r)
    open(p, 'w').write('\n'.join(L) + '\n')


d0, lr0, dst0 = copy_run('Kms', 'm_ok')
ok('copied Kms run passes', stops(J.run_check, d0, 'Kms', '42', lr0, epoch=1) is None)


def mut(name, key, fn, expect_stop=True):
    d, lr, dst = copy_run(key, name)
    fn(d, dst)
    out = {}
    msg = stops(lambda: out.update(J.run_check(d, key, '42', lr, epoch=1)))
    ok(f'mutation {name}: {"stop" if expect_stop else "no stop"}', (msg is not None) == expect_stop, msg)
    return out


def cfg_set(**kv):
    def f(d, dst):
        p = os.path.join(dst, 'model_state', 'config.pt')
        c = torch.load(p, map_location='cpu')
        for k, v in kv.items():
            if v is KeyError:
                c.pop(k)
            else:
                c[k] = v
        torch.save(c, p)
    return f


def sd_edit(fn):
    def f(d, dst):
        p = os.path.join(dst, 'model_state', 'best+model.pt')
        sd = torch.load(p, map_location='cpu')
        fn(sd)
        torch.save(sd, p)
    return f


mut('cfg neo_key_mem graded', 'Kms', cfg_set(neo_key_mem='graded'))
mut('cfg hippo_T float', 'Kms', cfg_set(hippo_T=4.0))
mut('cfg extra key', 'Kms', cfg_set(extra_key=1))
mut('cfg missing key', 'Kms', cfg_set(lr=KeyError))
mut('cfg root_path', 'Kms', cfg_set(root_path='/elsewhere'))
mut('cfg seed', 'Kms', cfg_set(seed=7))
mut('cfg model_params', 'Kms', cfg_set(model_params=1083265))
mut('cfg save path', 'Kms', cfg_set(save_log_path='/x/log'))
mut('cfg attn_causal 1', 'gateD', cfg_set(attn_causal=1))
mut('cfg aux alpha 0.0 on D', 'gateD', cfg_set(alpha=0.0))
mut('KEYSIG: extra tensor', 'Kms', sd_edit(lambda sd: sd.__setitem__('extra.weight', torch.zeros(1))))
mut('KEYSIG: dtype', 'Kms', sd_edit(lambda sd: sd.__setitem__('encoding.emb_lif.neuron.tau', sd['encoding.emb_lif.neuron.tau'].double())))
mut('hippocampus LIF b changed', 'Kms', sd_edit(lambda sd: sd['encoding.emb_lif.neuron.b'].mul_(0.5)))
mut('hippocampus LIF tau changed', 'gateD', sd_edit(lambda sd: sd['data_block.0.ssa.q_lif.neuron.tau'].add_(1.0)))
mut('non-finite weight', 'Kms', sd_edit(lambda sd: sd[next(k for k in sorted(sd) if k.endswith('.weight') and sd[k].numel() > 1)].view(-1)[0].fill_(float('nan'))))
mut('final+result f1', 'Kms', lambda d, dst: csv_edit(os.path.join(dst, 'log', 'final+result.csv'), 'f1', '0.111111'))
mut('final+result energy', 'Kms', lambda d, dst: csv_edit(os.path.join(dst, 'log', 'final+result.csv'), 'energy', '1.00 uJ'))
mut('final+result n_spiking_layers', 'Kms', lambda d, dst: csv_edit(os.path.join(dst, 'log', 'final+result.csv'), 'n_spiking_layers', '9'))
mut('final+result MACop form', 'Kms', lambda d, dst: csv_edit(os.path.join(dst, 'log', 'final+result.csv'), 'MACop', '2.5 M Ops'))
mut('final+result ACop form', 'Kms', lambda d, dst: csv_edit(os.path.join(dst, 'log', 'final+result.csv'), 'ACop', '1.9 M Ops'))
mut('P1-2: syn != 0.9 ACop + 4.6 MACop (ACop 3.93)', 'Kms', lambda d, dst: csv_edit(os.path.join(dst, 'log', 'final+result.csv'), 'ACop', '3.93 M Ops'))
mut('P1-2: best_log non-finite train_loss', 'Kms', lambda d, dst: csv_edit(os.path.join(dst, 'log', 'best_log_0.csv'), 'train_loss', 'nan', sep=','))
mut('P1-2: best_log non-numeric val_mse', 'Kms', lambda d, dst: csv_edit(os.path.join(dst, 'log', 'best_log_0.csv'), 'val_mse', 'x', sep=','))
mut('final+result MACop value alone (syn no longer 0.9 AC + 4.6 MAC)', 'Kms',
    lambda d, dst: csv_edit(os.path.join(dst, 'log', 'final+result.csv'), 'MACop', '2.53 M Ops'))
out = mut('final+result MACop 2.53 with ACop 1.86 (syn 13.312 within the rounding of 13.31)', 'Kms',
          lambda d, dst: (csv_edit(os.path.join(dst, 'log', 'final+result.csv'), 'MACop', '2.53 M Ops'),
                          csv_edit(os.path.join(dst, 'log', 'final+result.csv'), 'ACop', '1.86 M Ops')), expect_stop=False)
ok('MAC read as written (2.53 -> mac_ok false)', out.get('mac') == '2.53' and out.get('ac') == '1.86', out)
mut('best_log last val_f1', 'Kms', lambda d, dst: csv_edit(os.path.join(dst, 'log', 'best_log_0.csv'), 'val_f1', '0.1', sep=','))
mut('best_log header', 'Kms', lambda d, dst: open(os.path.join(dst, 'log', 'best_log_0.csv'), 'w').write(
    'epoch,train_loss\n0,1\n'))
mut('neuron_energy module dropped', 'Kms', lambda d, dst: open(os.path.join(dst, 'log', 'neuron_energy.csv'), 'w').write(
    ''.join(ln for ln in open(os.path.join(smoke['Kms']['dir'], 'log', 'neuron_energy.csv')) if 'k_lif' not in ln)))
out = mut('neuron_energy k_lif rho low', 'Kms', lambda d, dst: csv_edit(
    os.path.join(dst, 'log', 'neuron_energy.csv'), 'rho', '0.0005', row=3, sep=','), expect_stop=False)
ok('K_ms key LIF rho read (0.0005)', out.get('k_fire_test') == 0.0005, out.get('k_fire_test'))
ok('K_ms activity from a low rho -> low activity',
   J.k_activity({('Kms', s): dict(k_fire_test=(0.0005 if s == '7' else 0.05)) for s in S5})['result'] == 'low activity')
mut('linked config.pt', 'Kms', lambda d, dst: (os.remove(os.path.join(dst, 'model_state', 'config.pt')),
                                               os.symlink(os.path.join(smoke['Kms']['dir'], 'model_state', 'config.pt'),
                                                          os.path.join(dst, 'model_state', 'config.pt'))))
mut('missing best+model.pt', 'Kms', lambda d, dst: os.remove(os.path.join(dst, 'model_state', 'best+model.pt')))
mut('linked final+result.csv', 'Kms', lambda d, dst: (os.remove(os.path.join(dst, 'log', 'final+result.csv')),
                                                      os.symlink(os.path.join(smoke['Kms']['dir'], 'log', 'final+result.csv'),
                                                                 os.path.join(dst, 'log', 'final+result.csv'))))
mut('linked neuron_energy.csv', 'Kms', lambda d, dst: (os.remove(os.path.join(dst, 'log', 'neuron_energy.csv')),
                                                       os.symlink(os.path.join(smoke['Kms']['dir'], 'log', 'neuron_energy.csv'),
                                                                  os.path.join(dst, 'log', 'neuron_energy.csv'))))

# ============================================================== 6a. Codex BV P1-2 row arithmetic (smoke and stored rows)
km = dict(smoke['Km'])
ok('BV example base: the K_m smoke row passes', stops(J.check_row, km, 'Km', 'Km', epochs='1') is None)
msg = stops(J.check_row, dict(km, f1='0.990000'), 'Km', 'Km', epochs='1')
ok('BV example: K_m smoke row f1 0.99 -> stop (mean of f1_i 0.6054596)', msg is not None and 'mean of f1_0' in msg, msg)
msg = stops(J.check_row, dict(km, syn_energy_uJ='1.00'), 'Km', 'Km', epochs='1')
ok('BV example: K_m smoke row syn 1.00 -> stop (total - neuron 13.603042)', msg is not None and 'total_fft_uJ' in msg, msg)
for k_, v_ in (('average_acc', '0.700000'), ('sensitivity', '0.700000'), ('total_direct_uJ', '20.000000'), ('f1_2', '0.500000'),
               ('acc4', '0.100000'), ('f1', '0.605462'), ('f1_0', '0.9')):
    ok(f'row arithmetic: {k_}={v_} stops', stops(J.check_row, dict(km, **{k_: v_}), 'Km', 'Km', epochs='1') is not None)
ok('row arithmetic: f1 one unit off (0.605461; the mean 0.6054596 prints as 0.605460) stops',
   stops(J.check_row, dict(km, f1='0.605461'), 'Km', 'Km', epochs='1') is not None)
ok('row arithmetic: every stored row passes (20 rows, the content hashes unchanged)',
   all(stops(J.check_row, STO[(c, s)], c, c) is None for c in ('F4', 'D4') for s in S5))

# ============================================================== 6b. Codex BV P1-3 DATA snapshot
smoke_root(False)
dc = quiet(J.data_check, J.REG.MIT_DATA)
ok('DATA: the snapshot passes', dc['path'] == J.REG.MIT_DATA and dc['csv_sha256'] == J.REG.MIT_CSV_SHA and dc['read_only'] is True)
ok('DATA: a trailing slash is not the registered string', stops(J.data_check, J.REG.MIT_DATA + '/') is not None)
ok('DATA: None stops', stops(J.data_check, None) is not None)
ok('DATA: the main-checkout folder (same files, not the snapshot) stops', stops(J.data_check, SMOKE_ROOT) is not None)
FD = os.path.join(TMP, 'dd', 'p', 'mitbih')
os.makedirs(FD)
for n_ in J.REG.MIT_CSV_SHA:
    open(os.path.join(FD, n_), 'w').write(n_)
save_d = (J.REG.MIT_DATA, dict(J.REG.MIT_CSV_SHA), {f_: J._MAN['base'][f_]['root_path'] for f_ in ('F', 'D')})
J.REG.MIT_DATA = FD
J.REG.MIT_CSV_SHA.clear()
J.REG.MIT_CSV_SHA.update({n_: hashlib.sha256(n_.encode()).hexdigest() for n_ in save_d[1]})
for f_ in ('F', 'D'):
    J._MAN['base'][f_]['root_path'] = FD
try:
    ok('DATA: writable files stop', stops(J.data_check, FD) is not None)
    for n_ in J.REG.MIT_CSV_SHA:
        os.chmod(os.path.join(FD, n_), 0o444)
    ok('DATA: a writable folder stops', stops(J.data_check, FD) is not None)
    os.chmod(FD, 0o555)
    ok('DATA: a writable parent stops', stops(J.data_check, FD) is not None)
    os.chmod(os.path.dirname(FD), 0o555)
    ok('DATA: read-only files / folder / parent pass', stops(J.data_check, FD) is None)
    J.REG.MIT_CSV_SHA['5class_mitbih_test_3_187.csv'] = '0' * 64
    ok('DATA: another csv sha256 stops', stops(J.data_check, FD) is not None)
    J._MAN['base']['D']['root_path'] = '/elsewhere'
    ok('DATA: manifest root_path of one family differs -> stop', stops(J.data_check, FD) is not None)
finally:
    os.chmod(os.path.dirname(FD), 0o755)
    os.chmod(FD, 0o755)
    J.REG.MIT_DATA = save_d[0]
    J.REG.MIT_CSV_SHA.clear()
    J.REG.MIT_CSV_SHA.update(save_d[1])
    for f_ in ('F', 'D'):
        J._MAN['base'][f_]['root_path'] = save_d[2][f_]
lk = os.path.join(TMP, 'dlink')
os.symlink(J.REG.MIT_DATA, lk)
ok('DATA: a link to the snapshot is not the registered string', stops(J.data_check, lk) is not None)

# ============================================================== 6c. Codex BV P1-1 the re-evaluation json
import copy  # noqa: E402
smoke_root(True)
RUN6 = {}
for key, d in sorted(smoke.items()):
    RUN6[f'{key} seed 42'] = quiet(J.run_check, d, key, '42', SMOKE_LOG, epoch=1)
RVR = os.path.join(TMP, 'rv')
RVL = os.path.join(RVR, 'log')
os.makedirs(os.path.join(RVR, 'results'))
os.makedirs(RVL)
RVP = os.path.join(RVR, 'results', J.REG.REEVAL)


def rv_json(runs, **hdr):
    o = dict(what='qa33 MIT-BIH re-evaluation', registered=True, sha=SHA, tag=J.TAG, batch_size=512, f1_tol=1e-6, rho_tol=1e-6,
             data=dict(path=J.REG.MIT_DATA, csv_sha256=dict(J.REG.MIT_CSV_SHA), read_only=True), runs={})
    for lab, r in runs.items():
        o['runs'][lab] = dict(dir=r['dir'], files={f_: r['files'][f_] for f_ in J.REEVAL_SAME}, n=32833, f1=float(r['result']['f1']),
                              f1_cls=[float(r['result'][f'f1_{i}']) for i in range(5)], k_lif_rho=r['k_fire_test'])
    o.update(hdr)
    return o


def rv_check(o, runs=None, listed=True, path=None, Lh=None):
    if os.path.exists(RVP):
        os.remove(RVP)
    open(RVP, 'w').write(json.dumps(o))
    L = {os.path.realpath(RVP): (Lh or hashlib.sha256(open(RVP, 'rb').read()).hexdigest())} if listed else {}
    return stops(J.reeval_check, path or RVP, copy.deepcopy(RUN6 if runs is None else runs), L, SHA, RVL)


def rv_mut(lab, **kv):
    o = rv_json(RUN6)
    o['runs'][lab].update(kv)
    return o


ok('reeval: a json made from the files read passes', rv_check(rv_json(RUN6)) is None)
rr = copy.deepcopy(RUN6)
res = quiet(J.reeval_check, RVP, rr, {os.path.realpath(RVP): hashlib.sha256(open(RVP, 'rb').read()).hexdigest()}, SHA, RVL)
ok('reeval: summary and the re-evaluated rho recorded on the runs', res['runs'] == 8 and rr['Kms seed 42']['k_fire_reeval'] == RUN6['Kms seed 42']['k_fire_test']
   and rr['Km seed 42']['k_fire_reeval'] is None, res)
ok('reeval: not in the weight list', rv_check(rv_json(RUN6), listed=False) is not None)
ok('reeval: the weight-list hash differs', rv_check(rv_json(RUN6), Lh='0' * 64) is not None)
ok('reeval: another path than results/<REEVAL>', rv_check(rv_json(RUN6), path=os.path.join(TMP, 'x.json')) is not None)
for nm, kv in (('not registered', dict(registered=False)), ('another sha', dict(sha='1234567')), ('another tag', dict(tag='x')),
               ('another DATA', dict(data=dict(path='/x', csv_sha256=dict(J.REG.MIT_CSV_SHA), read_only=True))),
               ('another batch size', dict(batch_size=256)), ('another rho tolerance', dict(rho_tol=1e-3)), ('another what', dict(what='x'))):
    ok(f'reeval header: {nm}', rv_check(rv_json(RUN6, **kv)) is not None)
o_ = rv_json(RUN6)
o_['runs'].pop('Kms seed 42')
ok('reeval: a judged run missing', rv_check(o_) is not None)
o_ = rv_json(RUN6)
o_['runs']['Kms seed 7'] = o_['runs']['Kms seed 42']
ok('reeval: an extra run', rv_check(o_) is not None)
ok('reeval: another folder', rv_check(rv_mut('F1 seed 42', dir='/x')) is not None)
f1k = float(RUN6['Kms seed 42']['result']['f1'])
ok('reeval: f1 2e-6 off stops', rv_check(rv_mut('Kms seed 42', f1=f1k + 2e-6)) is not None)
ok('reeval: f1 5e-7 off passes', rv_check(rv_mut('Kms seed 42', f1=f1k + 5e-7)) is None)
ok('reeval: f1 as a string stops', rv_check(rv_mut('Kms seed 42', f1=str(f1k))) is not None)
fc = [float(RUN6['Km seed 42']['result'][f'f1_{i}']) for i in range(5)]
ok('reeval: a per-class F1 2e-6 off stops', rv_check(rv_mut('Km seed 42', f1_cls=fc[:3] + [fc[3] + 2e-6, fc[4]])) is not None)
ok('reeval: 4 per-class values stop', rv_check(rv_mut('Km seed 42', f1_cls=fc[:4])) is not None)
ok('reeval: n 32832 stops', rv_check(rv_mut('Km seed 42', n=32832)) is not None)
rk = RUN6['Kms seed 42']['k_fire_test']
ok('reeval: key-LIF rho 2e-6 off stops', rv_check(rv_mut('Kms seed 42', k_lif_rho=rk + 2e-6)) is not None)
ok('reeval: key-LIF rho 5e-7 off passes', rv_check(rv_mut('Kms seed 42', k_lif_rho=rk + 5e-7)) is None)
ok('reeval: K_ms rho missing stops', rv_check(rv_mut('Kms seed 42', k_lif_rho=None)) is not None)
ok('reeval: K_m with a key-LIF rho stops', rv_check(rv_mut('Km seed 42', k_lif_rho=0.01)) is not None)
for f_ in J.REEVAL_SAME:
    o_ = rv_json(RUN6)
    o_['runs']['F2 seed 42']['files'][f_] = '0' * 64
    ok(f'reeval: {f_} sha256 differs', rv_check(o_) is not None)
# BV P1-1 scenario 1: K_m and K_ms weights swapped after the evaluation (same KEYSIG; every artifact check passes)
dkm, lkm, pkm = copy_run('Km', 'swap')
dks, _, pks = copy_run('Kms', 'swap')
wkm, wks = (os.path.join(x, 'model_state', 'best+model.pt') for x in (pkm, pks))
orig = {f'{k} seed 42': quiet(J.run_check, d_, k, '42', lkm, epoch=1) for k, d_ in (('Km', dkm), ('Kms', dks))}
tmpw = wkm + '.tmp'
os.replace(wkm, tmpw)
os.replace(wks, wkm)
os.replace(tmpw, wks)
sw = {}
msg = stops(lambda: sw.update({f'{k} seed 42': J.run_check(d_, k, '42', lkm, epoch=1) for k, d_ in (('Km', dkm), ('Kms', dks))}))
ok('swap: both swapped folders pass every artifact check (KEYSIG cannot tell K_m from K_ms)', msg is None, msg)
o_ = rv_json(orig)
ok('swap: the re-evaluation json of the evaluated weights stops the judge', rv_check(o_, runs=sw) is not None
   and 'best+model.pt' in (rv_check(o_, runs=sw) or ''))
ok('swap: the unswapped runs pass with the same json', rv_check(o_, runs=orig) is None)
# BV P1-1 scenario 2: a K_ms key rho copied wrong into neuron_energy.csv (0.0455 -> 0.0005: the activity warning would change)
dr, lr_, pr = copy_run('Kms', 'rho')
o_ = rv_json({'Kms seed 42': quiet(J.run_check, dr, 'Kms', '42', lr_, epoch=1)})
csv_edit(os.path.join(pr, 'log', 'neuron_energy.csv'), 'rho', '0.0005', row=3, sep=',')
ed = {}
msg = stops(lambda: ed.update({'Kms seed 42': J.run_check(dr, 'Kms', '42', lr_, epoch=1)}))
ok('rho edit: the edited csv passes the artifact check', msg is None and ed['Kms seed 42']['k_fire_test'] == 0.0005, msg)
msg = rv_check(o_, runs=ed)
ok('rho edit: the re-evaluation json stops the judge (neuron_energy.csv sha256)', msg is not None and 'neuron_energy.csv' in msg, msg)
o2 = rv_json(ed)
o2['runs']['Kms seed 42']['k_lif_rho'] = RUN6['Kms seed 42']['k_fire_test']
msg = rv_check(o2, runs=ed)
ok('rho edit: a json with the edited hash but the evaluated rho stops (numeric)', msg is not None and 'rho' in msg, msg)
smoke_root(False)                                                 # end of the stated override

# ============================================================== 5. weight list, manifest, code check, command line
WR = os.path.join(TMP, 'w', 'log')
files = {}
for su, n in ((GM, 2), (ST, 2), ('flif-v1-shd-qa33', 1), ('flif-v1-shd-qa33-gate', 1)):
    for i in range(n):
        rd = os.path.join(WR, su, 'X', f'r{i}')
        os.makedirs(os.path.join(rd, 'model_state'))
        os.makedirs(os.path.join(rd, 'log'))
        for f_ in (J.REG.SHD_RUN_FILES if su.startswith('flif-v1-shd') else J.RUN_FILES):
            p = os.path.join(rd, f_)
            open(p, 'wb').write(f'{su}{i}{f_}'.encode())
            files[p] = (su, rd, f_)
open(os.path.join(WR, GM, 'X', 'r0', 'notes.txt'), 'w').write('not a weight file')
open(os.path.join(WR, GM, 'X', 'r0', 'log', 'confusion_matrix.csv'), 'w').write('not listed')
open(os.path.join(WR, 'flif-v1-shd-qa33', 'X', 'r0', 'log', 'final+result.csv'), 'w').write('not listed for SHD')
os.makedirs(os.path.join(TMP, 'w', 'results'))
RVW = os.path.join(TMP, 'w', 'results', J.REG.REEVAL)
open(RVW, 'w').write('{}')
files[RVW] = ('results', None, None)


def h(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def wlist(name, lines):
    p = os.path.join(TMP, 'w', name)
    open(p, 'w').write(''.join(lines))
    return p


LINES = [f'{h(p)}  {p}\n' for p in sorted(files)]
runs = {}
for p, (su, rd, f_) in files.items():
    if su in (GM, ST):
        runs.setdefault(rd, dict(dir=rd, files={}))['files'][f_] = h(p)
NW = J.REG.N_WEIGHTS
J.REG.N_WEIGHTS = len(LINES)
try:
    r, Lw = quiet(J.weights_check, wlist('ok', LINES), runs, WR)
    ok('weight list pass', r['files'] == len(LINES) == 4 * 2 + 5 * 4 + 1 and r['mit_files'] == 20, r)
    ok('weight list: the returned list has the json entry', Lw.get(os.path.realpath(RVW)) == h(RVW))
    for nm, key in (('the re-evaluation json', RVW), ('an MIT-BIH neuron_energy.csv', f'{ST}/X/r0/log/neuron_energy.csv'),
                    ('an MIT-BIH best_log_0.csv', f'{GM}/X/r1/log/best_log_0.csv')):
        J.REG.N_WEIGHTS = len(LINES) - 1
        ok(f'weight list: {nm} not listed', stops(J.weights_check, wlist('b6', [x for x in LINES if not x.rstrip().endswith(key)]), runs, WR)
           is not None)
        J.REG.N_WEIGHTS = len(LINES)
    ok('weight list: a changed hash', stops(J.weights_check, wlist('b1', [('0' * 64) + LINES[0][64:]] + LINES[1:]), runs, WR) is not None)
    ok('weight list: a line listed twice', stops(J.weights_check, wlist('b2', LINES[1:] + [LINES[1]]), runs, WR) is not None)
    ok('weight list: one file fewer (count)', stops(J.weights_check, wlist('b2b', LINES[1:]), runs, WR) is not None)
    J.REG.N_WEIGHTS = len(LINES) - 1
    ok('weight list: a file on disk not listed', stops(J.weights_check, wlist('b3', LINES[1:]), runs, WR) is not None)
    J.REG.N_WEIGHTS = len(LINES)
    ok('weight list: a malformed line', stops(J.weights_check, wlist('b4', LINES[:-1] + ['xx  y\n']), runs, WR) is not None)
    ok('weight list: missing file', stops(J.weights_check, os.path.join(TMP, 'w', 'none'), runs, WR) is not None)
    r2 = json.loads(json.dumps(runs))
    next(iter(r2.values()))['files']['model_state/config.pt'] = '1' * 64
    ok('weight list: a hash the judge read differs', stops(J.weights_check, wlist('ok2', LINES), r2, WR) is not None)
    r3 = dict(list(runs.items())[1:])
    ok('weight list: an MIT-BIH file the judge did not read', stops(J.weights_check, wlist('ok3', LINES), r3, WR) is not None)
    r4 = json.loads(json.dumps(runs))
    next(iter(r4.values()))['files'].pop('log/final+result.csv')
    ok('weight list: an MIT-BIH file listed but not read', stops(J.weights_check, wlist('ok5', LINES), r4, WR) is not None)
    J.REG.N_WEIGHTS = 232
    ok('weight list: the old count 232 stops', stops(J.weights_check, wlist('ok4', LINES), runs, WR) is not None)
finally:
    J.REG.N_WEIGHTS = NW
ok('N_WEIGHTS = 329 (42 x 4 + 32 x 5 + 1)', J.REG.N_WEIGHTS == 329 == 42 * 4 + 32 * 5 + 1)
ok('listed(): the shared rule', J.listed('', 'final+result.csv', ST) and not J.listed('', 'final+result.csv', 'flif-v1-shd-qa33')
   and J.listed('', 'run_hashes.sha256', 'flif-v1-shd-qa33-gate') and not J.listed('', 'confusion_matrix.csv', GM))

man_save = J.MANIFEST
J._MAN.clear()
m = quiet(J.manifest)
ok('manifest layout', set(m['cond']) == {'F1', 'F2', 'D1', 'D2', 'Km', 'Kms', 'gateF', 'gateD'} and m['cond']['Kms']['neo_key_mem'] == 'lif'
   and m['cond']['gateF']['epoch'] == 30 and m['cond']['D1']['hippo_T'] == 1 and type(m['cond']['D1']['hippo_T']) is int)
alt = os.path.join(TMP, 'man.json')
open(alt, 'w').write(open(man_save).read().replace('"lif"', '"graded"', 1))
J.MANIFEST = alt
J._MAN.clear()
ok('manifest digest mismatch', stops(J.manifest) is not None)
J.MANIFEST = man_save
J._MAN.clear()
quiet(J.manifest)

ok('outside_change: an outside file', J.outside_change(['NSMT/nsmt_flif_v1/classification/layers.py']) == ['NSMT/nsmt_flif_v1/classification/layers.py'])
ok('outside_change: registered files pass', J.outside_change(sorted(J.TRAIN_CHANGED | J.NONTRAIN)) == [])
ok('outside_change: a results text file passes, a results script does not',
   J.outside_change(['NSMT/nsmt_flif_v1/classification/results/x/summary.md']) == []
   and J.outside_change(['NSMT/nsmt_flif_v1/classification/results/x/a.py']) != [])

# the qa34 results commit cbaf3f207 (between BASE_SHA and the registration): its files pass the code check by the same rule
Q34 = ['NSMT/nsmt_flif_v1/classification/' + f for f in (
    'causal_diag_qa34.py', 'summarize_qa34.py', 'test_summarize_qa34.py', 'scripts/qa34_driver.sh', 'results/flif-v1-qa34/recompute_qa34.py',
    'results/flif-v1-qa34/recompute_qa34_out.txt', 'results/flif-v1-qa34/rows/mb_D_seed123.json', 'results/flif-v1-qa34/rows.sha256',
    'results/flif-v1-qa34/summary.md', 'results/flif-v1-qa34/decision.json', 'results/flif-v1-qa34/codex/out_results_BZ.md',
    'results/flif-v1-qa34-jobs.txt', 'results/flif-v1-qa34-row-hashes.txt')]
ok('outside_change: the qa34 commit files pass (recompute_qa34.py via NONTRAIN)', J.outside_change(Q34) == [], J.outside_change(Q34))
ok('outside_change: another script below results/flif-v1-qa34 does not pass',
   J.outside_change(['NSMT/nsmt_flif_v1/classification/results/flif-v1-qa34/other.py']) != [])
ok('blob_problems: reviewed blobs pass', J.blob_problems(lambda f: J.TRAIN_BLOBS[f]) == [])
ok('blob_problems: a changed blob', J.blob_problems(lambda f: 'x' if f.endswith('/model.py') else J.TRAIN_BLOBS[f]) == [
    'NSMT/nsmt_flif_v1/classification/model.py'])
ok('blob_problems: missing file', len(J.blob_problems(lambda f: None)) == 6)
ok('TRAIN_BLOBS = TRAIN_CHANGED', set(J.TRAIN_BLOBS) == set(J.TRAIN_CHANGED))
msg = stops(J.code_same, J.BASE_SHA)
ok('code_same(BASE_SHA): the reviewed training files differ from the base', msg is not None and 'TRAIN_BLOBS' in msg, msg)
msg = stops(J.registered_code, J.BASE_SHA)
ok('registered_code: a non-tag sha stops', msg is not None and 'not the same commit' in msg, msg)

out1 = os.path.join(TMP, 'out1')
args = ['--cls', cls, '--log', os.path.join(root, 'log'), '--out', out1, '--sha', SHA, '--no-artifacts', '--no-code-check']
ok('main writes', stops(J.main, args) is None and all(os.path.isfile(os.path.join(out1, f)) for f in ('decision.json', 'summary.md'))
   and not os.path.exists(os.path.join(out1, 'manifest.json')))
dj = json.load(open(os.path.join(out1, 'decision.json')))
ok('decision.json readings', dj['readings'] == want_read and dj['registered_reading'] is False)
ok('main: no overwrite', stops(J.main, args) is not None)
reg_out = os.path.join(HERE, 'results', J.OUTN)
existed = os.path.exists(reg_out)
ok('main: the registered folder refuses --no-code-check', stops(J.main, args[:4] + ['--out', reg_out] + args[6:]) is not None)
ok('main: nothing written to the registered folder', os.path.exists(reg_out) == existed)
ok('main: bad --sha', stops(J.main, ['--sha', 'XYZ', '--cls', cls]) is not None)
ok('main: a registered reading without --data / --reeval stops', stops(J.main, ['--cls', cls, '--log', os.path.join(root, 'log'), '--out',
                                                                                 os.path.join(TMP, 'out3'), '--sha', SHA, '--weights', 'w'])
   is not None and not os.path.exists(os.path.join(TMP, 'out3')))
ok('precheck', stops(J.main, ['--precheck', '--cls', cls, '--sha', SHA, '--no-code-check']) is None)
ok('precheck: DATA = root_path', stops(J.main, ['--precheck', '--cls', cls, '--sha', SHA, '--no-code-check', '--data',
                                                 quiet(J.manifest)['base']['F']['root_path']]) is None)
ok('precheck: another DATA', stops(J.main, ['--precheck', '--cls', cls, '--sha', SHA, '--no-code-check', '--data', '/tmp/x']) is not None)
ok('precheck: DATA = the registered snapshot', quiet(J.manifest)['base']['F']['root_path'] == J.REG.MIT_DATA)
ok('precheck: the code check runs (no tag yet / not the tag commit)', stops(J.main, ['--precheck', '--cls', cls, '--sha', J.BASE_SHA]) is not None)
ok('gate-only (no artifacts)', stops(J.main, ['--gate-only', '--cls', cls, '--sha', SHA, '--no-code-check', '--no-artifacts']) is None)
ok('gate-only: the gate run folders are checked', stops(J.main, ['--gate-only', '--cls', cls, '--log', os.path.join(root, 'log'), '--sha',
                                                                  SHA, '--no-code-check']) is not None)
ok('real stored rows precheck', stops(J.main, ['--precheck', '--sha', SHA, '--no-code-check']) is None)

# ============================================================== 7. (optional) reeval_qa33_mitbih.py on a GPU
GPU = os.environ.get('QA33_REEVAL_GPU')
if GPU is not None:
    import subprocess  # noqa: E402
    PYX = [sys.executable, '-I', '-B', os.path.join(HERE, 'reeval_qa33_mitbih.py')]
    ENV = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU, PYTHONNOUSERSITE='1')
    ENV.pop('PYTHONPATH', None)

    def reeval(name, raw_, log_, only=None):
        out = os.path.join(TMP, f'{name}.json')
        cmd = PYX + ['--sha', SHA, '--data', J.REG.MIT_DATA, '--out', out, '--no-code-check', '--smoke', raw_, '--smoke-log', log_]
        if only:
            cmd += ['--only', only]
        q = subprocess.run(cmd, capture_output=True, text=True, env=ENV, cwd=HERE)
        last = (q.stdout.strip().splitlines() or [''])[-1]
        return q.returncode, last, (json.load(open(out)) if os.path.isfile(out) else None)

    rc, last, js = reeval('g_all', SMOKE_RAW, SMOKE_LOG)
    ok('GPU reeval: the 8 smoke runs pass', rc == 0 and last.startswith('REEVAL PASS') and js and js['n_runs'] == 8 and js['registered'] is False, last)
    if js:
        ok('GPU reeval: max |d rho| <= RHO_TOL, max |dF1| <= F1_TOL', js['max_dev']['rho'] <= J.REG.RHO_TOL and js['max_dev']['f1'] <= J.REG.F1_TOL,
           js['max_dev'])
        ok('GPU reeval: the json hashes = the judge hashes', all(js['runs'][lab]['files'][f_] == RUN6[lab]['files'][f_]
                                                                for lab in RUN6 for f_ in J.REEVAL_SAME))
        jj = dict(js, registered=True)
        ok('GPU reeval: its json (header set registered for the test) passes the judge check', rv_check(jj) is None, rv_check(jj))
    q = subprocess.run(PYX + ['--sha', SHA, '--data', J.REG.MIT_DATA, '--out', os.path.join(HERE, 'results', J.REG.REEVAL), '--no-code-check',
                              '--smoke', SMOKE_RAW, '--smoke-log', SMOKE_LOG], capture_output=True, text=True, env=ENV, cwd=HERE)
    ok('GPU reeval: a test run never writes the registered json', q.returncode != 0 and not os.path.exists(os.path.join(HERE, 'results', J.REG.REEVAL)))

    def smoke_copy(name, keys, edit):
        """copies of smoke run folders under <TMP>/<name>/log/scratch-qa33-smoke-m (the suite name the folder check wants)"""
        lg = os.path.join(TMP, name, 'log', 'scratch-qa33-smoke-m')
        rows = []
        for k in keys:
            d = dict(smoke[k])
            q_ = d['dir'].split('/')
            dst = os.path.join(lg, 'MITBIH', q_[-3], q_[-2], q_[-1])
            shutil.copytree(d['dir'], dst, symlinks=True)
            d['dir'] = dst
            rows.append(d)
        edit(rows)
        rp = os.path.join(TMP, name, 'raw.txt')
        open(rp, 'w').write(''.join(fmt(d) + '\n' for d in rows))
        return rp, lg

    def swap(rows):
        a_, b_ = (os.path.join(d['dir'], 'model_state', 'best+model.pt') for d in rows)
        os.replace(a_, a_ + '.t')
        os.replace(b_, a_)
        os.replace(a_ + '.t', b_)

    rp, lg = smoke_copy('g_swap', ['Km', 'Kms'], swap)
    rc, last, js = reeval('g_swap', rp, lg)
    ok('GPU reeval: swapped K_m / K_ms weights stop the re-evaluation (F1 differs from final+result.csv)', rc != 0 and js is None
       and 'differ from final+result.csv' in last, last)
    rp, lg = smoke_copy('g_rho', ['Kms'], lambda rows: csv_edit(os.path.join(rows[0]['dir'], 'log', 'neuron_energy.csv'), 'rho', '0.0005',
                                                                row=3, sep=','))
    rc, last, js = reeval('g_rho', rp, lg)
    ok('GPU reeval: an edited neuron_energy.csv rho stops the re-evaluation', rc != 0 and 'rho' in last and js is None, last)
    rp, lg = smoke_copy('g_f1', ['F1'], lambda rows: csv_edit(os.path.join(rows[0]['dir'], 'log', 'confusion_matrix.csv'), '0', '26743', row=1,
                                                              sep=','))
    rc, last, js = reeval('g_f1', rp, lg)
    ok('GPU reeval: an edited confusion_matrix.csv stops the re-evaluation', rc != 0 and 'confusion' in last, last)
else:
    print('section 7 (GPU re-evaluation) skipped: set QA33_REEVAL_GPU=<gpu index>')

shutil.rmtree(TMP, ignore_errors=True)
print(f'{NPASS[0]} PASS / {len(FAILS)} FAIL')
sys.exit(1 if FAILS else 0)
