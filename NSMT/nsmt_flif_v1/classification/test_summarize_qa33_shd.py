"""MODI 2026-12-24 (qa33 / E35): tests of summarize_qa33_shd.py (nothing trained; CPU, seconds). Parts:
  1. comparisons on planted count tables (pair / inter verdicts, bars, the exact energy-corner bar withholding, zero gaps);
  2. every label branch (rep, th1 / th2 cost, split, bias, causal; MAC counts);
  3. planted raw files: the stored rows are the real committed qa30 raw.txt; the 40 new rows are planted from the stored rows (counts,
     energies and tokens consistent); the rows-only build, a registered build with the code / gate / artifact / weight checks stubbed,
     and every fail-closed stop on rows (missing / extra / duplicate rows, wrong tokens and order, fixed values, counts, energies,
     stored file hash) and on the gate;
  4. the real 1-epoch smoke run folders (log/scratch-qa33-smoke, read only) and mutated copies (config.pt, KEYSIG, LIF buffers,
     finiteness, csv files, test predictions, attention bounds, diag, run hash record, links, folder names);
  5. the weight list, the manifest digest, the code check helpers and the command line.
Codex BV fixes: the npz is the read-only snapshot (qa33_reg.SHD_NPZ_REAL, real path + sha + no write bits; this dev worktree's
classification/dataset link still points to the main checkout, so the tests pass the snapshot path explicitly and check that the
main-checkout path stops); bias / causal label results are 3-state with the reading and bars as separate fields (bar only, reverse
bar only, bar withheld cases); A9 / A10; the weight-list file set incl. the MIT-BIH CSV files and the re-evaluation json (329).
Tokens, folder names, parameter counts and MAC counts below are written out independently of the judge (copied from the smoke rows).
usage (classification folder): python test_summarize_qa33_shd.py
"""
import contextlib
import csv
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
import summarize_qa33_shd as J  # noqa: E402

SHA = 'abcdef123'
S5 = ('42', '7', '2026', '123', '1024')
SG, SM = 'flif-v1-shd-qa33-gate', 'flif-v1-shd-qa33'
STORED = os.path.join(HERE, 'results', 'flif-v1-shd-qa30', 'raw.txt')
REF = os.path.join(HERE, 'results', 'flif-v1-shd-qa30-smoke', 'raw.txt')
SMOKE_RAW = os.path.join(HERE, 'results', 'scratch-qa33-smoke', 'raw.txt')
SMOKE_LOG = os.path.join(HERE, 'log', 'scratch-qa33-smoke')
NPZ = '/dev/shm/claude_scratch_29521dc8/qa33_data/dataset/shd/shd_bin10ms_1s.npz'   # the read-only snapshot (written out)
# key -> (family, pe, hippo_T token, causal token, folder tag, params, params_used, MAC_op_M)
X = {'F1': ('F', '0', '1', None, 'F_pe0_ht1', 390144, 300544, '18.1786'), 'F2': ('F', '0', '2', None, 'F_pe0_ht2', 390144, 300544, '27.2947'),
     'D1': ('D', '0', '1', None, 'D_pe0_ht1', 192256, 192256, '9.1418'), 'D2': ('D', '0', '2', None, 'D_pe0_ht2', 192256, 192256, '18.2835'),
     'Fb': ('F', '1', None, None, 'F_pe1', 391736, 302136, '45.5270'), 'Db': ('D', '1', None, None, 'D_pe1', 193848, 193848, '36.5670'),
     'Fc': ('F', '0', None, '1', 'F_pe0_cz', 390144, 300544, '45.5270'), 'Dc': ('D', '0', None, '1', 'D_pe0_cz', 192256, 192256, '36.5670')}
SMOKE_KEY = {'F_pe0': 'gateF', 'D_pe0': 'gateD', **{v[4]: k for k, v in X.items()}}
PARENT = ('261224+{t}+seed{s}+model+myModel+keep_ratio+0.0+patch_size+1+time_num_layers+2+embed_dim+128+num_heads+8+alpha+0.0+mlp_ratios+1.0'
          '+epoch+{e}+lr+0.001+gating+attn')
FAILS, NPASS = [], [0]
TMP = tempfile.mkdtemp(prefix='qa33s_test_')


def ok(name, cond, msg=''):
    if cond:
        NPASS[0] += 1
    else:
        print(f'FAIL {name}  {msg}')
        FAILS.append(name)


def stops(fn, *a, **k):
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(*a, **k)
    except J.Stop as e:
        return str(e) or 'stop'
    return None


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def parse(ln):
    return dict(x.split('=', 1) for x in ln.split()[1:])


def fmt(d):
    return 'RESULT ' + ' '.join(f'{k}={v}' for k, v in d.items() if not k.startswith('_'))


STO = {}
for ln in open(STORED):
    d = parse(ln)
    STO[(d['cond'], d['seed'])] = d


def kc(d, f='acc', n=2264):
    return round(float(d[f]) * n)


KF = {s: kc(STO[('F', s)]) for s in S5}
KD = {s: kc(STO[('D', s)]) for s in S5}


def plant(c, s, k, log='/nonexistent/log'):
    """a new row of condition c, seed s with k correct test answers: the stored row of the family as template, tokens after pe, the
    registered parameters / MAC, energies recomputed (0.9 AC + 4.6 MAC), the count change put on the unseen speakers"""
    fam, pe, ht, cz, tag, p, pu, mac = X[c]
    t = STO[(fam, s)]
    d = {}
    for kk, v in t.items():
        d[kk] = v
        if kk == 'pe':
            if ht:
                d['hippo_T'] = ht
            if cz:
                d['causal'] = cz
    ac = Dc(t['AC_op_M'])
    rest = Dc(t['total_op_M']) - ac - Dc(t['MAC_op_M'])
    syn = Dc('0.9') * ac + Dc('4.6') * Dc(mac)
    ku = kc(t, 'acc_unseen45', 1840) + (k - kc(t))
    assert 0 <= ku <= 1840
    d.update(pe=pe, params=str(p), params_used=str(pu), params_M=f'{p / 1e6:.6f}', MAC_op_M=mac, total_op_M=f'{ac + Dc(mac) + rest:.4f}',
             syn_energy_uJ=f'{syn:.6f}', acc=f'{k / 2264:.6f}', acc_unseen45=f'{ku / 1840:.6f}', sha=SHA, time_s='1000',
             dir=os.path.join(log, SM, 'SHD', '261224', PARENT.format(t=tag, s=s, e=50), 'x'))
    for kk in ('fft', 'direct'):
        d[f'total_{kk}_uJ'] = f"{syn + Dc(t[f'neuron_model_{kk}_uJ']):.6f}"
    return d


# planted scenario S1: count offsets against the stored F4 / D4 rows
S1 = {'F1': ('F', -20), 'F2': ('F', -2), 'D1': ('D', -2), 'D2': ('D', 0), 'Fb': ('D', 15), 'Db': ('D', 0), 'Fc': ('F', 0), 'Dc': ('F', 0)}


def rows_of(plan=S1):
    return [plant(c, s, (KF if b == 'F' else KD)[s] + off) for c, (b, off) in plan.items() for s in S5]


def write(name, rows, extra=()):
    p = os.path.join(TMP, name)
    with open(p, 'w') as f:
        for d in rows:
            f.write(fmt(d) + '\n')
        for ln in extra:
            f.write(ln + '\n')
    return p


def R_of(**conds):
    """planted (cond, seed) -> counts / energies / MAC"""
    return {(c, s): dict(_k=k, syn_energy_uJ=e, MAC_op_M=m) for c, (ks, e, m) in conds.items() for s, k in zip(S5, ks)}


def rep5(x):
    return [x] * 5


# ============================================================== 1. comparisons
R = R_of(A=(rep5(1012), '100.000000', '1'), B=(rep5(1000), '100.000000', '1'))
c = J.cmp_pair(R, 'A', 'B')
ok('pair better (12 / 2264)', c['accuracy_verdict'] == 'better' and J.reading(c) == 'shown' and c['d_exact'] == [str(Fr(1200, 2264))] * 5, c['d_exact'])
c = J.cmp_pair(R, 'B', 'A')
ok('pair worse -> reversed', J.reading(c) == 'reversed')
R = R_of(A=(rep5(1005), '100.000000', '1'), B=(rep5(1000), '100.000000', '1'))
ok('bar only', J.reading(J.cmp_pair(R, 'A', 'B')) == 'bar only')
ok('reverse bar only', J.reading(J.cmp_pair(R, 'B', 'A')) == 'reverse bar only')
R = R_of(A=(rep5(1005), '150.000000', '1'), B=(rep5(1000), '100.000000', '1'))
c = J.cmp_pair(R, 'A', 'B')
ok('energy exactly 1.5x -> bar withheld (verdict stands)', c['bar'] == 'withheld' and J.reading(c) == 'bar withheld'
   and c['accuracy_verdict'] == 'no clear difference', c)
R = R_of(A=(rep5(1005), '149.990000', '1'), B=(rep5(1000), '100.000000', '1'))
ok('energy 1.4999x -> bar pass', J.cmp_pair(R, 'A', 'B')['bar'] == 'pass')
R = R_of(A=(rep5(1005), '151.000000', '1'), B=(rep5(1000), '100.000000', '1'))
ok('energy 1.51x -> not shown', J.reading(J.cmp_pair(R, 'A', 'B')) == 'not shown')
R = R_of(A=([1015, 1015, 1015, 997, 997], '100.000000', '1'), B=(rep5(1000), '100.000000', '1'))
c = J.cmp_pair(R, 'A', 'B')
ok('3 of 5 seeds -> no clear', c['accuracy_verdict'] == 'no clear difference' and c['pos'] == 3)
R = R_of(A=([1015, 1015, 1015, 1012, 1000], '100.000000', '1'), B=(rep5(1000), '100.000000', '1'))
c = J.cmp_pair(R, 'A', 'B')
ok('4 of 5 with a zero gap -> better', c['accuracy_verdict'] == 'better' and c['pos'] == 4 and c['neg'] == 0, c)
R = R_of(A=([1012, 1012, 1011, 1011, 1011], '100.000000', '1'), B=(rep5(1000), '100.000000', '1'))
ok('sum 57 counts (mean 0.5035) -> better', J.cmp_pair(R, 'A', 'B')['accuracy_verdict'] == 'better')
R = R_of(A=([1012, 1011, 1011, 1011, 1011], '100.000000', '1'), B=(rep5(1000), '100.000000', '1'))
ok('sum 56 counts (mean 0.4947) -> no clear', J.cmp_pair(R, 'A', 'B')['accuracy_verdict'] == 'no clear difference')
R = R_of(A=(rep5(1020), '100.000000', '1'), B=(rep5(1000), '100.000000', '1'), C=(rep5(1005), '100.000000', '1'),
         D=(rep5(1000), '100.000000', '1'))
c = J.cmp_inter(R, ('A', 'B'), ('C', 'D'))
ok('inter shown', J.reading(c) == 'shown' and c['d_exact'] == [str(Fr(1500, 2264))] * 5 and 'bar' not in c)
ok('inter reversed', J.reading(J.cmp_inter(R, ('C', 'D'), ('A', 'B'))) == 'reversed')
ok('inter not shown', J.reading(J.cmp_inter(R, ('C', 'D'), ('C', 'D'))) == 'not shown')
ok('half()', J.half('216.253600') == Fr(1, 2000000) and J.half('45.5270') == Fr(1, 20000))

# ============================================================== 2. labels


def A1(k4, k1, e4, e1, m1='18.1786', m4='45.5270'):
    R = R_of(F4=(rep5(k4), e4, m4), F1=(rep5(k1), e1, m1))
    return J.cmp_pair(R, 'F4', 'F1'), J.mac_ok(R, ('F1', 'F4'))


c, m = A1(1002, 1000, '216.000000', '100.000000')
ok('th1 supported', J.th_cost_label(c, 'A1', 1, m)['result'] == 'supported' and m)
c, m = A1(1002, 1000, '216.000000', '100.000000', m1='18.1787')
ok('th1 withheld (MAC count, F1)', J.th_cost_label(c, 'A1', 1, m)['result'] == 'withheld (MAC count)' and not m)
c, m = A1(1002, 1000, '216.000000', '100.000000', m4='45.5271')
ok('th1 withheld (MAC count, F4)', J.th_cost_label(c, 'A1', 1, m)['result'] == 'withheld (MAC count)')
c, m = A1(1002, 1000, '216.000000', '220.000000')
ok('th1 not supported (cost)', J.th_cost_label(c, 'A1', 1, m)['result'] == 'not supported (cost)')
c, m = A1(1002, 1000, '216.000000', '216.000000')
ok('th1 withheld (cost) at equal energies', J.th_cost_label(c, 'A1', 1, m)['result'] == 'withheld (cost)')
c, m = A1(1020, 1000, '216.000000', '100.000000')
r = J.th_cost_label(c, 'A1', 1, m)
ok('th1 not supported (accuracy)', r['result'] == 'not supported (accuracy)' and 'T_h 4 is clearly more accurate' in r['text'])
c, m = A1(1000, 1020, '216.000000', '100.000000')
ok('th1 supported when T_h 1 clearly more accurate', J.th_cost_label(c, 'A1', 1, m)['result'] == 'supported')
r = J.th_cost_label(*A1(1002, 1000, '216.000000', '100.000000')[:1], 'A2', 2, True)
ok('th2 text: no equivalence claim', 'not an equivalence' in r['text'] and 'T_h 2' in r['text'] and 'bar B' in r['text'])


def CA(k4, k1, d4, d1):
    R = R_of(F4=(rep5(k4), '200.000000', '1'), F1=(rep5(k1), '200.000000', '1'), F2=(rep5(1000), '200.000000', '1'),
             D4=(rep5(d4), '200.000000', '1'), D1=(rep5(d1), '200.000000', '1'), D2=(rep5(1000), '200.000000', '1'))
    return {g: (J.cmp_pair(R, x, y) if k == 'pair' else J.cmp_inter(R, x, y)) for g, k, x, y in J.REG.SHD_CMP if g.startswith('A')}


for k4, k1, want in ((1020, 1000, 'shown'), (1000, 1020, 'reversed'), (1005, 1000, 'bar only'), (1001, 1000, 'not shown')):
    r = J.rep_label(CA(k4, k1, 1000, 1000))
    ok(f'rep_label {want}', r['result'] == want, r['result'])
for k1, want in ((1020, 'supported'), (980, 'against'), (1005, 'not shown')):
    ok(f'split_label {want}', J.split_label(CA(1000, k1, 1000, 1000))['result'] == want)


def CBC(fb, db, dc, k4=1000, d4=1000, fc=1000):
    R = R_of(F4=(rep5(k4), '200.000000', '1'), D4=(rep5(d4), '200.000000', '1'), Fb=(rep5(fb), '200.000000', '1'),
             Db=(rep5(db), '200.000000', '1'), Fc=(rep5(fc), '200.000000', '1'), Dc=(rep5(dc), '200.000000', '1'))
    return {g: (J.cmp_pair(R, x, y) if k == 'pair' else J.cmp_inter(R, x, y)) for g, k, x, y in J.REG.SHD_CMP if g[0] in 'BC'}


ok('bias_label shown', J.bias_label(CBC(1020, 1000, 1000))['result'] == 'shown')
ok('bias_label reversed', J.bias_label(CBC(1000, 1020, 1000))['result'] == 'reversed')
ok('bias_label not shown', J.bias_label(CBC(1001, 1000, 1000))['result'] == 'not shown')
ok('causal_label shown', J.causal_label(CBC(1000, 1000, 980))['result'] == 'shown')
r = J.causal_label(CBC(1000, 1000, 1020))
ok('causal_label reversed', r['result'] == 'reversed' and 'C5' in r['text'] and 'C2' in r['text'])
ok('causal_label not shown', J.causal_label(CBC(1000, 1000, 1001))['result'] == 'not shown')
# Codex BV P1-6: the result is 3-state; the reading and both bars are separate fields
r = J.bias_label(CBC(1005, 1000, 1000))
ok('bias_label bar only -> result not shown, reading bar only', r['result'] == 'not shown' and r['reading'] == 'bar only' and r['bar'] == 'pass'
   and 'adoption bar A passed only' in r['text'], r)
r = J.bias_label(CBC(1000, 1005, 1000))
ok('bias_label reverse bar only -> result not shown', r['result'] == 'not shown' and r['reading'] == 'reverse bar only' and r['bar_rev'] == 'pass', r)
r = J.causal_label(CBC(1000, 1000, 995))
ok('causal_label bar only -> result not shown', r['result'] == 'not shown' and r['reading'] == 'bar only', r)
r = J.causal_label(CBC(1000, 1000, 1005))
ok('causal_label reverse bar only -> result not shown', r['result'] == 'not shown' and r['reading'] == 'reverse bar only', r)


def CBCe(fb, db, efb, edb, dc=1000, edc='200.000000'):
    R = R_of(F4=(rep5(1000), '200.000000', '1'), D4=(rep5(1000), '200.000000', '1'), Fb=(rep5(fb), efb, '1'),
             Db=(rep5(db), edb, '1'), Fc=(rep5(1000), '200.000000', '1'), Dc=(rep5(dc), edc, '1'))
    return {g: (J.cmp_pair(R, x, y) if k == 'pair' else J.cmp_inter(R, x, y)) for g, k, x, y in J.REG.SHD_CMP if g[0] in 'BC'}


r = J.bias_label(CBCe(1005, 1000, '300.000000', '200.000000'))
ok('bias_label bar withheld (1.5x exactly) -> result not shown, bar withheld', r['result'] == 'not shown' and r['reading'] == 'bar withheld'
   and r['bar'] == 'withheld' and 'accuracy verdict stands' in r['text'], r)
r = J.causal_label(CBCe(1000, 1000, '200.000000', '200.000000', dc=995, edc='133.333334'))
ok('causal_label bar withheld -> result not shown', r['result'] == 'not shown' and r['reading'] == 'bar withheld', r)
r = J.bias_label(CBC(1020, 1000, 1000))
ok('bias_label beside B2 B3 B4 B5 and the interaction-only gap note', all(f'{g} ' in r['text'] for g in ('B2', 'B3', 'B4', 'B5'))
   and "a smaller gap is claimed only when B5 is 'reversed'" in r['text'] and 'B3 (D with - without the bias)' in r['text'], r['text'])
r = J.causal_label(CBC(1000, 1000, 1020))
ok('causal_label beside C2 C3 C4 C5 and the gap note', all(f'{g} ' in r['text'] for g in ('C2', 'C3', 'C4', 'C5'))
   and "only when C5 is 'reversed'" in r['text'] and '-C2' in r['text'], r['text'])
ok('result3 set', {J.result3(dict(accuracy_verdict=v)) for v in ('better', 'worse', 'no clear difference', 'withheld')}
   == {'shown', 'reversed', 'not shown', 'withheld'})
r = J.split_label(CA(1000, 1020, 1000, 1000))
ok('split_label text: A1 scope wording', 'A1 only compares F at T_h 4 and 1 under this protocol' in r['text'] and 'that is A1' not in r['text'])
ok('registered MAC table', J.MAC_REG == {k: v[7] for k, v in X.items()} | {'F4': '45.5270', 'D4': '36.5670'}, J.MAC_REG)

# ============================================================== 3. planted raw files
N = rows_of()
raw = write('raw.txt', N)
a = J.parse_args(['--raw', raw, '--sha', SHA, '--rows-only', '--no-code-check'])
o, mf, L = quiet(J.build, a)
ok('rows-only build: no label', o['registered_reading'] is False and all(v['result'].startswith('none') for v in o['labels'].values()))
want = dict(A1='shown', A2='not shown', A3='not shown', A4='not shown', A7='reversed', B1='shown', B3='not shown', C1='not shown',
            C3='not shown', C4='not shown')
ok('S1 readings', all(o['readings'][g] == v for g, v in want.items()), {g: o['readings'][g] for g in want})
ok('A9 / A10 present (F2 - F1, D2 - D1)', o['comparisons']['A9']['name'] == 'F2 - F1' and o['comparisons']['A10']['name'] == 'D2 - D1'
   and o['comparisons']['A9']['d_exact'] == [str(Fr(1800, 2264))] * 5 and o['readings']['A9'] == 'shown', o['comparisons']['A9'])
ok('comparison set = SHD_CMP + CMP_AUX', list(o['verdicts']) == [x[0] for x in J.REG.SHD_CMP] + ['A9', 'A10'])
ok('S1 A1 exact', o['comparisons']['A1']['d_exact'] == ['250/283'] * 5)
ok('S1 C5 = -(F4 - D4) per seed', o['comparisons']['C5']['d_exact'] == [str(-Fr(100 * (KF[s] - KD[s]), 2264)) for s in S5])
ok('S1 energy ratio F1 / F4 (independent)', abs(o['report_only']['energy_to_twin']['F1 / F4']['energy_x'] - sum(
    0.9 * float(STO[('F', s)]['AC_op_M']) + 4.6 * 18.1786 for s in S5) / sum(float(STO[('F', s)]['syn_energy_uJ']) for s in S5)) < 1e-9)
ok('S1 cells', o['cells']['F1']['correct_per_seed'] == [KF[s] - 20 for s in S5] and o['cells']['D4']['rho_neo'] is None)
ok('markdown (rows only)', 'NOT a registered reading' in L[2])
SAVE = (J.registered_code, J.gate, J.load_test, J.artifacts, J.weights_check)


def reg_build(rawp=raw, mac_bad=None):
    def fake_art(N_, yte, sub, log_root):
        ext = {k: dict(spk4=0.5, spk5=0.5, attn=dict(qk_adds=1.0, av_adds=1.0, attn_uJ=1.8e-6), rho_k_test=0.1) for k in N_}
        man = {f'{c} seed {s}': dict(dir=d['dir'], files={'model_state/config.pt': 'h'}) for (c, s), d in N_.items()}
        return ext, man
    J.registered_code = lambda sha: True
    J.gate = lambda raw_, ref, sha, glr=None, npz=None: dict(rows=2, fields=35, dirs={}, artifacts={'gateF': dict(dir='/g/F', files={}),
                                                                                                     'gateD': dict(dir='/g/D', files={})})
    J.load_test = lambda npz: (None, None)
    J.artifacts = fake_art
    J.weights_check = lambda path, runs, root: dict(files=329, shd_files=4 * len(runs), sha256='0' * 64)
    try:
        b = J.parse_args(['--raw', rawp, '--sha', SHA, '--npz', 'n', '--log_root', os.path.join(TMP, 'log', SM), '--gate_raw', 'g',
                          '--weights', 'w'])
        return quiet(J.build, b)
    finally:
        J.registered_code, J.gate, J.load_test, J.artifacts, J.weights_check = SAVE


o, mf, L = reg_build()
lab = {k: v['result'] for k, v in o['labels'].items()}
ok('registered build (stubbed checks)', o['registered_reading'] is True and o['registration']['rows'] == 40 and len(mf['runs']) == 42)
ok('S1 labels', lab == dict(rep_label='shown', th1_cost_label='not supported (accuracy)', th2_cost_label='supported', split_label='against',
                            bias_label='shown', causal_label='not shown'), lab)
ok('S1 bias / causal label fields', o['labels']['bias_label']['reading'] == 'shown' and o['labels']['causal_label']['reading'] == 'not shown'
   and set(o['labels']['causal_label']) >= {'result', 'reading', 'bar', 'bar_rev', 'text'})
ok('rep_label carries A9 / A10 beside', 'A9 F2 - F1' in o['labels']['rep_label']['text'] and 'A10 D2 - D1' in o['labels']['rep_label']['text'])
ok('registered markdown', L[2].startswith('sha ' + SHA))
N2 = rows_of()
for d in N2:
    if d['cond'] == 'F' and d.get('hippo_T') == '2' and d['seed'] == '7':
        d['MAC_op_M'] = '27.2948'
        ac = Dc(d['AC_op_M'])
        syn = Dc('0.9') * ac + Dc('4.6') * Dc('27.2948')
        d['syn_energy_uJ'] = f'{syn:.6f}'
        d['total_op_M'] = f"{Dc(d['total_op_M']) + Dc('0.0001'):.4f}"
        for kk in ('fft', 'direct'):
            d[f'total_{kk}_uJ'] = f"{syn + Dc(d[f'neuron_model_{kk}_uJ']):.6f}"
o, _, _ = reg_build(write('raw_mac.txt', N2))
ok('F2 MAC differs -> th2 withheld (MAC count)', o['labels']['th2_cost_label']['result'] == 'withheld (MAC count)', o['labels']['th2_cost_label'])
b = J.parse_args(['--raw', raw, '--sha', SHA, '--no-code-check'])
ok('a full reading needs npz / log_root / gate_raw / weights', stops(J.build, b) is not None)


def ins_after(d, after, k, v):
    out = {}
    for kk, vv in d.items():
        out[kk] = vv
        if kk == after:
            out[k] = v
    return out


def case(name, fn, extra=()):
    rows = [dict(x) for x in rows_of()]
    rows = fn(rows) or rows
    p = write(f'bad_{len(FAILS)}_{NPASS[0]}.txt', rows, extra)
    ok(f'stop: {name}', stops(J.parse_new, p, SHA) is not None, 'no stop')


def first(c, s='42'):
    return lambda rows: [i for i, d in enumerate(rows) if d['cond'] == X[c][0] and d['pe'] == X[c][1] and d.get('hippo_T') == X[c][2]
                         and d.get('causal') == X[c][3] and d['seed'] == s][0]


def edit(c, **kv):
    def f(rows):
        rows[first(c)(rows)].update(kv)
        return rows
    return f


def pop_put(c, k, after=None, v=None):
    def f(rows):
        i = first(c)(rows)
        d = rows[i]
        val = d.pop(k) if k in d else v
        rows[i] = ins_after(d, after, k, val) if after else dict(d, **{k: val})
        return rows
    return f


ok('planted rows parse', stops(J.parse_new, raw, SHA) is None)
case('missing row', lambda r: r[1:])
case('duplicate row', lambda r: r + [dict(r[0])])
case('extra seed', lambda r: r + [dict(r[0], seed='99')])
case('empty line', lambda r: r, extra=('',))
case('non-RESULT line', lambda r: r, extra=('hello',))
case('a key given twice', lambda r: r, extra=(fmt(r_ := rows_of()[0]) + ' acc=0.1',))
case('hippo_T=3', edit('F1', hippo_T='3'))
case('hippo_T=4 token', pop_put('Fc', 'hippo_T', after='pe', v='4'))
case('causal=0 token', pop_put('F1', 'causal', after='hippo_T', v='0'))
case('hippo_T with the bias', pop_put('Fb', 'hippo_T', after='pe', v='1'))
case('causal with hippo_T', pop_put('F1', 'causal', after='hippo_T', v='1'))
case('hippo_T after seed (order)', pop_put('F1', 'hippo_T', after='seed'))
case('causal at the end (order)', pop_put('Fc', 'causal'))
case('stored-style F row (no token)', lambda r: r + [dict(STO[('F', '42')], sha=SHA)])
case('sha', edit('F1', sha='1234567'))
case('exp', edit('F1', exp='nsmt_flif_v1_shd_qa31'))
case('epochs 49', edit('F1', epochs='49', epochs_run='49'))
case('params', edit('F1', params='390145'))
case('params_used of Fb', edit('Fb', params_used='300544'))
case('params_M', edit('F1', params_M='0.390145'))
case('n_spiking_layers', edit('D1', n_spiking_layers='10'))
case('speaker subsets', edit('F1', acc_seen_train=f'{(kc(STO[("F", "42")], "acc_seen_train", 381) + 1) / 381:.6f}'))
case('acc not a count', edit('F1', acc='0.500001'))
case('syn energy != 0.9 AC + 4.6 MAC', edit('F1', syn_energy_uJ='1.000000'))
case('total_fft != syn + neuron', edit('F1', total_fft_uJ='1.000000'))
case('AC + MAC > total ops', edit('F1', total_op_M='1.0000'))
case('rho_neo of D', edit('D1', rho_neo='0.01'))
case('rho_hippo > 1', edit('F1', rho_hippo='1.5'))
case('best_epoch = epochs', edit('F1', best_epoch='50'))
case('val_acc_best not a count over 827', edit('F1', val_acc_best='0.500001'))
case('time_s not whole', edit('F1', time_s='10.5'))
ok('stored file loads (30 rows -> F4 / D4)', len(quiet(J.load_stored, STORED)) == 10)
alt = os.path.join(TMP, 'stored.txt')
open(alt, 'w').write(open(STORED).read().replace('time_s=1245 ', 'time_s=1246 ', 1))
ok('stored file changed -> stop', stops(J.load_stored, alt) is not None)
# gate
G = [dict(parse(ln), sha=SHA) for ln in open(REF) if parse(ln)['pe'] == '0' and parse(ln)['cond'] in 'FD' and len(parse(ln)['cond']) == 1]
gr = write('gate.txt', G)
ok('gate pass (planted = reference)', stops(J.gate, gr, REF, SHA) is None)
ok('gate: a field differs', stops(J.gate, write('g1.txt', [dict(G[0], macro_f1=G[0]['macro_f1'][:-1] + ('1' if G[0]['macro_f1'][-1] != '1' else '2'))] + G[1:]), REF, SHA)
   is not None)
ok('gate: extra row', stops(J.gate, write('g2.txt', G + [G[0]]), REF, SHA) is not None)
ok('gate: missing D', stops(J.gate, write('g3.txt', [g for g in G if g['cond'] == 'F']), REF, SHA) is not None)
ok('gate: another sha', stops(J.gate, gr, REF, '1234567') is not None)
ok('gate: an M row', stops(J.gate, write('g4.txt', G + [dict(parse(next(ln for ln in open(REF) if ' cond=M ' in ln)), sha=SHA)]), REF, SHA)
   is not None)
refalt = os.path.join(TMP, 'ref.txt')
open(refalt, 'w').write(open(REF).read() + '\n')
ok('gate: reference file changed', stops(J.gate, gr, refalt, SHA) is not None)
ok('gate: --gate_log_root of another suite', stops(J.gate, gr, REF, SHA, os.path.join(TMP, 'other'), NPZ) is not None)

# ============================================================== 4. real smoke folders and mutated copies
# Codex BV P1-3: the npz check
ok('npz: the snapshot passes', J.npz_check(NPZ) == NPZ == J.REG.SHD_NPZ_REAL)
lk = os.path.join(TMP, 'npz_link.npz')
os.symlink(NPZ, lk)
ok('npz: a link resolving to the snapshot passes', J.npz_check(lk) == NPZ)
if os.path.realpath(J.NPZ) != NPZ:
    ok('npz: the default path of this worktree (not the snapshot) stops', stops(J.npz_check, J.NPZ) is not None)
ok('npz: missing stops', stops(J.npz_check, os.path.join(TMP, 'none.npz')) is not None)
fk = os.path.join(TMP, 'ro', 'd', 'x.npz')
os.makedirs(os.path.dirname(fk))
open(fk, 'wb').write(b'npz')
save_np = (J.REG.SHD_NPZ_REAL, J.NPZ_SHA, J.REG.SHD_NPZ_SHA)
J.REG.SHD_NPZ_REAL, J.NPZ_SHA = fk, hashlib.sha256(b'npz').hexdigest()
J.REG.SHD_NPZ_SHA = J.NPZ_SHA
try:
    ok('npz: a file with a write bit stops', stops(J.npz_check, fk) is not None)
    os.chmod(fk, 0o444)
    ok('npz: a writable folder stops', stops(J.npz_check, fk) is not None)
    os.chmod(os.path.dirname(fk), 0o555)
    ok('npz: a writable parent folder stops', stops(J.npz_check, fk) is not None)
    os.chmod(os.path.dirname(os.path.dirname(fk)), 0o555)
    ok('npz: read-only file / folder / parent passes', stops(J.npz_check, fk) is None)
    J.NPZ_SHA = '0' * 64
    ok('npz: another sha256 stops', stops(J.npz_check, fk) is not None)
finally:
    J.REG.SHD_NPZ_REAL, J.NPZ_SHA, J.REG.SHD_NPZ_SHA = save_np
    os.chmod(os.path.dirname(os.path.dirname(fk)), 0o755)
    os.chmod(os.path.dirname(fk), 0o755)
yte, sub = J.load_test(NPZ)
smoke = {}
for ln in open(SMOKE_RAW):
    d = J.tokens(ln, 'smoke')
    smoke[SMOKE_KEY[os.path.basename(os.path.dirname(d['dir'])).split('+')[1]]] = d
ok('smoke rows: 10 keys', set(smoke) == set(X) | {'gateF', 'gateD'})
for key, d in sorted(smoke.items()):
    c = {'gateF': 'F4', 'gateD': 'D4'}.get(key, key)
    if key in X:
        ok(f'smoke {key}: label_of', J.label_of(d, key) == key)
    msg = stops(J.check_row, d, key, c, epochs='1')
    ok(f'smoke {key}: row', msg is None, msg)
    ext = {}
    msg = stops(lambda: ext.update(dict(zip(('ext', 'man'), J.run_check(d, key, '42', SMOKE_LOG, yte, sub, epoch=None if key.startswith('gate') else 1)))))
    ok(f'smoke {key}: run folder', msg is None, msg)
    ok(f'smoke {key}: MAC = registered', d['MAC_op_M'] == J.MAC_REG[c])
ok('smoke: the 50-epoch default refuses a 1-epoch run', stops(J.run_check, smoke['Fc'], 'Fc', '42', SMOKE_LOG, yte, sub) is not None)
ok('smoke: another condition refused', stops(J.run_check, smoke['Fc'], 'F1', '42', SMOKE_LOG, yte, sub, epoch=1) is not None)
ok('smoke: another root refused', stops(J.run_check, smoke['Fc'], 'Fc', '42', os.path.join(HERE, 'log'), yte, sub, epoch=1) is not None)

import numpy as np  # noqa: E402
import torch  # noqa: E402


def rehash(dst):
    with open(os.path.join(dst, 'log', 'run_hashes.sha256'), 'w') as f:
        for f_ in J.RUN_HASH_FILES:
            f.write(f'{J.sha256(os.path.join(dst, f_))}  {f_}\n')


def copy_run(key, name, base=None):
    d = {k: v for k, v in smoke[key].items() if not k.startswith('_')}
    J.check_row(d, key, {'gateF': 'F4', 'gateD': 'D4'}.get(key, key), epochs='1')
    q = d['dir'].split('/')
    lr = os.path.join(TMP, name, 'log', 'sx')
    dst = os.path.join(lr, 'SHD', q[-3], q[-2], base or q[-1])
    shutil.copytree(d['dir'], dst, symlinks=True)
    cp = os.path.join(dst, 'model_state', 'config.pt')
    cfg = torch.load(cp, map_location='cpu')
    cfg.update(save_result_path=dst, save_log_path=dst + '/log', save_model_state_path=dst + '/model_state')
    torch.save(cfg, cp)
    rehash(dst)
    d['dir'] = dst
    return d, lr, dst


def csv_set(p, col, val, row=0):
    with open(p, newline='') as f:
        rows = list(csv.reader(f))
    rows[1 + row][rows[0].index(col)] = val
    with open(p, 'w', newline='') as f:
        csv.writer(f).writerows(rows)


def mut(name, key, fn, re_hash=True, base=None, expect_stop=True):
    d, lr, dst = copy_run(key, f'm{NPASS[0]}_{len(FAILS)}', base)
    fn(d, dst)
    if re_hash:
        rehash(dst)
    msg = stops(J.run_check, d, key, '42', lr, yte, sub, epoch=None if key.startswith('gate') else 1)
    ok(f'mutation {name}: {"stop" if expect_stop else "no stop"}', (msg is not None) == expect_stop, msg)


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


def sd_edit(fn, f_='checkpoint.pth'):
    def g(d, dst):
        p = os.path.join(dst, 'model_state', f_)
        sd = torch.load(p, map_location='cpu')
        fn(sd)
        torch.save(sd, p)
    return g


mut('copy unchanged', 'Fc', lambda d, dst: None, expect_stop=False)
mut('copy unchanged (gate D)', 'gateD', lambda d, dst: None, expect_stop=False)
mut('cfg attn_causal 0', 'Fc', cfg_set(attn_causal=0))
mut('cfg ssa_pe 1', 'Fc', cfg_set(ssa_pe=1))
mut('cfg hippo_T float', 'F1', cfg_set(hippo_T=1.0))
mut('cfg cond', 'Dc', cfg_set(cond='F'))
mut('cfg extra key', 'Fc', cfg_set(extra=1))
mut('cfg missing key', 'Fc', cfg_set(lr=KeyError))
mut('cfg best_val_acc', 'Fc', cfg_set(best_val_acc=0.5))
mut('cfg model_params_used', 'Fb', cfg_set(model_params_used=300544))
mut('cfg neo_key_mem', 'Fc', cfg_set(neo_key_mem='lif'))
mut('KEYSIG: extra tensor', 'Fc', sd_edit(lambda sd: sd.__setitem__('extra.weight', torch.zeros(1))))
mut('KEYSIG: best+model.pt', 'Fc', sd_edit(lambda sd: sd.pop(sorted(sd)[0]), 'best+model.pt'))
mut('hippocampus LIF b', 'F2', sd_edit(lambda sd: sd['encoding.emb_lif.neuron.b'].mul_(0.5)))
mut('non-finite weight', 'Db', sd_edit(lambda sd: sd[next(k for k in sorted(sd) if k.endswith('.weight') and sd[k].numel() > 1)].view(-1)[0]
                                       .fill_(float('inf'))))
mut('final+result score', 'Fc', lambda d, dst: csv_set(os.path.join(dst, 'log', 'final+result.csv'), 'score', '0.1'))
mut('final+result MAC', 'Fc', lambda d, dst: csv_set(os.path.join(dst, 'log', 'final+result.csv'), 'MAC_op_M', '45.5271'))
mut('best_epoch.txt', 'Fc', lambda d, dst: open(os.path.join(dst, 'log', 'best_epoch.txt'), 'w').write('0 0.1\n'))
mut('best_log val_acc', 'Fc', lambda d, dst: csv_set(os.path.join(dst, 'log', 'best_log_0.csv'), 'val_acc', '0.999'))
mut('speaker_result acc_spk4', 'Fc', lambda d, dst: csv_set(os.path.join(dst, 'log', 'speaker_result.csv'), 'acc_spk4', '0.999999'))
mut('neuron_energy rho > 1', 'Fc', lambda d, dst: csv_set(os.path.join(dst, 'log', 'neuron_energy.csv'), 'rho', '1.5'))
mut('attn_ops av beyond the bound', 'Fc', lambda d, dst: csv_set(os.path.join(dst, 'log', 'attn_ops.csv'), 'av_adds_per_sample', '1e12'))
mut('attn_ops energy != 0.9 pJ x adds', 'Db', lambda d, dst: csv_set(os.path.join(dst, 'log', 'attn_ops.csv'), 'attn_uJ', '1.0'))
mut('diag missing value', 'Fc', lambda d, dst: csv_set(os.path.join(dst, 'log', 'diag.csv'), 'gnorm_neo', '', row=1))


def probs_edit(d, dst):
    p = os.path.join(dst, 'log', 'test_probs.npz')
    z = dict(np.load(p))
    z['P'] = np.roll(z['P'], 1, axis=1)
    np.savez(p, **z)
    os.replace(p + '.npz', p) if os.path.exists(p + '.npz') else None


mut('test_probs changed', 'Fc', probs_edit)
mut('run hash record: logargs.txt changed after the run', 'Fc', lambda d, dst: open(os.path.join(dst, 'logargs.txt'), 'a').write('x'),
    re_hash=False)
mut('linked checkpoint.pth', 'Fc', lambda d, dst: (os.remove(os.path.join(dst, 'model_state', 'checkpoint.pth')),
                                                   os.symlink(os.path.join(smoke['Fc']['dir'], 'model_state', 'checkpoint.pth'),
                                                              os.path.join(dst, 'model_state', 'checkpoint.pth'))))
mut('folder name: base without _cz', 'Fc', lambda d, dst: None,
    base='seed42_rec0_tau2.0_wmfull_neopop_lif-both-a0.5_xaT4_nope_xaquery_ng1_nresms_nalif_psi0.5_nromemd_ts1_nlr_f0_wdx')

# ============================================================== 5. weight list, manifest, code check, command line
WR = os.path.join(TMP, 'w', 'log')
files = {}
for su, n in ((SG, 1), (SM, 2), ('flif-v1-mitbih-qa33-repro', 1), ('flif-v1-mitbih-qa33t', 1)):
    for i in range(n):
        rd = os.path.join(WR, su, 'X', f'r{i}')
        os.makedirs(os.path.join(rd, 'model_state'))
        os.makedirs(os.path.join(rd, 'log'))
        fl = J.WEIGHT_FILES if su.startswith('flif-v1-shd') else J.REG.MIT_RUN_FILES
        for f_ in fl:
            p = os.path.join(rd, f_)
            open(p, 'wb').write(f'{su}{i}{f_}'.encode())
            files[p] = (su, rd, f_)
open(os.path.join(WR, SM, 'X', 'r0', 'log', 'notes.txt'), 'w').write('not listed')


def h(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def wlist(name, lines):
    p = os.path.join(TMP, 'w', name)
    open(p, 'w').write(''.join(lines))
    return p


os.makedirs(os.path.join(TMP, 'w', 'results'))
RV = os.path.join(TMP, 'w', 'results', J.REG.REEVAL)
open(RV, 'w').write('{}')
files[RV] = ('results', None, None)
open(os.path.join(WR, 'flif-v1-mitbih-qa33t', 'X', 'r0', 'log', 'confusion_matrix.csv'), 'w').write('not listed (MIT-BIH)')
LINES = [f'{h(p)}  {p}\n' for p in sorted(files)]
runs = {}
for p, (su, rd, f_) in files.items():
    if su in (SG, SM) and rd:
        runs.setdefault(rd, dict(dir=rd, files={}))['files'][f_] = h(p)
NW = J.REG.N_WEIGHTS
J.REG.N_WEIGHTS = len(LINES)
try:
    r = quiet(J.weights_check, wlist('ok', LINES), runs, WR)
    ok('weight list pass', r['files'] == len(LINES) and r['shd_files'] == 12, r)
    ok('weight list: a changed hash', stops(J.weights_check, wlist('b1', [('0' * 64) + LINES[0][64:]] + LINES[1:]), runs, WR) is not None)
    ok('weight list: a line listed twice', stops(J.weights_check, wlist('b2', LINES[1:] + [LINES[1]]), runs, WR) is not None)
    ok('weight list: a malformed line', stops(J.weights_check, wlist('b4', LINES[:-1] + ['xx  y\n']), runs, WR) is not None)
    r2 = json.loads(json.dumps(runs))
    next(iter(r2.values()))['files']['model_state/checkpoint.pth'] = '1' * 64
    ok('weight list: a hash the judge read differs', stops(J.weights_check, wlist('ok2', LINES), r2, WR) is not None)
    ok('weight list: an SHD file the judge did not read', stops(J.weights_check, wlist('ok3', LINES), dict(list(runs.items())[1:]), WR)
       is not None)
    J.REG.N_WEIGHTS = len(LINES) - 1
    ok('weight list: a file on disk not listed', stops(J.weights_check, wlist('b3', LINES[1:]), runs, WR) is not None)
    for nm, key in (('the re-evaluation json', RV), ('an MIT-BIH final+result.csv', 'flif-v1-mitbih-qa33t/X/r0/log/final+result.csv')):
        ok(f'weight list: {nm} not listed', stops(J.weights_check, wlist('b5', [x for x in LINES if not x.rstrip().endswith(key)]), runs, WR)
           is not None)
    J.REG.N_WEIGHTS = len(LINES)
    ok('weight list: MIT-BIH CSV files and the json are part of the set', r['files'] == 4 * 3 + 5 * 2 + 1)
    J.REG.N_WEIGHTS = 232
    ok('weight list: the old count 232 stops', stops(J.weights_check, wlist('ok4', LINES), runs, WR) is not None)
finally:
    J.REG.N_WEIGHTS = NW
ok('N_WEIGHTS = 329 (42 x 4 + 32 x 5 + 1)', J.REG.N_WEIGHTS == 329 == 42 * 4 + 32 * 5 + 1)
ok('listed(): the shared file-set rule', J.listed('run_hashes.sha256', SM) and not J.listed('run_hashes.sha256', 'flif-v1-mitbih-qa33t')
   and J.listed('neuron_energy.csv', 'flif-v1-mitbih-qa33-repro') and not J.listed('neuron_energy.csv', SG) and J.listed('a.pth', SG))

man_save = J.MANIFEST
J._MAN.clear()
m = J.manifest()
ok('manifest layout', set(m['cond']) == set(X) | {'gateF', 'gateD'} and m['cond']['Dc']['attn_causal'] == 1 and m['cond']['gateF']['epoch'] == 1
   and m['cond']['Fb']['ssa_pe'] == 1 and m['cond']['F2']['hippo_T'] == 2 and m['cond']['Fc']['cond'] == 'F')
alt = os.path.join(TMP, 'man.json')
open(alt, 'w').write(open(man_save).read().replace('"attn_causal": 1', '"attn_causal": 0', 1))
J.MANIFEST = alt
J._MAN.clear()
ok('manifest digest mismatch', stops(J.manifest) is not None)
J.MANIFEST = man_save
J._MAN.clear()
J.manifest()

ok('outside_change: an outside file', J.outside_change(['NSMT/nsmt_flif_v1/classification/layers.py']) != [])
ok('outside_change: registered files pass', J.outside_change(sorted(J.TRAIN_CHANGED | J.NONTRAIN)) == [])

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
ok('blob_problems: a changed blob', J.blob_problems(lambda f: 'x' if f.endswith('/config.py') else J.TRAIN_BLOBS[f]) == [
    'NSMT/nsmt_flif_v1/classification/config.py'])
msg = stops(J.code_same, J.BASE_SHA)
ok('code_same(BASE_SHA) stops (training files differ from the reviewed ones)', msg is not None and 'TRAIN_BLOBS' in msg, msg)
ok('registered_code: a non-tag sha stops', stops(J.registered_code, J.BASE_SHA) is not None)

out1 = os.path.join(TMP, 'out1')
args = ['--raw', raw, '--sha', SHA, '--out', out1, '--rows-only', '--no-code-check']
ok('main writes', stops(J.main, args) is None and all(os.path.isfile(os.path.join(out1, f)) for f in ('decision.json', 'summary.md')))
ok('decision.json', json.load(open(os.path.join(out1, 'decision.json')))['readings']['A1'] == 'shown')
ok('main: no overwrite', stops(J.main, args) is not None)
existed = os.path.exists(J.REG_OUT)
ok('main: the registered folder refuses --rows-only', stops(J.main, args[:4] + ['--out', J.REG_OUT] + args[6:]) is not None)
ok('main: nothing written to the registered folder', os.path.exists(J.REG_OUT) == existed)
ok('main: --out required', stops(J.main, args[:4] + ['--rows-only', '--no-code-check']) is not None)
ok('precheck (the snapshot npz)', stops(J.main, ['--precheck', '--sha', SHA, '--no-code-check', '--npz', NPZ]) is None)
if os.path.realpath(J.NPZ) != NPZ:
    ok('precheck: the default npz of this worktree (not the snapshot) stops', stops(J.main, ['--precheck', '--sha', SHA, '--no-code-check']) is not None)
ok('precheck: the code check runs', stops(J.main, ['--precheck', '--sha', J.BASE_SHA]) is not None)
ok('--gate', stops(J.main, ['--gate', '--raw', gr, '--sha', SHA]) is None)
ok('--gate with the gate run folders of another suite', stops(J.main, ['--gate', '--raw', gr, '--sha', SHA, '--gate_log_root', SMOKE_LOG,
                                                                       '--npz', NPZ]) is not None)

shutil.rmtree(TMP, ignore_errors=True)
print(f'{NPASS[0]} PASS / {len(FAILS)} FAIL')
sys.exit(1 if FAILS else 0)
