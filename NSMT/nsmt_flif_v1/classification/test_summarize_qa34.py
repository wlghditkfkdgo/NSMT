"""MODI 2026-12-24 (qa34 / C-i): tests of summarize_qa34.py on planted rows (synthetic rows; no evaluation output used).
Each case writes 20 rows + a precheck file into a temporary folder, runs the judge with --no-git, and checks the readings or the STOP.
Codex BW P1-7: the default fixture is valid under every schema / range / gate-consistency check (the old fixture contradicted its own
gates), and each contradiction is a STOP case. The registered masks / permutations / donor pairing are regenerated here independently
(numpy, the generator of causal_diag_qa34.py re-implemented) and must hash to the judge's pins. Stored metrics / folders come from the
stored RESULT rows through the judge's own reader (the judge compares rows with them).
usage (classification folder): python -I -B test_summarize_qa34.py"""
import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
SEEDS = (42, 7, 2026, 123, 1024)
NTOK = {'mb': 11, 'shd': 100}
NTEST = {'mb': 32833, 'shd': 2264}
CUTS = {'mb': (3, 6, 9), 'shd': (25, 50, 75)}
POS = {'mb': (3, 6, 9, 10), 'shd': (25, 50, 75, 99)}
CONDS = ('full', 'causal', 'rand0', 'rand1', 'rand2')
SHA = 'ab' * 20
N_PASS = N_FAIL = 0
_sp = importlib.util.spec_from_file_location('j34', os.path.join(HERE, 'summarize_qa34.py'))
J = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(J)
REF = J.stored_refs()


# ---------------------------------------------------------------------------------------------------------- the registered pairings
def derangement(n, seed):
    g = np.random.default_rng(seed)
    for _ in range(1000):
        p = g.permutation(n)
        if not (p == np.arange(n)).any():
            return p
    raise RuntimeError('no derangement')


def rand_mask(N, draw):
    g = np.random.default_rng(3400 + 1000 * draw + N)
    M = np.zeros((N, N), dtype=int)
    for i in range(N):
        M[i, i] = 1
        others = [j for j in range(N) if j != i]
        if i:
            M[i, g.choice(others, size=i, replace=False)] = 1
    return M.tolist()


def perm_index(N, d, kind):
    idx = np.arange(N)
    if kind == 'perm':
        idx[:d] = derangement(d, 3500 + d)
    else:
        idx[d - 2], idx[d - 1] = d - 1, d - 2
    return [int(x) for x in idx]


def rolled(N, d):
    """another valid prefix derangement (a cyclic shift), not the registered one"""
    return [int(x) for x in np.roll(np.arange(d), 1)] + list(range(d, N))


CANON = {t: dict(masks={f'rand{r}': rand_mask(NTOK[t], r) for r in range(3)},
                 perm_index={f'{kd}{d}': perm_index(NTOK[t], d, kd) for kd in ('perm', 'swap') for d in POS[t]},
                 donor=hashlib.sha256(derangement(NTEST[t], 3499).astype(np.int64).tobytes()).hexdigest()) for t in NTOK}


def gates(t, m):
    g = {'plain_eq_full': True, 'qkv_same_masks': True, 'rows_full': True, 'metric_repro': True, 'state_same': True}
    if t == 'shd':
        g['test_probs_sha256'] = True
        g['shd_macro_f1'] = True
    for c in CUTS[t]:
        for x in ('causal_prefix_Z', 'causal_prefix_S', 'causal_prefix_B', 'prefix_q', 'prefix_kv'):
            g[f'suffix{c}_{x}'] = True
    for kd in ('perm', 'swap'):
        for d in POS[t]:
            g[f'{kd}{d}_kv'] = True
            if m == 'D':
                for x in ('q', 'Z', 'qall', 'Zall', 'SB', 'pred'):
                    g[f'{kd}{d}_D_{x}'] = True
    return g


def precheck():
    return {f'{t}:{m}:{s}': dict(ckpt=hashlib.sha256(f'ck{t}{m}{s}'.encode()).hexdigest(), config=hashlib.sha256(f'cf{t}{m}{s}'.encode()).hexdigest(),
                                 dir=REF[f'{t}:{m}:{s}'][0], **({'test_probs': hashlib.sha256(f'tp{m}{s}'.encode()).hexdigest()} if t == 'shd' else {}))
            for t in NTOK for m in 'FD' for s in SEEDS}


PC = precheck()


def stored_count(t, m, s):
    return round(REF[f'{t}:{m}:{s}'][2]['acc'] * NTEST[t])


def mk(t, m, s, v):
    """MIT-BIH: v = macro-F1 (accuracy from the stored count); SHD: v = correct count (macro-F1 = the stored one)"""
    n = NTEST[t]
    if t == 'mb':
        c = stored_count(t, m, s)
        return dict(f1=v, acc=c / n, correct=c, n=n)
    return dict(acc=v / n, macro_f1=REF[f'{t}:{m}:{s}'][2]['macro_f1'], correct=v, n=n)


def qd(v, n):
    return dict(mean=v, median=v, p10=v, p90=v, frac_ge_005=1.0 if v >= 0.05 else 0.0, max=v, min=v, zero_count=n if v == 0 else 0, n=n)


def row(t, m, s, causal_d, rand_d, rq=0.3):
    """causal_d / rand_d: offsets from the stored full value (MIT-BIH macro-F1 units, SHD counts)"""
    n, N = NTEST[t], NTOK[t]
    k = f'{t}:{m}:{s}'
    base = REF[k][2]['f1'] if t == 'mb' else stored_count(t, m, s)
    metrics = {'plain': mk(t, m, s, base), 'full': mk(t, m, s, base), 'causal': mk(t, m, s, base + causal_d),
               **{f'rand{i}': mk(t, m, s, base + r) for i, r in enumerate(rand_d)}}
    F = m == 'F'
    pr = {}
    for kd in ('perm', 'swap'):
        for d in POS[t]:
            pr[f'{kd}{d}'] = dict(rq=qd(rq if F else 0.0, n), rq_other=qd(1.0, n), z_rel=qd(0.1 if F else 0.0, n), q_norm=qd(10.0, n),
                                  dq_abs=qd(3.0 if F else 0.0, n), attn_flip=0.01 if F else 0.0, block_flip=0.01 if F else 0.0,
                                  pred_flip=0.01 if F else 0.0, changed_sample_frac=1.0, changed_token_frac=(d / N) * 0.5,
                                  last_nonzero_pred_dist=dict(before_mean=1.5, after_mean=1.2, n_defined=n),
                                  swap_identical_frac=0.1 if kd == 'swap' else None, D_z_all_maxabs=None if F else 0.0)
    suf = {}
    for c in CUTS[t]:
        for mo in ('full', 'causal'):
            ca = mo == 'causal'
            suf[f'{c}_{mo}'] = dict(z_rel=0.0 if ca else 0.2, z_maxabs=0.0 if ca else 1.0, z_max=5.0, attn_flip=0.0 if ca else 0.01,
                                    block_flip=0.0 if ca else 0.01, pred_flip=0.1, changed_sample_frac=1.0, changed_token_frac=(N - c) / N * 0.5,
                                    orig_nonzero_suffix_mean=(N - c) * 0.5, donor_nonzero_suffix_mean=(N - c) * 0.5, kv_changed_sample_frac=1.0)
    return dict(key=k, task=t, model=m, seed=s, cond=('rd_pop_lif_memd' if F else 'spkall_lif') if t == 'mb' else f'{m}_pe0',
                stored_dir=REF[k][0], stored_sha=REF[k][1], ckpt_sha256=PC[k]['ckpt'], config_sha256=PC[k]['config'], eval_sha=SHA,
                backend=dict(J.BACKEND), smoke=False, n=n, N=N, stored_metric=dict(REF[k][2]), metrics=metrics,
                repro=None if t == 'mb' else dict(P_max_abs=0.0, argmax_mismatch=0, test_probs_sha256=PC[k]['test_probs'], macro_f1_absdiff=0.0),
                pred_flip={c: 0 if c == 'full' else 100 for c in CONDS}, pred_rule_vs_argmax={c: 0 for c in ('plain',) + CONDS},
                firing={c: dict(attn=0.03 if c == 'full' else 0.02, block=0.1, attn_flip=0.0 if c == 'full' else 0.01,
                                block_flip=0.0 if c == 'full' else 0.01) for c in CONDS},
                future_score_share=0.45, diag_score_share=0.05, future_offdiag_score_share=0.47, future_pair_fraction=(N - 1) / (2 * N),
                future_current_share=dict(pooled=0.3, nonzero_row_mean=0.3, rows_total=4 * n * N, rows_used=4 * n * N, zero_row_fraction=0.0),
                suffix=suf, perm=pr, masks=copy.deepcopy(CANON[t]['masks']), perm_index=copy.deepcopy(CANON[t]['perm_index']),
                donor_sha256=CANON[t]['donor'], gates=gates(t, m), time_s=1.0, state_sha256_before='a' * 64, state_sha256_after='a' * 64,
                peak_mem_GiB=1.0)


def default_rows():
    R = {}
    for s in SEEDS:
        R[('mb', 'F', s)] = row('mb', 'F', s, -0.01, [-0.01] * 3)            # J1 -1.0 5 / 5 drop; J2 0 -> not shown
        R[('mb', 'D', s)] = row('mb', 'D', s, -0.01, [+0.01] * 3)            # J1 drop; J2 -2.0 -> causal lower
        R[('shd', 'F', s)] = row('shd', 'F', s, -20, [-40] * 3)              # J1 -0.883 drop; J2 +0.883 -> higher
        R[('shd', 'D', s)] = row('shd', 'D', s, -2, [-2] * 3)                # J1 -0.088 -> not shown
    return R


def run(R, mutate_dir=None, pc=None, pin_override=None):
    with tempfile.TemporaryDirectory() as td:
        rd = os.path.join(td, 'rows'); os.makedirs(rd)
        for (t, m, s), r in R.items():
            with open(os.path.join(rd, f'{t}_{m}_seed{s}.json'), 'w') as f:
                json.dump(r, f)
        if mutate_dir:
            mutate_dir(rd)
        pp = os.path.join(td, 'pre.json')
        with open(pp, 'w') as f:
            json.dump(pc or PC, f)
        pin = pin_override or hashlib.sha256(open(pp, 'rb').read()).hexdigest()
        out = os.path.join(td, 'out')
        args = ['--rows', rd, '--out', out, '--expect-sha', SHA, '--no-git', '--precheck', pp, '--precheck-pin', pin]
        p = subprocess.run([PY, '-I', '-B', os.path.join(HERE, 'summarize_qa34.py')] + args, capture_output=True, text=True)
        dec = json.load(open(os.path.join(out, 'decision.json'))) if p.returncode == 0 else None
        return p.returncode, p.stdout + p.stderr, dec


def expect(name, cond):
    global N_PASS, N_FAIL
    if cond:
        N_PASS += 1
    else:
        N_FAIL += 1
        print('FAIL', name)


def expect_stop(name, R, **kw):
    rc, out, _ = run(R, **kw)
    expect(f'stop: {name}', rc != 0 and 'STOP (summarize_qa34)' in out)


def P(dec):
    return {p['id']: p for p in dec['predictions']}


def main():
    for t in NTOK:                                                # the independent regeneration hashes to the judge's pins
        expect(f'{t} masks pin', J.canon(CANON[t]['masks']) == J.PIN[t]['masks'])
        expect(f'{t} perm pin', J.canon(CANON[t]['perm_index']) == J.PIN[t]['perm_index'])
        expect(f'{t} donor pin', CANON[t]['donor'] == J.PIN[t]['donor'])
    expect('gate table = judge', all(set(gates(t, m)) == J.gate_keys(t, m) for t in NTOK for m in 'FD'))
    rc, out, dec = run(default_rows())
    expect('default runs', rc == 0)
    if rc != 0:
        print(out)
        return finish()
    r = dec['readings']
    expect('mb:F J1 drop', r['J1']['mb:F']['label'] == 'drop shown')
    expect('mb:F J1 mean', abs(r['J1']['mb:F']['mean'] + 1.0) < 1e-9)
    expect('mb:F J2 not shown', r['J2']['mb:F']['label'] == 'not shown')
    expect('mb:F cell', r['cell']['mb:F'] == 'causal drop shown, selectivity not shown')
    expect('mb:D J2 lower', r['J2']['mb:D']['label'] == 'causal lower shown')
    expect('mb:D cell', r['cell']['mb:D'] == 'greater drop under causal than matched random masking')
    expect('shd:F J1 exact', r['J1']['shd:F']['exact'][0] == '-250/283')        # 100 * -20 / 2264
    expect('shd:F J2 higher', r['J2']['shd:F']['label'] == 'causal higher shown')
    expect('shd:F cell', r['cell']['shd:F'] == 'causal less harmful than matched random masking')
    expect('shd:D J1 not shown', r['J1']['shd:D']['label'] == 'not shown')
    expect('shd:D cell', r['cell']['shd:D'] == 'causal metric effect not shown')
    expect('J4 shown', r['J4']['mb']['label'] == 'shown' and r['J4']['shd']['label'] == 'shown')
    rep = r['report']
    expect('J3 mb:D random rise', rep['J3']['mb:D']['label'] == 'random rise shown')
    expect('J3 shd:F random drop', rep['J3']['shd:F']['label'] == 'random drop shown')
    expect('J3 mb:F random drop', rep['J3']['mb:F']['label'] == 'random drop shown')
    expect('per-draw keys', set(rep['per_draw']['mb:F']) == {f'causal-rand{i}' for i in range(3)} | {f'rand{i}-full' for i in range(3)})
    expect('lodo keys', set(rep['lodo']['shd:F']) == {f'without rand{i}' for i in range(3)})
    expect('lodo value', abs(rep['lodo']['mb:D']['without rand0']['mean'] + 2.0) < 1e-9)
    p = P(dec)
    expect('P1 units', p['P1']['units'] == {'mb:F': 'right', 'mb:D': 'right', 'shd:F': 'right', 'shd:D': 'wrong'} and p['P1']['overall'] == 'wrong')
    expect('P2 units', p['P2']['units'] == {'mb:F': 'right', 'mb:D': 'wrong', 'shd:F': 'wrong', 'shd:D': 'right'})
    expect('P3 right', p['P3']['overall'] == 'right' and p['P3']['units'] == {'mb': 'right', 'shd': 'right'})
    expect('P4 prerequisite', p['P4']['overall'].startswith('prerequisite'))
    expect('P5 right', p['P5']['overall'] == 'right' and len(p['P5']['units']) == 10)
    expect('P6 units', p['P6']['units'] == {'mb:F': 'wrong', 'mb:D': 'wrong', 'shd:F': 'wrong', 'shd:D': 'wrong'})   # 100 flips: 0.30 % / 4.4 %
    expect('P7 right', p['P7']['overall'] == 'right')
    # 4 of 5 rule: one seed positive
    R = default_rows()
    R[('mb', 'F', 1024)] = row('mb', 'F', 1024, +0.005, [-0.01] * 3)
    rc, out, dec = run(R)
    expect('4 of 5 still drop (mean -0.7)', rc == 0 and dec['readings']['J1']['mb:F']['label'] == 'drop shown' and dec['readings']['J1']['mb:F']['n_neg'] == 4)
    # 3 of 5 -> not shown even with a large mean
    R = default_rows()
    for s in (123, 1024):
        R[('mb', 'F', s)] = row('mb', 'F', s, +0.001, [-0.01] * 3)
    R[('mb', 'F', 42)] = row('mb', 'F', 42, -0.12, [-0.01] * 3)
    rc, out, dec = run(R)
    expect('3 of 5 not shown', rc == 0 and dec['readings']['J1']['mb:F']['label'] == 'not shown')
    # mean at the MIT-BIH boundary -> withheld; P1 unit withheld
    R = default_rows()
    for s in SEEDS:
        R[('mb', 'D', s)] = row('mb', 'D', s, -0.005, [+0.01] * 3)
    rc, out, dec = run(R)
    expect('boundary withheld', rc == 0 and dec['readings']['J1']['mb:D']['label'] == 'withheld (boundary)'
           and dec['readings']['cell']['mb:D'] == 'withheld (boundary)')
    expect('P1 unit withheld', rc == 0 and P(dec)['P1']['units']['mb:D'] == 'withheld')
    # SHD exact: -12 counts in 5 seeds = -0.530 -> drop; 4 x -12 and +2 -> mean -0.406 not shown
    R = default_rows()
    for s in SEEDS:
        R[('shd', 'D', s)] = row('shd', 'D', s, -12, [-2] * 3)
    rc, out, dec = run(R)
    expect('shd exact drop', rc == 0 and dec['readings']['J1']['shd:D']['label'] == 'drop shown')
    R[('shd', 'D', 1024)] = row('shd', 'D', 1024, +2, [-2] * 3)
    rc, out, dec = run(R)
    expect('shd exact not shown', rc == 0 and dec['readings']['J1']['shd:D']['label'] == 'not shown')
    # J1 rise
    R = default_rows()
    for s in SEEDS:
        R[('shd', 'D', s)] = row('shd', 'D', s, +20, [-2] * 3)
    rc, out, dec = run(R)
    expect('rise', rc == 0 and dec['readings']['cell']['shd:D'] == 'causal mask raised the metric')
    # J4 one seed below / at the boundary / swap not used
    R = default_rows()
    R[('mb', 'F', 7)] = row('mb', 'F', 7, -0.01, [-0.01] * 3, rq=0.049)
    rc, out, dec = run(R)
    expect('J4 not shown', rc == 0 and dec['readings']['J4']['mb']['label'] == 'not shown' and dec['readings']['J4']['mb']['n_ge'] == 4)
    R = default_rows()
    R[('shd', 'F', 7)] = row('shd', 'F', 7, -20, [-40] * 3, rq=0.05)
    rc, out, dec = run(R)
    expect('J4 boundary withheld', rc == 0 and dec['readings']['J4']['shd']['label'] == 'withheld (boundary)')
    expect('P3 unit withheld', rc == 0 and P(dec)['P3']['units']['shd'] == 'withheld')
    R = default_rows()
    for d in POS['mb']:
        R[('mb', 'F', 7)]['perm'][f'swap{d}']['rq'] = qd(0.0, NTEST['mb'])
    rc, out, dec = run(R)
    expect('swap not in J4', rc == 0 and dec['readings']['J4']['mb']['label'] == 'shown')
    # P6 integer boundary (Codex BW P2-13): SHD flips summing to exactly 10 % -> not > 10 %
    R = default_rows()
    for s, k in zip(SEEDS, (219, 231, 232, 223, 227)):
        R[('shd', 'F', s)]['pred_flip']['causal'] = k
    rc, out, dec = run(R)
    expect('P6 exactly 10 % is wrong', rc == 0 and P(dec)['P6']['units']['shd:F'] == 'wrong')
    for s in SEEDS:
        R[('shd', 'F', s)]['pred_flip']['causal'] = 227
    for s in SEEDS:
        R[('mb', 'D', s)]['pred_flip']['causal'] = 330                     # 100 x 1,650 = 165,000 > 5 x 32,833 = 164,165
    rc, out, dec = run(R)
    expect('P6 above 10 % right', rc == 0 and P(dec)['P6']['units']['shd:F'] == 'right')
    expect('P6 above 1 % right', rc == 0 and P(dec)['P6']['units']['mb:D'] == 'right')
    # P5 boundary withheld, P7 one checkpoint wrong
    R = default_rows()
    R[('mb', 'D', 7)]['future_score_share'] = (11 - 1) / 22 + 0.10
    R[('shd', 'D', 7)]['firing']['rand1']['attn'] = 0.03
    rc, out, dec = run(R)
    expect('P5 boundary withheld', rc == 0 and P(dec)['P5']['units']['mb:D:7'] == 'withheld' and P(dec)['P5']['overall'] == 'withheld')
    expect('P7 wrong', rc == 0 and P(dec)['P7']['units']['shd:D:7'] == 'wrong' and P(dec)['P7']['overall'] == 'wrong')
    # ---- fail-closed
    def rm(n):
        return lambda d: os.remove(os.path.join(d, n))

    def dup_key(d):
        p = os.path.join(d, 'mb_F_seed7.json')
        s = open(p).read()
        open(p, 'w').write(s[:-1] + ', "smoke": false}')

    def symlink(d):
        p, q = os.path.join(d, 'mb_F_seed7.json'), os.path.join(os.path.dirname(d), 'real.json')
        os.rename(p, q)
        os.symlink(q, p)
    expect_stop('missing row', default_rows(), mutate_dir=rm('mb_F_seed42.json'))
    expect_stop('extra row', default_rows(), mutate_dir=lambda d: json.dump({}, open(os.path.join(d, 'mb_F_seed43.json'), 'w')))
    expect_stop('claim file left', default_rows(), mutate_dir=lambda d: open(os.path.join(d, 'mb_F_seed42.json.claim'), 'w').close())
    expect_stop('duplicate JSON key', default_rows(), mutate_dir=dup_key)
    expect_stop('symlinked row', default_rows(), mutate_dir=symlink)
    tri = lambda N: [[1 if j <= i else 0 for j in range(N)] for i in range(N)]
    mbF, mbD, shF, shD = ('mb', 'F', 7), ('mb', 'D', 7), ('shd', 'F', 7), ('shd', 'D', 7)

    def every(f):
        return lambda R: [f(R[k]) for k in R]

    def tamper_full(R):                        # full, plain and stored_metric changed together (stored values are re-read)
        for d in (R[mbF]['metrics']['full'], R[mbF]['metrics']['plain'], R[mbF]['stored_metric']):
            d['f1'] += 0.01
    for name, f in [
        ('smoke row', lambda R: R[('mb', 'F', 42)].__setitem__('smoke', True)),
        ('eval sha', lambda R: R[shD].__setitem__('eval_sha', 'cd' * 20)),
        ('ckpt sha', lambda R: R[shF].__setitem__('ckpt_sha256', 'bad')),
        ('config sha', lambda R: R[mbD].__setitem__('config_sha256', 'bad')),
        ('stored dir', lambda R: R[mbD].__setitem__('stored_dir', '/x')),
        ('stored sha', lambda R: R[shD].__setitem__('stored_sha', 'abc')),
        ('stored metric + full + plain tampered together', tamper_full),
        ('backend', lambda R: R[mbF]['backend'].__setitem__('cublas', None)),
        ('state hash', lambda R: R[mbF].__setitem__('state_sha256_after', 'b' * 64)),
        ('gate false', lambda R: R[mbD]['gates'].__setitem__('perm3_D_q', False)),
        ('gate missing', lambda R: R[mbF]['gates'].pop('state_same')),
        ('gate extra', lambda R: R[mbF]['gates'].__setitem__('x', True)),
        ('gate D key on F', lambda R: R[shF]['gates'].__setitem__('perm25_D_q', True)),
        ('gate non-bool', lambda R: R[mbF]['gates'].__setitem__('state_same', 1)),
        ('nan', lambda R: R[mbF]['firing']['full'].__setitem__('attn', float('nan'))),
        ('inf', lambda R: R[shF]['perm']['perm25']['rq'].__setitem__('mean', float('inf'))),
        ('full != plain', lambda R: R[mbF]['metrics']['plain'].__setitem__('f1', 0.5)),
        ('mb repro', lambda R: [R[mbF]['metrics'][c].__setitem__('f1', R[mbF]['metrics'][c]['f1'] + 2e-6) for c in ('plain', 'full')]),
        ('shd repro count', lambda R: [R[shF]['metrics'][c].update(correct=R[shF]['metrics'][c]['correct'] + 1,
                                                                   acc=(R[shF]['metrics'][c]['correct'] + 1) / 2264) for c in ('plain', 'full')]),
        ('shd repro macro-F1', lambda R: [R[shF]['metrics'][c].__setitem__('macro_f1', R[shF]['metrics'][c]['macro_f1'] + 1e-5) for c in ('plain', 'full')]),
        ('shd P_max_abs', lambda R: R[shF]['repro'].__setitem__('P_max_abs', 1e-5)),
        ('shd argmax mismatch', lambda R: R[shD]['repro'].__setitem__('argmax_mismatch', 1)),
        ('shd test_probs sha', lambda R: R[shD]['repro'].__setitem__('test_probs_sha256', 'e' * 64)),
        ('mb repro not None', lambda R: R[mbF].__setitem__('repro', {})),
        ('acc != correct / n (shd)', lambda R: R[shF]['metrics']['causal'].__setitem__('acc', 0.1)),
        ('acc != correct / n (mb)', lambda R: R[mbF]['metrics']['causal'].__setitem__('acc', 0.98)),
        ('correct > n', lambda R: R[mbF]['metrics']['rand0'].update(correct=40000, acc=40000 / 32833)),
        ('f1 > 1', lambda R: R[mbF]['metrics']['rand0'].__setitem__('f1', 1.2)),
        ('int where float', lambda R: R[mbF]['metrics']['rand0'].__setitem__('f1', 1)),
        ('bool where int', lambda R: R[mbF]['pred_flip'].__setitem__('causal', True)),
        ('string where number', lambda R: R[mbF]['metrics']['causal'].__setitem__('f1', '0.9')),
        ('n', lambda R: R[mbF].__setitem__('n', 1024)),
        ('N', lambda R: R[shF].__setitem__('N', 99)),
        ('metric n', lambda R: R[mbF]['metrics']['rand0'].__setitem__('n', 3)),
        ('cond missing', lambda R: R[mbF]['metrics'].pop('rand2')),
        ('row field extra', lambda R: R[mbF].__setitem__('note', 'x')),
        ('row field missing', lambda R: R[mbF].pop('diag_score_share')),
        ('nested field extra', lambda R: R[mbF]['metrics']['full'].__setitem__('x', 0.1)),
        ('full pred flip != 0', lambda R: R[mbF]['pred_flip'].__setitem__('full', 100)),
        ('full attn flip != 0', lambda R: R[mbF]['firing']['full'].__setitem__('attn_flip', 0.01)),
        ('pred flip > n', lambda R: R[mbF]['pred_flip'].__setitem__('causal', 40000)),
        ('pair fraction', lambda R: R[mbF].__setitem__('future_pair_fraction', 0.5)),
        ('score share > 1', lambda R: R[mbF].__setitem__('future_score_share', 1.5)),
        ('score share None', lambda R: R[mbF].__setitem__('future_score_share', None)),
        ('rows_total', lambda R: R[mbF]['future_current_share'].__setitem__('rows_total', 100)),
        ('zero-row fraction inconsistent', lambda R: R[mbF]['future_current_share'].__setitem__('zero_row_fraction', 0.2)),
        ('causal suffix Z changed', lambda R: R[mbF]['suffix']['3_causal'].__setitem__('z_maxabs', 1e-7)),
        ('causal suffix spike flip', lambda R: R[shD]['suffix']['50_causal'].__setitem__('attn_flip', 0.001)),
        ('causal suffix block flip', lambda R: R[shD]['suffix']['50_causal'].__setitem__('block_flip', 0.001)),
        ('suffix token frac above bound', lambda R: [R[mbF]['suffix'][f'9_{mo}'].__setitem__('changed_token_frac', 0.5) for mo in ('full', 'causal')]),
        ('suffix token counts differ by mask', lambda R: R[mbF]['suffix']['9_full'].__setitem__('changed_token_frac', 0.1)),
        ('D z_rel max', lambda R: R[mbD]['perm']['perm3']['z_rel'].__setitem__('max', 0.1)),
        ('D rq max', lambda R: R[shD]['perm']['swap25']['rq'].__setitem__('max', 0.01)),
        ('D pred flip', lambda R: R[mbD]['perm']['perm6'].__setitem__('pred_flip', 0.01)),
        ('D attn flip', lambda R: R[shD]['perm']['perm99'].__setitem__('attn_flip', 0.01)),
        ('rq n', lambda R: R[mbF]['perm']['perm3']['rq'].__setitem__('n', 10)),
        ('quantile order', lambda R: R[mbF]['perm']['perm3']['rq'].__setitem__('p10', 0.5)),
        ('swap identical on perm', lambda R: R[mbF]['perm']['perm3'].__setitem__('swap_identical_frac', 0.1)),
        ('D z_all on F', lambda R: R[mbF]['perm']['perm3'].__setitem__('D_z_all_maxabs', 0.0)),
        ('distance outside [1, d]', lambda R: R[mbF]['perm']['perm3']['last_nonzero_pred_dist'].__setitem__('before_mean', 5.0)),
        ('perm key missing', lambda R: R[mbF]['perm'].pop('swap10')),
        ('suffix key missing', lambda R: R[mbF]['suffix'].pop('3_causal')),
        ('key field', lambda R: R[mbF].__setitem__('seed', 8)),
        ('mask rows', lambda R: R[mbF]['masks']['rand0'][3].__setitem__(5, 1 - R[mbF]['masks']['rand0'][3][5])),
        ('mask diag', lambda R: R[shD]['masks'].__setitem__('rand1', [[0] + rw[1:] if i == 0 else rw for i, rw in enumerate(R[shD]['masks']['rand1'])])),
        ('masks = causal everywhere', every(lambda r: r['masks'].update({c: tri(r['N']) for c in ('rand0', 'rand1', 'rand2')}))),
        ('repeated draw everywhere', every(lambda r: r['masks'].__setitem__('rand2', copy.deepcopy(r['masks']['rand0'])))),
        ('non-binary mask with row sums', lambda R: R[mbF]['masks']['rand0'][2].__setitem__(slice(0, 3), [2, 0, 1])),
        ('row longer', lambda R: [rw.append(0) for rw in R[mbF]['masks']['rand0']]),
        ('other valid masks everywhere', every(lambda r: r['masks'].__setitem__('rand0', rand_mask(r['N'], 7)))),
        ('identity permutations everywhere', every(lambda r: r['perm_index'].update({k: list(range(r['N'])) for k in r['perm_index']}))),
        ('other derangement everywhere', every(lambda r: r['perm_index'].__setitem__(f'perm{POS[r["task"]][0]}', rolled(r['N'], POS[r['task']][0])))),
        ('swap wrong', lambda R: R[mbF]['perm_index'].__setitem__('swap3', [1, 0, 2] + list(range(3, 11)))),
        ('donor everywhere', every(lambda r: r.__setitem__('donor_sha256', 'f' * 64))),
    ]:
        R = default_rows()
        f(R)
        expect_stop(name, R)
    expect_stop('precheck pin', default_rows(), pin_override='0' * 64)
    pc = copy.deepcopy(PC)
    pc['mb:F:42']['ckpt'] = 'other'
    expect_stop('precheck content', default_rows(), pc=pc)
    pc = copy.deepcopy(PC)
    pc['mb:F:42']['dir'] = '/elsewhere'
    expect_stop('precheck dir', default_rows(), pc=pc)
    # --no-git may not touch the registered paths (Codex BW P2-15)
    p = subprocess.run([PY, '-I', '-B', os.path.join(HERE, 'summarize_qa34.py'), '--no-git', '--expect-sha', SHA], capture_output=True, text=True)
    expect('stop: --no-git on the registered paths', p.returncode != 0 and 'may not read the registered rows' in p.stdout + p.stderr)
    return finish()


def finish():
    print(f'{N_PASS} PASS / {N_FAIL} FAIL')
    sys.exit(1 if N_FAIL else 0)


if __name__ == '__main__':
    main()
