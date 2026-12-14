"""MODI 2026-12-15: tests of summarize_qa15.py on a fake result tree with planted answers (nothing trained). Every reading the judge
prints is checked against values planted here, and every fail-closed stop is triggered once.
usage (forecasting folder): python test_summarize_qa15.py
"""
import copy
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_qa15 as J  # noqa: E402

SHA = 'abcdef123'
FIX = dict(overall_acc='0.983675', average_acc='0.905990', precision='0.923757', sensitivity='0.905990', f1_0='0.991458', f1_1='0.821832',
           f1_2='0.959852', f1_3='0.811716', f1_4='0.987767', acc0='0.993009', acc1='0.786315', acc2='0.958084', acc3='0.804979',
           acc4='0.987562', neuron_lif_uJ='1.636784', neuron_model_fft_uJ='1.636784', neuron_model_direct_uJ='1.636784',
           total_fft_uJ='9.074874', total_direct_uJ='9.074874', rho_neo='0.070160', rho_hippo='0.109827', n_test='32833')
S5 = J.S5
# planted macro-F1 (fractions). part A: validation value per key (same in every seed); test value = val - 0.004 unless AT gives it
# (AT makes the test-file table disagree with the validation one, so reading the wrong column changes a label)
AT = dict(c32F0=.880, c8M1=.9050)
A = dict(b11=.914, n11=.9105, u11=.9120, p8=.892, lp=.918, lpn=.916, lpu=.910,
         c8F0=.895, c16F0=.905, c32F0=.9152, c8M0=.889, c8U0=.880, c8S0=.885, c32M0=.9135, c32U0=.912, c32S0=.908,
         c8F1=.9007, c8M1=.8985, c8U1=.893, c8S1=.902, c32F1=.916, c32M1=.917, c32U1=.9155, c32S1=.9148,
         c8D0=.880, c8D1=.8992, c32D0=.9082, c32D1=.9200)
# part B: test value per key, per seed 42 / 7 / 2026 / 123 / 1024
F0 = (.917, .917, .917, .917, .917)
B = dict(F0=F0, S0=(.910,) * 5, M0=(.9135,) * 5, R0=(.9105,) * 5, U0=(.910,) * 5,
         D0=(.897, .897, .897, .927, .927),          # F0 - D0 = +2 / +2 / +2 / -1 / -1: better on 3 seeds, no clear difference on 5
         F1=(.917,) * 5, S1=(.9158,) * 5, M1=(.9187,) * 5, R1=(.911,) * 5, U1=(.9162,) * 5, D1=(.921,) * 5)


def folder(root, suite, x, s):
    base = f'seed{s}_rec0' + ''.join('_' + m.strip('_') for m in J.need_of(x)) + '_wdx'
    return f'{root}/log/{suite}/MITBIH/261215/261215+{J.tag_of(x)}+seed{s}+model+myModel/{base}'


def line(root, suite, x, s, f1, sha, vf=None, e='7.90', t='1000', extra=None):
    d = dict(exp='nsmt_flif_v1_cls', cond=x['cond'], dataset='MITBIH', seed=s, lr='0.01', val=x['val'])
    if x['val'] == '1':
        d.update(val_f1=f'{vf:.6f}', val_tot_acc='0.980000')
    d.update(FIX)
    d.update(f1=f'{f1:.6f}', syn_energy_uJ=e, firing_rate='0.4389', epochs='30', epochs_run='30', lr_final='0', params='1083264', time_s=t,
             pe=x['pe'], wdx='1')
    d.update(J.CELL[x['cell']])
    d.update(extra or {})
    if x['cond'] in (J.NQU, J.SF):                     # as the runner writes them: no Neocortex neurons run
        d['rho_neo'] = 'None'
    d.update(sha=sha, alpha='0.5', aux='0.1' if x['cond'] == J.SF else '0', dir=folder(root, suite, x, s))
    return d


def val(key, s):
    if key in A:
        return AT.get(key, A[key] - 0.004), A[key]
    return B[key][S5.index(s)], None


def rehash(rows):
    """the content hashes of the stored rows of this fake tree (the real ones are fixed in the judge at registration)"""
    J.STORED_HASH = {}
    for key, (suite, x, _) in J.STORED.items():
        sel = {d['seed']: d for d in rows[suite] if not isinstance(d, str) and J.match(d, x)}
        J.STORED_HASH[key] = J.row_hash(sel)
    return rows


BASE = []      # the unedited fake tree: its stored rows are 'the content fixed at registration' unless a test registers its own
OWN = '__own_hash__'


# the registered conditions written out independently of the judge's tables: (suite, cond, pe, val, patch, stride, lpad, seed)
def manifest():
    P = 'rd_pop_lif_memd'
    m = set()
    for sd in ('42', '7', '2026'):
        for patch, stride, lpad in (('8', '8', None), ('32', '8', '24')):
            for cond in (P, P + '_nml', P + '_nqu', P + '_nshuf', 'spkall_lif'):
                m.add(('flif-v1-mitbih-qa15v', cond, '0', '1', patch, stride, lpad, sd))
                m.add(('flif-v1-mitbih-qa15vb', cond, '1', '1', patch, stride, lpad, sd))
        m.add(('flif-v1-mitbih-qa15v', P, '0', '1', '16', '8', '8', sd))
    for sd in ('123', '1024'):
        for cond in (P, P + '_nml', P + '_nshuf', P + '_nqu', P + '_ntrep', 'spkall_lif'):
            m.add(('flif-v1-mitbih-qa15t', cond, '0', '0', None, None, None, sd))
        for cond in (P, P + '_nml', P + '_nqu', 'spkall_lif'):
            m.add(('flif-v1-mitbih-qa15tb', cond, '1', '0', None, None, None, sd))
    for sd in ('42', '7', '2026', '123', '1024'):
        for cond in (P + '_nshuf', P + '_ntrep'):
            m.add(('flif-v1-mitbih-qa15tb', cond, '1', '0', None, None, None, sd))
    return m


def tree(root):
    """rows[suite] = list of dicts"""
    rows = {}
    for key, (suite, x, sha) in J.STORED.items():
        for s in J.S3:
            f, v = val(key, s)
            rows.setdefault(suite, []).append(line(root, suite, x, s, f, sha, vf=v))
    for suite, specs in J.NEW.items():
        for key, (x, seeds) in specs.items():
            for s in seeds:
                f, v = val(key, s)
                rows.setdefault(suite, []).append(line(root, suite, x, s, f, SHA, vf=v))
    for x, key in J.GATES:
        st_suite, sx, _ = J.STORED[key]
        r = next(d for d in rows[st_suite] if J.match(d, sx) and d['seed'] == '42')
        g = dict(r)
        g.update(time_s='777', sha=SHA, dir=folder(root, J.GM, x, '42'))
        rows.setdefault(J.GM, []).append(g)
    return rehash(rows)


def write(root, rows):
    J._RAW.clear()
    rehash(rows if rows.get(OWN) or not BASE else BASE[0])
    shutil.rmtree(os.path.join(root, 'res'), ignore_errors=True)
    for suite, rs in rows.items():
        if suite == OWN:
            continue
        os.makedirs(os.path.join(root, 'res', suite), exist_ok=True)
        with open(os.path.join(root, 'res', suite, 'raw.txt'), 'w') as f:
            for d in rs:
                f.write(d if isinstance(d, str) else 'RESULT ' + ' '.join(f'{k}={v}' for k, v in d.items()))
                f.write('\n')
    return os.path.join(root, 'res')


N = [0, 0]


def ok(name, cond, msg=''):
    N[0 if cond else 1] += 1
    print(('PASS ' if cond else 'FAIL ') + name + (f'  {msg}' if msg and not cond else ''))


def stops(name, root, rows, art=False, needle=None):
    cls = write(root, rows)
    import io
    import contextlib
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            J.build(cls, SHA, check_code=False, check_art=art)
    except J.Stop:
        out = buf.getvalue()
        ok(f'stop: {name}', needle is None or needle in out, out.strip()[:200])
        return
    ok(f'stop: {name}', False, 'no stop')


def find(rows, suite, cond, seed, **kw):
    return next(d for d in rows[suite] if d['cond'] == cond and d['seed'] == seed and all(d.get(k) == v for k, v in kw.items()))


def main():
    root = tempfile.mkdtemp(prefix='qa15test_')
    try:
        base = tree(root)
        BASE.append(base)
        cls = write(root, base)
        o = J.build(cls, SHA, check_code=False, check_art=False)
        ok('rows 93', o['rows'] == 93, str(o['rows']))
        ok('gates 7, 42 compared fields', len(o['gates']) == 7 and all(g['fields'] in (39, 41) for g in o['gates']), str([g['fields'] for g in o['gates']]))
        v = o['A']['val']
        close = lambda a, b: abs(a - b) < 1e-6    # noqa: E731
        ok('A1 c8 - b11 = -1.90 worse', close(v['A1']['c8']['mean_d'], -1.9) and v['A1']['c8']['verdict'] == 'worse')
        ok('A1 c32 - b11 = +0.12 no clear difference, bar pass',
           close(v['A1']['c32']['mean_d'], 0.12) and v['A1']['c32']['verdict'] == 'no clear difference' and v['A1']['c32']['bar'] == 'pass')
        ok('A1 c16 - b11 = -0.90 worse', close(v['A1']['c16']['mean_d'], -0.9) and v['A1']['c16']['verdict'] == 'worse')
        ok('A2 c32 - c8 = +2.02 better', close(v['A2']['c32_c8']['mean_d'], 2.02) and v['A2']['c32_c8']['verdict'] == 'better')
        ok('A2 lp - p8 = +2.60 better', close(v['A2']['lp_p8']['mean_d'], 2.6) and v['A2']['lp_p8']['verdict'] == 'better')
        ok('A3 p8 - c8 = -0.30 no clear difference', close(v['A3']['n_ctx8']['mean_d'], -0.3) and v['A3']['n_ctx8']['verdict'] == 'no clear difference')
        ok('A3 lp - c32 = +0.28', close(v['A3']['n_ctx32']['mean_d'], 0.28))
        ok('A4 = +0.58 larger at 46', close(v['A4']['mean'], 0.58) and v['A4']['verdict'] == 'samples-per-token effect larger at 46 end points')
        ok('cause = samples per token', o['A']['cause'].startswith('samples per token'), o['A']['cause'])
        ok('dose monotone', o['A']['dose'].startswith('monotone'))
        g = v['A5']
        ok('A5 c8 bias off: mem +0.60 better, neo +1.50 better, ord +1.00 better',
           [g['c8']['0'][k]['verdict'] for k in ('mem', 'neo', 'ord')] == ['better'] * 3 and close(g['c8']['0']['mem']['mean_d'], 0.6))
        ok('A5 c8 bias on: mem +0.22 bar only, neo +0.77 shown, ord -0.13 not shown',
           [v['A7']['beyond_pe']['c8'][k] for k in ('mem', 'neo', 'ord')] == ['bar only', 'shown', 'not shown'], str(v['A7']['beyond_pe']['c8']))
        ok('A5 c32 bias on: mem -0.10 not shown, neo +0.05 not shown, ord +0.12 bar only',
           [v['A7']['beyond_pe']['c32'][k] for k in ('mem', 'neo', 'ord')] == ['not shown', 'not shown', 'bar only'], str(v['A7']['beyond_pe']['c32']))
        ok('A5 stored gaps: b11 mem +0.35, lp neo +0.80 better', close(g['b11']['0']['mem']['mean_d'], 0.35) and g['lp']['0']['neo']['verdict'] == 'better')
        ok('A6 bias effect c8: model +0.57 better, Neocortex removed +1.30 better',
           v['A6']['c8']['F']['verdict'] == 'better' and close(v['A6']['c8']['U']['mean_d'], 1.3))
        ok('A7 short-token (bias on) neo: +0.72 larger at 8-sample tokens',
           close(v['A7']['short_token']['neo']['mean'], 0.72) and v['A7']['short_token']['neo']['verdict'] == 'gap larger at 8-sample tokens')
        ok('A7 c8 bias-on-gap neo: -0.73 smaller with the bias',
           close(v['A7']['bias_on_gap']['c8']['neo']['mean'], -0.73) and v['A7']['bias_on_gap']['c8']['neo']['verdict'] == 'gap smaller with the bias')
        t = o['A']['test']
        ok('A test-file table is read from f1, not val_f1: c32 - c8 = -1.10 worse there while the validation label says better',
           close(t['A2']['c32_c8']['mean_d'], -1.1) and t['A2']['c32_c8']['verdict'] == 'worse' and v['A2']['c32_c8']['verdict'] == 'better')
        ok('A test-file memory gap at c8 with the bias: -0.83 worse there, +0.22 on the validation fold',
           close(t['A5']['c8']['1']['mem']['mean_d'], -0.83) and close(v['A5']['c8']['1']['mem']['mean_d'], 0.22))
        ok('A9 candidate - b11: c8 with the bias -1.33 worse, c32 with the bias +0.20 no clear difference',
           close(v['A9']['c8']['mean_d'], -1.33) and v['A9']['c8']['verdict'] == 'worse' and close(v['A9']['c32']['mean_d'], 0.2))
        a8 = v['A8']
        ok('A8 c8: both without bias +1.50 better; both with bias +0.15 no clear difference, bar pass; model without - SF with -0.42',
           a8['c8']['F0_D0']['verdict'] == 'better' and close(a8['c8']['F0_D0']['mean_d'], 1.5) and close(a8['c8']['F1_D1']['mean_d'], 0.15)
           and a8['c8']['F1_D1']['verdict'] == 'no clear difference' and a8['c8']['F1_D1']['bar'] == 'pass'
           and close(a8['c8']['F0_D1']['mean_d'], -0.42))
        ok('A8 c32: both without bias +0.70 better; both with bias -0.40 no clear difference',
           a8['c32']['F0_D0']['verdict'] == 'better' and close(a8['c32']['F1_D1']['mean_d'], -0.4)
           and a8['c32']['F1_D1']['verdict'] == 'no clear difference')
        ok('A6 bias effect of Spikformer(DE): c8 +1.92 better, c32 +1.18 better',
           close(v['A6']['c8']['D']['mean_d'], 1.92) and v['A6']['c8']['D']['verdict'] == 'better' and close(v['A6']['c32']['D']['mean_d'], 1.18))
        ok('direction (planted: memory gap with bias on = bar only) -> weak', o['A']['direction'].startswith('weak'), o['A']['direction'])
        ok('direction lists its four inputs and the other gaps', all(w in o['A']['direction'] for w in (
            'm bar only +0.22', 'n shown +0.77', 's no clear difference +0.15 (kept)', 'a worse -1.33 (not kept)',
            'c8 ord not shown, c32 mem not shown, c32 neo not shown, c32 ord bar only')), o['A']['direction'])

        def planted(ch):
            # ch: {(suite, cond): validation macro-F1 at c8} -> direction label
            r = copy.deepcopy(base)
            for (suite, cond), f in ch.items():
                for sd in J.S3:
                    find(r, suite, cond, sd, patch='8', stride='8')['val_f1'] = f'{f:.6f}'
            return J.build(write(root, r), SHA, check_code=False, check_art=False)['A']['direction']
        d = planted({(J.SVB, J.NML): .8940})                       # memory gap with bias on +0.67 shown; c8 - b11 worse
        ok('direction: memory gap shown, c8 clearly below the 11-token model -> dual resolution', d.startswith('dual resolution'), d)
        d = planted({(J.SVB, J.POP): .9200, (J.SVB, J.NML): .9100})   # Codex P counterexample: only the c8 model WITH the bias recovers
        ok('direction: memory gap shown and the bias-on candidate keeps both references (c8 without bias is -1.90) -> short tokens',
           d.startswith('short tokens') and 'a better +0.60 (kept)' in d, d)
        d = planted({(J.SVB, J.POP): .9200, (J.SVB, J.NML): .9100, (J.SVB, J.SF): .9280})   # candidate - SF with bias = -0.80 worse
        ok('direction: memory gap shown but below Spikformer(DE) with the bias -> dual resolution', d.startswith('dual resolution'), d)
        d = planted({(J.SVB, J.POP): .9110, (J.SVB, J.NML): .9040})   # m +0.70; a = -0.30: not kept, not worse
        ok('direction: memory gap shown, accuracy neither kept nor clearly below -> undecided', d.startswith('undecided'), d)
        d = planted({(J.SVB, J.POP): .9130, (J.SVB, J.NML): .9060})   # a = -0.10 exactly: the kept rule is on its boundary
        ok('direction: accuracy on the -0.1 boundary -> withheld', d.startswith('withheld') and 'a no clear difference -0.10 (withheld)' in d, d)
        d = planted({(J.SVB, J.NML): .9005})                       # memory gap +0.02: not shown; Neocortex gap +0.77 shown
        ok('direction: only the Neocortex-removal gap shown -> no memory-claim extension', d.startswith('no memory-claim extension'), d)
        d = planted({(J.SVB, J.NML): .9005, (J.SVB, J.NQU): .9000})  # both not shown
        ok('direction: neither gap shown -> no basis at 8-sample tokens', d.startswith('no basis at 8-sample tokens'), d)
        d = planted({(J.SVB, J.NML): .9080})                       # memory gap -0.73: reversed; Neocortex gap +0.77 shown
        ok('direction: memory gap reversed, Neocortex gap shown -> no memory-claim extension', d.startswith('no memory-claim extension'), d)
        d = planted({(J.SVB, J.NML): .8957})                       # memory gap = +0.50 exactly: rounding boundary
        ok('direction: memory gap on the 0.5 boundary -> withheld', d.startswith('withheld'), d)
        cls = write(root, base)
        o = J.build(cls, SHA, check_code=False, check_art=False)
        b = o['B']
        ok('B new seeds alone: F0 - D0 mean of seeds 123 / 1024 = -1.00; order gap bias off +0.70',
           close(b['new2']['0']['sf'], -1.0) and close(b['new2']['0']['ord'], 0.7) and close(b['new2_bias']['S'], 0.58))
        b = o['B']
        ok('B1 bias off: ord +0.70 better, mem +0.35 ncd bar pass, tn +0.65 better, neo +0.70 better',
           [b['B1']['0'][k]['verdict'] for k in ('ord', 'mem', 'tn', 'neo')] == ['better', 'no clear difference', 'better', 'better']
           and b['B1']['0']['mem']['bar'] == 'pass' and close(b['B1']['0']['mem']['mean_d'], 0.35))
        ok('B1 F0 - D0: 5 seeds +0.80 with 3 positive = no clear difference; 3 seeds +2.00 better; stability flags the change',
           b['B1']['0']['sf']['verdict'] == 'no clear difference' and close(b['B1']['0']['sf']['mean_d'], 0.8)
           and b['B1_3seed']['0']['sf']['verdict'] == 'better' and b['stability']['0']['sf']['same'] is False)
        ok('B readings bias on: ord bar only, mem not shown, tn shown, neo not shown, sf not shown',
           [b['beyond_pe'][k] for k in ('ord', 'mem', 'tn', 'neo', 'sf')] == ['bar only', 'not shown', 'shown', 'not shown', 'not shown'],
           str(b['beyond_pe']))
        ok('B3 bias effect: order-shuffled +0.58 better, model 0.00', b['B3']['S']['verdict'] == 'better' and close(b['B3']['F']['mean_d'], 0.0))
        ok('B4 ord: gap(bias on) - gap(bias off) = -0.58 smaller with the bias',
           close(b['B4']['ord']['mean'], -0.58) and b['B4']['ord']['verdict'] == 'gap smaller with the bias')
        ok('B5 F0 - D1 = -0.40, memoryless with bias - model = +0.17', close(b['B5']['F0_D1']['mean_d'], -0.4) and close(b['B5']['M1_F0']['mean_d'], 0.17))
        ok('B4 mem: -0.52 smaller with the bias', close(b['B4']['mem']['mean'], -0.52) and b['B4']['mem']['verdict'] == 'gap smaller with the bias')
        ok('B3 memoryless bias effect +0.52 better (5 seeds and 3 seeds)', b['B3']['M']['verdict'] == 'better' and b['B3_3seed']['M']['verdict'] == 'better')
        ok('no rounding flags in the planted tree', o['rounding_flags'] == [], str(o['rounding_flags']))
        md = J.markdown(o)
        ok('markdown builds, has both parts and the cell table', '## Part A' in md and '## Part B' in md and '| F0 |' in md and '| A:c8F0 |' in md)
        ok('markdown: A8 table, direction label, new-seed column, Spikformer(DE) cells',
           '### A8 model - Spikformer(DE)' in md and 'direction label: weak' in md and 'mean of seeds 123 / 1024' in md and '| A:c8D1 |' in md)
        # 5-seed sign rule: 4 of 5 needed
        r = copy.deepcopy(base)
        for s, f in zip(S5, (.9105, .9105, .9105, .9105, .9240)):      # F0 - S0 = +0.65 x4, -0.70: mean +0.38
            find(r, J.STORED['S0'][0] if s in J.S3 else J.ST, J.NSH, s, pe='0', val='0')['f1'] = f'{f:.6f}'
        o2 = J.build(write(root, sync_gate(r, root)), SHA, check_code=False, check_art=False)
        ok('5-seed rule: mean +0.38 is no clear difference', o2['B']['B1']['0']['ord']['verdict'] == 'no clear difference')
        r = copy.deepcopy(base)
        for s, f in zip(S5, (.9070, .9070, .9070, .9070, .9180)):      # +1.0 x4, -0.10: mean +0.78, 4 of 5
            find(r, J.STORED['S0'][0] if s in J.S3 else J.ST, J.NSH, s, pe='0', val='0')['f1'] = f'{f:.6f}'
        o2 = J.build(write(root, sync_gate(r, root)), SHA, check_code=False, check_art=False)
        ok('5-seed rule: +0.78 with 4 of 5 positive is better', o2['B']['B1']['0']['ord']['verdict'] == 'better')
        r = copy.deepcopy(base)
        for s, f in zip(S5, (.9070, .9070, .9070, .9180, .9180)):      # +1.0 x3, -0.10 x2: mean +0.56, 3 of 5
            find(r, J.STORED['S0'][0] if s in J.S3 else J.ST, J.NSH, s, pe='0', val='0')['f1'] = f'{f:.6f}'
        o2 = J.build(write(root, sync_gate(r, root)), SHA, check_code=False, check_art=False)
        ok('5-seed rule: +0.56 with 3 of 5 positive is no clear difference', o2['B']['B1']['0']['ord']['verdict'] == 'no clear difference')
        # dose: steps of one last digit are positive only within the output rounding
        r = copy.deepcopy(base)
        for sd in J.S3:
            for (pt, st_, lp_), f in ((('8', '8', None), '0.900000'), (('16', '8', '8'), '0.900001'), (('32', '8', '24'), '0.900002')):
                kw = dict(patch=pt, stride=st_, **({'lpad': lp_} if lp_ else {}))
                find(r, J.SV, J.POP, sd, **kw)['val_f1'] = f
        o2 = J.build(write(root, r), SHA, check_code=False, check_art=False)
        ok('dose: 0.900000 / 0.900001 / 0.900002 is withheld (zero boundary)', o2['A']['dose'].startswith('withheld'), o2['A']['dose'])
        # 3-seed verdict on a boundary, 5-seed verdict stable: the stability reading is undetermined
        r = copy.deepcopy(base)
        for sd, f in zip(S5, (.9120, .9120, .9120, .9110, .9110)):     # F0 - S0 = +0.50 x3 (boundary), +0.60 x2
            find(r, J.STORED['S0'][0] if sd in J.S3 else J.ST, J.NSH, sd, pe='0', val='0')['f1'] = f'{f:.6f}'
        o2 = J.build(write(root, sync_gate(r, root)), SHA, check_code=False, check_art=False)
        sb = o2['B']['stability']['0']['ord']
        ok('stability: 3-seed verdict on the 0.5 boundary, 5-seed stable -> same is undetermined',
           sb['same'] is None and sb['three_rounding'] != 'stable' and sb['five_rounding'] == 'stable', str(sb))
        ok('stability: markdown marks it', 'bias off model - order-shuffled: undetermined' in J.markdown(o2))
        # the registered table against a manifest written independently of the judge's tables
        got = set()
        for su, sp in J.NEW.items():
            for key, (x, seeds) in sp.items():
                c = J.CELL[x['cell']]
                for sd in seeds:
                    got.add((su, x['cond'], x['pe'], x['val'], c.get('patch'), c.get('stride'), c.get('lpad'), sd))
        ok('registered table = the independent manifest (93 lines)', got == manifest() and len(got) == 93,
           str(sorted(got ^ manifest(), key=str)[:4]))
        ok('fixture rows as the runner writes them: Spikformer(DE) aux 0.1 / rho_neo None, Neocortex removed rho_neo None',
           find(base, J.SV, J.SF, '42', patch='8')['aux'] == '0.1' and find(base, J.SV, J.SF, '42', patch='8')['rho_neo'] == 'None'
           and find(base, J.SV, J.NQU, '42', patch='8')['rho_neo'] == 'None' and find(base, J.SV, J.POP, '42', patch='8')['aux'] == '0')
        # rounding boundary: a difference of exactly 0.5 %p in every seed is withheld
        r = copy.deepcopy(base)
        for s in J.S3:
            find(r, J.SV, J.POP, s, patch='32', stride='8')['val_f1'] = '0.900000'
            find(r, J.SV, J.POP, s, patch='8', stride='8')['val_f1'] = '0.895000'
        o2 = J.build(write(root, r), SHA, check_code=False, check_art=False)
        ok('rounding boundary: c32 - c8 = +0.5 exactly is flagged and the cause label withheld',
           o2['A']['val']['A2']['c32_c8']['rounding'] != 'stable' and o2['A']['cause'].startswith('withheld') and o2['rounding_flags'])
        # energy bar: 1.5x exactly at the printed digits is a boundary; 1.6x fails the bar
        r = copy.deepcopy(base)
        for s in S5:
            find(r, J.STORED['F0'][0] if s in J.S3 else J.ST, J.POP, s, pe='0', val='0')['syn_energy_uJ'] = '12.64'   # 1.6x of 7.90
        o2 = J.build(write(root, sync_gate(r, root)), SHA, check_code=False, check_art=False)
        ok('adoption bar fails above 1.5x energy', o2['B']['B1']['0']['mem']['bar'] == 'below' and o2['B']['B1']['0']['ord']['verdict'] == 'better')
        # ---- stops
        r = copy.deepcopy(base); del r[J.SVB]
        stops('new suite missing', root, r, needle='missing')
        r = copy.deepcopy(base); r[J.SV].append('SKIP(rc=1, no result) cond=x seed=42')
        stops('SKIP line', root, r, needle='not a RESULT line')
        r = copy.deepcopy(base); r[J.SV].append(dict(r[J.SV][0]))
        stops('duplicate seed', root, r, needle='duplicate seed')
        r = copy.deepcopy(base); x = dict(r[J.SV][0]); x['patch'] = '4'; r[J.SV].append(x)
        stops('unexpected row (patch 4)', root, r, needle='unexpected row')
        r = copy.deepcopy(base); x = dict(r[J.SV][0]); x['hwd'] = '10'; r[J.SV][0] = x
        stops('unexpected option field (hwd)', root, r, needle='unexpected row')
        r = copy.deepcopy(base); r[J.ST][0]['sha'] = '000000000'
        stops('wrong sha in a new row', root, r, needle='training sha')
        r = copy.deepcopy(base); r[J.STB][0]['f1'] = 'nan'
        stops('nan f1', root, r, needle='not finite')
        r = copy.deepcopy(base); r[J.STB] = r[J.STB][1:]
        stops('seed missing', root, r, needle='seeds')
        r = copy.deepcopy(base); r[J.ST][0]['seed'] = '42'
        stops('unregistered seed in a new suite', root, r, needle='unexpected seed')
        r = copy.deepcopy(base); r[J.GM][0]['f1'] = '0.900001'
        stops('gate differs in f1', root, r, needle='differs from the stored')
        r = copy.deepcopy(base); r[J.GM] = r[J.GM][1:]
        stops('gate row missing', root, r, needle='rows, want 7')
        r = copy.deepcopy(base); r[J.GM][2]['sha'] = '000000000'
        stops('gate sha', root, r, needle='want the registering commit')
        r = copy.deepcopy(base); r[J.GM][1]['extra_field'] = '1'
        stops('gate field set differs', root, r, needle='fields differ')
        r = copy.deepcopy(base); find(r, 'flif-v1-mitbih-rd', J.POP, '7')['sha'] = '000000000'
        stops('stored sha', root, r, needle='training sha')
        r = copy.deepcopy(base); r['flif-v1-mitbih-nqu'] = [d for d in r['flif-v1-mitbih-nqu'] if d['seed'] != '2026']
        stops('stored seed missing', root, r, needle='seeds')
        r = copy.deepcopy(base); x = r[J.SV][0]; x['dir'] = x['dir'].replace(f'/{J.SV}/', '/other-suite/')
        stops('run folder outside its suite', root, r, needle='run folder')
        r = copy.deepcopy(base); x = r[J.SV][0]; x['dir'] = x['dir'].replace('_nope', '')
        stops('marker missing (_nope_ on a bias-off run)', root, r, needle='run folder')
        r = copy.deepcopy(base); x = r[J.SVB][0]; x['dir'] = x['dir'].replace('_rec0', '_rec0_nope')
        stops('marker too many (_nope_ on a bias-on run)', root, r, needle='run folder')
        r = copy.deepcopy(base); x = r[J.SV][0]; x['dir'] = x['dir'].replace('_ts8', '_ts4')
        stops('marker of another stride', root, r, needle='run folder')
        r = copy.deepcopy(base); r[J.ST][0]['val_f1'] = '0.910000'
        stops('val_f1 on a val=0 row', root, r, needle='val_f1 on a val=0 row')
        r = copy.deepcopy(base); r[J.SV].append('RESULT cond=a cond=b')
        stops('duplicate key in a line', root, r, needle='duplicate key')
        r = copy.deepcopy(base); r[J.SV][0]['dir'] = r[J.SV][1]['dir']
        stops('run folder used twice or of another seed', root, r, needle='run folder')
        r = copy.deepcopy(base); r[J.SV][0]['syn_energy_uJ'] = '0'
        stops('energy 0', root, r, needle='energy')
        r = copy.deepcopy(base); r[J.SV][0]['epochs_run'] = '29'
        stops('epochs_run 29', root, r, needle='unexpected row')
        r = copy.deepcopy(base); r[J.SV][0]['unknown_option'] = '1'
        stops('unregistered field in a new row', root, r, needle='fields differ')
        r = copy.deepcopy(base); del r[J.SV][0]['precision']
        stops('field missing in a new row', root, r, needle='fields differ')
        r = copy.deepcopy(base); find(r, J.SV, J.POP, '42', patch='8')['aux'] = '0.1'
        stops('aux 0.1 on a model row', root, r, needle='aux=0.1')
        r = copy.deepcopy(base); find(r, J.SV, J.SF, '42', patch='8')['aux'] = '0'
        stops('aux 0 on a Spikformer(DE) row', root, r, needle='aux=0')
        r = copy.deepcopy(base); find(r, J.SVB, J.POP, '7', patch='8')['exp'] = 'other_exp'
        stops('another exp', root, r, needle='exp=other_exp')
        r = copy.deepcopy(base); find(r, J.SVB, J.POP, '7', patch='8')['overall_acc'] = '99'
        stops('accuracy 99', root, r, needle='outside [0, 1]')
        r = copy.deepcopy(base); find(r, J.SVB, J.POP, '7', patch='8')['rho_neo'] = 'nan'
        stops('rho_neo nan on a model row', root, r, needle='not finite')
        r = copy.deepcopy(base); find(r, J.SVB, J.POP, '7', patch='8')['rho_neo'] = 'None'
        stops('rho_neo None on a model row', root, r, needle='not a number')
        r = copy.deepcopy(base); find(r, J.SVB, J.SF, '7', patch='8')['rho_neo'] = '0.07'
        stops('rho_neo a number on a Spikformer(DE) row', root, r, needle='want None')
        r = copy.deepcopy(base); find(r, J.ST, J.POP, '123')['params'] = '1083264.5'
        stops('params not a whole number', root, r, needle='whole number')
        r = copy.deepcopy(base); find(r, J.ST, J.POP, '123')['firing_rate'] = '143.0'
        stops('firing rate above 100 %', root, r, needle='firing_rate')
        r = copy.deepcopy(base); x = r[J.SV][0]; x['dir'] = x['dir'].replace('_ts8', '_ts8_ts4')
        stops('two stride markers', root, r, needle='run folder')
        r = copy.deepcopy(base); x = r[J.SV][0]; x['dir'] = x['dir'].replace(f'/{J.SV}/MITBIH/', f'/{J.SV}/MITBIH/../MITBIH/')
        stops("'..' in the run folder", root, r, needle='run folder')
        r = copy.deepcopy(base); find(r, 'flif-v1-mitbih-r1', J.SF, '7')['aux'] = '0'
        stops('stored Spikformer(DE) row with aux 0', root, r, needle='aux=0')
        r = copy.deepcopy(base); find(r, 'flif-v1-mitbih-ctl', J.NML, '2026')['time_s'] = '1234'
        stops('stored row edited after registration (content hash)', root, r, needle='content fixed at registration')
        r = copy.deepcopy(base); find(r, 'flif-v1-mitbih-ctl', J.NML, '2026')['dir'] = '/wrong/suite/seed2026'
        stops('stored row with a run folder of another suite', root, r, needle='run folder name')
        # ---- artifacts (config.pt / weight file)
        import torch
        cls = write(root, base)
        for suite, specs in J.NEW.items():
            for key, (x, seeds) in specs.items():
                for s in seeds:
                    p = os.path.join(folder(root, suite, x, s), 'model_state')
                    os.makedirs(p, exist_ok=True)
                    torch.save(J.expect_cfg(x, s), os.path.join(p, 'config.pt'))
                    open(os.path.join(p, 'best+model.pt'), 'wb').write(b'w' + s.encode())
        o3 = J.build(cls, SHA, check_code=False, check_art=True)
        ok('artifacts: 93 run folders pass, sha256 kept', len(o3['weights_sha256']) == 93 and all(len(h) == 64 for h in o3['weights_sha256'].values()))
        x, _ = J.NEW[J.SV]['c16F0']
        p = os.path.join(folder(root, J.SV, x, '7'), 'model_state')
        c = J.expect_cfg(x, '7'); c['token_lpad'] = 24; torch.save(c, os.path.join(p, 'config.pt'))
        stops('config.pt: another left padding', root, base, art=True, needle='config.pt differs')
        c = J.expect_cfg(x, '7'); c['ssa_pe'] = 1; torch.save(c, os.path.join(p, 'config.pt'))
        stops('config.pt: bias on in a bias-off run', root, base, art=True, needle='config.pt differs')
        c = J.expect_cfg(x, '7'); c['mitbih_val'] = 1; torch.save(c, os.path.join(p, 'config.pt'))
        stops('config.pt: validation switch of another type (1, not True)', root, base, art=True, needle='config.pt differs')
        c = J.expect_cfg(x, '7'); del c['neo_trep']; torch.save(c, os.path.join(p, 'config.pt'))
        stops('config.pt: key absent', root, base, art=True, needle='config.pt differs')
        torch.save(J.expect_cfg(x, '7'), os.path.join(p, 'config.pt'))
        open(os.path.join(p, 'best+model.pt'), 'wb').close()
        stops('weight file empty', root, base, art=True, needle='missing / empty')
        os.remove(os.path.join(p, 'best+model.pt'))
        stops('weight file missing', root, base, art=True, needle='missing / empty')
        open(os.path.join(p, 'best+model.pt'), 'wb').write(b'w7')
        real = os.path.dirname(p)
        os.rename(real, real + '.moved'); os.symlink(real + '.moved', real)
        stops('run folder is a link to another place', root, base, art=True, needle='not a real folder below')
        os.remove(real); os.rename(real + '.moved', real)
        o3 = J.build(write(root, base), SHA, check_code=False, check_art=True)
        ok('artifacts pass again after the link is removed', len(o3['weights_sha256']) == 93)
        # ---- registered tables
        n = {su: sum(len(seeds) for _, seeds in sp.values()) for su, sp in J.NEW.items()}
        ok('registered counts 33 / 30 / 12 / 18', [n[J.SV], n[J.SVB], n[J.ST], n[J.STB]] == [33, 30, 12, 18], str(n))
        ok('half(): 6 decimals', abs(J.half('0.919580') - 5e-7 * J.OUTWARD) < 1e-15 and abs(J.half('7.90') - 0.005 * J.OUTWARD) < 1e-12)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f'{N[0]} PASS, {N[1]} FAIL')
    sys.exit(1 if N[1] else 0)


def sync_gate(rows, root):
    """after a stored seed-42 row is edited, copy it into the gate suite again (the gate must still pass)"""
    rows[J.GM] = []
    for x, key in J.GATES:
        st_suite, sx, _ = J.STORED[key]
        r = next(d for d in rows[st_suite] if J.match(d, sx) and d['seed'] == '42')
        g = dict(r)
        g.update(time_s='777', sha=SHA, dir=folder(root, J.GM, x, '42'))
        rows[J.GM].append(g)
    rows[OWN] = True       # this test edits stored rows on purpose and registers their hash itself
    return rows


if __name__ == '__main__':
    main()
