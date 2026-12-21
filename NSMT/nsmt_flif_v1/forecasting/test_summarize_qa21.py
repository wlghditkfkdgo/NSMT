"""MODI 2026-12-21 (qa21 / E23): tests of summarize_qa21.py with planted rows (no training). Builds a temporary root with copies of the
stored result files (hash-checked by the judge) and synthetic qa21 rows whose answers are known, then checks the registered labels and
the fail-closed stops. usage: python -I -B test_summarize_qa21.py"""
import copy
import os
import shutil
import sys
import tempfile
from decimal import Decimal
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
V1 = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location('summarize_qa21_t', os.path.join(HERE, 'summarize_qa21.py'))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
SHA = 'abc1234'
N_OK = N_FAIL = 0


def ok(cond, msg):
    global N_OK, N_FAIL
    if cond:
        N_OK += 1
    else:
        N_FAIL += 1
        print('FAIL:', msg)


def line(d):
    return 'RESULT ' + ' '.join(f'{k}={d[k]}' for k in d['_order'])


def setup(root):
    for task, sub, names in (('forecasting', 'results', list(S.STORED_ETT)), ('anomaly_detection', 'results', list(S.STORED_AD))):
        for n in names:
            os.makedirs(os.path.join(root, task, sub, n), exist_ok=True)
            shutil.copy(os.path.join(V1, task, sub, n, 'raw.txt'), os.path.join(root, task, sub, n, 'raw.txt'))
    for f in S.AD_REF:
        shutil.copy(os.path.join(V1, 'anomaly_detection', 'results', f), os.path.join(root, 'anomaly_detection', 'results', f))
    S.ROOTS['ett'] = os.path.join(root, 'forecasting')
    S.ROOTS['ad'] = os.path.join(root, 'anomaly_detection')


def ett_rows(root, f8=Decimal('0.400000'), d8=Decimal('0.410000')):
    q20, order = S.qa20_rows()
    A = S.stored_a()
    out = []
    for n, c in S.COND.items():
        for (ds, pl) in S.NEWC:
            for s in S.SEEDS:
                d = copy.deepcopy(q20[(n, 'ETTh2', '96', s)])
                P, E = S.PATIENCE[ds], S.EPOCHS[ds]
                b = 2
                e = min(E, b + 1 + P)
                v = d['val_loss_best']
                d.update(ds=ds, pl=pl, seed=s, n=S.NTEST[(ds, pl)], patience=str(P), best_epoch_val_epochs=f'{b}:{v}:{e}', sha=SHA)
                if n == 'F8':
                    d['params'] = A[(ds, pl, '42')]['params']
                    d['params_M'] = f'{int(d["params"]) / 1e6:.6f}'
                x = f8 if n == 'F8' else d8
                d['last_mse'] = f'{x:.6f}'
                d['last_mae'] = f'{x:.6f}'
                d['last_syn_energy_uJ'] = '10.000000'
                d['dir'] = os.path.join(root, 'forecasting', 'log', S.SB, ds, f'p{pl}', 'x',
                                        f'1+{c}_hwd10_pat{P}+seed{s}+model+epoch+{E}+lr', f'seed{s}_{n}')
                out.append(line(d))
    return out


def gate_rows(root):
    q20, _ = S.qa20_rows()
    g1 = copy.deepcopy(q20[('F8', 'ETTh2', '96', '42')])
    g2 = [d for d in S.raw_lines('ett', 'flif-v1-ett-hdrop0.1h96', S.STORED_ETT) if S.H01.is_g1(d)][0]
    out = []
    for d, nm in ((g1, 'g1'), (g2, 'g2')):
        d = copy.deepcopy(d)
        d['sha'] = SHA
        d['time_s'] = '1'
        d['dir'] = os.path.join(root, 'forecasting', 'log', S.GE, nm)
        out.append(d)
    return out


def ad_rows(root, bump=Decimal('0.02')):
    ref = S.ad_stored()
    out = []
    for (c, ds, s), r in ref.items():
        d = {k: r[k] for k in r['_order']}
        lk = S.ad_lastkeys(r['_order'])
        j = r['_order'].index('sha')
        order = r['_order'][:j] + ['lastw'] + lk + r['_order'][j:]
        d['lastw'] = '1'
        for k in lk:
            d[k] = r[k[5:]]
        if c == 'rd_pop_lif_memd':
            d['last_aucpr'] = f'{Decimal(r["aucpr"]) + bump:.6f}'
        d['sha'] = SHA
        d['dir'] = os.path.join(root, 'anomaly_detection', 'log', S.SA, ds, 'x',
                                f'1+{c}_ep{S.AD_E[ds]}_pt3_lw+seed{s}+model+epoch+{S.AD_E[ds]}+lr', f'seed{s}_')
        d['_order'] = order
        out.append(line(d))
    return out


def write(root, task, suite, lines):
    p = os.path.join(root, task, 'results', suite)
    os.makedirs(p, exist_ok=True)
    open(os.path.join(p, 'raw.txt'), 'w').write('\n'.join(lines) + '\n')


def expect_stop(fn, frag, msg):
    try:
        fn()
    except S.Stop as e:
        ok(frag in str(e), f'{msg}: stop text {str(e)[:160]!r} lacks {frag!r}')
        return
    ok(False, f'{msg}: no stop')


def main():
    root = tempfile.mkdtemp(prefix='qa21t_')
    try:
        setup(root)
        ok(S.precheck(), 'precheck')
        G = gate_rows(root)
        write(root, 'forecasting', S.GE, [line(d) for d in G])
        ok(len(S.gate_check(SHA)) == 2, 'gate pass')
        bad = copy.deepcopy(G)
        bad[0]['mse'] = '0.111111'
        write(root, 'forecasting', S.GE, [line(d) for d in bad])
        expect_stop(lambda: S.gate_check(SHA), 'differs from the stored row', 'gate G1 changed mse')
        write(root, 'forecasting', S.GE, [line(d) for d in G[:1]])
        expect_stop(lambda: S.gate_check(SHA), 'want 2', 'gate one row')
        write(root, 'forecasting', S.GE, [line(d) for d in G])
        E = ett_rows(root)
        write(root, 'forecasting', S.SB, E)
        got, meta, A = S.load_ett(SHA, artifacts=False)
        ok(len(got) == 96, f'ETT rows 72 new + 24 qa20 = 96 (got {len(got)})')
        T1, C = S.ett_build(got, meta, A)
        x = C['C1_new12']
        ok(x['verdict'] == 'better' and x['n_lower'] == 36 and x['bar'] == 'pass', f'C1 new12 planted better / pass: {x["verdict"]} {x["bar"]}')
        ok(abs(x['R_pct'] - 100 * (0.4 / 0.41 - 1)) < 1e-9, 'C1 new12 R')
        ok(T1['cells']['ETTh1 96']['mse'] == 0.4 and T1['cells']['ETTh2 96']['source'] == 'qa20 (stored)', 'T1 cells')
        ok(T1['cells']['ETTh1 96']['rank_mse'] == 4, f'T1 rank ETTh1 96 with 0.400 (3 rows below: SpikF 0.379, SpikeRNN 0.392, FEDformer 0.376): {T1["cells"]["ETTh1 96"]["rank_mse"]}')
        # exact -1 % boundary -> withheld (rounding)
        E2 = ett_rows(root, f8=Decimal('0.990000'), d8=Decimal('1.000000'))
        write(root, 'forecasting', S.SB, E2)
        got2, meta2, A2 = S.load_ett(SHA, artifacts=False)
        _, C2 = S.ett_build(got2, meta2, A2)
        ok(C2['C1_new12']['verdict'].startswith('withheld (rounding'), f'C1 at R = -1 % exactly: {C2["C1_new12"]["verdict"]}')
        # collapse: F8 rows at the recent-mean forecast of their cell -> withheld: recipe failure
        rows = [S.Q20.parse_line(ln, 't') for ln in E]
        for d in rows:
            if d['cond'] == 'rd_pop_lif_memd' and d['ds'] == 'ETTh1' and d['pl'] == '96' and d['seed'] == '7':
                d['last_mse'], d['last_mae'] = S.MEAN0[('ETTh1', '96')]
        write(root, 'forecasting', S.SB, [line(d) for d in rows])
        got3, meta3, A3 = S.load_ett(SHA, artifacts=False)
        _, C3 = S.ett_build(got3, meta3, A3)
        ok(C3['C1']['verdict'].startswith('withheld: recipe failure'), f'C1 collapse: {C3["C1"]["verdict"]}')
        # fail-closed ETT
        for k, v, frag in (('patience', '10', 'patience=10'), ('n', '5', 'n=5'), ('sha', 'zzz', 'sha zzz'),
                           ('best_epoch_val_epochs', None, 'epochs_run')):
            rows = [S.Q20.parse_line(ln, 't') for ln in E]
            d = rows[0]
            if v is None:
                b, vv, e = d['best_epoch_val_epochs'].split(':')
                d['best_epoch_val_epochs'] = f'{b}:{vv}:{int(e) + 1}'
            else:
                d[k] = v
            write(root, 'forecasting', S.SB, [line(d) for d in rows])
            expect_stop(lambda: S.load_ett(SHA, artifacts=False), frag, f'ETT {k}')
        write(root, 'forecasting', S.SB, E[:-1])
        expect_stop(lambda: S.load_ett(SHA, artifacts=False), 'missing', 'ETT row missing')
        write(root, 'forecasting', S.SB, E + E[:1])
        expect_stop(lambda: S.load_ett(SHA, artifacts=False), 'twice', 'ETT duplicate')
        write(root, 'forecasting', S.SB, E + ['SKIP(rc=1) x'])
        expect_stop(lambda: S.load_ett(SHA, artifacts=False), 'SKIP', 'ETT SKIP')
        # AD
        AD = ad_rows(root)
        write(root, 'anomaly_detection', S.SA, AD)
        g, r = S.load_ad(SHA, artifacts=False)
        T, CA = S.ad_build(g, r)
        ok(CA['C3 aucpr']['verdict'] == 'better', f'C3 aucpr planted +2 %p: {CA["C3 aucpr"]["verdict"]}')
        ok(CA['C3 pa_f1']['verdict'] == CA['C3 best pa_f1']['verdict'] == 'worse', f'C3 pa_f1 last = best (N26 worse): {CA["C3 pa_f1"]["verdict"]}')
        ok(abs(CA['C3 best pa_f1']['mean_d_pct'] - (-1.45)) < 0.01, f'C3 best pa_f1 = N26 -1.45: {CA["C3 best pa_f1"]["mean_d_pct"]:.3f}')
        ok(CA['C4 rd_pop_lif_memd aucpr']['pos'] == 12 and CA['C4 spkall_lif aucpr']['pos'] == 0, 'C4 planted')
        ok(abs(T['table']['rd_pop_lif_memd']['best']['pa_f1']['mean'] - 0.8223) < 0.0001, 'T2 best PA-F1 mean = 82.23')
        text = S.md(dict(sha=SHA, gates=['g'], ad_repro='PASS', T1=T1, ett_comparisons=C, ad_tables=T, ad_comparisons=CA))
        ok('## T1.' in text and '## T2.' in text and '| C3 pop LIF - Spikformer(DE), rule (b), AUC-PR (registered, main) | +' in text,
           'markdown tables')
        rows = [S.Q20.parse_line(ln, 't') for ln in AD]
        rows[0]['pa_f1'] = '0.500000'
        write(root, 'anomaly_detection', S.SA, [line(d) for d in rows])
        expect_stop(lambda: S.load_ad(SHA, artifacts=False), 'reproduction check failed', 'AD best field changed')
        rows = [S.Q20.parse_line(ln, 't') for ln in AD]
        rows[0]['last_best_epoch'] = '0'
        write(root, 'anomaly_detection', S.SA, [line(d) for d in rows])
        expect_stop(lambda: S.load_ad(SHA, artifacts=False), 'last_best_epoch', 'AD last_best_epoch')
        rows = [S.Q20.parse_line(ln, 't') for ln in AD]
        rows[0]['_order'].remove('lastw')
        write(root, 'anomaly_detection', S.SA, [line(d) for d in rows])
        expect_stop(lambda: S.load_ad(SHA, artifacts=False), 'field order', 'AD lastw missing')
        write(root, 'anomaly_detection', S.SA, AD[:-1])
        expect_stop(lambda: S.load_ad(SHA, artifacts=False), 'missing', 'AD row missing')
        # AD rounding boundary: mean d exactly +0.01 -> withheld
        keys = [(ds, s) for ds in S.ADS for s in S.SEEDS]
        A_ = {k: {'m': '0.510000', 'e': '1.000000'} for k in keys}
        B_ = {k: {'m': '0.500000', 'e': '1.000000'} for k in keys}
        x = S.ad_compare(A_, B_, keys, 'm', 'e')
        ok(x['verdict'].startswith('withheld (rounding'), f'AD d = +0.01 exactly: {x["verdict"]}')
        A_ = {k: {'m': '0.520000', 'e': '1.600000'} for k in keys}
        x = S.ad_compare(A_, B_, keys, 'm', 'e')
        ok(x['verdict'] == 'better' and x['bar'] == 'energy over', f'AD energy over: {x["verdict"]} {x["bar"]}')
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f'{N_OK} PASS, {N_FAIL} FAIL')
    return 1 if N_FAIL else 0


if __name__ == '__main__':
    sys.exit(main())
