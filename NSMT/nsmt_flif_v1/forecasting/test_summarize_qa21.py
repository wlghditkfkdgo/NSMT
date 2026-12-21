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
    for d, g in ((g1, 'G1'), (g2, 'G2')):
        ds, part, ep, end, _ = S.GATE_DIR[g]
        d = copy.deepcopy(d)
        d['sha'] = SHA
        d['time_s'] = '1'
        d['dir'] = os.path.join(root, 'forecasting', 'log', S.GE, ds, 'p96', 'x', f'1{part}model{ep}lr', f'seed42_x{end}')
        os.makedirs(d['dir'], exist_ok=True)
        out.append(d)
    return out


def zipf(p):
    import zipfile
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with zipfile.ZipFile(p, 'w') as z:
        z.writestr('archive/data.pkl', b'x')


def ad_artifacts(d, ref):
    """a run folder for one planted AD row: csvs from its fields, best_epoch.txt, logargs = the stored run's + the new options"""
    os.makedirs(os.path.join(d['dir'], 'log', 'last'), exist_ok=True)
    i, j = ref['_order'].index('val_mse_best'), ref['_order'].index('check')
    bk = ref['_order'][i:j + 1]
    lk = S.ad_lastkeys(ref['_order'])
    open(os.path.join(d['dir'], 'log', 'final+result.csv'), 'w').write(
        ','.join(['weights'] + bk) + '\n' + ','.join(['best'] + [d[k] for k in bk]) + '\n')
    open(os.path.join(d['dir'], 'log', 'last', 'final+result.csv'), 'w').write(
        ','.join(['weights'] + [k[5:] for k in lk]) + '\n' + ','.join(['last'] + [d[k] for k in lk]) + '\n')
    open(os.path.join(d['dir'], 'log', 'best_epoch.txt'), 'w').write(f"{d['best_epoch']} {d['val_mse_best']} {d['epochs_run']}")
    for f in ('last+model.pt', 'best+model.pt', 'config.pt'):
        zipf(os.path.join(d['dir'], 'model_state', f))
    sa = S.read_logargs(os.path.join(ref['dir'], 'logargs.txt'), 'stored')
    args = dict(sa)
    for k in S.AD_ARGS_FREE:
        args[k] = 'x'
    for k, v in S.AD_ARGS_NEW.items():
        args.setdefault(k, v)
    write_args(d['dir'], args)


def write_args(dd, args):
    open(os.path.join(dd, 'logargs.txt'), 'w').write(''.join(f'{k}{"-" * 20}{v}\n' for k, v in args.items()))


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
    base = tempfile.mkdtemp(prefix='qa21t_')
    root = os.path.join(os.path.realpath(base), 'r')        # one level down: the data test uses <root>/../forecasting/dataset
    os.makedirs(root)
    try:
        setup(root)
        ok(S.precheck(), 'precheck')
        G = gate_rows(root)
        write(root, 'forecasting', S.GE, [line(d) for d in G])
        ok(len(S.gate_check(SHA, artifacts=False)) == 2, 'gate pass')
        bad = copy.deepcopy(G)
        bad[0]['mse'] = '0.111111'
        write(root, 'forecasting', S.GE, [line(d) for d in bad])
        expect_stop(lambda: S.gate_check(SHA, artifacts=False), 'differs from the stored row', 'gate G1 changed mse')
        write(root, 'forecasting', S.GE, [line(d) for d in G[:1]])
        expect_stop(lambda: S.gate_check(SHA, artifacts=False), 'want 2', 'gate one row')
        # v2 P2-5 (Codex AJ counterexample): folders through '..' to a folder that does not exist
        bad = copy.deepcopy(G)
        for d, nm in zip(bad, ('one', 'two')):
            d['dir'] = os.path.join(root, 'forecasting', 'log', S.GE, '..', 'does-not-exist', nm)
        write(root, 'forecasting', S.GE, [line(d) for d in bad])
        expect_stop(lambda: S.gate_check(SHA, artifacts=False), 'normalised', 'v2 gate folders via ..')
        bad = copy.deepcopy(G)
        bad[0]['dir'], bad[1]['dir'] = G[1]['dir'], G[0]['dir']
        write(root, 'forecasting', S.GE, [line(d) for d in bad])
        expect_stop(lambda: S.gate_check(SHA, artifacts=False), 'run folder is not', 'v2 gate folders swapped')
        shutil.rmtree(G[0]['dir'])
        write(root, 'forecasting', S.GE, [line(d) for d in G])
        expect_stop(lambda: S.gate_check(SHA, artifacts=True), 'missing on disk', 'v2 gate folder missing on disk')
        os.makedirs(G[0]['dir'], exist_ok=True)
        write(root, 'forecasting', S.GE, [line(d) for d in G])
        expect_stop(lambda: S.gate_check(SHA, artifacts=True), 'final+result.csv', 'v2 gate without its csv')
        E = ett_rows(root)
        write(root, 'forecasting', S.SB, E)
        got, meta, A = S.load_ett(SHA, artifacts=False)
        ok(len(got) == 96, f'ETT rows 72 new + 24 qa20 = 96 (got {len(got)})')
        T1, C = S.ett_build(got, meta, A)
        x = C['C1_new12']
        ok(x['verdict'] == 'better' and x['n_lower'] == 36 and x['bar'] == 'pass', f'C1 new12 planted better / pass: {x["verdict"]} {x["bar"]}')
        ok(abs(x['R_pct'] - 100 * (0.4 / 0.41 - 1)) < 1e-9, 'C1 new12 R')
        ok(T1['cells']['ETTh1 96']['mse'] == Decimal('0.4') and T1['cells']['ETTh2 96']['source'] == 'qa20 (stored)', 'T1 cells')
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
        # v2 P2-7 (Codex AJ counterexample): the same collapsed row withholds every split that contains it, and only those
        ok(C3['C1_new12']['verdict'].startswith('withheld: recipe failure') and C3['C1_new12']['bar'].startswith('withheld'),
           f'v2 C1_new12 collapse: {C3["C1_new12"]["verdict"]} / {C3["C1_new12"]["bar"]}')
        ok(C3['C1']['per_dataset']['ETTh1']['verdict'].startswith('withheld') and C3['C1']['per_horizon']['96']['verdict'].startswith('withheld'),
           'v2 C1 per dataset / horizon collapse')
        ok(not C3['C1']['per_dataset']['ETTm1']['verdict'].startswith('withheld') and
           not C3['C1_qa20cells']['verdict'].startswith('withheld'), 'v2 splits without the collapsed row not withheld')
        # v2 P2-8 (Codex AJ counterexample): ETTh1 H192 MAE seeds 0.421007 / 0.421007 / 0.420986, mean exactly 0.421 = SpikF
        rows = [S.Q20.parse_line(ln, 't') for ln in E]
        for d in rows:
            if d['cond'] == 'rd_pop_lif_memd' and d['ds'] == 'ETTh1' and d['pl'] == '192':
                d['last_mae'] = {'42': '0.421007', '7': '0.421007', '2026': '0.420986'}[d['seed']]
        write(root, 'forecasting', S.SB, [line(d) for d in rows])
        got4, meta4, A4 = S.load_ett(SHA, artifacts=False)
        T4, _ = S.ett_build(got4, meta4, A4)
        R = S.refs_dec()
        c = T4['cells']['ETTh1 192']
        ok(c['mae'] == Decimal('0.421') and R['SpikF'][('ETTh1', '192')][1] == Decimal('0.421'), f'v2 exact mean {c["mae"]}')
        ok(c['rank_mae'] == 1 + sum(R[m][('ETTh1', '192')][1] < Decimal('0.421') for m in S.H01.BASE),
           f'v2 tie counted for ours: rank {c["rank_mae"]}')
        ok(S.mean([0.421007, 0.421007, 0.420986]) > 0.421, 'v1 float mean of the tie case is above 0.421 (why v2)')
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
        # v2 P1-1 (Codex AJ counterexamples): zero / nan / text values in last_* fields
        for k, v in (('last_aucpr', '0.000000'), ('last_pa_f1', '0.000000'), ('last_rho_hippo', 'nan'),
                     ('last_neuron_lif_uJ', 'nan'), ('last_kappa', 'foo'), ('last_aucroc', '1.000001'), ('last_thr', '0.000000'),
                     ('last_AC_op_M', '-1.0000'), ('last_rho_neo', 'None'), ('last_check', 'nan')):
            rows = [S.Q20.parse_line(ln, 't') for ln in AD]
            d = [x for x in rows if x['cond'] == 'rd_pop_lif_memd'][0]
            d[k] = v
            write(root, 'anomaly_detection', S.SA, [line(x) for x in rows])
            expect_stop(lambda: S.load_ad(SHA, artifacts=False), k, f'v2 AD {k}={v}')
        rows = [S.Q20.parse_line(ln, 't') for ln in AD]
        d = [x for x in rows if x['cond'] == 'spkall_lif'][0]
        d['last_rho_neo'] = '0.010000'
        write(root, 'anomaly_detection', S.SA, [line(x) for x in rows])
        expect_stop(lambda: S.load_ad(SHA, artifacts=False), 'last_rho_neo', 'v2 AD Spikformer(DE) last_rho_neo not None')
        rows = [S.Q20.parse_line(ln, 't') for ln in AD]
        d = [x for x in rows if x['cond'] == 'rd_pop_lif_memd'][0]
        d['last_total_fft_uJ'] = f'{Decimal(d["last_total_fft_uJ"]) + Decimal("0.000010"):.6f}'
        write(root, 'anomaly_detection', S.SA, [line(x) for x in rows])
        expect_stop(lambda: S.load_ad(SHA, artifacts=False), 'last_total_fft_uJ != ', 'v2 AD energy total inconsistent')
        # Codex AJ C3 counterexample: Spikformer(DE) SMD seeds 7 / 2026 last_aucpr = 0 turned 'no clear difference' into 'better'
        rows = [S.Q20.parse_line(ln, 't') for ln in ad_rows(root, bump=Decimal('0'))]
        for d in rows:
            if d['cond'] == 'spkall_lif' and d['ds'] == 'SMD' and d['seed'] in ('7', '2026'):
                d['last_aucpr'] = '0.000000'
        write(root, 'anomaly_detection', S.SA, [line(x) for x in rows])
        expect_stop(lambda: S.load_ad(SHA, artifacts=False), 'last_aucpr', 'v2 AD C3 counterexample stops')
        # v2 P2-4: AD artifacts (one row, its own folder): pass, then a missing best column, cosine logargs, epoch file, checkpoint
        ref = S.ad_stored()
        k0 = ('rd_pop_lif_memd', 'MSL', '42')
        if os.path.isfile(os.path.join(ref[k0]['dir'], 'logargs.txt')):
            d = [x for x in (S.Q20.parse_line(ln, 't') for ln in AD) if (x['cond'], x['ds'], x['seed']) == k0][0]
            ad_artifacts(d, ref[k0])
            try:
                S.ad_check(d, ref[k0], SHA, 'art', artifacts=True)
                ok(True, 'v2 AD artifacts pass')
            except S.Stop as e:
                ok(False, f'v2 AD artifacts pass: {e}')
            p = os.path.join(d['dir'], 'log', 'final+result.csv')
            keep = open(p).read()
            h, v = [x.split(',') for x in keep.splitlines()]
            open(p, 'w').write(','.join(h[:-2] + h[-1:]) + '\n' + ','.join(v[:-2] + v[-1:]) + '\n')
            expect_stop(lambda: S.ad_check(d, ref[k0], SHA, 'art', artifacts=True), 'header', 'v2 AD best csv without a column')
            open(p, 'w').write(keep)
            sa = S.read_logargs(os.path.join(d['dir'], 'logargs.txt'), 't')
            write_args(d['dir'], dict(sa, scheduler='cosine'))
            expect_stop(lambda: S.ad_check(d, ref[k0], SHA, 'art', artifacts=True), 'scheduler', 'v2 AD logargs scheduler=cosine')
            write_args(d['dir'], dict(sa, neo_kd_w='0.5'))
            expect_stop(lambda: S.ad_check(d, ref[k0], SHA, 'art', artifacts=True), 'neo_kd_w', 'v2 AD logargs new option off neutral')
            write_args(d['dir'], sa)
            open(os.path.join(d['dir'], 'log', 'best_epoch.txt'), 'w').write('0 0.1 1')
            expect_stop(lambda: S.ad_check(d, ref[k0], SHA, 'art', artifacts=True), 'best_epoch.txt', 'v2 AD best_epoch.txt')
            open(os.path.join(d['dir'], 'log', 'best_epoch.txt'), 'w').write(f"{d['best_epoch']} {d['val_mse_best']} {d['epochs_run']}")
            open(os.path.join(d['dir'], 'model_state', 'last+model.pt'), 'w').close()
            expect_stop(lambda: S.ad_check(d, ref[k0], SHA, 'art', artifacts=True), 'last+model.pt', 'v2 AD empty checkpoint')
        else:
            ok(False, 'stored AD run folder (logargs) not on disk: artifact tests not run')
        # v2 P2-9: pool log
        Q = S.queues()
        ok([len(Q[p]) for p in ('pool', 'AD pool', 'ETT pool')] == [2, 24, 72] and
           len(set(Q['ETT pool'])) == 72 and len(set(Q['AD pool'])) == 24, 'v2 registered queues 2 / 24 / 72')
        def plog(extra=(), drop=None, rc=None):
            L_ = ['[qa21 2026-12-21 17:41:04] data sha256: ' + '  '.join(f'{h}  {f}' for f, h in S.DATA_SHA.items())]
            for p, cs in Q.items():
                for i, c in enumerate(cs):
                    if c == drop:
                        continue
                    L_.append(f'[{p} gpu{i % 4} 17:41:08] START  {c}')
                    L_.append(f'[{p} gpu{i % 4} 18:41:08] DONE(rc={rc if (rc is not None and i == 0) else 0})  {c}')
                L_.append(f'[{p} gpu0] queue drained, worker exit')
            open(os.path.join(S.ROOTS['ett'], 'results', S.POOL_LOG), 'w').write('\n'.join(L_ + list(extra)) + '\n')
        plog()
        ok('PASS' in S.pool_check(), 'v2 pool log pass')
        plog(rc=1)
        expect_stop(S.pool_check, 'nonzero rc', 'v2 pool log nonzero rc')
        plog(drop=Q['AD pool'][5])
        expect_stop(S.pool_check, 'not seen exactly once', 'v2 pool log job missing')
        plog(extra=[f'[ETT pool gpu1 19:00:00] START  {Q["ETT pool"][0]}'])
        expect_stop(S.pool_check, 'not seen exactly once', 'v2 pool log job twice')
        plog(extra=['[AD pool gpu1 19:00:00] DONE(rc=0)  COND=x bash y'])
        expect_stop(S.pool_check, 'unregistered', 'v2 pool log unregistered job')
        # v2 P2-6: data hashes (the start line; the current files through a dataset folder next to the test root)
        plog()
        dd = os.path.join(S.ROOTS['ett'], '..', '..', 'forecasting', 'dataset', 'ETT-small')
        os.makedirs(dd, exist_ok=True)
        real = os.path.join(V1, '..', 'forecasting', 'dataset', 'ETT-small')
        if all(os.path.isfile(os.path.join(real, f)) for f in S.DATA_SHA):
            for f in S.DATA_SHA:
                if not os.path.exists(os.path.join(dd, f)):
                    os.symlink(os.path.realpath(os.path.join(real, f)), os.path.join(dd, f))
            ok('PASS' in S.data_check(), 'v2 data hashes pass')
            plog(extra=['[qa21 x] data sha256: ' + '0' * 64 + '  ETTh1.csv'])
            expect_stop(S.data_check, 'data sha256 lines', 'v2 data line twice')
        else:
            ok(False, 'ETT data files not found next to the code: data test not run')
        S.pinned_check()
        ok(True, 'v2 pinned references and AD json hashes')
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
        shutil.rmtree(base, ignore_errors=True)
    print(f'{N_OK} PASS, {N_FAIL} FAIL')
    return 1 if N_FAIL else 0


if __name__ == '__main__':
    sys.exit(main())
