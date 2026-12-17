"""MODI 2026-12-17 (qa20 / E22): tests of summarize_qa20.py on planted rows (temporary folders; nothing trained).
Answers are written by hand from the registered rules (pre-registration entry 2026-12-17). After Codex AH P2-6 the planted world is
built from hand-written constants (key order copied from a real smoke RESULT line; parameter counts from the stored qa18 rows; test
sizes, epochs and logargs values copied from real runs), not from the judge's own tables; boundary, CLI (-I), collapse, tie, LR-drop
and prediction-scoring cases added.
usage: python -I -B test_summarize_qa20.py"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
from decimal import Decimal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_qa20 as J  # noqa: E402

REAL = os.path.dirname(os.path.abspath(__file__))
SHA = 'abc1234'
N_OK = N_FAIL = 0


def ok(c, msg):
    global N_OK, N_FAIL
    if c:
        N_OK += 1
    else:
        N_FAIL += 1
        print('FAIL', msg)


def stops(fn, msg, want=None):
    try:
        fn()
    except J.Stop as e:
        ok(want is None or want in str(e), f'{msg}: stopped with a different message: {e}')
        return
    ok(False, f'{msg}: did not stop')


# ------------------------------------------------------------------ hand-written constants
# a real smoke row (qa20smoke, F8 ETTh2 H96 seed 42, 2026-12-17), copied as text: the key order; F8y / D8y add sync=1 before patience
REAL_F8 = ('RESULT exp=nsmt_flif_v1_ett_dual ds=ETTh2 pl=96 cond=rd_pop_lif_memd seed=42 mse=0.287278 mae=0.334245 val_loss_best=0.313478 '
           'n=1871520 total_op_M=13.9776 AC_op_M=1.0565 MAC_op_M=1.9999 params_M=0.171072 syops_firing_rate=0.478577 syn_energy_uJ=10.150296 '
           'neuron_lif_uJ=3.463720 neuron_model_fft_uJ=4.805570 neuron_model_direct_uJ=4.805570 total_fft_uJ=14.955865 total_direct_uJ=14.955865 '
           'rho_neo=0.019922 rho_hippo=0.052339 n_spiking_layers=9 kappa=5.111111 last_mse=0.287278 last_mae=0.334245 '
           'last_syn_energy_uJ=10.150296 last_total_fft_uJ=14.955865 last_total_direct_uJ=14.955865 last_syops_firing_rate=0.478577 '
           'best_epoch_val_epochs=0:0.313478:1 params=171072 time_s=67 seq_len=96 drop=0.1 wdx=1 vpe=1 hwd=10 patience=2 pe=0 '
           'sha=d863521f3 dir=/x')
KEYS = [t.split('=')[0] for t in REAL_F8.split()[1:]]
CSVH = ('weights,mse,mae,val_loss_best,n,total_op_M,AC_op_M,MAC_op_M,params_M,syops_firing_rate,syn_energy_uJ,neuron_lif_uJ,'
        'neuron_model_fft_uJ,neuron_model_direct_uJ,total_fft_uJ,total_direct_uJ,rho_neo,rho_hippo,n_spiking_layers,kappa').split(',')
EXPS = {'rd_pop_lif_memd': 'nsmt_flif_v1_ett_dual', 'spkall_lif': 'nsmt_flif_v1_gen_ett'}
PARAMS = {('rd_pop_lif_memd', 'ETTh2', '96'): 171072, ('rd_pop_lif_memd', 'ETTh2', '720'): 1129536,
          ('rd_pop_lif_memd', 'ETTm2', '96'): 179712, ('rd_pop_lif_memd', 'ETTm2', '720'): 1138176,
          ('spkall_lif', 'ETTh2', '96'): 169280, ('spkall_lif', 'ETTh2', '720'): 1127744,
          ('spkall_lif', 'ETTm2', '96'): 173440, ('spkall_lif', 'ETTm2', '720'): 1131904}
NT = {('ETTh2', '96'): 1871520, ('ETTh2', '720'): 10891440, ('ETTm2', '96'): 7677600, ('ETTm2', '720'): 54437040}
EP = {'ETTh2': 100, 'ETTm2': 50}
CONDS = {'F8': ('rd_pop_lif_memd', False), 'F8y': ('rd_pop_lif_memd', True), 'D8': ('spkall_lif', False), 'D8y': ('spkall_lif', True)}
SEEDS = ('42', '7', '2026', '123', '1024')
# logargs values copied from the smoke runs (qa20smoke, 2026-12-17); lr_warmup is -1.0 and prints as 'lr_warmup---...-1.0'
MODEL_ARGS = {'rd_pop_lif_memd': dict(model='myModel', neo_neuron='pop_lif', neo_where='both', hippo_ssa='False', hippo_T='4', hippo_xattn='True',
                                      hippo_xattn_mode='query', res_mode='iand', neo_res='ms', neuron_all='lif', pop_soma_init='0.5',
                                      neo_readout='memd'),
              'spkall_lif': dict(model='myModel', neo_neuron='sj_lif', neo_where='both', hippo_ssa='True', hippo_T='4', hippo_xattn='False',
                                 hippo_xattn_mode='replace', res_mode='iand', neo_res='none', neuron_all='lif', pop_soma_init='None',
                                 neo_readout='spike')}
COMMON_ARGS = dict(batch_size='64', lr='0.0005', scheduler='reduce', weight_decay='0.06', patch_size='8', embed_dim='64',
                   token_step='0', ssa_pe='0', wd_exclude_1d='1', aux_alpha='0.0', prefix_len='0', lr_warmup='-1.0', keep_ratio='0.15')
DS_ARGS = {'ETTh2': dict(num_heads='8', time_num_layers='1', mlp_ratios='0.5'), 'ETTm2': dict(num_heads='16', time_num_layers='2', mlp_ratios='1.0')}


def f6(x):
    return f'{x:.6f}'


def la_line(k, x):
    return f'{k}{"-" * (100 - len(k) - len(str(x)))}{x}'


def make_row(root, name, ds, pl, seed, mse, mae, energy, last=None, best_epoch=5, **over):
    """last = (last_mse, last_mae, last_energy); default = equal to the best values. Writes the run files and returns the RESULT line.
    over: RESULT values to replace; keys starting with '_' steer the files (_lrdrop: first epoch at the lowered rate; _tie: a
    6-decimal tie of the validation loss one epoch after the best)."""
    c, y = CONDS[name]
    lm, la, le = last if last else (mse, mae, energy)
    e = min(EP[ds], best_epoch + 1 + 2)
    d = os.path.join(root, 'log', 'flif-v1-ett-qa20orig', ds, f'p{pl}', '261217',
                     f'261217+{c}_hwd10{"_sync" if y else ""}_pat2+seed{seed}+model+myModel+epoch+{EP[ds]}+lr+0.0005',
                     f'seed{seed}_run')
    P = PARAMS[(c, ds, pl)]
    best = {'mse': f6(mse), 'mae': f6(mae), 'val_loss_best': '0.300000', 'n': str(NT[(ds, pl)]), 'total_op_M': '13.9776',
            'AC_op_M': '1.0565', 'MAC_op_M': '1.9999', 'params_M': f6(P / 1e6), 'syops_firing_rate': '0.400000', 'syn_energy_uJ': f6(energy),
            'neuron_lif_uJ': '3.463720', 'neuron_model_fft_uJ': '4.805570', 'neuron_model_direct_uJ': '4.805570', 'total_fft_uJ': '2.000000',
            'total_direct_uJ': '2.000000', 'rho_neo': '0.019922' if c == 'rd_pop_lif_memd' else 'None', 'rho_hippo': '0.052339',
            'n_spiking_layers': '9', 'kappa': '5.111111'}
    lastd = dict(best, mse=f6(lm), mae=f6(la), syn_energy_uJ=f6(le))
    if best_epoch != e - 1:                       # other weights at the stop: the other energy columns differ too
        lastd.update(total_fft_uJ='2.100000', total_direct_uJ='2.100000', syops_firing_rate='0.410000')
    v = dict(exp=EXPS[c], ds=ds, pl=pl, cond=c, seed=seed, **best)
    v.update(last_mse=lastd['mse'], last_mae=lastd['mae'], last_syn_energy_uJ=lastd['syn_energy_uJ'], last_total_fft_uJ=lastd['total_fft_uJ'],
             last_total_direct_uJ=lastd['total_direct_uJ'], last_syops_firing_rate=lastd['syops_firing_rate'],
             best_epoch_val_epochs=f'{best_epoch}:0.300000:{e}', params=str(P), time_s='100', seq_len='96', drop='0.1', wdx='1', vpe='1',
             hwd='10', sync='1', patience='2', pe='0', sha=SHA, dir=d)
    v.update({k: x for k, x in over.items() if not k.startswith('_')})
    keys = KEYS[:KEYS.index('patience')] + (['sync'] if y else []) + KEYS[KEYS.index('patience'):]
    os.makedirs(os.path.join(d, 'log', 'last'), exist_ok=True)
    for sub, w, vals in (('log', 'best', best), (os.path.join('log', 'last'), 'last', lastd)):
        open(os.path.join(d, sub, 'final+result.csv'), 'w').write(','.join(CSVH) + '\n' + ','.join([w] + [vals[k] for k in CSVH[1:]]) + '\n')
        fp = {'weights': w, 'n': int(vals['n'])}
        fp.update({k: float(vals[k]) for k in ('mse', 'mae', 'val_loss_best', 'syn_energy_uJ', 'total_fft_uJ', 'total_direct_uJ',
                                                'syops_firing_rate')})
        json.dump(fp, open(os.path.join(d, sub, 'full_precision.json'), 'w'))
    open(os.path.join(d, 'log', 'best_epoch.txt'), 'w').write(f'{best_epoch} 0.300000 {e}\n')
    with open(os.path.join(d, 'log', 'best_log_0.csv'), 'w') as f:
        f.write('epoch,train_loss,val_loss,val_mse,val_mae\n')
        for k in range(e):
            vl = '0.300000' if (k == best_epoch or (over.get('_tie') and k == best_epoch + 1)) else f6(0.31 + 0.001 * abs(k - best_epoch))
            f.write(f'{k},0.400000,{vl},0.200000,0.300000\n')
    la_ = dict(seed=seed, patience='2', val_per_epoch='1', head_wd='10.0', head_dropout='0.1', step_loss='1' if y else '0', pred_len=pl,
               seq_len='96', data=ds, epoch=str(EP[ds]))
    la_.update(COMMON_ARGS)
    la_.update(DS_ARGS[ds])
    la_.update(MODEL_ARGS[c])
    open(os.path.join(d, 'logargs.txt'), 'w').write(''.join(la_line(k, x) + '\n' for k, x in la_.items()))
    drop_at = over.get('_lrdrop')
    sd = os.path.join(root, 'log', 'flif-v1-ett-qa20orig')
    with open(os.path.join(sd, f'ett_{ds}_p{pl}_{c}_hwd10{"_sync" if y else ""}_pat2_seed{seed}_20261217_abc1234.stdout'), 'w') as f:
        f.write('/site-packages/timm/models/registry.py:4: FutureWarning: Importing from timm.models.registry is deprecated\n')
        for k in range(e):
            lr = 5e-4 * (0.1 if drop_at is not None and k >= drop_at else 1)
            f.write(f'epoch {k} (lr={lr:.3e}) train L1 0.40000 val L1 0.30000 (best 0.30000 @ {min(k, best_epoch)}) 10s\n')
    return 'RESULT ' + ' '.join(f'{k}={v[k]}' for k in keys)


def write_gates(root, mutate=None):
    st = J.stored_rows()
    out = []
    for name in ('F8y', 'D8y'):
        d = dict(st[name])
        d['time_s'], d['sha'], d['dir'] = '999', SHA, '/elsewhere'
        if mutate and name in mutate:
            d.update(mutate[name])
        out.append('RESULT ' + ' '.join(f'{k}={d[k]}' for k in d['_order']))
    os.makedirs(os.path.join(root, 'results', 'flif-v1-ett-qa20-repro'), exist_ok=True)
    open(os.path.join(root, 'results', 'flif-v1-ett-qa20-repro', 'raw.txt'), 'w').write('\n'.join(out) + '\n')


def world(spec, drop=None):
    """spec(name, ds, pl, seed) -> (mse, mae, energy, last or None). Writes the 80 runs, raw.txt, the qa18sync copy and the gates."""
    root = tempfile.mkdtemp(prefix='t20_')
    J.ROOTS['ett'] = root
    lines = []
    for name in CONDS:
        for ds in ('ETTh2', 'ETTm2'):
            for pl in ('96', '720'):
                for s in SEEDS:
                    if drop and (name, ds, pl, s) in drop:
                        continue
                    lines.append(make_row(root, name, ds, pl, s, *spec(name, ds, pl, s)))
    os.makedirs(os.path.join(root, 'results', 'flif-v1-ett-qa20orig'))
    open(os.path.join(root, 'results', 'flif-v1-ett-qa20orig', 'raw.txt'), 'w').write('\n'.join(lines) + '\n')
    os.makedirs(os.path.join(root, 'results', 'flif-v1-ett-qa18sync'))
    shutil.copy(os.path.join(REAL, 'results', 'flif-v1-ett-qa18sync', 'raw.txt'), os.path.join(root, 'results', 'flif-v1-ett-qa18sync', 'raw.txt'))
    write_gates(root)
    return root


def base(name, ds, pl, s):
    return 0.30, 0.35, 10.0, None


def run_judge():
    got, meta = J.load_new(SHA)
    return J.readings(got, meta)


def cli(root, *extra):
    return subprocess.run([sys.executable, '-I', '-B', os.path.join(REAL, 'summarize_qa20.py'), '--sha', SHA, '--root', root, *extra],
                          capture_output=True, text=True)


# ------------------------------------------------------------------ t0: key set and registered constants, by hand
ok(J.keyset('F8', False, True) == KEYS, 't0 judge key order = the real smoke row')
ok(J.keyset('F8y', True, True) == KEYS[:KEYS.index('patience')] + ['sync'] + KEYS[KEYS.index('patience'):], 't0 sync key position')
ok(J.PARAMS == {k: str(v) for k, v in PARAMS.items()} and J.NTEST == {k: str(v) for k, v in NT.items()} and J.EPOCHS == EP,
   't0 judge constants = hand-written values')
ok(J.H == Decimal('0.0000005000005'), 't0 h = 0.5e-6 (1 + 1e-6) exactly')
ok(J.PATIENCE == 2 and J.FIXED['vpe'] == '1' and J.FIXED['patience'] == '2', 't0 protocol (b) constants')
ok(J.need(12) == 8 and J.need(20) == 14 and J.need(8) == 6, 't0 need = ceil(2 n / 3)')
for c, a in MODEL_ARGS.items():
    ok(all(a[k] == v for k, v in J.LOGARGS_MODEL[c].items()), f't0 judge logargs expectations for {c} = the smoke run values')
ok(all(COMMON_ARGS[k] == v for k, v in J.LOGARGS_COMMON.items()), 't0 judge common logargs = the smoke run values')
ok(all(DS_ARGS[ds][k] == v for ds in DS_ARGS for k, v in J.LOGARGS_DS[ds].items()) and set(J.LOGARGS_DS) == set(DS_ARGS),
   't0 judge per-dataset logargs = the smoke run values (ETTm2 16 heads)')


# ------------------------------------------------------------------ t1: planted verdicts
# F8y last MSE 3 % below F8 in 16 / 20 pairs and 1 % above in 4 -> R = (16 * -3 + 4 * 1) / 20 = -2.2 % -> S1 better.
# MAE: F8y last 0.340 vs F8 0.350 -> MAE margin 0.010; MSE margin = 0.30 * 0.022 = 0.0066 -> bar pass (energy equal).
# D8y = D8 * 1.005 everywhere -> R +0.5 % -> no clear difference; bar below.
# F8 vs D8: 0.30 vs 0.29 -> r = +3.448 %, 20 / 20 higher -> S4 worse; bar below.
# The best-weights view is planted the other way round (F8y best MSE 5 % above F8) -> S1_bestweights worse.
def idx(ds, pl, s):
    return SEEDS.index(s) + 5 * ('ETTh2', 'ETTm2').index(ds) + 10 * ('96', '720').index(pl)


def spec1(name, ds, pl, s):
    if name == 'F8':
        return 0.30, 0.35, 10.0, None
    if name == 'F8y':
        return 0.315, 0.35, 10.0, (0.30 * (0.97 if idx(ds, pl, s) % 5 != 0 else 1.01), 0.34, 10.0)
    if name == 'D8':
        return 0.29, 0.35, 10.0, None
    return 0.29 * 1.005, 0.35, 10.0, None


root = world(spec1)
r = run_judge()
S1, S2, S4 = r['registered']['S1'], r['registered']['S2'], r['registered']['S4']
ok(S1['verdict'] == 'better' and S1['n_lower'] == 16 and abs(S1['R_pct'] + 2.2) < 1e-9, f't1 S1 {S1["verdict"]} {S1["n_lower"]} {S1["R_pct"]}')
ok(S1['bar'] == 'pass' and abs(S1['mse_margin'] - 0.0066) < 1e-12 and abs(S1['mae_margin'] - 0.01) < 1e-12, f't1 S1 bar {S1["bar"]}')
ok(S1['need'] == 14 and S1['n'] == 20, 't1 need 14 of 20')
ok(S2['verdict'] == 'no clear difference' and S2['bar'] == 'below' and abs(S2['R_pct'] - 0.5) < 1e-9, f't1 S2 {S2["verdict"]} {S2["bar"]}')
ok(S4['verdict'] == 'worse' and S4['n_higher'] == 20 and S4['bar'] == 'below', f't1 S4 {S4["verdict"]} {S4["n_higher"]}')
ok(set(r['registered']) == {'S1', 'S2', 'S4'} and 'S5' in r['report'], 't1 registered = S1 / S2 / S4, S5 report only')
ok(r['report']['S1_bestweights']['verdict'] == 'worse', 't1 best-weights view uses mse / mae')
ok(abs(r['report']['S3_interaction_pp'] - (-2.7)) < 1e-9, f't1 S3 {r["report"]["S3_interaction_pp"]}')
s3 = r['report']['S1_3seed_qa18rule']
ok(s3['n'] == 12 and s3['need'] == 8, f't1 3-seed subset size {s3["n"]} need {s3["need"]}')
sn = r['report']['S1_newseeds_123_1024']
ok(sn['n'] == 8 and sn['need'] == 6, f't1 new-seed view size {sn["n"]} need {sn["need"]}')
ok(S1['cells']['ETTh2 H96']['n_lower'] == 4 and abs(S1['cells']['ETTh2 H96']['mean_r_pct'] - (-2.2)) < 1e-9, f't1 cell view {S1["cells"]}')
ok(r['report']['epochs']['F8 ETTh2 H96'] == {'best_epoch': [5] * 5, 'epochs_run': [8] * 5}, 't1 epochs run = best 5 + 1 + 2')
ok(r['action_S1'].startswith('S1 better and bar pass -> step loss is an adoption candidate'), f't1 action {r["action_S1"]}')
# protocol (a) views from the stored rows. Answers: qa18 summary (S1 -0.56 %, 11 / 12; S2 -0.62 %, 10 / 12), the 12-17 last-weights
# reading (S1 -1.08 %, 12 / 12) and Codex AH's own recomputation (S1 -0.55705, last -1.07998, S2 -0.62106, S4 +0.29083)
P = r['report']['protocol']
pa = P['S1 under (a), best weights']
ok(round(pa['R_pct'], 5) == -0.55705 and pa['n_lower'] == 11, f't1 (a) S1 best {pa["R_pct"]} {pa["n_lower"]}')
pa = P['S2 under (a), best weights']
ok(round(pa['R_pct'], 5) == -0.62106 and pa['n_lower'] == 10, f't1 (a) S2 best {pa["R_pct"]} {pa["n_lower"]}')
pa = P['S4 under (a), best weights']
ok(round(pa['R_pct'], 5) == 0.29083, f't1 (a) S4 best {pa["R_pct"]}')
pl_ = [v for k, v in P.items() if k.startswith('S1 under (a), last weights')]
ok(len(pl_) == 1 and round(pl_[0]['R_pct'], 5) == -1.07998 and pl_[0]['n_lower'] == 12, f't1 (a) S1 last {pl_}')
ok(pl_[0]['bar'] == 'N/A' and pl_[0]['energy_ratio'] is None, f't1 (a) last view has no energy and no bar: {pl_[0]["bar"]}')
ok(P['F8: (b) last vs (a) best = registered under (a)']['n'] == 12, 't1 protocol shift has 12 pairs')
ok(len(r['report']['lr_drop']) == 16 and all(v['runs_with_lr_drop'] == 0 and v['n'] == 5 for v in r['report']['lr_drop'].values()),
   't1 lr report: 16 condition-cells, no drops')
ok(r['report']['ties'] == {'runs': 80, 'runs_with_a_6_decimal_tie_after_best': 0, 'where': []}, f't1 ties {r["report"]["ties"]}')
pr = r['predictions']
ok(pr['P1'] is False and pr['P1_direction_12of20'] is True and pr['P2'] is True and pr['P3'] is False and pr['P5'] is True
   and pr['P5_medians'] == {'ETTh2': 8.0, 'ETTm2': 8.0} and isinstance(pr['P4_hits_of_4'], int), f't1 predictions {pr}')
txt = J.write_summary(r, SHA, J.gate_check(SHA))
ok('**S1** F8y vs F8' in txt and 'gate D8y ETTh2 H96 seed 42: PASS' in txt and '## Protocol (b) vs (a)' in txt and '**S1 label:**' in txt
   and 'not a significance test' in txt and 'energy N/A' in txt
   # new seeds: idx % 5 == 0 only for seed 42 -> seeds 123 / 1024 all 3 % lower: R -3 %, 8 / 8
   and 'new seeds 123 / 1024 only (8 pairs, report only): better; bar pass | R -3.000 %, lower 8 / 8 (need 6)' in txt, 't1 summary text')
ok(os.path.isfile(os.path.join(root, 'results', 'flif-v1-qa20', 'decision.json')), 't1 decision.json written in the test folder')
# report-only failures keep the registered verdicts: a changed qa18sync file, and a SystemExit inside the (a) loader (qa18 Stop)
st_ = os.path.join(root, 'results', 'flif-v1-ett-qa18sync', 'raw.txt')
keep = open(st_).read()
open(st_, 'a').write('\n')
r2 = run_judge()
ok(list(r2['report']['protocol']) == ['not computed'] and r2['registered']['S1']['verdict'] == 'better' and r2['predictions']['P4_hits_of_4'] is None,
   't1 a changed qa18sync file: protocol report not computed, registered verdicts kept, P4 not scored')
open(st_, 'w').write(keep)
orig_sa = J.stored_a


def raise_exit():
    raise SystemExit('qa18 Stop')


J.stored_a = raise_exit
r2 = run_judge()
J.stored_a = orig_sa
ok(list(r2['report']['protocol']) == ['not computed'] and r2['report']['protocol']['not computed'].startswith('SystemExit'),
   f't1 SystemExit in the (a) loader is caught: {r2["report"]["protocol"]}')
# the real CLI in isolated mode (Codex AH P1-2): exit 0, protocol report computed, summary printed
cp = cli(root)
ok(cp.returncode == 0 and 'S1 under (a), best weights' in cp.stdout and 'not computed' not in cp.stdout.split('## Protocol')[-1]
   and 'S1 better and bar pass' in cp.stdout, f't1 isolated CLI: rc {cp.returncode} {cp.stdout[-300:]} {cp.stderr[-300:]}')
cp = cli(root, '--gate-only')
ok(cp.returncode == 0 and cp.stdout.count(': PASS') == 2 and 'Registered' not in cp.stdout, f't1 CLI gate-only {cp.stdout}')
raw = os.path.join(root, 'results', 'flif-v1-ett-qa20orig', 'raw.txt')
keep = open(raw).read()
open(raw, 'w').write(keep.replace(' vpe=1 ', ' vpe=4 ', 1))
cp = cli(root)
ok(cp.returncode == 1 and cp.stdout.splitlines()[-1].startswith('STOP:') and 'vpe=4' in cp.stdout, f't1 CLI stop: rc {cp.returncode} {cp.stdout[-200:]}')
open(raw, 'w').write(keep)
shutil.rmtree(root)


# ------------------------------------------------------------------ t2: 13 of 20 lower -> not better although R <= -1 %
# 13 pairs 5 % lower, 7 pairs 0.1 % higher: R = (13 * -5 + 7 * 0.1) / 20 = -3.215 %
def spec2(name, ds, pl, s):
    if name == 'F8y':
        return 0.30, 0.35, 10.0, (0.30 * (0.95 if idx(ds, pl, s) < 13 else 1.001), 0.35, 10.0)
    return 0.30, 0.35, 10.0, None


root = world(spec2)
r = run_judge()
x = r['registered']['S1']
ok(x['verdict'] == 'no clear difference' and x['n_lower'] == 13 and abs(x['R_pct'] + 3.215) < 1e-9, f't2 {x["verdict"]} {x["n_lower"]} {x["R_pct"]}')
ok(r['action_S1'].startswith('S1 adoption margins not met'), f't2 action {r["action_S1"]} (MAE margin 0)')
ok(r['predictions']['P1'] is False and r['predictions']['P1_direction_12of20'] is True, 't2 P1 false (R below -1 %), direction 13 >= 12')
shutil.rmtree(root)


# ------------------------------------------------------------------ t3: energy over and rounding withheld (end to end)
def spec3(name, ds, pl, s):
    if name == 'F8y':
        return 0.30, 0.35, 15.5, (0.29, 0.33, 15.5)   # margins 0.01 / 0.02, energy 15.5 / 10 = 1.55x
    if name == 'D8y':                                  # MSE margin exactly 0.001 at 6 decimals -> rounding can flip the bar
        return 0.30, 0.35, 10.0, (0.299, 0.30, 10.0)
    return 0.30, 0.35, 10.0, None


root = world(spec3)
r = run_judge()
ok(r['registered']['S1']['bar'] == 'energy over' and r['registered']['S1']['verdict'] == 'better', f't3 S1 {r["registered"]["S1"]["bar"]}')
ok(r['action_S1'].startswith('S1 accuracy margins met but energy over'), f't3 action {r["action_S1"]}')
ok(r['registered']['S2']['bar'] == 'withheld (rounding; nominal pass)' and r['registered']['S2']['verdict'] == 'no clear difference',
   f't3 S2 {r["registered"]["S2"]["verdict"]} / {r["registered"]["S2"]["bar"]}')
ok(r['predictions']['P2'] is None, 't3 P2 scoring withheld when S2 is withheld')
shutil.rmtree(root)


# ------------------------------------------------------------------ t3b: compare() boundaries with hand-written strings
def cmp_(ma, mb, aa, ab, ea=None, eb=None, n=20):
    at = lambda v, i: v[i] if isinstance(v, list) else v  # noqa: E731
    A = {i: {'m': at(ma, i), 'a': at(aa, i), 'e': at(ea, i) if ea else None} for i in range(n)}
    B = {i: {'m': at(mb, i), 'a': at(ab, i), 'e': at(eb, i) if eb else None} for i in range(n)}
    return J.compare(A, B, list(range(n)), 'm', 'a', 'e' if ea else None)


# Codex AH P1-3: MAE margin 0.001001 at 6 decimals; the unfavourable corner is 0.000999999999 -> withheld (both MAE levels)
x = cmp_('0.290000', '0.300000', '0.298999', '0.300000', '10.000000', '10.000000')
ok(x['bar'] == 'withheld (rounding; nominal pass)', f't3b Codex AH example 1: {x["bar"]}')
x = cmp_('0.290000', '0.300000', '0.448999', '0.450000', '10.000000', '10.000000')
ok(x['bar'] == 'withheld (rounding; nominal pass)', f't3b Codex AH example 2: {x["bar"]}')
x = cmp_('0.290000', '0.300000', '0.298000', '0.300000', '10.000000', '10.000000')
ok(x['bar'] == 'pass', f't3b MAE margin 0.002 passes: {x["bar"]}')
x = cmp_('0.290000', '0.300000', '0.299000', '0.300000', '10.000000', '10.000000')
ok(x['bar'] == 'withheld (rounding; nominal pass)', f't3b MAE margin exactly 0.001: {x["bar"]}')
x = cmp_('0.290000', '0.300000', '0.299001', '0.300000', '10.000000', '10.000000')   # true margin can reach 0.001
ok(x['bar'] == 'withheld (rounding; nominal below)', f't3b MAE margin 0.000999 is withheld: {x["bar"]}')
x = cmp_('0.290000', '0.300000', '0.299002', '0.300000', '10.000000', '10.000000')   # at most 0.000999000001
ok(x['bar'] == 'below', f't3b MAE margin 0.000998 is below at every corner: {x["bar"]}')
# R exactly -1 % (0.297 / 0.300) with 20 / 20 lower: nominal better, a corner gives R > -1 % -> withheld
x = cmp_('0.297000', '0.300000', '0.350000', '0.350000', '1.000000', '1.000000')
ok(x['verdict'] == 'withheld (rounding; nominal better)', f't3b R exactly -1 %: {x["verdict"]}')
x = cmp_('0.296000', '0.300000', '0.350000', '0.350000', '1.000000', '1.000000')
ok(x['verdict'] == 'better', f't3b R -1.33 %: {x["verdict"]}')
x = cmp_('0.303000', '0.300000', '0.350000', '0.350000', '1.000000', '1.000000')
ok(x['verdict'] == 'withheld (rounding; nominal worse)', f't3b R exactly +1 %: {x["verdict"]}')
# 14 / 13 lower with the other pairs clearly higher (0.301): R -1.3 % / -2.05 %
x = cmp_(['0.294000'] * 14 + ['0.301000'] * 6, '0.300000', '0.350000', '0.350000', '1.000000', '1.000000')
ok(x['verdict'] == 'better' and x['n_lower'] == 14, f't3b 14 lower {x["verdict"]}')
x = cmp_(['0.290000'] * 13 + ['0.301000'] * 7, '0.300000', '0.350000', '0.350000', '1.000000', '1.000000')
ok(x['verdict'] == 'no clear difference' and x['n_lower'] == 13, f't3b 13 lower {x["verdict"]}')
# 13 lower and 7 exact ties: a corner turns the ties into 'lower' (20) -> the label changes -> withheld
x = cmp_(['0.290000'] * 13 + ['0.300000'] * 7, '0.300000', '0.350000', '0.350000', '1.000000', '1.000000')
ok(x['verdict'] == 'withheld (rounding; nominal no clear difference)', f't3b 13 lower + 7 ties: {x["verdict"]}')
# energy exactly 1.5x: nominal pass, a corner exceeds 1.5 -> withheld; 1.4x -> pass; 1.6x -> energy over
x = cmp_('0.290000', '0.300000', '0.290000', '0.300000', '15.000000', '10.000000')
ok(x['bar'] == 'withheld (rounding; nominal pass)', f't3b energy exactly 1.5x: {x["bar"]}')
x = cmp_('0.290000', '0.300000', '0.290000', '0.300000', '14.000000', '10.000000')
ok(x['bar'] == 'pass' and abs(x['energy_ratio'] - 1.4) < 1e-12, f't3b energy 1.4x: {x["bar"]}')
x = cmp_('0.290000', '0.300000', '0.290000', '0.300000', '16.000000', '10.000000')
ok(x['bar'] == 'energy over', f't3b energy 1.6x: {x["bar"]}')
# energy: ratio of means, not mean of ratios: A (1, 3) vs B (2, 2) x 10 -> ratio of means 1.0; mean of ratios 1.25
x = cmp_('0.290000', '0.300000', '0.290000', '0.300000', ['1.000000', '3.000000'] * 10, '2.000000')
ok(abs(x['energy_ratio'] - 1.0) < 1e-12 and x['bar'] == 'pass', f't3b energy ratio of means {x["energy_ratio"]}')
# MSE: mean of ratios, not ratio of means: A (0.1, 1.0) vs B (0.2, 0.8) x 10 -> r = (-50 %, +25 %), R = -12.5 %
x = cmp_(['0.100000', '1.000000'] * 10, ['0.200000', '0.800000'] * 10, '0.350000', '0.350000', '1.000000', '1.000000')
ok(abs(x['R_pct'] + 12.5) < 1e-9 and x['verdict'] == 'no clear difference' and x['n_lower'] == 10, f't3b mean of ratios {x["R_pct"]}')
# no energy -> bar N/A, verdict still computed
x = cmp_('0.290000', '0.300000', '0.290000', '0.300000')
ok(x['bar'] == 'N/A' and x['energy_ratio'] is None and x['verdict'] == 'better', f't3b no energy {x["bar"]}')
stops(lambda: cmp_('0.29000', '0.300000', '0.290000', '0.300000'), 't3b a 5-decimal metric stops', '6 decimals')

# ------------------------------------------------------------------ t4: fail-closed cases
root = world(base, drop={('F8', 'ETTh2', '96', '7')})
stops(lambda: J.load_new(SHA), 't4 missing row', 'rows; missing')
shutil.rmtree(root)

root = world(base)
raw = os.path.join(root, 'results', 'flif-v1-ett-qa20orig', 'raw.txt')
L0 = open(raw).read().splitlines()


def with_lines(lines):
    open(raw, 'w').write('\n'.join(lines) + '\n')


def mut(i, a, b, lines=None):
    ls = list(lines or L0)
    assert a in ls[i], (a, ls[i][:80])
    ls[i] = ls[i].replace(a, b, 1)
    with_lines(ls)
    return ls


ok(J.load_new(SHA) is not None, 't4 base world loads')
with_lines(L0 + [L0[0]])
stops(lambda: J.load_new(SHA), 't4 duplicate', 'twice')
with_lines(L0 + ['SKIP something'])
stops(lambda: J.load_new(SHA), 't4 SKIP', 'SKIP')
with_lines(L0 + ['note: something'])
stops(lambda: J.load_new(SHA), 't4 unexpected line', 'unexpected line')
for name, a, b, want in (
        ('vpe', ' vpe=1 ', ' vpe=4 ', 'vpe=4'), ('patience', ' patience=2 ', ' patience=10 ', 'patience=10'),
        ('sha', f' sha={SHA} ', ' sha=fff0000 ', 'registered commit'),
        ('epochs run', 'best_epoch_val_epochs=5:0.300000:8', 'best_epoch_val_epochs=5:0.300000:9', 'epochs_run 9'),
        ('epochs run short', 'best_epoch_val_epochs=5:0.300000:8', 'best_epoch_val_epochs=5:0.300000:7', 'epochs_run 7'),
        ('inner validation tag', 'best_epoch_val_epochs=5:0.300000:8', 'best_epoch_val_epochs=5:0.300000:8:100/200', 'VPE=1'),
        ('best val differs', 'best_epoch_val_epochs=5:0.300000:8', 'best_epoch_val_epochs=5:0.300001:8', 'val_loss_best'),
        ('n', ' n=1871520 ', ' n=1871521 ', 'n=1871521'), ('nan', ' mse=0.300000 ', ' mse=nan ', 'not finite'),
        ('zero metric', ' last_mse=0.300000 ', ' last_mse=0.000000 ', '<= 0'), ('extra field', ' pe=0 ', ' pe=0 extra=1 ', 'field set'),
        ('missing field', ' hwd=10 ', ' ', 'field set'), ('folder name', '_pat2+seed', '_pat3+seed', 'run folder'),
        ('folder epochs', '+epoch+100+', '+epoch+50+', 'run folder'),
        ('folder with ..', '/p96/261217/', '/p96/../p96/261217/', 'run folder'),
        ('params vs params_M', ' params=171072 ', ' params=171073 ', 'params'),
        ('condition', ' cond=rd_pop_lif_memd ', ' cond=rd_pop_lif_memd_acc ', 'unregistered'),
        ('exp', ' exp=nsmt_flif_v1_ett_dual ', ' exp=nsmt_flif_v1_gen_ett ', 'exp='),
        ('unregistered seed', ' seed=42 ', ' seed=43 ', 'not registered'),
        ('5 decimals', ' mae=0.350000 ', ' mae=0.35000 ', '6 decimals'),
        ('firing rate > 1', ' syops_firing_rate=0.400000 ', ' syops_firing_rate=1.400000 ', 'outside [0, 1]'),
        ('rho_neo > 1', ' rho_neo=0.019922 ', ' rho_neo=1.019922 ', 'outside [0, 1]'),
        ('negative op count', ' AC_op_M=1.0565 ', ' AC_op_M=-1.0565 ', '< 0'),
        ('csv vs RESULT (last)', ' last_syn_energy_uJ=10.000000 ', ' last_syn_energy_uJ=10.000001 ', 'log/last/final+result.csv'),
        ('csv vs RESULT (best)', ' syn_energy_uJ=10.000000 ', ' syn_energy_uJ=10.000001 ', 'log/final+result.csv')):
    mut(0, a, b)
    stops(lambda: J.load_new(SHA), f't4 {name}', want)
iD = next(k for k, x in enumerate(L0) if ' cond=spkall_lif ' in x)
mut(iD, ' rho_neo=None ', ' rho_neo=0.000000 ')
stops(lambda: J.load_new(SHA, artifacts=False), 't4 D with a Neocortex rate', 'rho_neo=0.000000')
iY = next(k for k, x in enumerate(L0) if ' sync=1 ' in x)
mut(iY, ' sync=1 ', ' sync=0 ')
stops(lambda: J.load_new(SHA, artifacts=False), 't4 sync=0 at the sync position', 'field set')
with_lines(L0)
# best-epoch boundaries on ETTm2 (E = 50), RESULT only: best 47 / 48 with 50 run ok (stopped at the cap), best 49 / 50 ok if the
# last values equal the best ones, best 50 or 51 / 50 stop
i = next(k for k, x in enumerate(L0) if ' ds=ETTm2 ' in x)
eq = L0[i].replace(' last_total_fft_uJ=2.100000 ', ' last_total_fft_uJ=2.000000 ').replace(
    ' last_total_direct_uJ=2.100000 ', ' last_total_direct_uJ=2.000000 ').replace(' last_syops_firing_rate=0.410000 ', ' last_syops_firing_rate=0.400000 ')
for b_, line, okk, want in ((47, L0[i], True, ''), (48, L0[i], True, ''), (49, L0[i], False, 'last != best'), (49, eq, True, ''),
                            (50, eq, False, 'outside 0 <= best < run <= E'), (51, eq, False, 'outside 0 <= best < run <= E')):
    ls = list(L0)
    ls[i] = line.replace('best_epoch_val_epochs=5:0.300000:8', f'best_epoch_val_epochs={b_}:0.300000:50')
    with_lines(ls)
    if okk:
        try:
            ok(J.load_new(SHA, artifacts=False) is not None, f't4 best {b_} / run 50 loads')
        except J.Stop as e:
            ok(False, f't4 best {b_} / run 50 should load: {e}')
    else:
        stops(lambda: J.load_new(SHA, artifacts=False), f't4 best {b_} / run 50 stops', want)
for k_, v0, v1 in (('mse', '0.300000', '0.300001'), ('total_fft_uJ', '2.000000', '2.000001'), ('syops_firing_rate', '0.400000', '0.400001')):
    ls = list(L0)
    ls[i] = eq.replace('best_epoch_val_epochs=5:0.300000:8', 'best_epoch_val_epochs=49:0.300000:50').replace(f' last_{k_}={v0} ', f' last_{k_}={v1} ')
    assert ls[i] != eq
    with_lines(ls)
    stops(lambda: J.load_new(SHA, artifacts=False), f't4 best = last epoch but last_{k_} differs', 'last != best')
with_lines(L0)
# artifact files of row 0 (F8 ETTh2 H96 seed 42)
dd = L0[0].split(' dir=')[1]


def edit(path, a, b, msg, want):
    s0 = open(path).read()
    assert s0.count(a) >= 1, (path, a)
    open(path, 'w').write(s0.replace(a, b, 1))
    stops(lambda: J.load_new(SHA), msg, want)
    open(path, 'w').write(s0)


la = os.path.join(dd, 'logargs.txt')
edit(la, la_line('val_per_epoch', '1'), la_line('val_per_epoch', '4'), 't4 logargs vpe', 'val_per_epoch')
edit(la, la_line('neuron_all', 'lif'), la_line('neuron_all', 'plf'), 't4 logargs neuron_all', 'neuron_all')
edit(la, la_line('step_loss', '0'), la_line('step_loss', '1'), 't4 logargs step_loss on a non-sync run', 'step_loss')
edit(la, la_line('lr', '0.0005'), la_line('lr', '0.001'), 't4 logargs lr', 'lr=')
dM = L0[next(k for k, x in enumerate(L0) if ' ds=ETTm2 ' in x)].split(' dir=')[1]
edit(os.path.join(dM, 'logargs.txt'), la_line('num_heads', '16'), la_line('num_heads', '8'), 't4 ETTm2 logargs with 8 heads', 'num_heads')
edit(la, la_line('num_heads', '8'), la_line('num_heads', '16'), 't4 ETTh2 logargs with 16 heads', 'num_heads')
edit(la, la_line('neo_readout', 'memd'), '', 't4 logargs key missing', 'neo_readout=None')
s0 = open(la).read()
open(la, 'a').write(la_line('seed', '42') + '\n')
stops(lambda: J.load_new(SHA), 't4 logargs key twice', 'twice')
open(la, 'w').write(s0)
os.rename(la, la + '.x')
stops(lambda: J.load_new(SHA), 't4 logargs missing', 'logargs.txt missing')
os.rename(la + '.x', la)
dD = L0[iD].split(' dir=')[1]
edit(os.path.join(dD, 'logargs.txt'), la_line('hippo_ssa', 'True'), la_line('hippo_ssa', 'False'), 't4 D logargs hippo_ssa', 'hippo_ssa')
edit(os.path.join(dD, 'logargs.txt'), la_line('neo_neuron', 'sj_lif'), la_line('neo_neuron', 'pop_lif'), 't4 D logargs neo_neuron', 'neo_neuron')
lc = os.path.join(dd, 'log', 'last', 'final+result.csv')
edit(lc, ',1871520,', ',1871521,', 't4 last csv n', 'n=1871521')
edit(lc, ',0.300000,0.350000,0.300000,', ',0.300000,0.350000,0.300001,', 't4 last csv val_loss_best', 'val_loss_best=0.300001')
edit(lc, 'last,', 'best,', 't4 last csv weights label', 'weights labels')
edit(os.path.join(dd, 'log', 'final+result.csv'), 'weights,mse,mae,', 'weights,mse,mse,', 't4 csv repeated column', 'repeated column')
edit(os.path.join(dd, 'log', 'final+result.csv'), 'weights,mse,', 'weights,mse,extra,', 't4 csv header / row length', 'header / row length')
edit(os.path.join(dd, 'log', 'last', 'full_precision.json'), '"mse": 0.3', '"mse": 0.31', 't4 full_precision.json value', 'full_precision.json')
edit(os.path.join(dd, 'log', 'full_precision.json'), '"n": 1871520', '"n": 1871521', 't4 full_precision.json n', 'n / weights')
edit(os.path.join(dd, 'log', 'best_epoch.txt'), '5 0.300000 8', '4 0.300000 8', 't4 best_epoch.txt', 'best_epoch.txt')
os.remove(os.path.join(dd, 'log', 'last', 'full_precision.json'))
stops(lambda: J.load_new(SHA), 't4 full_precision.json missing', 'full_precision.json')
ok(J.load_new(SHA, artifacts=False) is not None, 't4 --no-artifacts skips the file checks')
make_row(root, 'F8', 'ETTh2', '96', '42', 0.30, 0.35, 10.0)
# params: every seed of one family with the same wrong count (a within-family check alone would pass)
ls = [x.replace(' params_M=0.171072 ', ' params_M=0.171073 ').replace(' params=171072 ', ' params=171073 ')
      if ' ds=ETTh2 pl=96 ' in x and ' cond=rd_pop_lif_memd ' in x else x for x in L0]
with_lines(ls)
stops(lambda: J.load_new(SHA, artifacts=False), 't4 params of a whole family off', 'registered 171072')
with_lines(L0)
# a symlinked run folder pointing outside the suite
link = os.path.join(root, 'log', 'flif-v1-ett-qa20orig', 'ETTh2', 'p96', 'outside_link')
outside = tempfile.mkdtemp(prefix='t20out_')
os.symlink(outside, link)
mut(0, ' dir=' + dd, ' dir=' + os.path.join(link, '+rd_pop_lif_memd_hwd10_pat2+seed42+epoch+100+'))
stops(lambda: J.load_new(SHA, artifacts=False), 't4 symlinked folder outside the suite', 'run folder')
with_lines(L0)
os.remove(link)
shutil.rmtree(outside)

# ------------------------------------------------------------------ t5: gates
ok(len(J.gate_check(SHA)) == 2, 't5 gates pass on stored copies')
write_gates(root, {'F8y': {'mse': '9.999999'}})
stops(lambda: J.gate_check(SHA), 't5 gate mse differs', "['mse']")
write_gates(root, {'D8y': {'vpe': '1'}})
stops(lambda: J.gate_check(SHA), 't5 gate vpe differs', 'vpe')
write_gates(root)
g = os.path.join(root, 'results', 'flif-v1-ett-qa20-repro', 'raw.txt')
gl = open(g).read().splitlines()
open(g, 'w').write(gl[0].replace(f'sha={SHA}', 'sha=0000000') + '\n' + gl[1] + '\n')
stops(lambda: J.gate_check(SHA), 't5 gate sha', 'sha')
open(g, 'w').write(gl[0] + '\n')
stops(lambda: J.gate_check(SHA), 't5 gate missing', 'gates')
open(g, 'w').write(gl[0] + '\n' + gl[0] + '\n')
stops(lambda: J.gate_check(SHA), 't5 gate twice', 'twice')
open(g, 'w').write(gl[0] + ' patience=2\n' + gl[1] + '\n')
stops(lambda: J.gate_check(SHA), 't5 gate with an extra field', 'field set')
open(g, 'w').write(L0[0] + '\n' + gl[0] + '\n' + gl[1] + '\n')
stops(lambda: J.gate_check(SHA), 't5 a non-gate row in the gate file', 'not a gate')
write_gates(root)
st = os.path.join(root, 'results', 'flif-v1-ett-qa18sync', 'raw.txt')
s = open(st).read()
gate_line = next(x for x in s.splitlines() if ' ds=ETTh2 pl=96 cond=rd_pop_lif_memd seed=42 ' in x)
open(st, 'w').write(s.replace(gate_line, gate_line.replace(' time_s=', ' time_s=1')))
stops(lambda: J.gate_check(SHA), 't5 stored gate row tampered (even a free field)', 'content hash')
open(st, 'w').write(s)
shutil.rmtree(root)

# ------------------------------------------------------------------ t6: action labels (priority)
for v, b, want in (('withheld (rounding; nominal better)', 'pass', 'S1 withheld'), ('better', 'withheld (rounding; nominal pass)', 'S1 withheld'),
                   ('worse', 'below', 'S1 worse'), ('better', 'pass', 'S1 better and bar pass'), ('better', 'energy over', 'S1 accuracy margins met'),
                   ('no clear difference', 'energy over', 'S1 accuracy margins met'),
                   ('no clear difference', 'below', 'S1 adoption margins not met'), ('better', 'below', 'S1 adoption margins not met'),
                   ('no clear difference', 'pass', 'S1 no basis'),
                   ('withheld: recipe failure (x)', 'withheld: recipe failure', 'S1 withheld')):
    ok(J.action_label({'verdict': v, 'bar': b}).startswith(want), f't6 action {v} / {b}')

# ------------------------------------------------------------------ t7: lr drop, missing stdout, a tie, a collapsed run
root = world(base)
make_row(root, 'F8', 'ETTh2', '96', '7', 0.30, 0.35, 10.0, _lrdrop=6)   # rewrites the files of this run: the rate falls from epoch 6
make_row(root, 'D8', 'ETTh2', '720', '42', 0.30, 0.35, 10.0, _tie=True)
got, meta = J.load_new(SHA)
lr = J.lr_report(got, meta)
ok(lr['F8 ETTh2 H96']['runs_with_lr_drop'] == 1 and lr['F8 ETTh2 H96']['first_drop_epoch'] == [6]
   and lr['F8 ETTh2 H96']['epochs_after_first_drop'] == [1] and lr['F8 ETTm2 H96']['runs_with_lr_drop'] == 0, f't7 planted drop {lr["F8 ETTh2 H96"]}')
t = J.tie_report(got, meta)
ok(t == {'runs': 80, 'runs_with_a_6_decimal_tie_after_best': 1, 'where': ['D8 ETTh2 720 42 epochs [6]']}, f't7 tie {t}')
sf = glob.glob(os.path.join(root, 'log', 'flif-v1-ett-qa20orig', 'ett_ETTm2_p720_spkall_lif_hwd10_sync_pat2_seed1024_*.stdout'))
ok(len(sf) == 1, 't7 one stdout file per run')
keep = open(sf[0]).read()
open(sf[0], 'w').write('\n'.join(keep.splitlines()[:-1]) + '\n')
lr = J.lr_report(got, meta)
ok(list(lr) == ['not computed'] and 'epoch lines 7 != epochs run 8' in lr['not computed'], f't7 truncated stdout {lr}')
os.remove(sf[0])
lr = J.lr_report(got, meta)
ok(list(lr) == ['not computed'] and 'D8y ETTm2 720 1024: 0 stdout files' in lr['not computed'], f't7 missing stdout {lr}')
r = J.readings(got, meta)
ok(list(r['report']['lr_drop']) == ['not computed'] and r['registered']['S1']['verdict'] == 'no clear difference', 't7 lr report failure is report only')
shutil.rmtree(root)


def spec8(name, ds, pl, s):                       # one F8y run collapsed at the recent-mean forecast (ETTh2 H96: 0.352984 / 0.387216)
    if name == 'F8y' and ds == 'ETTh2' and pl == '96' and s == '7':
        return 0.30, 0.35, 10.0, (0.352984, 0.387216, 10.0)
    return 0.30, 0.35, 10.0, None


root = world(spec8)
r = run_judge()
ok(r['registered']['S1']['verdict'].startswith('withheld: recipe failure') and r['action_S1'].startswith('S1 withheld')
   and r['registered']['S2']['verdict'] == 'no clear difference' and r['predictions']['P1'] is None, f't7 collapsed run {r["registered"]["S1"]["verdict"]}')
ok(r['report']['S5']['verdict'].startswith('withheld: recipe failure') and r['report']['S1_3seed_qa18rule']['verdict'].startswith('withheld')
   and not r['report']['S1_newseeds_123_1024']['verdict'].startswith('withheld'), 't7 collapse withholds only the views that contain the run')
ok(r['report']['S1_bestweights']['verdict'] == 'no clear difference', 't7 the best weights of that run are not collapsed')
shutil.rmtree(root)
# collapse within the rounding half unit: 0.353337 is 0.1 % + 0.3e-6 above 0.352984 -> 'possibly collapsed (rounding)'
ok(J.degenerate({'ds': 'ETTh2', 'pl': '96', 'last_mse': '0.352984', 'last_mae': '0.387216'}) == 'collapsed', 't7 degenerate exact')
ok(J.degenerate({'ds': 'ETTh2', 'pl': '96', 'last_mse': '0.353337', 'last_mae': '0.387216'}) == 'possibly collapsed (rounding)',
   't7 degenerate at the rounding edge')
ok(J.degenerate({'ds': 'ETTh2', 'pl': '96', 'last_mse': '0.354000', 'last_mae': '0.387216'}) is None, 't7 not degenerate')

# the real committed stored rows are untouched by the tests
J.ROOTS['ett'] = REAL
ok(len(J.stored_rows()) == 2, 'stored rows of the repository still match the content hashes')

print(f'{N_OK} PASS, {N_FAIL} FAIL')
sys.exit(1 if N_FAIL else 0)
