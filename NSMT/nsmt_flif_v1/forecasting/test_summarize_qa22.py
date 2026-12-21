"""MODI 2026-12-21 (qa22 / E24): tests of summarize_qa22.py with planted rows (no training). Every registered rule, the rounding
withholding, the screen combinations and every fail-closed case. usage (forecasting/): python test_summarize_qa22.py"""
import hashlib
import os
import shutil
import sys
import tempfile
from decimal import Decimal as D
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_qa22 as J

FAIL, N = [], [0]


def ok(name, cond, msg=''):
    N[0] += 1
    if not cond:
        FAIL.append(name)
        print(f'FAIL {name} {msg}')


def raises(name, fn, frag=''):
    try:
        fn()
    except J.Fail as e:
        ok(name, frag in str(e), f'message {e}')
        return
    ok(name, False, 'no Fail raised')


# ---- the rules on numbers --------------------------------------------------------------------------------------------------------
def mit(vs, fs):
    return J.mit_verdict([(D(v), D(f)) for v, f in zip(vs, fs)])


v = mit(['0.920000', '0.920000', '0.910000'], ['0.910000', '0.910000', '0.915000'])     # +1, +1, -0.5 -> mean +0.5, 2 up
ok('mit better at mean exactly +0.5 with 2 / 3 up', v['label'] == 'better' and v['bar'] and v['mean'] == D('0.5'))
ok('mit +0.5 exactly is withheld (the box reaches below 0.5)', v['label_withheld'] and not v['bar_withheld'])
v = mit(['0.920000', '0.920000', '0.909000'], ['0.910000', '0.910000', '0.915000'])     # +1, +1, -0.6 -> +0.4667
ok('mit +0.467 with 2 up: no clear difference, bar met', v['label'] == 'no clear difference' and v['bar'] and not v['label_withheld'])
v = mit(['0.912000', '0.900000', '0.900000'], ['0.900000', '0.901000', '0.901000'])     # +1.2, -0.1, -0.1 -> +0.333, 1 up
ok('mit mean +0.333 with only 1 / 3 up: no bar', v['label'] == 'no clear difference' and not v['bar'])
v = mit(['0.900000', '0.900000', '0.900000'], ['0.910000', '0.910000', '0.890000'])     # -1, -1, +1 -> -0.333
ok('mit -0.333: no clear difference, no bar', v['label'] == 'no clear difference' and not v['bar'])
v = mit(['0.900000', '0.900000', '0.920000'], ['0.910000', '0.910000', '0.915000'])     # -1, -1, +0.5 -> -0.5
ok('mit worse at -0.5 with 2 down (withheld at the boundary)', v['label'] == 'worse' and v['label_withheld'])
v = mit(['0.900000', '0.900000', '0.900000'], ['0.920000', '0.920000', '0.920000'])
ok('mit -2 all seeds: worse, not withheld', v['label'] == 'worse' and not v['label_withheld'] and not v['bar'])
v = mit(['0.901000', '0.901000', '0.900000'], ['0.900000', '0.900000', '0.900000'])     # +0.1, +0.1, 0 -> +0.0667
ok('mit +0.067: no bar', not v['bar'])
v = mit(['0.901500', '0.901500', '0.900000'], ['0.900000', '0.900000', '0.900000'])     # +0.15, +0.15, 0 -> +0.1 exactly
ok('mit bar at exactly +0.1 with 2 up: met but withheld', v['bar'] and v['bar_withheld'])
v = mit(['0.901000', '0.900000', '0.900000'], ['0.900000', '0.900000', '0.900000'])     # tie seeds: d = 0 counts as not up
ok('mit ties are not "up": 1 / 3 up -> no bar', not v['bar'])


def ett(vs, fs):
    return J.ett_verdict([(D(v), D(f)) for v, f in zip(vs, fs)])


f12 = ['0.500000'] * 12
v = ett(['0.490000'] * 8 + ['0.502000'] * 4, f12)       # -2 % x 8, +0.4 % x 4 -> R = -1.2 %
ok('ett better: R -1.2 % with 8 / 12 lower', v['label'] == 'better' and v['bar'] and not v['label_withheld'])
v = ett(['0.490000'] * 7 + ['0.501000'] * 5, f12)       # 7 lower, R = (-0.14 + 0.01) / 12 = -1.083 %
ok('ett R -1.08 % with only 7 lower: no clear difference, bar met', v['label'] == 'no clear difference' and v['bar'])
v = ett(['0.495000'] * 6 + ['0.500000'] * 6, f12)       # 6 lower (ties not lower), R = -0.5 %
ok('ett 6 lower: no bar', not v['bar'])
v = ett(['0.4975'] * 12, f12)                           # R = -0.5 % exactly, 12 lower
ok('ett bar at R exactly -0.5 %: met, withheld', v['bar'] and v['bar_withheld'])
v = ett(['0.510000'] * 9 + ['0.499000'] * 3, f12)
ok('ett worse: R +1.45 % with 9 higher', v['label'] == 'worse' and not v['bar'])
v = ett(['0.495000'] * 12, f12)                          # R = -1.0 % exactly with 12 lower
ok('ett better at R exactly -1 % is withheld', v['label'] == 'better' and v['label_withheld'])
e = J.energy([(D('1.500000'), D('1.000000'))] * 3)
ok('energy 1.5 exactly: the box straddles 1.5', e[0] == D('1.5') and e[1] < D('1.5') < e[2])


def V(label='no clear difference', bar=False, lw=False, bw=False):
    return dict(label=label, bar=bar, label_withheld=lw, bar_withheld=bw)


E1 = (D('1.0'), D('0.999'), D('1.001'))
base = lambda **k: {'mit pe0': V(), 'mit pe1': V(), 'ett': V(), 'E mit pe0': E1, 'E mit pe1': E1, 'E ett': E1, **k}
ok('screen: no bar -> stop', J.screen(base())[0] == 'stop')
ok('screen: MIT-BIH bias-on bar -> pass', J.screen(base(**{'mit pe1': V(bar=True)}))[0] == 'pass')
ok('screen: ETT bar -> pass', J.screen(base(ett=V(label='better', bar=True)))[0] == 'pass')
ok('screen: a bar but a worse label elsewhere -> stop', J.screen(base(ett=V(bar=True), **{'mit pe0': V(label='worse')}))[0] == 'stop')
ok('screen: a withheld label -> withheld', J.screen(base(**{'mit pe0': V(lw=True), 'mit pe1': V(bar=True)}))[0] == 'withheld')
ok('screen: bar only with energy above 1.5 -> stop', J.screen(base(ett=V(bar=True), **{'E ett': (D('1.6'), D('1.59'), D('1.61'))}))[0] == 'stop')
ok('screen: bar with the energy box across 1.5 -> withheld', J.screen(base(ett=V(bar=True), **{'E ett': (D('1.5'), D('1.49'), D('1.51'))}))[0] == 'withheld')
ok('screen: bar withheld only -> withheld', J.screen(base(ett=V(bw=True)))[0] == 'withheld')
ok('screen: one bar met, another withheld -> pass', J.screen(base(ett=V(bar=True), **{'mit pe0': V(bw=True)}))[0] == 'pass')

# ---- queue table ------------------------------------------------------------------------------------------------------------------
t = J.queue_table()
ok('queue table: 2 gates + 41 = 43 distinct keys', len(t) == 43 and len(set(t)) == 43)
ok('queue table: 24 ETT MQ rows, 18 MIT-BIH rows (F bias-off 42 = the gate)',
   sum(k[0] == J.SE for k in t) == 24 and sum(k[0] in (J.SV, J.SVB, J.GM) for k in t) == 18)
ok('line_key reads a MIT-BIH bias-on line', J.line_key('COND=rd_pop_lif_memd_mtqs PE=1 VAL=1 SUITE=flif-v1-mitbih-qa22vb bash '
                                                       'nsmt_flif_v1/classification/scripts/run_mitbih4.sh 7') == (J.SVB, J.MQ[1], 'pe1', '7'))
ok('line_key reads an ETT line', J.line_key('COND=rd_pop_lif_memd_mtqm HWD=10 DROP=0.1 PATIENCE=3 VPE=1 SUITE=flif-v1-ett-qa22 bash '
                                            'nsmt_flif_v1/forecasting/scripts/run_ett_dual.sh ETTm1 720 42') == (J.SE, J.MQ[0], 'ETTm1:720', '42'))


# ---- the real row format (1-epoch smoke rows of 12-21, dir removed): the fixed fields and numbers parse as registered
REAL_MIT = 'RESULT exp=nsmt_flif_v1_cls cond=rd_pop_lif_memd_mtqs dataset=MITBIH seed=42 lr=0.01 val=1 val_f1=0.563045 val_tot_acc=0.909809 overall_acc=0.909299 average_acc=0.502199 f1=0.549030 precision=0.631166 sensitivity=0.502199 f1_0=0.949723 f1_1=0.000000 f1_2=0.794341 f1_3=0.317673 f1_4=0.683414 acc0=0.993634 acc1=0.000000 acc2=0.698296 acc3=0.294606 acc4=0.524461 neuron_lif_uJ=1.533515 neuron_model_fft_uJ=2.324248 neuron_model_direct_uJ=2.324248 total_fft_uJ=9.159986 total_direct_uJ=9.159986 rho_neo=0.050196 rho_hippo=0.072585 n_test=32833 syn_energy_uJ=6.84 firing_rate=0.4872 epochs=1 epochs_run=1 lr_final=0 params=1083432 time_s=306 pe=1 wdx=1 sha=4f5a644cb alpha=0.5 aux=0'
REAL_ETT = 'RESULT exp=nsmt_flif_v1_ett_dual ds=ETTh1 pl=96 cond=rd_pop_lif_memd_mtqm seed=42 mse=0.396377 mae=0.403353 val_loss_best=0.568706 n=1871520 total_op_M=4.9674 AC_op_M=0.4133 MAC_op_M=1.0322 params_M=0.082688 syops_firing_rate=0.481350 syn_energy_uJ=5.120094 neuron_lif_uJ=1.917030 neuron_model_fft_uJ=2.923417 neuron_model_direct_uJ=2.923417 total_fft_uJ=8.043510 total_direct_uJ=8.043510 rho_neo=0.014379 rho_hippo=0.053588 n_spiking_layers=10 kappa=5.111111 last_mse=0.396377 last_mae=0.403353 last_syn_energy_uJ=5.120094 last_total_fft_uJ=8.043510 last_total_direct_uJ=8.043510 last_syops_firing_rate=0.481350 best_epoch_val_epochs=0:0.568706:1 params=82688 time_s=504 seq_len=96 drop=0.1 wdx=1 vpe=1 hwd=10 patience=3 pe=0 sha=4f5a644cb'
try:
    J.check_row(J.parse_line(REAL_MIT.replace(' epochs=1 epochs_run=1 ', ' epochs=30 epochs_run=30 '), 'real MIT'), 'mit', J.MQ[1], 'pe1', '42',
                sha='4f5a644cb', where='real MIT')
    ok('real MIT-BIH smoke row (MQ-s, bias on; epochs set to 30) passes check_row', True)
except J.Fail as x:
    ok('real MIT-BIH smoke row (MQ-s, bias on; epochs set to 30) passes check_row', False, str(x))
try:
    J.check_row(J.parse_line(REAL_ETT.replace('=0:0.568706:1 ', '=0:0.568706:4 '), 'real ETT'), 'ett', J.MQ[0], 'ETTh1:96', '42',
                sha='4f5a644cb', where='real ETT')
    ok('real ETT smoke row (MQ-m ETTh1 H96, rule (b)) passes check_row', True)
except J.Fail as x:
    ok('real ETT smoke row (MQ-m ETTh1 H96, rule (b)) passes check_row', False, str(x))
raises('real ETT row with the Spikformer(DE) runner exp fails', lambda: J.check_row(J.parse_line(REAL_ETT.replace('exp=nsmt_flif_v1_ett_dual', 'exp=nsmt_flif_v1_gen_ett'), 'x'),
       'ett', J.MQ[0], 'ETTh1:96', '42'), 'exp=')
raises('real ETT 1-epoch row fails (epochs != min(best + 4, 50))', lambda: J.check_row(J.parse_line(REAL_ETT, 'x'), 'ett', J.MQ[0], 'ETTh1:96', '42'),
       'min(best + 4')
raises('real MIT-BIH 1-epoch row fails (epochs 30)', lambda: J.check_row(J.parse_line(REAL_MIT, 'x'), 'mit', J.MQ[1], 'pe1', '42'), 'epochs=')


# ---- planted files, end to end ----------------------------------------------------------------------------------------------------
def mit_line(cond, seed, pe, vf, sha, d, e='10.000000', extra=''):
    return (f'RESULT exp=nsmt_flif_v1_cls cond={cond} dataset=MITBIH seed={seed} lr=0.01 val=1 val_f1={vf} val_tot_acc=0.980000 '
            f'overall_acc=0.5 f1=0.1 total_fft_uJ={e} rho_neo=0.075 rho_hippo=0.10 syn_energy_uJ=7.86 firing_rate=0.4990 epochs=30 '
            f'epochs_run=30 lr_final=0 params=1083264 time_s=485 pe={pe} wdx=1{extra} sha={sha} alpha=0.5 aux=0 dir={d}')


def ett_line(ds, pl, cond, seed, vl, sha, d, e='20.000000', pat='3'):
    return (f'RESULT exp=nsmt_flif_v1_ett_dual ds={ds} pl={pl} cond={cond} seed={seed} mse=0.4 mae=0.4 val_loss_best={vl} n=1 '
            f'syops_firing_rate=0.43 syn_energy_uJ=16.0 total_fft_uJ={e} rho_neo=0.07 rho_hippo=0.08 best_epoch_val_epochs=0:{vl}:4 '
            f'params=1000 time_s=900 seq_len=96 drop=0.1 wdx=1 vpe=1 hwd=10 patience={pat} pe=0 sha={sha} dir={d}')


def la_text(items):
    return ''.join(k + '-' * max(2, 100 - len(k) - len(v)) + v + '\n' for k, v in items)


def wfile(p, text):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, 'w').write(text)


class Tree:
    def __init__(self, mq_mit=None, mq_ett=None, la_mut=None):
        self.tmp = tempfile.mkdtemp(prefix='tq22_')
        self.root = os.path.join(self.tmp, 'nsmt_flif_v1')
        self.sha = 'abc1234'
        self.mq_mit = mq_mit or (lambda c, pe, s: '0.910000')
        self.mq_ett = mq_ett or (lambda c, cell, s: '0.500000')
        self.la_mut = la_mut                     # (kind, cond, setting, seed, items) -> items: plant a logargs change
        self.data = os.path.join(self.tmp, 'data', 'ETT-small')
        os.makedirs(self.data)
        os.symlink(os.path.join(self.tmp, 'data'), os.path.join(self.tmp, 'data_link'))   # the new runs see it through a link
        self.mdata = os.path.join(self.tmp, 'mitdata')
        self.q21 = os.path.join(self.tmp, 'q21', 'nsmt_flif_v1', 'forecasting')
        for fn in J.DATA_SHA:                    # the run worktree's ETT data (hash pinned per tree below)
            wfile(os.path.join(self.root, 'forecasting', 'dataset', 'ETT-small', fn), fn + '\n')
        for fn in J.MIT_DATA_SHA:
            wfile(os.path.join(self.mdata, fn), fn + '\n')

    def la_items(self, kind, d, c, st, s, twin=False):
        if kind == 'mit':
            it = [('date', '261221'), ('save_result_path', d), ('save_log_path', d + '/log'), ('seed', s), ('epoch', '30'), ('lr', '0.01'),
                  ('embed_dim', '384'), ('num_heads', '8'), ('patch_size', '32'), ('ssa_pe', st[-1]), ('neo_qpos', '0'),
                  ('neo_mtq', J.MTQ[c]), ('mitbih_val', 'True'), ('root_path', self.mdata), ('data_path', 'ECG'),
                  ('save_model_state_path', d + '/model_state')]
        else:
            rp = self.data if twin else os.path.join(self.tmp, 'data_link', 'ETT-small')
            it = [('date', '261221'), ('save_result_path', d), ('save_log_path', d + '/log'), ('seed', s), ('epoch', '50'),
                  ('lr', '0.0005'), ('val_per_epoch', '1'), ('neo_qpos', '0')] + ([] if twin else [('neo_mtq', J.MTQ[c])]) + \
                 [('root_path', rp), ('pred_len', st.split(':')[1]), ('patience', '3'), ('save_model_state_path', d + '/model_state')]
        if self.la_mut:
            it = self.la_mut(kind + ('twin' if twin else ''), c, st, s, it)
        return it

    def run(self, suite, name, c, st, s, mk, base=None, twin=False):
        """a run folder with logargs.txt and the run files consistent with its RESULT line mk(d)"""
        d = os.path.join(base or os.path.join(self.root, J.TASK[suite], 'log', suite), name)
        os.makedirs(os.path.join(d, 'log'), exist_ok=True)
        kind = 'mit' if J.TASK[suite] == 'classification' else 'ett'
        wfile(os.path.join(d, 'logargs.txt'), la_text(self.la_items(kind, d, c, st, s, twin)))
        ln = mk(d)
        r = J.parse_line(ln, 'tree')
        if kind == 'mit':
            wfile(os.path.join(d, 'log', 'best_log_0.csv'), 'epoch,train_loss,val_tot_acc,val_f1\n' +
                  ''.join(f"{i},0.1,{r['val_tot_acc']},{r['val_f1']}\n" for i in range(30)))
            wfile(os.path.join(d, 'log', 'final+result.csv'), 'shuffle_replay, f1, total_fft_uJ, n_test\n' +
                  f"False, 0.1, {r['total_fft_uJ']}, 100\n")
        else:
            wfile(os.path.join(d, 'log', 'best_epoch.txt'), ' '.join(r['best_epoch_val_epochs'].split(':')) + '\n')
            wfile(os.path.join(d, 'log', 'final+result.csv'), 'weights,mse,val_loss_best,total_fft_uJ\n' +
                  f"best,0.4,{r['val_loss_best']},{r['total_fft_uJ']}\n")
        return ln

    def build(self, mutate=None):
        L = {}
        ref = mit_line(J.B, '42', '0', '0.912215', '6de61f99b', '/old/dir')
        pref = os.path.join(self.root, J.MIT_REF[0])
        wfile(pref, mit_line('spkall_lif', '42', '0', '0.9', '6de61f99b', '/x') + '\n' + ref + '\n')
        q21 = os.path.join(self.q21, 'results', 'flif-v1-ett-qa21orig', 'raw.txt')
        q21log = os.path.join(self.q21, 'log', 'flif-v1-ett-qa21orig')
        rows = {}
        lines = [ett_line('ETTm1', '336', 'spkall_lif', '42', '0.6', 'd717b462c', '/y')]
        for ds, pl in J.CELLS:
            for s in J.SEEDS:
                ln = self.run(J.SE, f'{ds}{pl}{s}', J.B, f'{ds}:{pl}', s, lambda d: ett_line(ds, pl, J.B, s, '0.500000', 'd717b462c', d),
                              base=q21log, twin=True)
                rows[(f'{ds}:{pl}', s)] = hashlib.sha256(ln.encode()).hexdigest()
                lines.append(ln)
        wfile(q21, '\n'.join(lines) + '\n')
        L[J.GM] = [self.run(J.GM, 'g1', J.B, 'pe0', '42', lambda d: mit_line(J.B, '42', '0', '0.912215', self.sha, d))]
        L[J.GE] = [self.run(J.GE, 'g2', J.B, 'ETTh1:96', '42', lambda d: ett_line('ETTh1', '96', J.B, '42', '0.500000', self.sha, d))]
        L[J.SV], L[J.SVB], L[J.SE] = [], [], []
        for (su, c, st, s) in J.queue_table():
            if su in (J.SV, J.SVB):
                pe = st[-1]
                vf = '0.912215' if c == J.B else self.mq_mit(c, st, s)
                L[su].append(self.run(su, f'{c}{st}{s}', c, st, s, lambda d: mit_line(c, s, pe, vf, self.sha, d)))
            elif su == J.SE:
                ds, pl = st.split(':')
                L[su].append(self.run(su, f'{c}{ds}{pl}{s}', c, st, s, lambda d: ett_line(ds, pl, c, s, self.mq_ett(c, st, s), self.sha, d)))
        if mutate:
            mutate(L, self)
        for su, ls in L.items():
            wfile(os.path.join(self.root, J.TASK[su], 'results', su, 'raw.txt'), '\n'.join(ls) + ('\n' if ls else ''))
        J.MIT_REF = (J.MIT_REF[0], J.sha256(pref))
        J.QA21_ETT, J.QA21_ROWS = q21, rows
        J.DATA_SHA = {fn: J.sha256(os.path.join(self.root, 'forecasting', 'dataset', 'ETT-small', fn)) for fn in SAVE[3]}
        J.MIT_DATA_SHA = {fn: J.sha256(os.path.join(self.mdata, fn)) for fn in SAVE[4]}
        return self

    def done(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


SAVE = (J.MIT_REF, J.QA21_ETT, dict(J.QA21_ROWS), dict(J.DATA_SHA), dict(J.MIT_DATA_SHA))


def restore():
    J.MIT_REF, J.QA21_ETT, J.QA21_ROWS, J.DATA_SHA, J.MIT_DATA_SHA = SAVE[0], SAVE[1], dict(SAVE[2]), dict(SAVE[3]), dict(SAVE[4])


# all equal -> no clear difference everywhere, no bar -> stop
T = Tree().build()
r = J.judge(T.root, T.sha)
out = r[0]
ok('e2e equal values: both variants stop (no bar)', all(v['screen'][0] == 'stop' for v in out['variants'].values()))
ok('e2e gates compared', len(out['gates']) == 2 and all(n > 20 for n in out['gates'].values()), str(out['gates']))
ok('e2e logargs checked for every new run (43); ETT root_path through a link = the same real folder', out['logargs_checked'] == 43,
   str(out['logargs_checked']))
ok('e2e run files checked for 43 new + 12 stored qa21 rows', out['files_checked'] == 55, str(out['files_checked']))
od = os.path.join(T.tmp, 'out')
J.write(r[0], r[1], r[3], r[4], od, T.sha)
md = open(os.path.join(od, 'summary.md')).read()
ok('e2e summary written without test columns', 'MQ-m' in md and ' f1=' not in md and 'mse=' not in md and '| mse' not in md
   and 'screen bar' in md and 'per dataset / horizon' in md)
import json as _json
dj = _json.load(open(os.path.join(od, 'decision.json')))
ok('e2e decision.json: exact rationals and per-setting bar / energy status', dj['variants']['MQ-m']['ett']['R']['exact'] == '0'
   and dj['variants']['MQ-s']['screen']['settings']['ett'] == {'bar': 'not', 'energy': 'ok'}, str(dj['variants']['MQ-s']['screen']))
T.done(); restore()

# MQ-m higher on MIT-BIH bias on (+0.8 %p all seeds) -> pass; MQ-s worse on ETT -> stop
T = Tree(mq_mit=lambda c, pe, s: '0.920215' if (c == J.MQ[0] and pe == 'pe1') else '0.912215',
         mq_ett=lambda c, cell, s: '0.510000' if c == J.MQ[1] else '0.500000').build()
out = J.judge(T.root, T.sha)[0]
vm, vs = out['variants'][J.MQ[0]], out['variants'][J.MQ[1]]
ok('e2e MQ-m bias-on +0.8: better, screen pass', vm['mit pe1']['label'] == 'better' and vm['screen'][0] == 'pass', str(vm['screen'][:2]))
ok('e2e MQ-s ETT +2 %: worse, screen stop', vs['ett']['label'] == 'worse' and vs['screen'][0] == 'stop', str(vs['screen'][:2]))
T.done(); restore()


# fail-closed cases
def case(name, mutate, frag, stage='judge'):
    T = Tree().build(mutate)
    fn = {'judge': lambda: J.judge(T.root, T.sha), 'pre': lambda: J.stored(T.root)}[stage]
    raises(name, fn, frag)
    T.done(); restore()


def sub(su, i, a, b):
    """mutation: replace a by b in row i of suite su"""
    def f(L, t):
        assert a in L[su][i], (a, L[su][i][:80])
        L[su][i] = L[su][i].replace(a, b)
    return f


case('duplicate row', lambda L, t: L[J.SV].append(L[J.SV][0]), 'duplicate')
case('missing row', lambda L, t: L[J.SE].pop(), 'missing rows')
case('extra unregistered row', lambda L, t: L[J.SV].append(t.run(J.SV, 'zz', J.B, 'pe0', '99', lambda d: mit_line(J.B, '99', '0', '0.900000', t.sha, d))),
     'unregistered')
case('SKIP line', lambda L, t: L[J.SE].append('SKIP(rc=1, no result) ds=ETTh1'), 'SKIP')
case('wrong sha', lambda L, t: L.__setitem__(J.SVB, [x.replace(f'sha={t.sha}', 'sha=fff0000') for x in L[J.SVB]]), 'sha=')
case('wrong patience', sub(J.SE, 0, 'patience=3', 'patience=2'), 'patience')
case('nan val_f1', sub(J.SV, 0, 'val_f1=0.912215', 'val_f1=nan'), 'finite')
case('val_f1 zero', sub(J.SV, 0, 'val_f1=0.912215', 'val_f1=0.000000'), 'outside')
case('val_f1 with 7 decimals', sub(J.SV, 0, 'val_f1=0.912215', 'val_f1=0.9122150'), '6 decimals')
case('val_loss_best with 2 decimals', sub(J.SE, 0, 'val_loss_best=0.500000', 'val_loss_best=0.50'), '6 decimals')
case('total_fft_uJ 0.000000', sub(J.SE, 1, 'total_fft_uJ=20.000000', 'total_fft_uJ=0.000000'), 'not > 0')
case('val=0 row', sub(J.SV, 0, ' val=1 ', ' val=0 '), 'val=')
case('bias-on row in the bias-off suite', sub(J.SV, 0, ' pe=0 ', ' pe=1 '), 'unregistered')
case('ETT row with an extra field (patch=16)', sub(J.SE, 2, ' n=1 ', ' n=1 patch=16 '), 'field list')
case('MIT-BIH row with an extra field (emb=64)', sub(J.SVB, 1, ' wdx=1 ', ' wdx=1 emb=64 '), 'field list')
case('ETT best:val:epochs empty', sub(J.SE, 3, 'best_epoch_val_epochs=0:0.500000:4', 'best_epoch_val_epochs='), 'best_epoch_val_epochs')
case('ETT epochs run != best + 4', sub(J.SE, 3, 'best_epoch_val_epochs=0:0.500000:4', 'best_epoch_val_epochs=0:0.500000:5'), 'min(best + 4')
case('ETT best:val:epochs with another val', sub(J.SE, 3, 'best_epoch_val_epochs=0:0.500000:4', 'best_epoch_val_epochs=0:0.400000:4'), 'min(best + 4')


def edit_file(su, i, rel, a, b):
    def f(L, t):
        p = os.path.join(L[su][i].split('dir=')[1], rel)
        x = open(p).read(); assert a in x, (rel, a); open(p, 'w').write(x.replace(a, b))
    return f


case('MIT-BIH best_log last val_f1 differs from RESULT', edit_file(J.SV, 2, 'log/best_log_0.csv', '29,0.1,0.980000,0.910000', '29,0.1,0.980000,0.910001'),
     'best_log_0.csv')
case('MIT-BIH best_log with 29 epochs', edit_file(J.SVB, 0, 'log/best_log_0.csv', '29,0.1,0.980000,0.912215\n', ''), 'epochs are not 0..29')
case('MIT-BIH final csv energy differs', edit_file(J.SV, 3, 'log/final+result.csv', '10.000000', '10.000001'), 'final+result.csv')
case('ETT best_epoch.txt differs', edit_file(J.SE, 4, 'log/best_epoch.txt', '0 0.500000 4', '1 0.500000 5'), 'best_epoch.txt')
case('ETT final csv best val differs', edit_file(J.SE, 5, 'log/final+result.csv', 'best,0.4,0.500000', 'best,0.4,0.500001'), 'best row')


def stored_file(cell_i, rel, a, b):
    def f(L, t):
        d = J.parse_line([x for x in open(os.path.join(t.q21, 'results', 'flif-v1-ett-qa21orig', 'raw.txt')) if ' cond=rd_pop_lif_memd ' in x][cell_i].rstrip('\n'), 'q')['dir']
        p = os.path.join(d, rel); x = open(p).read(); open(p, 'w').write(x.replace(a, b))
    return f


case('stored qa21 twin best_epoch.txt differs from its row', stored_file(2, 'log/best_epoch.txt', '0 0.500000 4', '0 0.500000 3'), 'best_epoch.txt')


def symlink_dir(L, t):
    d = L[J.SE][0].split('dir=')[1]
    os.rename(d, d + '_real'); os.symlink(d + '_real', d)
case('run folder is a symlink', symlink_dir, 'real folder')


def link_parent(L, t):
    d = L[J.SV][1].split('dir=')[1]
    par = os.path.dirname(d)
    os.makedirs(par + '_x', exist_ok=True)
    os.rename(d, os.path.join(par + '_x', os.path.basename(d)))
    os.symlink(par + '_x', os.path.join(par, 'lk'))
    L[J.SV][1] = L[J.SV][1].split(' dir=')[0] + ' dir=' + os.path.join(par, 'lk', os.path.basename(d))
case('run folder reached through a linked parent', link_parent, 'no link in any component')


def link_csv(L, t):
    p = os.path.join(L[J.SVB][2].split('dir=')[1], 'log', 'final+result.csv')
    os.rename(p, p + '.real'); os.symlink(p + '.real', p)
case('final+result.csv is a link', link_csv, 'real non-empty')
case('run folder outside its suite', lambda L, t: L.__setitem__(J.SE, [L[J.SE][0].split(' dir=')[0] + ' dir=' + os.path.join(t.root, 'classification', 'log', J.SV, 'x')] + L[J.SE][1:]),
     'real folder')


def no_csv(L, t):
    os.remove(os.path.join(L[J.SV][0].split('dir=')[1], 'log', 'final+result.csv'))
case('run folder without final+result.csv', no_csv, 'final+result.csv')
case('two rows share a folder', lambda L, t: L.__setitem__(J.SV, [L[J.SV][0], L[J.SV][1].split(' dir=')[0] + ' dir=' + L[J.SV][0].split('dir=')[1]] + L[J.SV][2:]), 'shared')


def swap_dirs(L, t):
    a, b = L[J.SV][3].split(' dir='), L[J.SV][4].split(' dir=')
    L[J.SV][3], L[J.SV][4] = a[0] + ' dir=' + b[1], b[0] + ' dir=' + a[1]
case('two rows with swapped run folders (seed 7 / 2026)', swap_dirs, "seed='2026', want '7'")
case('gate G1 field differs (message without values)', sub(J.GM, 0, 'val_tot_acc=0.980000', 'val_tot_acc=0.980001'), "fields differ: ['val_tot_acc']")
case('gate G2 field set differs', sub(J.GE, 0, ' n=1 ', ' n=1 extra=1 '), 'G2')


def la_case(name, mut, frag):
    T = Tree(la_mut=mut).build()
    raises(name, lambda: J.judge(T.root, T.sha), frag)
    T.done(); restore()


def setv(key, val, kind, cond=None, st=None, seed=None):
    def f(k, c, s_, sd, it):
        if k == kind and (cond is None or c == cond) and (st is None or s_ == st) and (seed is None or sd == seed):
            return [(a, val if a == key else b) for a, b in it]
        return it
    return f


la_case('logargs: an MQ-m MIT-BIH run with another lr', setv('lr', '0.02', 'mit', J.MQ[0], 'pe1', '7'), 'differ from the twin')
la_case('logargs: an MQ-s MIT-BIH run that says neo_mtq member', setv('neo_mtq', 'member', 'mit', J.MQ[1], 'pe0', '2026'), 'neo_mtq=')
la_case('logargs: an F MIT-BIH run with the bias on in the bias-off suite', setv('ssa_pe', '1', 'mit', J.B, 'pe0', '7'), 'ssa_pe=')
la_case('logargs: G1 trained 1 epoch (anchor)', setv('epoch', '1', 'mit'), 'G1 logargs epoch')
la_case('logargs: an ETT MQ run with another epoch cap than its qa21 twin', setv('epoch', '1', 'ett', J.MQ[0], 'ETTm1:720', '42'), 'differ from the twin')
la_case('logargs: ETT run and twin both with epoch cap 40', lambda k, c, s_, sd, it: [(a, '40' if a == 'epoch' else b) for a, b in it]
        if (k in ('ett', 'etttwin') and s_ == 'ETTh1:720' and sd == '7') else it, 'epoch=')
la_case('logargs: an ETT MQ-s run labelled none', setv('neo_mtq', 'none', 'ett', J.MQ[1], 'ETTh1:96', '7'), 'neo_mtq=')
la_case('logargs: G2 labelled member', setv('neo_mtq', 'member', 'ett', J.B, 'ETTh1:96', '42'), 'neo_mtq=')
la_case('logargs: an ETT run reading another data folder', setv('root_path', '/elsewhere/ETT-small', 'ett', J.MQ[0], 'ETTh1:720', '2026'), 'root_path')
la_case('logargs: an ETT run without the neo_mtq line',
        lambda k, c, s_, sd, it: [x for x in it if x[0] != 'neo_mtq'] if (k == 'ett' and c == J.MQ[0] and s_ == 'ETTm1:96') else it, 'keys differ')
la_case('logargs: a malformed line', lambda k, c, s_, sd, it: it + [('bad key', 'x')] if (k == 'mit' and c == J.MQ[1]) else it, 'logargs line')
la_case('logargs: save_result_path of another folder', setv('save_result_path', '/elsewhere', 'mit', J.MQ[0], 'pe0', '42'), 'save_result_path')
T = Tree().build()
os.remove(os.path.join(J.parse(J.QA21_ETT)[3]['dir'], 'logargs.txt'))
raises('a qa21 twin folder without logargs.txt', lambda: J.stored(T.root), 'real folder with logargs')
T.done(); restore()

# data hashes
T = Tree().build()
open(os.path.join(T.root, 'forecasting', 'dataset', 'ETT-small', 'ETTm1.csv'), 'a').write('x\n')
raises('ETT data file changed', lambda: J.stored(T.root), 'data hash')
T.done(); restore()
T = Tree().build()
open(os.path.join(T.mdata, '5class_mitbih_test_3_187.csv'), 'a').write('x\n')
raises('MIT-BIH data file changed', lambda: J.judge(T.root, T.sha), 'MIT-BIH data hash')
T.done(); restore()

# stored pins and the qa21 lookup by fields (Codex AK P1-2)
T = Tree().build()
J.MIT_REF = (J.MIT_REF[0], '0' * 64)
raises('stored MIT file hash differs from its pin', lambda: J.stored(T.root), 'pin')
T.done(); restore()
T = Tree().build()
k = sorted(J.QA21_ROWS)[0]; J.QA21_ROWS[k] = '0' * 64
raises('stored qa21 row hash differs from its pin', lambda: J.stored(T.root), 'pin')
T.done(); restore()
T = Tree().build()
J.QA21_ROWS = dict(list(J.QA21_ROWS.items())[:11])
raises('11 qa21 pins instead of 12', lambda: J.stored(T.root), '12 F rows')
T.done(); restore()
T = Tree().build()
J.QA21_ROWS = {}
raises('empty QA21_ROWS (the state before the pins are filled) fails', lambda: J.stored(T.root), '12 F rows')
T.done(); restore()
T = Tree().build()
L21 = open(J.QA21_ETT).read().splitlines()
open(J.QA21_ETT, 'w').write('\n'.join([L21[0]] + L21[1:][::-1]) + '\n')
try:
    J.stored(T.root); ok('qa21 file with the rows in another order passes', True)
except J.Fail as x:
    ok('qa21 file with the rows in another order passes', False, str(x))
T.done(); restore()
for nm, extra in [('a SKIP line for a pinned qa21 cell', 'SKIP(rc=1, no result) ds=ETTh1 pl=96 cond=rd_pop_lif_memd seed=42 out=x'),
                  ('a SKIP line that ends with seed=42', 'SKIP(result parse failed) ds=ETTh1 pl=96 cond=rd_pop_lif_memd seed=42'),
                  ('a SKIP line with pl before ds', 'SKIP(rc=1, no result) pl=720 ds=ETTm1 cond=rd_pop_lif_memd seed=7 out=x'),
                  ('a second RESULT with two spaces', 'RESULT exp=nsmt_flif_v1_ett_dual ds=ETTh1  pl=96 cond=rd_pop_lif_memd seed=2026 mse=0.1')]:
    T = Tree().build()
    open(J.QA21_ETT, 'a').write(extra + '\n')
    raises(f'qa21: {nm}', lambda: J.stored(T.root), 'qa21 F')
    T.done(); restore()
T = Tree().build()
ln = [x for x in open(J.QA21_ETT)][3]
open(J.QA21_ETT, 'a').write(ln)
raises('a pinned qa21 row twice', lambda: J.stored(T.root), 'RESULT rows')
T.done(); restore()

# exact arithmetic at the boundaries (Codex AK P2-1 counterexamples)
FF = Fraction
e = J.energy([(D(v), D('1.500002')) for v in ['1.500001', '2.500002', '2.500002', '2.500002'] * 3])
ok('energy upper corner exactly 1.5 (ratios 1, 5/3, 5/3, 5/3): hi == 3/2 exactly', e[2] == FF(3, 2), str(e[2]))
vb = dict(label='better', bar=True, label_withheld=False, bar_withheld=False)
ok('... and an ETT bar with that energy passes the screen', J.screen({'mit pe0': V(), 'mit pe1': V(), 'ett': vb, 'E mit pe0': E1, 'E mit pe1': E1, 'E ett': e})[0] == 'pass')
v = ett(['0.278594'] * 3 + ['0.278602'] * 9, ['0.280000'] * 12)
ok('ETT R exactly -0.5 % (0.278594 x 3, 0.278602 x 9 over 0.28): bar met at the centre, withheld', v['R'] == FF(-1, 200) and v['bar'] and v['bar_withheld'],
   str(v['R']))
ok('screen: a withheld bar whose energy is over 1.5 in the whole box -> stop (not withheld)',
   J.screen(base(ett=V(bw=True), **{'E ett': (D('1.6'), D('1.59'), D('1.61'))}))[0] == 'stop')
ok('screen: per-setting status reports energy over separately from the accuracy bar',
   J.screen(base(ett=V(bar=True), **{'E ett': (D('1.6'), D('1.59'), D('1.61'))}))[2]['ett'] == ('not', 'over'))

print(f'{N[0] - len(FAIL)} PASS, {len(FAIL)} FAIL')
print('ALL PASS' if not FAIL else f'FAILED: {FAIL}')
sys.exit(1 if FAIL else 0)
