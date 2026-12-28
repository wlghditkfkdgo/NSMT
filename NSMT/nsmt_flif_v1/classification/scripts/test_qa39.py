"""MODI 2026-12-29 (qa39 / E41): tests of summarize_qa39.py, recompute_qa39.py and the completion check of the 8 / 8 runs (qa38_checks.check_p with the
position bias and --hippo_T 1) on planted records. The rules themselves and the driver: test_qa38_mit.py.
usage (from NSMT/): <env python> -I -B nsmt_flif_v1/classification/scripts/test_qa39.py"""
import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qa38_checks as C                                                # noqa: E402
import summarize_qa39 as S                                             # noqa: E402

N, BAD = 0, []


def ok(name, cond, msg=''):
    global N
    N += 1
    if not cond:
        BAD.append(name)
        print('FAIL', name, msg)


def conf(e, n=15323):
    """a confusion matrix with e beats of class 1 predicted as class 0 (more errors = lower F1)"""
    m = [[n - 4000, 0, 0, 0, 0], [e, 1000 - e, 0, 0, 0], [0, 0, 1000, 0, 0], [0, 0, 0, 1000, 0], [0, 0, 0, 0, 1000]]
    assert sum(map(sum, m)) == n
    return m


# ---- labels: errors per condition and seed; about 0.11 %p of macro-F1 per 10 errors
def lab(err, err4=None):
    c1 = {c: [conf(e) for e in err[c]] for c in S.C8}
    return S.judge(c1, {c: [conf(e) for e in (err4 or err)[c]] for c in S.C8 if c != 'Fv'})


base = {c: [200, 210, 220] for c in S.C8}
r = lab(base)
NO, NONE = '위치 정보가 있는 두 조건 모두 상태 유지가 더 높다는 기준을 충족하지 못했다 (같다는 뜻은 아니다); 위치 정보가 없을 때는 기준을 충족', '하지 못했다'
ok('all equal', r[6] == NO + NONE and all(q['verdict'] == 'no clear difference' for q in r[2].values()), r[6])
for name, ch, want in (('none only', dict(M0=[300, 310, 320]), NO + '했다'), ('vector', dict(Mv=[300, 310, 320]), '위치 벡터가 있을 때만 상태 유지의 추가 이득이 기준을 충족했다'), ('bias', dict(Mb=[300, 310, 320]), '위치 편향이 있을 때만 상태 유지의 추가 이득이 기준을 충족했다'),
                       ('both', dict(Mv=[300, 310, 320], Mb=[300, 310, 320]), '때 각각 상태 유지의 추가 이득이 기준을 충족했다; 위치 정보가 없을 때는 기준을 충족하지 못했다'), ('one large seed only', dict(Mv=[500, 205, 215]), NO + NONE),
                       ('state lower with the vector', dict(Fv=[300, 310, 320]), NO + NONE + '; 상태 유지가 더 낮다고 판정된 비교: Fv-Mv')):
    r = lab(dict(base, **ch))
    ok(f'label {name}', want in r[6], r[6])
f1 = lambda e: float(S.mean(S.exact_f1(conf(e))))
e1, e4 = dict(base, M0=[300, 310, 320], F0=[150, 160, 170]), dict(base, M0=[250, 260, 270], F0=[200, 200, 200], D0=[260, 270, 280])
f, f4, p, p4, t14, dd, _ = lab(e1, e4)
ok('values', all(abs(float(f['M0'][i]) - f1(300 + 10 * i)) < 1e-12 for i in range(3)) and abs(p['F0-M0']['mean'] - np.mean([f1(150 + 10 * i) - f1(300 + 10 * i) for i in range(3)])) < 1e-9 and p['F0-M0']['pos'] == 3)
ok('no T = 4 value for state + vector', 'Fv' not in f4 and 'Fv' not in t14 and not any('Fv' in k for k in p4) and len(p4) == len(S.PAIRS) - 3 - (('Fv', 'Db') in S.PAIRS) + 1, str(list(p4)))
ok('T 1 - 4', abs(t14['M0']['mean'] - np.mean([f1(300 + 10 * i) - f1(250 + 10 * i) for i in range(3)])) < 1e-9 and t14['M0']['neg'] == 3)
ok('difference of differences', abs(dd['T_h 1 minus 4: F0-M0']['mean'] - np.mean([(f1(150 + 10 * i) - f1(300 + 10 * i)) - (f1(200) - f1(250 + 10 * i)) for i in range(3)])) < 1e-9
   and abs(dd['F0-M0 minus Fb-Mb']['mean'] - p['F0-M0']['mean']) < 1e-9)
ok('median', p['F0-M0']['median'] == sorted(p['F0-M0']['diff'])[1] and len(p['F0-M0']['diff']) == 3)
ok('registered pairs', S.SUB == (('Fb', 'F0'), ('Mb', 'M0')) and set(S.SUB) <= set(S.PAIRS) and S.REG == (('F0', 'M0'), ('Fv', 'Mv'), ('Fb', 'Mb')) and S.PAIRS[:3] == S.REG and all(x in S.NAME and y in S.NAME for x, y in S.PAIRS))
for c in S.C8:                                                         # the stored records exist, with the conditions they are read as
    if c != 'Fv':
        ok(f'stored T = 4 record {c}', all(sum(map(sum, S.stored4(c, s)[0])) == 15323 for s in S.S3))

# ---- check_p on planted attempt folders
tmp = tempfile.mkdtemp(prefix='qa39test.')
sha = lambda p_: hashlib.sha256(open(p_, 'rb').read()).hexdigest()


def write(p_, t):
    os.makedirs(os.path.dirname(p_), exist_ok=True)
    open(p_, 'w').write(t)


def mk(root, **ch):
    att, run = os.path.join(root, 'att'), os.path.join(root, 'log', 'MITBIH', 'run')
    j = dict(id='Fb-s42', kind='p', cond='rd_pop_lif_memd', pe=1, hippo_T=1, seed=42, epochs=30, params=1055992, opts=dict(epoch='30', hippo_T='1', ssa_pe='1', neo_qpos='0'), gate=ch.get('gate'))
    m = conf(200)
    mf, _ = C.macro_f1(m)
    write(os.path.join(run, 'model_state', 'best+model.pt'), 'weights')
    d = dict(cond=j['cond'], seed=42, pe=1, n_tokens=24, params=1055992, stored=0, fixed=-1, rr_mode='none', orders=dict(own=dict(n=15323, conf=m, f1=mf, ce=.1)), energy=dict(syn_energy_uJ=3.3),
             weights_sha=sha(os.path.join(run, 'model_state', 'best+model.pt')))
    d.update(ch.get('rec', {}))
    write(os.path.join(att, 'out', 'p1_raw.npz'), 'raw')
    d['raw_sha'] = ch.get('raw_sha', sha(os.path.join(att, 'out', 'p1_raw.npz')))
    write(os.path.join(att, 'out', 'p1.json'), json.dumps(d))
    write(os.path.join(att, 'run_dir.txt'), run + '\n')
    write(os.path.join(run, 'logargs.txt'), ''.join(f'{k:-<30s}{v:->70s}\n' for k, v in dict(j['opts'], **ch.get('args', {})).items()))
    n = ch.get('epochs', 30)
    write(os.path.join(run, 'log', 'best_log_0.csv'), 'epoch,train_loss,val_f1\n' + ''.join(f'{e},{ch.get("loss", 1.0)},{ch.get("vf", mf):.6f}\n' for e in range(n)))
    write(os.path.join(run, 'log', 'qa36_run.json'), json.dumps(ch.get('marks', dict(start={}, end=dict(epochs_run=30)))))
    write(os.path.join(att, 'train.stdout'), '[CONFUSION] ' + str(ch.get('last', m)) + '\n')
    if ch.get('gate'):
        write(os.path.join(att, 'weights_cmp.json'), json.dumps(dict(equal=ch.get('w_equal', True), n=87, different=[])))
    return j, att, run


k = [0]


def case(name, want, **ch):
    k[0] += 1
    j, att, run = mk(os.path.join(tmp, f'p{k[0]}'), **ch)
    if ch.get('touch'):
        write(os.path.join(run, 'model_state', 'best+model.pt'), 'other')
    try:
        got = C.check_p(j, att)
    except (ValueError, KeyError) as e:
        got = f'{type(e).__name__} {e}'
    ok(f'p: {name}', (got == '') if want == '' else want in got, got)
    return run


run0 = case('accepted', '')
case('no bias in the evaluated model', "'pe'", rec=dict(pe=0))
case('four hippocampus steps', 'hippo_T=4', args=dict(hippo_T='4'))
case('bias option off', 'ssa_pe=0', args=dict(ssa_pe='0'))
case('position vector option', 'neo_qpos=1', args=dict(neo_qpos='1'))
case('parameters', "'params'", rec=dict(params=1055616))
case('other condition', "'cond'", rec=dict(cond='rd_pop_lif_memd_nml'))
case('11 patches', "'n_tokens'", rec=dict(n_tokens=11))
case('29 epochs', '29 epochs', epochs=29)
case('nan loss', 'non-finite training loss', loss='nan')
case('other last epoch', 'not the one of the last epoch', last=conf(201))
case('logged F1', 'logged F1', vf=.5)
case('nan F1', 'non-finite validation F1', vf=float('nan'))
case('other raw predictions', 'raw predictions are not those', raw_sha='0' * 64)
case('no end record', 'start / end', marks=dict(start={}))
case('weights changed', 'weights changed', touch=1)
g = dict(run=run0, csv_sha=sha(os.path.join(run0, 'log', 'best_log_0.csv')), weights_sha='x')
case('gate accepted', '', gate=g)
case('gate: history', 'not byte-identical', gate=g, loss=1.1)
case('gate: weights', 'final weights differ', gate=g, w_equal=False)

# ---- judge and recomputation end to end on a planted queue (25 jobs), and the refusal while one job is missing
rs = np.random.RandomState(0)
lab_ = np.repeat(np.arange(5), [11323, 1000, 1000, 1000, 1000])
err = {'F0': 230, 'Fv': 150, 'Fb': 120, 'M0': 420, 'Mv': 160, 'Mb': 130, 'D0': 380, 'Db': 140, }
st = os.path.join(tmp, 'state')
man = dict(exp='qa39-mit', jobs=[dict(id='gate-F4-s42', cond='rd_pop_lif_memd', hippo_T=4, params=1055616, gate=1)])
from qa39_jobs import CONDS                                            # noqa: E402
for c in S.C8:
    for i, s in enumerate(S.S3):
        cond, pe, par, _ = CONDS[c]
        man['jobs'].append(dict(id=f'{c}-s{s}', cond=cond, pe=pe, hippo_T=1, params=par, gate=None))
        pr = lab_.copy()
        w = rs.permutation(np.where(lab_ == 1)[0])[:err[c] + 10 * i]
        pr[w] = 0
        m = np.zeros((5, 5), int)
        np.add.at(m, (lab_, pr), 1)
        att, run = os.path.join(st, 'jobs', f'{c}-s{s}', 'a1'), os.path.join(tmp, 'runs', f'{c}-s{s}')
        ac, mac = 3e6 + 1e5 * i, 892416.
        write(os.path.join(att, 'out', 'p1.json'), json.dumps(dict(cond=cond, seed=s, pe=pe, n_tokens=24, params=par, time_s=1., orders=dict(own=dict(conf=m.tolist(), ce=.1, n=15323)),
                                                                   energy=dict(ac_op=ac, mac_op=mac, syn_energy_uJ=(ac * .9 + mac * 4.6) * 1e-6, neuron=dict(rho_neo='None' if c[0] == 'D' else .1, rho_hippo=.2)))))
        np.savez(os.path.join(att, 'out', 'p1_raw.npz'), label=lab_, pred_own=pr)
        write(os.path.join(att, 'run_dir.txt'), run + '\n')
        write(os.path.join(run, 'log', 'best_log_0.csv'), f'epoch,val_ce,val_f1\n29,0.1001,{C.macro_f1(m.tolist())[0]:.6f}\n')
for j in man['jobs']:
    os.makedirs(os.path.join(st, 'jobs', j['id'], 'a1'), exist_ok=True)
    write(os.path.join(st, 'jobs', j['id'], 'DONE'), json.dumps(dict(attempt='a1')))
write(os.path.join(tmp, 'man.json'), json.dumps(man))
go = lambda out: subprocess.run([sys.executable, '-I', '-B', os.path.join(HERE, 'summarize_qa39.py'), '--state', st, '--manifest', os.path.join(tmp, 'man.json'), '--out', out], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
os.rename(os.path.join(st, 'jobs', 'gate-F4-s42', 'DONE'), os.path.join(tmp, 'DONE'))
q = go(os.path.join(tmp, 'o1'))
ok('judge: refuses while the gate is not DONE', q.returncode != 0 and 'gate-F4-s42 is not DONE' in q.stdout and not os.path.exists(os.path.join(tmp, 'o1')), q.stdout)
os.rename(os.path.join(tmp, 'DONE'), os.path.join(st, 'jobs', 'gate-F4-s42', 'DONE'))
q = go(os.path.join(tmp, 'o2'))
dec = json.load(open(os.path.join(tmp, 'o2', 'decision_qa39.json'))) if q.returncode == 0 else {}
ok('judge: planted queue', q.returncode == 0 and dec['pairs']['F0-M0']['verdict'] == 'better' and dec['pairs']['Fv-Mv']['verdict'] == 'no clear difference' and dec['label'] == NO + '했다', q.stdout[-600:])
q37, q38 = '/home/yschoi/CLS_spiking_transformer/wt-nsmt-qa37run/NSMT/scripts/queues/qa37', '/home/yschoi/CLS_spiking_transformer/wt-nsmt-qa38run/NSMT/scripts/queues/qa38'
if os.path.isdir(q37) and os.path.isdir(q38):                          # the stored validation beats have another label order: only the arithmetic is compared
    rc = lambda d: subprocess.run([sys.executable, '-I', '-B', os.path.join(HERE, 'recompute_qa39.py'), '--state', st, '--state37', q37, '--state38', q38, '--decision', d], stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True).stdout
    o = rc(os.path.join(tmp, 'o2', 'decision_qa39.json'))
    left = [l for l in o.splitlines() if ' against ' in l or ('verdict' in l and l.startswith(('pairs', 'T 1'))) or l.startswith(('label', 'list')) or ' seeds' in l]
    ok('recomputation: agrees on the planted queue', 'values compared with the judge' in o and not left and 'other labels' in o, o[-900:])
    d2 = copy.deepcopy(dec)
    d2['values']['Fb'][1] += .01
    d2['label'] = S.LABEL[(1, 1)]
    d2['pairs']['Fb-Mb']['verdict'] = 'better'
    d2['pairs']['F0-D0']['diff'][2] += .01
    del d2['pairs']['Fv-Db']
    d2['energy_T4']['Mb'][0] += .01
    write(os.path.join(tmp, 'd2.json'), json.dumps(d2))
    o = rc(os.path.join(tmp, 'd2.json'))
    ok('recomputation: finds a changed value, verdict, seed difference, energy and label, and a missing pair', all(x in o for x in ('Fb T 1', 'pairs Fb-Mb: verdict', 'label 위치 벡터가', 'pairs F0-D0 seed 2026', "list ['Db-D0', 'F0-D0'",
       'Mb seed 42 energy at four steps')), o[-900:])
shutil.rmtree(tmp)
print(f'{N} checks, {len(BAD)} failed')
sys.exit(1 if BAD else 0)
