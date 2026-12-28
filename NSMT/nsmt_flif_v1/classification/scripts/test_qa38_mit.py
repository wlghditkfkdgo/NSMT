"""MODI 2026-12-28 (qa38 / E40): tests of qa38_checks.py, summarize_qa38_mit.py and qa38_driver.py on planted records.
usage (from NSMT/): python3 -I -B nsmt_flif_v1/classification/scripts/test_qa38_mit.py"""
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from decimal import Decimal as Dc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qa38_checks as C                                                # noqa: E402
import summarize_qa38_mit as S                                         # noqa: E402

N, BAD = 0, []


def ok(name, cond, msg=''):
    global N
    N += 1
    if not cond:
        BAD.append(name)
        print('FAIL', name, msg)


def refuses(name, f, text):
    try:
        f()
    except (SystemExit, ValueError) as e:
        ok(name, text in str(e), str(e))
        return
    ok(name, False, 'no refusal')


# ---- the rules, answers planted by hand
D = lambda *v: [Dc(str(x)) for x in v]
for d, need, want in ((D(.6, .6, .6, .6, .1), 4, 'better'), (D(1, 1, 1, -.1, -.1), 4, 'no clear difference'), (D(3, .1, .1, .1, -.2), 4, 'better'),
                      (D(.4, .4, .4, .4, .4), 4, 'no clear difference'), (D(-.6, -.6, -.6, -.6, .1), 4, 'no clear difference'), (D(-.7, -.7, -.7, -.7, .1), 4, 'worse'),
                      (D(.5, .5, .5), 2, 'better'), (D(1.6, -.05, -.05), 2, 'no clear difference'), (D(1.6, .05, -.1), 2, 'better')):
    ok(f'rule {[str(x) for x in d]}', S.rule(d, need)['verdict'] == want, S.rule(d, need)['verdict'])
ok('near the threshold', S.near(D(.5, .5001, .49995), Dc('0.0001')) and S.near(D(1, 1, .0001), Dc('0.0001')) and not S.near(D(.7, .6, .5), Dc('0.0001')))
c = [[50, 5, 0, 0, 0], [5, 40, 0, 0, 0], [0, 0, 30, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 10, 10]]
f = [200 * 50 / 110, 200 * 40 / 90, 100, 0, 200 * 10 / 30]
ok('class F1', all(abs(float(x) - y) < 1e-12 for x, y in zip(S.exact_f1(c), f)) and abs(C.macro_f1(c)[0] * 100 - sum(f) / 5) < 1e-12)
base = {c_: {s: dict(f1=f'{0.9 + 0.0007 * i + 0.0001 * k:.6f}') for k, s in enumerate(S.S5)} for i, c_ in enumerate(('F', 'Qs', 'QKs', 'KVs', 'memr', 'spkd', 'lif', 'M', 'U', 'D'))}
for k, s in enumerate(S.S5):
    base['Qs'][s]['f1'] = f'{0.92 + 0.0001 * k:.6f}'
    base['KVs'][s]['f1'] = f'{0.914 + 0.0001 * k:.6f}'                 # Qs - KVs = +0.6 in every seed
    base['F'][s]['f1'] = f'{0.909 + 0.0001 * k + (0.004 if s == 42 else 0):.6f}'   # F - KVs: -0.1 / -0.5 x 4
v, cb = S.table_b(base)
ok('B planted', cb['Qs-KVs']['verdict'] == 'better' and abs(cb['Qs-KVs']['mean'] - .6) < 1e-9 and cb['Qs-KVs']['pos'] == 5 and cb['F-KVs']['verdict'] == 'no clear difference'
   and abs(cb['F-KVs']['mean'] + .42) < 1e-9 and cb['F-KVs']['neg'] == 5 and abs(cb['F-KVs']['new2'] + .5) < 1e-9, str(cb['F-KVs']))
b2 = copy.deepcopy(base)
b2['KVs'][7]['f1'] = b2['Qs'][7]['f1']
refuses('B: a zero difference is next to a limit', lambda: S.table_b(b2), 'next to a limit')
conf = {k: [[[1000 - 10 * i - 5 * z, 10 * i + 5 * z, 0, 0, 0], [0, 100, 0, 0, 0], [0, 0, 100, 0, 0], [0, 0, 0, 100, 0], [0, 0, 0, 0, 100]] for z in range(3)] for i, k in enumerate('FPXSMUD')}
fa, ca = S.table_a(conf)
ok('A planted order', all(ca[k]['pos'] == 3 for k in ('F-P', 'F-M', 'P-X')) and ca['P-M']['mean'] > 0 and ca['F-P']['mean'] > 0)
ok('names and pairs', all(a in S.NAME and b in S.NAME for a, b in S.PAIRS_A + S.PAIRS_B) and S.PAIRS_B[0] == ('Qs', 'KVs') and S.PAIRS_A[0] == ('F', 'P'))

# ---- completion checks on planted attempt folders
tmp = tempfile.mkdtemp(prefix='qa38test.')
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()


def write(p, t):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, 'w').write(t)


def conf_n(n):
    m = [[n - 2000, 100, 0, 0, 0], [50, 450, 0, 0, 0], [0, 0, 500, 0, 0], [0, 0, 0, 400, 0], [0, 0, 0, 0, 500]]
    assert sum(map(sum, m)) == n
    return m


def mk_t(root, gate=None, **ch):
    """an accepted 11-patch attempt; ch changes one thing."""
    att, lr = os.path.join(root, 'att'), os.path.join(root, 'log')
    run = os.path.join(lr, 'MITBIH', 'run')
    j = dict(id='kv-s42', kind='t', cond='rd_pop_lif_spk_kv', seed=42, epochs=30, params=1230720, opts=dict(epoch='30', hippo_xattn_mode='replace', ssa_pe='0'), gate=gate)
    m = conf_n(C.N_TEST)
    mf, pf = C.macro_f1(m)
    r = dict(exp='x', cond=j['cond'], dataset='MITBIH', seed='42', lr='0.01', val='0', overall_acc='0.9', f1=f'{mf:.6f}', **{f'f1_{i}': f'{pf[i]:.6f}' for i in range(5)},
             n_test=str(C.N_TEST), syn_energy_uJ='7.7', firing_rate='10', epochs='30', epochs_run='30', params='1230720', time_s='9', pe='0', wdx='1', tlast='1', sha='abc')
    r.update(ch.get('row', {}))
    for k in ch.get('drop', ()):
        r.pop(k)
    r['dir'] = ch.get('dir', run)
    row = 'RESULT ' + ' '.join(f'{k}={v}' for k, v in r.items()) + '\n'
    write(os.path.join(att, 'res', 'raw.txt'), row * ch.get('n_rows', 1) + ch.get('raw_extra', ''))
    write(os.path.join(att, 'lroot.txt'), lr + '\n')
    write(os.path.join(run, 'logargs.txt'), ''.join(f'{k:-<30s}{v:->70s}\n' for k, v in dict(j['opts'], **ch.get('args', {})).items()))
    n = ch.get('epochs', 30)
    vc = ch.get('val_cols', False)
    write(os.path.join(run, 'log', 'best_log_0.csv'), 'epoch,train_loss,train_ce,train_mse' + (',val_f1' if vc else '') + '\n' + ''.join(f'{e},{ch.get("loss", 1.0)},1.0,0.1' + (',0.5' if vc else '') + '\n' for e in range(n)))
    write(os.path.join(run, 'log', 'confusion_matrix.csv'), 'true\\pred,0,1,2,3,4\n' + ''.join(f'{i},' + ','.join(map(str, x)) + '\n' for i, x in enumerate(ch.get('conf', m))))
    write(os.path.join(att, 'console.txt'), ch.get('console', 'epoch 0\ntest_last: weights of the last epoch saved, final evaluation on the test file\nTest was successfully done\n'))
    if gate:
        write(os.path.join(att, 'weights_cmp.json'), json.dumps(dict(equal=ch.get('w_equal', True), n=87, different=[])))
    return j, att, r


k = [0]


def case(name, want, **ch):
    k[0] += 1
    j, att, _ = mk_t(os.path.join(tmp, f't{k[0]}'), **ch)
    try:
        got = C.check_t(j, att)
    except ValueError as e:
        got = f'ValueError {e}'
    ok(f't: {name}', (got == '') if want == '' else want in got, got)


case('accepted', '')
case('one label more in the matrix', 'F1', conf=[[C.N_TEST - 2001, 101, 0, 0, 0]] + conf_n(C.N_TEST)[1:])
case('bias on', "'pe'", row=dict(pe='1'))
case('validation split', "'val'", row=dict(val='1'))
case('stopped early', "'epochs_run'", row=dict(epochs_run='29'))
case('other patch', "patch", row=dict(patch='16'))
case('per-epoch test protocol', "'tlast'", drop=('tlast',))
case('parameters', "'params'", row=dict(params='1083264'))
case('two rows', '2 RESULT rows', n_rows=2)
case('a SKIP line', '1 other lines', raw_extra='SKIP(rc=1)\n')
case('other placement', 'hippo_xattn_mode=query', args=dict(hippo_xattn_mode='query'))
case('29 epochs in the history', '29 epochs', epochs=29)
case('test metrics in the history', 'validation columns', val_cols=True)
case('test evaluated during training', 'before the end', console='[CONFUSION] 1\ntest_last: weights of the last epoch saved, final\n')
case('no end marker', 'before the end', console='epoch\n')
case('nan loss', 'non-finite training loss', loss='nan')
case('folder of another attempt', 'not in the log root', dir=tmp)
# gate against a stored row
jg, ag, rg = mk_t(os.path.join(tmp, 'stored'))
stored = {kk: v for kk, v in rg.items() if kk != 'tlast'}
write(os.path.join(rg['dir'], 'log', 'best_log_0.csv'), 'epoch,train_loss,train_ce,train_mse,val_f1\n' + ''.join(f'{e},1.0,1.0,0.1,0.7\n' for e in range(30)))
gate = dict(run=rg['dir'], row=stored, csv_sha=sha(os.path.join(rg['dir'], 'log', 'best_log_0.csv')), weights_sha='x')
case('gate accepted', '', gate=gate, row=dict(time_s='77', sha='zzz'))
case('gate: one field', 'firing_rate', gate=gate, row=dict(firing_rate='10.1'))
case('gate: weights', 'final weights differ', gate=gate, w_equal=False)
case('gate: training loss', 'training columns', gate=gate, loss=1.1)

# ---- the driver: free places, order, retry, interrupted attempts, failed checks (fake commands, no GPU program)
fake = '''
import json, os, sys
sys.path.insert(0, {here!r})
import qa38_driver as d
def body(drv, j, att, lr, gpu):
    return j["sh"] + "; RC=$?"
d.BODY["fake"] = body
ck = d.checks
def checks():
    c = ck(); c["fake"] = lambda j, att: "" if os.path.exists(os.path.join(att, "good")) else "no good file"; return c
d.checks = checks
free = {{0: 30000, 1: 30000}}
d.Driver.gpu_free = lambda self: dict(free)
d.main()
'''.format(here=HERE)
write(os.path.join(tmp, 'fake.py'), fake)
jobs = [dict(id='a', sh='sleep 1; touch good', mem=9000), dict(id='b', sh='sleep 1; touch good', mem=9000), dict(id='c', sh='touch good', mem=9000),
        dict(id='retry', sh='[ -e ../once ] && touch good || { touch ../once; echo "CUDA out of memory" > x.stdout; false; }', mem=1000), dict(id='bad', sh='true', mem=1000),
        dict(id='never', sh='false', mem=1000)]
man = dict(exp='qa38fake', placeholders={}, jobs=[dict(j, order=i, kind='fake', part='mit', suite=f'qa38fake{os.getpid()}') for i, j in enumerate(jobs)])
write(os.path.join(tmp, 'man.json'), json.dumps(man))
st = os.path.join(tmp, 'state')
os.makedirs(os.path.join(st, 'jobs', 'c', 'a1'))                       # an interrupted attempt: a folder without a lock and without job.rc
cmd = [sys.executable, '-I', '-B', os.path.join(tmp, 'fake.py'), '--manifest', os.path.join(tmp, 'man.json'), '--manifest_sha', sha(os.path.join(tmp, 'man.json')), '--state', st,
       '--gpus', '0,1', '--per_gpu', '1', '--poll', '0.3', '--allow_dirty', '1', '--min_disk', '0.1']
p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
ev = p.stdout
done = lambda i: os.path.exists(os.path.join(st, 'jobs', i, 'DONE'))
ok('driver: exit code 2 with failures', p.returncode == 2, ev[-1500:])
ok('driver: good jobs done', done('a') and done('b') and done('c') and done('retry') and not done('bad') and not done('never'), ev)
ok('driver: the interrupted attempt is not reused', 'attempt interrupted c a1' in ev and json.load(open(os.path.join(st, 'jobs', 'c', 'DONE')))['attempt'] == 'a2')
ok('driver: OOM is retried', 'rc 1 OOM' in ev and json.load(open(os.path.join(st, 'jobs', 'retry', 'DONE')))['attempt'] == 'a2')
ok('driver: a failed check is not retried', os.listdir(os.path.join(st, 'jobs', 'bad')).count('a2') == 0 and 'no good file' in open(os.path.join(st, 'jobs', 'bad', 'FAILED')).read())
ok('driver: attempts used up', 'a3' in os.listdir(os.path.join(st, 'jobs', 'never')) and 'a4' not in os.listdir(os.path.join(st, 'jobs', 'never')))
first = [l.split()[2] for l in ev.splitlines() if ' launch ' in l][:2]
ok('driver: order kept, one job per GPU', first == ['a', 'b'] and [l.split()[5] for l in ev.splitlines() if ' launch ' in l][:2] == ['0', '1'], str(first))
p2 = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
ok('driver: a restart repeats nothing', ' launch ' not in p2.stdout and p2.returncode == 2, p2.stdout[-500:])
# another queue (--also): its running job (lock held, no job.rc) takes a place; a finished one does not
import fcntl                                                           # noqa: E402
other = os.path.join(tmp, 'other')
for i, (gpu, fin) in enumerate(((0, False), (1, True))):
    a_ = os.path.join(other, 'jobs', f'o{i}', 'a1')
    os.makedirs(a_)
    write(os.path.join(a_, 'cmd.json'), json.dumps(dict(gpu=gpu, mem=5000)))
    write(os.path.join(a_, 'run.lock'), '')
    if fin:
        write(os.path.join(a_, 'job.rc'), '0\n')
hold = [open(os.path.join(other, 'jobs', f'o{i}', 'a1', 'run.lock'), 'a') for i in (0, 1)]
for h_ in hold:
    fcntl.flock(h_, fcntl.LOCK_EX)
man4 = dict(man, jobs=[dict(j, order=i, kind='fake', part='mit', suite=f'qa38fake{os.getpid()}x') for i, j in enumerate(jobs[:3])])
write(os.path.join(tmp, 'man4.json'), json.dumps(man4))
c4 = list(cmd)
for k_, v_ in (('--manifest', os.path.join(tmp, 'man4.json')), ('--manifest_sha', sha(os.path.join(tmp, 'man4.json'))), ('--state', os.path.join(tmp, 'state4'))):
    c4[c4.index(k_) + 1] = v_
p4 = subprocess.run(c4 + ['--also', other], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
g4 = [l.split()[5] for l in p4.stdout.splitlines() if ' launch ' in l]
ok('driver: the running job of another queue takes a place, a finished one does not', p4.returncode == 0 and g4 == ['1', '1', '1'], p4.stdout[-800:])
for h_ in hold:
    h_.close()
bad = list(cmd)
bad[bad.index('--manifest_sha') + 1] = '0' * 64
p3 = subprocess.run(bad, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
ok('driver: another manifest is refused', p3.returncode != 0 and 'manifest sha256' in p3.stdout)
import shutil                                                          # noqa: E402
shutil.rmtree(tmp)
shutil.rmtree(os.path.join(HERE, '..', 'log', f'qa38fake{os.getpid()}'), ignore_errors=True)
shutil.rmtree(os.path.join(HERE, '..', 'log', f'qa38fake{os.getpid()}x'), ignore_errors=True)
print(f'{N} checks, {len(BAD)} failed')
sys.exit(1 if BAD else 0)
