"""MODI 2026-12-24 (qa35 / E37): tests of qa35_efficiency.py without a GPU: the registered label rule at its bounds (0.95 / 1.05, every
repeat), the ratios / labels table on planted measurements (expected values written by hand), the idle check on a fake nvidia-smi
(no compute process and utilization <= 5 % on the measured GPU; fail-closed on a failing or unparsable nvidia-smi), the measurement
orders (every pair of models of a task in both orders; Codex BX-11), the UUID lookup, the consistency rules (batch / parameters /
device / criterion / threads; Codex BX-04), the attempt summary (registered only when complete, idle, protocol, code, consistent) and
--verify on a planted attempt folder with tampered copies (Codex BX-03), and the official call form python -I -B from another folder
(Codex BX-01: the sibling judge is importable). Codex BX2: the registered batch / parameters / LR / GPU / torch / UUID of every result
and its task / model / repeat (BX2-01; the BX2 fixture with batch 64, shapes [3, 2] / [3], fake hashes and other parameter counts is
refused), --verify rebuilding the 24 measurements and checks from measurements.jsonl and recomputing the whole summary (BX2-02; JSONL /
summary disagreements and tampered summary flags refused), the idle check's UUID comparison (BX2-09) and the host training-process
check (BX2-05; planted process tables). Codex BX3: the steps / warm-up / GPU index of every worker result and check (BX3-03), JSON
types (true is not 1; BX3-03), a training process seen at an idle check = its own event and STOP, a busy GPU without one = no event
(BX3-01; main() with a planted idle check), a registered attempt with an events file refused.
usage (classification folder): python test_qa35_efficiency.py
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qa35_efficiency as E  # noqa: E402

PASS, FAIL = [], []


def eq(name, got, want):
    (PASS if got == want else FAIL).append(f'{name}: {got!r}' + ('' if got == want else f' (want {want!r})'))


for r, w in (([0.95, 0.95, 0.95], 'lower'), ([0.9, 0.95, 0.951], 'similar'), ([1.05, 1.2, 1.05], 'higher'), ([1.05, 1.049, 2.0], 'similar'),
             ([1.0, 1.0, 1.0], 'similar'), ([0.5, 1.5, 1.0], 'similar'), ([0.94999] * 3, 'lower'), ([1.05001] * 3, 'higher')):
    eq(f'label {r}', E.label(r), w)
for bad in ([], [0.0, 1.0, 1.0], [-1.0, 1.0, 1.0], [float('nan')] * 3):
    try:
        E.label(bad)
        FAIL.append(f'label {bad}: no stop')
    except E.Stop:
        PASS.append(f'label {bad}: stop')
eq('registered constants', (E.REPEATS, E.WARMUP, E.STEPS, E.LO, E.HI, E.IDLE_UTIL), (3, 10, 50, 0.95, 1.05, 5))
eq('registered comparisons', E.COMP, (('E1', 'S2', 'S2q'), ('E2', 'S2', 'F'), ('E3', 'S2', 'Q1')))
eq('models: the registered runner conditions', E.MODELS, {'mitbih': {'F': 'rd_pop_lif_memd', 'Q1': 'rd_pop_lif_memd_q1',
   'S2': 'rd_pop_lif_memd_dend', 'S2q': 'rd_pop_lif_memd_dendq'}, 'shd': {'F': 'F', 'Q1': 'Q1', 'S2': 'S2', 'S2q': 'S2q'}})


def meas(v):
    return dict(train_step_s=v[0], train_peak_bytes=v[1], infer_s=v[2], infer_peak_bytes=v[3])


# planted: S2 = 1.0; S2q 1.0 (similar); F: time 2.0 (S2 lower), memory 0.5 (S2 higher); Q1: time 1.0 / 1.1 / 0.9 per repeat (similar)
M = {}
for t in ('mitbih', 'shd'):
    M[t] = {'S2': [meas((1., 100, 1., 100))] * 3, 'S2q': [meas((1., 100, 1., 100))] * 3,
            'F': [meas((2., 50, 2., 50))] * 3, 'Q1': [meas((1.0, 100, 1., 100)), meas((1.1, 100, 1., 100)), meas((0.9, 100, 1., 100))]}
lab, rat = E.labels(M)
eq('E1 similar everywhere', {lab['E1'][t][k] for t in M for k in E.METRICS}, {'similar'})
eq('E2 time lower, memory higher', (lab['E2']['shd']['train_step_s'], lab['E2']['shd']['infer_s'], lab['E2']['mitbih']['train_peak_bytes'],
                                    lab['E2']['mitbih']['infer_peak_bytes']), ('lower', 'lower', 'higher', 'higher'))
eq('E2 ratios S2 / F', rat['E2']['shd']['train_step_s'], [0.5, 0.5, 0.5])
eq('E3 train time ratios 1 / 1.1 / 0.9 -> similar', ([round(x, 6) for x in rat['E3']['mitbih']['train_step_s']], lab['E3']['mitbih']['train_step_s']),
   ([1.0, round(1 / 1.1, 6), round(1 / 0.9, 6)], 'similar'))
# idle check on a fake nvidia-smi
D = tempfile.mkdtemp(prefix='qa35eff_')
SMI = os.path.join(D, 'smi')


def fake(gpus, apps, rc=0):
    open(SMI, 'w').write('#!/usr/bin/env bash\nif [[ "$1" == --query-gpu* ]]; then\ncat <<"X"\n' + gpus + '\nX\nexit %d\nfi\ncat <<"X"\n' % rc
                         + apps + '\nX\n')
    os.chmod(SMI, 0o755)


G = '0, GPU-aaa, 0, 12\n1, GPU-bbb, 3, 500'
NP = []                                                              # no training process on the planted host
fake(G, '')
eq('idle: no process, utilization 0', E.idle(0, SMI, procs=NP)[0], True)
eq('idle: GPU 1 at 3 % (<= 5)', E.idle(1, SMI, procs=NP)[0], True)
fake(G, 'GPU-bbb, 1234, 3000')
eq('not idle: a compute process on GPU 1', E.idle(1, SMI, procs=NP)[0], False)
eq('a process on GPU 1 does not make GPU 0 busy', E.idle(0, SMI, procs=NP)[0], True)
fake('0, GPU-aaa, 6, 12', '')
eq('not idle: utilization 6 %', E.idle(0, SMI, procs=NP)[0], False)
fake(G, '')
eq('not idle: GPU 2 not listed', E.idle(2, SMI, procs=NP)[0], False)
fake('0, GPU-aaa, [N/A], 12', '')
eq('not idle: utilization not a number', E.idle(0, SMI, procs=NP)[0], False)
fake(G, '', rc=9)
eq('not idle: nvidia-smi failed', E.idle(0, SMI, procs=NP)[0], False)
# Codex BX2-09: the index must still be the fixed UUID; the UUID seen is returned (recorded per check)
fake(G, '')
eq('idle with the fixed UUID: ok, UUID returned', E.idle(0, SMI, uuid='GPU-aaa', procs=NP)[:1] + E.idle(0, SMI, uuid='GPU-aaa', procs=NP)[2:3],
   (True, 'GPU-aaa'))
eq('not idle: index 0 is another GPU than the fixed UUID', E.idle(0, SMI, uuid='GPU-bbb', procs=NP)[0], False)
# Codex BX2-05: a training process of this user anywhere on the host -> not idle (this process and its ancestors excluded)
ME, UID = 500, 1001
PT = [(1, 0, 0, '/sbin/init'), (400, 1, UID, 'tmux new-session -d -s flif_qa35 DATA=x bash nsmt_flif_v1/classification/scripts/qa35_driver.sh eff 3'),
      (450, 400, UID, 'bash nsmt_flif_v1/classification/scripts/qa35_driver.sh eff 3'), (ME, 450, UID, '/env/bin/python -I -B qa35_efficiency.py --sha a')]
eq('host_training: only the own ancestors (the EFF driver, its tmux shell) -> none', E.host_training(PT, ME, UID), [])
for name, extra, n in (('a qa33 driver (another worktree)', (700, 1, UID, 'bash nsmt_flif_v1/classification/scripts/qa33_driver.sh 0,1,2,3'), 1),
                       ('an SHD trainer', (701, 700, UID, '/home/x/.conda/envs/snn_recall/bin/python ./train_shd_qa30.py --data SHD --seed 42'), 1),
                       ('a MIT-BIH trainer', (702, 700, UID, '/home/x/.conda/envs/snn_recall/bin/python ./train.py --model myModel --seed 7'), 1),
                       ('a qa35 training driver in this or another worktree', (703, 1, UID, 'bash scripts/qa35_driver.sh 0,1,2,3'), 1),
                       ('another user\'s trainer (the GPU idle check covers its GPU)', (704, 1, 0, 'python ./train.py'), 0),
                       ('an editor on the driver file', (705, 1, UID, 'vim scripts/qa35_driver.sh'), 0),
                       ('the efficiency worker (no train*.py token)', (706, ME, UID, '/env/bin/python -I -B qa35_efficiency.py --worker 1 --task shd'), 0),
                       ('a python script named retrain.py is not train*.py', (707, 1, UID, 'python ./retrain.py'), 0)):
    eq(f'host_training: {name} -> {n} found', len(E.host_training(PT + [extra], ME, UID)), n)
TP = [(701, 1, os.getuid(), 'python ./train.py --seed 1')]
eq('idle: a training process on the host -> not idle, listed', (E.idle(0, SMI, procs=TP)[0], E.idle(0, SMI, procs=TP)[3]),
   (False, ['701 python ./train.py --seed 1']))
# ---- orders (Codex BX-11): every ordered pair of models of a task occurs in some repeat
od = E.orders()
eq('three orders, each a permutation of the 8 measurements', (len(od), all(sorted(o) == sorted(od[0]) for o in od), len(od[0])), (3, True, 8))
eq('order 0 = the registered order', od[0], [(t, m) for t in E.MODELS for m in E.MODELS[t]])
for t in E.MODELS:
    for a in E.MODELS[t]:
        for b in E.MODELS[t]:
            if a != b:
                eq(f'{t}: {a} before {b} in some repeat', any(o.index((t, a)) < o.index((t, b)) for o in od), True)
eq('S2 before S2q and S2q before S2 both occur (both tasks)', [sorted({o.index((t, 'S2')) < o.index((t, 'S2q')) for o in od}) for t in E.MODELS],
   [[False, True], [False, True]])
# ---- the UUID lookup
U = os.path.join(D, 'smiu')


def fake_u(txt, rc=0):
    open(U, 'w').write('#!/usr/bin/env bash\ncat <<"X"\n' + txt + '\nX\nexit %d\n' % rc)
    os.chmod(U, 0o755)


fake_u('0, GPU-aaa, NVIDIA RTX A6000, 49140\n1, GPU-bbb, NVIDIA RTX A6000, 49140')
eq('gpu_uuid 1', E.gpu_uuid(1, U), ('GPU-bbb', 'NVIDIA RTX A6000', '49140'))
eq('gpu_uuid 2: not listed -> None', E.gpu_uuid(2, U), None)
fake_u('0, GPU-aaa, NVIDIA RTX A6000, 49140\n0, GPU-ccc, X, 1')
eq('gpu_uuid: two rows with index 0 -> None', E.gpu_uuid(0, U), None)
fake_u('0, GPU-aaa, NVIDIA RTX A6000, 49140', rc=1)
eq('gpu_uuid: nvidia-smi failed -> None', E.gpu_uuid(0, U), None)
# ---- consistency and the attempt summary on planted worker results (the registered values; Codex BX2-01)
DEV = ('GPU-aaa', 'NVIDIA RTX A6000', '49140')


def wres(t, m, i, v):
    rb = E.REG_BATCH[t]
    return dict(meas(v), task=t, model=m, repeat=i, **{k: rb[k] for k in E.BATCH_KEYS}, gpu=DEV[1], gpu_total_mib=48676,
                cuda_visible=DEV[0], device_uuids=[DEV[0]], torch=E.REG_TORCH, omp='4', threads=4, params=E.REG_PARAMS[t][m],
                lr=list(E.REG_LR[t]), criterion_weighted=(t == 'mitbih'), steps=E.STEPS, warmup=E.WARMUP, gpu_index=0)


def planted():
    return {t: {m: [wres(t, m, i, (1. + 0.1 * (m == 'F'), 100, 1., 100 + 10 * i)) for i in range(3)] for m in E.MODELS[t]} for t in E.MODELS}


eq('registered values', (E.REG_BATCH['mitbih']['batch'], E.REG_BATCH['mitbih']['x_shape'], E.REG_BATCH['shd']['batch'], E.REG_BATCH['shd']['x_shape'],
                         E.REG_PARAMS, E.REG_LR, E.REG_GPU, E.REG_TORCH),
   (512, [512, 1, 187], 32, [32, 700, 100], {'mitbih': {'F': 1083264, 'Q1': 1673088, 'S2': 1673088, 'S2q': 1673088},
                                              'shd': {'F': 390144, 'Q1': 455680, 'S2': 455680, 'S2q': 455680}},
    {'mitbih': [0.01, 0.01], 'shd': [0.001, 0.001]}, 'NVIDIA RTX A6000', '1.12.0+cu113'))
Mp = planted()
eq('consistent planted table', E.consistency(Mp, DEV, E.STEPS, E.WARMUP, 0), [])
import copy  # noqa: E402
for name, f in (('batch differs', lambda M: M['shd']['S2'][1].update(x_sha256='0' * 64)),
                ('parameters differ', lambda M: M['mitbih']['Q1'][2].update(params=201)),
                ('CUDA_VISIBLE_DEVICES not the UUID', lambda M: M['shd']['F'][0].update(cuda_visible='3')),
                ('device name differs', lambda M: M['shd']['F'][0].update(gpu='NVIDIA A100')),
                ('torch memory above nvidia-smi', lambda M: M['mitbih']['F'][0].update(gpu_total_mib=49141)),
                ('torch memory below 97 %', lambda M: M['mitbih']['F'][0].update(gpu_total_mib=47000)),
                ('SHD criterion weighted', lambda M: M['shd']['S2'][0].update(criterion_weighted=True)),
                ('MIT-BIH criterion not weighted', lambda M: M['mitbih']['S2'][0].update(criterion_weighted=False)),
                ('OMP_NUM_THREADS 8', lambda M: M['mitbih']['S2'][0].update(omp='8')),
                ('torch threads 8', lambda M: M['mitbih']['S2'][0].update(threads=8)),
                # Codex BX2-01: the registered values, not only the agreement between repeats
                ('SHD batch 64 in every result', lambda M: [r.update(batch=64) for m in M['shd'] for r in M['shd'][m]]),
                ('SHD shapes [3, 2] / [3] in every result', lambda M: [r.update(x_shape=[3, 2], y_shape=[3]) for m in M['shd'] for r in M['shd'][m]]),
                ('SHD x shape without the batch axis', lambda M: [r.update(x_shape=[700, 100]) for m in M['shd'] for r in M['shd'][m]]),
                ('MIT-BIH dtype float64 everywhere', lambda M: [r.update(x_dtype='torch.float64') for m in M['mitbih'] for r in M['mitbih'][m]]),
                ('a fake hash xshd in every SHD result', lambda M: [r.update(x_sha256='xshd') for m in M['shd'] for r in M['shd'][m]]),
                ('another consistent hash (sha256 form) everywhere', lambda M: [r.update(y_sha256='1' * 64) for m in M['shd'] for r in M['shd'][m]]),
                ('MIT-BIH F with 100 parameters in every repeat', lambda M: [r.update(params=100) for r in M['mitbih']['F']]),
                ('SHD S2 parameters = MIT-BIH S2', lambda M: [r.update(params=1673088) for r in M['shd']['S2']]),
                ('an LR other than the registered', lambda M: [r.update(lr=[0.005, 0.005]) for r in M['shd']['Q1']]),
                ('a torch build other than the registered', lambda M: M['shd']['S2q'][2].update(torch='2.1.0')),
                ('the worker process on another GPU (nvidia-smi)', lambda M: M['mitbih']['S2'][1].update(device_uuids=['GPU-bbb'])),
                ('the worker process GPU unknown', lambda M: M['mitbih']['S2'][1].update(device_uuids=None)),
                ('a result of another model in the S2 place', lambda M: M['shd']['S2'][0].update(model='S2q')),
                ('a result of another repeat in its place', lambda M: M['shd']['S2'][0].update(repeat=2)),
                ('a result of another task in its place', lambda M: M['shd']['F'][1].update(task='mitbih')),
                ('a metric that is a string', lambda M: M['shd']['F'][1].update(infer_s='0.1')),
                # Codex BX3-03: the counts the worker used, its GPU index, JSON types
                ('one worker ran 3 timed steps', lambda M: M['shd']['S2'][2].update(steps=3)),
                ('one worker ran 1 warm-up step', lambda M: M['mitbih']['F'][0].update(warmup=1)),
                ('one worker without its step count', lambda M: M['mitbih']['F'][1].pop('steps')),
                ('one worker on GPU index 1', lambda M: M['shd']['Q1'][0].update(gpu_index=1)),
                ('repeat true instead of 1', lambda M: M['shd']['S2'][1].update(repeat=True)),
                ('batch 512.0 instead of 512', lambda M: M['mitbih']['S2'][0].update(batch=512.0)),
                ('parameters as a float', lambda M: M['mitbih']['S2'][0].update(params=1673088.0)),
                ('steps 50.0 instead of 50', lambda M: M['mitbih']['S2'][0].update(steps=50.0)),
                ('torch threads true', lambda M: M['mitbih']['S2'][0].update(threads=True)),
                ('a peak in bytes as a float', lambda M: M['shd']['S2'][0].update(train_peak_bytes=100.5))):
    M2 = copy.deepcopy(Mp)
    f(M2)
    eq(f'consistency: {name} -> a problem', len(E.consistency(M2, DEV, E.STEPS, E.WARMUP, 0)) >= 1, True)
eq('consistency: no UUID -> a problem', len(E.consistency(Mp, None, E.STEPS, E.WARMUP, 0)) >= 1, True)
eq('consistency: the attempt GPU 2, the workers 0 -> problems', len(E.consistency(Mp, DEV, E.STEPS, E.WARMUP, 2)) >= 24, True)
eq('same(): True is not 1, 1.0 is not 1, [1] = [1]', (E.same(True, 1), E.same(1.0, 1), E.same([1], [1])), (False, False, True))


def bx2_fixture():
    """the fixture Codex BX2-01 names: SHD batch 64, x_shape [3, 2], y_shape [3], fake hashes, other parameter counts (consistent between
    repeats)"""
    M = {}
    for t in E.MODELS:
        M[t] = {}
        for m in E.MODELS[t]:
            M[t][m] = []
            for i in range(3):
                r = wres(t, m, i, (1. + 0.1 * (m == 'F'), 100, 1., 100 + 10 * i))
                r.update(batch=512 if t == 'mitbih' else 64, x_sha256='x' + t, y_sha256='y' + t, x_shape=[3, 2], y_shape=[3], x_dtype='f',
                         y_dtype='l', params={'F': 100, 'Q1': 200, 'S2': 200, 'S2q': 200}[m])
                M[t][m].append(r)
    return M


def checks_ok():
    return [dict(task=t, model=m, repeat=i, gpu=0, before=True, before_detail='idle', uuid_before=DEV[0], training_before=[], host_load_before=[0.1, 0.2, 0.3],
                 apps_before=[], after=True, after_detail='idle', uuid_after=DEV[0], training_after=[], rc=0, run=True,
                 host_load_after=[0.1, 0.2, 0.3], apps_after=[]) for i, o in enumerate(E.orders()) for t, m in o]


o = E.summarize(Mp, checks_ok(), [], 'abc', True, E.STEPS, E.WARMUP, 0, DEV)
eq('summary: registered', (o['registered'], o['complete'], o['idle_checks_passed'], o['registered_protocol'], o['consistency_problems']),
   (True, True, True, True, []))
eq('summary: E2 train time S2 / F = 1 / 1.1 -> lower', (o['labels']['E2']['shd']['train_step_s'], [round(x, 6) for x in o['ratios']['E2']['shd']['train_step_s']]),
   ('lower', [round(1 / 1.1, 6)] * 3))
ob = E.summarize(bx2_fixture(), checks_ok(), [], 'abc', True, E.STEPS, E.WARMUP, 0, DEV)
eq('Codex BX2-01: the BX2 fixture (batch 64, shapes [3, 2] / [3], fake hashes, other parameters) is not registered, no labels',
   (ob['registered'], ob['labels'], len(ob['consistency_problems']) >= 10), (False, None, True))
for name, args in (('no code check', dict(code=False)), ('steps 5', dict(steps=5)), ('warm-up 2', dict(warmup=2)),
                   ('an error logged', dict(log=['x'])), ('code check value not True', dict(code='yes'))):
    kw = dict(M=Mp, checks=checks_ok(), log=[], sha='abc', code=True, steps=E.STEPS, warmup=E.WARMUP, gpu=0, dev=DEV)
    kw.update(args)
    o2 = E.summarize(**kw)
    eq(f'summary: {name} -> not registered, no labels, observed labels kept', (o2['registered'], o2['labels'], 'observed_labels' in o2), (False, None, True))
for name, f in (('one failed after-check', lambda c: c[5].update(after=False)),
                ('another UUID before one measurement', lambda c: c[7].update(uuid_before='GPU-bbb')),
                ('another UUID after one measurement', lambda c: c[8].update(uuid_after='GPU-bbb')),
                ('a training process after one measurement', lambda c: c[9].update(training_after=['701 python ./train.py'])),
                ('a training process before one measurement', lambda c: c[2].update(training_before=['702 bash qa33_driver.sh'])),
                ('one check missing', lambda c: c.pop(4)),
                ('two checks swapped', lambda c: c.insert(0, c.pop(1))),
                ('a check without its UUID field', lambda c: c[3].pop('uuid_after')),
                # Codex BX3-03
                ('a check on GPU index 1', lambda c: c[4].update(gpu=1)),
                ('a check without its GPU index', lambda c: c[4].pop('gpu')),
                ('rc false instead of 0', lambda c: c[5].update(rc=False)),
                ('rc 0.0 instead of 0', lambda c: c[5].update(rc=0.0)),
                ('repeat true instead of 1 in a check', lambda c: c[10].update(repeat=True)),
                ('run 1 instead of true', lambda c: c[6].update(run=1))):
    c2 = checks_ok()
    f(c2)
    eq(f'summary: {name} -> not registered', E.summarize(Mp, c2, [], 'abc', True, E.STEPS, E.WARMUP, 0, DEV)['registered'], False)
for name, kw in (('steps 50.0', dict(steps=50.0)), ('the summary GPU 99 (workers and checks 0)', dict(gpu=99)), ('GPU index as a string', dict(gpu='0'))):
    a_ = dict(M=Mp, checks=checks_ok(), log=[], sha='abc', code=True, steps=E.STEPS, warmup=E.WARMUP, gpu=0, dev=DEV)
    a_.update(kw)
    eq(f'summary: {name} -> not registered (Codex BX3-03)', E.summarize(**a_)['registered'], False)
M3 = copy.deepcopy(Mp)
M3['shd']['S2q'][2] = None
o3 = E.summarize(M3, checks_ok(), [], 'abc', True, E.STEPS, E.WARMUP, 0, DEV)
eq('summary: one measurement missing -> incomplete, not registered, no ratios', (o3['complete'], o3['registered'], o3['labels'], 'ratios' in o3),
   (False, False, None, False))
M4 = copy.deepcopy(Mp)
M4['shd']['S2'][1]['params'] = 7
eq('summary: inconsistent -> not registered', E.summarize(M4, checks_ok(), [], 'abc', True, E.STEPS, E.WARMUP, 0, DEV)['registered'], False)
# ---- --verify on a planted attempt folder (written as main writes it)
import json  # noqa: E402
import shutil  # noqa: E402


def write_attempt(d, o):
    os.makedirs(os.path.join(d, 'workers'))
    for t in E.MODELS:
        for m in E.MODELS[t]:
            for i in range(E.REPEATS):
                json.dump(o['measurements'][t][m][i], open(os.path.join(d, 'workers', f'{t}_{m}_{i}.json'), 'w'))
    with open(os.path.join(d, 'measurements.jsonl'), 'w') as f:
        for c in o['idle_checks']:
            f.write(json.dumps(dict(c, result=o['measurements'][c['task']][c['model']][c['repeat']])) + '\n')
    json.dump(o, open(os.path.join(d, E.OUT_NAME), 'w'), indent=1, allow_nan=False)


A0 = os.path.join(D, 'att0')
write_attempt(A0, o)
eq('verify: the planted registered attempt', E.verify(A0, 'abc', code_check=False)['labels']['E2']['shd']['train_step_s'], 'lower')


def tamper(name, fn, sha='abc'):
    d = os.path.join(D, 'att_' + str(len(PASS) + len(FAIL)))
    shutil.copytree(A0, d)
    fn(d)
    try:
        E.verify(d, sha, code_check=False)
        FAIL.append(f'verify: {name}: no stop')
    except E.Stop as e:
        PASS.append(f'verify: {name}: stop ({str(e)[:70]})')


def edit_json(d, f):
    p = os.path.join(d, E.OUT_NAME)
    x = json.load(open(p))
    f(x)
    json.dump(x, open(p, 'w'))


def edit_jsonl(d, k, f):
    p = os.path.join(d, 'measurements.jsonl')
    L = [json.loads(x) for x in open(p)]
    f(L[k])
    open(p, 'w').write(''.join(json.dumps(x) + '\n' for x in L))


def edit_worker(d, n, f):
    p = os.path.join(d, 'workers', n)
    x = json.load(open(p))
    f(x)
    json.dump(x, open(p, 'w'))


def all_three(d, t, m, i, f):
    """the same change in the summary table, the worker file and the measurement log (a consistent forgery)"""
    edit_json(d, lambda x: f(x['measurements'][t][m][i]))
    edit_worker(d, f'{t}_{m}_{i}.json', f)
    k = [(c['task'], c['model'], c['repeat']) for c in json.load(open(os.path.join(d, E.OUT_NAME)))['idle_checks']].index((t, m, i))
    edit_jsonl(d, k, lambda x: f(x['result']))


tamper('another sha', lambda d: None, sha='abd')
tamper('registered false', lambda d: edit_json(d, lambda x: x.update(registered=False)))
tamper('a label changed', lambda d: edit_json(d, lambda x: x['labels']['E1']['shd'].update(infer_s='lower')))
tamper('a ratio changed', lambda d: edit_json(d, lambda x: x['ratios']['E1']['shd']['infer_s'].__setitem__(0, 0.5)))
tamper('a measurement changed (worker file kept)', lambda d: edit_json(d, lambda x: x['measurements']['shd']['F'][0].update(infer_s=9.)))
tamper('a worker file removed', lambda d: os.remove(os.path.join(d, 'workers', 'mitbih_S2_1.json')))
tamper('the measurement log cut', lambda d: open(os.path.join(d, 'measurements.jsonl'), 'w').writelines(open(os.path.join(A0, 'measurements.jsonl')).readlines()[:-1]))
tamper('an idle check failed', lambda d: edit_json(d, lambda x: x['idle_checks'][3].update(after=False)))
tamper('idle checks in another order', lambda d: edit_json(d, lambda x: x.update(idle_checks=x['idle_checks'][::-1])))
tamper('steps 5', lambda d: edit_json(d, lambda x: x.update(steps=5)))
tamper('a non-positive metric', lambda d: edit_json(d, lambda x: x['measurements']['shd']['F'][0].update(train_peak_bytes=0)))
tamper('a batch differs (table + worker file + log)', lambda d: all_three(d, 'shd', 'F', 0, lambda r: r.update(y_sha256='2' * 64)))
tamper('a model missing', lambda d: edit_json(d, lambda x: x['measurements']['mitbih'].pop('Q1')))
tamper('the decision file missing', lambda d: os.remove(os.path.join(d, E.OUT_NAME)))
# Codex BX2-02: the log is the source; the summary's own flags and checks are recomputed, not trusted
tamper('the log says after = false, the summary true', lambda d: edit_jsonl(d, 6, lambda x: x.update(after=False)))
tamper('the log says before = false, the summary true', lambda d: edit_jsonl(d, 0, lambda x: x.update(before=False)))
tamper('the log says rc 1, the summary 0', lambda d: edit_jsonl(d, 11, lambda x: x.update(rc=1)))
tamper('the log says run = false, the summary true', lambda d: edit_jsonl(d, 12, lambda x: x.update(run=False)))
tamper('the log has another UUID after a measurement', lambda d: edit_jsonl(d, 13, lambda x: x.update(uuid_after='GPU-bbb')))
tamper('the log has a training process after a measurement', lambda d: edit_jsonl(d, 14, lambda x: x.update(training_after=['1 python ./train.py'])))
tamper('a log line that is not json', lambda d: open(os.path.join(d, 'measurements.jsonl'), 'a').write('{x\n'))
tamper('a log line with an extra field', lambda d: edit_jsonl(d, 2, lambda x: x.update(note='x')))
tamper('a log result differs from its worker file', lambda d: edit_jsonl(d, 3, lambda x: x['result'].update(infer_s=7.)))
tamper('an extra worker file', lambda d: json.dump({}, open(os.path.join(d, 'workers', 'shd_S2_3.json'), 'w')))
tamper('the summary flag idle_checks_passed tampered (log has a failed check)', lambda d: (edit_jsonl(d, 6, lambda x: x.update(after=False)),
                                                                                         edit_json(d, lambda x: x['idle_checks'][6].update(after=False))))
tamper('the summary complete flag tampered', lambda d: edit_json(d, lambda x: x.update(complete='yes')))
tamper('the summary batch field tampered', lambda d: edit_json(d, lambda x: x['batch'].update(shd=64)))
tamper('the summary consistency field tampered', lambda d: edit_json(d, lambda x: x.update(consistency_problems=['x'])))
tamper('the summary idle checks field replaced by a passing copy while the log has a failed check', lambda d: edit_jsonl(d, 9, lambda x: x.update(after=False, after_detail='busy')))
tamper('the summary protocol flag tampered with steps 5 in the log', lambda d: edit_json(d, lambda x: x.update(registered_protocol=True, steps=5)))
tamper('the BX2 fixture written consistently (table, workers, log)', lambda d: [all_three(d, t, m, i, lambda r, t=t, m=m, i=i: r.update(
    bx2_fixture()[t][m][i])) for t in E.MODELS for m in E.MODELS[t] for i in range(3)])
tamper('a worker result with another model name (table, worker, log)', lambda d: all_three(d, 'shd', 'S2', 1, lambda r: r.update(model='S2q')))
tamper('an extra field in the summary', lambda d: edit_json(d, lambda x: x.update(note='x')))
# Codex BX3-03: types and the GPU index from the records; BX3-01: an events file
tamper('the summary GPU index 99', lambda d: edit_json(d, lambda x: x.update(gpu=99)))
tamper('the summary complete flag 1 instead of true', lambda d: edit_json(d, lambda x: x.update(complete=1)))
tamper('the summary registered flag 1 instead of true', lambda d: edit_json(d, lambda x: x.update(registered=1)))
tamper('the summary steps 50.0', lambda d: edit_json(d, lambda x: x.update(steps=50.0)))
tamper('the log says rc false (the summary 0)', lambda d: edit_jsonl(d, 4, lambda x: x.update(rc=False)))
tamper('the log says repeat true for 1', lambda d: edit_jsonl(d, 9, lambda x: x.update(repeat=True)))
tamper('the log check on GPU 2', lambda d: edit_jsonl(d, 7, lambda x: x.update(gpu=2)))
tamper('a worker that ran 3 steps (table, worker, log)', lambda d: all_three(d, 'shd', 'S2', 0, lambda r: r.update(steps=3)))
tamper('an events file in the attempt', lambda d: open(os.path.join(d, E.EVENTS), 'w').write('{}\n'))
tamper('an events file that is a link', lambda d: os.symlink('/nonexistent', os.path.join(d, E.EVENTS)))
# ---- Codex BX3-01: main() with planted idle checks (no GPU): a training process = its own event and STOP; a busy GPU = no event
import types  # noqa: E402
SAVE = (E.gpu_uuid, E.runner_argv, E.idle, E.all_apps, E.subprocess.run, E.SETTLE)


def run_main(name, seq, worker_ok=True):
    """main() on a planted host: seq = the idle() results in call order (the last one repeats)"""
    d = os.path.join(D, 'main_' + name)
    calls = []

    def fidle(gpu, smi='nvidia-smi', uuid=None, procs=None):
        calls.append(gpu)
        return seq[min(len(calls), len(seq)) - 1]

    def frun(cmd, **k):
        wo = cmd[cmd.index('--wout') + 1]
        t, m, i = cmd[cmd.index('--task') + 1], cmd[cmd.index('--model') + 1], int(cmd[cmd.index('--repeat') + 1])
        if worker_ok:
            json.dump(wres(t, m, i, (1., 100, 1., 100)), open(wo, 'w'))
        return types.SimpleNamespace(returncode=0, stderr='')
    E.gpu_uuid, E.runner_argv, E.idle, E.all_apps, E.subprocess.run, E.SETTLE = (lambda g: DEV), (lambda p, t, c: []), fidle, (lambda: []), frun, 0
    try:
        E.main(['--sha', 'abc', '--out', d, '--gpu', '0', '--wait', '0', '--no-code-check'])
        r = 'returned'
    except E.Stop as e:
        r = 'stop: ' + str(e)[:60]
    except SystemExit as e:
        r = f'exit {e.code}'
    finally:
        E.gpu_uuid, E.runner_argv, E.idle, E.all_apps, E.subprocess.run, E.SETTLE = SAVE
    rd = lambda f: [json.loads(x) for x in open(os.path.join(d, f))] if os.path.exists(os.path.join(d, f)) else None
    return r, rd(E.EVENTS), rd('measurements.jsonl')


TR = ['701 python ./train.py --seed 1']
r, ev, ml = run_main('tr_before', [(False, 'training process alive', 'GPU-aaa', TR)])
eq('BX3-01: a training process while waiting before the 1st measurement -> STOP, 1 event (before), nothing measured',
   (r.startswith('stop'), len(ev or []), (ev or [{}])[0].get('check', '')[:6], (ev or [{}])[0].get('rule'), ml), (True, 1, 'before', 'STOP', None))
r, ev, ml = run_main('tr_after', [(True, 'idle', 'GPU-aaa', []), (False, 'training process alive', 'GPU-aaa', TR)])
eq('BX3-01: a training process right after the 1st measurement -> its check logged, 1 event (after), STOP',
   (r.startswith('stop'), len(ev or []), (ev or [{}])[0].get('check'), len(ml or []), (ml or [{}])[0].get('training_after')),
   (True, 1, 'after the measurement', 1, TR))
r, ev, ml = run_main('busy', [(False, 'GPU busy (1 compute process)', 'GPU-aaa', [])])
eq('BX3-01: a busy GPU without a training process -> no event, every measurement not run, not registered (exit 3)',
   (r, ev, len(ml or []), all(x['run'] is False for x in ml or [])), ('exit 3', None, 24, True))
r, ev, ml = run_main('ok', [(True, 'idle', 'GPU-aaa', [])])
oo = json.load(open(os.path.join(D, 'main_ok', E.OUT_NAME)))
eq('main() on an idle planted host (--no-code-check): no event, 24 checks with gpu 0, complete / idle / protocol / consistent; not '
   'registered only for the skipped code check (exit 3)', (r, ev, len(ml or []), all(E.same(x['gpu'], 0) for x in ml or []), oo['complete'],
   oo['idle_checks_passed'], oo['registered_protocol'], oo['consistency_problems'], oo['code_checked']), ('exit 3', None, 24, True, True, True,
   True, [], False))
# ---- the official call form (Codex BX-01): python -I -B from another folder imports the sibling judge
import subprocess  # noqa: E402
env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
p = subprocess.run([sys.executable, '-I', '-B', os.path.join(HERE, 'qa35_efficiency.py'), '--verify', A0, '--sha', 'abc', '--no-code-check'],
                   cwd='/', env=env, capture_output=True, text=True)
eq('python -I -B --verify --no-code-check from / : exit 0, VERIFIED', (p.returncode, p.stdout.startswith('VERIFIED:')), (0, True))
p = subprocess.run([sys.executable, '-I', '-B', os.path.join(HERE, 'qa35_efficiency.py'), '--verify', A0, '--sha', 'abc'], cwd='/', env=env,
                   capture_output=True, text=True)
eq('python -I -B --verify from / with the code check: sha abc is not the registered code (exit 2, no import error)',
   (p.returncode, 'code check failed' in p.stdout, 'ModuleNotFoundError' in p.stdout + p.stderr), (2, True, False))
p = subprocess.run([sys.executable, '-I', '-B', os.path.join(HERE, 'qa35_efficiency.py'), '--sha', '0' * 40, '--out', os.path.join(D, 'o1')],
                   cwd='/', env=env, capture_output=True, text=True)
eq('python -I -B measurement from / : the judge imports, the code check refuses a non-HEAD sha (exit 2, no import error)',
   (p.returncode, 'code check failed' in p.stdout, 'ModuleNotFoundError' in p.stdout + p.stderr), (2, True, False))
os.makedirs(os.path.join(D, 'o2', 'x'))
p = subprocess.run([sys.executable, '-I', '-B', os.path.join(HERE, 'qa35_efficiency.py'), '--sha', '0' * 40, '--out', os.path.join(D, 'o2'),
                    '--no-code-check'], cwd='/', env=env, capture_output=True, text=True)
eq('a non-empty attempt folder is refused (exit 2)', (p.returncode, 'not an empty folder' in p.stdout), (2, True))
p = subprocess.run([sys.executable, '-I', '-B', os.path.join(HERE, 'qa35_efficiency.py'), '--host-training'], cwd='/', env=env,
                   capture_output=True, text=True)
tr = [x for x in p.stdout.splitlines() if x.strip() and x != 'no training process alive']
eq(f'--host-training from / : exit 1 iff training processes are listed (here {len(tr)}: the live host)', p.returncode, 1 if tr else 0)
# Codex BX2-07: the runner environment is not inherited by the runner calls
eq('RUNNER_ENV holds CAUSAL, HT, PE, SUITE, RES, LOG, COND, EPOCHS, THREADS', all(k in E.RUNNER_ENV for k in
   ('CAUSAL', 'HT', 'PE', 'SUITE', 'RES', 'LOG', 'COND', 'EPOCHS', 'THREADS', 'LR', 'BS', 'WD')), True)
print('\n'.join('FAIL ' + x for x in FAIL))
print(f'{len(PASS)} PASS, {len(FAIL)} FAIL')
sys.exit(1 if FAIL else 0)
