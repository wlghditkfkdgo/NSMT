"""MODI 2026-12-24 (qa35 / E37; to be pre-registered in docs/MODI_PROJECT_LOG.md): the time + memory measurement of the dendrite
proposal stage 2 (user request "(가) + query에 spike 넣지 않음 ... (왜? : 시간 + 메모리 측면에서)"). Nothing is trained to a result here:
every measured model is built by its own trainer exactly as the registered runner line builds it (the runner is called with a fake
python to get the trainer argv; the trainer runs up to its optimizer, make_adamw, and stops before the scheduler), then timed on one
real training batch of the trainer's batch size.
Models per task: F (pop LIF (na), as trained: SHD with the linear recurrence --neo_linrec 1, MIT-BIH without), Q1 (qa31 branch-state
query, soma kept; SHD with the linear recurrence), S2 (soma-free, graded query; sequential loop) and S2q (S2 + query LIF).
Registered comparisons (A / B ratios of S2 to the other model): E1 S2 vs S2q (the user's stated reason: no query spike), E2 S2 vs F,
E3 S2 vs Q1; metrics: training step time (the trainer's own per-batch step: MIT-BIH train.train_one_epoch, SHD
train_shd_qa30.train_epoch, on a list of copies of the batch; mean over the timed steps), peak GPU memory of the training steps
(torch.cuda.max_memory_allocated after the warm-up), inference time (eval mode, train_mode 'testing', no_grad, reset_net before and
after each forward; mean) and peak inference memory (measured first, before any optimizer state exists).
Protocol: one fresh subprocess per (task, model, repeat); REPEATS = 3 repeats: the registered order, its reverse, the order rotated by
half (ORDERS: every pair of models of a task runs in both orders; Codex BX-11); WARMUP = 10 warm-up and STEPS = 50 timed steps /
forwards; one physical GPU, fixed by its UUID (CUDA_VISIBLE_DEVICES = the UUID; the worker's device name and memory = nvidia-smi's for
that UUID; Codex BX-04); OMP_NUM_THREADS = 4 (the runners' default); seed 42; the batch = the first trainer-batch-size items of a fixed
permutation (torch.Generator seed 42) of the trainer's own training set, collated by its loader (sha256 of x / y, shapes, dtypes: the same
for every model and repeat of a task; checked); the trainer's own criterion (captured at make_adamw: MIT-BIH the class-weighted CE, SHD
the plain CE) and its own optimizer (AdamW at the initial LR, before any scheduler step); an idle check right before (waiting up to --wait
s; a measurement whose GPU never became idle is NOT run and the attempt is incomplete) and right after each measurement (nvidia-smi: no
compute process and utilization <= IDLE_UTIL % on that GPU; fail-closed). Every worker result is written into <out>/workers/ as it
finishes, each measurement (run, failed or skipped) into <out>/measurements.jsonl (an interrupted attempt keeps its numbers).
Label per comparison, task and metric (registered): 'lower' if the S2 / B ratio <= 0.95 in every repeat, 'higher' if >= 1.05 in every
repeat, else 'similar' (= no consistent 5 % difference in that direction; every ratio is reported). A measurement is registered only
with the code check (--sha = the tag commit = HEAD, tracked code clean, code = BASE_SHA + the registered change;
summarize_qa35_mitbih.registered_code), the registered protocol values, every measurement run with both idle checks passed, the same
batch per task and the same parameter count per model in every repeat, the worker device = the UUID's GPU; otherwise the numbers are
written with registered = false and no label, and the exit code is 3. --verify <out> re-checks a written attempt (structure, protocol,
idle checks, finite positive metrics, the worker files = the table, batch / parameter / device consistency) and recomputes every ratio
and label (summarize_qa35.py and the driver's EFF mode use it). The official reading = the first attempt the driver marks official
(scripts/qa35_driver.sh eff; Codex BX-02).
Codex BX2 (fixed before any result): every worker result carries its task / model / repeat (= its file name and table place) and must
hold the REGISTERED batch (MIT-BIH 512 x [1, 187], SHD 32 x [700, 100]; float32 / int64; the sha256 of x and y = the values of the two
unregistered runs of 12-24, which agreed), the registered parameter count of its model and LR of its task, the registered GPU type and
torch build, and the UUID of the fixed GPU (nvidia-smi's GPU of the worker's own process; BX2-01 / BX2-09); every idle check compares
the UUID nvidia-smi gives for the GPU index with the fixed one and records it (BX2-09) and finds no training process of this user alive
on the host (a python train*.py or a bash qa<N>*_driver.sh; this process and its ancestors excluded; BX2-05); --verify rebuilds the 24
measurements and their checks from measurements.jsonl and the worker files, recomputes the whole summary (complete, idle checks,
protocol, batch, consistency, ratios, labels) and requires it to equal the written one (BX2-02); --host-training lists the training
processes (exit 0 = none, 1 = some; the driver's EFF mode refuses before and after the attempt).
Codex BX3 (fixed before any result): a training process of this user seen at any idle check (while waiting before a measurement or
right after it) is recorded as its own event in <out>/events.jsonl (separate from a busy GPU) and STOPS the attempt at once (exit 2;
the rule: no waiting for it to end; BX3-01); every worker result records the steps, warm-up and GPU index it actually used and every
idle check its GPU index, so the protocol and the GPU are checked from the records, not from the summary (BX3-03); flags and integers
are type-checked (true is not 1; BX3-03), the recomputed summary must equal the written one as canonical JSON (types included), and
a registered attempt holds no events.jsonl.
Interpretation (registered; Codex BX-08): E1 S2 / S2q is the primary comparison of the user's stated reason (the query without spikes);
E2 (S2 / F, against the reference) and E3 (S2 / Q1, the architecture at the same query form) are supporting. "Time and memory both
lower" is said for a task and an execution kind (training or inference) only when its time and its peak are both 'lower'; otherwise each
metric is reported on its own. No combined efficiency label is drawn.
The host load (1 / 5 / 15 min) and the compute processes on every GPU before and after each measurement are recorded, not judged.
Limits: a fixed-batch microbenchmark of freshly initialised models on one GPU type with this software stack (no data loading, no
scheduler step, no trained weights); E2 / E3 are implementation-cost comparisons in both tasks (SHD F / Q1 run the linear recurrence
--neo_linrec 1 as trained, MIT-BIH F / Q1 the history path that re-sums past increments; S2 runs a sequential Euler loop; Codex BX-10);
torch.cuda.max_memory_allocated is the PyTorch allocated peak of the process (not the reserved or whole-GPU memory); the memd query
source is materialised T_h times before the query projection (model.py, about 132 MiB for MIT-BIH S2 at batch 512); not a
neuromorphic-hardware or energy measurement.
usage (classification folder; DATA = the MIT-BIH data folder):
  python qa35_efficiency.py --sha S --out O [--gpu 0] [--wait 0] [--no-code-check]      (exit 0 = registered, 3 = written, not registered)
  python qa35_efficiency.py --verify O --sha S [--no-code-check]                            (exit 0 = a registered attempt re-checked)
  python qa35_efficiency.py --host-training                                                 (exit 0 = no training process alive)
"""
import argparse
import glob
import json
import math
import os
import pickle
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:                                              # Codex BX-01: python -I does not add the script folder
    sys.path.insert(0, HERE)
REPEATS, WARMUP, STEPS = 3, 10, 50
THREADS = '4'                                                         # OMP_NUM_THREADS of the runners (THREADS default)
IDLE_UTIL = 5
SETTLE = 5                                                           # seconds between a measurement and its after-check
LO, HI = 0.95, 1.05
MODELS = {'mitbih': {'F': 'rd_pop_lif_memd', 'Q1': 'rd_pop_lif_memd_q1', 'S2': 'rd_pop_lif_memd_dend', 'S2q': 'rd_pop_lif_memd_dendq'},
          'shd': {'F': 'F', 'Q1': 'Q1', 'S2': 'S2', 'S2q': 'S2q'}}
COMP = (('E1', 'S2', 'S2q'), ('E2', 'S2', 'F'), ('E3', 'S2', 'Q1'))
METRICS = ('train_step_s', 'train_peak_bytes', 'infer_s', 'infer_peak_bytes')
OUT_NAME = 'qa35-efficiency.json'
OFFICIAL = 'OFFICIAL'                                                 # the driver's marker of the official attempt
BATCH_KEYS = ('batch', 'x_sha256', 'y_sha256', 'x_shape', 'y_shape', 'x_dtype', 'y_dtype')
# Codex BX2-01 / BX2-09: the registered batch, parameter counts, LR, GPU type and torch build (the batch sha256 = the values of the
# unregistered smoke2 (12:40) and rehearsal (12:50) runs of 12-24, identical in all their measurements)
REG_BATCH = {'mitbih': dict(batch=512, x_shape=[512, 1, 187], y_shape=[512], x_dtype='torch.float32', y_dtype='torch.int64',
                            x_sha256='03874bbf5ddca6b39e444907060245ed16954dca3615ddef7d0be3dc9e4cfb62',
                            y_sha256='934295dc73a2cfe73b60c80580648803f482673586b7fb167b96eaecbce10a9d'),
             'shd': dict(batch=32, x_shape=[32, 700, 100], y_shape=[32], x_dtype='torch.float32', y_dtype='torch.int64',
                         x_sha256='21bd62736efdc3394212cc64dc24041e7f1f946583c3fa9ec0d7387fc4864d27',
                         y_sha256='efc129af201ec75a04987efea14501e891dc6c2f8ff0ac703b09bd1f7f2e4a17')}
REG_PARAMS = {'mitbih': {'F': 1083264, 'Q1': 1673088, 'S2': 1673088, 'S2q': 1673088},
              'shd': {'F': 390144, 'Q1': 455680, 'S2': 455680, 'S2q': 455680}}         # requires_grad parameters of the whole model
REG_LR = {'mitbih': [0.01, 0.01], 'shd': [0.001, 0.001]}                              # the optimizer's groups before any scheduler step
REG_GPU, REG_TORCH = 'NVIDIA RTX A6000', '1.12.0+cu113'
HEX64 = re.compile(r'[0-9a-f]{64}')
RUNWT = '/dev/shm/claude_scratch_29521dc8/wt-qa35run/NSMT'            # Codex BX2-05 / BX3-05: the registered worktree (= qa35_driver.sh)
EVENTS = 'events.jsonl'                                                # Codex BX3-01: training processes seen during an attempt
STATUS = 'DRIVER_STATUS'                                               # Codex BX3-07: the driver's stage / rc of an attempt that ended without the marker
# the training processes that must not be alive during the official attempt (Codex BX2-05): this user's python train*.py and bash
# qa<N>*_driver.sh (qa33's and qa35's drivers and trainers included); this process and its ancestors are excluded
TRAIN_PAT = re.compile(r'(^|[\s/])train[\w.-]*\.py(\s|$)')
DRIVER_PAT = re.compile(r'(^|[\s/])qa\d+[a-z0-9]*_driver\.sh(\s|$)')
# the runner environment a registered line must not inherit (= the driver's unset list + qa33's HT / CAUSAL; Codex BX2-07)
RUNNER_ENV = ('ALPHA', 'ASM', 'AUXS', 'BS', 'CAUSAL', 'COND', 'CX', 'DHLR', 'DHTAU', 'DROP', 'DS', 'E', 'EMB', 'EPOCHS', 'FDE', 'H', 'HEAD',
              'HRANK', 'HT', 'HWD', 'KDW', 'LAYERS', 'LOG', 'LPAD', 'LR', 'LRF', 'M', 'MEM', 'ML', 'N', 'NEO_TAU', 'PATCH', 'PATIENCE', 'PE',
              'PEFF', 'PL', 'POP_TAUS', 'PT', 'RB', 'RES', 'RX', 'S', 'SEQ', 'SHA', 'STRIDE', 'SUITE', 'T', 'TAULR', 'TG', 'THREADS', 'TL',
              'TS', 'TX', 'VAL', 'VPE', 'WD', 'WDX', 'WU')


def orders():
    """the measurement order of each repeat: registered, reversed, rotated by half (every pair of a task in both orders)"""
    o = [(t, m) for t in MODELS for m in MODELS[t]]
    h = len(o) // 2
    return [o, o[::-1], o[h:] + o[:h]]


class Stop(Exception):
    pass


def stop(msg):
    raise Stop(msg)


def same(a, b):
    """Codex BX3-03: equality with the JSON types (True is not 1, 1.0 is not 1)"""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


# ---------------------------------------------------------------- the registered rule (pure; tested in test_qa35_efficiency.py)
def label(ratios):
    """'lower' if every repeat's S2 / B ratio <= LO, 'higher' if every one >= HI, else 'similar'"""
    if not ratios or any(not (r > 0) for r in ratios):
        stop(f'ratios {ratios}')
    return 'lower' if all(r <= LO for r in ratios) else 'higher' if all(r >= HI for r in ratios) else 'similar'


def labels(M):
    """M[task][model][repeat] = {metric: value} -> ratios and labels per comparison / task / metric"""
    out, rat = {}, {}
    for e, a, b in COMP:
        out[e], rat[e] = {}, {}
        for t in MODELS:
            out[e][t], rat[e][t] = {}, {}
            for k in METRICS:
                r = [M[t][a][i][k] / M[t][b][i][k] for i in range(REPEATS)]
                rat[e][t][k] = r
                out[e][t][k] = label(r)
    return out, rat


def gpu_uuid(gpu, smi='nvidia-smi'):
    """(uuid, name, memory.total MiB) of the physical GPU index gpu (nvidia-smi); None if not found"""
    q = subprocess.run([smi, '--query-gpu=index,uuid,name,memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True)
    if q.returncode != 0:
        return None
    g = [[x.strip() for x in ln.split(',')] for ln in q.stdout.strip().splitlines() if ln.split(',')[0].strip() == str(gpu)]
    return tuple(g[0][1:4]) if len(g) == 1 and len(g[0]) == 4 else None


def all_apps(smi='nvidia-smi'):
    """compute processes on every GPU (recorded, not judged)"""
    a = subprocess.run([smi, '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'], capture_output=True, text=True)
    return a.stdout.strip().splitlines() if a.returncode == 0 else [f'nvidia-smi failed ({a.returncode})']


def procs_now():
    """(pid, ppid, uid, command line) of every readable process (/proc)"""
    out = []
    for p in os.listdir('/proc'):
        if not p.isdigit():
            continue
        try:
            with open(f'/proc/{p}/cmdline', 'rb') as f:
                a = f.read().replace(b'\0', b' ').decode(errors='replace').strip()
            with open(f'/proc/{p}/stat') as f:
                ppid = int(f.read().rsplit(')', 1)[1].split()[1])
            uid = os.stat(f'/proc/{p}').st_uid
        except (OSError, ValueError, IndexError):
            continue
        if a:
            out.append((int(p), ppid, uid, a))
    return out


def host_training(procs=None, me=None, uid=None):
    """Codex BX2-05: the training processes of this user alive on the host: a python process running a train*.py script (train.py,
    train_shd_qa30.py, ...) or a bash / sh process running a qa<N>*_driver.sh; this process and its ancestors (the EFF driver and its
    shell) excluded -> ['<pid> <command line>', ...] (empty = none)"""
    procs = procs_now() if procs is None else procs
    me = os.getpid() if me is None else me
    uid = os.getuid() if uid is None else uid
    pp = {p: q for p, q, _, _ in procs}
    anc, x = set(), me
    while x and x not in anc:
        anc.add(x)
        x = pp.get(x, 0)
    hit = []
    for p, _, u, a in procs:
        w = a.split()
        if p in anc or u != uid or not w:
            continue
        exe = os.path.basename(w[0])
        if (exe.startswith('python') and TRAIN_PAT.search(a)) or (exe in ('bash', 'sh') and DRIVER_PAT.search(a)):
            hit.append(f'{p} {a[:160]}')
    return hit


def pid_gpus(pid, smi='nvidia-smi'):
    """the GPU UUIDs nvidia-smi lists for a process (its CUDA contexts); None if nvidia-smi fails"""
    a = subprocess.run([smi, '--query-compute-apps=pid,gpu_uuid', '--format=csv,noheader,nounits'], capture_output=True, text=True)
    if a.returncode != 0:
        return None
    return sorted({ln.split(',')[1].strip() for ln in a.stdout.splitlines() if ln.count(',') == 1 and ln.split(',')[0].strip() == str(pid)})


def idle(gpu, smi='nvidia-smi', uuid=None, procs=None):
    """(idle?, detail, the UUID of the GPU index, the training processes on the host): no compute process and utilization <= IDLE_UTIL %
    on the physical GPU index gpu, that index still the fixed UUID (Codex BX2-09), no training process of this user alive (BX2-05)"""
    tr = host_training(procs)
    q = subprocess.run([smi, '--query-gpu=index,uuid,utilization.gpu,memory.used', '--format=csv,noheader,nounits'],
                       capture_output=True, text=True)
    a = subprocess.run([smi, '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'],
                       capture_output=True, text=True)
    if q.returncode != 0 or a.returncode != 0:
        return False, f'nvidia-smi failed ({q.returncode} / {a.returncode})', None, tr
    rows = [[x.strip() for x in ln.split(',')] for ln in q.stdout.strip().splitlines() if ln.strip()]
    g = [r for r in rows if r[0] == str(gpu)]
    if len(g) != 1 or len(g[0]) != 4:
        return False, f'GPU {gpu} not found in {rows}', None, tr
    uid_, util, mem = g[0][1], g[0][2], g[0][3]
    apps = [ln for ln in a.stdout.strip().splitlines() if ln.strip() and ln.split(',')[0].strip() == uid_]
    try:
        u = float(util)
    except ValueError:
        return False, f'utilization {util!r}', uid_, tr
    ok = not apps and u <= IDLE_UTIL and (uuid is None or uid_ == uuid) and not tr
    return ok, (f'GPU {gpu} ({uid_}{"" if uuid is None or uid_ == uuid else ", NOT the fixed " + uuid}): utilization {util} %, memory used '
                f'{mem} MiB, compute processes {len(apps)}; training processes on the host {len(tr)}'), uid_, tr


# ---------------------------------------------------------------- trainer argv from the registered runner lines
def runner_argv(priv, task, cond):
    """the python argv a registered runner line gives (fake python; RES / LOG in the private folder; the runner's own checks run)"""
    fb = os.path.join(priv, 'fakebin')
    os.makedirs(fb, exist_ok=True)
    fp = os.path.join(fb, 'python')
    if not os.path.exists(fp):
        open(fp, 'w').write('#!/usr/bin/env bash\necho "ARGV $*"\nexit 1\n')
        os.chmod(fp, 0o755)
    rr = os.path.join(priv, 'runner', task, cond)
    os.makedirs(rr)
    e = {k: v for k, v in os.environ.items() if k not in RUNNER_ENV}     # Codex BX2-07: no inherited runner variable (CAUSAL, HT, ...)
    e.update(PY=fp, RES=os.path.join(rr, 'res'), LOG=os.path.join(rr, 'log'), COND=cond)
    e['SUITE'] = f'flif-v1-{task}-qa35-eff'                       # S2 / S2q need a suite of their own (the folders are private)
    nsmt = os.path.realpath(os.path.join(HERE, '..', '..'))
    sc = os.path.join('nsmt_flif_v1', 'classification', 'scripts', 'run_mitbih4.sh' if task == 'mitbih' else 'run_shd_qa30.sh')
    p = subprocess.run(['bash', sc, '42', '0'], cwd=nsmt, env=e, capture_output=True, text=True)
    lines = [ln for f in glob.glob(os.path.join(rr, 'log', '*.stdout')) for ln in open(f) if ln.startswith('ARGV ')]
    if len(lines) != 1:
        stop(f'runner {task} {cond}: no single ARGV line (rc {p.returncode}: {p.stdout[-300:]} {p.stderr[-300:]})')
    argv = shlex.split(lines[0][5:])
    if argv[0] != ('./train.py' if task == 'mitbih' else './train_shd_qa30.py'):
        stop(f'runner {task} {cond}: not a trainer call ({argv[0]})')
    return argv[1:]


# ---------------------------------------------------------------- one measurement (a fresh process)
class _Built(Exception):
    pass


def worker(task, model_name, repeat, argv, out, warmup, steps, gpu_index):
    import hashlib
    import numpy as np
    import torch
    from spikingjelly.clock_driven import functional
    os.chdir(HERE)
    script = 'train.py' if task == 'mitbih' else 'train_shd_qa30.py'
    sys.argv = [script] + argv
    mod = __import__(script[:-3])
    got = {}
    M = mod.make_adamw

    def mwrap(model, *a, **k):
        got['model'] = model
        got['opt'] = M(model, *a, **k)
        got['criterion'] = sys._getframe(1).f_locals.get('criterion')   # the trainer's own criterion (built before make_adamw)
        return got['opt']

    def swrap(*a, **k):
        raise _Built()
    mod.make_adamw, mod.get_scheduler = mwrap, swrap
    if task == 'mitbih':
        CL = mod.create_loader

        def clwrap(*a, **k):
            r = CL(*a, **k)
            if k.get('train', a[0] if a else True) and 'train' not in got:
                got['train'] = r[0][0] if isinstance(r[0], tuple) else r[0]      # --mitbih_val: (train, validation)
            return r
        mod.create_loader = clwrap
    else:
        SD, CM = mod.shd_data, mod.check_model

        def sdwrap():
            d = SD()
            got['data'] = d
            return d

        def cmwrap(args, model, cond, *a, **k):
            got['args'] = args
            return CM(args, model, cond, *a, **k)
        mod.shd_data, mod.check_model = sdwrap, cmwrap
    try:
        if task == 'mitbih':
            cfg = mod.parse_arguments()
            args = mod.Config()
            args.set_args(cfg)
            mod.set_random_seed(args.seed)
            got['args'] = args
            mod.train(args)
        else:
            mod.main()
    except _Built:
        pass
    model, opt, crit = got['model'], got['opt'], got['criterion']
    if not isinstance(crit, torch.nn.CrossEntropyLoss):
        stop(f'trainer criterion {type(crit).__name__} (want CrossEntropyLoss)')
    dev = next(model.parameters()).device
    if dev.type != 'cuda':
        stop(f'model on {dev}')
    # the batch: a fixed permutation (seed 42) of the trainer's own training set, the trainer batch size, its loader's collate
    if task == 'mitbih':
        dl = got['train']
        ds, bs, coll = dl.dataset, int(dl.batch_size), dl.collate_fn
    else:
        ds, bs = got['data']['train'], int(got['args'].batch_size)
        coll = torch.utils.data.dataloader.default_collate
    idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(42))[:bs].tolist()
    b = coll([ds[i] for i in idx])
    x = b[0].float().to(dev)
    y = (b[1].long().squeeze(-1) if task == 'mitbih' else b[1].long()).to(dev)
    ratio = float(got['args'].alpha) if task == 'mitbih' else None
    hx = hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest()
    hy = hashlib.sha256(y.detach().cpu().numpy().tobytes()).hexdigest()
    torch.cuda.synchronize()
    mode0 = model.train_mode

    def infer(n):
        model.eval(); model.train_mode = 'testing'
        with torch.no_grad():
            for _ in range(n):
                functional.reset_net(model)
                model(x)
                functional.reset_net(model)
        model.train_mode = mode0                       # Codex BX-12: restored (the trainer's step sets its own mode again)

    def train(n):
        batches = [(x, y)] * n
        if task == 'mitbih':
            mod.train_one_epoch(model, batches, crit, opt, ratio, dev)
        else:
            mod.train_epoch(model, batches, crit, opt, dev)
    pr = torch.cuda.get_device_properties(0)
    r = dict(task=task, model=model_name, repeat=int(repeat), batch=int(x.shape[0]), x_sha256=hx, y_sha256=hy, x_shape=list(x.shape), y_shape=list(y.shape),
             x_dtype=str(x.dtype), y_dtype=str(y.dtype), gpu=torch.cuda.get_device_name(0), gpu_total_mib=int(pr.total_memory // 2 ** 20),
             cuda_visible=os.environ.get('CUDA_VISIBLE_DEVICES'), torch=torch.__version__, omp=os.environ.get('OMP_NUM_THREADS'), threads=torch.get_num_threads(),
             params=sum(p.numel() for p in model.parameters() if p.requires_grad), lr=[float(g['lr']) for g in opt.param_groups],
             criterion_weighted=crit.weight is not None,
             steps=int(steps), warmup=int(warmup), gpu_index=int(gpu_index))       # Codex BX3-03: the loop counts used below, the GPU index
    infer(warmup)                                        # inference first: no optimizer state allocated yet
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter(); infer(steps); torch.cuda.synchronize()
    r['infer_s'] = (time.perf_counter() - t0) / steps
    r['infer_peak_bytes'] = int(torch.cuda.max_memory_allocated())
    train(warmup)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter(); train(steps); torch.cuda.synchronize()
    r['train_step_s'] = (time.perf_counter() - t0) / steps
    r['train_peak_bytes'] = int(torch.cuda.max_memory_allocated())
    r['device_uuids'] = pid_gpus(os.getpid())            # Codex BX2-09: the GPU of this process's CUDA context (nvidia-smi)
    if not all(np.isfinite(r[k]) and r[k] > 0 for k in METRICS):
        stop(f'non-positive measurement {r}')
    json.dump(r, open(out, 'w'))


# ---------------------------------------------------------------- the attempt's consistency rules (pure; used by main and verify)
def meas_problems(r, t, m, i, dev, steps=STEPS, warmup=WARMUP, gpu=None):
    """Codex BX2-01 / BX2-09: one worker result against the registration: its task / model / repeat = its place (t, m, i); the
    registered batch of t (size, shapes with the batch as the first axis, dtypes, sha256 of x and y in the sha256 hex form and = the
    registered values), the registered parameter count of (t, m) and LR of t, the registered GPU type and torch build, the fixed UUID
    (CUDA_VISIBLE_DEVICES = the UUID = the only GPU nvidia-smi lists for the worker process), OMP_NUM_THREADS 4 and 4 torch threads.
    Codex BX3-03: the steps / warm-up / GPU index the worker used = the attempt's (steps, warmup, gpu); every comparison with the JSON
    types (same(); True is not 1), integer peaks"""
    if not isinstance(r, dict):
        return [f'{t} {m} repeat {i}: no result']
    w = f'{t} {m} repeat {i}'
    bad = []
    if not same([r.get('task'), r.get('model'), r.get('repeat')], [t, m, i]):
        bad.append(f"{w}: the result says {r.get('task')} {r.get('model')} repeat {r.get('repeat')}")
    rb = REG_BATCH[t]
    for k in BATCH_KEYS:
        if not same(r.get(k), rb[k]):
            bad.append(f'{w}: {k} {r.get(k)!r} (registered {rb[k]!r})')
    xs, ys = r.get('x_shape'), r.get('y_shape')
    if not (isinstance(xs, list) and isinstance(ys, list) and xs and ys == [r.get('batch')] and xs[0] == r.get('batch')):
        bad.append(f'{w}: shapes {xs} / {ys} do not hold the batch {r.get("batch")} as the first axis')
    for k in ('x_sha256', 'y_sha256'):
        if not (isinstance(r.get(k), str) and HEX64.fullmatch(r[k])):
            bad.append(f'{w}: {k} is not a sha256 hex digest')
    if not same(r.get('params'), REG_PARAMS[t][m]):
        bad.append(f"{w}: parameters {r.get('params')} (registered {REG_PARAMS[t][m]})")
    if not same(r.get('lr'), REG_LR[t]):
        bad.append(f"{w}: LR {r.get('lr')} (registered {REG_LR[t]})")
    if r.get('gpu') != REG_GPU or r.get('torch') != REG_TORCH:
        bad.append(f"{w}: GPU {r.get('gpu')} / torch {r.get('torch')} (registered {REG_GPU} / {REG_TORCH})")
    if dev is None or r.get('cuda_visible') != dev[0] or r.get('device_uuids') != [dev[0]] or r.get('gpu') != dev[1] or \
            not isinstance(r.get('gpu_total_mib'), int) or not 0.97 * int(dev[2]) <= r['gpu_total_mib'] <= int(dev[2]):
        bad.append(f"{w}: worker GPU {r.get('cuda_visible')} / {r.get('device_uuids')} / {r.get('gpu')} / {r.get('gpu_total_mib')} MiB is "
                   f"not the fixed UUID's {dev}")
    if not same([r.get('steps'), r.get('warmup'), r.get('gpu_index')], [steps, warmup, gpu]):
        bad.append(f"{w}: steps / warm-up / GPU index {r.get('steps')!r} / {r.get('warmup')!r} / {r.get('gpu_index')!r} (the attempt's "
                   f"{steps!r} / {warmup!r} / {gpu!r})")
    if r.get('criterion_weighted') is not (t == 'mitbih') or r.get('omp') != THREADS or not same(r.get('threads'), int(THREADS)):
        bad.append(f"{w}: criterion weighted {r.get('criterion_weighted')} / OMP_NUM_THREADS {r.get('omp')} / threads {r.get('threads')}")
    if not all(isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool) and math.isfinite(r[k]) and r[k] > 0 for k in METRICS):
        bad.append(f'{w}: not finite positive metrics')
    elif not all(type(r[k]) is int for k in ('train_peak_bytes', 'infer_peak_bytes')):
        bad.append(f'{w}: peak bytes are not integers')
    return bad


def consistency(M, dev, steps=STEPS, warmup=WARMUP, gpu=None):
    """problems (list): every result = the registration (meas_problems); the same batch per task and the same parameter count per model
    in every repeat; the worker device = the GPU of the fixed UUID (CUDA_VISIBLE_DEVICES = the UUID, the same name, torch total memory
    within 97-100 % of nvidia-smi's); the trainer criterion class-weighted on MIT-BIH only; OMP_NUM_THREADS = THREADS"""
    bad = [x for t in MODELS for m in MODELS[t] for i in range(REPEATS) for x in meas_problems(M[t][m][i], t, m, i, dev, steps, warmup, gpu)]
    for t in MODELS:
        rs = [r for m in MODELS[t] for r in M[t][m] if isinstance(r, dict)]
        if len({tuple(json.dumps(r.get(k)) for k in BATCH_KEYS) for r in rs}) > 1:
            bad.append(f'{t}: the batch differs between measurements')
        for m in MODELS[t]:
            if len({json.dumps(r.get('params')) for r in M[t][m] if isinstance(r, dict)}) > 1:
                bad.append(f'{t} {m}: the parameter count differs between repeats')
    return bad


def table_md(o):
    L = [f"# qa35 time + memory (sha {o['sha']}; registered {o['registered']}: code {o['code_checked']}, complete {o['complete']}, "
         f"idle {o['idle_checks_passed']}, protocol {o['registered_protocol']}, consistent {not o['consistency_problems']})", '',
         f"GPU {o['gpu']} ({o['gpu_uuid']}); batch per task: " + '; '.join(f"{t} {o['batch'].get(t)}" for t in MODELS), '',
         '| comparison | task | metric | S2 / B per repeat | label |', '|---|---|---|---|---|']
    if 'ratios' in o:
        for e, x, y in COMP:
            for t in MODELS:
                for k in METRICS:
                    L.append(f"| {e} {x} / {y} | {t} | {k} | {' / '.join(f'{r:.4f}' for r in o['ratios'][e][t][k])} | "
                             f"{o['labels'][e][t][k] if o['registered'] else '(not registered) ' + o['observed_labels'][e][t][k]} |")
    L += ['', 'Primary: E1 (the query without spikes); supporting: E2, E3. "Time and memory both lower" only where a task and execution '
          'kind has both labels lower; no combined label.']
    if o['consistency_problems'] or o['errors']:
        L += ['', 'Problems: ' + '; '.join(o['consistency_problems'] + o['errors'])]
    return '\n'.join(L) + '\n'


# ---------------------------------------------------------------- driver
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--sha', default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--verify', default=None, help='re-check a written attempt folder and recompute its ratios and labels')
    ap.add_argument('--host-training', dest='host_training', action='store_true',
                    help='list the training processes alive on the host (exit 0 = none, 1 = some)')
    ap.add_argument('--gpu', type=int, default=0, help='physical GPU index (nvidia-smi); fixed by its UUID for every measurement')
    ap.add_argument('--wait', type=int, default=0, help='seconds to wait for the GPU to become idle before a measurement')
    ap.add_argument('--no-code-check', dest='no_code', action='store_true')
    ap.add_argument('--steps', type=int, default=STEPS, help=f'timed steps (registered {STEPS}; other values: not registered)')
    ap.add_argument('--warmup', type=int, default=WARMUP, help=f'warm-up steps (registered {WARMUP}; other values: not registered)')
    ap.add_argument('--worker', default=None)
    ap.add_argument('--task', default=None)
    ap.add_argument('--model', default=None)
    ap.add_argument('--repeat', type=int, default=None)
    ap.add_argument('--wargv', default=None)
    ap.add_argument('--wout', default=None)
    a = ap.parse_args(argv)
    if a.worker:
        worker(a.task, a.model, a.repeat, pickle.loads(bytes.fromhex(a.wargv)), a.wout, a.warmup, a.steps, a.gpu)
        return None
    if a.host_training:
        tr = host_training()
        print('\n'.join(tr) if tr else 'no training process alive')
        raise SystemExit(1 if tr else 0)
    if a.verify:
        if not a.sha:
            stop('--verify needs --sha')
        o = verify(a.verify, a.sha, code_check=not a.no_code)
        print(f"VERIFIED: {a.verify} registered {o['registered']}; " + '; '.join(
            f'{e} {t} ' + '/'.join(o['labels'][e][t][k] for k in METRICS) for e, _, _ in COMP for t in MODELS))
        return o
    if not (a.sha and a.out):
        stop('--sha and --out are required')
    if os.path.exists(a.out) and (not os.path.isdir(a.out) or os.listdir(a.out)):
        stop(f'{a.out} exists and is not an empty folder (an earlier attempt is never overwritten)')
    os.makedirs(os.path.join(a.out, 'workers'), exist_ok=True)
    ml = os.path.join(a.out, 'measurements.jsonl')
    code = False
    if not a.no_code:
        import summarize_qa35_mitbih as JM
        try:
            JM.registered_code(a.sha)
            code = True
        except JM.Stop:
            stop('code check failed (see the STOP line above)')
    dev = gpu_uuid(a.gpu)
    if dev is None:
        stop(f'GPU {a.gpu}: no UUID from nvidia-smi')
    priv = tempfile.mkdtemp(prefix='qa35eff_')
    M = {t: {m: [None] * REPEATS for m in MODELS[t]} for t in MODELS}
    checks, log = [], []
    ev = os.path.join(a.out, EVENTS)

    def training_seen(when, t, m, i, tr):
        """Codex BX3-01: a training process of this user seen at an idle check: its own event (not a busy GPU), then STOP (registered
        rule: the attempt ends at once, no waiting for the process to end)"""
        with open(ev, 'a') as f:
            f.write(json.dumps(dict(event='training process alive', when=time.strftime('%Y-%m-%d %H:%M:%S %z'), check=when, task=t, model=m,
                                    repeat=i, gpu=a.gpu, training=tr, rule='STOP')) + '\n')
        stop(f'{t} {m} repeat {i}: training process(es) alive at the idle check {when} (event in {ev}; the attempt stops): {tr[:3]}')
    try:
        A = {t: {m: runner_argv(priv, t, c) for m, c in ms.items()} for t, ms in MODELS.items()}
        py = sys.executable
        env = {k: v for k, v in os.environ.items() if k not in RUNNER_ENV}
        env.update(CUDA_VISIBLE_DEVICES=dev[0], CUDA_DEVICE_ORDER='PCI_BUS_ID', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS=THREADS)
        for i, order in enumerate(orders()):
            for t, m in order:
                t_end = time.time() + a.wait
                ok_, det, u0, tr0 = idle(a.gpu, uuid=dev[0])
                while not ok_ and not tr0 and time.time() < t_end:      # a busy GPU: wait up to --wait
                    time.sleep(30)
                    ok_, det, u0, tr0 = idle(a.gpu, uuid=dev[0])
                if tr0:                                                 # a training process: its own event, STOP (Codex BX3-01)
                    training_seen('before the measurement (while waiting for an idle GPU)', t, m, i, tr0)
                c = dict(task=t, model=m, repeat=i, gpu=a.gpu, before=ok_, before_detail=det, uuid_before=u0, training_before=tr0,
                         host_load_before=[round(x, 2) for x in os.getloadavg()], apps_before=all_apps())
                if not ok_:                                       # Codex BX-04: a busy GPU -> the measurement is not run
                    c.update(after=False, after_detail='not run (GPU not idle)', uuid_after=None, training_after=None, rc=None, run=False)
                    log.append(f'{t} {m} repeat {i}: not run (GPU {a.gpu} not idle: {det})')
                else:
                    wo = os.path.join(a.out, 'workers', f'{t}_{m}_{i}.json')
                    p = subprocess.run([py, '-I', '-B', os.path.abspath(__file__), '--worker', '1', '--task', t, '--model', m,
                                        '--repeat', str(i), '--wout', wo, '--wargv', pickle.dumps(A[t][m]).hex(), '--steps', str(a.steps),
                                        '--warmup', str(a.warmup), '--gpu', str(a.gpu)], cwd=HERE, env=env, capture_output=True, text=True)
                    time.sleep(SETTLE)
                    ok2, det2, u1, tr1 = idle(a.gpu, uuid=dev[0])
                    c.update(after=ok2, after_detail=det2, uuid_after=u1, training_after=tr1, rc=p.returncode, run=True)
                    if p.returncode != 0 or not os.path.isfile(wo):
                        log.append(f'{t} {m} repeat {i}: rc {p.returncode}: {p.stderr[-600:]}')
                    else:
                        M[t][m][i] = json.load(open(wo))
                        print(f'{t} {m} repeat {i}: ' + ', '.join(f'{x} {M[t][m][i][x]:.6g}' for x in METRICS), flush=True)
                c.update(host_load_after=[round(x, 2) for x in os.getloadavg()], apps_after=all_apps())
                checks.append(c)
                with open(ml, 'a') as f:                          # Codex BX-02: kept as it happens
                    f.write(json.dumps(dict(c, result=M[t][m][i])) + '\n')
                if c.get('training_after'):                           # Codex BX3-01 (the check is logged above first)
                    training_seen('after the measurement', t, m, i, c['training_after'])
    finally:
        shutil.rmtree(priv, ignore_errors=True)
    o = summarize(M, checks, log, a.sha, code, a.steps, a.warmup, a.gpu, dev)
    json.dump(o, open(os.path.join(a.out, OUT_NAME), 'w'), indent=1, allow_nan=False)
    md = table_md(o)
    open(os.path.join(a.out, 'qa35-efficiency.md'), 'w').write(md)
    print(md)
    if not o['registered']:
        print('NOT REGISTERED: ' + '; '.join(x for x, c in (('code check', code), ('complete', o['complete']),
                                                             ('idle', o['idle_checks_passed']), ('protocol', o['registered_protocol']),
                                                             ('consistency', not o['consistency_problems']), ('errors', not log)) if not c))
        raise SystemExit(3)
    return o


CHECK_KEYS = ('task', 'model', 'repeat', 'gpu', 'before', 'before_detail', 'uuid_before', 'training_before', 'host_load_before', 'apps_before',
              'after', 'after_detail', 'uuid_after', 'training_after', 'rc', 'run', 'host_load_after', 'apps_after')


def checks_ok(checks, uuid, gpu=None):
    """the idle checks of a registered attempt: the registered measurement sequence (orders()), each check with its exact keys, run with
    rc 0, idle before and after, the fixed UUID before and after (Codex BX2-09), no training process before or after (BX2-05); Codex
    BX3-03: the GPU index of every check = the attempt's, JSON types (repeat / rc / gpu integers, flags true, lists)"""
    seq = [[t, m, i] for i, od in enumerate(orders()) for t, m in od]
    return (isinstance(checks, list) and all(isinstance(c, dict) for c in checks)
            and same([[c.get('task'), c.get('model'), c.get('repeat')] for c in checks], seq)
            and all(set(c) == set(CHECK_KEYS) and c['before'] is True and c['after'] is True and same(c['rc'], 0) and c['run'] is True
                    and same(c['gpu'], gpu) and type(gpu) is int and c['uuid_before'] == uuid and c['uuid_after'] == uuid
                    and same(c['training_before'], []) and same(c['training_after'], []) for c in checks))


def summarize(M, checks, log, sha, code, steps, warmup, gpu, dev):
    complete = all(isinstance(M[t][m][i], dict) for t in MODELS for m in MODELS[t] for i in range(REPEATS))
    idle_ok = checks_ok(checks, dev[0] if dev else None, gpu)
    protocol = same([steps, warmup], [STEPS, WARMUP])                 # Codex BX3-03: integers (the workers' own counts: consistency)
    cons = consistency(M, dev, steps, warmup, gpu) if complete else ['incomplete']
    registered = bool(code is True and complete and idle_ok and protocol and not cons and not log)
    batch = {t: next((r['batch'] for m in MODELS[t] for r in M[t][m] if isinstance(r, dict)), None) for t in MODELS}
    o = dict(sha=sha, registered=registered, code_checked=code, complete=complete, idle_checks_passed=idle_ok, registered_protocol=protocol,
             consistency_problems=cons if complete else [], gpu=gpu, gpu_uuid=dev[0], gpu_name=dev[1], gpu_total_mib=dev[2], repeats=REPEATS,
             warmup=warmup, steps=steps, bounds=[LO, HI], orders=[[list(x) for x in od] for od in orders()], batch=batch,
             measurements=M, idle_checks=checks, errors=log, labels=None)
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0
    if complete and all(num(M[t][m][i].get(k)) for t in MODELS for m in MODELS[t] for i in range(REPEATS) for k in METRICS):
        lab, rat = labels(M)
        o['ratios'], o['observed_labels'] = rat, lab
        o['labels'] = lab if registered else None
    return o


def norm(o):
    return json.loads(json.dumps(o, allow_nan=False))


def verify(d, sha, code_check=True):
    """re-check a written attempt and recompute its decision (fail-closed; returns the decision). Codex BX2-02: the 24 measurements and
    their idle checks are rebuilt from measurements.jsonl (written as they happened) and the worker files, the whole summary is
    recomputed from them (summarize: complete, idle checks, protocol, batch, consistency with the registered values, ratios, labels)
    and must equal the written qa35-efficiency.json; code_check: the code at sha = the registered change (the joint judge has checked it
    already and passes False)"""
    p = os.path.join(d, OUT_NAME)
    if not os.path.isfile(p):
        stop(f'{p}: missing')
    o = json.load(open(p))
    if not isinstance(o, dict) or o.get('sha') != sha or o.get('registered') is not True or o.get('code_checked') is not True:
        stop(f'{p}: not a registered measurement of {sha}')
    if not same([o.get('steps'), o.get('warmup'), o.get('repeats'), o.get('bounds')], [STEPS, WARMUP, REPEATS, [LO, HI]]):
        stop(f'{p}: protocol {o.get("steps")} / {o.get("warmup")} / {o.get("repeats")} / {o.get("bounds")}')
    if not same(o.get('orders'), [[list(x) for x in od] for od in orders()]):
        stop(f'{p}: measurement orders differ from the registered ones')
    ml = os.path.join(d, 'measurements.jsonl')
    if not os.path.isfile(ml):
        stop(f'{ml}: missing')
    rows = []
    for k, x in enumerate(open(ml), 1):
        try:
            rows.append(json.loads(x))
        except ValueError:
            stop(f'{ml}:{k}: not a json line')
    seq = [(t, m, i) for i, od in enumerate(orders()) for t, m in od]
    if not all(isinstance(r, dict) for r in rows) or not same([[r.get('task'), r.get('model'), r.get('repeat')] for r in rows],
                                                                [list(x) for x in seq]) or \
            any(set(r) != set(CHECK_KEYS) | {'result'} for r in rows):
        stop(f'{ml}: not the {len(seq)} measurements in the registered order with the registered fields')
    M = {t: {m: [None] * REPEATS for m in MODELS[t]} for t in MODELS}
    checks = []
    for r in rows:
        t, m, i = r['task'], r['model'], r['repeat']
        w = os.path.join(d, 'workers', f'{t}_{m}_{i}.json')
        if not os.path.isfile(w) or json.load(open(w)) != r['result']:
            stop(f'{w}: missing or differs from the measurement log')
        M[t][m][i] = r['result']
        checks.append({k: v for k, v in r.items() if k != 'result'})
    extra = sorted(set(os.listdir(os.path.join(d, 'workers'))) - {f'{t}_{m}_{i}.json' for t, m, i in seq})
    if extra:
        stop(f'{d}/workers: files outside the registered measurements {extra[:3]}')
    if not same(o.get('errors'), []):
        stop(f'{p}: errors {o.get("errors")}')
    try:                                                     # Codex BX3-01 / BX3-02: no training-process event; only ENOENT = absent
        os.lstat(os.path.join(d, EVENTS))
    except FileNotFoundError:
        pass
    except OSError as e:
        stop(f'{d}/{EVENTS}: cannot be checked ({e.strerror}); only a missing file counts as absent')
    else:
        stop(f'{d}/{EVENTS}: a training process was seen during this attempt')
    try:
        os.lstat(os.path.join(d, STATUS))
    except FileNotFoundError:
        pass
    except OSError as e:
        stop(f'{d}/{STATUS}: cannot be checked ({e.strerror})')
    else:
        stop(f'{d}/{STATUS}: the driver recorded a failure of this attempt')
    dev = (o.get('gpu_uuid'), o.get('gpu_name'), o.get('gpu_total_mib'))
    o2 = norm(summarize(M, checks, [], sha, True, STEPS, WARMUP, o.get('gpu'), dev))
    if o2['registered'] is not True:
        stop(f"{p}: the recomputation from the measurement log is not registered (complete {o2['complete']}, idle {o2['idle_checks_passed']}, "
             f"consistency {o2['consistency_problems'][:3]})")
    if not same(o2, o):                                      # Codex BX3-03: canonical JSON, types included
        bad = sorted(k for k in set(o) | set(o2) if not same(o.get(k), o2.get(k)))
        stop(f'{p}: the written summary differs from the recomputation from the measurement log in {bad[:6]}')
    if code_check:
        import summarize_qa35_mitbih as JM
        try:
            JM.registered_code(sha)
        except JM.Stop:
            stop('code check failed (see the STOP line above)')
    return o


if __name__ == '__main__':
    try:
        main()
    except Stop as e:
        print(f'STOP: {e}')
        sys.exit(2)
