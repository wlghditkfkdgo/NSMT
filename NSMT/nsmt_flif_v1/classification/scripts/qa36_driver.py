"""MODI 2026-12-27 (qa36 / E38; pre-registered in docs/MODI_PROJECT_LOG.md): the job driver of qa36.

usage (from NSMT/ of the run checkout):
  python -I -B nsmt_flif_v1/classification/scripts/qa36_driver.py --manifest <manifest.json> --state <state dir>
         --slots 0:4,1:4,2:4,3:4 [--smoke <epochs>] [--only id1,id2] [--min_free_mib 9000]

Each job runs as attempts <state>/jobs/<id>/a<k>/ (k = 1, 2, ...); an attempt folder is never reused. One attempt = a detached
wrapper (its own session) that trains (the manifest argv, {LOG} = the attempt's log root under <model>/<task>/log/<suite>/<id>/a<k>), writes
train.rc, runs eval_qa36.py on the run folder (its registered analyses) and writes eval.rc. A finished attempt is checked
(check_attempt); pass -> <id>/DONE, fail -> <id>/FAILED (not retried; reported); training rc != 0 or an interrupted attempt -> a new
attempt (at most --max_attempts per job). Gate jobs: the epoch-0 row is compared with the stored run as soon as it is written; a
mismatch writes <state>/STOP (no new launches); at completion the whole history must be identical, else STOP. <state>/STOP also stops
launching by hand. Free GPU memory is checked before each launch (other users' jobs are left alone; the slot waits).
--smoke E: epochs replaced by E, log roots under <state>/smoke_log (never the registered folders), gates and stored comparisons skipped.

v2 (2026-12-27, after Codex audit CC; correction entry in docs/MODI_PROJECT_LOG.md):
  - ETT runs go to the new suite flif-v1-ett-qa36w (the validation-only data path: no test-period row is read, CC-01).
  - check_attempt replays the ETT stop from the full-precision validation history log/qa36_val_hist.json (CC-03) and cross-checks the
    manifest, the start / end records, the saved config (model_state/config.pt) and the evaluation (job id, run path, task, rr mode /
    r / alpha / trained depth, seed, analyses, sample counts, MIT-BIH confusion matrices 5 x 5 with the fixed validation class counts,
    rsweep at the trained depth = events base = dep base = the base evaluation, ETT data reads; CC-05). eval_path: the evaluation to
    check (default <attempt>/eval.json; a re-evaluation for the MIT-BIH attempts of the registered driver).
  - CC-06: an intent record is written before each launch; the processes of an attempt are found by their command lines (the
    wrapper's 'qa36:<attempt>' argument, any argument under <attempt>/ or under the attempt's log root: training, evaluation, loader
    workers); a job is never launched while a process of one of its attempts is alive; every marker is written atomically; after a
    restart a decision is restored from check.json; 'ALL DONE' only when every job is DONE ('FINISHED WITH FAILURES' otherwise).
  - CC-14: the evaluation records the job id, the source commit of the checkout and the manifest sha256.
v2b (2026-12-27, after Codex audit CD; same correction entry):
  - CD-01: the registered manifest sha256 is required (smoke aside); the data folders must exist.
  - CD-02: STOP is restored from the gate records before every launch round (a failed early gate, a decided gate job whose check is
    missing / failed / not identical to the stored run, a FAILED gate job) and written before DONE / FAILED / gate_early.json.
  - CD-05: the stored-run identity compares raw bytes (best_log_0.csv; ETT also best_epoch.txt) and records both sha256.
  - CD-07: an attempt lock <attempt>/run.lock is taken by the wrapper (flock on fd 9, inherited by the training / evaluation processes
    and their loader workers) and counts as 'alive' while held; train.rc / eval.rc / run_dir.txt are written by rename (atomic); exit
    code 0 = ALL DONE, 2 = FINISHED WITH FAILURES, 3 = STOPPED.
  - the loop ends with STOP once no attempt is running (before: it kept polling while undecided jobs were left; exit code 3).
  - CD-04 / CD-11: more completion checks (the saved config's task / data / patch / stride / control flags; per-class MIT-BIH metrics
    from the confusion matrix; the bases of rsweep / events / dep equal to the base metric in every field; event counts, control
    masses and intervention sizes consistent; the registered prefix permutations; energies positive; ETT: best L1 in best_epoch.txt,
    every printed epoch line (lr, train / val / best L1), finite lr, the registered cap 50 and patience 3, n of full_precision.json).
v3 (2026-12-27, correction 2 after Codex audit CE; second correction entry). The ETT jobs keep running on the v2b driver of
bc4aa3939; this version is used by the judge (check_attempt on the raw files) and by any later driver run:
  - CE-06: the syops firing rate has no upper bound (syops counts the spikes of every call of a module; the repeated searches of
    fb / nou call the block again): finite and >= 0 only; a rate above 1 is a flag of check.json ('flags'), not a failure.
  - CE-04: energy: syn_energy_uJ = utils.get_energy_consumption(AC, MAC) (0.9 / 4.6 pJ, in uJ) and the registered neuron fields;
    events: rows = T_h x samples x channels x heads x tokens, A + B <= eligible <= rows x tokens, events > 0 <=> rows with events > 0,
    the applied control count equal across the draws (and = the event count for B), zero events -> every control mass entry 0, the
    change fields.
  - CE-05: every value the judge uses raw is a finite JSON number / integer (bools and strings refused); ETT mse / mae >= 0.
  - CE-07: the saved config also has val_per_epoch 1, attn_scale_mult 1.0, the argv's T_h and heads, ETT token_step / token_pad /
    token_lpad 0 and features M; a missing key is a problem.
  - CE-02: ETT reads: the registered file path (the realpath recorded by the reading loop) and the registered bytes per split; the
    manifest data folders and the saved root_path = the registered folders.
  - CE-03: after a restart every job is restored (also those outside --only), the epoch-0 gate check runs on every gate attempt
    (also those that ended while no driver ran), and STOP is re-checked before each launch.
  - CE-09: SIGTERM exits 143 (was 0). CE-12: a failed git status / ls-files is not a clean checkout.
  - the last logged MIT-BIH val_f1 must be a 6-decimal string (the rounding half-width of the judge assumes it).
v4 (2026-12-28, correction 3 after Codex audit CF; third correction entry). Used by the judge and by any later driver run; the two
running drivers (29956f7e8, bc4aa3939) are not restarted:
  - CF-04: a gate whose attempts are used up without DONE / FAILED (possible for a gate outside --only) stops new launches; STOP is
    read again after the GPU query, right before each launch; gate_early.json / check.json that are not JSON objects -> STOP / FAILED
    instead of an exception.
  - CF-05: event controls: no applied key -> zero applied mass; for B (every event is applied) the applied mass = the total mass
    (same 1e-3 tolerance as total = restored); the total mass is non-negative.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
NSMT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
PY = '/home/yschoi/.conda/envs/snn_recall/bin/python'
ENVLIB = '/home/yschoi/.conda/envs/snn_recall/lib'
SUITE = {'mitbih': 'nsmt_flif_v1/classification/log/flif-v1-mitbih-qa36v', 'ett': 'nsmt_flif_v1/forecasting/log/flif-v1-ett-qa36w'}
QA15_LOG = '/dev/shm/claude_scratch_29521dc8/wt-qa15/NSMT/nsmt_flif_v1/classification/log/flif-v1-mitbih-qa15v/MITBIH'
QA21_LOG = '/dev/shm/claude_scratch_29521dc8/wt-qa21/NSMT/nsmt_flif_v1/forecasting/log/flif-v1-ett-qa21orig'
POLL = 20
REG_MANIFEST_SHA = '972b0ed9b370702a7edb5e121debdaff7934e0febe75dd1b4b16e7741b3736ba'   # CD-01: the registered manifest (29956f7e8)
REG_EPOCHS = {'mitbih': 30, 'ett': 50}                                # CD-11: the registered schedule, independent of the argv
REG_PATIENCE = 3
EVAL = os.path.join(NSMT, 'nsmt_flif_v1', 'classification', 'eval_qa36.py')
# fixed validation facts (CC-05): MIT-BIH fold 0 of StratifiedKFold(5, shuffle, rs 42) of 5class_mitbih_train_7_187.csv; ETT windows
# of the val border (seq 96, pred 96, 7 variables); the rows each split's dataset reads under VAL_ONLY (train end, val end) with the
# expected first / last dates (2016-07-01 00:00 start; hourly / 15-minute rows)
VAL_N = 15323
VAL_CLASS_COUNTS = [12683, 389, 1013, 113, 1125]
ETT_WINDOWS = {'ETTh1': 2785, 'ETTm1': 11425}
ETT_READS = {'ETTh1': [(8640, '2016-07-01 00:00:00', '2017-06-25 23:00:00'), (11520, '2016-07-01 00:00:00', '2017-10-23 23:00:00')],
             'ETTm1': [(34560, '2016-07-01 00:00:00', '2017-06-25 23:45:00'), (46080, '2016-07-01 00:00:00', '2017-10-23 23:45:00')]}
# MODI 2026-12-27 (correction 2, Codex audit CE-02): the registered data folders (the manifest placeholders, pinned by its sha256) and
# the bytes of the rows each split reads (registered in the 23:09 entry; the reading loop records realpath, rows, bytes and rchar)
REG_ETT_ROOT = '/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/forecasting/dataset/ETT-small'
REG_MIT_ROOT = '/home/yschoi/CLS_spiking_transformer/Bio-inspired-Spiking-Memory-Transformer-for-time-series-representation-learning/NSMT/nsmt_base/classification/ECG/data'
ETT_BYTES = {'ETTh1': (1282029, 1711301), 'ETTm1': (5128515, 6846442)}
# correction 2 (CE-04 / CE-05 / CE-06): the energy record of eval_qa36.run_energy (utils.get_energy_consumption: 0.9 pJ per AC,
# 4.6 pJ per MAC, in uJ) and its neuron fields (FiringRateRecorder.summary; rho_neo is the string 'None' without a Neocortex = D)
REG_EVAL_SHA = '8e7005a96ac86cdc8ff20e0eaf1244692b437d3e8874d805464f2d52be71aad6'   # eval_qa36.py at bc4aa3939 (unchanged since)
NEURON_KEYS = ('kappa', 'n_spiking_layers', 'neuron_lif_uJ', 'neuron_model_direct_uJ', 'neuron_model_fft_uJ', 'rho_hippo', 'rho_neo',
               'total_direct_uJ', 'total_fft_uJ')
EVENT_CHANGE_KEYS = ('U_rms', 'feedback_rms', 'mem_rel', 'score_rel')


def num(x):
    """correction 2 (CE-05): a finite JSON number (int or float; not a bool, not a string)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def jint(x):
    """correction 2 (CE-05): a JSON integer (not a bool)."""
    return isinstance(x, int) and not isinstance(x, bool)


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def clean_problem(path):
    """CD-13: None for a clean commit checkout (no change to a tracked file, no untracked .py file below path), else the reason."""
    h = subprocess.run(['git', '-C', path, 'rev-parse', 'HEAD'], stdout=subprocess.PIPE, text=True)
    if h.returncode:
        return 'no commit'
    ds = subprocess.run(['git', '-C', path, 'status', '--porcelain', '--untracked-files=no'], stdout=subprocess.PIPE, text=True)
    us = subprocess.run(['git', '-C', path, 'ls-files', '--others', '--', '*.py'], stdout=subprocess.PIPE, text=True)
    if ds.returncode or us.returncode:                                 # correction 2 (CE-12): a failed git command is not 'clean'
        return f'git status / ls-files failed (rc {ds.returncode} / {us.returncode})'
    d, u = ds.stdout.strip(), us.stdout.strip()
    if d or u:
        return f'tracked changes {d[:200]!r}; untracked .py {u[:200]!r}'
    return None


# CD-03: the fields the v2 evaluation adds to the registered v1 one (eval_qa36.py at 29956f7e8; the metric fields are unchanged)
V2_ONLY = ('/eval_version', '/job', '/source', '/manifest_sha', '/eval_sha', '/trained_depth', '/seed', '/data_read', '/val_result_files',
           '/reeval', '/events/counts/A_nz', '/events/counts/B_nz', '/events/current')


def flat(d, path=''):
    """{field path: value} of nested dicts (lists and empty dicts are values)."""
    if isinstance(d, dict) and d:
        out = {}
        for k, v in d.items():
            out.update(flat(v, f'{path}/{k}'))
        return out
    return {path or '/': d}


def v1_v2_problem(ev1, ev2):
    """CD-03: the first evaluation (registered v1 code) against its re-evaluation (v2): exactly the same fields apart from V2_ONLY and
    time_s, every value equal. Returns the problem field paths (no values)."""
    if not isinstance(ev1, dict) or not isinstance(ev2, dict) or not ev1:
        return ['/ (an evaluation is empty or not a dict)']
    f1, f2 = flat(ev1), flat(ev2)

    def v2only(p):
        return any(p == q or p.startswith(q + '/') for q in V2_ONLY)
    k1 = {p for p in f1 if p != '/time_s'}
    k2 = {p for p in f2 if p != '/time_s' and not v2only(p)}
    P = [f'{p} missing in the first evaluation' for p in sorted(k2 - k1)] + [f'{p} not in the re-evaluation' for p in sorted(k1 - k2)]
    P += [f'{p} differs' for p in sorted(k1 & k2) if f1[p] != f2[p]]
    if ev2.get('eval_version') != 'v2' or ev2.get('reeval') != 1 or ev2.get('val_result_files') != 'identical':
        P.append('the re-evaluation is not a v2 --reeval 1 run with identical stored result files')
    return P


def put(path, text):
    """atomic write (CC-06)."""
    with open(path + '.tmp', 'w') as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + '.tmp', path)


def sha256(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def proc_table():
    """[(pid, [args])] of this user's processes (zombies have no arguments and are left out)."""
    me, pid0, out = os.getuid(), os.getpid(), []
    for d in os.listdir('/proc'):
        if not d.isdigit() or int(d) == pid0:
            continue
        try:
            if os.stat(f'/proc/{d}').st_uid != me:
                continue
            raw = open(f'/proc/{d}/cmdline', 'rb').read()
        except OSError:
            continue
        if raw:
            out.append((int(d), [x.decode(errors='replace') for x in raw.split(b'\0') if x]))
    return out


def procs_of(tab, att, lr):
    """pids of the attempt: the wrapper (argument 'qa36:<att>') and every process with an argument under <att>/ or <lr>/."""
    a1, l1, mark = att.rstrip('/') + '/', lr.rstrip('/') + '/', f'qa36:{att}'
    return [pid for pid, args in tab if any(x == mark or x.startswith(a1) or x.startswith(l1) for x in args)]


def lock_held(att):
    """CD-07: True while a process holds the attempt lock (the wrapper and every process it started keep fd 9 open)."""
    p = os.path.join(att, 'run.lock')
    if not os.path.exists(p):
        return False
    with open(p, 'a') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        fcntl.flock(f, fcntl.LOCK_UN)
    return False


class Driver:
    def __init__(self, a):
        self.a = a
        self.state = os.path.abspath(a.state)
        os.makedirs(os.path.join(self.state, 'jobs'), exist_ok=True)
        self.lockf = open(os.path.join(self.state, 'driver.lock'), 'w')
        try:
            fcntl.flock(self.lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit('another driver holds the lock of this state folder')
        self.lockf.write(f'{os.getpid()}\n'); self.lockf.flush()
        self.man = json.load(open(a.manifest))
        self.msha = sha256(a.manifest)
        if not a.smoke and self.msha != REG_MANIFEST_SHA:
            raise SystemExit(f'manifest sha256 {self.msha} != the registered {REG_MANIFEST_SHA}')
        for ph in ('{MITDATA}', '{ETTDATA}'):
            if not os.path.isdir(os.path.realpath(self.man['placeholders'][ph])):
                raise SystemExit(f'data folder {ph} missing')
        if not a.smoke and (self.man['placeholders']['{ETTDATA}'], self.man['placeholders']['{MITDATA}']) != (REG_ETT_ROOT, REG_MIT_ROOT):
            raise SystemExit('the manifest data folders != the registered ones')          # correction 2 (CE-02)
        self.esha = sha256(EVAL)
        git = subprocess.run(['git', '-C', NSMT, 'rev-parse', 'HEAD'], stdout=subprocess.PIPE, text=True)
        self.source = git.stdout.strip() if git.returncode == 0 else None
        cp = clean_problem(NSMT)
        if not a.smoke and cp:
            raise SystemExit(f'the checkout must be a clean commit (source {self.source}): {cp}')
        self.jobs = sorted(self.man['jobs'], key=lambda j: j['order'])
        self.all_jobs = list(self.jobs)                               # correction 2 (CE-03): restore / gate records of every job
        if a.only:
            want = set(a.only.split(','))
            self.jobs = [j for j in self.jobs if j['id'] in want]
            if len(self.jobs) != len(want):
                raise SystemExit('--only: unknown job id')
        self.slots = []
        for part in a.slots.split(','):
            g, n = part.split(':')
            self.slots += [int(g)] * int(n)
        self.running = {}                                             # job id -> (attempt folder, gpu, Popen or None)
        self.log(f'driver v4 start pid {os.getpid()} manifest {os.path.abspath(a.manifest)} (sha256 {self.msha[:12]}) source {self.source} '
                 f'eval {self.esha[:12]} slots {a.slots} smoke {a.smoke} jobs {len(self.jobs)}')

    def log(self, msg):
        line = f'{now()} {msg}'
        print(line, flush=True)
        with open(os.path.join(self.state, 'events.log'), 'a') as f:
            f.write(line + '\n')

    # ---------------------------------------------------------------- attempts
    def jdir(self, j):
        return os.path.join(self.state, 'jobs', j['id'])

    def att(self, j, k):
        return os.path.join(self.jdir(j), f'a{k}')

    def attempts(self, j):
        d = self.jdir(j)
        if not os.path.isdir(d):
            return []
        return sorted((int(x[1:]) for x in os.listdir(d) if re.fullmatch(r'a\d+', x)))

    def decided(self, j):
        return os.path.exists(os.path.join(self.jdir(j), 'DONE')) or os.path.exists(os.path.join(self.jdir(j), 'FAILED'))

    def log_root(self, j, k):
        if self.a.smoke:
            return os.path.join(self.state, 'smoke_log', j['id'], f'a{k}')
        return os.path.join(NSMT, SUITE[j['task']], j['id'], f'a{k}')

    def argv_of(self, j, k):
        return fill_argv(self.man, j, self.log_root(j, k), smoke=self.a.smoke)

    def live(self, tab, j):
        """{k: pids} of the attempts of job j with a live process."""
        out = {}
        for k in self.attempts(j):
            p = procs_of(tab, self.att(j, k), self.log_root(j, k))
            if p or lock_held(self.att(j, k)):
                out[k] = p or ['run.lock held']
        return out

    def launch(self, j, gpu, tab):
        if self.live(tab, j):
            raise RuntimeError(f'{j["id"]}: a process of an earlier attempt is alive (no second launch)')
        k = (self.attempts(j) or [0])[-1] + 1
        att = self.att(j, k)
        os.makedirs(att)
        lr = self.log_root(j, k)
        if os.path.exists(lr):
            raise RuntimeError(f'{lr} exists: an attempt log root is never reused')
        os.makedirs(lr)
        argv = self.argv_of(j, k)
        an = j['analyses']
        task = 'mitbih' if j['task'] == 'mitbih' else 'ett'
        data = self.man['placeholders']['{MITDATA}' if task == 'mitbih' else '{ETTDATA}']
        cwd = os.path.join(NSMT, j['cwd'])
        train_cmd = ' '.join(shlex.quote(x) for x in [PY] + argv)
        # the run folder = the one folder under the log root holding log/qa36_run.json
        find = f'RUN=$(find {shlex.quote(lr)} -name qa36_run.json -path "*/log/qa36_run.json" | sed "s#/log/qa36_run.json##"); ' \
               f'[ "$(echo "$RUN" | grep -c .)" = 1 ] || {{ echo "run folder not unique: $RUN"; echo 97 > eval.rc.tmp; mv -f eval.rc.tmp eval.rc; exit 0; }}; ' \
               f'echo "$RUN" > run_dir.txt.tmp; mv -f run_dir.txt.tmp run_dir.txt; '
        eval_cmd = (f'{shlex.quote(PY)} -I -B {shlex.quote(EVAL)} --run "$RUN" --task {task} --out {shlex.quote(os.path.join(att, "eval.json"))} '
                    f'--data {shlex.quote(data)} --analyses {an} --job {shlex.quote(j["id"])} --source {shlex.quote(str(self.source))} '
                    f'--manifest_sha {self.msha}')
        script = (f'cd {shlex.quote(att)}; exec 9>>run.lock; flock -w 60 9 || {{ echo "attempt lock busy"; exit 98; }}; '   # CD-07
                  f'(cd {shlex.quote(cwd)} && {train_cmd}) > train.stdout 2>&1; echo $? > train.rc.tmp; mv -f train.rc.tmp train.rc; '
                  f'if [ "$(cat train.rc)" = 0 ]; then {find}{eval_cmd} > eval.stdout 2>&1; echo $? > eval.rc.tmp; mv -f eval.rc.tmp eval.rc; fi')
        env = {'PATH': '/usr/bin:/bin', 'HOME': os.environ.get('HOME', '/home/yschoi'), 'CUDA_VISIBLE_DEVICES': str(gpu),
               'OMP_NUM_THREADS': '4', 'LD_LIBRARY_PATH': ENVLIB, 'LANG': 'C.UTF-8'}
        put(os.path.join(att, 'cmd.json'), json.dumps(dict(id=j['id'], attempt=k, gpu=gpu, cwd=cwd, argv=[PY] + argv, eval=eval_cmd, env=env,
                                                           script=script, source=self.source, manifest_sha=self.msha, eval_sha=self.esha,
                                                           time=now(), smoke=self.a.smoke), indent=1))
        put(os.path.join(att, 'intent.json'), json.dumps(dict(id=j['id'], attempt=k, gpu=gpu, log_root=lr, time=now())))   # CC-06
        p = subprocess.Popen(['bash', '-c', script, f'qa36:{att}'], cwd=att, env=env, stdin=subprocess.DEVNULL,   # own session (no setsid fork)
                             stdout=open(os.path.join(att, 'wrapper.out'), 'w'), stderr=subprocess.STDOUT, start_new_session=True)
        put(os.path.join(att, 'launch.json'), json.dumps(dict(pid=p.pid, gpu=gpu, time=now())))
        self.running[j['id']] = (att, gpu, p)
        self.log(f'launch {j["id"]} a{k} gpu {gpu} pid {p.pid}')

    # ---------------------------------------------------------------- checks
    @staticmethod
    def finished(att):
        tr = os.path.join(att, 'train.rc')
        if not os.path.exists(tr):
            return False
        if open(tr).read().strip() != '0':
            return True
        return os.path.exists(os.path.join(att, 'eval.rc'))

    def gate_early(self, j, att):
        """gate jobs: the epoch-0 validation row against the stored run, as soon as it is written."""
        if self.a.smoke or not j.get('gate') or os.path.exists(os.path.join(att, 'gate_early.json')):
            return
        csvs = [os.path.join(dp, 'best_log_0.csv') for dp, _, fs in os.walk(self.log_root(j, int(os.path.basename(att)[1:])))
                if 'best_log_0.csv' in fs]
        if len(csvs) != 1:
            return
        rows = open(csvs[0]).read().splitlines()
        if len(rows) < 2:
            return
        ref = stored_csv(j)
        nb = open(csvs[0], 'rb').read().split(b'\n')                  # CD-05: the first two lines as bytes
        if len(nb) < 3:                                                # the second line is not complete yet
            return
        sb = stored_bytes(j)
        sb = sb.split(b'\n') if sb is not None else None
        ok = sb is not None and len(sb) >= 3 and nb[:2] == sb[:2]
        if not ok:                                                     # CD-02: STOP before the record
            self.stop(f'gate early fail {j["id"]}')
        put(os.path.join(att, 'gate_early.json'), json.dumps(dict(ok=ok, new=rows[:2], stored=(ref or [])[:2], time=now()), indent=1))
        self.log(f'gate early {j["id"]}: {"PASS" if ok else "FAIL"}')

    def decide(self, j, att, res):
        """DONE / FAILED / nothing (retry) from a check result; idempotent (used after settle and after a restart)."""
        jd = self.jdir(j)
        gate = j.get('gate') and not self.a.smoke
        if res.get('ok'):
            if gate and res.get('stored_identical') is not True:        # CD-02: STOP before DONE
                self.stop(f'gate fail {j["id"]}')
            if not os.path.exists(os.path.join(jd, 'DONE')):
                put(os.path.join(jd, 'DONE'), json.dumps(dict(attempt=os.path.basename(att), time=now())) + '\n')
                self.log(f'DONE {j["id"]} {os.path.basename(att)}' + (f' (stored history identical: {res.get("stored_identical")})'
                                                                    if 'stored_identical' in res else ''))
        elif res.get('retry'):
            self.log(f'attempt failed {j["id"]} {os.path.basename(att)}: {res["why"]}')
        elif not os.path.exists(os.path.join(jd, 'FAILED')):
            if gate:                                                   # CD-02: a gate that cannot be certified stops new launches
                self.stop(f'gate job failed {j["id"]}')
            put(os.path.join(jd, 'FAILED'), json.dumps(dict(attempt=os.path.basename(att), why=res['why'], time=now())) + '\n')
            self.log(f'FAILED {j["id"]} {os.path.basename(att)}: {res["why"]}')

    def stop(self, why):
        if not os.path.exists(os.path.join(self.state, 'STOP')):
            put(os.path.join(self.state, 'STOP'), f'{why} {now()}\n')
            self.log(f'STOP written ({why})')

    def gate_guard(self):
        """CD-02: STOP from the gate records (also after a restart): a failed early gate; a FAILED gate job; a DONE gate job whose
        check.json is missing / not ok / not identical to the stored run."""
        if self.a.smoke:
            return
        for j in self.all_jobs:                                       # correction 2 (CE-03): also gates outside --only
            if not j.get('gate'):
                continue
            why = None
            for k in self.attempts(j):
                ge = os.path.join(self.att(j, k), 'gate_early.json')
                if os.path.exists(ge):
                    try:
                        rec = json.load(open(ge))
                        if not isinstance(rec, dict):                  # v4 (CF-04)
                            why = f'gate early record not an object {j["id"]} a{k}'
                        elif rec.get('ok') is not True:
                            why = f'gate early fail {j["id"]} a{k}'
                    except (OSError, ValueError):
                        why = f'gate early record unreadable {j["id"]} a{k}'
            jd = self.jdir(j)
            if why is None and os.path.exists(os.path.join(jd, 'FAILED')):
                why = f'gate job failed {j["id"]}'
            if why is None and os.path.exists(os.path.join(jd, 'DONE')):
                try:
                    att = os.path.join(jd, json.load(open(os.path.join(jd, 'DONE')))['attempt'])
                    res = json.load(open(os.path.join(att, 'check.json')))
                    if not (isinstance(res, dict) and res.get('ok') is True and res.get('stored_identical') is True):
                        why = f'gate fail {j["id"]}'
                except (OSError, ValueError, KeyError, TypeError):
                    why = f'gate record unreadable {j["id"]}'
            if why is None and not self.decided(j):                    # v4 (CF-04): attempts used up without DONE / FAILED (a gate
                ks = self.attempts(j)                                  # outside --only is never given FAILED by the launch loop)
                if len(ks) >= self.a.max_attempts and os.path.exists(os.path.join(self.att(j, ks[-1]), 'check.json')):
                    why = f'gate {j["id"]} undecided with its attempts used up'
            if why:
                self.stop(why)

    def settle(self, j, att):
        k = int(os.path.basename(att)[1:])
        try:
            res = check_attempt(j, att, self.log_root(j, k), self.argv_of(j, k), smoke=self.a.smoke,
                                expect=dict(source=self.source, manifest_sha=self.msha, eval_sha=self.esha))
        except Exception as e:                                         # a missing / unreadable file = a failed check
            res = dict(ok=False, retry=False, why=f'check error {type(e).__name__}: {e}')
        put(os.path.join(att, 'check.json'), json.dumps(res, indent=1, default=str))
        self.decide(j, att, res)

    def interrupted(self, j, att):
        put(os.path.join(att, 'check.json'), json.dumps(dict(ok=False, retry=True, why='attempt ended without the rc files')))
        self.log(f'attempt interrupted {j["id"]} {os.path.basename(att)}')

    # ---------------------------------------------------------------- loop
    def gpu_free(self, gpu):
        try:
            out = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
                                 stdout=subprocess.PIPE, text=True, timeout=30).stdout
            for line in out.splitlines():
                i, fr = [x.strip() for x in line.split(',')]
                if int(i) == gpu:
                    return int(fr)
        except Exception:
            return 0
        return 0

    def gpu_of(self, att):
        for f in ('launch.json', 'intent.json'):
            try:
                return int(json.load(open(os.path.join(att, f)))['gpu'])
            except (OSError, ValueError, KeyError):
                continue
        return -1

    def run(self):
        tab = proc_table()
        for j in self.all_jobs:                                       # adopt / restore after a restart (CC-06); every job (CE-03)
            if self.decided(j):
                continue
            lv = self.live(tab, j)
            if len(lv) > 1:
                raise SystemExit(f'{j["id"]}: processes of attempts {sorted(lv)} alive at once')
            if lv:
                k = next(iter(lv))
                att = self.att(j, k)
                self.running[j['id']] = (att, self.gpu_of(att), None)
                self.log(f'adopt {j["id"]} a{k} gpu {self.gpu_of(att)} pids {lv[k]}')
                continue
            ks = self.attempts(j)
            if not ks:
                continue
            att = self.att(j, ks[-1])
            if os.path.exists(os.path.join(att, 'check.json')):
                try:
                    res = json.load(open(os.path.join(att, 'check.json')))
                except (OSError, ValueError):
                    res = None
                if not isinstance(res, dict):                          # v4 (CF-04)
                    res = dict(ok=False, retry=False, why='check.json unreadable / not an object')
                self.decide(j, att, res)
            elif self.finished(att):
                self.settle(j, att)
            else:
                self.interrupted(j, att)
        for j in self.all_jobs:                                       # correction 2 (CE-03): the epoch-0 gate check of every gate
            if j.get('gate'):                                         # attempt that ended while no driver was running
                for k in self.attempts(j):
                    self.gate_early(j, self.att(j, k))
        self.gate_guard()
        while True:
            tab = proc_table()
            for jid, (att, gpu, p) in list(self.running.items()):
                j = [x for x in self.all_jobs if x['id'] == jid][0]
                self.gate_early(j, att)
                k = int(os.path.basename(att)[1:])
                done = (p is None or p.poll() is not None) and not procs_of(tab, att, self.log_root(j, k)) and not lock_held(att)
                if done:
                    del self.running[jid]
                    if self.finished(att):
                        self.settle(j, att)
                    else:
                        self.interrupted(j, att)
            stop = os.path.exists(os.path.join(self.state, 'STOP'))
            todo = []
            for j in self.jobs:
                if j['id'] in self.running or self.decided(j):
                    continue
                if len(self.attempts(j)) >= self.a.max_attempts:
                    if j.get('gate') and not self.a.smoke:
                        self.stop(f'gate job failed {j["id"]} (max attempts)')
                    put(os.path.join(self.jdir(j), 'FAILED'), json.dumps(dict(why='max attempts', time=now())) + '\n')
                    self.log(f'FAILED {j["id"]}: max attempts')
                    continue
                todo.append(j)
            self.gate_guard()                                          # CD-02: before any launch of this round
            stop = os.path.exists(os.path.join(self.state, 'STOP'))
            if not self.running and (not todo or stop):                 # v2b: with STOP, exit once the running attempts are settled
                failed = [j['id'] for j in self.jobs if not os.path.exists(os.path.join(self.jdir(j), 'DONE'))]
                self.log('ALL DONE' if not failed and not stop else
                         ('STOPPED (no running jobs)' if stop else f'FINISHED WITH FAILURES {len(failed)}: {",".join(failed)}'))
                return 0 if not failed and not stop else (3 if stop else 2)
            if not stop:
                for j in todo:
                    self.gate_guard()                                  # correction 2 (CE-03): STOP re-checked before each launch
                    if os.path.exists(os.path.join(self.state, 'STOP')):
                        break
                    used = {}
                    for _, (_, g, _) in self.running.items():
                        used[g] = used.get(g, 0) + 1
                    cap = {}
                    for g in self.slots:
                        cap[g] = cap.get(g, 0) + 1
                    free = [g for g in sorted(cap, key=lambda g: (used.get(g, 0) - cap[g], g)) if used.get(g, 0) < cap[g]]
                    free = [g for g in free if self.gpu_free(g) >= (self.a.min_free_mib if j['task'] == 'mitbih' else 3000)]
                    if not free:
                        break
                    self.gate_guard()                                  # v4 (CF-04): the GPU query may take up to 30 s per GPU
                    if os.path.exists(os.path.join(self.state, 'STOP')):
                        break
                    self.launch(j, free[0], tab)
            time.sleep(POLL)


def fill_argv(man, j, log_root, smoke=0):
    ph = man['placeholders']
    out = [x.replace('{LOG}', log_root).replace('{MITDATA}', ph['{MITDATA}']).replace('{ETTDATA}', ph['{ETTDATA}']) for x in j['argv']]
    if smoke:
        out[out.index('-e') + 1] = str(smoke)
    return out


# -------------------------------------------------------------------------------------------------------- stored runs
def stored_dir(j):
    """The QA15 (MIT-BIH val stage, PE 0) / QA21 (ETT rule (b)) run folder of the same training line, or None."""
    import glob
    tag = j['argv'][j['argv'].index('--tag') + 1]
    s = j['seed']
    if j['task'] == 'mitbih':
        if not j.get('qa15_same'):
            return None
        g = sorted(glob.glob(f'{QA15_LOG}/*/*+{tag}+seed{s}+model+*/seed{s}_*'))
    else:
        if not j.get('qa21_same'):
            return None
        g = sorted(glob.glob(f'{QA21_LOG}/{j["dataset"]}/p96/*/*+{tag}+seed{s}+*/seed{s}_*'))
    return g[0] if len(g) == 1 else ('AMBIGUOUS' if g else None)


def stored_csv(j):
    d = stored_dir(j)
    if d in (None, 'AMBIGUOUS'):
        return None
    p = os.path.join(d, 'log', 'best_log_0.csv')                     # validation history only (never final+result.csv)
    return open(p).read().splitlines() if os.path.exists(p) else None


def stored_bytes(j, name='best_log_0.csv'):
    """CD-05: the raw bytes of a stored run's log file (validation history / best_epoch.txt), or None."""
    d = stored_dir(j)
    if d in (None, 'AMBIGUOUS'):
        return None
    p = os.path.join(d, 'log', name)
    return open(p, 'rb').read() if os.path.exists(p) else None


# -------------------------------------------------------------------------------------------------------- checks
def finite_rows(rows):
    for r in rows:
        for k, v in r.items():
            if k == 'epoch':
                continue
            try:
                x = float(v)
            except (TypeError, ValueError):
                return False
            if not math.isfinite(x):
                return False
    return True


def f1_from_conf(conf):
    n = len(conf)
    f1 = []
    for c in range(n):
        tp = conf[c][c]
        fp = sum(conf[r][c] for r in range(n)) - tp
        fn = sum(conf[c]) - tp
        f1.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.)
    return sum(f1) / n


def per_class(conf):
    """per-class F1 and accuracy (recall) of a 5 x 5 confusion matrix (rows = true classes)."""
    n = len(conf)
    f1, acc = [], []
    for c in range(n):
        tp = conf[c][c]
        fp = sum(conf[r][c] for r in range(n)) - tp
        fn = sum(conf[c]) - tp
        f1.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.)
        acc.append(tp / sum(conf[c]) if sum(conf[c]) else 0.)
    return f1, acc


def same_metric(a, b):
    """CD-04: two metric dicts of the same forward agree in every common field (the self-check flag aside)."""
    ka = set(a) - {'self_check_equal'}
    return ka == set(b) - {'self_check_equal'} and all(a[k] == b[k] for k in ka)


def reg_perms(n_pre, k=5):
    """CD-04: the registered prefix permutations (numpy default_rng(2000 + j), the identity skipped), recomputed here."""
    import numpy as np
    out = []
    for jj in range(k):
        g = np.random.default_rng(2000 + jj)
        while True:
            pp = g.permutation(n_pre)
            if any(int(x) != i for i, x in enumerate(pp)):
                break
        out.append([int(x) for x in pp])
    return out


def conf_problem(conf):
    """CC-05: a 5 x 5 matrix of non-negative integers whose row sums are the fixed validation class counts; None = fine."""
    if not (isinstance(conf, list) and len(conf) == 5 and all(isinstance(r, list) and len(r) == 5 for r in conf)):
        return 'confusion matrix not 5 x 5'
    if not all(isinstance(x, int) and not isinstance(x, bool) and x >= 0 for r in conf for x in r):
        return 'confusion matrix entries not non-negative integers'
    if [sum(r) for r in conf] != VAL_CLASS_COUNTS:
        return f'confusion row sums {[sum(r) for r in conf]} != validation class counts {VAL_CLASS_COUNTS}'
    return None


def replay_stop(vals, patience, max_epochs):
    """CC-03: the stopping rule on full-precision validation L1 values (one per epoch, in order): strictly below the best -> new best,
    wait 0; else wait + 1; the run stops after the first epoch with wait >= patience, at the latest after max_epochs epochs.
    Returns (epochs the rule runs, best epoch, stopped early, [(best epoch, wait) after each epoch]) over the given values; a history
    that ends before the rule stops gives epochs = len(vals) < max_epochs and stopped False (an incomplete run)."""
    best, be, wait, tr = math.inf, -1, 0, []
    for e, v in enumerate(vals):
        if v < best:
            best, be, wait = v, e, 0
        else:
            wait += 1
        tr.append((be, wait))
        if wait >= patience:
            return e + 1, be, True, tr
        if e + 1 >= max_epochs:
            return e + 1, be, False, tr
    return len(vals), be, False, tr


def rr_expect(j):
    """(rr_mode, rr_r, rr_alpha, trained extra searches) of the job from its argv (the defaults when the options are absent)."""
    a = j['argv']

    def opt(k, d):
        return a[a.index(k) + 1] if k in a else d
    mode, r, al = opt('--rr_mode', 'none'), int(opt('--rr_r', '1')), float(opt('--rr_alpha', '0.25'))
    want = {'F': 'none', 'S': 'none', 'M': 'none', 'D': 'none', 'fb': 'fb', 'nou': 'nou', 'inj': 'inj'}[j['cond']]
    if mode != want:
        raise ValueError(f'{j["id"]}: argv rr_mode {mode} for condition {j["cond"]}')
    return mode, r, al, (r if mode in ('fb', 'nou') else 0)


def metric_problem(j, res, where):
    """CC-05: one metric result of the evaluation (keys, finiteness, sample counts, confusion matrix)."""
    if not isinstance(res, dict):
        return f'{where}: missing'
    try:
        if j['task'] == 'mitbih':
            if not jint(res.get('n')) or res['n'] != VAL_N:                # correction 2 (CE-05): JSON types, not conversions
                return f'{where}: n {res.get("n")} != {VAL_N}'
            p = conf_problem(res.get('conf'))
            if p:
                return f'{where}: {p}'
            if not (isinstance(res.get('f1_c'), list) and isinstance(res.get('acc_c'), list)):
                return f'{where}: per-class metrics not lists'
            if not all(num(x) for x in [res['f1'], res['tot_acc']] + list(res['f1_c']) + list(res['acc_c'])):
                return f'{where}: a metric that is not a finite JSON number'
            if abs(f1_from_conf(res['conf']) - float(res['f1'])) > 1e-12:
                return f'{where}: F1 != the F1 of its confusion matrix'
            cf = res['conf']                                           # CD-04: per-class F1 / accuracy and the total accuracy
            f1c, accc = per_class(cf)
            if len(res['f1_c']) != 5 or len(res['acc_c']) != 5 or any(abs(a - float(b)) > 1e-12 for a, b in zip(f1c + accc, list(res['f1_c']) + list(res['acc_c']))):
                return f'{where}: per-class F1 / accuracy != the confusion matrix'
            if abs(sum(cf[i][i] for i in range(5)) / VAL_N - float(res['tot_acc'])) > 1e-12:
                return f'{where}: total accuracy != the confusion matrix'
        else:
            want = ETT_WINDOWS[j['dataset']] * 96 * 7
            if not jint(res.get('n')) or res['n'] != want:
                return f'{where}: n {res.get("n")} != {want} elements'
            if not all(num(res.get(k)) and res[k] >= 0 for k in ('mse', 'mae')):
                return f'{where}: mse / mae not finite non-negative JSON numbers'
    except (KeyError, TypeError, ValueError) as e:
        return f'{where}: {type(e).__name__} {e}'
    return None


def key(j, res):
    return res['f1'] if j['task'] == 'mitbih' else res['mse']


def reads_problem(j, reads, which):
    """CC-01: the ETT reads of a process: (train, val) for the training, (val,) for the evaluation; exactly the registered rows, and
    the process read exactly the bytes of those rows in the reading loop."""
    want = ETT_READS[j['dataset']] if which == 'train' else ETT_READS[j['dataset']][1:]
    nb = ETT_BYTES[j['dataset']] if which == 'train' else ETT_BYTES[j['dataset']][1:]
    path = os.path.join(REG_ETT_ROOT, j['dataset'] + '.csv')          # correction 2 (CE-02): the registered file (realpath recorded)
    if not isinstance(reads, list) or len(reads) != len(want):
        return f'ETT data reads {reads!r} (want {len(want)})'
    for r, (rows, d0, d1), b in zip(reads, want, nb):
        if not isinstance(r, dict) or (r.get('rows'), r.get('first_date'), r.get('last_date')) != (rows, d0, d1) or not jint(r.get('rows')):
            return f'ETT data read {r} != rows {rows} {d0} .. {d1}'
        if r.get('path') != path:
            return f'ETT data read path {r.get("path")} != the registered {path}'
        if not (jint(r.get('bytes')) and jint(r.get('rchar'))) or r['bytes'] != b or r['rchar'] != b:
            return f'ETT data read: bytes {r.get("bytes")} / read by the process {r.get("rchar")} != the registered {b}'
    if os.path.islink(path) or os.path.realpath(path) != path or not os.path.isfile(path):
        return f'the registered ETT file {path} is now a link / not a regular file'
    return None


def energy_problem(e, nsamp, params, cond):
    """correction 2 (CE-04 / CE-05 / CE-06): one syops energy record of eval_qa36.run_energy -> None or the problem. Every count a
    finite JSON number; ops, params and energy positive (MAC >= 0); the firing rate finite and >= 0 (no upper bound: syops counts the
    spikes of every call of a module, so the repeated searches of fb / nou can exceed 1 -- recorded as a flag by eval_flags);
    syn_energy_uJ = the formula of utils.get_energy_consumption on (AC, MAC); the registered neuron fields."""
    if not isinstance(e, dict):
        return 'missing'
    if not jint(e.get('n_samples')) or e['n_samples'] != nsamp:
        return f'n_samples {e.get("n_samples")!r} != {nsamp}'
    for q in ('total_op', 'ac_op', 'mac_op', 'params', 'syops_firing_rate', 'syn_energy_uJ'):
        if not num(e.get(q)):
            return f'{q} not a finite JSON number'
    if not (e['total_op'] > 0 and e['ac_op'] > 0 and e['params'] > 0 and e['syn_energy_uJ'] > 0 and e['mac_op'] >= 0
            and e['syops_firing_rate'] >= 0):
        return 'non-positive ops / params / energy or a negative MAC count / firing rate'
    if not jint(params) or int(round(e['params'])) != params:                                   # CD-04
        return 'params != the evaluation params'
    E_ac, E_mac = 0.9 * 1e-12, 4.6 * 1e-12                              # utils.get_energy_consumption(unit='u')
    uj = (E_ac * e['ac_op'] + E_mac * e['mac_op']) / 1e-6
    if abs(uj - e['syn_energy_uJ']) > 1e-12 * abs(uj):
        return 'syn_energy_uJ != 0.9 pJ x AC + 4.6 pJ x MAC'
    nr = e.get('neuron')
    if not isinstance(nr, dict) or sorted(nr) != sorted(NEURON_KEYS):
        return f'neuron fields {sorted(nr) if isinstance(nr, dict) else nr!r}'
    for q in NEURON_KEYS:
        if q == 'rho_neo' and cond == 'D':
            if nr[q] != 'None':
                return f'neuron rho_neo {nr[q]!r} of D (no Neocortex) != the string None'
        elif not num(nr[q]) or nr[q] < 0:
            return f'neuron {q} {nr[q]!r} not a finite non-negative JSON number'
    return None


def eval_flags(j, ev):
    """correction 2 (CE-06): supplementary flags of an evaluation (not failures)."""
    out = []
    for k in ('energy', 'energy_r0'):
        e = ev.get(k)
        if isinstance(e, dict) and num(e.get('syops_firing_rate')) and e['syops_firing_rate'] > 1:
            out.append(f'{k}: syops firing rate {e["syops_firing_rate"]:.6f} > 1 (counted over repeated module calls)')
    return out


def crosscheck_eval(j, ev, run, expect=None):
    """CC-05 / CC-14: the evaluation of job j on run folder `run`: provenance, settings, registered analyses with their required fields
    and sample counts, and the consistency of the analyses with the base evaluation. Returns a list of problems (empty = pass)."""
    P = []
    mode, r, al, depth = rr_expect(j)
    task = 'mitbih' if j['task'] == 'mitbih' else 'ett'
    if ev.get('eval_version') != 'v2':
        P.append(f'eval_version {ev.get("eval_version")}')
    if ev.get('job') != j['id']:
        P.append(f'job {ev.get("job")}')
    for k in ('source', 'manifest_sha', 'eval_sha'):
        if expect and expect.get(k) is not None and ev.get(k) != expect[k]:
            P.append(f'{k} {ev.get(k)} != {expect[k]}')
    if ev.get('run') != os.path.realpath(run):
        P.append('run path')
    if ev.get('task') != task:
        P.append(f'task {ev.get("task")}')
    got = (ev.get('rr_mode'), ev.get('rr_r'), ev.get('rr_alpha'), ev.get('trained_depth'))       # correction 2 (CE-05): JSON types
    if not (jint(got[1]) and num(got[2]) and jint(got[3])) or (got[0], got[1], float(got[2]), got[3]) != (mode, r, al, depth):
        P.append(f'rr settings {got} != {(mode, r, al, depth)}')
    if not (jint(ev.get('seed')) and jint(ev.get('n_tokens'))) or ev['seed'] != int(j['seed']) or ev['n_tokens'] != int(j['n_tokens']):
        P.append(f'seed / tokens {ev.get("seed")!r} / {ev.get("n_tokens")!r}')
    want = j['analyses'].split(',')
    if ev.get('analyses') != want:
        P.append(f'analyses {ev.get("analyses")} != {want}')
    base = ev.get('base')
    p = metric_problem(j, base, 'base')
    if p:
        return P + [p]
    want_sc = None if j['cond'] == 'D' else True
    if base.get('self_check_equal') is not want_sc:
        P.append(f'self-check {base.get("self_check_equal")} (registered {want_sc})')
    nsamp = VAL_N if task == 'mitbih' else ETT_WINDOWS[j['dataset']]
    if not jint(ev.get('params')) or ev['params'] <= 0:
        P.append(f'params {ev.get("params")!r} not a positive JSON integer')
    for k in (['energy'] + (['energy_r0'] if mode in ('fb', 'nou') else [])) if 'energy' in want else []:
        q = energy_problem(ev.get(k), nsamp, ev.get('params'), j['cond'])
        if q:
            P.append(f'{k}: {q}')
    if 'rsweep' in want:
        sw = ev.get('rsweep') or {}
        if sorted(sw) != [str(x) for x in range(6)]:
            P.append(f'rsweep keys {sorted(sw)}')
        else:
            P += [q for q in (metric_problem(j, sw[x], f'rsweep {x}') for x in sorted(sw)) if q]
            if not metric_problem(j, sw[str(depth)], 'rsweep') and not same_metric(sw[str(depth)], base):
                P.append('rsweep at the trained depth != base')
    if 'zeroshot' in want:
        zs = ev.get('zeroshot_fb') or {}
        if sorted(zs) != [str(x) for x in range(1, 6)]:
            P.append(f'zeroshot keys {sorted(zs)}')
        else:
            P += [q for q in (metric_problem(j, zs[x], f'zeroshot {x}') for x in sorted(zs)) if q]
    if 'events' in want:
        e = ev.get('events') or {}
        c = e.get('counts') or {}
        need = ('rows', 'eligible', 'A', 'B', 'rows_with_A', 'rows_with_B', 'A_nz', 'B_nz')
        cnt_ok = isinstance(c, dict) and sorted(c) == sorted(need) and all(jint(c.get(q)) and c[q] >= 0 for q in need)   # CE-05: no bool
        if not cnt_ok or c['A_nz'] > c['A'] or c['B_nz'] > c['B']:
            P.append(f'events counts {c}')
        else:                                                          # correction 2 (CE-04): rows = query rows of the first search
            rows = int(argv_last(j['argv'], '--hippo_T')) * nsamp * (7 if task == 'ett' else 1) * int(argv_last(j['argv'], '-nh')) * int(j['n_tokens'])
            if c['rows'] != rows:
                P.append(f'events rows {c["rows"]} != T_h x samples x channels x heads x tokens = {rows}')
            if c['A'] + c['B'] > c['eligible'] or c['eligible'] > c['rows'] * int(j['n_tokens']):
                P.append('events: A + B <= eligible <= rows x tokens does not hold')
            for kd in 'AB':
                if (c[kd] > 0) != (c[f'rows_with_{kd}'] > 0):
                    P.append(f'events {kd}: events > 0 and rows with events > 0 disagree')
        ch = e.get('change')
        if not isinstance(ch, dict) or sorted(ch) != sorted(EVENT_CHANGE_KEYS) or not all(num(ch[q]) and ch[q] >= 0 for q in EVENT_CHANGE_KEYS):
            P.append('events change fields missing / not finite non-negative JSON numbers')
        P += [q for q in (metric_problem(j, e.get(w), f'events {w}') for w in ('base', 'restore_A', 'restore_B')) if q]
        P += [q for q in (metric_problem(j, (e.get(f'ctl_{kd}') or {}).get(str(g)), f'events ctl_{kd} {g}') for kd in 'AB' for g in range(3)) if q]
        if sorted(e.get('ctl_mass') or {}) != sorted(f'{kd}{g}' for kd in 'AB' for g in range(3)) or sorted(e.get('current') or {}) != ['A', 'B']:
            P.append('events ctl_mass / current fields')
        elif cnt_ok:
            P += events_problems(e, c)
        if not metric_problem(j, e.get('base'), 'events base') and not same_metric(e['base'], base):
            P.append('events base != base')
    if 'dep' in want:
        d = ev.get('dep') or {}
        if not (jint(d.get('n_tokens')) and jint(d.get('n_pre')) and isinstance(d.get('perms'), list)) or d['n_tokens'] != int(j['n_tokens']) \
                or d['n_pre'] != int(j['n_tokens']) // 2 or len(d['perms']) != 5 or not all(isinstance(x, dict) for x in d['perms']):
            P.append('dep tokens / n_pre / permutations')
        else:
            P += [q for q in (metric_problem(j, x.get('metric'), f'dep perm {i}') for i, x in enumerate(d['perms'])) if q]
            try:
                if not all(num(x.get(q)) and x[q] >= 0 for x in d['perms'] for q in ('mem_rel', 'score_rel', 'attn_rel')):
                    P.append('dep: relative changes not finite non-negative JSON numbers')
                if [x.get('perm') for x in d['perms']] != reg_perms(int(j['n_tokens']) // 2):          # CD-04
                    P.append('dep: permutations != the registered ones')
                if task == 'mitbih' and not all(num(x.get('flip')) and 0. <= x['flip'] <= 1. for x in d['perms']):
                    P.append('dep: flip missing / outside [0, 1]')
            except (KeyError, TypeError, ValueError) as ex:
                P.append(f'dep fields {type(ex).__name__} {ex}')
        if metric_problem(j, d.get('base'), 'dep base') or not same_metric(d['base'], base):
            P.append('dep base != base')
    if task == 'mitbih' and 'energy' in want and ev.get('val_result_files') not in (expect or {}).get('val_result_files', ('written', 'identical')):
        P.append(f'val_result_files {ev.get("val_result_files")}')
    if task == 'ett':
        q = reads_problem(j, ev.get('data_read'), 'eval')
        if q:
            P.append(q)
    return P


def events_problems(e, c):
    """CD-04: internal consistency of the event analysis: control masses (3 draws: the same events and total |delta|; applied <= total;
    total count = the event count), intervention sizes (finite, non-negative; total |delta| = the restored score mass), and with no event
    of a kind: restore / controls = the base metric and zero sizes."""
    P = []
    try:
        for kd in 'AB':
            n = int(c[kd])
            if not (c[kd] <= c['eligible'] and c[f'rows_with_{kd}'] <= c['rows'] and c[f'rows_with_{kd}'] <= c[kd]):
                P.append(f'events {kd}: counts not consistent')
            ms = [e['ctl_mass'][f'{kd}{g}'] for g in range(3)]
            cur = e['current'][kd]
            if not (isinstance(cur, dict) and isinstance(cur.get('ctl_rel'), dict) and sorted(cur['ctl_rel']) == ['0', '1', '2']):
                P.append(f'events {kd}: intervention size fields')
                continue
            raw = [cur.get('restore_abs'), cur.get('restore_rel')] + [cur['ctl_rel'][str(g)] for g in range(3)]
            if not all(num(v) and v >= 0 for v in raw):                 # correction 2 (CE-05): JSON numbers (the judge uses them raw)
                P.append(f'events {kd}: intervention sizes missing / not finite non-negative JSON numbers')
                continue
            vals = [float(v) for v in raw]
            if not all(isinstance(m, dict) and jint(m.get('applied_n')) and jint(m.get('total_n')) and num(m.get('applied_abs'))
                       and num(m.get('total_abs')) for m in ms):
                P.append(f'events {kd}: control mass fields not JSON integers / finite numbers')
                continue
            for m in ms:
                if not (int(m['total_n']) == n and 0 <= int(m['applied_n']) <= int(m['total_n']) and float(m['total_abs']) >= 0.
                        and 0. <= float(m['applied_abs']) <= float(m['total_abs']) * (1 + 1e-6) + 1e-9):
                    P.append(f'events {kd}: control mass {m} (events {n})')
                if int(m['applied_n']) == 0 and float(m['applied_abs']) != 0.:   # v4 (CF-05): nothing applied -> exactly 0
                    P.append(f'events {kd}: no control key applied, but an applied mass {m["applied_abs"]}')
                if kd == 'B' and abs(float(m['applied_abs']) - float(m['total_abs'])) > 1e-3 * max(1., float(m['total_abs'])):
                    P.append(f'events B: applied control mass {m["applied_abs"]} != the total mass {m["total_abs"]} (every B event is '
                             'applied)')
            # correction 2 (CE-04): matched_perturbation applies min(events, non-event eligible keys) per row, a number that does not
            # depend on the draw; for B it is every event (a row has at most ceil(n / 4) B events and n >= 2, so at least as many
            # non-event eligible keys); with no event of the kind every mass entry is exactly 0
            if len({m['applied_n'] for m in ms}) != 1:
                P.append(f'events {kd}: applied control count differs between the draws')
            if kd == 'B' and any(m['applied_n'] != m['total_n'] for m in ms):
                P.append('events B: applied control count != the event count (impossible for B)')
            if n == 0 and any(m[q] != 0 for m in ms for q in ('applied_n', 'total_n', 'applied_abs', 'total_abs')):
                P.append(f'events {kd}: no event, but a control mass entry is not 0')
            if len({float(m['total_abs']) for m in ms}) != 1:
                P.append(f'events {kd}: total |delta| differs between the control draws')
            if abs(float(ms[0]['total_abs']) - float(cur['restore_abs'])) > 1e-3 * max(1., float(cur['restore_abs'])):
                P.append(f'events {kd}: total |delta| {ms[0]["total_abs"]} != restored score mass {cur["restore_abs"]}')
            if n == 0 and (any(v != 0 for v in vals) or not same_metric(e[f'restore_{kd}'], e['base'])
                           or not all(same_metric(e[f'ctl_{kd}'][str(g)], e['base']) for g in range(3))):
                P.append(f'events {kd}: no event, but the restore / controls differ from the base or the sizes are not 0')
    except (KeyError, TypeError, ValueError) as ex:
        P.append(f'events fields {type(ex).__name__} {ex}')
    return P


def cfg_problem(j, cfg, argv):
    """CD-04: the saved configuration against the job: task data, patch / stride / padding, the control flags of the condition."""
    def opt(k):
        return argv_last(argv, k)
    want = dict(patch_size=int(j['patch']), neo_shuffle=(j['cond'] == 'S'), neo_memoryless=(j['cond'] == 'M'), hippo_ssa=(j['cond'] == 'D'),
                neo_dh=0,
                # correction 2 (CE-07): one validation per epoch, the stored attention scale, T_h and the heads of the events' row count
                val_per_epoch=1, attn_scale_mult=1.0, hippo_T=int(opt('--hippo_T')), num_heads=int(opt('-nh')))
    if j['task'] == 'mitbih':
        want.update(token_step=int(j['stride']), token_lpad=int(j['lpad'] or 0), token_pad=1, data='UEA', data_path='ECG', seq_len=187)
    else:                                                              # CE-07: ETT tokens from patch 8 / stride 4 only (no grid options)
        want.update(data=j['dataset'], data_path=f'{j["dataset"]}.csv', seq_len=96, pred_len=96, token_step=0, token_pad=0, token_lpad=0,
                    features='M')
    bad = {k: (cfg.get(k, '<missing>'), v) for k, v in want.items()
           if k not in cfg or (bool(cfg.get(k)) if isinstance(v, bool) else cfg.get(k)) != v}     # CE-07: a missing key is a problem
    reg_root = REG_MIT_ROOT if j['task'] == 'mitbih' else REG_ETT_ROOT                              # correction 2 (CE-02)
    if os.path.realpath(str(cfg.get('root_path'))) != os.path.realpath(str(opt('--root_path'))) or opt('--root_path') != reg_root:
        bad['root_path'] = (cfg.get('root_path'), opt('--root_path'), reg_root)
    return f'config.pt != the job: {bad}' if bad else None


def argv_last(argv, k):
    """the value of the last occurrence of option k in argv (argparse keeps the last), or None."""
    idx = [i for i, x in enumerate(argv) if x == k]
    return argv[idx[-1] + 1] if idx and idx[-1] + 1 < len(argv) else None


def check_attempt(j, att, log_root, argv, smoke=False, eval_path=None, expect=None):
    """The completion checks of one attempt (the judge, summarize_qa36.py, repeats them from the raw files). v2: CC-03 / CC-05."""
    def bad(why, retry=False):
        return dict(ok=False, retry=retry, why=why)
    tr = open(os.path.join(att, 'train.rc')).read().strip()
    if tr != '0':
        return bad(f'train rc {tr}', retry=True)
    eval_path = eval_path or os.path.join(att, 'eval.json')
    erc = os.path.join(os.path.dirname(eval_path), 'eval.rc')
    er = open(erc).read().strip() if os.path.exists(erc) else 'missing'
    if er != '0':
        return bad(f'eval rc {er} ({erc})', retry=False)
    run = open(os.path.join(att, 'run_dir.txt')).read().strip()
    if not run.startswith(log_root + '/'):
        return bad('run folder outside the attempt log root')
    mk = json.load(open(os.path.join(run, 'log', 'qa36_run.json')))
    if set(mk) != {'start', 'end'} or mk['start'].get('mode') != 'val_only' or mk['end'].get('mode') != 'val_only':
        return bad(f'start / end records {sorted(mk)}')
    if mk['start'].get('argv') != argv:
        return bad('start record argv != the manifest argv')
    E = int(argv[argv.index('-e') + 1])
    if int(mk['start'].get('seed', -1)) != int(j['seed']) or int(mk['start'].get('epochs', -1)) != E:
        return bad(f'start record seed / epochs {mk["start"].get("seed")} / {mk["start"].get("epochs")}')
    if os.path.realpath(str(mk['end'].get('weights'))) != os.path.realpath(os.path.join(run, 'model_state', 'best+model.pt')) \
            or not os.path.exists(os.path.join(run, 'model_state', 'best+model.pt')):
        return bad(f'end record weights {mk["end"].get("weights")}')
    import torch                                                       # the saved configuration (what the evaluation loads)
    cfg = torch.load(os.path.join(run, 'model_state', 'config.pt'), map_location='cpu')
    mode, r, al, depth = rr_expect(j)
    if (int(cfg.get('seed', -1)), int(cfg.get('val_only', 0) or 0), str(cfg.get('rr_mode', 'none') or 'none'), int(cfg.get('rr_r', 1)),
            float(cfg.get('rr_alpha', 0.25))) != (int(j['seed']), 1, mode, r, al):
        return bad('config.pt seed / val_only / rr settings != the job')
    if j['task'] == 'mitbih' and (not cfg.get('mitbih_val') or cfg.get('test')):
        return bad('config.pt: MIT-BIH without --mitbih_val or with --test')
    q = cfg_problem(j, cfg, argv)
    if q:
        return bad(q)
    if not smoke and E != REG_EPOCHS['mitbih' if j['task'] == 'mitbih' else 'ett']:       # CD-11: the registered cap
        return bad(f'{E} epochs in the argv != the registered {REG_EPOCHS}')
    rows = list(csv.DictReader(open(os.path.join(run, 'log', 'best_log_0.csv'))))
    ep = [int(x['epoch']) for x in rows]
    if ep != list(range(len(ep))) or not ep:
        return bad(f'epochs not contiguous from 0: {ep[:5]}...')
    if not finite_rows(rows):
        return bad('a non-finite value in the validation history')
    out = dict(ok=True, run=run, epochs_logged=len(ep), eval_path=eval_path)
    if j['task'] == 'mitbih':
        if len(ep) != E or int(mk['end'].get('epochs_run', -1)) != E:
            return bad(f'MIT-BIH: {len(ep)} epochs logged, end record {mk["end"].get("epochs_run")}, registered {E}')
        so = open(os.path.join(att, 'train.stdout'), errors='replace').read()
        confs = re.findall(r'^\[CONFUSION\] (.*)$', so, flags=re.M)
        if len(confs) != E:
            return bad(f'{len(confs)} confusion lines for {E} epochs')
        conf = [[int(x) for x in row.split()] for row in confs[-1].split(' | ')]
        p = conf_problem(conf)
        if p:
            return bad(f'last training confusion matrix: {p}')
        if not re.fullmatch(r'0\.\d{6}|1\.000000', rows[-1]['val_f1']):   # correction 2: the registered 6-decimal string (W_GAP)
            return bad(f'the last logged val_f1 is not a 6-decimal value in [0, 1]')
        f1c = f1_from_conf(conf)
        if abs(f1c - float(rows[-1]['val_f1'])) > 1e-6:
            return bad(f'confusion-matrix F1 {f1c:.6f} != logged {rows[-1]["val_f1"]}')
        out.update(val_f1_csv=float(rows[-1]['val_f1']), val_f1_str=rows[-1]['val_f1'], val_f1_conf=f1c, conf_last=conf)
    else:
        q = reads_problem(j, mk['start'].get('data_read'), 'train')
        if q:
            return bad(q)
        be = open(os.path.join(run, 'log', 'best_epoch.txt')).read().split()
        n_run, best_ep = int(be[2]), int(be[0])
        if n_run != len(ep) or n_run != int(mk['end'].get('epochs_run', -1)) or best_ep != int(mk['end'].get('best_epoch', -2)):
            return bad('ETT: epochs_run / best_epoch disagree between best_epoch.txt, the history and the end record')
        P = int(argv[argv.index('--patience') + 1])
        if P != REG_PATIENCE:                                          # CD-11
            return bad(f'patience {P} != the registered {REG_PATIENCE}')
        hist = json.load(open(os.path.join(run, 'log', 'qa36_val_hist.json')))
        H = hist['epochs']
        if [int(h['epoch']) for h in H] != ep or int(hist.get('patience', -1)) != P or int(hist.get('max_epochs', -1)) != E:
            return bad('ETT: the full-precision history epochs / patience / cap != the run')
        if not all(math.isfinite(float(h[q])) for h in H for q in ('val_l1', 'val_mse', 'val_mae', 'train_l1', 'lr')):
            return bad('ETT: a non-finite value in the full-precision history')
        vals = [float(h['val_l1']) for h in H]
        n_rule, be_rule, stopped, trace = replay_stop(vals, P, E)       # CC-03: the stop from the values, not from the printed lines
        if n_rule != n_run or not (stopped or n_run == E):
            return bad(f'ETT: the rule (patience {P}, at most {E} epochs) stops after {n_rule} epochs '
                       f'({"early" if stopped else "cap / incomplete"}), the run ran {n_run}')
        if be_rule != best_ep:
            return bad(f'ETT: best epoch {best_ep} != the rule {be_rule}')
        if be[1] != f'{vals[be_rule]:.6f}':                             # CD-11: the best L1 of best_epoch.txt
            return bad(f'ETT: best_epoch.txt best L1 {be[1]} != {vals[be_rule]:.6f}')
        for e, h in enumerate(H):
            if (int(h['best_epoch']), int(h['wait']), bool(h['stop'])) != (trace[e][0], trace[e][1], stopped and e == n_rule - 1):
                return bad(f'ETT: epoch {e} best / wait / stop {h["best_epoch"]} / {h["wait"]} / {h["stop"]} != the rule {trace[e]}')
            if [rows[e]['train_loss'], rows[e]['val_loss'], rows[e]['val_mse'], rows[e]['val_mae']] != \
                    [f'{h["train_l1"]:.6f}', f'{h["val_l1"]:.6f}', f'{h["val_mse"]:.6f}', f'{h["val_mae"]:.6f}']:
                return bad(f'ETT: epoch {e} csv row != the full-precision history')
        if (mk['end'].get('stop'), int(mk['end'].get('wait', -1)), int(mk['end'].get('patience', -1))) != \
                ('early' if stopped else 'cap', trace[-1][1], P):
            return bad('ETT: end record stop / wait / patience != the rule')
        so = open(os.path.join(att, 'train.stdout'), errors='replace').read()
        pl = re.findall(r'^epoch (\d+) \(lr=(\S+)\) train L1 (\S+) val L1 (\S+) \(best (\S+) @ (-?\d+)\)', so, flags=re.M)
        want_pl = [(str(e), f'{H[e]["lr"]:.3e}', f'{H[e]["train_l1"]:.5f}', f'{H[e]["val_l1"]:.5f}', f'{vals[trace[e][0]]:.5f}', str(trace[e][0]))
                   for e in range(n_rule)]                             # CD-11: every printed field of every epoch line
        if pl != want_pl or (('Early stopping' in so) != stopped):
            return bad('ETT: the printed epoch lines (lr / train / val / best L1, best epoch) or early-stopping line disagree with the rule')
        for sub, w in (('last', 'last'), ('', 'best')):
            fp = json.load(open(os.path.join(run, 'log', sub, 'full_precision.json')))
            if fp.get('split') != 'val' or fp.get('weights') != w or not all(num(fp.get(k)) and fp[k] >= 0 for k in ('mse', 'mae')) \
                    or not jint(fp.get('n')) or fp['n'] != ETT_WINDOWS[j['dataset']] * 96 * 7:            # CD-04: n; CE-05: JSON types, >= 0
                return bad(f'ETT: {sub or "best"} full_precision.json split / weights / finite non-negative JSON numbers / n')
        out.update(epochs_run=n_run, best_epoch=best_ep, stopped_early=stopped)
    ev = json.load(open(eval_path))
    probs = crosscheck_eval(j, ev, run, expect)
    if probs:
        return bad('evaluation: ' + '; '.join(probs[:6]))
    out['flags'] = eval_flags(j, ev)                                    # correction 2 (CE-06): recorded, not failures
    if j['task'] == 'mitbih':
        out['eval_minus_csv_f1'] = ev['base']['f1'] - out['val_f1_csv']
        out['eval_conf_equals_training_last'] = ev['base']['conf'] == out['conf_last']
        if abs(out['eval_minus_csv_f1']) > 1e-3:
            return bad(f'evaluation F1 {ev["base"]["f1"]:.6f} vs logged {out["val_f1_csv"]:.6f} (> 1e-3)')
    else:
        fp = json.load(open(os.path.join(run, 'log', 'last', 'full_precision.json')))
        out['eval_minus_final_mse'] = ev['base']['mse'] - float(fp['mse'])
        if abs(out['eval_minus_final_mse']) > 1e-4 * float(fp['mse']):
            return bad(f'evaluation MSE {ev["base"]["mse"]:.6f} vs final_test {fp["mse"]:.6f}')
    if not smoke and (j.get('qa15_same') or j.get('qa21_same')):
        out['stored_dir'] = stored_dir(j)
        same = True
        for name in ('best_log_0.csv',) + (('best_epoch.txt',) if j['task'] != 'mitbih' else ()):
            ref = stored_bytes(j, name)                                  # CD-05: raw bytes
            new = open(os.path.join(run, 'log', name), 'rb').read()
            out[f'stored_sha256 {name}'] = hashlib.sha256(ref).hexdigest() if ref is not None else None
            out[f'new_sha256 {name}'] = hashlib.sha256(new).hexdigest()
            same = same and ref is not None and ref == new
        out['stored_identical'] = same
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--state', required=True)
    ap.add_argument('--slots', required=True)
    ap.add_argument('--smoke', type=int, default=0)
    ap.add_argument('--only', default='')
    ap.add_argument('--min_free_mib', type=int, default=9000)
    ap.add_argument('--max_attempts', type=int, default=2)
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))           # correction 2 (CE-09): a stopped driver is not a success
    sys.exit(Driver(a).run())


if __name__ == '__main__':
    main()
