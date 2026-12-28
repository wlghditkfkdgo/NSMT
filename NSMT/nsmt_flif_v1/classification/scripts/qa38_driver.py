"""MODI 2026-12-28 (qa38 / E40; pre-registered in docs/MODI_PROJECT_LOG.md): the job queue of qa38 (from qa37_driver.py).

usage (from NSMT/ of the run checkout, in tmux):
  python3 -I -B nsmt_flif_v1/classification/scripts/qa38_driver.py --manifest <json> --manifest_sha <sha256> --state <dir>
          [--gpus 0,1,2,3] [--per_gpu 4] [--mem_cap 44000] [--min_disk 15] [--max_attempts 3] [--also <state dir of another queue>]

Jobs start in the manifest order (long ones first); a free place takes the next job. A job starts on a GPU when fewer than --per_gpu jobs of
this queue run there, the sum of the jobs' memory needs (MiB) stays below --mem_cap, and the GPU itself has that much memory free
(nvidia-smi; other programs count). With --also, the running jobs of the other queue take places here too (they are only counted, never
touched). Below --min_disk GiB of free space (state and log disks) nothing new starts.
An attempt = <state>/jobs/<id>/a<k>/ (never reused): a detached wrapper in its own session holds <attempt>/run.lock (flock; inherited by
every process it starts), runs the command(s) and writes job.rc last. The driver can be killed and started again: a held lock = still running;
no lock and no job.rc = interrupted -> a new attempt. A finished attempt is checked (qa38_checks / qa38_ad_checks): <id>/DONE or <id>/FAILED.
A command that ends with an error is tried again up to --max_attempts (out of GPU memory: logged as OOM, the memory need of the job times
1.5); a failed check is not tried again. <state>/STOP stops new launches.
Exit code 0 = every job DONE, 2 = some FAILED, 3 = stopped.
"""
import argparse
import fcntl
import glob
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CLS = os.path.abspath(os.path.join(HERE, '..'))
NSMT = os.path.abspath(os.path.join(CLS, '..', '..'))
PY = '/home/yschoi/.conda/envs/snn_recall/bin/python'
ENVLIB = '/home/yschoi/.conda/envs/snn_recall/lib'
Q = lambda c: ' '.join(shlex.quote(str(x)) for x in c)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def put(p, text):
    with open(p + '.tmp', 'w') as f:
        f.write(text)
    os.replace(p + '.tmp', p)


def lock_held(att):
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


# ---------------------------------------------------------------- commands per kind: (shell text that ends with RC set)
def body_p(d, j, att, lr, gpu):
    """8/8 training on the training fold (--val_only 1), then the validation-only evaluation of the last-epoch weights."""
    argv = [PY] + [x.replace('{LOG}', lr).replace('{MITDATA}', d.ph['{MITDATA}']) for x in j['argv']]
    ev = [PY, '-I', '-B', os.path.join(CLS, 'eval_qa37.py'), '--mode', 'p1', '--orders', 'own', '--energy', '1', '--write_log', '1', '--data', d.ph['{MITDATA}'],
          '--out', os.path.join(att, 'out'), '--cond', j['cond'], '--seed', j['seed'], '--job', j['id'], '--source', d.source]
    return (f'(cd {shlex.quote(CLS)} && {Q(argv)}) > train.stdout 2>&1; RC=$?; echo $RC > train.rc; if [ $RC = 0 ]; then '
            f'RUN=$(find {shlex.quote(lr)} -name qa36_run.json -path "*/log/qa36_run.json" | sed "s#/log/qa36_run.json##"); echo "$RUN" > run_dir.txt; '
            f'{Q(ev)} --run "$RUN" > eval.stdout 2>&1; RC=$?; fi' + gate_weights(j))


def body_t(d, j, att, lr, gpu):
    """11 patches: the stored runner, one RESULT row in <attempt>/res/raw.txt, the console of the training in <log root>/*.stdout."""
    env = dict(kv.split('=', 1) for kv in j['env'].split())
    env.update(PY=PY, SUITE=j['suite'], RES=os.path.join(att, 'res'), LOG=lr, DATA=d.ph['{MITDATA}'], THREADS='4')
    run = ['env'] + [f'{k}={v}' for k, v in env.items()] + ['bash', os.path.join(CLS, 'scripts', 'run_mitbih4.sh'), j['seed'], gpu]
    return (f'{Q(run)} > runner.stdout 2>&1; RC=$?; cat {shlex.quote(lr)}/mitbih_*.stdout > console.txt; '
            f'sed -n "s/^RESULT .* dir=//p" res/raw.txt > run_dir.txt' + gate_weights(j))


def gate_weights(j):
    if not j.get('gate'):
        return ''
    g = j['gate']
    return (f'; if [ $RC = 0 ]; then {Q([PY, "-I", "-B", os.path.join(HERE, "qa38_same_weights.py")])} "$(cat run_dir.txt)" '
            f'{shlex.quote(g["run"])} {g["weights_sha"]} weights_cmp.json > weights.stdout 2>&1; RC=$?; fi')


BODY = {'p': body_p, 't': body_t}


def checks():
    import qa38_checks
    c = dict(qa38_checks.CHECK)
    if os.path.exists(os.path.join(HERE, 'qa38_ad_checks.py')):        # the anomaly-detection part (registered separately)
        import qa38_ad_checks
        c.update(qa38_ad_checks.CHECK)
        BODY.update(qa38_ad_checks.BODY)
    return c


class Driver:
    def __init__(self, a):
        self.a = a
        self.state = os.path.abspath(a.state)
        os.makedirs(os.path.join(self.state, 'jobs'), exist_ok=True)
        self.lockf = open(os.path.join(self.state, 'driver.lock'), 'w')
        try:
            fcntl.flock(self.lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit('another driver holds the lock')
        if sha256(a.manifest) != a.manifest_sha:
            raise SystemExit('manifest sha256')
        man = json.load(open(a.manifest))
        self.jobs = sorted(man['jobs'], key=lambda j: j['order'])
        if len({j['id'] for j in self.jobs}) != len(self.jobs):
            raise SystemExit('duplicate job ids')
        self.ph, self.exp = man['placeholders'], man['exp']
        self.check = checks()
        self.source = subprocess.run(['git', '-C', NSMT, 'rev-parse', 'HEAD'], stdout=subprocess.PIPE, text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git', '-C', NSMT, 'status', '--porcelain', '--untracked-files=no'], stdout=subprocess.PIPE, text=True, check=True).stdout
        if dirty.strip() and not a.allow_dirty:
            raise SystemExit(f'the checkout has changed tracked files:\n{dirty}')
        self.mem = {j['id']: int(j['mem']) for j in self.jobs}
        self.low = 0.
        self.children = []
        self.log(f'driver start pid {os.getpid()} manifest {a.manifest_sha[:12]} source {self.source} gpus {a.gpus} per_gpu {a.per_gpu} mem_cap {a.mem_cap}')

    def log(self, msg):
        line = f'{now()} {msg}'
        print(line, flush=True)
        with open(os.path.join(self.state, 'events.log'), 'a') as f:
            f.write(line + '\n')

    def jd(self, j):
        return os.path.join(self.state, 'jobs', j['id'])

    def attempts(self, j):
        d = self.jd(j)
        return sorted(int(x[1:]) for x in os.listdir(d) if re.fullmatch(r'a\d+', x)) if os.path.isdir(d) else []

    def decided(self, j):
        return any(os.path.exists(os.path.join(self.jd(j), x)) for x in ('DONE', 'FAILED'))

    def lroot(self, j, k):
        base = CLS if j['part'] == 'mit' else os.path.join(NSMT, 'nsmt_flif_v1', 'anomaly_detection')
        return os.path.join(base, 'log', j.get('suite', f'flif-v1-{self.exp}'), j['id'], f'a{k}')

    def launch(self, j, gpu):
        k = (self.attempts(j) or [0])[-1] + 1
        att = os.path.join(self.jd(j), f'a{k}')
        os.makedirs(att)
        lr = self.lroot(j, k)
        os.makedirs(lr)                                                # an existing log root is an error (never reused)
        put(os.path.join(att, 'lroot.txt'), lr + '\n')
        body = BODY[j['kind']](self, j, att, lr, gpu)
        script = f'cd {shlex.quote(att)}; exec 9>>run.lock; flock -w 60 9 || exit 98; {body}; echo $RC > job.rc.tmp; mv -f job.rc.tmp job.rc'
        env = {'PATH': '/usr/bin:/bin', 'HOME': os.environ.get('HOME', '/home/yschoi'), 'CUDA_VISIBLE_DEVICES': str(gpu), 'OMP_NUM_THREADS': '4',
               'LD_LIBRARY_PATH': ENVLIB, 'LANG': 'C.UTF-8'}
        put(os.path.join(att, 'cmd.json'), json.dumps(dict(id=j['id'], attempt=k, gpu=gpu, mem=self.mem[j['id']], script=script, env=env, source=self.source,
                                                           manifest_sha=self.a.manifest_sha, time=now()), indent=1))
        p = subprocess.Popen(['bash', '-c', script, f'qa38:{att}'], cwd=att, env=env, stdin=subprocess.DEVNULL,
                             stdout=open(os.path.join(att, 'wrapper.out'), 'w'), stderr=subprocess.STDOUT, start_new_session=True)
        put(os.path.join(att, 'launch.json'), json.dumps(dict(pid=p.pid, gpu=gpu, time=now())))
        self.log(f'launch {j["id"]} a{k} gpu {gpu} pid {p.pid}')
        t0 = time.time()                                               # the wrapper must hold the lock before the next look
        while time.time() - t0 < 30 and not lock_held(att) and not os.path.exists(os.path.join(att, 'job.rc')):
            time.sleep(.2)
        self.children.append(p)

    def oom(self, att):
        for f in glob.glob(os.path.join(att, '*.stdout')) + [os.path.join(att, 'console.txt')]:
            if os.path.exists(f) and re.search(r'out of memory|OutOfMemoryError', open(f, errors='replace').read()[-20000:]):
                return True
        return False

    def look(self, j):
        """the state of job j: 'decided' | (gpu) running | None = may be launched."""
        if self.decided(j):
            return 'decided'
        ks = self.attempts(j)
        if not ks:
            return None
        att = os.path.join(self.jd(j), f'a{ks[-1]}')
        if lock_held(att):
            return json.load(open(os.path.join(att, 'cmd.json')))['gpu']
        rcp = os.path.join(att, 'job.rc')
        if os.path.exists(rcp) and not os.path.exists(os.path.join(att, 'check.json')):
            rc = open(rcp).read().strip()
            why, retry = '', False
            if rc != '0':
                why, retry = f'rc {rc}', True
                if self.oom(att):
                    why += ' OOM'
                    self.mem[j['id']] = min(int(self.mem[j['id']] * 1.5), self.a.mem_cap)
            else:
                try:
                    why = self.check[j['kind']](j, att)
                except Exception as e:
                    why = f'check error {type(e).__name__}: {e}'
            put(os.path.join(att, 'check.json'), json.dumps(dict(ok=not why, why=why, retry=retry, time=now())))
            if not why:
                put(os.path.join(self.jd(j), 'DONE'), json.dumps(dict(attempt=f'a{ks[-1]}', time=now())) + '\n')
                self.log(f'DONE {j["id"]} a{ks[-1]}')
                return 'decided'
            self.log(f'attempt not accepted {j["id"]} a{ks[-1]}: {why}')
            if not retry:
                put(os.path.join(self.jd(j), 'FAILED'), json.dumps(dict(attempt=f'a{ks[-1]}', why=why, time=now())) + '\n')
                return 'decided'
        elif not os.path.exists(rcp):
            self.log(f'attempt interrupted {j["id"]} a{ks[-1]}')
        if ks[-1] >= self.a.max_attempts:
            put(os.path.join(self.jd(j), 'FAILED'), json.dumps(dict(why='attempts used up', time=now())) + '\n')
            self.log(f'FAILED {j["id"]}: attempts used up')
            return 'decided'
        return None

    def gpu_free(self):
        o = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], stdout=subprocess.PIPE, text=True)
        return {int(l.split(',')[0]): int(l.split(',')[1]) for l in o.stdout.splitlines() if l.strip()}

    def others(self):
        """[(gpu, memory need)] of the running jobs of the other queues (--also)."""
        out = []
        for s in filter(None, self.a.also.split(',')):
            for c in glob.glob(os.path.join(s, 'jobs', '*', 'a*', 'cmd.json')):
                if not os.path.exists(os.path.join(os.path.dirname(c), 'job.rc')) and lock_held(os.path.dirname(c)):
                    j = json.load(open(c))
                    out.append((int(j['gpu']), int(j['mem'])))
        return out

    def disk_low(self):
        g = min(shutil.disk_usage(p).free for p in (self.state, CLS)) / 2 ** 30
        if g < self.a.min_disk:
            if time.time() - self.low > 1800:
                self.log(f'disk: {g:.1f} GiB free, below {self.a.min_disk}: no new launches')
                self.low = time.time()
            return True
        return False

    def run(self):
        gpus = [int(g) for g in self.a.gpus.split(',')]
        young = {}                                                     # job -> launch time: its memory may not be allocated yet
        while True:
            for p in self.children:
                p.poll()
            st = {j['id']: self.look(j) for j in self.jobs}
            stop = os.path.exists(os.path.join(self.state, 'STOP'))
            run = [j for j in self.jobs if isinstance(st[j['id']], int)]
            todo = [j for j in self.jobs if st[j['id']] is None]
            if todo and not stop and not self.disk_low():
                free = self.gpu_free()
                n = {g: sum(1 for j in run if st[j['id']] == g) for g in gpus}
                use = {g: sum(self.mem[j['id']] for j in run if st[j['id']] == g) for g in gpus}
                for g, m in self.others():
                    if g in n:
                        n[g] += 1; use[g] += m
                for g in gpus:                                         # memory a just-started job has not taken yet
                    free[g] = free.get(g, 0) - sum(self.mem[j['id']] for j in run if st[j['id']] == g and time.time() - young.get(j['id'], 0) < 240)
                for j in todo:
                    m = self.mem[j['id']]
                    ok = [g for g in gpus if n[g] < self.a.per_gpu and use[g] + m <= self.a.mem_cap and free[g] >= m + 1000]
                    if not ok:
                        break                                          # keep the order: the next job in the list goes first
                    g = min(ok, key=lambda q: (n[q], use[q], q))
                    self.launch(j, g)
                    young[j['id']] = time.time()
                    n[g] += 1; use[g] += m; free[g] -= m
            if not run and (stop or not todo):
                bad = [j['id'] for j in self.jobs if os.path.exists(os.path.join(self.jd(j), 'FAILED'))]
                und = [j['id'] for j in self.jobs if not self.decided(j)]
                if stop and und:
                    self.log(f'STOPPED: {len(und)} jobs left'); return 3
                self.log(f'ALL DONE ({len(self.jobs)})' if not bad else f'FINISHED WITH FAILURES: {bad}')
                return 2 if bad else 0
            time.sleep(self.a.poll)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--manifest_sha', required=True)
    ap.add_argument('--state', required=True)
    ap.add_argument('--gpus', default='0,1,2,3')
    ap.add_argument('--per_gpu', type=int, default=4)
    ap.add_argument('--mem_cap', type=int, default=44000)
    ap.add_argument('--min_disk', type=float, default=15.)
    ap.add_argument('--max_attempts', type=int, default=3)
    ap.add_argument('--poll', type=float, default=10.)
    ap.add_argument('--also', default='', help='state folders of other queues (comma separated): their running jobs are counted')
    ap.add_argument('--allow_dirty', type=int, default=0, help='smoke only')
    sys.exit(Driver(ap.parse_args()).run())


if __name__ == '__main__':
    main()
