"""MODI 2026-12-28 (qa37 / E39; pre-registered in docs/MODI_PROJECT_LOG.md): the job queue of qa37.

usage (from NSMT/ of the run checkout, in tmux):
  python3 -I -B nsmt_flif_v1/classification/scripts/qa37_driver.py --manifest <json> --manifest_sha <sha256> --state <dir>
          [--gpus 0,1,2,3] [--train 2] [--eval 2] [--max_attempts 3]

Two pools per GPU: --train training jobs and --eval evaluation jobs (p0 / p1), each taken in the manifest order. An attempt =
<state>/jobs/<id>/a<k>/ (never reused): a detached wrapper in its own session holds <attempt>/run.lock (flock; inherited by every process
it starts), runs the command(s) and writes job.rc last. The driver can be killed and started again: a held lock = still running; no lock
and no job.rc = interrupted -> a new attempt. A finished attempt is checked (check()): <id>/DONE or <id>/FAILED; training or evaluation
that ends with an error is tried again up to --max_attempts, a failed check is not. <state>/STOP stops new launches.
Exit code 0 = every job DONE, 2 = some FAILED, 3 = stopped.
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
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CLS = os.path.abspath(os.path.join(HERE, '..'))
NSMT = os.path.abspath(os.path.join(CLS, '..', '..'))
PY = '/home/yschoi/.conda/envs/snn_recall/bin/python'
ENVLIB = '/home/yschoi/.conda/envs/snn_recall/lib'
SUITE = 'flif-v1-mitbih-qa37v'
EVAL = os.path.join(CLS, 'eval_qa37.py')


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


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def check(j, att, lr):
    """the completion checks of a finished attempt: '' = passed, else the reason."""
    if j['kind'] == 'p0':
        d = json.load(open(os.path.join(att, 'out', 'p0.json')))
        if d.get('failed'):
            return d['failed']
        if (d['cond'], d['cell'], d['seed'], d['weights_sha'], d['ref_sha'], d['n']) != \
                (j['cond'], j['cell'], j['seed'], j['weights_sha'], j['ref_sha'], 15323):
            return 'p0 record does not match the job'
        if not (d['reproduces_qa36']['orig'] and all(d['reproduces_qa36']['full'])):
            return 'no reproduction of the stored evaluation'
        return ''
    d = json.load(open(os.path.join(att, 'out', 'p1.json')))
    if list(d['orders']) != j['orders'].split(',') or d['seed'] != j['seed'] or d['cond'] != j['cond'] or d['pe'] != j['pe']:
        return 'p1 record does not match the job'
    if not all(finite(o['f1']) and o['n'] == 15323 for o in d['orders'].values()):
        return 'p1 values'
    if j['kind'] == 'p1':
        if d['weights_sha'] != j['weights_sha']:
            return 'weights differ from the manifest'
        return '' if f"{d['orders']['own']['f1']:.6f}" == j['stored_val_f1'] else \
            f"own-order val F1 {d['orders']['own']['f1']:.6f} != stored {j['stored_val_f1']}"
    run = open(os.path.join(att, 'run_dir.txt')).read().strip()
    rows = list(csv.DictReader(open(os.path.join(run, 'log', 'best_log_0.csv'))))
    if [int(r['epoch']) for r in rows] != list(range(j['epochs'])):
        return f'{len(rows)} epochs logged'
    if f"{d['orders']['own']['f1']:.6f}" != f"{float(rows[-1]['val_f1']):.6f}":
        return f"evaluated F1 {d['orders']['own']['f1']:.6f} != last logged {rows[-1]['val_f1']}"
    if d['fixed'] != j['fixed'] or d['stored'] != 0:
        return 'fixed order of the run'
    if j.get('stored_csv'):
        a, b = os.path.join(run, 'log', 'best_log_0.csv'), j['stored_csv']
        if sha256(b) != j['stored_csv_sha'] or sha256(a) != j['stored_csv_sha']:
            return 'the training history is not byte-identical to the stored run'
    return ''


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
        self.data = man['placeholders']['{MITDATA}']
        self.source = subprocess.run(['git', '-C', NSMT, 'rev-parse', 'HEAD'], stdout=subprocess.PIPE, text=True, check=True).stdout.strip()
        dirty = subprocess.run(['git', '-C', NSMT, 'status', '--porcelain', '--untracked-files=no'], stdout=subprocess.PIPE, text=True, check=True).stdout
        if dirty.strip() and not a.allow_dirty:
            raise SystemExit(f'the checkout has changed tracked files:\n{dirty}')
        self.log(f'driver start pid {os.getpid()} manifest {a.manifest_sha[:12]} source {self.source} gpus {a.gpus} train {a.train} eval {a.eval}')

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
        return os.path.join(CLS, 'log', SUITE, j['id'], f'a{k}')

    def launch(self, j, gpu):
        k = (self.attempts(j) or [0])[-1] + 1
        att = os.path.join(self.jd(j), f'a{k}')
        os.makedirs(att)
        ev = [PY, '-I', '-B', EVAL, '--data', self.data, '--out', os.path.join(att, 'out'), '--cond', j['cond'], '--seed', str(j['seed']),
              '--job', j['id'], '--source', self.source]
        q = lambda c: ' '.join(shlex.quote(x) for x in c)
        if j['kind'] == 'p0':
            body = q(ev + ['--mode', 'p0', '--run', j['run'], '--cell', j['cell'], '--ref', os.path.join(CLS, j['ref'])]) + ' > eval.stdout 2>&1; RC=$?'
        elif j['kind'] == 'p1':
            body = q(ev + ['--mode', 'p1', '--run', j['run'], '--orders', j['orders'], '--stored', '1', '--energy', str(j['energy'])]) + ' > eval.stdout 2>&1; RC=$?'
        else:
            lr = self.lroot(j, k)
            os.makedirs(lr)                                            # an existing log root is an error (never reused)
            argv = [PY] + [x.replace('{LOG}', lr).replace('{MITDATA}', self.data) for x in j['argv']]
            body = (f'(cd {shlex.quote(CLS)} && {q(argv)}) > train.stdout 2>&1; RC=$?; echo $RC > train.rc; if [ $RC = 0 ]; then '
                    f'RUN=$(find {shlex.quote(lr)} -name qa36_run.json -path "*/log/qa36_run.json" | sed "s#/log/qa36_run.json##"); '
                    f'echo "$RUN" > run_dir.txt; {q(ev + ["--mode", "p1", "--orders", j["orders"], "--energy", "1", "--write_log", "1"])} --run "$RUN" '
                    f'> eval.stdout 2>&1; RC=$?; fi')
        script = f'cd {shlex.quote(att)}; exec 9>>run.lock; flock -w 60 9 || exit 98; {body}; echo $RC > job.rc.tmp; mv -f job.rc.tmp job.rc'
        env = {'PATH': '/usr/bin:/bin', 'HOME': os.environ.get('HOME', '/home/yschoi'), 'CUDA_VISIBLE_DEVICES': str(gpu), 'OMP_NUM_THREADS': '4',
               'LD_LIBRARY_PATH': ENVLIB, 'LANG': 'C.UTF-8'}
        put(os.path.join(att, 'cmd.json'), json.dumps(dict(id=j['id'], attempt=k, gpu=gpu, script=script, env=env, source=self.source,
                                                           manifest_sha=self.a.manifest_sha, eval_sha=sha256(EVAL), time=now()), indent=1))
        p = subprocess.Popen(['bash', '-c', script, f'qa37:{att}'], cwd=att, env=env, stdin=subprocess.DEVNULL,
                             stdout=open(os.path.join(att, 'wrapper.out'), 'w'), stderr=subprocess.STDOUT, start_new_session=True)
        put(os.path.join(att, 'launch.json'), json.dumps(dict(pid=p.pid, gpu=gpu, time=now())))
        self.log(f'launch {j["id"]} a{k} gpu {gpu} pid {p.pid}')
        t0 = time.time()                                               # the wrapper must hold the lock before the next look
        while time.time() - t0 < 30 and not lock_held(att) and not os.path.exists(os.path.join(att, 'job.rc')):
            time.sleep(.2)
        self.children.append(p)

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
            if rc != '0' and not os.path.exists(os.path.join(att, 'out')):
                why, retry = f'rc {rc}', True
            else:
                try:
                    why = check(j, att, self.lroot(j, ks[-1]))
                except Exception as e:
                    why = f'check error {type(e).__name__}: {e}'
                if not why and rc != '0':
                    why = f'rc {rc}'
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

    def run(self):
        self.children = []
        gpus = [int(g) for g in self.a.gpus.split(',')]
        while True:
            for p in self.children:
                p.poll()
            st = {j['id']: self.look(j) for j in self.jobs}
            stop = os.path.exists(os.path.join(self.state, 'STOP'))
            run = [j for j in self.jobs if isinstance(st[j['id']], int)]
            todo = [j for j in self.jobs if st[j['id']] is None]
            if not stop:
                for pool, cap in (('train', self.a.train), ('eval', self.a.eval)):
                    sel = lambda j: (j['kind'] == 'train') == (pool == 'train')
                    n = {g: sum(1 for j in run if sel(j) and st[j['id']] == g) for g in gpus}
                    for j in [x for x in todo if sel(x)]:
                        g = min(gpus, key=lambda q: (n[q], q))
                        if n[g] >= cap:
                            break
                        self.launch(j, g)
                        n[g] += 1
            if not run and (stop or not todo):
                bad = [j['id'] for j in self.jobs if os.path.exists(os.path.join(self.jd(j), 'FAILED'))]
                und = [j['id'] for j in self.jobs if not self.decided(j)]
                if stop and und:
                    self.log(f'STOPPED: {len(und)} jobs left'); return 3
                self.log(f'ALL DONE ({len(self.jobs)})' if not bad else f'FINISHED WITH FAILURES: {bad}')
                return 2 if bad else 0
            time.sleep(10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--manifest_sha', required=True)
    ap.add_argument('--state', required=True)
    ap.add_argument('--gpus', default='0,1,2,3')
    ap.add_argument('--train', type=int, default=2)
    ap.add_argument('--eval', type=int, default=2)
    ap.add_argument('--max_attempts', type=int, default=3)
    ap.add_argument('--allow_dirty', type=int, default=0, help='smoke only')
    sys.exit(Driver(ap.parse_args()).run())


if __name__ == '__main__':
    main()
