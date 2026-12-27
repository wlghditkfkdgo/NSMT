"""MODI 2026-12-27 (qa36 / E38; pre-registered in docs/MODI_PROJECT_LOG.md): the job driver of qa36.

usage (from NSMT/ of the run checkout):
  python -I -B nsmt_flif_v1/classification/scripts/qa36_driver.py --manifest <manifest.json> --state <state dir>
         --slots 0:4,1:4,2:4,3:4 [--smoke <epochs>] [--only id1,id2] [--min_free_mib 9000]

Each job runs as attempts <state>/jobs/<id>/a<k>/ (k = 1, 2, ...); an attempt folder is never reused. One attempt = a detached
wrapper (its own session) that trains (the manifest argv, {LOG} = the attempt's log root under <model>/<task>/log/<suite>/<id>/a<k>), writes
train.rc, runs eval_qa36.py on the run folder (its registered analyses) and writes eval.rc. The driver only launches and polls, so
attempts survive a driver restart: on start, a job with DONE is skipped, an attempt whose wrapper is alive is adopted (polled), an
attempt that ended without both rc files or with rc != 0 counts as failed (a new attempt, at most --max_attempts per job). A finished
attempt is checked (check_attempt: start / end records with mode val_only and the same argv, the whole validation history finite, the
epochs contiguous from 0 and the stop the first one the rule gives, the confusion-matrix F1 = the logged F1, the evaluation's
self-check, the gates); pass -> <id>/DONE, fail -> <id>/FAILED (not retried; reported). Gate jobs: the epoch-0 row is compared with
the stored run as soon as it is written; a mismatch writes <state>/STOP (no new launches). <state>/STOP also stops launching by hand.
Free GPU memory is checked before each launch (other users' jobs are left alone; the slot waits).
--smoke E: epochs replaced by E, log roots under <state>/smoke_log (never the registered folders), gates and stored comparisons skipped.
"""
import argparse
import csv
import fcntl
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
SUITE = {'mitbih': 'nsmt_flif_v1/classification/log/flif-v1-mitbih-qa36v', 'ett': 'nsmt_flif_v1/forecasting/log/flif-v1-ett-qa36v'}
QA15_LOG = '/dev/shm/claude_scratch_29521dc8/wt-qa15/NSMT/nsmt_flif_v1/classification/log/flif-v1-mitbih-qa15v/MITBIH'
QA21_LOG = '/dev/shm/claude_scratch_29521dc8/wt-qa21/NSMT/nsmt_flif_v1/forecasting/log/flif-v1-ett-qa21orig'
POLL = 20


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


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
        self.jobs = sorted(self.man['jobs'], key=lambda j: j['order'])
        if a.only:
            want = set(a.only.split(','))
            self.jobs = [j for j in self.jobs if j['id'] in want]
            if len(self.jobs) != len(want):
                raise SystemExit('--only: unknown job id')
        self.slots = []
        for part in a.slots.split(','):
            g, n = part.split(':')
            self.slots += [int(g)] * int(n)
        self.running = {}                                             # job id -> (attempt folder, gpu)
        self.log(f'driver start pid {os.getpid()} manifest {os.path.abspath(a.manifest)} slots {a.slots} smoke {a.smoke} jobs {len(self.jobs)}')

    def log(self, msg):
        line = f'{now()} {msg}'
        print(line, flush=True)
        with open(os.path.join(self.state, 'events.log'), 'a') as f:
            f.write(line + '\n')

    # ---------------------------------------------------------------- attempts
    def jdir(self, j):
        return os.path.join(self.state, 'jobs', j['id'])

    def attempts(self, j):
        d = self.jdir(j)
        if not os.path.isdir(d):
            return []
        return sorted((int(x[1:]) for x in os.listdir(d) if re.fullmatch(r'a\d+', x)))

    def log_root(self, j, k):
        if self.a.smoke:
            return os.path.join(self.state, 'smoke_log', j['id'], f'a{k}')
        return os.path.join(NSMT, SUITE[j['task']], j['id'], f'a{k}')

    def argv_of(self, j, k):
        ph = self.man['placeholders']
        out = []
        for x in j['argv']:
            x = x.replace('{LOG}', self.log_root(j, k)).replace('{MITDATA}', ph['{MITDATA}']).replace('{ETTDATA}', ph['{ETTDATA}'])
            out.append(x)
        if self.a.smoke:
            i = out.index('-e')
            out[i + 1] = str(self.a.smoke)
        return out

    def alive(self, att):
        try:
            st = json.load(open(os.path.join(att, 'launch.json')))
        except (OSError, ValueError):
            return False
        pid = st.get('pid')
        try:
            with open(f'/proc/{pid}/cmdline', 'rb') as f:
                cmd = f.read().decode(errors='replace')
        except OSError:
            return False
        return att in cmd

    def launch(self, j, gpu):
        k = (self.attempts(j) or [0])[-1] + 1
        att = os.path.join(self.jdir(j), f'a{k}')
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
        ev = os.path.join(NSMT, 'nsmt_flif_v1', 'classification', 'eval_qa36.py')
        # the run folder = the one folder under the log root holding log/qa36_run.json
        find = f'RUN=$(find {shlex.quote(lr)} -name qa36_run.json -path "*/log/qa36_run.json" | sed "s#/log/qa36_run.json##"); ' \
               f'[ "$(echo "$RUN" | grep -c .)" = 1 ] || {{ echo "run folder not unique: $RUN"; echo 97 > eval.rc; exit 0; }}; echo "$RUN" > run_dir.txt; '
        eval_cmd = (f'{shlex.quote(PY)} -I -B {shlex.quote(ev)} --run "$RUN" --task {task} --out {shlex.quote(os.path.join(att, "eval.json"))} '
                    f'--data {shlex.quote(data)} --analyses {an}')
        script = (f'cd {shlex.quote(att)}; '
                  f'(cd {shlex.quote(cwd)} && {train_cmd}) > train.stdout 2>&1; echo $? > train.rc; '
                  f'if [ "$(cat train.rc)" = 0 ]; then {find}{eval_cmd} > eval.stdout 2>&1; echo $? > eval.rc; fi')
        env = {'PATH': '/usr/bin:/bin', 'HOME': os.environ.get('HOME', '/home/yschoi'), 'CUDA_VISIBLE_DEVICES': str(gpu),
               'OMP_NUM_THREADS': '4', 'LD_LIBRARY_PATH': ENVLIB, 'LANG': 'C.UTF-8'}
        with open(os.path.join(att, 'cmd.json'), 'w') as f:
            json.dump(dict(id=j['id'], attempt=k, gpu=gpu, cwd=cwd, argv=[PY] + argv, eval=eval_cmd, env=env, script=script,
                           time=now(), smoke=self.a.smoke), f, indent=1)
        p = subprocess.Popen(['bash', '-c', script, f'qa36:{att}'], cwd=att, env=env, stdin=subprocess.DEVNULL,   # own session (no setsid fork)
                             stdout=open(os.path.join(att, 'wrapper.out'), 'w'), stderr=subprocess.STDOUT, start_new_session=True)
        with open(os.path.join(att, 'launch.json'), 'w') as f:
            json.dump(dict(pid=p.pid, gpu=gpu, time=now()), f)
        self.running[j['id']] = (att, gpu, p)
        self.log(f'launch {j["id"]} a{k} gpu {gpu} pid {p.pid}')

    # ---------------------------------------------------------------- checks
    def finished(self, att):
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
        ok = ref is not None and len(ref) >= 2 and rows[0] == ref[0] and rows[1] == ref[1]
        with open(os.path.join(att, 'gate_early.json'), 'w') as f:
            json.dump(dict(ok=ok, new=rows[:2], stored=(ref or [])[:2], time=now()), f, indent=1)
        self.log(f'gate early {j["id"]}: {"PASS" if ok else "FAIL"}')
        if not ok:
            open(os.path.join(self.state, 'STOP'), 'w').write(f'gate early fail {j["id"]} {now()}\n')
            self.log('STOP written (gate early)')

    def settle(self, j, att):
        res = check_attempt(j, att, self.log_root(j, int(os.path.basename(att)[1:])), self.argv_of(j, int(os.path.basename(att)[1:])),
                            smoke=self.a.smoke)
        with open(os.path.join(att, 'check.json'), 'w') as f:
            json.dump(res, f, indent=1)
        jd = self.jdir(j)
        if res['ok']:
            open(os.path.join(jd, 'DONE'), 'w').write(json.dumps(dict(attempt=os.path.basename(att), time=now())) + '\n')
            self.log(f'DONE {j["id"]} {os.path.basename(att)}' + (f' (stored history identical: {res.get("stored_identical")})'
                                                                if 'stored_identical' in res else ''))
            if j.get('gate') and not self.a.smoke and not res.get('stored_identical'):
                open(os.path.join(self.state, 'STOP'), 'w').write(f'gate fail {j["id"]} {now()}\n')
                self.log('STOP written (gate)')
        elif res.get('retry'):
            self.log(f'attempt failed {j["id"]} {os.path.basename(att)}: {res["why"]}')
        else:
            open(os.path.join(jd, 'FAILED'), 'w').write(json.dumps(dict(attempt=os.path.basename(att), why=res['why'], time=now())) + '\n')
            self.log(f'FAILED {j["id"]} {os.path.basename(att)}: {res["why"]}')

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

    def run(self):
        for j in self.jobs:                                           # adopt live attempts of an earlier driver
            if os.path.exists(os.path.join(self.jdir(j), 'DONE')) or os.path.exists(os.path.join(self.jdir(j), 'FAILED')):
                continue
            ks = self.attempts(j)
            if ks:
                att = os.path.join(self.jdir(j), f'a{ks[-1]}')
                if self.alive(att):
                    gpu = json.load(open(os.path.join(att, 'launch.json')))['gpu']
                    self.running[j['id']] = (att, gpu, None)
                    self.log(f'adopt {j["id"]} a{ks[-1]} gpu {gpu}')
                elif self.finished(att) and not os.path.exists(os.path.join(att, 'check.json')):
                    self.settle(j, att)
        while True:
            for jid, (att, gpu, p) in list(self.running.items()):
                j = [x for x in self.jobs if x['id'] == jid][0]
                self.gate_early(j, att)
                done = (p.poll() is not None) if p is not None else not self.alive(att)
                if done:
                    del self.running[jid]
                    if self.finished(att):
                        self.settle(j, att)
                    else:
                        with open(os.path.join(att, 'check.json'), 'w') as f:
                            json.dump(dict(ok=False, retry=True, why='wrapper ended without the rc files'), f)
                        self.log(f'attempt interrupted {jid} {os.path.basename(att)}')
            stop = os.path.exists(os.path.join(self.state, 'STOP'))
            todo = []
            for j in self.jobs:
                jd = self.jdir(j)
                if j['id'] in self.running or os.path.exists(os.path.join(jd, 'DONE')) or os.path.exists(os.path.join(jd, 'FAILED')):
                    continue
                if len(self.attempts(j)) >= self.a.max_attempts:
                    open(os.path.join(jd, 'FAILED'), 'w').write(json.dumps(dict(why='max attempts', time=now())) + '\n')
                    self.log(f'FAILED {j["id"]}: max attempts')
                    continue
                todo.append(j)
            if not todo and not self.running:
                self.log('ALL DONE' if not stop else 'STOPPED (no running jobs)')
                break
            if not stop:
                for j in todo:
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
                    self.launch(j, free[0])
            time.sleep(POLL)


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


def check_attempt(j, att, log_root, argv, smoke=False):
    """The registered completion checks of one attempt (judge = summarize_qa36.py repeats them from the raw files)."""
    def bad(why, retry=False):
        return dict(ok=False, retry=retry, why=why)
    tr = open(os.path.join(att, 'train.rc')).read().strip()
    if tr != '0':
        return bad(f'train rc {tr}', retry=True)
    er = open(os.path.join(att, 'eval.rc')).read().strip() if os.path.exists(os.path.join(att, 'eval.rc')) else 'missing'
    if er != '0':
        return bad(f'eval rc {er}', retry=False)
    run = open(os.path.join(att, 'run_dir.txt')).read().strip()
    if not run.startswith(log_root + '/'):
        return bad('run folder outside the attempt log root')
    mk = json.load(open(os.path.join(run, 'log', 'qa36_run.json')))
    if set(mk) != {'start', 'end'} or mk['start'].get('mode') != 'val_only' or mk['end'].get('mode') != 'val_only':
        return bad(f'start / end records {sorted(mk)}')
    if mk['start'].get('argv') != argv:
        return bad('start record argv != the manifest argv')
    E = int(argv[argv.index('-e') + 1])
    rows = list(csv.DictReader(open(os.path.join(run, 'log', 'best_log_0.csv'))))
    ep = [int(r['epoch']) for r in rows]
    if ep != list(range(len(ep))) or not ep:
        return bad(f'epochs not contiguous from 0: {ep[:5]}...')
    if not finite_rows(rows):
        return bad('a non-finite value in the validation history')
    out = dict(ok=True, run=run, epochs_logged=len(ep))
    if j['task'] == 'mitbih':
        if len(ep) != E or int(mk['end'].get('epochs_run', -1)) != E:
            return bad(f'MIT-BIH: {len(ep)} epochs logged, end record {mk["end"].get("epochs_run")}, registered {E}')
        so = open(os.path.join(att, 'train.stdout'), errors='replace').read()
        confs = re.findall(r'^\[CONFUSION\] (.*)$', so, flags=re.M)
        if len(confs) != E:
            return bad(f'{len(confs)} confusion lines for {E} epochs')
        conf = [[int(x) for x in row.split()] for row in confs[-1].split(' | ')]
        f1c = f1_from_conf(conf)
        if abs(f1c - float(rows[-1]['val_f1'])) > 1e-6:
            return bad(f'confusion-matrix F1 {f1c:.6f} != logged {rows[-1]["val_f1"]}')
        out.update(val_f1_csv=float(rows[-1]['val_f1']), val_f1_conf=f1c, conf_last=conf)
    else:
        be = open(os.path.join(run, 'log', 'best_epoch.txt')).read().split()
        n_run, best_ep = int(be[2]), int(be[0])
        if n_run != len(ep) or n_run != int(mk['end'].get('epochs_run', -1)) or best_ep != int(mk['end'].get('best_epoch', -2)):
            return bad('ETT: epochs_run / best_epoch disagree between best_epoch.txt, the history and the end record')
        P = int(argv[argv.index('--patience') + 1])
        so = open(os.path.join(att, 'train.stdout'), errors='replace').read()
        pb = [(int(e), int(b)) for e, b in re.findall(r'^epoch (\d+) \(lr=\S+\) train L1 \S+ val L1 \S+ \(best \S+ @ (-?\d+)\)', so, flags=re.M)]
        if [e for e, _ in pb] != ep:
            return bad('ETT: the epoch lines of the stdout != the logged epochs')
        stop_at = next((e for e, b in pb if e - b >= P), None)       # the full-precision decisions, as the code printed them
        want = (stop_at + 1) if stop_at is not None else E
        if n_run != want:
            return bad(f'ETT: stopped after {n_run} epochs, the first stop of the rule (patience {P}) is after {want}')
        if pb[-1][1] != best_ep or (stop_at is not None and 'Early stopping' not in so):
            return bad('ETT: the printed best epoch / early-stopping line disagree with best_epoch.txt')
        best, wait, stop6, ties = float('inf'), 0, None, 0                # the same rule on the 6-decimal history (report only)
        for i, r in enumerate(rows):
            v = float(r['val_loss'])
            if v < best:
                best, wait = v, 0
            else:
                ties += int(v == best)
                wait += 1
            if wait >= P and stop6 is None:
                stop6 = i
        for sub, w in (('last', 'last'), ('', 'best')):
            fp = json.load(open(os.path.join(run, 'log', sub, 'full_precision.json')))
            if fp.get('split') != 'val' or fp.get('weights') != w or not all(math.isfinite(float(fp[k])) for k in ('mse', 'mae')):
                return bad(f'ETT: {sub or "best"} full_precision.json split / weights / finiteness')
        out.update(epochs_run=n_run, best_epoch=best_ep, rounding_ties=ties, stop_6dec_agrees=((stop6 + 1) if stop6 is not None else E) == n_run)
    ev = json.load(open(os.path.join(att, 'eval.json')))
    want_sc = None if j['cond'] == 'D' else True                     # Spikformer(DE): its own forward only (no re-implementation)
    if ev['base'].get('self_check_equal') is not want_sc:
        return bad(f'evaluation self-check {ev["base"].get("self_check_equal")} (registered {want_sc})')
    if int(ev['n_tokens']) != int(j['n_tokens']):
        return bad(f'tokens {ev["n_tokens"]} != registered {j["n_tokens"]}')
    if j['task'] == 'mitbih':
        d = abs(ev['base']['f1'] - out['val_f1_csv'])
        out['eval_minus_csv_f1'] = ev['base']['f1'] - out['val_f1_csv']
        if d > 1e-3:
            return bad(f'evaluation F1 {ev["base"]["f1"]:.6f} vs logged {out["val_f1_csv"]:.6f} (> 1e-3)')
    else:
        fp = json.load(open(os.path.join(run, 'log', 'last', 'full_precision.json')))
        out['eval_minus_final_mse'] = ev['base']['mse'] - float(fp['mse'])
        if abs(out['eval_minus_final_mse']) > 1e-4 * float(fp['mse']):
            return bad(f'evaluation MSE {ev["base"]["mse"]:.6f} vs final_test {fp["mse"]:.6f}')
    if not smoke and (j.get('qa15_same') or j.get('qa21_same')):
        ref = stored_csv(j)
        new = open(os.path.join(run, 'log', 'best_log_0.csv')).read().splitlines()
        out['stored_dir'] = stored_dir(j)
        out['stored_identical'] = ref is not None and ref == new
        if j['task'] == 'ett' and out['stored_identical']:
            sb = open(os.path.join(stored_dir(j), 'log', 'best_epoch.txt')).read()
            out['stored_identical'] = sb == open(os.path.join(run, 'log', 'best_epoch.txt')).read()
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
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    Driver(a).run()


if __name__ == '__main__':
    main()
