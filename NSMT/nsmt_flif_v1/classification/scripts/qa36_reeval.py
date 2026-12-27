"""MODI 2026-12-27 (qa36 / E38, after Codex audit CC; correction entry in docs/MODI_PROJECT_LOG.md): the re-evaluation of the MIT-BIH
attempts that the registered driver (commit 29956f7e8 = tag exp/nsmt-flif-neo-20261227-qa36-prereg) trained, with this checkout's
eval_qa36.py (v2: non-finite outputs refused before any prediction, job / source / manifest provenance, event intervention sizes).
Never trains. Never rewrites a run folder: write_val_result compares the stored final+result.csv / full_precision.json and fails
on any difference (the first evaluation and this one must agree).

usage (from NSMT/ of this checkout, a clean commit):
  python -I -B nsmt_flif_v1/classification/scripts/qa36_reeval.py --manifest M --state <the registered driver's state folder>
         --out <folder> --slots 0:4,1:4,2:4,3:4 [--only id1,id2] [--smoke 1: a test on smoke runs, uncommitted checkout allowed]
Only MIT-BIH jobs with <state>/jobs/<id>/DONE (the registered driver's decision) are evaluated, on the attempt DONE names. One
evaluation = <out>/<id>/r<k>/ (cmd.json, eval.json, eval.stdout, eval.rc, compare.json); a folder is never reused. Lock:
<out>/reeval.lock. The judge (summarize_qa36.py) uses the r<k> that latest_ok() returns.
v2b (2026-12-27, Codex audit CD-03 / CD-13):
  - before the first evaluation of a job, the first evaluation is checked: the attempt's check.json ok, eval.rc 0, eval.json a
    non-empty v1 evaluation (no v2 field), run_dir.txt, and both stored result files (log/final+result.csv, full_precision.json);
    a failure -> <out>/<id>/PRECHECK_FAILED, never evaluated;
  - the evaluation runs with --reeval 1 (never writes the result files): exit 3 = differs from the stored result files, exit 4 =
    stored files missing; both are final (no retry); other non-zero exits / interruptions -> r<k+1> (at most 2 tries);
  - after exit 0, compare.json = qa36_driver.v1_v2_problem(first evaluation, this one) (field paths only); a difference is final;
  - latest_ok() = the r<k> with eval.rc 0 and compare.json ok; the checkout must be a clean commit without untracked .py files.
"""
import argparse
import fcntl
import json
import os
import re
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qa36_driver as drv                                             # noqa: E402

MAX_TRIES = 2


def tries(d):
    return sorted(int(x[1:]) for x in os.listdir(d) if re.fullmatch(r'r\d+', x)) if os.path.isdir(d) else []


def rc_of(d):
    p = os.path.join(d, 'eval.rc')
    return open(p).read().strip() if os.path.exists(p) else None


def compared(d):
    """the compare.json of a try folder (dict) or None."""
    p = os.path.join(d, 'compare.json')
    try:
        return json.load(open(p)) if os.path.exists(p) else None
    except ValueError:
        return None


def latest_ok(out, jid):
    """the r<k> folder of job jid with eval.rc 0 and compare.json ok (the last one), or None."""
    d = os.path.join(out, jid)
    for k in reversed(tries(d)):
        f = os.path.join(d, f'r{k}')
        c = compared(f)
        if rc_of(f) == '0' and c is not None and c.get('ok') is True:
            return f
    return None


def final_problem(out, jid):
    """CD-03: the reason this job is not evaluated again (pre-check failed, stored result files differ / missing, v1 / v2 values
    differ), or None."""
    d = os.path.join(out, jid)
    if os.path.exists(os.path.join(d, 'PRECHECK_FAILED')):
        return 'pre-check failed: ' + open(os.path.join(d, 'PRECHECK_FAILED')).read().strip()
    for k in tries(d):
        f = os.path.join(d, f'r{k}')
        rc = rc_of(f)
        if rc in ('3', '4'):
            return f'r{k}: exit {rc} ({"differs from the stored result files" if rc == "3" else "stored result files missing"})'
        c = compared(f)
        if rc == '0' and c is not None and c.get('ok') is False:
            return f'r{k}: the re-evaluation differs from the first evaluation ({len(c.get("problems", []))} fields)'
    return None


def precheck(att):
    """CD-03: the first evaluation of a DONE attempt is complete -> (run folder, None) or (None, reason)."""
    try:
        chk = json.load(open(os.path.join(att, 'check.json')))
        if chk.get('ok') is not True:
            return None, 'check.json not ok'
        if open(os.path.join(att, 'eval.rc')).read().strip() != '0':
            return None, 'first evaluation eval.rc != 0'
        ev1 = json.load(open(os.path.join(att, 'eval.json')))
        if not isinstance(ev1, dict) or not ev1 or 'eval_version' in ev1 or 'base' not in ev1 or 'energy' not in ev1:
            return None, 'first evaluation eval.json empty / not v1 / without base or energy'
        run = open(os.path.join(att, 'run_dir.txt')).read().strip()
        miss = [f for f in ('final+result.csv', 'full_precision.json') if not os.path.isfile(os.path.join(run, 'log', f))]
        if miss:
            return None, f'stored result files missing {miss}'
        return run, None
    except (OSError, ValueError) as e:
        return None, f'{type(e).__name__}: {e}'


def do_compare(att, d):
    ev1 = json.load(open(os.path.join(att, 'eval.json')))
    ev2 = json.load(open(os.path.join(d, 'eval.json')))
    P = drv.v1_v2_problem(ev1, ev2)
    drv.put(os.path.join(d, 'compare.json'), json.dumps(dict(ok=not P, problems=P, n_problems=len(P), time=drv.now()), indent=1))
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--state', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--slots', required=True)
    ap.add_argument('--only', default='')
    ap.add_argument('--min_free_mib', type=int, default=9000)
    ap.add_argument('--smoke', type=int, default=0, help='1: a test of this script on smoke runs (an uncommitted checkout allowed)')
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    lockf = open(os.path.join(out, 'reeval.lock'), 'w')
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit('another re-evaluation holds the lock')
    man = json.load(open(a.manifest))
    msha = drv.sha256(a.manifest)
    git = subprocess.run(['git', '-C', drv.NSMT, 'rev-parse', 'HEAD'], stdout=subprocess.PIPE, text=True)
    source = git.stdout.strip()
    cp = drv.clean_problem(drv.NSMT)
    if cp and not a.smoke:
        raise SystemExit(f'this checkout must be a clean commit: {cp}')
    if not a.smoke and msha != drv.REG_MANIFEST_SHA:
        raise SystemExit(f'manifest sha256 {msha} != the registered {drv.REG_MANIFEST_SHA}')
    jobs = [j for j in sorted(man['jobs'], key=lambda j: j['order']) if j['task'] == 'mitbih']
    if a.only:
        want = set(a.only.split(','))
        jobs = [j for j in jobs if j['id'] in want]
    slots = []
    for part in a.slots.split(','):
        g, n = part.split(':')
        slots += [int(g)] * int(n)
    data = man['placeholders']['{MITDATA}']

    def log(msg):
        line = f'{drv.now()} {msg}'
        print(line, flush=True)
        with open(os.path.join(out, 'events.log'), 'a') as f:
            f.write(line + '\n')
    log(f'reeval start pid {os.getpid()} source {source} manifest sha256 {msha[:12]} eval {drv.sha256(drv.EVAL)[:12]} jobs {len(jobs)}')
    running = {}                                                      # id -> (folder, gpu, Popen, attempt)

    def settle(jid, d, att):
        """a try with eval.rc: compare (rc 0), log the outcome."""
        rc = rc_of(d)
        if rc == '0':
            P = compared(d)
            P = P['problems'] if P is not None else do_compare(att, d)
            log(f'{"done" if not P else "MISMATCH (first evaluation vs re-evaluation, final)"} {jid} {os.path.basename(d)}'
                + (f' {len(P)} fields: {P[:4]}' if P else ''))
        elif rc in ('3', '4'):
            log(f'MISMATCH {jid} {os.path.basename(d)} rc {rc} (final, no retry): '
                + ('differs from the stored result files' if rc == '3' else 'stored result files missing'))
        else:
            log(f'FAILED {jid} {os.path.basename(d)} rc {rc}')
    while True:
        for jid, (d, g, p, att) in list(running.items()):
            if p.poll() is not None:
                drv.put(os.path.join(d, 'eval.rc'), f'{p.returncode}\n')
                del running[jid]
                settle(jid, d, att)
        tab = drv.proc_table()
        todo = []
        for j in jobs:
            jid = j['id']
            if jid in running or latest_ok(out, jid) or final_problem(out, jid):
                continue
            jd = os.path.join(a.state, 'jobs', jid)
            if not os.path.exists(os.path.join(jd, 'DONE')):
                continue                                              # not trained (yet) or failed: nothing to evaluate
            att = os.path.join(jd, json.load(open(os.path.join(jd, 'DONE')))['attempt'])
            ks = tries(os.path.join(out, jid))
            if ks and rc_of(os.path.join(out, jid, f'r{ks[-1]}')) == '0' and compared(os.path.join(out, jid, f'r{ks[-1]}')) is None:
                settle(jid, os.path.join(out, jid, f'r{ks[-1]}'), att)   # restarted between eval.rc and compare.json
                continue
            if not ks:
                run, why = precheck(att)
                if why:
                    os.makedirs(os.path.join(out, jid), exist_ok=True)
                    drv.put(os.path.join(out, jid, 'PRECHECK_FAILED'), f'{why} {drv.now()}\n')
                    log(f'PRECHECK FAILED {jid}: {why}')
                    continue
            for k in ks:                                              # an evaluation of an earlier run of this script still alive?
                if drv.procs_of(tab, os.path.join(out, jid, f'r{k}'), os.path.join(out, jid, f'r{k}')):
                    raise SystemExit(f'{jid}: an evaluation process of r{k} is alive (another run of this script?)')
            if ks and not os.path.exists(os.path.join(out, jid, f'r{ks[-1]}', 'eval.rc')):
                drv.put(os.path.join(out, jid, f'r{ks[-1]}', 'eval.rc'), 'interrupted\n')
            if len(ks) >= MAX_TRIES:
                continue
            todo.append(j)
        pending = [j for j in jobs if not latest_ok(out, j['id']) and not final_problem(out, j['id'])
                   and len(tries(os.path.join(out, j['id']))) < MAX_TRIES and j['id'] not in running]
        waiting = [j for j in pending if not os.path.exists(os.path.join(a.state, 'jobs', j['id'], 'DONE'))
                   and not os.path.exists(os.path.join(a.state, 'jobs', j['id'], 'FAILED'))]
        if not running and not todo and not waiting:
            okn = sum(1 for j in jobs if latest_ok(out, j['id']))
            fin = {j['id']: final_problem(out, j['id']) for j in jobs if final_problem(out, j['id'])}
            log(f'REEVAL FINISHED: {okn} / {len(jobs)} evaluated and identical' + ('' if okn == len(jobs) else
                f' (final problems {len(fin)}: {sorted(fin)}; see the lines above)'))
            return 0 if okn == len(jobs) else 2
        for j in todo:
            used = {}
            for _, (_, g, _, _) in running.items():
                used[g] = used.get(g, 0) + 1
            cap = {}
            for g in slots:
                cap[g] = cap.get(g, 0) + 1
            free = [g for g in sorted(cap, key=lambda g: (used.get(g, 0) - cap[g], g)) if used.get(g, 0) < cap[g]]
            fm = {}
            try:
                o = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
                                   stdout=subprocess.PIPE, text=True, timeout=30).stdout
                fm = {int(x.split(',')[0]): int(x.split(',')[1]) for x in o.splitlines()}
            except Exception:
                pass
            free = [g for g in free if fm.get(g, 0) >= a.min_free_mib]
            if not free:
                break
            jid = j['id']
            jd = os.path.join(a.state, 'jobs', jid)
            att = os.path.join(jd, json.load(open(os.path.join(jd, 'DONE')))['attempt'])
            run = open(os.path.join(att, 'run_dir.txt')).read().strip()
            k = (tries(os.path.join(out, jid)) or [0])[-1] + 1
            d = os.path.join(out, jid, f'r{k}')
            os.makedirs(d)
            argv = [drv.PY, '-I', '-B', drv.EVAL, '--run', run, '--task', 'mitbih', '--out', os.path.join(d, 'eval.json'), '--data', data,
                    '--analyses', j['analyses'], '--job', jid, '--source', source, '--manifest_sha', msha, '--reeval', '1']
            env = {'PATH': '/usr/bin:/bin', 'HOME': os.environ.get('HOME', '/home/yschoi'), 'CUDA_VISIBLE_DEVICES': str(free[0]),
                   'OMP_NUM_THREADS': '4', 'LD_LIBRARY_PATH': drv.ENVLIB, 'LANG': 'C.UTF-8'}
            drv.put(os.path.join(d, 'cmd.json'), json.dumps(dict(id=jid, attempt=os.path.basename(att), run=run, argv=argv, env=env,
                                                                 source=source, manifest_sha=msha, time=drv.now()), indent=1))
            p = subprocess.Popen(argv, cwd=os.path.dirname(drv.EVAL), env=env, stdin=subprocess.DEVNULL,
                                 stdout=open(os.path.join(d, 'eval.stdout'), 'w'), stderr=subprocess.STDOUT)
            running[jid] = (d, free[0], p, att)
            log(f'eval {jid} {os.path.basename(d)} ({os.path.basename(att)}) gpu {free[0]} pid {p.pid}  ' + shlex.quote(run)[-60:])
        time.sleep(10)


if __name__ == '__main__':
    sys.exit(main())
