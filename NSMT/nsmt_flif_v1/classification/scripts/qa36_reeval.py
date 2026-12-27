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
v3 (2026-12-27, correction 2 after Codex audit CE-01 / CE-12):
  - the evaluation runs inside a bash wrapper in its own session that holds <r_k>/run.lock (fd 9, inherited by the evaluation) and
    writes eval.rc itself, atomically (eval.rc.tmp -> eval.rc), after the evaluation exits: a manager that dies or is stopped no
    longer loses an exit code (CE-01). A restarted manager adopts a try whose lock is held or whose processes are alive.
  - a try that ended without eval.rc (wrapper killed) is inspected once and recorded in <r_k>/dead.json, never given an rc:
    eval.json recording 'differs' (stored result files) -> final; a complete eval.json that differs from the first evaluation ->
    final; anything else -> interrupted (not final, and never a success: a later try must succeed on its own).
  - a final problem of any try (exit 3 / 4, a first-vs-re-evaluation difference, a final dead try) or PRECHECK_FAILED takes
    priority over every success: latest_ok() returns None for such a job and the judge reports final_problem().
  - the pre-check (CE-12) runs before every try (the first one and a retry) and also requires: eval.json lists the job's
    analyses, holds every registered v1 analysis field (energy_r0 for fb / nou), a valid base metric for the job, the run folder
    of run_dir.txt, and both stored result files parse (a csv with a header and a row; a non-empty json object).
"""
import argparse
import csv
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
FINAL_RC = ('3', '4')
V1_FIELD = {'base': 'base', 'energy': 'energy', 'rsweep': 'rsweep', 'zeroshot': 'zeroshot_fb', 'events': 'events', 'dep': 'dep'}


def tries(d):
    return sorted(int(x[1:]) for x in os.listdir(d) if re.fullmatch(r'r\d+', x)) if os.path.isdir(d) else []


def rc_of(d):
    p = os.path.join(d, 'eval.rc')
    return open(p).read().strip() if os.path.exists(p) else None


def _json_or(p, bad):
    try:
        return json.load(open(p)) if os.path.exists(p) else None
    except ValueError:
        return bad


def compared(d):
    """the compare.json of a try folder (dict) or None (an unreadable file counts as a difference)."""
    return _json_or(os.path.join(d, 'compare.json'), dict(ok=False, problems=['compare.json unreadable']))


def dead_of(d):
    """v3 (CE-01): the dead.json of a try that ended without eval.rc (written once by the manager), or None."""
    return _json_or(os.path.join(d, 'dead.json'), dict(final=True, reason='dead.json unreadable'))


def try_final(f):
    """v3 (CE-01): the final problem of one try folder, or None."""
    rc = rc_of(f)
    if rc in FINAL_RC:
        return f'exit {rc} (' + ('differs from the stored result files' if rc == '3' else 'stored result files missing') + ')'
    c = compared(f)
    if rc == '0' and c is not None and c.get('ok') is not True:
        return f'the re-evaluation differs from the first evaluation ({len(c.get("problems", []))} fields)'
    dd = dead_of(f)
    if dd is not None and dd.get('final') is not False:
        return f'ended without eval.rc: {dd.get("reason")}'
    return None


def final_problem(out, jid):
    """CD-03 / v3: the reason this job is not evaluated again and not used (pre-check failed, a final problem of any try), or None."""
    d = os.path.join(out, jid)
    if os.path.exists(os.path.join(d, 'PRECHECK_FAILED')):
        return 'pre-check failed: ' + open(os.path.join(d, 'PRECHECK_FAILED')).read().strip()
    for k in tries(d):
        p = try_final(os.path.join(d, f'r{k}'))
        if p:
            return f'r{k}: {p}'
    return None


def latest_ok(out, jid):
    """the r<k> folder of job jid with eval.rc 0 and compare.json ok (the last one), or None; v3 (CE-01): None whenever the job has
    a final problem (a final failure of any try or PRECHECK_FAILED takes priority over a success)."""
    if final_problem(out, jid):
        return None
    d = os.path.join(out, jid)
    for k in reversed(tries(d)):
        f = os.path.join(d, f'r{k}')
        c = compared(f)
        if rc_of(f) == '0' and c is not None and c.get('ok') is True:
            return f
    return None


def precheck(att, j=None):
    """CD-03 / v3 (CE-12): the first evaluation of a DONE attempt is complete -> (run folder, None) or (None, reason)."""
    try:
        chk = json.load(open(os.path.join(att, 'check.json')))
        if chk.get('ok') is not True:
            return None, 'check.json not ok'
        if open(os.path.join(att, 'eval.rc')).read().strip() != '0':
            return None, 'first evaluation eval.rc != 0'
        ev1 = json.load(open(os.path.join(att, 'eval.json')))
        if not isinstance(ev1, dict) or not ev1 or 'eval_version' in ev1 or 'base' not in ev1 or 'energy' not in ev1:
            return None, 'first evaluation eval.json empty / not v1 / without base or energy'
        v2 = sorted(k for k in ev1 if f'/{k}' in drv.V2_ONLY)
        if v2:
            return None, f'first evaluation eval.json holds v2 fields {v2}'
        run = open(os.path.join(att, 'run_dir.txt')).read().strip()
        if j is not None:
            want = j['analyses'].split(',')
            if ev1.get('analyses') != want:
                return None, f'first evaluation analyses {ev1.get("analyses")} != the job {want}'
            need = [V1_FIELD[a] for a in want] + (['energy_r0'] if j['cond'] in ('fb', 'nou') and 'energy' in want else [])
            miss = [k for k in need if not isinstance(ev1.get(k), dict) or not ev1[k]]
            if miss:
                return None, f'first evaluation without the registered fields {miss}'
            p = drv.metric_problem(j, ev1['base'], 'first evaluation base')
            if p:
                return None, p
            if ev1.get('job') not in (None, j['id']):
                return None, f'first evaluation job {ev1.get("job")}'
        if not os.path.isdir(run) or ev1.get('run') != os.path.realpath(run):
            return None, 'run_dir.txt is not the run folder of the first evaluation'
        miss = [f for f in ('final+result.csv', 'full_precision.json') if not os.path.isfile(os.path.join(run, 'log', f))]
        if miss:
            return None, f'stored result files missing {miss}'
        rows = list(csv.reader(open(os.path.join(run, 'log', 'final+result.csv'))))
        if len(rows) < 2 or not rows[0]:
            return None, 'stored final+result.csv without a header and a row'
        fp = json.load(open(os.path.join(run, 'log', 'full_precision.json')))
        if not isinstance(fp, dict) or not fp:
            return None, 'stored full_precision.json not a non-empty object'
        return run, None
    except (OSError, ValueError, KeyError, TypeError) as e:
        return None, f'{type(e).__name__}: {e}'


def do_compare(att, d):
    ev1 = json.load(open(os.path.join(att, 'eval.json')))
    try:
        ev2 = json.load(open(os.path.join(d, 'eval.json')))
        P = drv.v1_v2_problem(ev1, ev2)
    except (OSError, ValueError) as e:                                 # v3: rc 0 without a readable eval.json = a difference
        P = [f'/ (the re-evaluation eval.json is missing or unreadable: {type(e).__name__})']
    drv.put(os.path.join(d, 'compare.json'), json.dumps(dict(ok=not P, problems=P, n_problems=len(P), time=drv.now()), indent=1))
    return P


def inspect_dead(att, d):
    """v3 (CE-01): a try that ended without eval.rc -> dead.json (final or not); never an rc, never a success."""
    try:
        ev = json.load(open(os.path.join(d, 'eval.json')))
    except (OSError, ValueError):
        ev = None
    if not isinstance(ev, dict):
        rec = dict(final=False, reason='no eval.rc and no readable eval.json (interrupted)')
    elif ev.get('val_result_files') == 'differs':
        rec = dict(final=True, reason="eval.json records 'differs' from the stored result files")
    else:
        P = drv.v1_v2_problem(json.load(open(os.path.join(att, 'eval.json'))), ev)
        rec = dict(final=True, reason=f'eval.json differs from the first evaluation ({len(P)} fields)', problems=P) if P else \
            dict(final=False, reason='a complete eval.json without eval.rc: not used (no success without an rc)')
    rec['time'] = drv.now()
    drv.put(os.path.join(d, 'dead.json'), json.dumps(rec, indent=1))
    return rec


def wrapper_script(d, cwd, argv):
    """v3 (CE-01): the bash wrapper of one try: holds <d>/run.lock (fd 9, inherited by the evaluation), runs the evaluation in cwd and
    writes eval.rc itself, atomically."""
    cmd = ' '.join(shlex.quote(x) for x in argv)
    return (f'cd {shlex.quote(d)} || exit 96; exec 9>>run.lock; flock -n 9 || {{ echo "try lock busy"; exit 98; }}; '
            f'(cd {shlex.quote(cwd)} && exec {cmd}) > eval.stdout 2>&1; echo $? > eval.rc.tmp; mv -f eval.rc.tmp eval.rc')


def alive(tab, d):
    return bool(drv.procs_of(tab, d, d)) or drv.lock_held(d)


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
        if len(jobs) != len(want):
            raise SystemExit('--only: unknown MIT-BIH job id')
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
    log(f'reeval v3 start pid {os.getpid()} source {source} manifest sha256 {msha[:12]} eval {drv.sha256(drv.EVAL)[:12]} jobs {len(jobs)}')
    running = {}                                                      # id -> (folder, gpu, Popen or None, attempt)

    def att_of(jid):
        jd = os.path.join(a.state, 'jobs', jid)
        return os.path.join(jd, json.load(open(os.path.join(jd, 'DONE')))['attempt'])

    def settle(jid, d, att):
        """a try that has ended: compare (rc 0) / record a dead try (no rc), log the outcome."""
        rc = rc_of(d)
        if rc is None:
            rec = dead_of(d) or inspect_dead(att, d)
            log(f'{"DEAD (final)" if rec.get("final") is not False else "interrupted"} {jid} {os.path.basename(d)}: {rec.get("reason")}')
        elif rc == '0':
            P = compared(d)
            P = P['problems'] if P is not None else do_compare(att, d)
            log(f'{"done" if not P else "MISMATCH (first evaluation vs re-evaluation, final)"} {jid} {os.path.basename(d)}'
                + (f' {len(P)} fields: {P[:4]}' if P else ''))
        elif rc in FINAL_RC:
            log(f'MISMATCH {jid} {os.path.basename(d)} rc {rc} (final, no retry): '
                + ('differs from the stored result files' if rc == '3' else 'stored result files missing'))
        else:
            log(f'FAILED {jid} {os.path.basename(d)} rc {rc}')

    tab = drv.proc_table()                                            # v3: adopt live tries of an earlier manager
    for j in jobs:
        jid = j['id']
        ks = tries(os.path.join(out, jid))
        live = [k for k in ks if alive(tab, os.path.join(out, jid, f'r{k}'))]
        if len(live) > 1:
            raise SystemExit(f'{jid}: tries {live} alive at once')
        if live:
            d = os.path.join(out, jid, f'r{live[0]}')
            cmd = json.load(open(os.path.join(d, 'cmd.json')))
            running[jid] = (d, int(cmd['env']['CUDA_VISIBLE_DEVICES']), None, att_of(jid))
            log(f'adopt {jid} r{live[0]} gpu {cmd["env"]["CUDA_VISIBLE_DEVICES"]}')
    while True:
        tab = drv.proc_table()
        for jid, (d, g, p, att) in list(running.items()):
            if (p is None or p.poll() is not None) and not alive(tab, d):
                del running[jid]
                settle(jid, d, att)
        todo = []
        for j in jobs:
            jid = j['id']
            if jid in running or latest_ok(out, jid) or final_problem(out, jid):
                continue
            jd = os.path.join(a.state, 'jobs', jid)
            if not os.path.exists(os.path.join(jd, 'DONE')):
                continue                                              # not trained (yet) or failed: nothing to evaluate
            att = att_of(jid)
            ks = tries(os.path.join(out, jid))
            if any(alive(tab, os.path.join(out, jid, f'r{k}')) for k in ks):
                raise SystemExit(f'{jid}: an evaluation process / lock of a try is alive and not adopted (another run of this script?)')
            unsettled = [k for k in ks if (rc_of(os.path.join(out, jid, f'r{k}')) is None and dead_of(os.path.join(out, jid, f'r{k}')) is None)
                         or (rc_of(os.path.join(out, jid, f'r{k}')) == '0' and compared(os.path.join(out, jid, f'r{k}')) is None)]
            if unsettled:                                             # restarted between the end of a try and its settle
                for k in unsettled:
                    settle(jid, os.path.join(out, jid, f'r{k}'), att)
                continue                                              # decided again in the next round
            if len(ks) >= MAX_TRIES:
                continue
            run, why = precheck(att, j)                               # v3 (CE-12): before every try
            if why:
                os.makedirs(os.path.join(out, jid), exist_ok=True)
                drv.put(os.path.join(out, jid, 'PRECHECK_FAILED'), f'{why} {drv.now()}\n')
                log(f'PRECHECK FAILED {jid}: {why}')
                continue
            todo.append(j)
        pending = [j for j in jobs if not latest_ok(out, j['id']) and not final_problem(out, j['id'])
                   and len(tries(os.path.join(out, j['id']))) < MAX_TRIES and j['id'] not in running]
        waiting = [j for j in pending if not os.path.exists(os.path.join(a.state, 'jobs', j['id'], 'DONE'))
                   and not os.path.exists(os.path.join(a.state, 'jobs', j['id'], 'FAILED'))]
        if not running and not todo and not waiting:
            okn = sum(1 for j in jobs if latest_ok(out, j['id']))
            fin = {j['id']: final_problem(out, j['id']) for j in jobs if final_problem(out, j['id'])}
            other = [j['id'] for j in jobs if not latest_ok(out, j['id']) and j['id'] not in fin]
            log(f'REEVAL FINISHED: {okn} / {len(jobs)} evaluated and identical' + ('' if okn == len(jobs) else
                f' (final problems {len(fin)}: {sorted(fin)}; not evaluated / tries used up {len(other)}: {other}; see the lines above)'))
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
            att = att_of(jid)
            run = open(os.path.join(att, 'run_dir.txt')).read().strip()
            k = (tries(os.path.join(out, jid)) or [0])[-1] + 1
            d = os.path.join(out, jid, f'r{k}')
            os.makedirs(d)
            argv = [drv.PY, '-I', '-B', drv.EVAL, '--run', run, '--task', 'mitbih', '--out', os.path.join(d, 'eval.json'), '--data', data,
                    '--analyses', j['analyses'], '--job', jid, '--source', source, '--manifest_sha', msha, '--reeval', '1']
            env = {'PATH': '/usr/bin:/bin', 'HOME': os.environ.get('HOME', '/home/yschoi'), 'CUDA_VISIBLE_DEVICES': str(free[0]),
                   'OMP_NUM_THREADS': '4', 'LD_LIBRARY_PATH': drv.ENVLIB, 'LANG': 'C.UTF-8'}
            script = wrapper_script(d, os.path.dirname(drv.EVAL), argv)
            drv.put(os.path.join(d, 'cmd.json'), json.dumps(dict(id=jid, attempt=os.path.basename(att), run=run, argv=argv, env=env,
                                                                 script=script, source=source, manifest_sha=msha, time=drv.now()), indent=1))
            p = subprocess.Popen(['bash', '-c', script, f'qa36:{d}'], cwd=d, env=env, stdin=subprocess.DEVNULL,
                                 stdout=open(os.path.join(d, 'wrapper.out'), 'w'), stderr=subprocess.STDOUT, start_new_session=True)
            running[jid] = (d, free[0], p, att)
            log(f'eval {jid} {os.path.basename(d)} ({os.path.basename(att)}) gpu {free[0]} pid {p.pid}  ' + shlex.quote(run)[-60:])
        time.sleep(10)


if __name__ == '__main__':
    sys.exit(main())
