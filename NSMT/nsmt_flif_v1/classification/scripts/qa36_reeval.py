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
v4 (2026-12-28, correction 3 after Codex audit CF; third correction entry in docs/MODI_PROJECT_LOG.md):
  - CF-01: final evidence counts whatever the exit code (evidence()): a complete eval.json (eval_version v2, reeval 1, time_s) that
    records 'differs' or differs from the first evaluation (also after rc 137 / 1: the evaluation wrote it and was killed before
    its exit 3); the evaluation's own 'stored ... missing' message (exit 4) in eval.stdout; an exit 3 / 4 left in eval.rc.tmp when
    the wrapper ended before the rename. A dict eval.json without those markers is not a complete re-evaluation (CF-11): not final.
  - CF-01: latest_ok() needs every try of the job settled (rc 0 + compare.json, a dead.json, or another recorded rc) and the last
    try rc 0 with compare.json ok; an unsettled earlier try blocks a later success. The judge passes the attempt folder, so both
    functions also compare every complete eval.json with the first evaluation.
  - CF-03: the tries of every job that is not running are settled at the start of each round, before any decision: a restarted
    manager retries an interrupted last try in the same run instead of finishing without it.
  - CF-11: compare.json / dead.json / check.json that are readable JSON but not objects are treated like unreadable ones.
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
EXIT4_MSG = (re.compile(r'--reeval 1 but the stored \[[^\]]*\] missing'),                 # eval_qa36.py write_val_result
             re.compile(r'--reeval 1: .+: the stored \[[^\]]*\] missing \(nothing evaluated\)'))   # eval_qa36.py main
V1_FIELD = {'base': 'base', 'energy': 'energy', 'rsweep': 'rsweep', 'zeroshot': 'zeroshot_fb', 'events': 'events', 'dep': 'dep'}


def tries(d):
    return sorted(int(x[1:]) for x in os.listdir(d) if re.fullmatch(r'r\d+', x)) if os.path.isdir(d) else []


def rc_of(d):
    p = os.path.join(d, 'eval.rc')
    return open(p).read().strip() if os.path.exists(p) else None


def _json_obj(p, bad):
    """v4 (CF-11): a JSON object file -> its dict; no file -> None; unreadable or not an object -> bad."""
    try:
        if not os.path.exists(p):
            return None
        with open(p) as f:
            v = json.load(f)
    except (OSError, ValueError):
        return bad
    return v if isinstance(v, dict) else bad


def compared(d):
    """the compare.json of a try folder (dict) or None (an unreadable / non-object file counts as a difference)."""
    return _json_obj(os.path.join(d, 'compare.json'), dict(ok=False, problems=['compare.json unreadable / not an object']))


def dead_of(d):
    """v3 (CE-01): the dead.json of a try that ended without eval.rc (written once by the manager), or None."""
    return _json_obj(os.path.join(d, 'dead.json'), dict(final=True, reason='dead.json unreadable / not an object'))


def first_eval(att):
    """the first evaluation (the registered driver's attempt) as a dict, or None."""
    return _json_obj(os.path.join(att, 'eval.json'), None) if att else None


def complete_eval(ev):
    """v4 (CF-11): an eval.json that this evaluation code wrote at its very end (atomically): an object with eval_version 'v2',
    reeval 1 and time_s."""
    return isinstance(ev, dict) and ev.get('eval_version') == 'v2' and ev.get('reeval') == 1 and 'time_s' in ev


def evidence(d, ev1=None):
    """v4 (CF-01): the final evidence a try folder holds whatever its exit code, or None: an exit 3 / 4 left in eval.rc.tmp (no
    eval.rc: the wrapper ended before the rename), the exit-4 message in eval.stdout, or a complete eval.json that records 'differs'
    or (ev1 = the first evaluation) differs from it. Never a success."""
    t = os.path.join(d, 'eval.rc.tmp')
    if rc_of(d) is None and os.path.exists(t):
        v = open(t).read().strip()
        if v in FINAL_RC:
            return f'exit {v} left in eval.rc.tmp (the wrapper ended before the rename)'
    so = os.path.join(d, 'eval.stdout')
    if os.path.exists(so):
        with open(so, errors='replace') as f:
            txt = f.read()
        if any(m.search(txt) for m in EXIT4_MSG):
            return "the evaluation's 'stored result files missing' message (exit 4) in eval.stdout"
    ev = _json_obj(os.path.join(d, 'eval.json'), None)
    if complete_eval(ev):
        if ev.get('val_result_files') == 'differs':
            return "eval.json records 'differs' from the stored result files"
        P = drv.v1_v2_problem(ev1, ev) if ev1 is not None else []
        if P:
            return f'eval.json differs from the first evaluation ({len(P)} fields: {P[:3]})'
    return None


def unsettled(f):
    """v4 (CF-01): a try without a settled outcome: no eval.rc and no dead.json, or eval.rc 0 and no compare.json."""
    rc = rc_of(f)
    return (rc is None and dead_of(f) is None) or (rc == '0' and compared(f) is None)


def try_final(f, ev1=None):
    """v3 (CE-01) / v4 (CF-01): the final problem of one try folder, or None."""
    rc = rc_of(f)
    if rc in FINAL_RC:
        return f'exit {rc} (' + ('differs from the stored result files' if rc == '3' else 'stored result files missing') + ')'
    c = compared(f)
    if rc == '0' and c is not None and c.get('ok') is not True:
        return f'the re-evaluation differs from the first evaluation ({len(c.get("problems", []))} fields)'
    dd = dead_of(f)
    if dd is not None and dd.get('final') is not False:
        return f'ended without eval.rc: {dd.get("reason")}'
    e = evidence(f, ev1)                                              # v4 (CF-01): also after another rc or an interrupted try
    return (f'rc {rc}, ' if rc is not None else '') + e if e else None


def final_problem(out, jid, att=None):
    """CD-03 / v3: the reason this job is not evaluated again and not used (pre-check failed, a final problem of any try), or None.
    v4 (CF-01): with att (the attempt folder) every complete eval.json is also compared with the first evaluation."""
    d = os.path.join(out, jid)
    if os.path.exists(os.path.join(d, 'PRECHECK_FAILED')):
        return 'pre-check failed: ' + open(os.path.join(d, 'PRECHECK_FAILED')).read().strip()
    ev1 = first_eval(att)
    for k in tries(d):
        p = try_final(os.path.join(d, f'r{k}'), ev1)
        if p:
            return f'r{k}: {p}'
    return None


def latest_ok(out, jid, att=None):
    """the last r<k> folder of job jid when it has eval.rc 0 and an ok compare.json, or None. v3 (CE-01): None whenever the job has a
    final problem (a final failure of any try or PRECHECK_FAILED takes priority over a success); v4 (CF-01): None while any try of
    the job is unsettled."""
    if final_problem(out, jid, att):
        return None
    d = os.path.join(out, jid)
    ks = tries(d)
    if not ks or any(unsettled(os.path.join(d, f'r{k}')) for k in ks):
        return None
    f = os.path.join(d, f'r{ks[-1]}')
    c = compared(f)
    return f if rc_of(f) == '0' and c is not None and c.get('ok') is True else None


def precheck(att, j=None):
    """CD-03 / v3 (CE-12): the first evaluation of a DONE attempt is complete -> (run folder, None) or (None, reason)."""
    try:
        chk = json.load(open(os.path.join(att, 'check.json')))
        if not isinstance(chk, dict):                                  # v4 (CF-11)
            return None, 'check.json not an object'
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
    """v3 (CE-01) / v4 (CF-01): a try that ended without eval.rc -> dead.json (final or not); never an rc, never a success."""
    e = evidence(d, first_eval(att))
    if e:
        rec = dict(final=True, reason=e)
    elif complete_eval(_json_obj(os.path.join(d, 'eval.json'), None)):
        rec = dict(final=False, reason='a complete eval.json without eval.rc: not used (no success without an rc)')
    else:
        rec = dict(final=False, reason='no eval.rc and no complete eval.json (interrupted)')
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
    log(f'reeval v4 start pid {os.getpid()} source {source} manifest sha256 {msha[:12]} eval {drv.sha256(drv.EVAL)[:12]} jobs {len(jobs)}')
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
        else:                                                         # v4 (CF-01): another rc may still carry final evidence
            e = evidence(d, first_eval(att))
            log(f'MISMATCH {jid} {os.path.basename(d)} rc {rc} (final evidence, no retry): {e}' if e else
                f'FAILED {jid} {os.path.basename(d)} rc {rc}')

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
        for j in jobs:                                                # v4 (CF-03): settle first, then decide in the same round
            jid = j['id']
            ks = tries(os.path.join(out, jid)) if jid not in running else []
            if any(alive(tab, os.path.join(out, jid, f'r{k}')) for k in ks):
                raise SystemExit(f'{jid}: an evaluation process / lock of a try is alive and not adopted (another run of this script?)')
            for k in ks:
                if unsettled(os.path.join(out, jid, f'r{k}')):        # restarted between the end of a try and its settle
                    settle(jid, os.path.join(out, jid, f'r{k}'), att_of(jid))
        todo, waiting = [], []
        for j in jobs:
            jid = j['id']
            if jid in running:
                continue
            jd = os.path.join(a.state, 'jobs', jid)
            if not os.path.exists(os.path.join(jd, 'DONE')):          # not trained (yet) or failed: nothing to evaluate
                if not os.path.exists(os.path.join(jd, 'FAILED')) and not final_problem(out, jid):
                    waiting.append(j)
                continue
            att = att_of(jid)
            if final_problem(out, jid, att) or latest_ok(out, jid, att) or len(tries(os.path.join(out, jid))) >= MAX_TRIES:
                continue
            run, why = precheck(att, j)                               # v3 (CE-12): before every try
            if why:
                os.makedirs(os.path.join(out, jid), exist_ok=True)
                drv.put(os.path.join(out, jid, 'PRECHECK_FAILED'), f'{why} {drv.now()}\n')
                log(f'PRECHECK FAILED {jid}: {why}')
                continue
            todo.append(j)
        if not running and not todo and not waiting:
            atts = {j['id']: att_of(j['id']) if os.path.exists(os.path.join(a.state, 'jobs', j['id'], 'DONE')) else None for j in jobs}
            fin = {x: final_problem(out, x, atts[x]) for x in atts if final_problem(out, x, atts[x])}
            okn = sum(1 for x in atts if latest_ok(out, x, atts[x]))
            other = [x for x in atts if x not in fin and not latest_ok(out, x, atts[x])]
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
