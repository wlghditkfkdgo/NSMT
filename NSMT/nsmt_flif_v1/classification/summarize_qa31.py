"""MODI 2026-12-23 (qa31 / E33; to be pre-registered in docs/MODI_PROJECT_LOG.md): the joint stage-2 direction label of the dendrite
proposal stage 1. Codex BN P1-1: the label is never read from a decision file alone. This script
  1. requires --sha = the commit of the pre-registration tag (summarize_qa31_mitbih.TAG);
  2. re-runs both judges itself with every check on: summarize_qa31_mitbih.build (code at --sha = the registered change, the gate, the
     16 run folders) and summarize_qa31_shd.build (the gate re-checked, the 15 run folders);
  3. requires both recomputed decisions to be registered (code / artifact / gate checks on, 15 new rows each) and the decision files the
     judges wrote to equal the recomputation (whole json); optionally (--weights, written by the driver right after stage 2) every listed
     weight file to have its listed sha256 and every weight file the judges read to be listed with the same hash (Codex BN P2-1);
  4. draws the label from the recomputed G1 accuracy verdicts only (Codex BN P1-2): better -> shown, worse -> reversed, MIT-BIH
     'withheld' (its registered 4-corner rounding check withholds the whole comparison) -> withheld, no clear difference -> not shown.
     An SHD adoption bar within the energy rounding ('bar withheld') never changes the label; it is shown beside it.
Registered rule on G1 = Q1 - Q0 (the 4 branch states vs the soma membrane as the query source, each through a learned projection + BN):
  withheld       G1 withheld in MIT-BIH (rounding boundary) -> no direction label
  not supported  G1 reversed (the soma readout clearly better) in either task -> stage 2 not started on this basis; the user decides
  supported      G1 shown in at least one task and not reversed in the other -> stage 2 is a registered next candidate; the user decides
  not shown      otherwise (no clear difference in both, bar-only readings included) -> stage 2 would be a structural exploration
                 without an accuracy basis from stage 1; the user decides
Stage 2 (user spec, not trained here; BM option B): (가) every branch fires and resets on its own, the query = Linear + BN of the last
layer's 4 branch membranes, no query spike. Stage 1 shares with it only the query form "4D -> D Linear + BN, graded" (Codex BN P3-1);
reset timing, the shortcut, the branch transmission and the linear-recurrence path are fixed by a later registration. 'supported' is
not a claim that the soma-removed network works: stage 1 keeps the soma at every site and changes only the query readout.
G2 (graded vs spike query) and G3 / G4 are shown beside the label per task; they do not change it. G2 label limits: SHD low Q2 query
activity withholds the SHD G2 label (numbers stand); the MIT-BIH Q2 query activity is not checked.
usage (classification folder): python summarize_qa31.py --mitbih M --shd S --shd-raw R --shd-gate-raw G --npz N --log_root L --sha SHA
  --out O [--cls results] [--weights W]
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_qa31_mitbih as JM  # noqa: E402
import summarize_qa31_shd as JS  # noqa: E402


class Stop(Exception):
    pass


def stop(msg):
    raise Stop(msg)


def norm(o):
    """the json form a judge writes (floats round-trip exactly)"""
    return json.loads(json.dumps(o, indent=1, default=str, allow_nan=False))


def g1_of(task, verdict):
    """the joint input from the recomputed G1 accuracy verdict (Codex BN P1-2); bars never enter"""
    if verdict == 'better':
        return 'shown'
    if verdict == 'worse':
        return 'reversed'
    if verdict == 'no clear difference':
        return 'not shown'
    if verdict == 'withheld' and task == 'MIT-BIH':
        return 'withheld'
    stop(f'{task}: G1 verdict {verdict!r} is not a registered verdict')


def direction(rm, rs):
    if 'withheld' in (rm, rs):
        return 'withheld', 'G1 is withheld (MIT-BIH rounding boundary): no direction label is drawn'
    if 'reversed' in (rm, rs):
        return 'not supported', ('the soma-membrane query (Q0) was clearly better than the branch-state query (Q1) in '
                                 + ' and '.join(t for t, r in (('MIT-BIH', rm), ('SHD', rs)) if r == 'reversed')
                                 + ' -> stage 2 is not started on this basis; the user decides')
    if 'shown' in (rm, rs):
        return 'supported', ('the branch-state query (Q1) was clearly better than the soma-membrane query (Q0) in '
                             + ' and '.join(t for t, r in (('MIT-BIH', rm), ('SHD', rs)) if r == 'shown')
                             + ' and not reversed in the other task -> stage 2 is a registered next candidate; the user decides whether '
                               'to run it (stage 1 kept the soma at every site; it shares with stage 2 only the graded 4D -> D Linear + BN '
                               'query form)')
    return 'not shown', ('no clear advantage of the branch-state query over the soma-membrane query in either task -> stage 2 would be '
                         'a structural exploration without an accuracy basis from stage 1; the user decides')


def check_registered(m, s, sha):
    """both recomputed decisions are registered readings of the registering commit (Codex BN P1-1)"""
    rm, rs = m.get('registration', {}), s.get('registration', {})
    if m.get('sha') != sha or m.get('task') != 'MIT-BIH' or s.get('sha') != sha or s.get('task') != 'SHD':
        stop(f'sha / task: MIT-BIH {m.get("sha")} / {m.get("task")}, SHD {s.get("sha")} / {s.get("task")} (want {sha})')
    if not (rm.get('registered') is True and rm.get('code_checked') is True and rm.get('artifacts_checked') is True
            and rm.get('gate_rows') == 1 and rm.get('rows') == 15 and rm.get('artifacts') == 16 and rm.get('tag') == JM.TAG):
        stop(f'MIT-BIH: not a registered reading ({rm})')
    if not (rs.get('registered') is True and rs.get('gate_passed') is True and rs.get('rows') == 15 and rs.get('artifacts') == 15
            and s.get('registered_reading') is True):
        stop(f'SHD: not a registered reading ({ {k: v for k, v in rs.items() if k != "gate"} })')
    for t, o in (('MIT-BIH', m), ('SHD', s)):
        if set(o.get('verdicts', {})) != {'G1', 'G2', 'G3', 'G4'} or set(o.get('readings', {})) != {'G1', 'G2', 'G3', 'G4'}:
            stop(f'{t}: verdicts / readings {o.get("verdicts")} / {o.get("readings")}')


def same_as_file(task, fresh, path):
    """the decision file the judge wrote = the recomputation (whole json)"""
    if not os.path.isfile(path):
        stop(f'{task} decision file {path}: missing')
    filed = json.load(open(path))
    f = norm(fresh)
    if filed != f:
        bad = sorted(k for k in set(f) | set(filed) if f.get(k) != filed.get(k))
        stop(f'{task} decision file {path} differs from the recomputed decision in {bad[:6]}')


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def check_weights(path, m, smf):
    """Codex BN P2-1: the weight list written right after stage 2 (sha256sum format, paths relative to the classification folder):
    every listed file still has its hash; every weight file the judges read is listed with the same hash"""
    L = {}
    for i, ln in enumerate(open(path), 1):
        h, _, p = ln.rstrip('\n').partition('  ')
        if len(h) != 64 or not p:
            stop(f'{path}:{i}: not a sha256sum line')
        rp = os.path.realpath(os.path.join(HERE, p))
        if rp in L:
            stop(f'{path}:{i}: {p} listed twice')
        L[rp] = h
    for rp, h in L.items():
        if not os.path.isfile(rp) or sha256(rp) != h:
            stop(f'{rp}: missing or its sha256 differs from the list written after stage 2')
    want = {os.path.realpath(os.path.join(d, 'model_state', 'best+model.pt')): h for d, h in m['weights_sha256'].items()}
    for r in smf['runs'].values():
        want[os.path.realpath(os.path.join(r['dir'], 'model_state', 'checkpoint.pth'))] = r['checkpoint_sha256']
        want[os.path.realpath(os.path.join(r['dir'], 'model_state', 'best+model.pt'))] = r['best_model_sha256']
    bad = [p for p, h in want.items() if L.get(p) != h]
    if bad:
        stop(f'{len(bad)} weight files read by the judges are not in the list with the same hash: {bad[:3]}')
    return len(L), len(want)


def joint(m, s, sha):
    """the label and the table from two recomputed registered decisions"""
    check_registered(m, s, sha)
    rm, rs = g1_of('MIT-BIH', m['verdicts']['G1']), g1_of('SHD', s['verdicts']['G1'])
    lab, txt = direction(rm, rs)
    act = s.get('q2_activity', {}).get('result')
    g2lim = {'MIT-BIH': 'Q2 query activity not checked',
             'SHD': 'G2 label withheld: low activity' if act != 'pass' else 'Q2 query activity pass'}
    o = dict(sha=sha, direction=lab, text=txt, g1_input={'MIT-BIH': rm, 'SHD': rs},
             verdicts={'MIT-BIH': m['verdicts'], 'SHD': s['verdicts']}, readings={'MIT-BIH': m['readings'], 'SHD': s['readings']},
             labels={'MIT-BIH': m['labels'], 'SHD': s['labels']}, q2_activity_shd=act, g2_limits=g2lim,
             shd_bar_withheld=sorted(g for g, r in s['readings'].items() if r == 'bar withheld'))
    L = [f'# qa31 joint stage-2 direction label (sha {sha}; both judges re-run with every check on)', '', f'**{lab}**: {txt}', '',
         'G1 input = the G1 accuracy verdict (better -> shown, worse -> reversed, MIT-BIH rounding -> withheld, else not shown); bars do '
         'not enter (Codex BN P1-2).', '',
         '| task | G1 Q1 - Q0 verdict (input) | G1 reading | G2 Q1 - Q2 reading | G2 limit | G3 Q1 - F | G4 Q0 - F |',
         '|---|---|---|---|---|---|---|']
    for t, x, r_ in (('MIT-BIH', m, rm), ('SHD', s, rs)):
        r = x['readings']
        L.append(f"| {t} | {x['verdicts']['G1']} ({r_}) | {r['G1']} | {r['G2']} | {g2lim[t]} | {r['G3']} | {r['G4']} |")
    L += ['', 'G2, G3 and G4 are shown beside the label; they do not change it. SHD bar readings withheld at the energy rounding: '
          + (', '.join(o['shd_bar_withheld']) or 'none') + f". SHD Q2 query activity: {act}."]
    return o, L


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--mitbih', required=True, help='the MIT-BIH decision json the judge wrote')
    ap.add_argument('--shd', required=True, help='the SHD decision.json the judge wrote')
    ap.add_argument('--shd-raw', dest='shd_raw', required=True)
    ap.add_argument('--shd-gate-raw', dest='shd_gate_raw', required=True)
    ap.add_argument('--shd-ref', dest='shd_ref', default=os.path.join(HERE, 'results', 'flif-v1-shd-qa30-smoke', 'raw.txt'))
    ap.add_argument('--npz', required=True)
    ap.add_argument('--log_root', required=True)
    ap.add_argument('--cls', default=os.path.join(HERE, 'results'))
    ap.add_argument('--weights', default=None)
    ap.add_argument('--sha', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            tag = JM.tag_sha()
            if a.sha != tag:
                stop(f'--sha {a.sha} is not the pre-registration tag commit {tag}')
            m = JM.build(a.cls, a.sha, check_code=True, check_art=True)
            s, smf, _ = JS.build(JS.parse_args(['--raw', a.shd_raw, '--sha', a.sha, '--npz', a.npz, '--log_root', a.log_root,
                                                '--gate_raw', a.shd_gate_raw, '--ref', a.shd_ref, '--out', a.out]))
    except JS.Stop as e:
        stop(f'recomputation (SHD judge): {e}')
    except JM.Stop:                                   # the MIT-BIH judge prints 'STOP: <reason>' and exits with 1
        stop('recomputation (MIT-BIH judge): ' + ((buf.getvalue().strip().splitlines() or ['?'])[-1]))
    same_as_file('MIT-BIH', m, a.mitbih)
    same_as_file('SHD', s, a.shd)
    o, L = joint(m, s, a.sha)
    if a.weights:
        nl, nw = check_weights(a.weights, m, smf)
        o['weights_checked'] = dict(listed=nl, read_by_judges=nw)
        L += ['', f'Weight files: {nl} listed after stage 2, all with their hash; the {nw} the judges read are among them.']
    os.makedirs(a.out, exist_ok=True)
    json.dump(o, open(os.path.join(a.out, 'direction.json'), 'w'), indent=1, allow_nan=False)
    open(os.path.join(a.out, 'summary.md'), 'w').write('\n'.join(L) + '\n')
    print('\n'.join(L))
    return o


if __name__ == '__main__':
    try:
        main()
    except Stop as e:
        print(f'STOP: {e}')
        sys.exit(2)
