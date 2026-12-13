"""MODI 2026-12-14 (user request 12-12 item 6; the registered next stage of pre-registration 6ea4f79c1, triggered by the qa13 judge:
retrain = lp). The 46-anchor model with a 32-sample context per token (PATCH=32 STRIDE=4 LPAD=24) and its memoryless / Neocortex-removed
controls, retrained on the stored MIT-BIH protocol (VAL=0: the whole training file, 30 epochs, last-epoch test macro-F1), seeds
42 / 7 / 2026, against the stored 11-token rows (flif-v1-mitbih-rd pop LIF (나), flif-v1-mitbih-ctl memoryless, flif-v1-mitbih-nqu
Neocortex removed). Readings fixed in docs/MODI_PROJECT_LOG.md (pre-registration 2026-12-14):
  T1  lp0 - base: test macro-F1 %p, the registered MIT-BIH rule (better / worse: mean >= 0.5 %p and >= 2 of 3 seeds the same sign)
      and the adoption bar (mean >= +0.1 %p and syops energy <= 1.5x)
  T2  Neocortex gaps on the test: at 46 anchors lp0 - lpn0 (memoryless), lp0 - lpu0 (removed); at 11 tokens base - nml, base - nqu
  T3  interactions gap46 - gap11 per seed (memoryless; removed): 'larger at 46 anchors' if mean >= +0.5 %p and >= 2 of 3 seeds > 0,
      'smaller at 46 anchors' mirrored, else no clear interaction
  T4  report only: the controls 46 vs 11 (lpn0 - nml, lpu0 - nqu) and the validation-stage (qa13 item 6) verdicts beside the test ones
Reproduction gate (Codex audit K, item 6): flif-v1-mitbih-tok0-repro = rd_pop_lif_memd seed 42 at 11 tokens (VAL=0), string-identical to
the stored flif-v1-mitbih-rd seed-42 row in every field except time_s / sha / dir, trained by the same commit as the 9 runs.
Fail-closed: the qa13 judge must build (its reproduction gate, grid, audits) and name lp as the retrain; the new suite's rows must match
the registered conditions exactly (summarize_qa13_judge.load_cls_new: cond / lr / val / pe / epochs / extra fields / run-folder tag and
markers / one sha / seeds 42 / 7 / 2026); that sha must be the registering commit (--sha, default: the pre-registration tag) and the
gate's; the training code at that sha must equal 6ea4f79c1 apart from the listed evaluation files; every new and stored row passes the
judge's audit (RESULT schema, ranges, config.pt vs the registered condition, weight files); every new config.pt holds the stored
protocol values (PROTO) and equals the qa13 validation-stage run of the same condition and seed apart from the validation switch, the
date and the output paths; the stored rows' weight sha256 equal the committed qa13 manifest. Verdicts / bars / labels that flip when
the printed values move by half their last digit (F1 and energy combined independently, Codex K P1) are withheld.
Codex re-audit M1 (2026-12-14, after the run; the run itself used the registered 1dc0255c7 version, this version re-judges the stored
rows post hoc): the half unit is widened outward by 1e-6 of itself (summarize_qa13_judge.OUTWARD) so that exact interval ends are not lost
to float error (P1); the gate raw.txt is parsed strictly before its fields are compared (P2-2); validation-stage verdicts are carried with
their rounding status (P2-5). The new runs' weight sha256 are first digests (no earlier reference to compare with).
usage (forecasting folder): python summarize_qa13_tok0.py [--res R --cls C --out O --sha S] [--precheck | --gate-only]
"""
import argparse
import itertools
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summarize_qa13_judge as Z  # noqa: E402

SUITE = 'flif-v1-mitbih-tok0'
GM0 = 'flif-v1-mitbih-tok0-repro'
L0 = ('_nope_', '_nromemd_', '_lpad24_', '_ts4_', '_tp_')
EX = dict(patch='32', stride='4', lpad='24')
SPEC = dict(lp0=Z.sp(Z.POP, need=L0, extra=EX), lpn0=Z.sp(Z.NML, need=L0 + ('_nomem_',), extra=EX),
            lpu0=Z.sp(Z.NQU, need=L0 + ('_nqu_',), extra=EX))
BASE_SHA = '6ea4f79c1'
TAG = 'exp/nsmt-flif-neo-20261214-qa13tok0-prereg'
MANIFEST = os.path.join(HERE, 'results', 'flif-v1-qa13-judge', 'flif-v1-qa13-decision.json')
# files changed after 6ea4f79c1 that the MIT-BIH training does not import or run (evaluation / diagnostics / judges / tests / checks)
NONTRAIN = {f'NSMT/nsmt_flif_v1/classification/{f}' for f in (
    'causal_eval.py', 'fillpos_eval.py', 'qa13_diag.py', 'qa13eval_tables.py', 'qa13eval_validate.py', 'scripts/qa13diag_run.sh',
    'scripts/qa13eval_run.sh', 'test_qa13_diag_rows.py', 'test_qa13eval_validate.py')} | {f'NSMT/nsmt_flif_v1/forecasting/{f}' for f in (
    'summarize_qa13_tok0.py', 'test_summarize_qa13_tok0.py', 'scripts/qa13tok0_driver.sh', 'scripts/check_qa13tok0_cmd.sh')}
# the stored MIT-BIH protocol and the token setting, fixed independently of any run (Codex K P2-3; key names of config.pt)
PROTO = dict(lr=0.01, max_lr=0.005, batch_size=512, epoch=30, scheduler='cosine', warm_up_epoch=0, lr_warmup=-1.0, weight_decay=0.0001,
             wd_exclude_1d=1, cls_head_dropout=0.0, head_wd=None, seq_len=187, embed_dim=384, num_heads=8, num_layers=1,
             time_num_layers=2, hippo_T=4, ssa_pe=0, patch_size=32, token_step=4, token_pad=1, token_lpad=24, token_shuffle=False,
             crop_tokens=0, mitbih_val=False, attn_scale_mult=1.0)
CFG_FREE = {'mitbih_val', 'date', 'save_log_path', 'save_model_state_path', 'save_result_path'}


def stop(msg):
    Z.stop(msg)


def code_same(sha):
    """the training code at the runs' sha equals 6ea4f79c1 (the qa13 pool) apart from the evaluation files (and results / records)"""
    top = subprocess.run(['git', '-C', HERE, 'rev-parse', '--show-toplevel'], capture_output=True, text=True, check=True).stdout.strip()
    r = subprocess.run(['git', '-C', top, 'diff', '--name-only', BASE_SHA, sha, '--', 'NSMT/nsmt_flif_v1', 'NSMT/scripts'],
                       capture_output=True, text=True)
    if r.returncode != 0:
        stop(f'git diff {BASE_SHA} {sha} failed: {r.stderr.strip()[:200]}')
    ch = [f for f in r.stdout.split() if '/results/' not in f and '/qa_20261213/' not in f and f not in NONTRAIN]
    if ch:
        stop(f'training code at {sha} differs from {BASE_SHA}: {ch[:6]}')
    return True


def tag_sha():
    r = subprocess.run(['git', '-C', HERE, 'rev-parse', '--short', f'{TAG}^{{commit}}'], capture_output=True, text=True)
    if r.returncode != 0:
        stop(f'pre-registration tag {TAG} not found (pass --sha)')
    return r.stdout.strip()


def qa13(res, cls):
    """the qa13 judge (its gate, grid, audits, readings); this stage exists only if it names lp as the item-6 retrain"""
    o = Z.build(res, cls)
    if o['mit']['item6'].get('retrain') != 'lp':
        stop(f'qa13 item 6 retrain = {o["mit"]["item6"].get("retrain")} (this stage is registered for lp)')
    return o


def gate(cls):
    """the tok0 reproduction gate: one row, stored-protocol pop LIF (나) seed 42 at 11 tokens, equal to the stored row but time_s / sha /
    dir"""
    Z.strict_raw(os.path.join(cls, GM0, 'raw.txt'))                  # Codex M1 P2-2: duplicate keys / malformed tokens / 'RESULTjunk' first
    gc = Z.Q.parse_cls(os.path.join(cls, GM0, 'raw.txt'))
    if len(gc) != 1:
        stop(f'{GM0}: {len(gc)} rows, want 1')
    seen = {}
    g = Z.Q.load_cls(cls, GM0, Z.POP, seen, seeds=('42',), only=True).get('42')
    r = Z.Q.load_cls(cls, Z.STM['base'][0], Z.POP, seen, seeds=('42',), only=True).get('42')
    if g is None or r is None:
        stop(f'tok0 gate: gate row {g is not None}, stored row {r is not None} (want both)')
    Z.FB.allfin(g, 'tok0 gate'); Z.FB.allfin(r, 'tok0 gate stored')
    if r['sha'] != Z.STM['base'][2]:
        stop(f'tok0 gate: stored row training sha {r["sha"]} (want {Z.STM["base"][2]})')
    if f'/{GM0}/MITBIH/' not in g['dir'] or f'+{Z.POP}_lr0.01_v0_wdx+seed42+' not in g['dir']:
        stop(f'tok0 gate: run folder outside {GM0} / without the stored tag: {g["dir"]}')
    nf = Z.Q.same_fields(g, r, 'tok0 (MIT-BIH, 11 tokens)')
    return dict(fields=nf, f1=g['f1'], sha=g['sha'], stored_sha=r['sha'], ref=Z.STM['base'][0], dir=g['dir'])


def proto_ok(a, x, v):
    if x not in a:
        return False
    g = a[x]
    if v is None:
        return g is None
    if isinstance(v, bool):
        return isinstance(g, bool) and g == v
    if isinstance(v, (int, float)):
        return isinstance(g, (int, float)) and not isinstance(g, bool) and float(g) == float(v)
    return g == v


def cfg_check(cls, N):
    """every new config.pt: the PROTO values (independent of any run), and equal to the qa13 validation-stage run of the same condition
    and seed (flif-v1-mitbih-tok, VAL=1, patch 32 / stride 4 / lpad 24, 30 epochs) apart from the validation switch (False here, True
    there), the date and the output paths (the judge's expect_cfg checks a registered key subset only; Codex K P2-3)"""
    import torch
    V = Z.Q.parse_cls(os.path.join(cls, 'flif-v1-mitbih-tok', 'raw.txt'))
    n = 0
    for k, rows in N.items():
        cond = SPEC[k]['cond']
        for s, d in rows.items():
            where = f'{SUITE} {k} seed {s}'
            m = [v for v in V if v.get('cond') == cond and v.get('seed') == s and v.get('val') == '1' and v.get('patch') == '32'
                 and v.get('stride') == '4' and v.get('lpad') == '24' and v.get('epochs') == '30' and 'asm' not in v and 'wu' not in v]
            if len(m) != 1:
                stop(f'{where}: {len(m)} validation-stage rows of the same condition in flif-v1-mitbih-tok')
            a, b = (torch.load(os.path.join(x['dir'], 'model_state', 'config.pt'), map_location='cpu') for x in (d, m[0]))
            if not isinstance(a, dict) or not isinstance(b, dict):
                stop(f'{where}: config.pt is not a dict')
            bad = {x: (a.get(x, '<absent>'), v) for x, v in PROTO.items() if not proto_ok(a, x, v)}
            if bad:
                stop(f'{where}: config.pt differs from the stored protocol (PROTO): {bad}')
            diff = sorted(x for x in set(a) | set(b) if a.get(x, '<absent>') != b.get(x, '<absent>'))
            if set(diff) - CFG_FREE or b.get('mitbih_val') is not True:
                stop(f'{where}: config.pt differs from the validation-stage run beyond {sorted(CFG_FREE)}: '
                     f'{ {x: (a.get(x, "<absent>"), b.get(x, "<absent>")) for x in diff if x not in CFG_FREE or x == "mitbih_val"} }')
            n += 1
    return n


def weights(stored_dirs, all_dirs, ref):
    """sha256 of the weight files of every selected run (computed by the judge audit); the stored runs' must equal the committed qa13
    manifest (an identity check against an earlier record, not only a digest; Codex K P2-4)"""
    out = {}
    for p in all_dirs:
        if p not in Z.MAN:
            stop(f'weights: no audited hash for {p}')
        out[p] = dict(Z.MAN[p])
    for p in stored_dirs:
        if p not in ref:
            stop(f'weights: stored run {p} not in the qa13 manifest')
        if ref[p] != out[p]:
            stop(f'weights: stored run {p} weight sha256 differs from the qa13 manifest')
    return out


def vc(A, B, where):
    """the registered MIT-BIH comparison; the rounding check perturbs F1 and energy independently (4 corners: F1 for or against A,
    energy for or against A) besides the judge's 2 joint ones (Codex K P1)"""
    r = Z.vc(A, B, where=where)
    alt = []
    for sf, se in itertools.product((1, -1), (1, -1)):
        a = Z.pert(Z.pert(A, sf, ('f1',)), se, ('syn_energy_uJ',))
        b = Z.pert(Z.pert(B, -sf, ('f1',)), -se, ('syn_energy_uJ',))
        alt.append(Z._vc(a, b))
    bad = [l for l in ('verdict', 'bar') if any(x[l] != r[l] for x in alt)]
    if bad and r['rounding'] == 'stable':
        r['rounding'] = 'rounding boundary: ' + ', '.join(bad) + ' flip within the output rounding (withheld)'
        Z.FLAGS.append(f'{where}: {", ".join(bad)} (independent F1 / energy corners)')
    return r


def vr(c):
    """a validation-stage reading carried with its rounding status (Codex M1 P2-5: a withheld verdict must stay withheld here)"""
    return dict(verdict=c['verdict'], rounding=c['rounding'])


def vtxt(c):
    return c['verdict'] if c['rounding'] == 'stable' else f"withheld (rounding boundary): {c['verdict']}"


def build(res, cls, sha, check_code=True, ref=None):
    o = qa13(res, cls)
    g = gate(cls)
    if g['sha'] != sha:
        stop(f'{GM0}: gate sha {g["sha"]} (want the registering commit {sha})')
    if check_code:
        code_same(sha)
    if ref is None:
        ref = json.load(open(MANIFEST))['weights_sha256']
    Z.MIT_NEW[SUITE] = SPEC                                            # registered after the qa13 build (its grid stays the qa13 one)
    try:
        Z.strict_raw(os.path.join(cls, SUITE, 'raw.txt'))
        Z.SEL['mit'].clear()
        seen = {}
        Z.Q.folder(g['dir'], 'tok0 gate', seen)
        C = {k: Z.load_cls_stored(cls, k, seen) for k in ('base', 'nml', 'nqu')}
        for k in C:
            Z.SEL['mit'] += [(Z.STM[k][0], Z.STSP[k], 'MITBIH', s, d['dir']) for s, d in C[k].items()]
        N, s_ = Z.load_cls_new(cls, SUITE, seen)
        if s_ != sha:
            stop(f'{SUITE}: training sha {s_} (want the registering commit {sha})')
        Z.audit('mit', cls, Z.SEL['mit'])
        ncfg = cfg_check(cls, N)
        stored = [d['dir'] for k in C for d in C[k].values()]
        W = weights(stored, [p for *_, p in Z.SEL['mit']], ref)
    finally:
        Z.MIT_NEW.pop(SUITE, None)
    nf = len(Z.FLAGS)
    t = dict(sha=sha, qa13_sha=o['sha'], gate=g, rows=len(Z.SEL['mit']), cfg_checked=ncfg, weights_sha256=W)
    t['T1'] = vc(N['lp0'], C['base'], 'tok0 T1 lp0-base')
    pairs = dict(nml46=(N['lp0'], N['lpn0']), nqu46=(N['lp0'], N['lpu0']), nml11=(C['base'], C['nml']), nqu11=(C['base'], C['nqu']))
    t['T2'] = {k: vc(a, b, f'tok0 T2 {k}') for k, (a, b) in pairs.items()}
    gaps = {k: Z.dif(a, b) for k, (a, b) in pairs.items()}
    gb = {k: Z.difb(a, b) for k, (a, b) in pairs.items()}
    t['T3'] = {c: Z.inter_cls([a - b for a, b in zip(gaps[f'{c}46'], gaps[f'{c}11'])], 'larger at 46 anchors', 'smaller at 46 anchors',
                              b=Z.addb(gb[f'{c}46'], gb[f'{c}11']), where=f'tok0 T3 {c}') for c in ('nml', 'nqu')}
    t['T4'] = dict(nml_46_11=vc(N['lpn0'], C['nml'], 'tok0 T4 lpn0-nml'), nqu_46_11=vc(N['lpu0'], C['nqu'], 'tok0 T4 lpu0-nqu'),
                   val_stage=dict(lp_vs_b11=vr(o['mit']['item6']['recovery']['lp']['vs_base']),
                                  gaps={k: vr(v) for k, v in o['mit']['item6']['gap_verdicts'].items()},
                                  I_nml=vr(o['mit']['item6']['I_nml']), I_nqu=vr(o['mit']['item6']['I_nqu'])))
    v1 = t['T1']['verdict']
    t['label_solution'] = ('the 46-anchor model stays clearly below the 11-token model on the stored protocol (not a fix of the drop)'
                           if v1 == 'worse' else
                           'the 46-anchor model is clearly better than the 11-token model on the stored protocol' if v1 == 'better' else
                           'the 46-anchor model shows no clear difference from the 11-token model on the stored protocol (no clear drop at '
                           '46 anchors with a 32-sample context; equality is not shown)')
    t['label_solution'] += f"; adoption bar {t['T1']['bar']} (mean {t['T1']['mean_d']:+.2f} %p, energy {t['T1']['energy_x']:.2f}x)"
    if t['T1']['rounding'] != 'stable':
        t['label_solution'] = 'withheld (rounding boundary): ' + t['label_solution']
    q = t['T3']['nqu']
    t['label_neocortex'] = ('in this MIT-BIH protocol, the Neocortex-removal gap of the 46-anchor setting is larger than that of the stored '
                            '11-token setting on the test' if q['verdict'] == 'larger at 46 anchors' else
                            'in this MIT-BIH protocol, the Neocortex-removal gap of the 46-anchor setting is smaller than that of the stored '
                            '11-token setting on the test' if q['verdict'] == 'smaller at 46 anchors' else
                            'no clear difference of the Neocortex-removal gap between the 46-anchor and the 11-token setting on the test '
                            '(not shown)')
    if q['rounding'] != 'stable':
        t['label_neocortex'] = 'withheld (rounding boundary): ' + t['label_neocortex']
    t['rounding_flags'] = Z.FLAGS[nf:]
    t['cells'] = {k: {s: dict(f1=float(d['f1']), syn_energy_uJ=float(d['syn_energy_uJ']), rho_neo=d.get('rho_neo'), dir=d['dir'])
                      for s, d in rows.items()} for k, rows in list(N.items()) + [('base', C['base']), ('nml', C['nml']), ('nqu', C['nqu'])]}
    return t


def row(name, c):
    return (f"| {name} | {' / '.join(f'{x:+.2f}' for x in c['d'])} | {c['mean_d']:+.2f} | {c['verdict']} | {c['energy_x']:.3f}x | {c['bar']} |"
            + ('' if c['rounding'] == 'stable' else ' (rounding boundary)'))


def markdown(t):
    g = t['gate']
    L = [f"# qa13 item 6, retrain stage (VAL=0, stored protocol): 46 anchors / 32-sample context vs 11 tokens (sha {t['sha']})", '',
         f"qa13 judge built (sha {t['qa13_sha']}, retrain = lp). Gate PASS: {GM0} seed 42 = stored {g['ref']} row in {g['fields']} fields "
         f"(f1 {g['f1']}). {t['rows']} rows audited (schema, ranges, config.pt, weight files); {t['cfg_checked']} new config.pt hold the "
         f"stored protocol and equal their validation-stage runs apart from {sorted(CFG_FREE)}; stored weights = the qa13 manifest.", '',
         '| comparison (test macro-F1) | per seed 42 / 7 / 2026 (%p) | mean | verdict | energy | bar |', '|---|---|---|---|---|---|',
         row('T1 46 anchors - 11 tokens (lp0 - base)', t['T1']),
         row('T2 46: model - memoryless', t['T2']['nml46']), row('T2 46: model - Neocortex removed', t['T2']['nqu46']),
         row('T2 11: model - memoryless (stored)', t['T2']['nml11']), row('T2 11: model - Neocortex removed (stored)', t['T2']['nqu11']),
         row('T4 memoryless 46 - 11', t['T4']['nml_46_11']), row('T4 Neocortex removed 46 - 11', t['T4']['nqu_46_11']), '',
         '| interaction (%p) | per seed 42 / 7 / 2026 | mean | verdict |', '|---|---|---|---|']
    for c, nm in (('nml', 'T3 gap(memoryless) 46 - 11'), ('nqu', 'T3 gap(Neocortex removed) 46 - 11')):
        x = t['T3'][c]
        L.append(f"| {nm} | {' / '.join(f'{v:+.2f}' for v in x['d'])} | {x['mean']:+.2f} | {x['verdict']} |"
                 + ('' if x['rounding'] == 'stable' else ' (rounding boundary)'))
    v = t['T4']['val_stage']
    L += ['', f"validation stage (qa13 item 6): lp - b11 {vtxt(v['lp_vs_b11'])}; gaps { {k: vtxt(x) for k, x in v['gaps'].items()} }; "
          f"I_nml {vtxt(v['I_nml'])}; I_nqu {vtxt(v['I_nqu'])}", '',
          f"label (solution): {t['label_solution']}", '', f"label (Neocortex): {t['label_neocortex']}", '',
          '| model | F1 42 / 7 / 2026 | energy uJ | rho_neo |', '|---|---|---|---|']
    for k, rows in t['cells'].items():
        f1s = ' / '.join(f"{100 * rows[s]['f1']:.2f}" for s in Z.SEEDS)
        ens = ' / '.join(f"{rows[s]['syn_energy_uJ']:.2f}" for s in Z.SEEDS)
        rhos = ' / '.join(str(rows[s]['rho_neo']) for s in Z.SEEDS)
        L.append(f'| {k} | {f1s} | {ens} | {rhos} |')
    L += ['', '## rounding boundaries', ''] + ([f'- {x}' for x in t['rounding_flags']] or ['- none'])
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--res', default=os.path.join(HERE, 'results'))
    ap.add_argument('--cls', default=os.path.join(HERE, '..', 'classification', 'results'))
    ap.add_argument('--out', default=os.path.join(HERE, 'results', 'flif-v1-qa13-tok0'))
    ap.add_argument('--sha', default=None, help='registering commit (default: the pre-registration tag)')
    ap.add_argument('--precheck', action='store_true', help='before any training: the qa13 judge names lp, the code at --sha is the qa13 one')
    ap.add_argument('--gate-only', action='store_true', help='after the gate run: precheck + the reproduction gate')
    a = ap.parse_args()
    sha = a.sha or tag_sha()
    if a.precheck or a.gate_only:
        qa13(a.res, a.cls)
        code_same(sha)
        if a.precheck:
            print(f'PRECHECK PASS: qa13 retrain = lp, training code at {sha} = {BASE_SHA}')
            return
        g = gate(a.cls)
        if g['sha'] != sha:
            stop(f'{GM0}: gate sha {g["sha"]} (want {sha})')
        print(f'GATE PASS: {GM0} = stored {g["ref"]} seed 42 in {g["fields"]} fields (f1 {g["f1"]}), sha {g["sha"]}')
        return
    t = build(a.res, a.cls, sha)
    os.makedirs(a.out, exist_ok=True)
    md = markdown(t)
    open(os.path.join(a.out, 'flif-v1-qa13-tok0-summary.md'), 'w').write(md)
    json.dump(t, open(os.path.join(a.out, 'flif-v1-qa13-tok0-decision.json'), 'w'), indent=1)
    print(md)


if __name__ == '__main__':
    main()
