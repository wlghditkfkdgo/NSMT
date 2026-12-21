"""My independent recomputation of the qa22 / E24 screen (own parser; reads only val columns + total_fft_uJ; prints no test column).
Rules from the 2026-12-22 00:17 pre-registration entry (section 5). Exact rationals of the printed strings; rounding box +-5e-7."""
import sys, itertools
from fractions import Fraction as Fr

W22 = '/dev/shm/claude_scratch_29521dc8/wt-qa22/NSMT/nsmt_flif_v1'
W21 = '/dev/shm/claude_scratch_29521dc8/wt-qa21/NSMT/nsmt_flif_v1'
H = Fr(5, 10 ** 7)


def rows(path):
    out = []
    for ln in open(path):
        ln = ln.strip()
        if not ln:
            continue
        if not ln.startswith('RESULT '):
            sys.exit('non-RESULT line in %s' % path)
        kv = {}
        for t in ln.split()[1:]:
            k, v = t.split('=', 1)
            if k in kv:
                sys.exit('repeated field %s in %s' % (k, path))       # Codex AR P3-1: stop, do not overwrite
            kv[k] = v
        out.append(kv)
    return out


def key_unique(rs, keys):
    d = {}
    for r in rs:
        k = tuple(r[x] for x in keys)
        if k in d:
            sys.exit('duplicate %s' % (k,))
        d[k] = r
    return d


mit = []
for s in ('qa22-repro', 'qa22v', 'qa22vb'):
    mit += rows('%s/classification/results/flif-v1-mitbih-%s/raw.txt' % (W22, s))
M = key_unique(mit, ('cond', 'seed', 'pe'))
ett = rows('%s/forecasting/results/flif-v1-ett-qa22/raw.txt' % W22)
E = key_unique(ett, ('cond', 'ds', 'pl', 'seed'))
SEEDS = ('42', '7', '2026')
CELLS = [('ETTh1', '96'), ('ETTh1', '720'), ('ETTm1', '96'), ('ETTm1', '720')]
q21 = [r for r in rows('%s/forecasting/results/flif-v1-ett-qa21orig/raw.txt' % W21) if r['cond'] == 'rd_pop_lif_memd']
F21 = key_unique([r for r in q21 if (r['ds'], r['pl']) in CELLS and r['seed'] in SEEDS], ('ds', 'pl', 'seed'))   # Codex AR P3-1
want_m = {(c, s, pe) for c in ('rd_pop_lif_memd', 'rd_pop_lif_memd_mtqm', 'rd_pop_lif_memd_mtqs') for s in SEEDS for pe in ('0', '1')}
want_e = {(c, ds, pl, s) for c in ('rd_pop_lif_memd_mtqm', 'rd_pop_lif_memd_mtqs') for ds, pl in CELLS for s in SEEDS}
if set(M) != want_m or set(E) != want_e or set(F21) != {(ds, pl, s) for ds, pl in CELLS for s in SEEDS}:
    sys.exit('row sets are not the registered ones')
print('MIT rows', len(M), '(registered 18)', 'ETT new rows', len(E), '(24)', 'qa21 F rows used', len(F21), '(12: ETTh1 / ETTm1 x H96 / H720 x 3 seeds)')


def fr(s):
    assert len(s.split('.')[-1]) == 6, s
    return Fr(s)


def mit_read(var, pe, fv=None):
    """fv: dict cond->value override (for box corners)."""
    ds_ = []
    for s in SEEDS:
        a = fr(M[(var, s, pe)]['val_f1']); b = fr(M[('rd_pop_lif_memd', s, pe)]['val_f1'])
        ds_.append((a, b))
    return ds_


def mit_label(pairs):
    d = [100 * (a - b) for a, b in pairs]
    m = sum(d) / 3
    pos = sum(x > 0 for x in d); neg = sum(x < 0 for x in d)
    lab = 'better' if (m >= Fr(1, 2) and pos >= 2) else 'worse' if (m <= -Fr(1, 2) and neg >= 2) else 'ncd'
    bar = m >= Fr(1, 10) and pos >= 2
    return lab, bar, m, d


def box(pairs, fn, idx):
    outs = set()
    n = len(pairs)
    # extreme corners + every per-pair sign: enumerate all 2^(2n) corners of the box (n <= 3 for MIT, use per-pair for ETT)
    for signs in itertools.product((-1, 1), repeat=2 * n):
        pp = [(a + signs[2 * i] * H, b + signs[2 * i + 1] * H) for i, (a, b) in enumerate(pairs)]
        outs.add(fn(pp)[idx])
    return outs


def ett_label(pairs):
    r = [a / b - 1 for a, b in pairs]
    R = sum(r) / len(r)
    lo = sum(x < 0 for x in r); hi = sum(x > 0 for x in r)
    lab = 'better' if (R <= -Fr(1, 100) and lo >= 8) else 'worse' if (R >= Fr(1, 100) and hi >= 8) else 'ncd'
    bar = R <= -Fr(5, 1000) and lo >= 7
    return lab, bar, R, lo


def ett_box(pairs, idx):
    # exact extremes: R is monotone in each a (up) and b (down); per-pair sign extreme at the same corner
    lo_c = [(a - H, b + H) for a, b in pairs]
    hi_c = [(a + H, b - H) for a, b in pairs]
    return {ett_label(lo_c)[idx], ett_label(hi_c)[idx], ett_label(pairs)[idx]}


def energy(pairs):
    lo = sum((a - H) / (b + H) for a, b in pairs) / len(pairs)
    hi = sum((a + H) / (b - H) for a, b in pairs) / len(pairs)
    mid = sum(a / b for a, b in pairs) / len(pairs)
    st = 'ok' if hi <= Fr(3, 2) else 'over' if lo > Fr(3, 2) else 'withheld'
    return st, mid


for var, nm in (('rd_pop_lif_memd_mtqm', 'MQ-m'), ('rd_pop_lif_memd_mtqs', 'MQ-s')):
    res = {}
    for pe in ('0', '1'):
        p = mit_read(var, pe)
        lab, bar, m, d = mit_label(p)
        lw = len(box(p, mit_label, 0)) > 1; bw = len(box(p, mit_label, 1)) > 1
        ep = [(fr(M[(var, s, pe)]['total_fft_uJ']), fr(M[('rd_pop_lif_memd', s, pe)]['total_fft_uJ'])) for s in SEEDS]
        est, emid = energy(ep)
        res['mit pe' + pe] = (lab, lw, bar, bw, est)
        print('%s MIT pe%s: label %s%s bar %s%s mean %+.4f d %s energy %.4f %s' % (
            nm, pe, lab, ' (withheld)' if lw else '', bar, ' (withheld)' if bw else '', float(m),
            ' / '.join('%+.4f' % float(x) for x in d), float(emid), est))
    pairs = []; ep = []
    for ds, pl in CELLS:
        for s in SEEDS:
            pairs.append((fr(E[(var, ds, pl, s)]['val_loss_best']), fr(F21[(ds, pl, s)]['val_loss_best'])))
            ep.append((fr(E[(var, ds, pl, s)]['total_fft_uJ']), fr(F21[(ds, pl, s)]['total_fft_uJ'])))
    lab, bar, R, lo = ett_label(pairs)
    lw = len(ett_box(pairs, 0)) > 1; bw = len(ett_box(pairs, 1)) > 1
    est, emid = energy(ep)
    res['ett'] = (lab, lw, bar, bw, est)
    print('%s ETT: label %s%s bar %s%s R %+.4f %% lower %d / 12 energy %.4f %s' % (
        nm, lab, ' (withheld)' if lw else '', bar, ' (withheld)' if bw else '', 100 * float(R), lo, float(emid), est))
    # screen (pre-registration section 5): per setting the screen bar first (met / not / withheld), then the order
    def sbar(v):
        lab, lw, bar, bw, est = v
        if est == 'over' or (not bar and not bw):
            return 'not'                                               # a sure energy excess makes an uncertain bar 'not' (Codex AR P3-1)
        if bar and not bw and est == 'ok':
            return 'met'
        return 'withheld'
    labs = list(res.values())
    st = {k: sbar(v) for k, v in res.items()}
    if any(v[1] for v in labs):
        sc = 'withheld'
    elif any(v[0] == 'worse' for v in labs):
        sc = 'stop'
    elif any(x == 'met' for x in st.values()):
        sc = 'pass (' + ', '.join(k for k, x in st.items() if x == 'met') + ')'
    elif any(x == 'withheld' for x in st.values()):
        sc = 'withheld'
    else:
        sc = 'stop'
    print('%s screen: %s; screen bars %s' % (nm, sc, st))
