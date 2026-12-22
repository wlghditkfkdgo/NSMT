"""MODI 2026-12-23 (qa25 = X0; extended after the Codex plan audit BC): tests of qint_eval_ett on hand-made tensors / rows and on a
randomly initialised model (CPU; no stored weight is loaded): head split; chunked score / decomposition sums against qint_eval's
unchunked functions (2 x 3 and 8 x 8 heads, several chunks, an incomplete last chunk); the forecast metrics (hand example, ties, zero
change); the flat-head attribution; the token set S of the ETT intervention; the reading rules; the row checks on a mathematically
consistent fake row, every derived relation and its counterexamples (Codex BC P1-2); the manifest (Codex BC P1-3); the real load() on
JSONL shards and its failure cases (Codex BC P2-5); the CLI modes (Codex BC P1-1); and a random-init ETTm1-architecture model (8 heads
x 8 channels, 70 windows = batches of 64 and 6): token check, injection alignment in the first and the incomplete last batch, no-op
injections caught by the call counters, and core() end to end for F and M (Codex BC P2-2 / P2-4); the non-finite guards (P2-4); the
uncommitted-code check on a throw-away git repository (P1-6); the verify path with stand-ins for the registration tag (rebase on the
random model, load(verify=True), summarize() into a temp folder). Expected values are written by hand where a hand value exists.
usage: python -I -B test_qint_eval_ett.py"""
import copy
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from types import SimpleNamespace as NS

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qint_eval_ett as E  # noqa: E402
import causal_eval as CE  # noqa: E402

NPASS = 0


def ok(cond, msg):
    global NPASS
    if not cond:
        raise AssertionError(msg)
    NPASS += 1


def stops(f, why):
    try:
        f()
    except RuntimeError as e:
        ok(str(e).startswith('STOP'), f'{why}: {e}')
        return
    except SystemExit as e:                                             # argparse rejections
        ok(e.code != 0, f'{why}: exit {e.code}')
        return
    ok(False, f'{why}: did not stop')


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * (1 + abs(b))


# 1. head split: head-major channels (SSA_rel_scl reshapes [.., C] -> [.., H, C / H])
t = torch.arange(8.).reshape(1, 1, 8)
h = E.heads(t, 2)
ok(h.shape == (1, 1, 2, 4) and h[0, 0, 0].tolist() == [0., 1., 2., 3.] and h[0, 0, 1].tolist() == [4., 5., 6., 7.], f'heads {h}')

# 2. chunked score sums = qint_eval.score_block (counts exact, float sums within rounding); chunked decomposition = qint_eval.decomp;
#    2 heads x 3 and 8 heads x 8 (ETTm1), several chunks with an incomplete last one
g = torch.Generator().manual_seed(3)
for n, H, dh, chunk in ((7, 2, 3, 2), (37, 8, 8, 16)):
    N, T = 24, 4
    q = torch.randn(n, H, dh, generator=g, dtype=torch.float64)
    qc = q + 0.3 * torch.randn(n, H, dh, generator=g, dtype=torch.float64)
    K = (torch.rand(T, n, H, N, dh, generator=g) < 0.4).double()
    V = (torch.rand(T, n, H, N, dh, generator=g) < 0.4).double()
    Bt = torch.zeros(H, N, dtype=torch.float64)
    full = E.QI.score_block(q, qc, K, V, Bt, 0.5)
    ch = E.score_block_chunked(q, qc, K, V, Bt, 0.5, chunk=chunk)
    ok(set(full) == set(ch), 'chunked keys')
    for k in full:
        if isinstance(full[k], int):
            ok(full[k] == ch[k] and isinstance(ch[k], int), f'H {H}: chunked count {k}: {full[k]} vs {ch[k]}')
        else:
            ok(close(full[k], ch[k], 1e-12), f'H {H}: chunked sum {k}: {full[k]} vs {ch[k]}')
    ok(full['rows'] == T * n * H and full['pairs'] <= 276 * full['rows'], f'rows / pairs {full["rows"]} {full["pairs"]}')
    a1, b1 = E.QI.decomp(q, qc, K, V, Bt, 0.5)
    a2, b2 = E.decomp_chunked(q, qc, K, V, Bt, 0.5, chunk=chunk + 1)
    ok(torch.allclose(a1, a2, atol=1e-13, rtol=0) and torch.allclose(b1, b2, atol=1e-13, rtol=0), f'H {H}: chunked decomposition')
    Z = torch.einsum('tbhn,tbhnd->tbhd', E.QI.scores(q, K, Bt, 0.5), V)
    Z2 = torch.einsum('tbhn,tbhnd->tbhd', E.QI.scores(qc, K, Bt, 0.5), V)
    ok(torch.allclose(Z2 - Z, a2 + b2, atol=1e-12, rtol=0), f"H {H}: Z' - Z = relative part + common part")
    # zrebuild: all 24 query positions of [b, N, C] queries against [T, b, H, N, dh] spikes (head-major channels)
    Qr = torch.randn(n, N, H * dh, generator=g, dtype=torch.float64)
    Zr = E.zrebuild(Qr, K, V, H, 0.5, 0)
    want = torch.einsum('bihd,tbhjd->tbhij', E.heads(Qr, H), K) * 0.5
    want = torch.einsum('tbhij,tbhjd->tbihd', want, V).reshape(T, n, N, H * dh)
    ok(Zr.shape == (T, n, N, H * dh) and torch.allclose(Zr, want, atol=1e-12, rtol=0), f'H {H}: zrebuild')
    ok(torch.allclose(E.zrebuild(Qr, K, V, H, 0.5, 20), want[:, :, 20:], atol=1e-12, rtol=0), f'H {H}: zrebuild from t0 = 20')

# 3. forecast metrics, hand example: 2 windows, H = 2, C = 1
z0 = torch.tensor([[[1.], [2.]], [[3.], [1.]]], dtype=torch.float64)
zc = torch.tensor([[[1.], [2.]], [[-1.], [1.]]], dtype=torch.float64)
Y = torch.tensor([[[1.], [1.]], [[0.], [0.]]], dtype=torch.float32)
xl = torch.tensor([[1.5], [2.]], dtype=torch.float32)
mu = torch.tensor([[0.], [2.]], dtype=torch.float32)
P, dse = E.pm(z0, zc, Y, xl, mu)
ok(set(P) == E.PKEYS, f'pm keys {sorted(P)}')
ok(close(P['rel_norm'], (0. + 4. / math.sqrt(2.)) / 2.) and close(P['rel_data'], (0. + 4. / math.sqrt(10.)) / 2.), f'relative L2 {P}')
ok(P['dz_hq'] == [2.0, 0.0, 0.0, 0.0], f'horizon quarters {P["dz_hq"]}')
ok(close(P['dz'], 2.0) and close(P['dz_rel'], 2.0 / math.sqrt(1.25)), f'dz / dz_rel {P["dz"]} {P["dz_rel"]}')   # spread = sqrt(1.25)
ok(close(P['dmse'], -2.0) and close(P['dmse_pct'], 100. * (0.75 / 2.75 - 1.)), f'mse change {P["dmse"]} {P["dmse_pct"]}')
ok(close(P['dmae'], -0.5) and close(P['dmae_pct'], -40.), f'mae change {P["dmae"]} {P["dmae_pct"]}')
ok(close(P['dz_row'], (0. + 4. / math.sqrt(2.)) / 2.) and P['n_row'] == 2 and P['n_rows'] == 2, f'per-row change {P["dz_row"]} {P["n_row"]}')
ok(P['n_pts'] == 4 and P['n_dirflip'] == 1 and P['n_dirflip_robust'] == 1 and P['n_win_dirflip_robust'] == 1 and P['n'] == 2, f'direction flips {P}')
ok(torch.allclose(dse, torch.tensor([0., -4.], dtype=torch.float64)), f'per-window squared-error change {dse}')
# the hand example satisfies the judge's relations: dz_rel = dz / spread, dmse_pct = 100 dmse / mse (mse (0 + 1 + 9 + 1) / 4 = 2.75),
# dmae_pct = 100 dmae / mae (mae (0 + 1 + 3 + 1) / 4 = 1.25)
E.check_rel(P, dict(spread=math.sqrt(1.25), mse=2.75, mae=1.25), 'hand example')
ok(True, 'hand example passes the derived relations')

# 4. direction flips: a gap within 1e-6 (1 + |x|) is a tie (not counted); a gap between 1e-6 and 1e-3 (1 + |x|) counts, not robust
z0 = torch.tensor([[[1e-7], [5e-4], [1.]], [[2.], [3.], [4.]]], dtype=torch.float64)    # x_last = 0: tolerances 1e-6 / 1e-3
zc = torch.tensor([[[-1.], [-1.], [-1.]], [[2.], [3.], [4.]]], dtype=torch.float64)
P, _ = E.pm(z0, zc, torch.zeros(2, 3, 1), torch.zeros(2, 1), torch.zeros(2, 1))
ok(P['n_dirflip'] == 2 and P['n_dirflip_robust'] == 1 and P['n_win_dirflip_robust'] == 1, f'tie / robust flips {P}')
z0 = torch.tensor([[[1.], [1.], [1.]], [[1.], [2.], [3.]]], dtype=torch.float64)
zc = torch.tensor([[[2.], [2.], [2.]], [[1.], [2.], [3.]]], dtype=torch.float64)
P, _ = E.pm(z0, zc, torch.zeros(2, 3, 1), torch.zeros(2, 1), torch.zeros(2, 1))
ok(P['n_row'] == 1 and P['dz_row'] == 0. and P['n_rows'] == 2, f'flat row excluded {P}')

# 5. zero change: every change field exactly 0 (the M gate relies on it)
z0 = torch.randn(3, 4, 2, generator=g, dtype=torch.float64)
P, dse = E.pm(z0, z0.clone(), torch.randn(3, 4, 2, generator=g), torch.randn(3, 2, generator=g), torch.randn(3, 2, generator=g))
ok(all(P[k] == 0 for k in E.ZERO_P) and P['dz_hq'] == [0.0] * 4 and bool((dse == 0).all()), f'zero change {P}')

# 5b. non-finite values (Codex BC P2-4): max(acc, nan) would keep acc; fmax / fin stop instead; the JSON writer refuses NaN
ok(max(0.1, float('nan')) == 0.1, 'the failure fmax guards against: Python max(0.1, nan) == 0.1')
ok(E.fmax(0.1, 0.2, 'x') == 0.2 and E.fmax(0.3, 0.2, 'x') == 0.3, 'fmax on finite values')
stops(lambda: E.fmax(0.1, float('nan'), 'x'), 'fmax: NaN gate error')
stops(lambda: E.fmax(0.1, float('inf'), 'x'), 'fmax: Inf gate error')
tf_ = torch.tensor([1.0, 2.0])
ok(E.fin(tf_, 'x') is tf_, 'fin passes a finite tensor through')
stops(lambda: E.fin(torch.tensor([1.0, float('nan')]), 'x'), 'fin: NaN element')
stops(lambda: E.fin(torch.tensor([float('-inf'), 0.0]), 'x'), 'fin: -Inf element')
try:
    json.dumps({'a': float('nan')}, allow_nan=False)
    ok(False, 'json allow_nan=False should refuse NaN')
except ValueError:
    ok(True, 'JSON output refuses NaN (allow_nan=False, as in write_json and the shard writer)')

# 6. flat-head attribution: the summed per-position contributions equal the head-output change times the window std
W = torch.randn(3, 24 * 2, generator=g, dtype=torch.float64).float()
f0 = torch.randn(4, 24 * 2, generator=g).float()                        # 2 windows x C = 2 rows
f1 = f0.clone()
f1[:, 22 * 2:] += torch.randn(4, 4, generator=g).float()
sd = torch.tensor([[1., 2.], [0.5, 3.]], dtype=torch.float64)
norms, dy = E.head_attr(W, f0, f1, [22, 23], sd, 3, 2)
want = ((f1.double() - f0.double()) @ W.double().T) * sd.reshape(-1)[:, None]
want = want.reshape(2, 2, 3).permute(0, 2, 1)
ok(torch.allclose(dy, want, atol=1e-10, rtol=0) and len(norms) == 2, f'head attribution sum {dy} vs {want}')
c22 = ((f1.double() - f0.double())[:, 44:46] @ W.double()[:, 44:46].T) * sd.reshape(-1)[:, None]
ok(close(norms[0], float(c22.reshape(2, 2, 3).flatten(1).norm(dim=1).mean())), f'per-position norm {norms[0]}')
f2 = f1.clone()
f2[:, 0] += 1.
stops(lambda: E.head_attr(W, f0, f2, [22, 23], sd, 3, 2), 'head input changed at a non-later position')
E.head_same_before(f1, f0, 21, 'same before 22')
ok(True, 'head input unchanged at positions <= 21')
stops(lambda: E.head_same_before(f1, f0, 22, 'changed at 22'), 'head input changed at a position <= r')


# 7. the ETT intervention changes exactly tokens {k - 1, k} on every row (stub tokeniser = the model's patch 8 / step 4 / end pad 4)
class Stub:
    pad = torch.nn.ReplicationPad1d((0, 4))

    def _tokens_mc(self, z):
        tok = self.pad(z).unfold(-1, 8, 4)                              # [B', 1, 24, 8]
        return None, tok[:, 0].transpose(0, 1).unsqueeze(2).contiguous()


X = torch.randn(5, 96, 7, generator=g) * 3 + 1
for k in E.SRC:
    D = CE.intervene('ett', X, k, 'bump', 0.3, 1.0, None)
    ta, tb = CE.tokens('ett', Stub(), X), CE.tokens('ett', Stub(), X, D)
    chg = (ta != tb).flatten(2).any(-1)                                 # [24, rows]
    ok(ta.shape == (24, 35, 1, 8), f'stub tokens {tuple(ta.shape)}')
    ok(sorted({int(t) for t in torch.nonzero(chg.any(1)).flatten()}) == [k - 1, k] and bool(chg[[k - 1, k]].all()),
       f'k {k}: changed tokens {torch.nonzero(chg.any(1)).flatten().tolist()}')
ok(E.SRC == (4, 8, 12, 16, 20) and max(E.SRC) + 1 < E.NTOK, f'sources {E.SRC}')
ok(E.sign_array(4).tolist() == torch.as_tensor(CE.intervene('ett', torch.zeros(4, 96, 7), 4, 'bump', 1.0, 1.0, None)[:, 17, :]
                                                / float(CE.window(4)[1])).round().tolist(), 'sign array = the intervention signs')

# 8. test-window counts and the sample (Dataset_ETT borders: 4 test months, 2880 hourly / 11520 15-min steps, + seq_len overlap)
ok([E.ntest_all(('F', ds, pl, 42)) for ds, pl in E.CELLS] == [2785, 2161, 11425, 10801], 'test windows')
ti = E.sample_idx(2161)
ok(len(ti) == 1024 and int(ti[0]) == 0 and int(ti[-1]) == 2160 and bool((ti[1:] > ti[:-1]).all()), 'sample: 1024 increasing, both ends')
ts = E.sample_idx(2161, smoke=True)
ok(len(ts) == 32 and ts.tolist() == ti[::32][:32].tolist(), 'smoke sample = every 32nd of the sample')
ok(E.ident_of(('F', 'ETTh1', 96, 42), 1024)['ti_sha256'] != E.ident_of(('F', 'ETTh1', 720, 42), 1024)['ti_sha256'], 'ident depends on the cell')
ok(E.draw_seeds(('F', 'ETTh1', 96, 42), 'bump0.3', 4) != E.draw_seeds(('F', 'ETTh1', 96, 7), 'bump0.3', 4), 'draws depend on the seed')
ok(E.draw_seeds(('F', 'ETTh1', 96, 42), 'bump0.3', 4) != E.draw_seeds(('F', 'ETTh1', 96, 42), 'bump1', 4), 'draws depend on the amplitude')
stops(lambda: E.ident_of(('F', 'ETTh1', 96, 42), 31), 'ident: unexpected sample size')

# 9. reading rules
ok(E.label_all(6, 6) == 'shown' and E.label_all(0, 6) == 'not shown' and E.label_all(5, 6) == 'mixed' and E.label_all(12, 12) == 'shown', 'labels')
ok(E.need_dir(6) == 5 and E.need_dir(12) == 10 and E.need_dir(3) == 3, 'directional majorities')
L = lambda xs, m=False: E.dir_label(xs, 'POS', 'NEG', need_mean=m)['label']  # noqa: E731
ok(L([1, 1, 1, 1, 1, -1]) == 'POS' and L([-1, -1, -1, -1, -1, 2]) == 'NEG', '5 / 6 directional')
ok(L([1, 1, 1, 1, -1, -1]) == 'mixed' and L([1, 1, 1, 1, 0, -1]) == 'mixed', '4 / 6 or a zero: mixed (zero on neither side)')
ok(L([0] * 6) == 'all zero' and L([0] * 6, True) == 'all zero', 'all zero (with and without the mean condition)')
ok(L([1, 1, 1, 1, 1, -10], True) == 'mixed' and L([1, 1, 1, 1, 1, -1], True) == 'POS', 'mean condition (Q5aux): mixed otherwise')
ok(L([1] * 10 + [-1, -1]) == 'POS' and L([1] * 9 + [-1] * 3) == 'mixed', '10 / 12')
ok(L([1, 1, 1]) == 'POS' and L([1, 1, -1]) == 'mixed', '3 / 3 per cell')
ok(E.QI.near(0.009, 0.01) and E.QI.near(0.011, 0.01) and not E.QI.near(0.0089, 0.01) and not E.QI.near(0.0111, 0.01), 'near threshold ends')
ok(E.LAB['Q3p_pos'] == 'nc MSE higher than the mean of the three matched-angle random rotations' and 'raises' not in json.dumps(E.LAB)
   and 'generic' not in json.dumps(E.LAB), 'Q3p labels describe the measured comparison only')

# 10. manifest: pinned file, the 24 keys, the concatenated weight / config hash = Codex BC's value (formatted here independently)
man = E.manifest()
ok(list(man) == E.KEYS, 'manifest keys in KEYS order')
lines = ''.join('%s %s %d %d %s %s\n' % (k[0], k[1], k[2], k[3], man[k]['weight_sha256'], man[k]['config_sha256']) for k in E.KEYS)
ok(hashlib.sha256(lines.encode()).hexdigest() == '7b838b47bef904b8c589f8897ce2931f1ef01a6850aa5e6cd27889ee0cea9c05', 'concat hash = Codex BC')
ok(all(man[k]['data_sha256'] == {'ETTh1': 'f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066',
                                 'ETTm1': '6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e'}[k[1]] for k in E.KEYS), 'data hashes')
ok(all('wt-nsmt-ordctl' in man[k]['dir'] for k in E.KEYS if k[0] == 'M') and all('wt-nsmt-ordctl' not in man[k]['dir'] for k in E.KEYS if k[0] == 'F'),
   'M runs live in the ordctl worktree, F in the main checkout')
TMP = tempfile.mkdtemp()
raw = json.load(open(E.MANIFEST))
bad = copy.deepcopy(raw)
bad['keys'][3]['weight_sha256'] = '0' * 64
bp = os.path.join(TMP, 'bad_manifest.json')
json.dump(bad, open(bp, 'w'))
stops(lambda: E.manifest(bp, pin=E.QI.file_sha(bp)), 'manifest with a changed weight hash (concat mismatch)')
E._MAN.pop(E.MANIFEST, None)
stops(lambda: E.manifest(E.MANIFEST, pin='0' * 64), 'manifest pin mismatch')
E._MAN.clear()
E.manifest()
kq = ('F', 'ETTh1', 96, 42)
_, line, d = E.result_row(kq)
E.check_files(kq, line, d)
ok(True, 'check_files: stored files = manifest')
stops(lambda: E.check_files(kq, line + ' ', d), 'check_files: RESULT line differs')
stops(lambda: E.check_files(('F', 'ETTh1', 96, 7), line, d), 'check_files: files of another key')
stops(lambda: E.check_files(kq, line, d, NS(root_path='/nonexistent', data_path='ETTh1.csv')), 'check_files: data file differs')


# 11. a mathematically consistent fake row (base spread 1.25, MSE 0.4, MAE 0.5): passes; every derived relation has a counterexample
SB = dict(cen_sum=0.5, cang_sum=1.0, rev=1, rev_robust=1, newtie=0, top1_ch=1, zang_sum=1.0, zrel_sum=0.5)
# hand values: dz 0.025 -> dz_rel 0.025 / 1.25 = 0.02; dmse 4e-5 -> 100 x 4e-5 / 0.4 = 0.01 %; dmae -5e-5 -> 100 x -5e-5 / 0.5 = -0.01 %
PB_NC = dict(dz=0.025, dz_rel=0.02, dmse_pct=0.01, dmae_pct=-0.01, dmse=4e-5, dmae=-5e-5, dz_row=0.03, n_dirflip=3, n_dirflip_robust=2,
             n_win_dirflip_robust=1, rel_norm=0.02, rel_data=0.01, dz_hq=[0.01, 0.02, 0.02, 0.03])
# rand: dmse 1e-5 -> 0.0025 %; dmae -2.5e-5 -> -0.005 %; pair = 4e-5 - 1e-5 = 3e-5
PB_RAND = dict(PB_NC, dmse_pct=0.0025, dmse=1e-5, dmae_pct=-0.005, dmae=-2.5e-5)
BASE = dict(q_norm=[1.0] * 24, spread=1.25, mse=0.4, mae=0.5)


def pblock(src, n, pl, nr):
    return dict(src, n=n, n_row=nr, n_rows=nr, n_pts=n * pl * E.NCH, dz_hq=list(src['dz_hq']))


def fake_row(key, n=32, zero=False, nc=PB_NC, rnd=PB_RAND, pair=3e-5):
    mdl, ds, pl, seed = key
    dim, H = E.ARCH[ds]['dim'], E.ARCH[ds]['heads']
    nr = n * E.NCH
    rows_s, nq = E.TH * nr * H, nr * H
    sb = dict(SB, rows=rows_s, cen_n=rows_s, cang_n=rows_s, pairs=276 * rows_s, top1_n=rows_s, zang_n=rows_s, zrel_n=rows_s)
    qb = dict(n=nq, ang_sum=1.0, ang_n=nq, nrel_sum=0.0, nrel_max=0.0, zero=0)
    if zero:
        sb.update({x: 0 if isinstance(sb[x], int) else 0.0 for x in E.ZERO_S})
        qb.update(ang_sum=0.0, nrel_sum=0.0, nrel_max=0.0)
        z = {x: 0 if isinstance(PB_NC[x], int) else 0.0 for x in PB_NC}
        z['dz_hq'] = [0.0] * 4
        pnc = prnd = z
        pair = 0.0
    else:
        pnc, prnd = nc, rnd
    fam = {}
    for fk in ('bump0.3', 'bump1'):
        rows = {}
        for k in E.SRC:
            pos = {str(t): dict(lag=t - k, q={c: dict(qb) for c in E.QCOND}, s={c: dict(sb) for c in E.QCOND}) for t in range(k + 1, 24)}
            for t in pos:                                                # 'other' is never zero
                pos[t]['q']['other'] = dict(qb, ang_sum=1.0)
                pos[t]['s']['other'] = dict(sb, **SB)
            P = {c: pblock(pnc if c in ('raw', 'nc') else prnd, n, pl, nr) for c in E.PCOND}
            rows[str(k)] = dict(S=[k - 1, k], r=k, tok_change=0.2, draws=E.draw_seeds(key, fk, k), pos=pos, P=P,
                                pair=dict(mean=pair, se=0.0 if zero else 1e-6), head_lag=[0.0 if zero else 0.01] * (23 - k))
        fam[fk] = rows
    _, _, d = E.result_row(key)
    b = dict(BASE, mse_all=float(d['mse']) + 1e-7, mae_all=float(d['mae']) - 2e-7)
    g_ = {k: 0.0 for k in E.GKEYS}
    g_.update(n_test_all=E.ntest_all(key), z_max=10.0, y_max=3.0, base_mse_dev=abs(b['mse_all'] - float(d['mse'])),
              base_mae_dev=abs(b['mae_all'] - float(d['mae'])))
    e = E.manifest()[key]
    return dict(key=list(key), suite=E.SUITE[(mdl, pl)], cond=E.COND[mdl], ckpt_sha=E.TRAIN_SHA[(mdl, pl)], result_sha256=e['result_sha256'],
                model_sha256=e['weight_sha256'], config_sha256=e['config_sha256'], eval_sha='abc123def', backend=E.BACKEND, n=n, n_rows=nr,
                arch=dict(dim=dim, heads=H, dh=dim // H, gamma=dim ** -0.5, ntok=24), ident=E.ident_of(key, n), gates=g_, base=b, fam=fam,
                pair={fk: dict(mean=pair, se=0.0 if zero else 1e-6) for fk in ('bump0.3', 'bump1')}, time_s=1.0)


kF, kM, kF2 = ('F', 'ETTm1', 720, 7), ('M', 'ETTh1', 96, 42), ('F', 'ETTm1', 720, 42)
rF, rM = fake_row(kF), fake_row(kM, zero=True)
E.check_row(rF, kF, 32, None)
E.check_row(rM, kM, 32, None)
ok(True, 'consistent fake rows pass')
ok(E.m_zero(rM) and not E.m_zero(rF), 'M zero detector')
E.check_row(rF, kF, 32, 'abc123def')
ok(True, 'registered sha accepted')


def mut(r, f):
    r2 = copy.deepcopy(r)
    f(r2)
    return r2


S0 = lambda r: r['fam']['bump0.3']['4']  # noqa: E731
rF2 = fake_row(kF2)
cases = [
    # the counterexamples of Codex BC P1-2
    ('dz_rel 0.02 with dz 0.1 / spread 1.25', lambda r: S0(r)['P']['nc'].update(dz=0.1)),
    ('dz_rel raised alone (Q2 flip)', lambda r: S0(r)['P']['nc'].update(dz_rel=0.2)),
    ('dmse_pct 0.01 with dmse 1e-5 / mse 0.4', lambda r: S0(r)['P']['nc'].update(dmse=1e-5)),
    ('dmse_pct sign flipped alone (Q3 flip)', lambda r: S0(r)['P']['nc'].update(dmse_pct=-0.01)),
    ('dmae_pct inconsistent', lambda r: S0(r)['P']['raw'].update(dmae_pct=-0.02)),
    ('pair mean 3e-5 although nc and rand dmse are equal', lambda r: [S0(r)['P'][c].update(dmse=4e-5, dmse_pct=0.01) for c in E.RANDS]),
    ('pair sign flipped alone (Q3p flip)', lambda r: S0(r)['pair'].update(mean=-3e-5)),
    ('family pair mean != source mean', lambda r: r['pair']['bump0.3'].update(mean=4e-5)),
    ('fam copied from another seed', lambda r: r.update(fam=copy.deepcopy(rF2['fam']))),
    ('draw seeds of another key', lambda r: S0(r).update(draws=E.draw_seeds(kF2, 'bump0.3', 4))),
    ('sample identification of another cell', lambda r: r.update(ident=E.ident_of(('F', 'ETTm1', 96, 7), 32))),
    ('pairs differ between conditions', lambda r: S0(r)['pos']['5']['s']['rand1'].update(pairs=276 * S0(r)['pos']['5']['s']['rand1']['rows'] - 1)),
    ('top1_n differs between conditions', lambda r: S0(r)['pos']['9']['s']['other'].update(top1_n=1, top1_ch=0)),
    ('dz = 0 with flips', lambda r: S0(r)['P']['nc_com'].update(dz=0.0, dz_rel=0.0)),
    ('robust flips in more windows than flips', lambda r: S0(r)['P']['nc'].update(n_win_dirflip_robust=3)),
    ('robust flips without a window', lambda r: S0(r)['P']['nc'].update(n_win_dirflip_robust=0)),
    ('gamma NaN', lambda r: r['arch'].update(gamma=float('nan'))),
    ('weight hash != manifest', lambda r: r.update(model_sha256='b' * 64)),
    ('RESULT hash != manifest', lambda r: r.update(result_sha256='a' * 64)),
    ('whole-test MSE inconsistent with the gate', lambda r: r['base'].update(mse_all=r['base']['mse_all'] + 1e-8)),
    ('base key missing', lambda r: r['base'].pop('mae_all')),
    ('ident missing', lambda r: r.pop('ident')),
    ('given-query Z error', lambda r: r['gates'].update(zgive_maxabs=1.0)),
    # earlier structural cases
    ('gate key missing', lambda r: r['gates'].pop('head_attr_maxabs')),
    ('base MSE deviation 3e-6', lambda r: r['gates'].update(base_mse_dev=3e-6)),
    ('head attribution error', lambda r: r['gates'].update(head_attr_maxabs=1e-3)),
    ('rand angle error', lambda r: r['gates'].update(rand_ang_err_max_deg=2e-4)),
    ('n_test_all', lambda r: r['gates'].update(n_test_all=10800)),
    ('n_rows', lambda r: r.update(n_rows=31 * 7)),
    ('eval sha unknown', lambda r: r.update(eval_sha='unknown')),
    ('wrong suite', lambda r: r.update(suite='flif-v1-ett-ordctl')),
    ('wrong training sha', lambda r: r.update(ckpt_sha='8b386324b')),
    ('arch gamma', lambda r: r['arch'].update(gamma=0.1)),
    ('arch heads', lambda r: r['arch'].update(heads=2)),
    ('source missing', lambda r: r['fam']['bump0.3'].pop('20')),
    ('family missing', lambda r: r['fam'].pop('bump1')),
    ('head_lag length', lambda r: S0(r)['head_lag'].pop()),
    ('negative head_lag', lambda r: S0(r)['head_lag'].__setitem__(0, -1.0)),
    ('later position missing', lambda r: S0(r)['pos'].pop('23')),
    ('wrong lag', lambda r: r['fam']['bump0.3']['8']['pos']['9'].update(lag=2)),
    ('robust flips > flips', lambda r: S0(r)['P']['nc'].update(n_dirflip_robust=4)),
    ('flips > points', lambda r: S0(r)['P']['nc'].update(n_dirflip=10 ** 9)),
    ('n_pts', lambda r: S0(r)['P']['raw'].update(n_pts=5)),
    ('forecast key missing', lambda r: S0(r)['P']['rand1'].pop('dz_row')),
    ('horizon quarters length', lambda r: S0(r)['P']['nc']['dz_hq'].pop()),
    ('negative rel_norm', lambda r: S0(r)['P']['nc'].update(rel_norm=-0.1)),
    ('condition missing', lambda r: S0(r)['P'].pop('nc_com')),
    ('rev + newtie > pairs', lambda r: S0(r)['pos']['5']['s']['nc'].update(rev=10 ** 12, rev_robust=0)),
    ('top1 change > top1 rows', lambda r: S0(r)['pos']['5']['s']['nc'].update(top1_ch=10 ** 9)),
    ('nc size error', lambda r: S0(r)['pos']['5']['q']['nc'].update(nrel_max=1e-3)),
    ('zero-norm query', lambda r: S0(r)['pos']['5']['q']['nc'].update(zero=1)),
    ('float where an int is required', lambda r: S0(r)['P']['nc'].update(n_dirflip=3.0)),
    ('NaN value', lambda r: S0(r)['P']['nc'].update(rel_data=float('nan'))),
    ('Inf value', lambda r: S0(r)['pos']['5']['s']['nc'].update(cen_sum=float('inf'))),
    ('extra row key', lambda r: r.update(extra=1)),
    ('base q_norm length', lambda r: r['base']['q_norm'].pop()),
]
for why, f in cases:
    stops(lambda f=f: E.check_row(mut(rF, f), kF, 32, None), why)
stops(lambda: E.check_row(rF, kF, 32, 'fff000111'), 'eval sha != registered')
stops(lambda: E.check_row(rF, kF, 1024, None), 'n differs from the expected')
stops(lambda: E.check_row(mut(rM, lambda r: r['fam']['bump1']['20']['head_lag'].__setitem__(0, 1e-9)), kM, 32, None), 'M nonzero head attribution')
stops(lambda: E.check_row(mut(rM, lambda r: r['fam']['bump0.3']['12']['pos']['20']['s']['rand2'].update(rev=1)), kM, 32, None), 'M nonzero reversal')
stops(lambda: E.check_row(mut(rM, lambda r: r['fam']['bump1']['8']['P']['raw']['dz_hq'].__setitem__(3, 1e-9)), kM, 32, None), 'M nonzero horizon quarter')
E.check_row(mut(rM, lambda r: r['fam']['bump0.3']['12']['pos']['20']['s']['other'].update(rev=5)), kM, 32, None)
ok(True, "M: 'other' may change")
stops(lambda: E.kv_line('RESULT a=1 a=2'), 'duplicate RESULT field')
stops(lambda: E.kv_line('RESULT a=1 b'), 'malformed RESULT field')


# 12. readings on 24 planted rows (n = 1024): ETTh1 every F passes Q1 / Q2; ETTm1 one seed fails Q2 (no robust flip) -> mixed; Q3 / Q3p signs
def planted(key, q2fail=False, sgn=1., pair=3e-5):
    if key[0] == 'M':
        return fake_row(key, n=1024, zero=True)
    nc = dict(PB_NC, dmse=sgn * 4e-5, dmse_pct=sgn * 0.01)
    rd_ = 4e-5 * sgn - pair                                              # rand dmse so that pair = nc - rand
    rnd = dict(PB_RAND, dmse=rd_, dmse_pct=100. * rd_ / 0.4)
    if q2fail:
        nc.update(n_dirflip=0, n_dirflip_robust=0, n_win_dirflip_robust=0)
    r = fake_row(key, n=1024, nc=nc, rnd=rnd, pair=pair)
    if q2fail:
        for rows in r['fam'].values():
            for rr in rows.values():
                rr['P']['nc_rel'].update(n_dirflip=0, n_dirflip_robust=0, n_win_dirflip_robust=0)
    for rows in r['fam'].values():
        for rr in rows.values():
            for p in rr['pos'].values():
                p['s']['nc'].update(rev=2, rev_robust=2, cen_sum=0.05 * p['s']['nc']['cen_n'])   # rand pooled: 1 per draw; centred 0.05
    return r


ROWS = []
for key in E.KEYS:
    mdl, ds, pl, seed = key
    ROWS.append(planted(key, q2fail=(ds == 'ETTm1' and pl == 720 and seed == 7), sgn=(-1. if (ds == 'ETTh1' and seed == 42) else 1.),
                        pair=(-3e-5 if ds == 'ETTm1' else 3e-5)))
for r in ROWS:
    E.check_row(r, tuple(r['key']), 1024, None)
ok(True, 'planted rows pass the row check')
rd = E.readings(ROWS)
ok(rd['ETTh1']['Q1']['label'] == 'shown' and rd['ETTm1']['Q1']['label'] == 'shown' and rd['both']['Q1']['label'] == 'shown', 'planted Q1')
ok(rd['ETTh1']['Q2']['label'] == 'shown' and rd['ETTm1']['Q2']['label'] == 'mixed' and rd['ETTm1']['Q2']['n_pass'] == 5, f'planted Q2 {rd["ETTm1"]["Q2"]}')
ok(rd['both']['each_dataset_shown'] == dict(Q1=True, Q2=False, Q2r=False), f'planted both {rd["both"]["each_dataset_shown"]}')
ok(rd['ETTh1']['Q3']['label'] == 'mixed' and rd['ETTh1']['Q3']['n_neg'] == 2 and rd['ETTm1']['Q3']['label'] == E.LAB['Q3_pos'],
   f'planted Q3 {rd["ETTh1"]["Q3"]} {rd["ETTm1"]["Q3"]}')
ok(rd['both']['Q3']['label'] == E.LAB['Q3_pos'] and rd['both']['Q3']['n_pos'] == 10, f'planted Q3 both {rd["both"]["Q3"]}')
ok(rd['ETTh1']['Q5aux']['label'] == E.LAB['Q5_pos'], f'planted Q5aux {rd["ETTh1"]["Q5aux"]}')
ok(rd['ETTh1']['Q3p']['label'] == E.LAB['Q3p_pos'] and rd['ETTm1']['Q3p']['label'] == E.LAB['Q3p_neg'] and rd['both']['Q3p']['label'] == 'mixed',
   f'planted Q3p {rd["both"]["Q3p"]}')
ok(rd['cells_report']['ETTm1 H720']['Q2']['label'] == 'mixed' and rd['cells_report']['ETTh1 H96']['Q2']['label'] == 'shown', 'planted cells')
ok(rd['M_gates'] == dict(n=12, later_all_zero=True), f'planted M gates {rd["M_gates"]}')
ok(len(rd['lags_report']['ETTh1']) == 19 and len(rd['lags_report']['ETTh1']['19']) == 6 and 'cen_n' in rd['lags_report']['ETTh1']['1'][0]['nc'],
   'lag table 1..19 with the effective denominators')
p0 = rd['per_ckpt'][0]
ok(p0['Q4_mse']['num'] == p0['P']['nc']['dmse'] and p0['Q4_mse']['den'] == p0['P']['raw']['dmse'] and p0['flips']['nc']['n_pts'] == 5 * 1024 * 96 * 7
   and p0['flips']['nc']['windows'] == 5 and p0['flips']['nc']['window_sources'] == 5 * 1024, f'Q4 MSE ratio and flip report {p0["flips"]}')
stops(lambda: E.readings(ROWS[1:]), 'a missing F row stops the reading')
stops(lambda: E.readings(ROWS[:-1]), 'a missing M row stops the reading')
stops(lambda: E.readings(ROWS[:12] + [mut(ROWS[12], lambda r: r['fam']['bump0.3']['4']['head_lag'].__setitem__(0, 1e-9))] + ROWS[13:]),
      'a nonzero M row stops the reading')


# 13. the real load() on JSONL shards (verify = False: no registration tag in the tests)
def write_shards(d, rows, n, fn=None):
    if os.path.isdir(d):
        shutil.rmtree(d)
    os.makedirs(d)
    by = {tuple(r['key']): r for r in rows}
    for i in range(n):
        with open(os.path.join(d, f'rows-shard{i}of{n}.jsonl'), 'w') as fh:
            for k in E.assigned(i, n):
                if k in by:
                    fh.write(json.dumps(by[k]) + '\n')
    if fn:
        fn(d)
    return d


LD = os.path.join(TMP, 'res')
got = E.load(write_shards(LD, ROWS, 4), verify=False)
ok([tuple(r['key']) for r in got] == E.KEYS, 'load: 4 shards')
got = E.load(write_shards(LD, ROWS, 1), verify=False)
ok(len(got) == 24, 'load: 1 shard')
open(os.path.join(LD, 'readings.json'), 'w').write('{}')
E.load(LD, verify=False)
ok(True, 'load: a previous readings.json is allowed')


def edit(fname, old, new, count=1):
    def f(d):
        p = os.path.join(d, fname)
        s = open(p).read()
        if old not in s:
            raise AssertionError(f'test setup: {old!r} not in {fname}')
        open(p, 'w').write(s.replace(old, new, count))
    return f


def appendline(fname, src):
    def f(d):
        ln = open(os.path.join(d, src)).readline()
        open(os.path.join(d, fname), 'a').write(ln)
    return f


lcases = [
    ('missing row', lambda: write_shards(LD, ROWS[:-1], 4)),
    ('duplicate row', lambda: write_shards(LD, ROWS, 4, appendline('rows-shard0of4.jsonl', 'rows-shard0of4.jsonl'))),
    ('seed 999 in place of a seed', lambda: write_shards(LD, ROWS, 4, edit('rows-shard0of4.jsonl', '"key": ["F", "ETTh1", 96, 42]', '"key": ["F", "ETTh1", 96, 999]'))),
    ('nested duplicate JSON key', lambda: write_shards(LD, ROWS, 4, edit('rows-shard1of4.jsonl', '"given": 0.0', '"given": 0.0, "given": 0.0'))),
    ('NaN literal', lambda: write_shards(LD, ROWS, 4, edit('rows-shard2of4.jsonl', '"z_max": 10.0', '"z_max": NaN'))),
    ('Infinity literal', lambda: write_shards(LD, ROWS, 4, edit('rows-shard3of4.jsonl', '"y_max": 3.0', '"y_max": Infinity'))),
    ('another evaluation sha in one row', lambda: write_shards(LD, [mut(ROWS[5], lambda r: r.update(eval_sha='fff000111'))] + ROWS[:5] + ROWS[6:], 4)),
    ('another weight hash', lambda: write_shards(LD, [mut(ROWS[7], lambda r: r.update(model_sha256='c' * 64))] + ROWS[:7] + ROWS[8:], 4)),
    ('mixed shard counts', lambda: write_shards(LD, ROWS, 2, lambda d: os.rename(os.path.join(d, 'rows-shard1of2.jsonl'), os.path.join(d, 'rows-shard1of3.jsonl')))),
    ('a shard missing', lambda: write_shards(LD, ROWS, 4, lambda d: os.remove(os.path.join(d, 'rows-shard3of4.jsonl')))),
    ('an unfinished .part file', lambda: write_shards(LD, ROWS, 4, lambda d: open(os.path.join(d, 'rows-shard0of4.jsonl.part'), 'w').close())),
    ('rows in the wrong shard', lambda: write_shards(LD, ROWS, 4, lambda d: (os.rename(os.path.join(d, 'rows-shard0of4.jsonl'), os.path.join(d, 'x')),
                                                                            os.rename(os.path.join(d, 'rows-shard1of4.jsonl'), os.path.join(d, 'rows-shard0of4.jsonl')),
                                                                            os.rename(os.path.join(d, 'x'), os.path.join(d, 'rows-shard1of4.jsonl'))))),
    ('five shards', lambda: write_shards(LD, ROWS, 5)),
    ('an M row with a later change', lambda: write_shards(LD, ROWS[:12] + [mut(ROWS[12], lambda r: r['fam']['bump1']['4']['head_lag'].__setitem__(0, 1e-9))] + ROWS[13:], 4)),
]
for why, mk in lcases:
    stops(lambda mk=mk: E.load(mk(), verify=False), f'load: {why}')


# 14. CLI: exactly one mode; --smoke_key implies the smoke (Codex BC P1-1)
ok(E.parse_args(['--smoke_key', 'F,ETTm1,720,42']) == ('smoke', (('F', 'ETTm1', 720, 42),)), '--smoke_key alone = smoke of that key')
ok(E.parse_args(['--smoke', '--smoke_key', 'M,ETTh1,96,7']) == ('smoke', (('M', 'ETTh1', 96, 7),)), '--smoke --smoke_key')
ok(E.parse_args(['--smoke']) == ('smoke', E.SMOKE_KEYS), '--smoke')
ok(E.parse_args(['--shard', '2', '--nshard', '4']) == ('run', (2, 4)) and E.parse_args(['--nshard', '1', '--shard', '0']) == ('run', (0, 1)), 'run')
ok(E.parse_args(['--pregate']) == ('pregate', None) and E.parse_args(['--preflight']) == ('preflight', None)
   and E.parse_args(['--summarize']) == ('summarize', None), 'single modes')
for bad, why in ((['--smoke_key', 'F,ETTm1,720'], 'short key'), (['--smoke_key', 'F,ETTm1,720,999'], 'unknown seed'),
                 (['--smoke_key', 'X,ETTm1,720,42'], 'unknown model'), (['--smoke_key', 'F,ETTm1,0720,42'], 'non-canonical horizon'),
                 (['--smoke_key', 'F,ETTh2,96,42'], 'dataset out of scope'), ([], 'no mode'), (['--smoke', '--preflight'], 'two modes'),
                 (['--smoke_key', 'F,ETTm1,720,42', '--shard', '0', '--nshard', '1'], 'smoke key and run'),
                 (['--summarize', '--shard', '0', '--nshard', '1'], 'summary and run'), (['--pregate', '--smoke'], 'pregate and smoke'),
                 (['--shard', '0'], 'shard without nshard'), (['--nshard', '2'], 'nshard without shard'), (['--shard', '2', '--nshard', '2'], 'shard >= nshard'),
                 (['--shard', '0', '--nshard', '5'], 'more than 4 shards'), (['--shard', '-1', '--nshard', '2'], 'negative shard'),
                 (['--shard', 'a', '--nshard', '2'], 'non-integer shard'), (['--bogus'], 'unknown option')):
    stops(lambda bad=bad: E.parse_args(bad), f'CLI rejects: {why}')
CALLS = []
saved = {f: getattr(E, f) for f in ('smoke', 'pregate', 'preflight', 'summarize', 'run')}
for f in saved:
    setattr(E, f, (lambda f: lambda *a, **k: CALLS.append((f, a)))(f))
E.main(['--smoke_key', 'F,ETTm1,720,42'])
E.main(['--shard', '1', '--nshard', '3'])
E.main(['--pregate'])
for f, v in saved.items():
    setattr(E, f, v)
ok(CALLS == [('smoke', ((('F', 'ETTm1', 720, 42),),)), ('run', (1, 3)), ('pregate', ())], f'main dispatch {CALLS}')


# 15. random-init ETTm1-architecture models (8 heads x 8 channels; the pinned config.pt hyperparameters, no weights), 70 windows =
#     batches 64 + 6 (an incomplete last batch), CPU. BatchNorm scaled (x 8, + 1) so that the hippocampus spikes fire.
def rand_model(key):
    from load_model import LOAD_MODEL
    from forecast_wrap import Forecaster
    e = E.manifest()[key]
    if E.QI.file_sha(e['config']) != e['config_sha256']:
        raise AssertionError('config differs from the manifest')
    a = NS(**dict(torch.load(e['config'], map_location='cpu'), device='cpu'))
    torch.manual_seed(0)
    body = LOAD_MODEL[a.model](a, True)
    m = Forecaster(body, a.embed_dim, a.pred_len, bias=a.bias, head_kind='flat', head_dim=getattr(a, 'fc_head_dim', 8), seq_len=a.seq_len,
                   head_dropout=float(a.head_dropout)).eval()
    m.train_mode = 'testing'
    for mod in m.modules():
        if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm):
            mod.weight.data.mul_(8.)
            mod.bias.data.add_(1.)
    E.check_body(key, body, key[0])
    return m, body, body.data_block[0].ssa


kS = ('F', 'ETTm1', 96, 42)
m, body, ssa = rand_model(kS)
gx = torch.Generator().manual_seed(11)
NW = 70
X = torch.randn(NW, 96, 7, generator=gx) * 2 + 1
Yr = torch.randn(NW, 96, 7, generator=gx)
H8 = E.ARCH['ETTm1']['heads']
with E.Hooks(ssa) as hk, E.NeoTok(body) as nt, E.HeadCap(m) as hc:
    z0, cap = E.forward(m, body, hk, nt, X, want=('q', 'k', 'v', 'z'), hc=hc, tokcheck=True)
    Q, K, V, Zc, F0 = cap['q'], cap['k'], cap['v'], cap['z'], cap['f']
    ok(Q.shape == (NW * 7, 24, 64) and K.shape == (4, NW * 7, 24, 64) and 0.05 < float(K.mean()) < 0.95 and float(Zc.abs().max()) > 0,
       f'random model: shapes and firing spikes (K mean {float(K.mean()):.3f})')
    Kh = E.heads(K.double(), H8).permute(0, 1, 3, 2, 4).contiguous()
    Vh = E.heads(V.double(), H8).permute(0, 1, 3, 2, 4).contiguous()
    gam = float(ssa.scale)
    ok(float((E.zrebuild(Q, Kh, Vh, H8, gam, 0) - Zc.double()).abs().max()) <= 1e-4 * (1 + float(Zc.abs().max())), '8 x 8 heads: Z rebuilt')
    zg, _ = E.forward(m, body, hk, nt, X, give=Q)
    zz, _ = E.forward(m, body, hk, nt, X, givez=Zc)
    zt, _ = E.forward(m, body, hk, nt, X, D=torch.zeros_like(X))
    ok(torch.equal(zg, z0) and torch.equal(zz, z0) and torch.equal(zt, z0), 'own query / own Z / zero token change = plain forward')
    # a deliberately different query of window 66 (incomplete last batch), channel 3, position 23: only that window's forecast changes
    rr = 66 * 7 + 3
    Qd = Q.clone()
    Qd[rr, 23] += 4.0
    zq, cq = E.forward(m, body, hk, nt, X, give=Qd, want=('z',), hc=hc)
    others = [i for i in range(NW) if i != 66]
    ok(not torch.equal(zq[66], z0[66]) and torch.equal(zq[others], z0[others]), 'query injection reaches only its window (last batch)')
    Zs = E.zrebuild(Qd[[rr]], Kh[:, [rr]], Vh[:, [rr]], H8, gam, 23)
    ok(float((Zs - cq['z'][:, [rr], 23:].double()).abs().max()) <= 1e-4 * (1 + float(Zc.abs().max())) and torch.equal(cq['z'][:, :, :23], Zc[:, :, :23])
       and torch.equal(torch.cat([cq['z'][:, :rr], cq['z'][:, rr + 1:]], 1), torch.cat([Zc[:, :rr], Zc[:, rr + 1:]], 1)),
       'the injected query is the one used (Z = rebuilt from it at its row and position; other rows / positions unchanged)')
    E.head_same_before(cq['f'], F0, 22, 'query injection')
    ok(True, 'head input unchanged at positions <= 22 after a position-23 query injection')
    # a deliberately different Z of window 2 (first batch), channel 1, position 23
    r2 = 2 * 7 + 1
    Zd = Zc.clone()
    Zd[:, r2, 23] += 3.0
    zd, cz = E.forward(m, body, hk, nt, X, givez=Zd, hc=hc)
    ok(not torch.equal(zd[2], z0[2]) and torch.equal(zd[[i for i in range(NW) if i != 2]], z0[[i for i in range(NW) if i != 2]]),
       'Z injection reaches only its window (first batch)')
    E.head_same_before(cz['f'], F0, 22, 'Z injection')
    ok(True, 'head input unchanged at positions <= 22 after a position-23 Z injection')


# no-op injections are caught by the per-batch call counters
class NoGive(E.Hooks):
    def _q(self, mod, inp, out):                                        # counts the call but ignores the given queries
        self.nq += 1
        self._put('q', out.transpose(-1, -2))
        return None


class NoGiveZ(E.Hooks):
    def _z(self, mod, inp):                                             # counts the call but ignores the given Z
        self.nz += 1
        return None


class NoTok(E.NeoTok):
    def __enter__(self):                                                # counts the Neocortex call but ignores the changed tokens
        b, orig = self.body, type(self.body).neo_forward.__get__(self.body)

        def nf(neo_in, org_seq=None):
            self.ncall += 1
            return orig(neo_in, org_seq)
        b.neo_forward = nf
        return self


with NoGive(ssa) as hk2, E.NeoTok(body) as nt2:
    stops(lambda: E.forward(m, body, hk2, nt2, X, give=Qd), 'a query hook that ignores the given queries')
with NoGiveZ(ssa) as hk2, E.NeoTok(body) as nt2:
    stops(lambda: E.forward(m, body, hk2, nt2, X, givez=Zd), 'a Z hook that ignores the given Z')
with E.Hooks(ssa) as hk2, NoTok(body) as nt2:
    stops(lambda: E.forward(m, body, hk2, nt2, X, D=CE.intervene('ett', X, 4, 'bump', 0.3, 1.0, None)), 'a token patch that ignores the changed tokens')
with E.Hooks(ssa) as hk2, E.NeoTok(body) as nt2:
    zq2, _ = E.forward(m, body, hk2, nt2, X, give=Qd)
ok(torch.equal(zq2, zq), 'hooks removed cleanly: the same injection gives the same forecasts')

# core() end to end on the random F and M models: every gate on 8 x 8 heads, batches 64 + 6; outputs pass the family checks
tiS = torch.arange(NW) * 10                                              # subset positions; donors >= 192 windows away exist
for key in (kS, ('M', 'ETTm1', 96, 42)):
    m, body, ssa = rand_model(key)
    base, fam, pair, gts = E.core(key, m, body, ssa, X, Yr, tiS)
    E.check_fam(key, fam, pair, base, NW)
    ok(True, f'{key[0]}: core() passes every gate and the family checks')
    ok(set(gts) == E.GKEYS - {'base_mse_dev', 'base_mae_dev', 'n_test_all', 'state_same'} and all(math.isfinite(v) for v in gts.values()), f'{key[0]}: gate fields')
    if key[0] == 'M':
        ok(E.m_zero(dict(fam=fam, pair=pair)), 'M: core() later changes exactly 0')
    else:
        ok(not E.m_zero(dict(fam=fam, pair=pair)) and fam['bump0.3']['4']['P']['nc']['dz'] > 0, 'F: core() later changes nonzero')

# 16. the uncommitted-code check on a throw-away git repository (Codex BC P1-6): modified, untracked, quoted (space) and renamed code
#     files count, a non-code file does not, a failing git status stops
import subprocess  # noqa: E402
GR = os.path.join(TMP, 'gitrepo')
os.makedirs(os.path.join(GR, 'dp'))


def g(*a):
    subprocess.run(['git', '-C', GR, '-c', 'user.name=test', '-c', 'user.email=test@example.invalid', *a], check=True, capture_output=True)


g('init', '-q')
for f in ('a.py', 'b.py', 'dp/c.py', 'notes.txt'):
    open(os.path.join(GR, f), 'w').write('x = 1\n')
g('add', '.')
g('commit', '-q', '-m', 'base')
ok(E.dirty_eval_code(['.'], cwd=GR) == [], 'git check: a clean tree')
open(os.path.join(GR, 'notes.txt'), 'a').write('y\n')
open(os.path.join(GR, 'data.csv'), 'w').write('1\n')
ok(E.dirty_eval_code(['.'], cwd=GR) == [], 'git check: non-code changes do not count')
open(os.path.join(GR, 'dp', 'c.py'), 'a').write('y = 2\n')
ok([s for ln in E.dirty_eval_code(['dp'], cwd=GR) for s in E.status_paths(ln)] == ['dp/c.py'], 'git check: a modified .py in a listed folder')
g('checkout', '-q', '--', 'dp/c.py')
open(os.path.join(GR, 'new file.py'), 'w').write('z = 3\n')
got = E.dirty_eval_code(['.'], cwd=GR)
ok(len(got) == 1 and E.status_paths(got[0]) == ['new file.py'], f'git check: an untracked name with a space {got}')
os.remove(os.path.join(GR, 'new file.py'))
open(os.path.join(GR, '\uc0c8.py'), 'w').write('z = 3\n')                 # a non-ASCII name: git prints it C-quoted ("\354\203\210.py")
got = E.dirty_eval_code(['.'], cwd=GR)
ok(len(got) == 1 and got[0].startswith('?? "') and E.status_paths(got[0])[0].endswith('.py'), f'git check: an untracked C-quoted name {got}')
os.remove(os.path.join(GR, '\uc0c8.py'))
g('mv', 'b.py', 'b.txt')
got = E.dirty_eval_code(['.'], cwd=GR)
ok(len(got) == 1 and E.status_paths(got[0]) == ['b.py', 'b.txt'], f'git check: a .py renamed away {got}')
ok(E.status_paths('R  "x y.py" -> z.txt') == ['x y.py', 'z.txt'] and E.status_paths(' M a.sh') == ['a.sh'], 'status_paths parsing')
stops(lambda: E.dirty_eval_code(['.'], cwd=os.path.join(TMP, 'no-such-dir')), 'git check: a failing git status')

# 17. the verify path without a registration tag (stand-ins for the tag, the file check and the checkpoint): rebase() on the random M
#     model of section 15 (its own base passes, a changed base stops), load(verify=True) wiring, summarize() end to end into a temp folder
kR = ('M', 'ETTm1', 96, 42)                                              # m, body, ssa, base = the last core() of section 15
saved = dict(result_row=E.result_row, build=E.build, check_files=E.check_files, require_registered=E.require_registered, rebase=E.rebase,
             load=E.load, OUTD=E.OUTD)
saved_ta = E.C.test_arrays
CALLS = []
try:
    E.result_row = lambda key: ('suite', 'line', {})
    E.build = lambda key, d: (m, body, NS(), ssa)
    E.check_files = lambda *a, **k: CALLS.append(('files', a[0]))
    E.C.test_arrays = lambda task, m_, a_: (X, Yr)
    E.rebase(kR, dict(base=base))
    ok(True, 'rebase: the row base recomputed from the (random) model matches')
    stops(lambda: E.rebase(kR, dict(base=dict(base, spread=base['spread'] * (1 + 1e-6)))), 'rebase: a changed spread stops')
    stops(lambda: E.rebase(kR, dict(base=dict(base, q_norm=[x * (1 + 1e-6) if i == 5 else x for i, x in enumerate(base['q_norm'])]))),
          'rebase: a changed query norm stops')
    stops(lambda: E.rebase(kR, dict(base=dict(base, mse=base['mse'] * (1 + 1e-6)))), 'rebase: a changed MSE stops')
    E.result_row = saved['result_row']
    E.require_registered = lambda: 'abc123def'
    E.rebase = lambda key, r: CALLS.append(('rebase', key))
    CALLS.clear()
    got = E.load(write_shards(LD, ROWS, 4), verify=True)
    ok(len(got) == 24 and sorted(c[1] for c in CALLS if c[0] == 'rebase') == sorted(E.KEYS)
       and sorted(c[1] for c in CALLS if c[0] == 'files') == sorted(E.KEYS), 'load(verify): every row re-hashed and rebased')
    E.require_registered = lambda: 'fff000111'
    stops(lambda: E.load(LD, verify=True), 'load(verify): rows from another evaluation commit than the registered one')
    E.require_registered = lambda: E.stop('evaluation commit is not the registration tag')
    stops(lambda: E.load(LD, verify=True), 'load(verify): not at the registration tag')
    E.require_registered = lambda: 'abc123def'
    E.OUTD = os.path.join(TMP, 'outd')
    os.makedirs(E.OUTD)
    E.load = lambda outd=None, verify=True: saved['load'](LD, verify=verify)
    E.summarize()
    out = CE.loads_strict(open(os.path.join(E.OUTD, 'readings.json')).read())
    ok(out['n'] == 24 and out['eval_sha'] == 'abc123def' and out['manifest_sha256'] == E.MANIFEST_SHA256
       and out['readings']['ETTm1']['Q2']['label'] == 'mixed' and not os.path.exists(os.path.join(E.OUTD, 'readings.json.tmp')),
       'summarize: strict JSON readings written atomically')
finally:
    for f, v in saved.items():
        setattr(E, f, v)
    E.C.test_arrays = saved_ta
shutil.rmtree(TMP)
print(f'ALL PASS {NPASS}')
