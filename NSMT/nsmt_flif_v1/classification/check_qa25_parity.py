"""MODI 2026-12-23 (qa25 = X0; revised after Codex BC P2-3): numeric parity of qint_eval_ett's forward / query-substitution path and
its forecast metrics (qint_eval_ett.pm) with one stored evaluation output.
The stored ETT causal evaluation (causal_eval.py --task ett, forecasting/results/flif-v1-ett-causal, eval sha beee79650) holds, for the
H720 F checkpoints, the 'later' forecast change: the intervened Neocortex outputs given as queries at the positions after r only.
qint_eval_ett's 'raw' condition is the same change (the intervened q_bn outputs at the later positions; q_bn is a per-element affine
map at evaluation). This script recomputes it with qint_eval_ett.forward and qint_eval_ett.pm on the same 1024 windows, both families
and the 5 sources of one key (F ETTh1 H720 seed 42), and requires the five common fields dz, dz_rel, dmse_pct, dmae_pct and n to be
numerically identical (float ==; this is not a bitwise comparison of whole tensors) or, failing that, within the documented relative
tolerance PARITY_RTOL = 1e-9 (n exactly equal). Reason for the tolerance (measured 2026-12-23): the float64 forecast-metric sums run on
the CPU and their order depends on the torch intra-op thread count; with the default 56 threads all 10 blocks are exactly equal to the
stored values, with OMP_NUM_THREADS=8 9 of 10 differ by at most 2.3e-11 (relative). The output says which of the two held and the thread
count. The stored row is pinned: the sha256 of its shard file and of its line, task 'ett', cfg, training sha, eval sha beee79650, n 1024. Scope: the raw later-only path only -- the nc / rand
conditions, the decomposition and the direction flips have no stored counterpart and are not covered here (they are covered by the
gates and by test_qint_eval_ett.py). Prints only MATCH / DIFF per (family, source); no metric value is printed (the stored values
were computed and logged on 12-13). usage (classification folder): python -I -B check_qa25_parity.py"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qint_eval_ett as E  # noqa: E402

KEY = ('F', 'ETTh1', 720, 42)
STORED = os.path.join(E.C.FC, 'flif-v1-ett-causal')
SHARD = 'rows-shard0of4.jsonl'
SHARD_SHA256 = '0cb954e84f66ceadb6449acc29b3f0400e24e5ff889840ba01f25b2d7204ee20'
LINE_SHA256 = 'bc53f15d867dde3f7b75d0b415aa300f7c3fe285f06097baf441d2cda71d84ba'
STORED_EVAL_SHA = 'beee79650'
FIELDS = ('dz', 'dz_rel', 'dmse_pct', 'dmae_pct', 'n')
PARITY_RTOL = 1e-9


def stored_row():
    p = os.path.join(STORED, SHARD)
    if not os.path.isfile(p) or E.QI.file_sha(p) != SHARD_SHA256:
        E.stop(f'{p}: missing or content differs from the pinned sha256')
    hit = [ln.rstrip('\n') for ln in open(p) if ln.strip() and E.CE.loads_strict(ln)['key'] == [KEY[1], KEY[3]]]
    if len(hit) != 1 or hashlib.sha256(hit[0].encode()).hexdigest() != LINE_SHA256:
        E.stop(f'stored causal row for {KEY}: {len(hit)} lines / line hash differs')
    r = E.CE.loads_strict(hit[0])
    if (r['task'] != 'ett' or r['cfg'] != {'seed': KEY[3], 'data': KEY[1]} or r['ckpt_sha'] != E.TRAIN_SHA[('F', KEY[2])]
            or r['eval_sha'] != STORED_EVAL_SHA or r['n'] != E.NSAMP):
        E.stop(f'stored causal row identity {r["task"]} {r["cfg"]} {r["ckpt_sha"]} {r["eval_sha"]} {r["n"]}')
    return r


def main():
    st = stored_row()
    suite, line, d = E.result_row(KEY)
    E.check_files(KEY, line, d)
    m, body, a, ssa = E.build(KEY, d)
    E.check_files(KEY, line, d, a)
    X, Y = E.C.test_arrays('ett', m, a)
    ti = E.sample_idx(len(X))
    Xt, Yt = X[ti], Y[ti]
    xlast = Xt[:, -1, :]
    mu, _ = E.window_stats(Xt)
    out, ok, nexact = [], True, 0
    with E.Hooks(ssa) as hk, E.NeoTok(body) as nt:
        z0, cap = E.forward(m, body, hk, nt, Xt, want=('q',))
        Q = cap['q']
        for fam, amp in E.FAM:
            fk = E.fk_of(fam, amp)
            for k in E.SRC:
                Dk = E.CE.intervene('ett', Xt, k, fam, amp, 1.0, None)
                _, cap2 = E.forward(m, body, hk, nt, Xt, D=Dk, want=('q',))
                Qg = Q.clone()
                Qg[:, k + 1:] = cap2['q'][:, k + 1:]
                zl, _ = E.forward(m, body, hk, nt, Xt, give=Qg)
                P, _ = E.pm(z0, zl, Yt, xlast, mu)
                S = st['fam'][fk][str(k)]['P']['later']
                same = all(P[x] == S[x] for x in FIELDS)
                dev = max(abs(P[x] - S[x]) / max(abs(S[x]), 1e-30) for x in FIELDS)
                near = P['n'] == S['n'] and dev <= PARITY_RTOL
                ok &= same or near
                nexact += same
                out.append(f'{fk} k {k}: ' + ('MATCH (5 fields numerically identical)' if same else
                                              (f'MATCH within rel {PARITY_RTOL:g} (largest relative deviation {dev:.3e})' if near else
                                               f'DIFF (largest relative deviation {dev:.3e})')))
    print('\n'.join(out))
    print(json.dumps(dict(key=KEY, stored_eval_sha=st['eval_sha'], stored_shard_sha256=SHARD_SHA256[:12], eval_sha=E.C.EVAL_SHA, n=len(Xt),
                          torch_threads=E.torch.get_num_threads(), exact=f'{nexact} / {len(out)}', rtol=PARITY_RTOL, all_match=bool(ok))))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
