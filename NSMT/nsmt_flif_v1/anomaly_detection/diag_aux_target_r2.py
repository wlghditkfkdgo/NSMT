"""MODI 2026-12-09 18:2x (user question 12-09 "NSMT의 aux 손실함수는 DCT 기반 저주파 복원 손실함수 잖아. 그래도 여전히 같은 분석 내용이야?";
analysis only, no training, CPU; logged in docs/MODI_PROJECT_LOG.md 2026-12-09). how much of the NSMT auxiliary target of token t can be recovered
linearly from (a) the raw patch t alone (memoryless), (b) all raw samples up to the end of patch t (causal = what a stateful
Neocortex could see), (c) the whole window (non-causal, = 1 by construction because the DCT low-pass is linear in the window).
Same preprocessing as the AD model: per-window, per-channel normalisation (Forecaster), ReplicationPad1d((0, S)), DCT-II low-pass
over the padded window with mean removal (NSMT lowpass_memory, K = max(1, ceil(T k))), patches unfold(P, S), channel independent.
Also: R^2 of the accumulation-aux target (raw patch t - d) from the raw patch t alone.
Ridge (lambda 1e-3) fitted on half of the sampled windows, R^2 on the other half (pooled over the P outputs)."""
import math, sys, numpy as np, pandas as pd

ROOT = sys.argv[1]   # NSMT/anomaly_detection/dataset of the main checkout (datasets stay local)
# usage: python -I diag_aux_target_r2.py <dataset root>   (prints the table; numpy default_rng(0) sampling, 3000 windows per dataset)
rng = np.random.default_rng(0)
L = 100
CFG = {  # dataset: (patch, stride, keep_ratio of the released NSMT script)
    'SMD': (8, 4, 0.0), 'MSL': (12, 6, 0.25), 'SMAP': (8, 4, 0.1), 'PSM': (16, 8, 0.25)}
NWIN = 3000


def load(ds):
    if ds == 'PSM':
        a = pd.read_csv(f'{ROOT}/PSM/train.csv').values[:, 1:]
    else:
        a = np.load(f'{ROOT}/{ds}/{ds}_train.npy')
    return np.nan_to_num(a.astype(np.float64))


def dct_mat(T):
    n = np.arange(T); k = n[:, None]
    C = np.cos(math.pi / T * (n[None, :] + 0.5) * k) * math.sqrt(2.0 / T)
    C[0] /= math.sqrt(2.0)
    return C  # orthonormal DCT-II, rows = frequencies


def windows(a, P, S):
    n = len(a)
    idx = rng.integers(0, n - L, NWIN)
    X = np.stack([a[i:i + L] for i in idx])                       # [W, L, C]
    X = np.transpose(X, (0, 2, 1)).reshape(-1, L)                 # channel independent [W*C, L]
    sd_raw = X.std(1)
    X = X[sd_raw > 1e-6]                                          # drop flat channel-windows (target = input = 0)
    X = (X - X.mean(1, keepdims=True)) / np.sqrt(X.var(1, keepdims=True) + 1e-5)
    Xp = np.concatenate([X, np.repeat(X[:, -1:], S, 1)], 1)       # ReplicationPad1d((0, S))
    return Xp


def lowpass(Xp, k):
    T = Xp.shape[1]
    if k <= 0:
        return Xp.copy()
    C = dct_mat(T)
    K = max(1, math.ceil(T * k))
    m = Xp.mean(1, keepdims=True)
    Z = (Xp - m) @ C.T
    Z[:, K:] = 0
    return Z @ C + m, K


def r2(Xtr, Ytr, Xte, Yte, lam=1e-3):
    Xtr1 = np.c_[Xtr, np.ones(len(Xtr))]; Xte1 = np.c_[Xte, np.ones(len(Xte))]
    W = np.linalg.solve(Xtr1.T @ Xtr1 + lam * np.eye(Xtr1.shape[1]), Xtr1.T @ Ytr)
    E = Yte - Xte1 @ W
    return 1 - (E ** 2).sum() / ((Yte - Yte.mean(0)) ** 2).sum()


for ds, (P, S, k) in CFG.items():
    Xp = windows(load(ds), P, S)
    T = Xp.shape[1]
    N = (T - P) // S + 1
    if k > 0:
        Y, K = lowpass(Xp, k)
    else:
        Y, K = Xp.copy(), None
    half = len(Xp) // 2
    own, cau, past = [], [], []
    for t in range(N):
        a, b = t * S, t * S + P
        Yt = Y[:, a:b]
        own.append(r2(Xp[:half, a:b], Yt[:half], Xp[half:, a:b], Yt[half:]))
        cau.append(r2(Xp[:half, :b], Yt[:half], Xp[half:, :b], Yt[half:]))
        # accumulation aux: raw patch t - d from raw patch t alone, d = 1 and d = 3
        for d in (1, 3):
            if t - d >= 0:
                Tg = Xp[:, (t - d) * S:(t - d) * S + P]
                past.append((d, r2(Xp[:half, a:b], Tg[:half], Xp[half:, a:b], Tg[half:])))
    own, cau = np.array(own), np.array(cau)
    var_lp = Y.var() / Xp.var() if k > 0 else 1.0
    tgt = f'low-pass k={k} (K={K} of T={T}, cutoff period ~{2 * T / K:.1f} samples)' if k > 0 else 'RAW patch (keep_ratio 0)'
    print(f'== {ds}: P{P}/S{S}, tokens {N}, rows {len(Xp)}, target {tgt}, target variance / input variance {var_lp:.3f}')
    print(f'   R2 own patch only (memoryless): mean {own.mean():.4f}  min {own.min():.4f}  first {own[0]:.4f}  middle {own[N // 2]:.4f}  last {own[-1]:.4f}')
    print(f'   R2 causal (samples up to patch end): mean {cau.mean():.4f}  min {cau.min():.4f}  first {cau[0]:.4f}  middle {cau[N // 2]:.4f}  last {cau[-1]:.4f}')
    print(f'   gain from past samples (causal - own): mean {np.mean(cau - own):+.4f}  max {np.max(cau - own):+.4f}')
    for d in (1, 3):
        v = [r for dd, r in past if dd == d]
        print(f'   accumulation aux: R2 raw patch t-{d} from raw patch t alone: mean {np.mean(v):.4f}')
