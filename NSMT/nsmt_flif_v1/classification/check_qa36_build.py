"""MODI 2026-12-27 (qa36 / E38; pre-registered in docs/MODI_PROJECT_LOG.md): build / unit checks of the repeated-retrieval code
(retrieval.py, myModel / Forecaster rr options), the validation-only guards and the event functions of eval_qa36.py. GPU, about a
minute; random inputs shaped like the registered runs (MIT-BIH 16/8: 24 tokens, ETT 8/4: 24 tokens) unless stated.

usage: python -I -B check_qa36_build.py <scratch folder for the throw-away run folders and synthetic CSV files>
Prints one PASS / FAIL line per check and 'ALL PASS' (exit 0) or 'FAILED n' (exit 1).
Tasks: mit (MIT-BIH 16/8, width 384), ett (ETTh1, width 32, 2 heads), ettm (ETTm1, width 64, 8 heads) -- the registered lines.
'bit-identical' = same dtype, shape and bytes (beq: -0.0 != +0.0; torch.equal treats them as equal).
correction 2 (2026-12-27, Codex audit CE-02): d1 / d2 set data_loader.VAL_ONLY_ROOT as train_forecast.py and eval_qa36.py do (the
  loader now refuses an unset root); d1 also checks that an unset root is refused before the open, d2 the registered byte counts.
  b1  parameter count / state_dict keys and shapes: fb, nou, inj = F (no module, parameter or buffer added), every task
  b2  fb / nou with r = 0 = F's own forward, bit-identical, from a deep copy of F's initial state: the output and every intermediate
      (hippocampus embedding E, Neocortex embedding spikes / input current, Neocortex output = query source, q_bn output, K, V, the
      scores S (F's from its own q / K by its own expression), the attention current A (attn_lif input), attn_lif / proj / MLP outputs,
      the block output H) in eval mode; output and BN running statistics after one train-mode forward
  b3  alpha = 0 (set after construction): fb r = 1 = r = 0, bit-identical (the second read starts from the same zero neuron state and
      recomputes the same query: no state crosses reads)
  b4  K / V are computed once per forward and equal the keys / values of F's own attention call (forward hooks on k_lif / v_lif)
  b5  the input currents of the searches: fb I_1 = U + alpha mean_T(H_0), nou I_1 = alpha mean_T(H_0), inj I_0 = U + alpha mean_T(E)
      (bit-identical), E / U / K / V shared by the searches (one tensor each)
  b6  the registered task loss (MIT-BIH: cross-entropy of the model's own training forward, ce (1 - alpha) + mse alpha with alpha 0;
      ETT: L1 of the forecast) through the model's own forward, train mode, fb r = 1: d loss / d H_0 != 0, and with the feedback
      detached d loss / d H_0 = 0 and d loss / d U differs (the only path from search 0's output to the loss is the feedback)
  b7  BN sharing: the BN modules a training forward calls are F's own (no other BN) and the calls per forward are: Neocortex layer
      BNs, q_bn, proj BN, MLP BNs r + 1 times; Neocortex emb_bn, hippocampus emb_bn, k_bn, v_bn once
  b8  configurations outside F's form are refused (rr with neo_memoryless / neo_shuffle / hippo_ssa / relative bias; inj with r 1;
      fb with r 0; CC-13: neo_init first, neuron_all sj_lif, neo_neuron lif, neo_learn_tau, neo_tau_eps -- by check_model)
  b9  cost: syops per sample of F, fb (r = 1) and inj on the same inputs (printed; fb / F reported, not judged here)
  b10 (independent of retrieval.py, Codex CC-12) every search of fb / nou (r = 2) and the inj search through F's OWN forward: a forward
      hook replaces the output of F's Neocortex emb_bn by the registered input current, built from F's own previous block output
      (fb: BN output + alpha mean over the T_h steps of H_{k-1}; nou: alpha mean of H_{k-1}; inj: BN output + alpha mean of F's own
      hippocampus embedding), layout [N B, D, 1]; F's Neocortex output, block output and final output = the rr search k / the rr
      model's own output at depth k, bit-identical, every task
  c1  eval_qa36.Metric refuses non-finite outputs (NaN / inf) before argmax / error sums (CC-05)
  v1  validation-only guards: dataloader.create_loader(train=False) and a *test* file name raise with VAL_ONLY; test.evaluation raises
  d1  (CC-01) ETT VAL_ONLY reading on synthetic CSV files with the real files' shape (ETTh1 17,420 rows, ETTm1 69,680 rows, the real
      header, hourly / 15-minute dates from 2016-07-01): train / val data_x, data_y, data_stamp, scaler mean / scale and window counts
      bit-identical to the full-file path; flag test refused; the bytes read = the bytes up to the split's last row (rchar)
  d2  (CC-01) the real ETTh1 / ETTm1 files through the VAL_ONLY path only (never the full-file path): rows, first / last dates, bytes
      read < file size, rchar = bytes read, window counts (train 8,449 / 34,369; val 2,785 / 11,425)
  e1  eval_qa36 rank counts with ties (hand-made rows), event masks A / B on hand-made scores, the matched perturbation (the same
      multiset of changes per row, distinct non-event eligible targets, shortfall counted)
"""
import os
import sys
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)

RESULTS = []
ETTDATA = __import__('json').load(open(os.path.join(HERE, 'results', 'flif-v1-qa36', 'qa36_manifest.json')))['placeholders']['{ETTDATA}']


def rec(name, ok, msg=''):
    RESULTS.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'} {name}{(' -- ' + msg) if msg else ''}", flush=True)


MIT = ('--model myModel --seed 42 --log_dir {L} --gating attn --attn SSA -s --print_epoch 1 -nd 0 -e 30 --warm_up_epoch 0 '
       '--num_channels 1 -bs 512 -lr 0.01 --max_lr 0.005 -emb 384 -nh 8 --mlp_ratios 1 --layers 1 --keep_ratio 0.15 --time_layers 2 '
       '--alpha 0 --patch_size 32 --no-bias --scheduler cosine --data UEA --data_path ECG --seq_len 187 --root_path /nonexistent '
       '--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query '
       '--neo_grad 1.0 --neo_res ms --neuron_all lif --neo_readout memd --mitbih_val --ssa_pe 0 --wd_exclude_1d 1 '
       '--patch_size 16 --token_step 8 --token_pad 1 --token_lpad 8 --val_only 1')
ETT = ('--log_dir {L} --seed 42 -s -nd 0 --gating attn --no-bias --scheduler reduce -e 50 --warm_up_epoch 0 --layers 1 --tau 2.0 '
       '--weight_decay 0.06 --data ETTh1 --data_path ETTh1.csv --root_path /nonexistent --seq_len 96 '
       '--patch_size 8 -emb 32 -nh 2 --mlp_ratios 1 --time_layers 2 -lr 0.0005 -bs 64 '
       '--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query '
       '--neo_grad 1.0 --neo_res ms --neuron_all lif --neo_readout memd --head_wd 10 --ssa_pe 0 --wd_exclude_1d 1 --val_only 1')
ETTM = ETT.replace('--data ETTh1 --data_path ETTh1.csv', '--data ETTm1 --data_path ETTm1.csv').replace(
    '-emb 32 -nh 2', '-emb 64 -nh 8').replace('-lr 0.0005', '-lr 0.001')
LINES = {'mit': MIT, 'ett': ETT, 'ettm': ETTM}
TASKS = ('mit', 'ett', 'ettm')
BLK = 'data_block.0'
TAPS_OUT = ('encoding', 'encoding_neo.emb_bn', 'encoding_neo.emb_lif', 'time_block', f'{BLK}.ssa.q_bn', f'{BLK}.ssa.k_lif', f'{BLK}.ssa.v_lif', f'{BLK}.ssa.attn_lif',
            f'{BLK}.ssa.proj_linear', f'{BLK}.mlp')
TAPS_IN = (f'{BLK}.ssa.attn_lif',)


def build(task, extra, logd, seed=42):
    from config import Config, parse_arguments, set_random_seed
    from load_model import LOAD_MODEL
    argv = LINES[task].format(L=logd).split() + extra.split() + ['--tag', f'chk{abs(hash(extra)) % 10 ** 6}', 'seed42']
    old = sys.argv
    sys.argv = ['x'] + argv
    try:
        cfg = parse_arguments()
    finally:
        sys.argv = old
    a = Config(); a.set_args(cfg)
    if task != 'mit':
        a.num_classes, a.num_channels = 1, 1
    set_random_seed(seed)
    m = LOAD_MODEL[a.model](a, True)
    if task != 'mit':
        from forecast_wrap import Forecaster
        m = Forecaster(m, a.embed_dim, 96, bias=a.bias, head_kind='flat', seq_len=96, head_dropout=0.1, shuffle_seed=seed)
    return m.cuda(), a


def inputs(task, B=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    if task == 'mit':
        return torch.randn(B, 187, generator=g).cuda()
    return torch.randn(B, 96, 7, generator=g).cuda()


def inner(m):
    return m.inner if hasattr(m, 'inner') else m


def out_of(task, m, x):
    o = m(x)
    return o[0] if isinstance(o, tuple) else o


def beq(a, b):
    """bit-identical: same dtype, shape and bytes."""
    if not (torch.is_tensor(a) and torch.is_tensor(b)) or a.dtype != b.dtype or a.shape != b.shape:
        return False
    return torch.equal(a.detach().contiguous().reshape(-1).view(torch.uint8), b.detach().contiguous().reshape(-1).view(torch.uint8))


def deep_sd(m):
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def bn_stats(m):
    return {k: v.clone() for k, v in m.state_dict().items() if 'running_' in k or 'num_batches' in k}


def same_sd(a, b):
    return a.keys() == b.keys() and all(beq(a[k], b[k]) for k in a)


def set_mode(m, train):
    (m.train if train else m.eval)()
    m.train_mode = 'training' if train else 'testing'
    if inner(m) is not m:
        inner(m).train_mode = m.train_mode


def tokens(task, m, x):
    mm = inner(m)
    if task == 'mit':
        x3 = x.unsqueeze(1)
        p, n = mm._tokens_mc(x3)
        return p, n, x3.clone().detach()
    B, L, C = x.shape
    means = x.mean(1, keepdim=True).detach()
    xc = x - means
    sd = torch.sqrt(torch.var(xc, dim=1, keepdim=True, unbiased=False) + 1e-5).detach()
    z = (xc / sd).permute(0, 2, 1).reshape(B * C, 1, L)
    p, n = mm._tokens_mc(z)
    return p, n, z.clone().detach()


def _cl(o):
    if torch.is_tensor(o):
        return o.detach().clone()
    return tuple(_cl(v) for v in o if torch.is_tensor(v) or isinstance(v, (tuple, list)))


class Tap:
    """forward hooks on named modules of the inner model: outputs (and first inputs of TAPS_IN, key name + '<') in call order."""

    def __init__(self, im, outs=TAPS_OUT, ins=TAPS_IN):
        mods = dict(im.named_modules())
        self.got = {n: [] for n in outs}
        self.got.update({n + '<': [] for n in ins})
        self.h = [mods[n].register_forward_hook(lambda mod, i, o, n=n: self.got[n].append(_cl(o))) for n in outs]
        self.h += [mods[n].register_forward_pre_hook(lambda mod, i, n=n: self.got[n + '<'].append(_cl(i[0]))) for n in ins]

    def close(self):
        for h in self.h:
            h.remove()


def seq_eq(a, b):
    if isinstance(a, tuple) or isinstance(b, tuple):
        return isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b) and all(seq_eq(x, y) for x, y in zip(a, b))
    return beq(a, b)


class Stash:
    """wraps retrieval functions (module attributes looked up at call time) to keep their outputs."""

    def __init__(self, rr, names, grad=False):
        self.rr, self.orig, self.got = rr, {}, {n: [] for n in names}
        for n in names:
            f = getattr(rr, n)
            self.orig[n] = f

            def w(*a, _f=f, _n=n, **k):
                o = _f(*a, **k)
                if grad and torch.is_tensor(o) and o.requires_grad:
                    o.retain_grad()
                self.got[_n].append(o if grad else _cl(o))
                return o
            setattr(rr, n, w)

    def close(self):
        for n, f in self.orig.items():
            setattr(self.rr, n, f)


def S_of_F(s, q_bn_out, k_lif_out):
    """F's scores from its own q_bn output [B, C, N] and k_lif output [T, B, N, C], by SSA_rel_scl.forward's q_direct expressions."""
    T, B, N, C = k_lif_out.shape
    q = q_bn_out.transpose(-1, -2)
    q = q.unsqueeze(0).expand(T, -1, -1, -1).reshape(T, B, N, C)
    q = q.reshape(T, B, N, s.num_heads, C // s.num_heads).permute(0, 1, 3, 2, 4).contiguous()
    k = k_lif_out.reshape(T, B, N, s.num_heads, C // s.num_heads).permute(0, 1, 3, 2, 4).contiguous()
    return (q @ k.transpose(-2, -1)) * s.scale


def to_bn(X):
    """[T_h, B, N, D] -> the mean over the T_h steps in the layout of F's Neocortex emb_bn output [N B, D, 1] (independent of rr.mean_T)."""
    T, B, N, D = X.shape
    return X.mean(0).transpose(0, 1).reshape(N * B, D, 1)


MIT_TRAIN_COUNTS = [50729, 1557, 4052, 449, 4502]                  # training fold (train_val_ratio [4, 1]) class counts
MIT_TRAIN_WEIGHTS = [1.0000, 3.4837, 2.5273, 4.7272, 2.4220]         # the weights train.py prints for them (4 decimals)


def task_loss(task, m, x, seed=5):
    """the registered training loss of one forward of the model's own code (train mode)."""
    import torch.nn as nn
    torch.manual_seed(seed)
    o = m(x)
    if task == 'mit':
        out, _, _, org_x, rec_x = o                                # train.py train_one_epoch (a 5-tuple in training mode)
        g = torch.Generator().manual_seed(1)
        label = torch.randint(0, 5, (x.shape[0],), generator=g).cuda()
        # MODI 2026-12-27 (Codex audit CD-08): the class weights of train.py (get_class_weights of the training-fold class counts)
        from utils import get_class_weights
        w = get_class_weights(class_num_samples=torch.tensor(np.array(MIT_TRAIN_COUNTS)))
        ce = nn.CrossEntropyLoss(weight=w).cuda()(out, label)
        mse = ((org_x - rec_x) ** 2).mean()
        ratio = 0.                                                 # --alpha 0
        return ce * (1 - ratio) + mse * ratio
    out = o[0] if isinstance(o, tuple) else o
    g = torch.Generator().manual_seed(1)
    return nn.L1Loss()(out, torch.randn(out.shape, generator=g).cuda())


def main():
    logd = sys.argv[1]
    os.makedirs(logd, exist_ok=True)
    import retrieval as rr
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':16:8')
    torch.use_deterministic_algorithms(True)
    for task in TASKS:
        F, _ = build(task, '', logd)
        mods = {k: build(task, f'--rr_mode {k} --rr_r {0 if k == "inj" else 1}', logd)[0] for k in ('fb', 'nou', 'inj')}
        sdF = deep_sd(F)                                              # CC-12: a copy, not references to F's live tensors
        # b1
        for k, m in mods.items():
            sd = m.state_dict()
            okk = sd.keys() == sdF.keys() and all(sd[q].shape == sdF[q].shape for q in sd)
            nF = sum(p.numel() for p in F.parameters()); nm = sum(p.numel() for p in m.parameters())
            same_init = all(beq(sd[q], sdF[q]) for q in sd)
            rec(f'b1 {task} {k}: same parameters / buffers as F', okk and nF == nm and same_init, f'{nm} parameters, same init {same_init}')
        x = inputs(task)
        # b2
        for k in ('fb', 'nou'):
            m = mods[k]
            im = inner(m)
            F.load_state_dict(sdF); m.load_state_dict(sdF)
            im.rr_eval_r = 0
            set_mode(F, False); set_mode(m, False)
            with torch.no_grad():
                tF, tm = Tap(inner(F)), Tap(im)
                hF = inner(F).data_block[0].register_forward_hook(lambda mod, i, o: tF.got.setdefault('H', []).append(_cl(o)))
                st = Stash(rr, ('block_out', 'scores_of'))
                try:
                    oF, om = out_of(task, F, x), out_of(task, m, x)
                finally:
                    st.close(); tF.close(); tm.close(); hF.remove()
            bad = [n for n in tF.got if n != 'H' and not (len(tF.got[n]) == len(tm.got[n]) == 1 and seq_eq(tF.got[n][0], tm.got[n][0]))]
            h_ok = len(tF.got['H']) == len(st.got['block_out']) == 1 and beq(tF.got['H'][0], st.got['block_out'][0])
            sF = S_of_F(inner(F).data_block[0].ssa, tF.got[f'{BLK}.ssa.q_bn'][0], tF.got[f'{BLK}.ssa.k_lif'][0])
            s_ok = len(st.got['scores_of']) == 1 and beq(sF, st.got['scores_of'][0])
            e_ok = beq(oF, om) and not bad and h_ok and s_ok
            F.load_state_dict(sdF); m.load_state_dict(sdF)
            set_mode(F, True); set_mode(m, True)
            torch.manual_seed(5); oF = out_of(task, F, x)
            torch.manual_seed(5); om = out_of(task, m, x)
            t_ok = beq(oF, om) and same_sd(bn_stats(F), bn_stats(m)) and not same_sd(bn_stats(F), {q: sdF[q] for q in bn_stats(F)})
            im.rr_eval_r = None
            rec(f'b2 {task} {k} r=0 = F (eval: output + {len(tF.got) + 1} intermediates; train: output, BN statistics)', e_ok and t_ok,
                f'eval {e_ok} (differ {bad}, H {h_ok}, S {s_ok}) train {t_ok}')
        F.load_state_dict(sdF)
        # b3
        m = mods['fb']; im = inner(m); m.load_state_dict(sdF)
        set_mode(m, False)
        with torch.no_grad():
            im.rr_alpha = 0.0
            im.rr_eval_r = 1; o1 = out_of(task, m, x)
            im.rr_eval_r = 0; o0 = out_of(task, m, x)
            im.rr_alpha = 0.25; im.rr_eval_r = None
        rec(f'b3 {task} alpha 0: r=1 = r=0 (no state crosses reads)', beq(o0, o1))
        # b4 / b5
        with torch.no_grad():
            got = []
            s = im.data_block[0].ssa
            hs = [s.k_lif.register_forward_hook(lambda mod, i, o: got.append(('k', o.clone()))),
                  s.v_lif.register_forward_hook(lambda mod, i, o: got.append(('v', o.clone())))]
            F.load_state_dict(sdF); set_mode(F, False)
            sF = inner(F).data_block[0].ssa
            hF = [sF.k_lif.register_forward_hook(lambda mod, i, o: got.append(('Fk', o.clone()))),
                  sF.v_lif.register_forward_hook(lambda mod, i, o: got.append(('Fv', o.clone())))]
            out_of(task, F, x)
            p, n, org = tokens(task, m, x)
            tr = []
            rr.rr_hippo(im, p, n, org, r=2, trace=tr)
            for h in hs + hF:
                h.remove()
            kinds = [g[0] for g in got]
            Kref = dict(got)['Fk']; Vref = dict(got)['Fv']
            T, B, N, C = Kref.shape
            K, V = tr[0]['K'], tr[0]['V']
            kv_ok = (kinds.count('k') == 1 and kinds.count('v') == 1
                     and beq(K, Kref.reshape(T, B, N, s.num_heads, C // s.num_heads).permute(0, 1, 3, 2, 4).contiguous())
                     and beq(V, Vref.reshape(T, B, N, s.num_heads, C // s.num_heads).permute(0, 1, 3, 2, 4).contiguous()))
            rec(f'b4 {task} K / V once per forward (r=2), = F attention keys / values', kv_ok, f'k_lif calls {kinds.count("k")}')
            U, E = tr[0]['U'], tr[0]['E']
            fb_ok = beq(tr[2]['I'], U + 0.25 * rr.mean_T(tr[1]['H'])) and beq(tr[3]['I'], U + 0.25 * rr.mean_T(tr[2]['H'])) \
                and beq(tr[1]['I'], U)
            mn = mods['nou']; mn.load_state_dict(sdF); set_mode(mn, False)
            trn = []
            rr.rr_hippo(inner(mn), p, n, org, r=1, trace=trn)
            nou_ok = beq(trn[2]['I'], 0.25 * rr.mean_T(trn[1]['H'])) and beq(trn[1]['I'], trn[0]['U'])
            mi = mods['inj']; mi.load_state_dict(sdF); set_mode(mi, False)
            tri = []
            rr.rr_hippo(inner(mi), p, n, org, trace=tri)
            inj_ok = len(tri) == 2 and beq(tri[1]['I'], tri[0]['U'] + 0.25 * rr.mean_T(tri[0]['E']))
            shp = tuple(rr.mean_T(E).shape) == tuple(U.shape)
            rec(f'b5 {task} input currents (fb / nou / inj), mean_T on the token axis', fb_ok and nou_ok and inj_ok and shp,
                f'fb {fb_ok} nou {nou_ok} inj {inj_ok} shape {tuple(U.shape)}')
        # b6: the registered task loss through the model's own forward (fb and nou; CD-08: MIT-BIH with the class weights)
        if task == 'mit':
            from utils import get_class_weights
            wq = get_class_weights(class_num_samples=torch.tensor(np.array(MIT_TRAIN_COUNTS)))
            rec('b6 mit class weights = the printed training weights', [round(float(v), 4) for v in wq] == MIT_TRAIN_WEIGHTS,
                str([round(float(v), 4) for v in wq]))

        def nz(g):
            return g is not None and float(g.abs().sum()) > 0
        for mk in ('fb', 'nou'):
            m = mods[mk]; im = inner(m)

            def grads(detach_fb):
                m.load_state_dict(sdF); set_mode(m, True)
                im.zero_grad(set_to_none=True)
                st = Stash(rr, ('block_out', 'neo_current'), grad=True)
                orig = rr.mean_T
                if detach_fb:                                         # fb / nou: mean_T is applied to H only
                    rr.mean_T = lambda X: orig(X).detach()
                try:
                    L = task_loss(task, m, x)
                    L.backward()
                finally:
                    rr.mean_T = orig
                    st.close()
                H0, U0 = st.got['block_out'][0], st.got['neo_current'][0]
                return L.detach(), H0.grad, (U0.grad.clone() if U0.grad is not None else None), len(st.got['block_out'])
            LA, gHA, gUA, nA = grads(False)
            LB, gHB, gUB, nB = grads(True)
            # fb: U also enters search 1, so dL/dU stays non-zero when the feedback is detached (and changes);
            # nou: U enters search 0 only, so with the feedback detached no gradient reaches U
            dU_ok = (nz(gUA) and nz(gUB) and not beq(gUA, gUB)) if mk == 'fb' else (nz(gUA) and not nz(gUB))
            bp_ok = nA == nB == 2 and beq(LA, LB) and nz(gHA) and not nz(gHB) and dU_ok
            rec(f'b6 {task} {mk}: the registered task loss reaches search 0 only through the feedback', bp_ok,
                f'loss {float(LA):.5f}; |dL/dH0| {float(gHA.abs().sum()) if gHA is not None else None:.3e}, detached '
                f'{float(gHB.abs().sum()) if gHB is not None else 0.:.1e}; |dL/dU| {float(gUA.abs().sum()) if gUA is not None else 0.:.3e}, '
                f'detached {float(gUB.abs().sum()) if gUB is not None else 0.:.3e}')
        m = mods['fb']; im = inner(m)
        # b7
        import torch.nn as nn
        calls = {}
        hs = []
        names = {mod: nm for nm, mod in im.named_modules()}
        for mod in im.modules():
            if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                hs.append(mod.register_forward_hook(lambda mod, i, o: calls.__setitem__(names[mod], calls.get(names[mod], 0) + 1)))
        m.load_state_dict(sdF); set_mode(m, True)
        out_of(task, m, x)
        for h in hs:
            h.remove()
        callsF = {}
        namesF = {mod: nm for nm, mod in inner(F).named_modules()}
        hs = [mod.register_forward_hook(lambda mod, i, o: callsF.__setitem__(namesF[mod], callsF.get(namesF[mod], 0) + 1))
              for mod in inner(F).modules() if isinstance(mod, nn.modules.batchnorm._BatchNorm)]
        F.load_state_dict(sdF); set_mode(F, True)
        out_of(task, F, x)
        for h in hs:
            h.remove()
        twice = {k for k in callsF if k.startswith('time_block.') or (k.startswith('data_block.') and not k.endswith(('ssa.k_bn', 'ssa.v_bn')))}
        once = set(callsF) - twice
        bn_ok = (set(calls) == set(callsF) and all(calls[k] == 1 for k in once) and all(calls[k] == 2 for k in twice)
                 and all(v == 1 for v in callsF.values()) and any(k.endswith('q_bn') for k in twice)
                 and any(k.startswith('time_block') for k in twice) and any(k.startswith('encoding_neo') for k in once))
        rec(f'b7 {task} BN modules shared, calls per forward (r=1)', bn_ok,
            f'once {sorted(once)}; twice {sorted(twice)}')
        # b10: every search through F's own forward (independent of retrieval.py)
        F.load_state_dict(sdF); set_mode(F, False)
        iF = inner(F)

        def F_with(cur_fn):
            """F's own forward with its Neocortex emb_bn output replaced by cur_fn(bn_out) (None: unchanged)."""
            got = {}
            hs = [iF.time_block.register_forward_hook(lambda mod, i, o: got.__setitem__('mem', _cl(o))),
                  iF.data_block[0].register_forward_hook(lambda mod, i, o: got.__setitem__('H', _cl(o))),
                  iF.encoding.register_forward_hook(lambda mod, i, o: got.__setitem__('E', _cl(o)))]
            if cur_fn is not None:
                hs.append(iF.encoding_neo.emb_bn.register_forward_hook(lambda mod, i, o: cur_fn(o)))
            try:
                got['out'] = out_of(task, F, x)
            finally:
                for h in hs:
                    h.remove()
            return got
        al = 0.25
        res10 = {}
        with torch.no_grad():
            g0 = F_with(None)
            for k in ('fb', 'nou'):
                mk = mods[k]; mk.load_state_dict(sdF); set_mode(mk, False)
                p, n, org = tokens(task, mk, x)
                tr = []
                rr.rr_hippo(inner(mk), p, n, org, r=2, trace=tr)
                ok, prev = True, g0
                for j in (1, 2):
                    fbk = al * to_bn(prev['H'])
                    gj = F_with((lambda o, f=fbk: o + f) if k == 'fb' else (lambda o, f=fbk: f.contiguous()))
                    inner(mk).rr_eval_r = j
                    own = out_of(task, mk, x)
                    inner(mk).rr_eval_r = None
                    ok = ok and beq(gj['mem'], tr[j + 1]['mem']) and beq(gj['H'], tr[j + 1]['H']) and beq(gj['out'], own)
                    prev = gj
                res10[k] = ok and beq(g0['H'], tr[1]['H'])
            mi = mods['inj']; mi.load_state_dict(sdF); set_mode(mi, False)
            gi = F_with(lambda o, f=al * to_bn(g0['E']): o + f)
            res10['inj'] = beq(gi['out'], out_of(task, mi, x))
        rec(f'b10 {task} every search through F\'s own forward (fb / nou r = 1, 2; inj)', all(res10.values()), str(res10))
        F.load_state_dict(sdF)
    # b8
    bad = {'memoryless': '--rr_mode fb --neo_memoryless', 'shuffle': '--rr_mode fb --neo_shuffle', 'bias': '--rr_mode fb --ssa_pe 1',
           'inj r1': '--rr_mode inj --rr_r 1', 'fb r0': '--rr_mode fb --rr_r 0'}
    cc13 = {'neo_init first': '--rr_mode fb --rr_r 1 --neo_init first', 'neuron_all sj_lif': '--rr_mode fb --rr_r 1 --neuron_all sj_lif',
            'neo_neuron lif': '--rr_mode fb --rr_r 1 --neo_neuron lif', 'neo_learn_tau': '--rr_mode fb --rr_r 1 --neo_learn_tau 1',
            'neo_tau_eps': '--rr_mode fb --rr_r 1 --neo_tau_eps unit',
            'neo_dh': '--rr_mode fb --rr_r 1 --neo_dh 1'}                    # CD-12
    for k, extra in list(bad.items()) + list(cc13.items()):
        try:
            build('mit', extra, logd)
            rec(f'b8 refuses {k}', False)
        except (NotImplementedError, ValueError) as e:
            by_check = 'repeated retrieval' in str(e)
            rec(f'b8 refuses {k}', by_check or k in bad, str(e)[:110])
    try:
        from config import Config, parse_arguments
        old = sys.argv
        sys.argv = ['x'] + '--model myModel --hippo_ssa --hippo_T 4 --neuron_all lif --rr_mode fb --log_dir {L} --tag q seed42'.format(L=logd).split()
        try:
            cfg = parse_arguments()
        finally:
            sys.argv = old
        a = Config(); a.set_args(cfg)
        from load_model import LOAD_MODEL
        LOAD_MODEL[a.model](a, True)
        rec('b8 refuses hippo_ssa', False)
    except (NotImplementedError, ValueError) as e:
        rec('b8 refuses hippo_ssa', True, str(e)[:90])
    # b9
    from syops import get_model_complexity_info
    from syops.ops import LIF_syops_counter_hook
    from neurons import LIFNeuron, FLIFNeuron
    from utils import get_energy_consumption
    xs = [inputs('mit', 16, s).cpu() for s in range(2)]
    dl = [(x, torch.zeros(len(x), dtype=torch.long)) for x in xs]
    en = {}
    for k, extra in (('F', ''), ('fb', '--rr_mode fb --rr_r 1'), ('inj', '--rr_mode inj --rr_r 0')):
        m, _ = build('mit', extra, logd)
        set_mode(m, False)
        with open(os.devnull, 'w') as fo:
            ops, _, _ = get_model_complexity_info(model=m, input_res=((187,),), dataloader=dl, as_strings=False, print_per_layer_stat=True,
                                                  verbose=False, ost=fo, custom_modules_hooks={LIFNeuron: LIF_syops_counter_hook,
                                                                                              FLIFNeuron: LIF_syops_counter_hook})
        en[k] = get_energy_consumption(O_ac=ops[1], O_mac=ops[2], unit='u')
    rec('b9 mit syops energy per sample (uJ, init weights, random input)', en['fb'] > en['F'],
        ' '.join(f'{k} {v:.4f}' for k, v in en.items()) + f'; fb / F {en["fb"] / en["F"]:.3f}, inj / F {en["inj"] / en["F"]:.3f}')
    # c1
    import eval_qa36 as ev
    c_ok = []
    for task_, bad_out, y in (('mitbih', torch.tensor([[float('nan'), 0., 0., 0., 0.]]), torch.tensor([0])),
                              ('mitbih', torch.tensor([[float('inf'), 0., 0., 0., 0.]]), torch.tensor([0])),
                              ('ett', torch.tensor([[[float('inf')] * 7] * 96]), torch.zeros(1, 96, 7))):
        try:
            ev.Metric(task_).add(bad_out, y)
            c_ok.append(False)
        except RuntimeError:
            c_ok.append(True)
    rec('c1 Metric refuses non-finite outputs (NaN / inf logits, inf forecast)', all(c_ok), str(c_ok))
    # v1
    import dataloader as dlm, test as tm
    dlm.VAL_ONLY = True; tm.VAL_ONLY = True
    try:
        try:
            dlm.create_loader(train=False, batch_size=4, data_root='/nonexistent/5class_mitbih_test_3_187.csv')
            r1 = False
        except RuntimeError:
            r1 = True
        try:
            dlm.create_loader(train=True, batch_size=4, data_root='/nonexistent/x_test.csv')
            r2 = False
        except RuntimeError:
            r2 = True
        try:
            tm.evaluation(types.SimpleNamespace())
            r3 = False
        except RuntimeError:
            r3 = True
    finally:
        dlm.VAL_ONLY = False; tm.VAL_ONLY = False
    rec('v1 val_only guards (test loader, *test* file, evaluation())', r1 and r2 and r3, f'{r1} {r2} {r3}')
    # d1 / d2
    data_checks(logd)
    # e1
    c = torch.tensor([[[3., 1., 3., 0., 2.]]])
    el = torch.tensor([[[True, True, True, False, True]]])
    n, gt, ge = ev.rank_counts(c, el)
    r_ok = n.item() == 4 and gt[0, 0].tolist() == [0, 3, 0, 4, 2] and ge[0, 0].tolist()[:3] == [2, 4, 2] and ge[0, 0, 4].item() == 3
    S1 = torch.zeros(1, 1, 1, 2, 8)
    S2 = torch.zeros(1, 1, 1, 2, 8)
    S1[..., 0, :] = torch.tensor([8., 7., 6., 5., 4., 3., 2., 1.])            # row 0: key 7 weakest in search 1
    S2[..., 0, :] = torch.tensor([1., 2., 3., 4., 5., 6., 7., 9.])            # ... and strongest in search 2 -> B; keys 6, 5 too
    S1[..., 1, :] = torch.tensor([0., 1., 1., 1., 1., 1., 1., 1.])            # row 1: key 0 zero in search 1, active in search 2 -> A
    S2[..., 1, :] = torch.tensor([1., 1., 1., 1., 1., 1., 1., 1.])
    K = torch.ones(1, 1, 1, 8, 4); V = torch.ones(1, 1, 1, 8, 4)
    elm, evA, evB = ev.event_masks(S1, S2, K, V)
    eA = evA[0, 0, 0].tolist(); eB = evB[0, 0, 0].tolist()
    m_ok = eA[1] == [True] + [False] * 7 and not any(eA[0]) and eB[0] == [False] * 6 + [True, True] and not any(eB[1])
    g = torch.Generator().manual_seed(0)
    S2c, ap, tot, na, nt = ev.matched_perturbation(S1, S2, evB, elm, g)
    P = (S2c - S2)[0, 0, 0, 0]
    dl_ev = sorted((S1 - S2)[0, 0, 0, 0][evB[0, 0, 0, 0]].tolist())
    tgt = (P != 0) & ~evB[0, 0, 0, 0]
    p_ok = (sorted(P[P != 0].tolist()) == sorted(v for v in dl_ev if v != 0) and int(tgt.sum()) == 2 and not bool((P != 0)[evB[0, 0, 0, 0]].any())
            and na == 2 and nt == 2 and abs(ap - tot) < 1e-6)
    ev_short = torch.zeros_like(evB); ev_short[..., 0, :7] = True            # 7 events, 1 non-event key: shortfall 6
    _, ap2, tot2, na2, nt2 = ev.matched_perturbation(S1, S2, ev_short, elm, g)
    s_ok = na2 == 1 and nt2 == 7 and ap2 < tot2
    rec('e1 rank counts / event masks / matched perturbation', r_ok and m_ok and p_ok and s_ok, f'rank {r_ok} masks {m_ok} perturb {p_ok} shortfall {s_ok}')
    nfail = sum(1 for _, ok in RESULTS if not ok)
    print('ALL PASS' if nfail == 0 else f'FAILED {nfail}', flush=True)
    sys.exit(0 if nfail == 0 else 1)


# ------------------------------------------------------------------------------------------------------------ data (CC-01)
HEADER = 'date,HUFL,HULL,MUFL,MULL,LUFL,LULL,OT'
SPLIT = {'ETTh1': (17420, 'h', (8640, 11520)), 'ETTm1': (69680, '15min', (34560, 46080))}
REG_BYTES = {'ETTh1': dict(train=1282029, val=1711301), 'ETTm1': dict(train=5128515, val=6846442)}   # correction 2 (CE-02)
REAL = {'ETTh1': dict(train=(8640, '2016-07-01 00:00:00', '2017-06-25 23:00:00', 8449),
                      val=(11520, '2016-07-01 00:00:00', '2017-10-23 23:00:00', 2785)),
        'ETTm1': dict(train=(34560, '2016-07-01 00:00:00', '2017-06-25 23:45:00', 34369),
                      val=(46080, '2016-07-01 00:00:00', '2017-10-23 23:45:00', 11425))}


def ett_ds(root, ds, flag):
    sys.path.append(os.path.join(HERE, '..', 'forecasting'))
    from data_provider.data_loader import Dataset_ETT_hour, Dataset_ETT_minute
    cls = Dataset_ETT_hour if ds == 'ETTh1' else Dataset_ETT_minute
    return cls(types.SimpleNamespace(augmentation_ratio=0), root, flag=flag, size=[96, 48, 96], features='M', data_path=f'{ds}.csv',
               target='OT', scale=True, timeenc=1, freq='h')


def nbytes_head(path, rows):
    with open(path, 'rb') as f:
        return sum(len(f.readline()) for _ in range(rows + 1))


def arr_eq(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def data_checks(logd):
    import pandas as pd
    sys.path.append(os.path.join(HERE, '..', 'forecasting'))
    import data_provider.data_loader as dl
    syn = os.path.join(logd, 'ettsyn')
    os.makedirs(syn, exist_ok=True)
    rng = np.random.default_rng(0)
    for ds, (rows, fq, _) in SPLIT.items():
        dates = pd.date_range('2016-07-01 00:00:00', periods=rows, freq=fq)
        v = rng.standard_normal((rows, 7)) * 5 + 10
        df = pd.DataFrame(v, columns=HEADER.split(',')[1:])
        df.insert(0, 'date', dates.strftime('%Y-%m-%d %H:%M:%S'))
        df.to_csv(os.path.join(syn, f'{ds}.csv'), index=False, float_format='%.15g')
    old, old_root = dl.VAL_ONLY, dl.VAL_ONLY_ROOT
    try:
        out = {}
        dl.VAL_ONLY_ROOT = os.path.realpath(syn)                       # correction 2 (CE-02): as train_forecast.py / eval_qa36.py set it
        for ds, (rows, _, borders) in SPLIT.items():
            path = os.path.join(syn, f'{ds}.csv')
            for i, flag in enumerate(('train', 'val')):
                dl.VAL_ONLY = False
                a = ett_ds(syn, ds, flag)
                dl.VAL_ONLY = True
                n0 = len(dl.READS)
                b = ett_ds(syn, ds, flag)
                r = dl.READS[n0:]
                same = (arr_eq(a.data_x, b.data_x) and arr_eq(a.data_y, b.data_y) and arr_eq(a.data_stamp, b.data_stamp)
                        and arr_eq(a.scaler.mean_, b.scaler.mean_) and arr_eq(a.scaler.scale_, b.scaler.scale_) and len(a) == len(b))
                rd = (len(r) == 1 and r[0]['rows'] == borders[i] and r[0]['bytes'] == nbytes_head(path, borders[i])
                      and r[0]['rchar'] == r[0]['bytes'] and r[0]['bytes'] < os.path.getsize(path))
                out[f'{ds} {flag}'] = (same, rd, len(b))
            dl.VAL_ONLY = True
            try:
                ett_ds(syn, ds, 'test')
                out[f'{ds} test refused'] = False
            except RuntimeError:
                out[f'{ds} test refused'] = True
            dl.VAL_ONLY_ROOT = None                                    # correction 2 (CE-02): no root -> refused before the open
            try:
                ett_ds(syn, ds, 'val')
                out[f'{ds} unset root refused'] = False
            except RuntimeError as e:
                out[f'{ds} unset root refused'] = 'nothing opened' in str(e)
            dl.VAL_ONLY_ROOT = os.path.realpath(syn)
        ok = all((v is True) or (isinstance(v, tuple) and v[0] and v[1]) for v in out.values())
        rec('d1 VAL_ONLY reading = the full-file path on synthetic files (train / val), test refused, bytes = rchar', ok, str(out))
        # d2: real files, VAL_ONLY only
        out = {}
        dl.VAL_ONLY = True
        dl.VAL_ONLY_ROOT = os.path.realpath(ETTDATA)
        for ds, exp in REAL.items():
            path = os.path.realpath(os.path.join(ETTDATA, f'{ds}.csv'))
            for flag, (rows, d0, d1, nwin) in exp.items():
                n0 = len(dl.READS)
                b = ett_ds(ETTDATA, ds, flag)
                r = dl.READS[n0:]
                okk = (len(r) == 1 and r[0]['path'] == path and r[0]['rows'] == rows and r[0]['first_date'] == d0 and r[0]['last_date'] == d1
                       and r[0]['rchar'] == r[0]['bytes'] and r[0]['bytes'] < os.path.getsize(path) and len(b) == nwin
                       and r[0]['bytes'] == REG_BYTES[ds][flag])                        # correction 2 (CE-02): the registered bytes
                out[f'{ds} {flag}'] = (okk, r[0]['bytes'] if r else None, len(b))
        rec('d2 real ETT files through VAL_ONLY only: rows / dates / bytes < size / rchar = bytes = the registered bytes / windows',
            all(v[0] for v in out.values()),
            str(out))
    finally:
        dl.VAL_ONLY, dl.VAL_ONLY_ROOT = old, old_root


if __name__ == '__main__':
    main()
