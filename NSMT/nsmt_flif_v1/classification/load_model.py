from timm.models import create_model, load_checkpoint
import os
import torch

from model import myModel
# nsmt_flif_v1: `from ab4 import myModelAB4` dropped (the ab4 ablation model is not copied; ECG/ab4.py keeps it)

def _neo_kwargs(args):
    """nsmt_flif_v1: neocortex-neuron options (defaults = the ECG model of nsmt_base/classification/ECG)."""
    return dict(neo_neuron=getattr(args, 'neo_neuron', 'sj_lif'), neo_where=getattr(args, 'neo_where', 'both'),
                neo_alpha=getattr(args, 'neo_alpha', 0.5), fde_method=getattr(args, 'fde_method', 'pred'),
                fde_step=getattr(args, 'fde_step', 1.0), fde_memory=getattr(args, 'fde_memory', 0),
                hippo_only=getattr(args, 'hippo_only', False),
                neo_bidir=getattr(args, 'neo_bidir', False),                                        # stage 6
                in_channels=getattr(args, 'num_channels', 1), hippo_ssa=getattr(args, 'hippo_ssa', False),   # stage 9
                hippo_T=getattr(args, 'hippo_T', 0), pop_soma_init=getattr(args, 'pop_soma_init', None),
                hippo_xattn=getattr(args, 'hippo_xattn', False), pos_emb=getattr(args, 'pos_emb', False),   # MODI 2026-10-21
                ssa_pe=int(getattr(args, 'ssa_pe', 1)), attn_bn=getattr(args, 'attn_bn', False),
                attn_score=getattr(args, 'attn_score', 'dot'),                                      # MODI 2026-11-18
                pop_taus=tuple(float(t) for t in str(getattr(args, 'pop_taus', '4,8,16,32')).split(',')),
                tau_calib=getattr(args, 'tau_calib', True),                                         # MODI 2026-10-23 (popk streams)
                neuron_all=getattr(args, 'neuron_all', 'sj_lif'),                                   # MODI 2026-10-29
                neo_reset=getattr(args, 'neo_reset', 'spikede'),                                   # MODI 2026-10-31
                stream_rev=getattr(args, 'stream_rev', False), neo_stream_fuse=getattr(args, 'neo_stream_fuse', 'none'),   # MODI 2026-10-24
                hippo_xattn_mode=getattr(args, 'hippo_xattn_mode', 'replace'), neo_grad=float(getattr(args, 'neo_grad', 0.5)),   # MODI 2026-10-26
                neo_memoryless=getattr(args, 'neo_memoryless', False),
                neo_query_u0=int(getattr(args, 'neo_query_u0', 0) or 0),                          # MODI 2026-12-10 (condition U)
                neo_late_fuse=int(getattr(args, 'neo_late_fuse', 0) or 0),                        # MODI 2026-12-15 (late additive fusion)
                neo_qpos=int(getattr(args, 'neo_qpos', 0) or 0),                                  # MODI 2026-12-15 (position-only control)
                neo_mtq=getattr(args, 'neo_mtq', 'none') or 'none',                               # MODI 2026-12-21 (multi-timescale query)
                neo_mcal=int(getattr(args, 'neo_mcal', 0) or 0),                                  # MODI 2026-12-23 (qa27 M_cal)
                neo_key_neo=getattr(args, 'neo_key_neo', 0),                                      # MODI 2026-12-23 (qa29 X1, QKs; raw: model checks int 0 / 1)
                neo_qform=getattr(args, 'neo_qform', 'none') or 'none',                           # MODI 2026-12-23 (qa31 Q0 / Q1 / Q2)
                neo_key_mem=getattr(args, 'neo_key_mem', 'none') or 'none',                       # MODI 2026-12-24 (qa32 K_m / K_ms)
                attn_causal=int(getattr(args, 'attn_causal', 0) or 0),                           # MODI 2026-12-24 (qa33 causal mask)
                neo_dend=getattr(args, 'neo_dend', 'none') or 'none',                             # MODI 2026-12-24 (qa35 S2 / S2q)
                neo_qrank=getattr(args, 'neo_qrank', 0),                                          # MODI 2026-12-29 (qa40; raw: the model checks the int)
                rr_mode=getattr(args, 'rr_mode', 'none') or 'none', rr_r=int(getattr(args, 'rr_r', 1)),   # MODI 2026-12-27 (qa36)
                rr_alpha=float(getattr(args, 'rr_alpha', 0.25)),
                prefix_tokens=int(getattr(args, 'prefix_tokens', 0) or 0),                        # MODI 2026-12-15 (qa17 / E18: set by
                prefix_attn=int(getattr(args, 'prefix_attn', 0) or 0),                            # train_forecast.py from --prefix_len)
                neo_init=getattr(args, 'neo_init', 'zero') or 'zero',                              # MODI 2026-12-11 (first-token fill)
                neo_from_hippo=int(getattr(args, 'neo_from_hippo', 0) or 0),                       # MODI 2026-12-11 (idea A)
                neo_kd_w=float(getattr(args, 'neo_kd_w', 0.) or 0.), neo_kd_rank=int(getattr(args, 'neo_kd_rank', 0) or 0),   # idea B
                neo_kd_drop=float(getattr(args, 'neo_kd_drop', 0.1)),
                neo_tau_eps=getattr(args, 'neo_tau_eps', 'none') or 'none',                        # MODI 2026-12-13 (item 1: tau + tanh(eps))
                neo_trep=int(getattr(args, 'neo_trep', 0) or 0),                                   # MODI 2026-12-13 (item 7: T = N ablation)
                attn_scale_mult=float(getattr(args, 'attn_scale_mult', 1.0) or 1.0),               # MODI 2026-12-13 (item 6: attention scale)
                neo_shuffle=getattr(args, 'neo_shuffle', False),                                   # MODI 2026-11-02
                neo_shuffle_fixed=int(getattr(args, 'neo_shuffle_fixed', -1)),                      # MODI 2026-12-28 (qa37)
                aux_shift=int(getattr(args, 'aux_shift', 0)),                                      # MODI 2026-11-20 (aux-target memory check)
                head_pool=getattr(args, 'head_pool', 'mean'),                                      # MODI 2026-11-04 (H2)
                cls_head_dropout=float(getattr(args, 'cls_head_dropout', 0.0) or 0.0),            # MODI 2026-12-10 (MIT-BIH recipe)
                token_step=int(getattr(args, 'token_step', 0) or 0),                               # MODI 2026-11-26 (Sleep-EDF)
                token_pad=int(getattr(args, 'token_pad', 0) or 0),                                 # MODI 2026-11-29 (patch x stride grid)
                token_lpad=int(getattr(args, 'token_lpad', 0) or 0),                               # MODI 2026-12-13 (item 6: wider context)
                neo_readout=getattr(args, 'neo_readout', 'spike'), aux_past=getattr(args, 'aux_past', 'none'),   # MODI 2026-11-27
                neo_bidir_merge=getattr(args, 'neo_bidir_merge', 'none'), neo_learn_tau=int(getattr(args, 'neo_learn_tau', 0)),   # MODI 2026-11-30
                neo_dh=int(getattr(args, 'neo_dh', 0) or 0), neo_sel_q=float(getattr(args, 'neo_sel_q', 0.5)),     # MODI 2026-12-02 (neuron swap)
                dh_tau_init=getattr(args, 'dh_tau_init', 'official') or 'official',                   # MODI 2026-12-02 (dhtau)
                neo_sel_stat=getattr(args, 'neo_sel_stat', 'pearson'), neo_sel_axis=getattr(args, 'neo_sel_axis', 'shared'),
                res_mode=getattr(args, 'res_mode', 'iand'), neo_res=getattr(args, 'neo_res', 'none'),   # MODI 2026-11-08 (membrane shortcut)
                neo_band=getattr(args, 'neo_band', 'none'),                                         # MODI 2026-11-13 (frequency bands)
                neo_pop=getattr(args, 'neo_pop', 'soma'),                                           # MODI 2026-11-13 (STFT test)
                neo_current=int(getattr(args, 'neo_current', 0)), neo_current_init=float(getattr(args, 'neo_current_init', 1.0)),   # MODI 2026-11-21 (4-2)
                hippo_attn=int(getattr(args, 'hippo_attn', 1)),
                token_shuffle=getattr(args, 'token_shuffle', False), shuffle_seed=int(getattr(args, 'seed', 0)))   # MODI 2026-10-28


def load_mymodel(args, train=True):
    if train:
        model = create_model(
                'mymodel',
                pretrained=False,
                pretrained_cfg=None,
                pretrained_cfg_overlay=None,
                drop_rate=0.,
                drop_path_rate=0.,
                drop_block_rate=None,
                keep_ratio = args.keep_ratio,
                gating=args.gating,
                train_mode='training',
                data_patch_size=args.patch_size,
                embed_dim=args.embed_dim,
                num_heads=args.num_heads,
                num_classes=args.num_classes,
                num_channels=args.num_channels,
                seq_len=args.seq_len,
                qkv_bias=False, 
                mlp_ratios=args.mlp_ratios,
                depths=args.num_layers, 
                sr_ratios=1,
                time_num_layers=args.time_num_layers,
                bias=args.bias, 
                tau=args.tau,
                spk_encoding=args.spk_encoding,
                roll_mode=getattr(args, 'roll_mode', 'none'),
                neo_recurrent=getattr(args, 'neo_recurrent', False),
                neo_exact=(not getattr(args, 'neo_legacy', False)),
                neo_rec_gate=getattr(args, 'neo_rec_gate', False),
                no_neo=getattr(args, 'no_neo', False),
                neo_tau=getattr(args, 'neo_tau', 2.0),
                **_neo_kwargs(args),                               # nsmt_flif_v1
            )
    else:
        saved_model_path = os.path.join(args.save_result_path, "model_state", f"best+model.pt")
        model = create_model(
            'mymodel',
            pretrained=False,
            pretrained_cfg=None,
            pretrained_cfg_overlay=None,
            checkpoint_path=saved_model_path,
            drop_rate=0.,
            keep_ratio = args.keep_ratio,
            drop_path_rate=0.,
            drop_block_rate=None,
            gating=args.gating,
            train_mode='training',
            num_classes=args.num_classes,
            num_channels=args.num_channels,
            seq_len=args.seq_len,
            data_patch_size=args.patch_size,
            embed_dim=args.embed_dim,
            num_heads=args.num_heads,
            qkv_bias=False, 
            mlp_ratios=args.mlp_ratios,
            depths=args.num_layers, 
            sr_ratios=1,
            time_num_layers=args.time_num_layers,
            bias=args.bias, 
            tau=args.tau,
            spk_encoding=args.spk_encoding,
            roll_mode=getattr(args, 'roll_mode', 'none'),
                neo_recurrent=getattr(args, 'neo_recurrent', False),
                neo_exact=(not getattr(args, 'neo_legacy', False)),
                neo_rec_gate=getattr(args, 'neo_rec_gate', False),
                no_neo=getattr(args, 'no_neo', False),
                neo_tau=getattr(args, 'neo_tau', 2.0),
                **_neo_kwargs(args),                               # nsmt_flif_v1
        )

        model = model.to(args.device)
        model.train_mode = 'testing'
        # model.init_testing()
        print(f"{args.model} was successfully loaded. (epoch = {args.saved_epoch[-1]:03d})")
    
    # MODI 2026-12-23 (qa30) -- --neo_linrec 1: exact linear recurrence of every population neuron (fail-closed); 0 = unchanged
    if int(getattr(args, 'neo_linrec', 0) or 0):
        from neurons import enable_linrec
        _lr = enable_linrec(model)
        print(f'neo_linrec on: {len(_lr)} population neurons ({", ".join(_lr)})', flush=True)
    # MODI 2026-12-23 (qa30) -- end
    return model

# def load_spikformer(args, train=True):
#     model = Spikformer(
#             drop_rate=0.,
#             drop_path_rate=0.,
#             drop_block_rate=None,
#             num_classes=args.num_classes,
#             num_channels=args.num_channels,
#             seq_len=args.seq_len,
#             patch_size=args.patch_size,
#             embed_dim=args.embed_dim,
#             num_heads=args.num_heads,
#             qkv_bias=False, 
#             mlp_ratios=args.mlp_ratios,
#             depths=args.num_layers, 
#             sr_ratios=1,
#             c_in=args.c_in,
#             bias=args.bias, 
#             tau=args.tau,
#             spk_encoding=args.spk_encoding,
#             roll_mode=getattr(args, 'roll_mode', 'none'),
#             neo_recurrent=getattr(args, 'neo_recurrent', False),
#             neo_rec_gate=getattr(args, 'neo_rec_gate', False),
#             no_neo=getattr(args, 'no_neo', False),
#             neo_tau=getattr(args, 'neo_tau', 2.0),
#         )
#     if not train:
#         saved_model_path = os.path.join(args.save_result_path, "model_state", f"best+model.pt")
#         model.load_state_dict(torch.load(saved_model_path))
#         model = model.to(args.device)
        
#         print(f"{args.model} was successfully loaded. (epoch = {args.saved_epoch[-1]:03d})")
        
#     return model
        
def load_neo_mixer(args, train=True):
    """stage 7: the attention-free, T = N aligned model (neo_mixer.NeoMixer)."""
    from neo_mixer import NeoMixer
    model = NeoMixer(seq_len=args.seq_len, data_patch_size=args.patch_size, embed_dim=args.embed_dim, num_classes=args.num_classes,
                     depths=args.num_layers, mlp_ratios=args.mlp_ratios, mixer=getattr(args, 'mixer', 'pop_flif'),
                     mixer_bidir=getattr(args, 'mixer_bidir', False), mixer_layers=args.time_num_layers,
                     neo_tau=getattr(args, 'neo_tau', 2.0), neo_alpha=getattr(args, 'neo_alpha', 0.5),
                     fde_method=getattr(args, 'fde_method', 'pred'), fde_step=getattr(args, 'fde_step', 1.0),
                     fde_memory=getattr(args, 'fde_memory', 0),
                     pop_taus=tuple(float(t) for t in str(getattr(args, 'pop_taus', '4,8,16,32')).split(',')),
                     bias=args.bias, tau=args.tau, train_mode='training',
                     in_channels=getattr(args, 'num_channels', 1), pop_soma_init=getattr(args, 'pop_soma_init', None),   # stage 9
                     pos_emb=getattr(args, 'pos_emb', False),                                                          # MODI 2026-10-21
                     neuron_scope=getattr(args, 'neuron_scope', 'mixer'),                                              # MODI 2026-10-29
                     neo_reset=getattr(args, 'neo_reset', 'spikede'),                                                  # MODI 2026-10-31
                     mixer_comb=getattr(args, 'mixer_comb', 'or'), heads=args.num_heads, tau_calib=getattr(args, 'tau_calib', True),
                     token_shuffle=getattr(args, 'token_shuffle', False), shuffle_seed=int(getattr(args, 'seed', 0)))   # MODI 2026-10-28
    if not train:
        saved_model_path = os.path.join(args.save_result_path, "model_state", "best+model.pt")
        model.load_state_dict(torch.load(saved_model_path, map_location='cpu'))
        model = model.to(args.device)
        model.train_mode = 'testing'
        print(f"{args.model} was successfully loaded. (epoch = {args.saved_epoch[-1]:03d})")
    return model


def load_stream_mixer(args, train=True):
    """MODI 2026-10-21: soma-less population as K separate streams merged in the head (stream_mixer.StreamMixer)."""
    from stream_mixer import StreamMixer
    model = StreamMixer(seq_len=args.seq_len, data_patch_size=args.patch_size, embed_dim=args.embed_dim, num_classes=args.num_classes,
                        depths=args.num_layers, mlp_ratios=args.mlp_ratios, mixer=getattr(args, 'mixer', 'popk_flif'),
                        mixer_bidir=getattr(args, 'mixer_bidir', True), mixer_layers=args.time_num_layers,
                        neo_alpha=getattr(args, 'neo_alpha', 0.5),
                        pop_taus=tuple(float(t) for t in str(getattr(args, 'pop_taus', '4,8,16,32')).split(',')),
                        bias=args.bias, tau=args.tau, train_mode='training', in_channels=getattr(args, 'num_channels', 1),
                        mixer_comb=getattr(args, 'mixer_comb', 'or'), heads=args.num_heads, tau_calib=getattr(args, 'tau_calib', True))
    if not train:
        model.load_state_dict(torch.load(os.path.join(args.save_result_path, 'model_state', 'best+model.pt'), map_location='cpu'))
        model = model.to(args.device); model.train_mode = 'testing'
    return model


LOAD_MODEL = {
    'myModel' : load_mymodel,
    'neoMixer' : load_neo_mixer,                                       # stage 7
    'streamMixer' : load_stream_mixer,                                 # MODI 2026-10-21 (popk)
    # 'Spikformer' : load_spikformer, 
}

# MODI 2026-12-23 (qa29 X1, Codex BB P2-4): --neo_key_neo (QKs) is a myModel option only. neoMixer / streamMixer do not read it, so a
#   direct CLI call with --neo_key_neo 1 would train an unchanged model under a run folder marked _nkey: they refuse it here, and every
#   model refuses a value other than 0 / 1 (myModel checks its own kwarg). 0 / absent (default): the same functions, unchanged.
def _qa29_key_neo_guard(f, name):
    def g(args, *a, **k):
        v = getattr(args, 'neo_key_neo', 0)
        if v is None:
            v = 0
        if type(v) is not int or v not in (0, 1):
            raise ValueError(f'neo_key_neo must be the int 0 or 1, got {v!r}')
        if v:
            raise NotImplementedError(f'neo_key_neo: myModel only (rd_pop_lif_spk), not {name}')
        return f(args, *a, **k)
    g.__name__, g.__doc__ = f.__name__, f.__doc__
    return g


for _k in ('neoMixer', 'streamMixer'):
    LOAD_MODEL[_k] = _qa29_key_neo_guard(LOAD_MODEL[_k], _k)

# MODI 2026-12-23 (qa30; BD P2-1) -- --neo_linrec 1 is defined for myModel only (load_mymodel switches the population neurons);
# the other loaders refuse it instead of ignoring it (with the flag 0 they are called unchanged)
def _refuse_linrec(fn):
    def load(args, train=True):
        if int(getattr(args, 'neo_linrec', 0) or 0):
            raise NotImplementedError(f'--neo_linrec 1: myModel only (not {fn.__name__})')
        return fn(args, train)
    load.__name__, load.__doc__, load.__wrapped__ = fn.__name__, fn.__doc__, fn
    return load


LOAD_MODEL = {k: (v if k == 'myModel' else _refuse_linrec(v)) for k, v in LOAD_MODEL.items()}
# MODI 2026-12-23 (qa30) -- end


# MODI 2026-12-23 (qa31 / E33) -- --neo_qform (Q0 / Q1 / Q2 query readout) is a myModel option only (the model builds and checks
# it); every other loader refuses a value other than 'none' instead of ignoring it. 'none' / absent (default): called unchanged.
def _refuse_qform(fn):
    def load(args, train=True):
        v = getattr(args, 'neo_qform', 'none') or 'none'
        if v != 'none':
            raise NotImplementedError(f'--neo_qform {v}: myModel only (not {fn.__name__})')
        return fn(args, train)
    load.__name__, load.__doc__, load.__wrapped__ = fn.__name__, fn.__doc__, fn
    return load


LOAD_MODEL = {k: (v if k == 'myModel' else _refuse_qform(v)) for k, v in LOAD_MODEL.items()}
# MODI 2026-12-23 (qa31) -- end


# MODI 2026-12-24 (qa32 / E34) -- --neo_key_mem (keys from the Neocortex membrane) is a myModel option only (the model builds and
# checks it); every other loader refuses a value other than 'none' instead of ignoring it. 'none' / absent (default): called unchanged.
def _refuse_key_mem(fn):
    def load(args, train=True):
        v = getattr(args, 'neo_key_mem', 'none') or 'none'
        if v != 'none':
            raise NotImplementedError(f'--neo_key_mem {v}: myModel only (not {fn.__name__})')
        if int(getattr(args, 'attn_causal', 0) or 0):                   # MODI 2026-12-24 (qa33): the causal mask, myModel only
            raise NotImplementedError(f'--attn_causal 1: myModel only (not {fn.__name__})')
        return fn(args, train)
    load.__name__, load.__doc__, load.__wrapped__ = fn.__name__, fn.__doc__, fn
    return load


LOAD_MODEL = {k: (v if k == 'myModel' else _refuse_key_mem(v)) for k, v in LOAD_MODEL.items()}
# MODI 2026-12-24 (qa32) -- end


# MODI 2026-12-24 (qa35) -- --neo_dend (the soma-free Neocortex) is a myModel option only (the model builds and checks it); every other
# loader refuses a value other than 'none' instead of ignoring it. 'none' / absent (default): called unchanged.
def _refuse_dend(fn):
    def load(args, train=True):
        v = getattr(args, 'neo_dend', 'none') or 'none'
        if v != 'none':
            raise NotImplementedError(f'--neo_dend {v}: myModel only (not {fn.__name__})')
        return fn(args, train)
    load.__name__, load.__doc__, load.__wrapped__ = fn.__name__, fn.__doc__, fn
    return load


LOAD_MODEL = {k: (v if k == 'myModel' else _refuse_dend(v)) for k, v in LOAD_MODEL.items()}
# MODI 2026-12-24 (qa35) -- end


# MODI 2026-12-29 (qa40 / E42) -- --neo_qrank (the low-rank membrane query) is a myModel option only (the model builds and checks it); every
# other loader refuses a value other than 0 instead of ignoring it. 0 / absent (default): called unchanged.
def _refuse_qrank(fn):
    def load(args, train=True):
        v = getattr(args, 'neo_qrank', 0) or 0
        if v:
            raise NotImplementedError(f'--neo_qrank {v}: myModel only (not {fn.__name__})')
        return fn(args, train)
    load.__name__, load.__doc__, load.__wrapped__ = fn.__name__, fn.__doc__, fn
    return load


LOAD_MODEL = {k: (v if k == 'myModel' else _refuse_qrank(v)) for k, v in LOAD_MODEL.items()}
# MODI 2026-12-29 (qa40) -- end
