from timm.models import create_model, load_checkpoint
import os
import torch

from model import myModel
from head_mem import enable_head_mem                                  # 2026-11-03 H1
from head_pool import enable_head_pool                                # 2026-11-03 head input forms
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
                pop_taus=tuple(float(t) for t in str(getattr(args, 'pop_taus', '4,8,16,32')).split(',')),
                tau_calib=getattr(args, 'tau_calib', True),                                         # MODI 2026-10-23 (popk streams)
                stream_rev=getattr(args, 'stream_rev', False), neo_stream_fuse=getattr(args, 'neo_stream_fuse', 'none'),   # MODI 2026-10-24
                ms_shortcut=getattr(args, 'ms_shortcut', False),                                   # 2026-11-08 membrane shortcut
                **({'neuron_all': args.neuron_all} if getattr(args, 'neuron_all', 'sj_lif') != 'sj_lif' else {}),   # 2026-11-18 (default call unchanged)
                **_token_variants(args))                                                             # 2026-12-01 (default: none)


def _token_variants(args):
    """2026-12-01 (Sleep-EDF SpkMixer order test): token step and classification readout, passed only when not the default."""
    kw = {}
    if int(getattr(args, 'token_step', 0) or 0) > 0:
        kw['token_step'] = int(args.token_step)
    if getattr(args, 'cls_read', 'mean') != 'mean':
        kw['cls_read'] = args.cls_read
    return kw


def _check_ms(args):
    """2026-11-08 membrane shortcut, fail closed: --ms_shortcut is for myModel, --connect_f MS for spkMixer, neither with the head tests."""
    ms, cf = getattr(args, 'ms_shortcut', False), str(getattr(args, 'connect_f', 'IAND')).upper() == 'MS'
    if ms and args.model != 'myModel':
        raise ValueError('--ms_shortcut is for myModel --hippo_ssa; spkMixer uses --connect_f MS')
    if cf and args.model != 'spkMixer':
        raise ValueError('--connect_f MS is for spkMixer; myModel --hippo_ssa uses --ms_shortcut')
    if (ms or cf) and (getattr(args, 'head_mem', False) or getattr(args, 'head_pool', 'none') != 'none'):
        raise NotImplementedError('the membrane shortcut is not combined with --head_mem / --head_pool')


def _check_pn(args):
    """2026-11-18 (neuron implementation / placement), fail closed: --neuron_all is for myModel --hippo_ssa, --spk_neuron_scope for spkMixer."""
    if getattr(args, 'neuron_all', 'sj_lif') != 'sj_lif' and args.model != 'myModel':
        raise ValueError('--neuron_all is for myModel --hippo_ssa (the SpkMixer chooses its neuron with --mixer)')
    if getattr(args, 'spk_neuron_scope', 'all') != 'all' and args.model != 'spkMixer':
        raise ValueError('--spk_neuron_scope is for spkMixer')
    if getattr(args, 'neuron_all', 'sj_lif') != 'sj_lif' and (getattr(args, 'head_mem', False) or getattr(args, 'head_pool', 'none') != 'none'):
        raise NotImplementedError('--neuron_all is not combined with --head_mem / --head_pool')


def load_mymodel(args, train=True):
    _check_ms(args)
    _check_pn(args)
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
        if getattr(args, 'head_mem', False):                          # 2026-11-03 H1 (head_mem.py)
            enable_head_mem(model)
        if getattr(args, 'head_pool', 'none') != 'none':              # 2026-11-03 head input forms (head_pool.py)
            enable_head_pool(model, args.head_pool)
    else:
        saved_model_path = os.path.join(args.save_result_path, "model_state", f"best+model.pt")
        model = create_model(
            'mymodel',
            pretrained=False,
            pretrained_cfg=None,
            pretrained_cfg_overlay=None,
            checkpoint_path=(None if (getattr(args, 'head_mem', False) or getattr(args, 'head_pool', 'none') != 'none')
                             else saved_model_path),                    # 2026-11-03 H1 / head input forms: loaded below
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
        if getattr(args, 'head_mem', False):                          # 2026-11-03 H1: the membrane term exists before the weights load
            enable_head_mem(model)
        if getattr(args, 'head_pool', 'none') != 'none':              # 2026-11-03 head input forms: likewise
            enable_head_pool(model, args.head_pool)
        if getattr(args, 'head_mem', False) or getattr(args, 'head_pool', 'none') != 'none':
            model.load_state_dict(torch.load(saved_model_path, map_location='cpu'))

        model = model.to(args.device)
        model.train_mode = 'testing'
        # model.init_testing()
        print(f"{args.model} was successfully loaded. (epoch = {args.saved_epoch[-1]:03d})")
    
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
    _check_pn(args)                                                   # 2026-11-18: fail closed on the new flags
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
                     mixer_comb=getattr(args, 'mixer_comb', 'or'), heads=args.num_heads, tau_calib=getattr(args, 'tau_calib', True))
    if not train:
        saved_model_path = os.path.join(args.save_result_path, "model_state", "best+model.pt")
        model.load_state_dict(torch.load(saved_model_path, map_location='cpu'))
        model = model.to(args.device)
        model.train_mode = 'testing'
        print(f"{args.model} was successfully loaded. (epoch = {args.saved_epoch[-1]:03d})")
    return model


def _mixer_variants(args):
    """2026-11-17 (mixer variants): only the options that differ from the default are passed, so the default call is unchanged."""
    kw = {}
    if getattr(args, 'spk_mixpool', 'none') != 'none':
        kw['mix_pool'] = args.spk_mixpool
    if getattr(args, 'mixer_ms', False):
        kw['mixer_ms'] = True
    if getattr(args, 'mixer_reset', 'spikede') != 'spikede':
        kw['mixer_reset'] = args.mixer_reset
    if getattr(args, 'spk_neuron_scope', 'all') != 'all':             # 2026-11-18 neuron placement
        kw['neuron_scope'] = args.spk_neuron_scope
    if getattr(args, 'mixer_share', False):                           # 2026-11-27 shared directional stacks
        kw['mixer_share'] = True
    if getattr(args, 'token_memory', 'on') != 'on':                    # 2026-11-27 memoryless control
        kw['token_memory'] = args.token_memory
    if getattr(args, 'token_shuffle', False):                         # 2026-11-28 order-only control (seed = the run seed)
        kw['token_shuffle'] = True
        kw['token_shuffle_seed'] = int(args.seed)
    kw.update(_token_variants(args))                                  # 2026-12-01 token step / last-token readout
    return kw


def load_spk_mixer(args, train=True):
    """2026-10-29 (PROJECT_LOG, exp/f-lif-pop-v3): Spikformer-style model with the SSA replaced by the Neo-mixer and the chosen
    neuron in every layer (spk_mixer.SpkMixer). --hippo_T = repetition steps (0 -> 4, the Spikformer-style baseline's value)."""
    from spk_mixer import SpkMixer
    _check_ms(args)
    _check_pn(args)
    T_h = int(getattr(args, 'hippo_T', 0) or 0) or 4
    model = SpkMixer(seq_len=args.seq_len, data_patch_size=args.patch_size, embed_dim=args.embed_dim, num_classes=args.num_classes,
                     depths=args.num_layers, mlp_ratios=args.mlp_ratios, mixer=getattr(args, 'mixer', 'lif'),
                     mixer_layers=args.time_num_layers, T_h=T_h,
                     neo_tau=getattr(args, 'neo_tau', 2.0), neo_alpha=getattr(args, 'neo_alpha', 0.5),
                     fde_method=getattr(args, 'fde_method', 'pred'), fde_step=getattr(args, 'fde_step', 1.0),
                     fde_memory=getattr(args, 'fde_memory', 0),
                     pop_taus=tuple(float(t) for t in str(getattr(args, 'pop_taus', '4,8,16,32')).split(',')),
                     bias=args.bias, tau=args.tau, train_mode='training',
                     in_channels=getattr(args, 'num_channels', 1), pop_soma_init=getattr(args, 'pop_soma_init', None),
                     mixer_comb=getattr(args, 'mixer_comb', 'or'), connect_f=getattr(args, 'connect_f', 'IAND'),
                     tau_calib=getattr(args, 'tau_calib', True),
                     band=getattr(args, 'spk_band', 'none'), taxis=getattr(args, 'spk_taxis', 'rep'),   # 2026-11-16 STFT bands
                     gain_table=getattr(args, 'gain_table', None),
                     **_mixer_variants(args))                                                       # 2026-11-17 (defaults: none)
    if (getattr(args, 'spk_band', 'none') != 'none' or getattr(args, 'spk_taxis', 'rep') != 'rep' or _mixer_variants(args)) and \
            (getattr(args, 'head_mem', False) or getattr(args, 'head_pool', 'none') != 'none'):
        raise NotImplementedError('--spk_band / --spk_taxis are not implemented with the head tests')
    if getattr(args, 'head_mem', False):                              # 2026-11-03 H1 (head_mem.py)
        enable_head_mem(model)
    if getattr(args, 'head_pool', 'none') != 'none':                  # 2026-11-03 head input forms (head_pool.py)
        enable_head_pool(model, args.head_pool)
    if not train:
        saved_model_path = os.path.join(args.save_result_path, "model_state", "best+model.pt")
        model.load_state_dict(torch.load(saved_model_path, map_location='cpu'))
        model = model.to(args.device)
        model.train_mode = 'testing'
        print(f"{args.model} was successfully loaded. (epoch = {args.saved_epoch[-1]:03d})")
    return model


def load_stream_mixer(args, train=True):
    """MODI 2026-10-21: soma-less population as K separate streams merged in the head (stream_mixer.StreamMixer)."""
    _check_pn(args)                                                   # 2026-11-18: fail closed on the new flags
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
    'spkMixer' : load_spk_mixer,                                       # 2026-10-29 (exp/f-lif-pop-v3)
    # 'Spikformer' : load_spikformer, 
}