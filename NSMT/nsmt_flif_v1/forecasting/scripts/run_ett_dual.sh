#!/usr/bin/env bash
# MODI 2026-12-29 (qa40 / E42, low-rank membrane query; pre-registered in docs/MODI_PROJECT_LOG.md): rd_pop_lif_mem also takes the last
#   suffixes _qr16 / _qr32 / _qr64 (--neo_qrank r: the query projection of the reset-before soma membrane is two Linear layers D -> r -> D
#   without bias, then the same query BN and query LIF); rd_pop_lif_mem only (checked before python). The stdout name and the run folder
#   carry COND (folder _nqr<r>). Every other condition and command line: unchanged (check_qa40_cmd.py). env NW = the number of data loader
#   worker processes (--num_workers, appended only when set; RESULT gains nw=): a run-time setting, the batches and every logged value stay
#   the same (check_qa40_build.py part g). Every worker process starts one thread per CPU for about a second (torch.set_num_threads in a
#   forked worker rebuilds PyTorch's thread pool), five times per epoch here; NW=0 doubled the throughput of four busy GPUs. Unset: unchanged.
# MODI 2026-12-21 (qa22 / E24, multi-timescale query; user request 12-21 "multi-timescale query를 시도해보자"; pre-registered in
#   docs/MODI_PROJECT_LOG.md): rd_pop_lif_memd also takes the last suffixes _mtqm (--neo_mtq member: MQ-m, the query channels in K
#   contiguous blocks, block k = branch k state of the last Neocortex layer) and _mtqs (--neo_mtq soma: MQ-s, each unit's soma reads its
#   block branch only, the query stays the reset-before soma membrane); rd_pop_lif_memd only (checked before python). The stdout
#   name and the run folder carry COND (folder _mtqm / _mtqs). Every other condition: unchanged (check_qa22_cmd.sh).
# MODI 2026-12-17 (qa20 / E22; user decision 12-17: the original NSMT checkpoint protocol, option (b)): env PATIENCE given (a
#   positive integer) is checked before python; the stdout name, --tag and the run folder lookup gain _pat<P> (after every other
#   component); RESULT gains patience=<P> and the last-epoch weights' last_syn_energy_uJ= last_total_fft_uJ= last_total_direct_uJ=
#   last_syops_firing_rate= (from log/last/final+result.csv). Unset: unchanged (patience 10, no suffix, no new fields).
# MODI 2026-12-16 (qa18; user request 12-16 items 1 / 1': SpikF's temporal synchronization alone, for forecasting performance): env
#   SYNC=1 = --step_loss 1 (training loss = the mean of the T_h per-step L1 losses; evaluation unchanged). Checked before python:
#   SYNC is 1, flat head (HEAD unset), no PREFIX / AUXS, not with the aux / kd conditions. Set: stdout name, --tag and the run folder
#   lookup gain _sync (after every other component), RESULT gains sync=1. Unset: unchanged.
# MODI 2026-12-15 (qa17 / E18, bounded attention + prefix; user request 12-15 item 3; pre-registered in docs/MODI_PROJECT_LOG.md):
#   rd_pop_lif_memd also takes the last suffixes _lf (--neo_late_fuse 1: late additive fusion, queries from the current token's input
#   current, the Neocortex state added at the attention output) and _npos (--neo_memoryless --neo_qpos 1: the position-only control),
#   as run_mitbih4.sh (rd_pop_lif_memd only). Env PREFIX = --prefix_len (a whole number, needs SEQ set and > PREFIX) with PUSE =
#   --prefix_use (neo: the Neocortex reads the prefix then the recent window; none: the prefix is not read) and PMODE = --prefix_mode
#   (blank | shuffle, with PUSE=neo; unset = real). Set: stdout name, --tag and the run folder lookup gain _pf<PREFIX><PUSE> and
#   _<PMODE> (after every other component), RESULT gains prefix= puse= pmode=. Unset: unchanged.
# MODI 2026-12-13 (user requests 12-12 items 1, 5, 7; pre-registered in docs/MODI_PROJECT_LOG.md): rd_pop_lif_memd also takes the last
#   suffixes _tepsl / _tepsu (--neo_tau_eps layer / unit: branch time constants tau_k + tanh(eps), eps learnable from 0; WDX=1),
#   _ntrep (--neo_trep 4: every token alone, its input repeated 4 times, the last repeat's reset-before membrane is the query source)
#   and the idea-B combinations _kd_nml / _kd_nshuf / _kd_ntrep (--neo_kd_w KDW plus --neo_memoryless / --neo_shuffle / --neo_trep 4).
#   The stdout name and the run folder carry COND. Every other condition: unchanged.
# MODI 2026-12-11 (user requests 12-11 item 3, ideas A / B): rd_pop_lif_memd also takes a last suffix _fill (--neo_init first),
#   _hq (--neo_from_hippo 1) or _kd (--neo_kd_w KDW; env KDW required, a plain decimal > 0, WDX=1). KDW set: stdout name / --tag /
#   run folder lookup gain _kdw<KDW> (after _hwd), RESULT gains kdw=. Every other condition: unchanged.
# MODI 2026-12-10 (condition U, user request 12-10 item 6): the rd_* family also takes a last suffix _nqu (--neo_query_u0 1: no
#   Neocortex neuron / layer runs, the memd queries are q_bn(u0) with u0 = the Neocortex embedding input current), rd_pop_lif_memd_nqu
#   only (checked before python). The stdout name and the run folder carry COND (folder _nqu). Every other condition: unchanged.
# MODI 2026-12-05 (head weight decay, user decision 12-05 "body와 head의 weight decay를 따로 설정하고 전체 end-to-end 학습", head wd
#   candidates 0.3 / 1 / 3): env HWD = --head_wd <v> (weight decay of the flat head's weights only; body keeps WD). Checked before
#   python: a plain decimal >= 0 (no exponent, so always finite; 12-06), WDX=1, flat head (HEAD unset). Set: stdout name, --tag and the run folder lookup gain _hwd<HWD> (after every
#   other env component), RESULT gains hwd=. Unset: unchanged.
# MODI 2026-12-02 (S3 low-rank head, user request 12-02 "S3 low-rank head로 patch 8 실험해줘"): HEAD=lowrank with HRANK=<r> = --fc_head
#   lowrank --fc_head_dim r (forecast_wrap: Linear(N*D -> r) then Linear(r -> H), no nonlinearity, no bias). Checked before python:
#   HEAD mean | lowrank, HEAD=lowrank needs HRANK (a positive integer), HRANK only with HEAD=lowrank, no DROP. Set: stdout name, --tag
#   and the run folder lookup gain _hlowrank<r>, RESULT gains head=lowrank hrank=<r>. HEAD unset / HEAD=mean: unchanged.
# MODI 2026-12-02 (dhtau, user decision 12-02 "2. (나)": ETT DH with time constants matched to the token count): env DHTAU =
#   --dh_tau_init <br4-32|taum> (layers.DH_TAU_INITS) and env DHLR = --dh_lr <lr> (lr of the DH synapse weights / biases), rd_dh
#   conditions only, checked before python; set: stdout name, --tag and the run folder lookup gain _dti<DHTAU> / _dlr<DHLR> (after
#   _tlr), RESULT gains dhtau= / dhlr=. Unset, and every other condition: unchanged.
# MODI 2026-12-02 (Neocortex neuron swap, plan 1-snuggly-galaxy.md; user decisions 12-01 / 12-02): three more rd_* Neocortex neurons,
#   rd_dh_<memd> = official DH-SNN layers in the Neocortex (--neo_dh 1 on the pop LIF memd query model, DH tau lr 0.02 = --tau_lr 0.02;
#   memd readout only, no suffix), rd_selflif_<r> = memory+f-LIF (non-population SelectiveFLIF, q 0.5, pearson, shared, alpha 0.7),
#   rd_flif7_<r> = f-LIF alpha 0.7 (its q = 1 control). Env TAULR = --tau_lr for the _ltau conditions (the time constants' own lr,
#   no weight decay): checked before python (a number > 0, _ltau conditions only); set: stdout name, --tag and the run folder
#   lookup gain _tlr<TAULR> (after every other env component), RESULT gains taulr=. Unset, and every other condition: unchanged.
# MODI 2026-12-01 (order-blind head, user request 12-01 "head가 순서를 못 보게 하는 시험도 진행(m1 vs. m2)"): env HEAD=mean = --fc_head
#   mean (Linear(D -> H) on the token mean; the head cannot see the token order). Checked before python: HEAD unset or mean, not with DROP.
#   The stdout name, --tag and the run folder lookup gain _hmean (after every other env component), RESULT gains head=mean. Unset: unchanged.
# MODI 2026-11-30 (bidirectional Neocortex + learnable tau, user decision 11-30 "1. 둘 다 2. 평균, 합, 방향별 BN 후 합, 방향마다 채널 절반
#   concat, 채널별 gate"): the rd_* family also takes a last suffix _bd<mean|sum|bnsum|half|gate> (--neo_bidir_merge <m>: a second,
#   reverse-order Neocortex on the shared input projection, last-layer soma membranes merged into the query input; memd readout only)
#   or _ltau (--neo_learn_tau 1: every Neocortex neuron learns its time constants; needs WDX=1). The stdout name and the run folder
#   carry COND (folder _bd<m> / _ltau). Other conditions and the rd_* conditions without these suffixes: unchanged.
# MODI 2026-11-30 ((나): Neocortex time constants matched to the token step, user decision 11-30): env PT = the 4 population member
#   time constants (appends '--pop_taus PT'). Checked before python: population Neocortex conditions only, 4 comma-separated numbers
#   each > 1, not the default 4,8,16,32. Set: stdout name, --tag and the run folder lookup gain _pt<PT with - for ,> (after _tl),
#   RESULT gains pt=. Unset: unchanged.
# MODI 2026-11-29 (patch x stride grid, user request 11-29 "입력 96에서 적절한 patch 길이와 slide를 탐색해보자"): env STRIDE = the token
#   step S (appends '--token_step S --token_pad 1': step S with the end padding of one step, as the default patch // 2 path). Checked
#   before python: a positive integer <= the patch (PATCH, else the dataset value) and not patch / 2 (that is the default: leave STRIDE
#   unset). Set: stdout name, --tag and the run folder lookup gain _s<S> (after _p<P>), RESULT gains stride=. Unset: unchanged.
# MODI 2026-11-29 (Neocortex order / memory controls of the tuned pop LIF (na), user request 11-29): the rd_* family takes a last
#   suffix _nml (--neo_memoryless: every token runs through the Neocortex alone, no state crosses tokens) or _nshuf (--neo_shuffle:
#   the Neocortex reads the tokens in a random order per sample in training, the fixed default_rng(0) order in evaluation, outputs
#   put back): rd_<n>_<spk|mem|memd>[_acc][_nml|_nshuf]. Other conditions and the rd_* conditions without the suffix: unchanged.
# MODI 2026-11-29 (ETT tuning of pop LIF (na), user decisions 11-29; plan 1-snuggly-galaxy.md): env EMB (-emb), PATCH (--patch_size,
#   token step = patch / 2) and TL (--time_layers = Neocortex layers) override the dataset values above (appended after them;
#   argparse keeps the last). Checked before python: EMB >= 8 and a multiple of the dataset's -nh, PATCH even 2-48, TL 1-6.
#   Set values go into the stdout name, --tag and the run folder lookup (_e<EMB>_p<PATCH>_tl<TL> after _b / _w) and RESULT gains
#   emb= / patch= / tl=. Unset: command line, folder lookup and RESULT unchanged.
# MODI 2026-11-24 (fix): the run folder lookup after training always carries the lr: +lr+<LR>+, or +lr+<the dataset's -lr
#   above>+ when LR is unset. Before, with LR unset the pattern had no lr, matched the folders of every lr with the same tag
#   (range-2 search: LR=0.00025 / 0.001 runs next to the default-lr run) and took the newest; 5 finished default-lr runs got a
#   SKIP line (docs/MODI_PROJECT_LOG.md 2026-11-24). Command line, folders and RESULT line unchanged.
# MODI 2026-11-23 (hyperparameter range 2, user decision 11-23): env BS = batch size (appends '-bs $BS' after the dataset flags,
#   argparse keeps the last; unset = 64) and WU = lr warmup in epochs, 0 < WU <= 1 (appends '--lr_warmup $WU': linear from lr / W to
#   lr over the first W = round(WU x steps per epoch) optimizer steps; unset = none). When set, the folder tag becomes
#   <COND>_b<BS>_w<WU> (so runs that differ only in BS / WU never share a folder), the run folder gains _wu<WU> and RESULT gains
#   bs= / wu=. Unset: command line, folder and RESULT unchanged.
# MODI 2026-11-23 (fix, same day): the stdout file name now carries BS / WU / LR (ett_..._<COND>_b<BS>_w<WU>_lr<LR>_seed...). Before,
#   two concurrent runs of one model / cell / seed that differed only in these wrote the same stdout file (the first range-2 launch,
#   stopped after 3 minutes). Unset: the name is unchanged.
# MODI 2026-11-21 (4-2 coupling placement, user decision 11-20 "(가) + (나)"): + nsmt4q_pop_<lif|flif>_msn_sde_nc = the base with
#   --neo_current 1 ((가): Neocortex output x learned per-channel alpha into the hippocampus embedding neuron's input current,
#   attention kept) and nsmt4q_pop_<lif|flif>_msn_sde_ncna = + --hippo_attn 0 ((나): no hippocampus attention; the Neocortex is the
#   only token-mixing path). Run folder suffixes _nc / _nc_noattn. Everything else unchanged.
# MODI 2026-11-21 (hyperparameter range 1 adopted by its pre-registered rule; docs/MODI_PROJECT_LOG.md 2026-11-21 01:21 KST): the
#   defaults are now WDX=1 (--wd_exclude_1d 1) and VPE=4 (--val_per_epoch 4). WDX=0 VPE=1 restores the command line of the runs
#   before 11-21 exactly (add PE=1 for the one before 11-20). RESULT always carries wdx= / vpe=. Any other value stops before python.
# MODI 2026-11-20 (hyperparameter range 1): env WDX=1 appends --wd_exclude_1d 1 (no weight decay on the BatchNorm
#   weights / biases), VPE=K (2-9) appends --val_per_epoch K (K validations per epoch for the best checkpoint / early stopping);
#   the run folder gains _wdx / _vpe<K>, RESULT gains wdx= / vpe=. Unset: unchanged.
# MODI 2026-11-20 (aux-target memory check, user decision 11-20): + nsmt4q_pop_<lif|flif>_msn_sde_{nomem,nshuf}_auxf = the _sde_auxf model
#   with --neo_memoryless (every token through the Neocortex alone) / --neo_shuffle (shuffled token order); env AUXS = nonzero integer s (_auxf conditions only) appends
#   --aux_shift=s (aux target of token i = token i - s), the run folder ends in _auxs<s> and RESULT gains auxs=. Unset: unchanged.
# MODI 2026-11-20 (user decision 11-20 "Positional encoding을 OFF하는 것을 default로 하자"): the default is now PE=0 -- no
#   relative position bias ('--ssa_pe 0', run folder suffix _nope). PE=1 restores the bias: the command line of the runs before
#   11-20 exactly. RESULT always carries pe=0 / pe=1. Any other value stops before python.
# MODI 2026-11-19 (positional encoding off, user request 11-19): env PE=0 appends '--ssa_pe 0' (no relative position bias in the
#   attention; the run folder gets the suffix _nope) and RESULT gains pe=0. Unset: command line and RESULT unchanged. Only 0 is accepted.
# MODI 2026-11-19 (full-signal aux, user request 11-19): + nsmt4q_pop_<lif|flif>_{msn,msn_sde}_auxf = the _aux conditions with the
#   raw patches as the reconstruction target (--keep_ratio 0), same alpha.
# MODI 2026-11-19 (overfitting test): env WD = weight decay (--weight_decay, unset = 0.06 as before) and DROP = head dropout
#   (--head_dropout, appended only when set); RESULT gains wd= / drop= only when set. Unset: command line and RESULT unchanged.
# MODI 2026-11-19 (aux loss, user request 11-19): + nsmt4q_pop_<lif|flif>_{msn,msn_sde}_aux = the msn base (spikingjelly hippocampus) /
#   the all-SpikeDE msn base with NSMT's reconstruction loss (--aux_alpha, --keep_ratio as run_ett.sh: ETTh2 0.8 / 0.3, ETTm2 0.5 / 0.25).
# MODI 2026-11-18 (SpikeDE-basis comparison, user decision 11-18 "(가)"): + nsmt4q_pop_<lif|flif>_msn_sde = the msn base with
#   --neuron_all lif (every spikingjelly LIF of the hippocampus -> SpikeDE LIF; the Neocortex keeps its SpikeDE population neuron).
# MODI 2026-11-18 (long-input lr test): env LR = learning rate (unset = the dataset default above, every earlier run; the command
#   line, folder glob and RESULT line are then unchanged). Set: '-lr $LR' is appended after the dataset flags (argparse keeps the
#   last), the run folder is found with '+epoch+E+lr+$LR+' (LR must be written as Python prints the float, e.g. 0.0001, 0.00025,
#   5e-05; otherwise no folder matches and the run is a SKIP), and RESULT gains lr=.
# MODI 2026-11-18 (coupling attention test): + nsmt4q_pop_<lif|flif>_msn_xl = the msn base with --attn_score xnor_log (XNOR + Log-PE).
# MODI 2026-11-16 (input-length test): env SEQ = input length (--seq_len, default 96 = every earlier run; RESULT gains seq_len=);
# + nsmt4q_pop_<lif|flif>_msn_{nomem,nshuf} = the msn base model with --neo_memoryless (every token alone, no state crosses
# tokens) / --neo_shuffle (the Neocortex reads the tokens in a shuffled order, outputs put back): the controls of the T = N memory.
# MODI 2026-11-13 (STFT test): + nsmt4q_pop_<lif|flif>_msn_{stft,fire_stft,fire_same} = msn with the STFT bands as member inputs:
# stft = (na) soma population, tau 4-32; fire_stft = (ga) no soma, 4 independent members with tau 2 (OR); fire_same = (ga) with the unsplit signal.
# MODI 2026-11-13 (frequency bands): + nsmt4q_pop_<lif|flif>_msn_{freq,same,rev} = the Neocortex-MS query population (msn) with
# --neo_band freq (DCT bands, lowest -> slowest member) / same (unsplit signal, 4 separate embeddings) / rev (lowest -> fastest).
# MODI 2026-11-08 (membrane shortcut): + nsmt4q_pop_<lif|flif>_{msh,msn,mshn} = the query population with --res_mode ms (hippocampus),
# --neo_res ms (Neocortex) or both; everything else unchanged.
# MODI 2026-11-04 (head test H6): + nsmt4q_pop_<lif|flif>_h6 = the query population with the H6 head (linear shortcut + small head,
# --fc_head h6 --fc_head_dim 8; final+result.csv adds mse_lin / mae_lin = the shortcut alone); everything else unchanged.
# run_ett_dual.sh (MODI 2026-10-29, dual-path batch): copy of run_ett_mixer.sh with only the dual-path conditions -- B form
#   spkneo_<lif|flif|pop_lif|pop_flif> (+ spkneo_lif_nomem) and [NSMT hippocampus T=4] nsmt4_<...> (+ nsmt4_lif_nomem), MODI 2026-10-30 + nsmt4q_<...> (neocortex query), the same
#   flags as classification/scripts/run_rhythm_addneo.sh (forecast_wrap.Forecaster kind 'dual'); everything else unchanged.
# MODI 2026-10-27 (generalization batch): one ETT forecasting run of a CinC model of nsmt_flif_v1/classification
# (Spikformer-style SSA or the Neo-mixer), trained by classification/train_forecast.py (classification/forecast_wrap.py:
# window normalisation, channel-independent rows, the model body, flat Linear(N*D -> H) head). Outputs go to this task folder.
# Hyperparameters per dataset = the paper's Table 13 values used by run_ett.sh (patch, emb, heads, mlp, M = mixer layers, lr,
# batch, epochs); the early-stopping patience is 10 and the best-validation weights are tested (stage-2 protocol); both are
# the same for every condition. Plain L1 loss (no model here has the auxiliary decoder).
# usage: COND=<cond> run_ett_mixer.sh <DS: ETTh1|ETTh2|ETTm1|ETTm2> <PL> <seed> <gpu>
#   COND: spk_ssa | mix_<lif|flif|pop_lif|pop_flif>_bidir (OR fusion) | mixlinmx_<lif|flif|pop_lif|pop_flif> (charge-difference fusion)
#         | mixall_<lif|flif|pop_lif|pop_flif>_bidir (OR fusion, the same neuron in every layer; MODI 2026-10-29)
#         | mixlb_<flif|pop_lif|pop_flif>_bidir (spikeDE LIF outside the mixer) | spkall_<n> (Spikformer-style, n everywhere)
#   env:  SUITE EPOCHS PATIENCE (10) RES LOG PY THREADS
set -u
DS=${1:?}; PL=${2:?}; S=${3:?}; GPU=${4:?}
W="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # task root (nsmt_flif_v1/forecasting)
C="$(cd "$W/../classification" && pwd)"               # model code + train_forecast.py
R="$(cd "$W/../.." && pwd)"                            # NSMT root
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
COND=${COND:?}
case $COND in                     # MODI 2026-10-29: dual-path models, B-form settings (--neo_grad 1.0; no aux loss in train_forecast.py)
  spkneo_lif)        CF="--model myModel --neo_neuron lif --neo_where both --hippo_T 4 --hippo_xattn --hippo_xattn_mode cat --neo_grad 1.0" ;;
  spkneo_flif)       CF="--model myModel --neo_neuron flif --neo_where both --neo_alpha 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode cat --neo_grad 1.0" ;;
  spkneo_pop_lif)    CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode cat --neo_grad 1.0" ;;
  spkneo_pop_flif)   CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha 0.5 --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode cat --neo_grad 1.0" ;;
  spkneo_lif_nomem)  CF="--model myModel --neo_neuron lif --neo_where both --hippo_T 4 --hippo_xattn --hippo_xattn_mode cat --neo_grad 1.0 --neo_memoryless" ;;
  nsmt4_lif)         CF="--model myModel --neo_neuron lif --neo_where both --hippo_T 4 --hippo_xattn --neo_grad 1.0" ;;
  nsmt4_flif)        CF="--model myModel --neo_neuron flif --neo_where both --neo_alpha 0.5 --hippo_T 4 --hippo_xattn --neo_grad 1.0" ;;
  nsmt4_pop_lif)     CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --neo_grad 1.0" ;;
  nsmt4_pop_flif)    CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha 0.5 --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --neo_grad 1.0" ;;
  nsmt4_lif_nomem)   CF="--model myModel --neo_neuron lif --neo_where both --hippo_T 4 --hippo_xattn --neo_grad 1.0 --neo_memoryless" ;;
  nsmt4q_lif)        CF="--model myModel --neo_neuron lif --neo_where both --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0" ;;   # MODI 2026-10-30
  nsmt4q_flif)       CF="--model myModel --neo_neuron flif --neo_where both --neo_alpha 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0" ;;
  nsmt4q_pop_lif)    CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0" ;;
  nsmt4q_pop_flif)   CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha 0.5 --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0" ;;
  nsmt4q_lif_nomem)  CF="--model myModel --neo_neuron lif --neo_where both --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_memoryless" ;;
  nsmt4q_pop_lif_h6)  CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --fc_head h6 --fc_head_dim 8" ;;   # MODI 2026-11-04 (H6)
  nsmt4q_pop_flif_h6) CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha 0.5 --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --fc_head h6 --fc_head_dim 8" ;;
  nsmt4q_pop_lif_msh)   CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --res_mode ms" ;;   # MODI 2026-11-08: membrane
  nsmt4q_pop_lif_msn)   CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms" ;;    # shortcut in the hippocampus
  nsmt4q_pop_lif_mshn)  CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --res_mode ms --neo_res ms" ;;   # (h), Neocortex (n), both
  nsmt4q_pop_flif_msh)  CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha 0.5 --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --res_mode ms" ;;
  nsmt4q_pop_flif_msn)  CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha 0.5 --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms" ;;
  nsmt4q_pop_flif_mshn) CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha 0.5 --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --res_mode ms --neo_res ms" ;;
  nsmt4q_pop_lif_msn_nomem)CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_memoryless" ;;   # MODI 2026-11-16 (input-length test): memory / order controls of msn
  nsmt4q_pop_lif_msn_nshuf)CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_shuffle" ;;
  nsmt4q_pop_flif_msn_nomem)CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha 0.5 --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_memoryless" ;;
  nsmt4q_pop_flif_msn_nshuf)CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha 0.5 --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_shuffle" ;;
  nsmt4q_pop_lif_msn_xl) CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --attn_score xnor_log" ;;   # MODI 2026-11-18 (coupling attention test): msn + XNOR + Log-PE score
  nsmt4q_pop_flif_msn_xl)CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha 0.5 --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --attn_score xnor_log" ;;
  nsmt4q_pop_lif_msn_sde)   CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif" ;;   # MODI 2026-11-18 (SpikeDE basis)
  nsmt4q_pop_flif_msn_sde)  CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha 0.5 --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif" ;;   # MODI 2026-11-18 (SpikeDE basis)
  nsmt4q_pop_lif_msn_sde_nc)     CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif --neo_current 1" ;;   # MODI 2026-11-21 (4-2 (가))
  nsmt4q_pop_flif_msn_sde_nc)    CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha 0.5 --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif --neo_current 1" ;;   # MODI 2026-11-21 (4-2 (가))
  nsmt4q_pop_lif_msn_sde_ncna)   CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif --neo_current 1 --hippo_attn 0" ;;   # MODI 2026-11-21 (4-2 (나))
  nsmt4q_pop_flif_msn_sde_ncna)  CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha 0.5 --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif --neo_current 1 --hippo_attn 0" ;;   # MODI 2026-11-21 (4-2 (나))
  nsmt4q_pop_lif_msn_aux)   CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms" ;;   # MODI 2026-11-19 (aux loss): + NSMT reconstruction loss (per dataset below)
  nsmt4q_pop_lif_msn_sde_aux)   CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif" ;;   # MODI 2026-11-19 (aux loss): + NSMT reconstruction loss (per dataset below)
  nsmt4q_pop_flif_msn_aux)  CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha 0.5 --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms" ;;   # MODI 2026-11-19 (aux loss): + NSMT reconstruction loss (per dataset below)
  nsmt4q_pop_flif_msn_sde_aux)  CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha 0.5 --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif" ;;   # MODI 2026-11-19 (aux loss): + NSMT reconstruction loss (per dataset below)
  nsmt4q_pop_lif_msn_auxf)   CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms" ;;   # MODI 2026-11-19 (full-signal aux): keep_ratio 0 (below)
  nsmt4q_pop_lif_msn_sde_auxf)   CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif" ;;   # MODI 2026-11-19 (full-signal aux): keep_ratio 0 (below)
  nsmt4q_pop_flif_msn_auxf)  CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha 0.5 --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms" ;;   # MODI 2026-11-19 (full-signal aux): keep_ratio 0 (below)
  nsmt4q_pop_flif_msn_sde_auxf)  CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha 0.5 --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif" ;;   # MODI 2026-11-19 (full-signal aux): keep_ratio 0 (below)
  nsmt4q_pop_lif_msn_sde_nomem_auxf) CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif --neo_memoryless" ;;   # MODI 2026-11-20 (aux-target memory check): the _sde_auxf model, Neocortex without memory
  nsmt4q_pop_lif_msn_sde_nshuf_auxf) CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif --neo_shuffle" ;;   # MODI 2026-11-20 (aux-target memory check): the _sde_auxf model, Neocortex reads the tokens in a shuffled order
  nsmt4q_pop_flif_msn_sde_nomem_auxf) CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha 0.5 --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif --neo_memoryless" ;;   # MODI 2026-11-20 (aux-target memory check): the _sde_auxf model, Neocortex without memory
  nsmt4q_pop_flif_msn_sde_nshuf_auxf) CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha 0.5 --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif --neo_shuffle" ;;   # MODI 2026-11-20 (aux-target memory check): the _sde_auxf model, Neocortex reads the tokens in a shuffled order
  nsmt4q_pop_lif_msn_freq)CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_band freq" ;;   # MODI 2026-11-13 (frequency bands): msn + one input per population member
  nsmt4q_pop_lif_msn_same)CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_band same" ;;
  nsmt4q_pop_lif_msn_rev) CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_band rev" ;;
  nsmt4q_pop_flif_msn_freq)CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha 0.5 --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_band freq" ;;
  nsmt4q_pop_flif_msn_same)CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha 0.5 --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_band same" ;;
  nsmt4q_pop_flif_msn_rev)CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha 0.5 --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_band rev" ;;
  nsmt4q_pop_lif_msn_stft)     CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_band stft" ;;   # MODI 2026-11-13 (STFT test): (na) soma, tau 4-32 / (ga) no soma, tau 2 / (ga) control
  nsmt4q_pop_lif_msn_fire_stft)CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_band stft --neo_pop fire --pop_taus 2,2,2,2" ;;
  nsmt4q_pop_lif_msn_fire_same)CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_band same --neo_pop fire --pop_taus 2,2,2,2" ;;
  nsmt4q_pop_flif_msn_stft)    CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha 0.5 --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_band stft" ;;
  nsmt4q_pop_flif_msn_fire_stft)CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha 0.5 --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_band stft --neo_pop fire --pop_taus 2,2,2,2" ;;
  nsmt4q_pop_flif_msn_fire_same)CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha 0.5 --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_band same --neo_pop fire --pop_taus 2,2,2,2" ;;
  rd_*)                           # MODI 2026-11-27 (approved plan 1-snuggly-galaxy.md): rd_<lif|flif|pop_lif>_<spk|mem|memd>[_acc] = the
    RB=${COND#rd_}; RX=""           # msn SpikeDE base (rd_pop_lif_spk = nsmt4q_pop_lif_msn_sde) with that Neocortex neuron, Neocortex readout
    CX=""; case $RB in *_kd_nml) RB=${RB%_kd_nml}; CX="--neo_kd_w ${KDW:-} --neo_memoryless" ;; *_kd_nshuf) RB=${RB%_kd_nshuf}; CX="--neo_kd_w ${KDW:-} --neo_shuffle" ;;   # MODI 2026-12-13
      *_kd_ntrep) RB=${RB%_kd_ntrep}; CX="--neo_kd_w ${KDW:-} --neo_trep 4" ;; *_ntrep) RB=${RB%_ntrep}; CX="--neo_trep 4" ;;   # MODI 2026-12-13
      *_tepsl) RB=${RB%_tepsl}; CX="--neo_tau_eps layer" ;; *_tepsu) RB=${RB%_tepsu}; CX="--neo_tau_eps unit" ;;   # MODI 2026-12-13
      *_nml) RB=${RB%_nml}; CX="--neo_memoryless" ;; *_nshuf) RB=${RB%_nshuf}; CX="--neo_shuffle" ;; *_bdmean|*_bdsum|*_bdbnsum|*_bdhalf|*_bdgate) BM=${RB##*_bd}; RB=${RB%_bd*}; CX="--neo_bidir_merge $BM" ;;
      *_ltau) RB=${RB%_ltau}; CX="--neo_learn_tau 1" ;; *_nqu) RB=${RB%_nqu}; CX="--neo_query_u0 1" ;;
      *_lf) RB=${RB%_lf}; CX="--neo_late_fuse 1" ;; *_npos) RB=${RB%_npos}; CX="--neo_memoryless --neo_qpos 1" ;;   # MODI 2026-12-15 (qa17)
      *_mtqm) RB=${RB%_mtqm}; CX="--neo_mtq member" ;; *_mtqs) RB=${RB%_mtqs}; CX="--neo_mtq soma" ;;   # MODI 2026-12-21 (qa22)
      *_qr16|*_qr32|*_qr64) CX="--neo_qrank ${RB##*_qr}"; RB=${RB%_qr*} ;;   # MODI 2026-12-29 (qa40): low-rank membrane query
      *_fill) RB=${RB%_fill}; CX="--neo_init first" ;; *_hq) RB=${RB%_hq}; CX="--neo_from_hippo 1" ;; *_kd) RB=${RB%_kd}; CX="--neo_kd_w ${KDW:-}" ;; esac   # MODI 2026-12-11   # MODI 2026-11-30 (bidirectional / learnable tau)   # MODI 2026-11-29
    [[ $RB == *_acc ]] && { RB=${RB%_acc}; RX="--aux_past rand --past_aux_w 0.1"; }   # (spikes / membrane via q_linear / membrane as the
    RR=${RB##*_}; RN=${RB%_*}                                                          # queries) and, with _acc, the accumulation aux
    case $RN in lif) NF="--neo_neuron lif --neo_where both" ;; flif) NF="--neo_neuron flif --neo_where both --neo_alpha 0.5" ;;
      pop_lif) NF="--neo_neuron pop_lif --neo_where both --pop_soma_init 0.5" ;;
      flif7) NF="--neo_neuron flif --neo_where both --neo_alpha 0.7" ;;                                     # MODI 2026-12-02 (neuron swap)
      selflif) NF="--neo_neuron sel_flif --neo_where both --neo_alpha 0.7 --neo_sel_q 0.5 --neo_sel_stat pearson --neo_sel_axis shared" ;;
      dh) NF="--neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --neo_dh 1 --tau_lr 0.02" ;;
      *) echo "bad cond $COND"; exit 1 ;; esac
    case $RR in spk) ;; mem|memd) RX="--neo_readout $RR${RX:+ $RX}" ;; *) echo "bad cond $COND"; exit 1 ;; esac
    if [ "$RN" = dh ] && { [ "$RR" != memd ] || [ -n "$CX" ] || [ "$RX" != "--neo_readout memd" ]; }; then echo "bad cond $COND: rd_dh_memd only"; exit 1; fi   # MODI 2026-12-02
    if [[ $CX == *"--neo_trep"* || $CX == --neo_tau_eps* ]] && { [ "$RN" != pop_lif ] || [ "$RR" != memd ] || [ "$RX" != "--neo_readout memd" ]; }; then echo "bad cond $COND: _ntrep / _teps* for rd_pop_lif_memd only"; exit 1; fi   # MODI 2026-12-13
    if [[ $CX == --neo_bidir_merge* ]] && { [ "$RR" != memd ] || [[ $RX == *aux_past* ]]; }; then echo "bad cond $COND: _bd<m> needs the memd readout without _acc"; exit 1; fi   # MODI 2026-11-30
    if [ "$CX" = "--neo_learn_tau 1" ] && [ "$RN" != lif ] && [ "$RN" != pop_lif ]; then echo "bad cond $COND: _ltau for lif / pop_lif only"; exit 1; fi   # MODI 2026-11-30
    if [ "$CX" = "--neo_query_u0 1" ] && { [ "$RN" != pop_lif ] || [ "$RR" != memd ] || [ "$RX" != "--neo_readout memd" ]; }; then echo "bad cond $COND: _nqu for rd_pop_lif_memd only"; exit 1; fi   # MODI 2026-12-10
    if [[ $CX == "--neo_late_fuse 1" || $CX == *"--neo_qpos 1" ]] && { [ "$RN" != pop_lif ] || [ "$RR" != memd ] || [ "$RX" != "--neo_readout memd" ]; }; then echo "bad cond $COND: _lf / _npos for rd_pop_lif_memd only"; exit 1; fi   # MODI 2026-12-15 (qa17)
    if [[ $CX == "--neo_qrank "* ]] && { [ "$RN" != pop_lif ] || [ "$RR" != mem ] || [ "$RX" != "--neo_readout mem" ]; }; then echo "bad cond $COND: _qr16 / _qr32 / _qr64 for rd_pop_lif_mem only"; exit 1; fi   # MODI 2026-12-29 (qa40)
    if [[ $CX == "--neo_mtq "* ]] && { [ "$RN" != pop_lif ] || [ "$RR" != memd ] || [ "$RX" != "--neo_readout memd" ]; }; then echo "bad cond $COND: _mtqm / _mtqs for rd_pop_lif_memd only"; exit 1; fi   # MODI 2026-12-21 (qa22)
    if [[ $CX == "--neo_init first" || $CX == "--neo_from_hippo 1" || $CX == --neo_kd_w* ]] && { [ "$RN" != pop_lif ] || [ "$RR" != memd ] || [ "$RX" != "--neo_readout memd" ]; }; then echo "bad cond $COND: _fill / _hq / _kd for rd_pop_lif_memd only"; exit 1; fi   # MODI 2026-12-11
    if [[ $CX == --neo_kd_w* ]]; then [[ ${KDW:-} =~ ^([0-9]+(\.[0-9]+)?|\.[0-9]+)$ ]] && awk -v v="$KDW" 'BEGIN{exit !(v+0>0)}' || { echo "_kd needs KDW, a plain decimal > 0"; exit 1; }; fi   # MODI 2026-12-11
    CF="--model myModel $NF --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif${RX:+ $RX}${CX:+ $CX}" ;;
  *) echo "bad cond $COND"; exit 1 ;;
esac
case $DS in                       # patch emb heads mlp M lr bs epochs   (run_ett.sh; keep_ratio / alpha unused: no aux decoder)
  ETTh1) HP="--patch_size 8 -emb 32 -nh 2  --mlp_ratios 1   --time_layers 2 -lr 0.0005 -bs 64"; E=50 ;;
  ETTh2) HP="--patch_size 8 -emb 64 -nh 8  --mlp_ratios 0.5 --time_layers 1 -lr 0.0005 -bs 64"; E=100 ;;
  ETTm1) HP="--patch_size 8 -emb 64 -nh 8  --mlp_ratios 1   --time_layers 2 -lr 0.001  -bs 64"; E=50 ;;
  ETTm2) HP="--patch_size 8 -emb 64 -nh 16 --mlp_ratios 1   --time_layers 2 -lr 0.0005 -bs 64"; E=50 ;;
  *) echo "bad dataset $DS"; exit 1 ;;
esac
if [[ $COND == *_auxf ]]; then          # MODI 2026-11-19: the same alpha, target = the raw patches (keep_ratio 0)
  case $DS in ETTh2) CF="$CF --keep_ratio 0 --aux_alpha 0.8" ;; ETTm2) CF="$CF --keep_ratio 0 --aux_alpha 0.5" ;;
    *) echo "auxf: no NSMT setting for $DS"; exit 1 ;; esac
fi
if [[ $COND == *_aux ]]; then           # MODI 2026-11-19: NSMT forecasting aux setting (run_ett.sh / paper Table 13): keep_ratio, alpha
  case $DS in ETTh2) CF="$CF --keep_ratio 0.3 --aux_alpha 0.8" ;; ETTm2) CF="$CF --keep_ratio 0.25 --aux_alpha 0.5" ;;
    *) echo "aux: no NSMT setting for $DS"; exit 1 ;; esac
fi
SEQ_SET=${SEQ:+1}   # MODI 2026-12-15 (qa17): PREFIX needs SEQ given explicitly
E=${EPOCHS:-$E}; P=${PATIENCE:-10}; SEQ=${SEQ:-96}
if [ -n "${PATIENCE:-}" ]; then [[ $PATIENCE =~ ^[1-9][0-9]*$ ]] || { echo "PATIENCE: a positive integer (unset = 10)"; exit 1; }; fi   # MODI 2026-12-17 (qa20)
PE=${PE:-0}                             # MODI 2026-11-20: default = no relative position bias (user decision 11-20)
if [ "$PE" != 0 ] && [ "$PE" != 1 ]; then echo "PE: 0 (default, no relative position bias) or 1 (bias on, as before 11-20)"; exit 1; fi
PEF=""; [ "$PE" = 0 ] && PEF="--ssa_pe 0"
WDX=${WDX:-1}; VPE=${VPE:-4}            # MODI 2026-11-21: default = hyperparameter range 1 (adopted); WDX=0 VPE=1 = before 11-21
if [ "$WDX" != 0 ] && [ "$WDX" != 1 ]; then echo "WDX: 1 (default, BN / bias without weight decay) or 0 (as before 11-21)"; exit 1; fi
if [[ $CF == *"--neo_learn_tau 1"* ]] && [ "$WDX" != 1 ]; then echo "_ltau needs WDX=1 (no weight decay on the time constants)"; exit 1; fi   # MODI 2026-11-30
if [[ $CF == *"--neo_tau_eps"* ]] && [ "$WDX" != 1 ]; then echo "_teps* needs WDX=1 (no weight decay on the time constants)"; exit 1; fi   # MODI 2026-12-13
[[ $VPE =~ ^[1-9]$ ]] || { echo "VPE: validations per epoch, 4 (default), 1 (as before 11-21) or 2-9"; exit 1; }
R1F=""; [ "$WDX" = 1 ] && R1F="--wd_exclude_1d 1"; [ "$VPE" != 1 ] && R1F="$R1F --val_per_epoch $VPE"
BS=${BS:-}; WU=${WU:-}                  # MODI 2026-11-23 (hyperparameter range 2): unset = unchanged
if [ -n "$BS" ]; then [[ $BS =~ ^[1-9][0-9]*$ ]] || { echo "BS: batch size, a positive integer (unset = 64)"; exit 1; }; fi
if [ -n "$WU" ]; then [[ $WU =~ ^(1|0\.[0-9]*[1-9][0-9]*)$ ]] || { echo "WU: lr warmup in epochs, 0 < WU <= 1 (unset = none)"; exit 1; }; fi
TX="${BS:+_b$BS}${WU:+_w$WU}"; R2F="${BS:+-bs $BS}${WU:+ --lr_warmup $WU}"
EMB=${EMB:-}; PATCH=${PATCH:-}; TL=${TL:-}            # MODI 2026-11-29 (ETT tuning): unset = unchanged
NH=$(sed -nE 's/.* -nh ([0-9]+) .*/\1/p' <<<"$HP")
if [ -n "$EMB" ]; then [[ $EMB =~ ^[1-9][0-9]*$ ]] && [ "$EMB" -ge 8 ] && [ -n "$NH" ] && [ $((EMB % NH)) -eq 0 ] || { echo "EMB: >= 8 and a multiple of -nh $NH"; exit 1; }; fi
if [ -n "$PATCH" ]; then [[ $PATCH =~ ^[1-9][0-9]*$ ]] && [ $((PATCH % 2)) -eq 0 ] && [ "$PATCH" -le 48 ] || { echo "PATCH: an even number 2-48"; exit 1; }; fi
if [ -n "$TL" ]; then [[ $TL =~ ^[1-6]$ ]] || { echo "TL: Neocortex layers 1-6"; exit 1; }; fi
STRIDE=${STRIDE:-}                      # MODI 2026-11-29 (patch x stride grid): unset = unchanged
if [ -n "$STRIDE" ]; then PEFF=${PATCH:-$(sed -nE 's/.*--patch_size ([0-9]+) .*/\1/p' <<<"$HP")}
  [[ $STRIDE =~ ^[1-9][0-9]*$ ]] && [ -n "$PEFF" ] && [ "$STRIDE" -le "$PEFF" ] && [ $((STRIDE * 2)) -ne "$PEFF" ] || { echo "STRIDE: a positive integer <= the patch ${PEFF:-?}, not patch / 2 (the default: leave STRIDE unset)"; exit 1; }; fi
PT=${PT:-}                              # MODI 2026-11-30 ((나) tau matched to the token step): unset = unchanged
if [ -n "$PT" ]; then [[ $CF == *"--neo_neuron pop_lif"* || $CF == *"--neo_neuron pop_flif"* ]] || { echo "PT: population Neocortex conditions only"; exit 1; }
  [[ $PT =~ ^[0-9]+(\.[0-9]+)?(,[0-9]+(\.[0-9]+)?){3}$ ]] && awk -v s="$PT" 'BEGIN{n=split(s,a,","); for(i=1;i<=n;i++) if(a[i]+0<=1) exit 1}' || { echo "PT: 4 comma-separated time constants, each > 1"; exit 1; }
  [ "$PT" != "4,8,16,32" ] || { echo "PT: 4,8,16,32 is the default (leave PT unset)"; exit 1; }; fi
HEAD=${HEAD:-}                          # MODI 2026-12-01 (order-blind head): unset = the flat head, unchanged
HRANK=${HRANK:-}                        # MODI 2026-12-02 (S3 low-rank head): unset = unchanged
if [ -n "$HEAD" ]; then case $HEAD in mean) ;; lowrank) [[ $HRANK =~ ^[1-9][0-9]*$ ]] || { echo "HEAD=lowrank needs HRANK, a positive integer"; exit 1; } ;;
    *) echo "HEAD: mean (token-mean head) or lowrank (low-rank flat head, with HRANK); leave HEAD unset for the flat head"; exit 1 ;; esac
  [ -z "${DROP:-}" ] || { echo "HEAD=$HEAD: no DROP (head dropout is a flat-head option)"; exit 1; }; fi
if [ -n "$HRANK" ] && [ "$HEAD" != lowrank ]; then echo "HRANK: with HEAD=lowrank only"; exit 1; fi
TX="$TX${EMB:+_e$EMB}${PATCH:+_p$PATCH}${STRIDE:+_s$STRIDE}${TL:+_tl$TL}${PT:+_pt${PT//,/-}}${HEAD:+_h$HEAD}${HRANK}"; AF="${EMB:+-emb $EMB}${PATCH:+ --patch_size $PATCH}${TL:+ --time_layers $TL}${STRIDE:+ --token_step $STRIDE --token_pad 1}${PT:+ --pop_taus $PT}${HEAD:+ --fc_head $HEAD}${HRANK:+ --fc_head_dim $HRANK}"
TAULR=${TAULR:-}                        # MODI 2026-12-02 (neuron swap): unset = unchanged
if [ -n "$TAULR" ]; then [[ $TAULR =~ ^[0-9]*\.?[0-9]+([eE]-?[0-9]+)?$ ]] && awk -v v="$TAULR" 'BEGIN{exit !(v+0>0)}' || { echo "TAULR: a number > 0"; exit 1; }
  [[ $CF == *"--neo_learn_tau 1"* ]] || { echo "TAULR: _ltau conditions only"; exit 1; }; fi
TX="$TX${TAULR:+_tlr$TAULR}"; AF="$AF${TAULR:+ --tau_lr $TAULR}"
DHTAU=${DHTAU:-}; DHLR=${DHLR:-}        # MODI 2026-12-02 (dhtau): unset = unchanged
if [ -n "$DHTAU" ]; then case $DHTAU in br4-32|taum) ;; *) echo "DHTAU: br4-32 or taum"; exit 1 ;; esac
  [[ $CF == *"--neo_dh 1"* ]] || { echo "DHTAU: rd_dh conditions only"; exit 1; }; fi
if [ -n "$DHLR" ]; then [[ $DHLR =~ ^[0-9]*\.?[0-9]+([eE]-?[0-9]+)?$ ]] && awk -v v="$DHLR" 'BEGIN{exit !(v+0>0)}' || { echo "DHLR: a number > 0"; exit 1; }
  [[ $CF == *"--neo_dh 1"* ]] || { echo "DHLR: rd_dh conditions only"; exit 1; }; fi
TX="$TX${DHTAU:+_dti$DHTAU}${DHLR:+_dlr$DHLR}"; AF="$AF${DHTAU:+ --dh_tau_init $DHTAU}${DHLR:+ --dh_lr $DHLR}"
if [[ "$CF $AF" == *"--tau_lr"* ]] && [ "$WDX" != 1 ]; then echo "--tau_lr needs WDX=1 (no weight decay on the time constants)"; exit 1; fi
HWD=${HWD:-}                            # MODI 2026-12-05 (head weight decay): unset = unchanged
if [ -n "$HWD" ]; then [[ $HWD =~ ^([0-9]+(\.[0-9]+)?|\.[0-9]+)$ ]] || { echo "HWD: a plain decimal number >= 0 (no exponent)"; exit 1; }   # MODI 2026-12-06: no exponent (audit NF-006-HWD-FINITE: 1e999 passed)
  [ "$WDX" = 1 ] || { echo "HWD needs WDX=1"; exit 1; }
  [ -z "$HEAD" ] || { echo "HWD: flat head only (leave HEAD unset)"; exit 1; }; fi
TX="$TX${HWD:+_hwd$HWD}"; AF="$AF${HWD:+ --head_wd $HWD}"
KDW=${KDW:-}                            # MODI 2026-12-11 (idea B): unset = unchanged
if [ -n "$KDW" ] && [[ $CF != *"--neo_kd_w"* ]]; then echo "KDW: _kd conditions only"; exit 1; fi
if [[ $CF == *"--neo_kd_w"* ]] && [ "$WDX" != 1 ]; then echo "_kd needs WDX=1"; exit 1; fi
TX="$TX${KDW:+_kdw$KDW}"
PREFIX=${PREFIX:-}; PUSE=${PUSE:-}; PMODE=${PMODE:-}   # MODI 2026-12-15 (qa17 / E18): unset = unchanged
if [ -n "$PREFIX" ]; then [[ $PREFIX =~ ^[1-9][0-9]*$ ]] && [[ ${SEQ_SET:-} = 1 ]] && [ "$SEQ" -gt "$PREFIX" ] || { echo "PREFIX: a whole number > 0, with SEQ set and > PREFIX"; exit 1; }
  case $PUSE in neo|none) ;; *) echo "PUSE: neo or none (with PREFIX)"; exit 1 ;; esac
  if [ -n "$PMODE" ]; then case $PMODE in blank|shuffle) ;; *) echo "PMODE: blank or shuffle (unset = real)"; exit 1 ;; esac
    [ "$PUSE" = neo ] || { echo "PMODE: with PUSE=neo only"; exit 1; }; fi
  if [ "$PUSE" = neo ] && [[ $CF == *"--neo_memoryless"* ]]; then echo "PUSE=neo: not with a memoryless condition (use PUSE=none)"; exit 1; fi
  [[ $CF == *"--neo_readout memd"* && $CF == *"--neo_neuron pop_lif"* ]] || { echo "PREFIX: rd_pop_lif_memd conditions only"; exit 1; }
elif [ -n "$PUSE" ] || [ -n "$PMODE" ]; then echo "PUSE / PMODE need PREFIX"; exit 1; fi
TX="$TX${PREFIX:+_pf$PREFIX$PUSE}${PMODE:+_$PMODE}"; AF="$AF${PREFIX:+ --prefix_len $PREFIX --prefix_use $PUSE}${PMODE:+ --prefix_mode $PMODE}"
SYNC=${SYNC:-}                          # MODI 2026-12-16 (qa18): unset = unchanged
if [ -n "$SYNC" ]; then [ "$SYNC" = 1 ] || { echo "SYNC: 1 (unset = unchanged)"; exit 1; }
  [ -z "$HEAD" ] && [ -z "$PREFIX" ] && [ -z "${AUXS:-}" ] || { echo "SYNC: flat head, no PREFIX, no AUXS"; exit 1; }
  [[ $CF != *"--neo_kd_w"* && $CF != *"--aux_alpha"* && $CF != *"--past_aux_w"* && $CF != *"--aux_past"* ]] || { echo "SYNC: not with the aux / kd conditions"; exit 1; }; fi
TX="$TX${SYNC:+_sync}"; AF="$AF${SYNC:+ --step_loss 1}"
TX="$TX${PATIENCE:+_pat$PATIENCE}"     # MODI 2026-12-17 (qa20): after every other component
LRF=${LR:-$(sed -nE 's/.* -lr ([^ ]+) .*/\1/p' <<<"$HP")}   # MODI 2026-11-24: the lr of the folder lookup (LR, else the dataset's -lr in HP)
[ -n "$LRF" ] || { echo "no lr for the run folder lookup"; exit 1; }
NW=${NW:-}                              # MODI 2026-12-29 (qa40): data loader worker processes; unset = unchanged (the script's default, 2)
if [ -n "$NW" ]; then [[ $NW =~ ^(0|[1-9][0-9]*)$ ]] || { echo "NW: data loader worker processes, a whole number (unset = 2)"; exit 1; }; fi
AUXS=${AUXS:-}                          # MODI 2026-11-20 (aux-target memory check): unset = unchanged
if [ -n "$AUXS" ]; then
  [[ $AUXS =~ ^-?[1-9][0-9]*$ ]] || { echo "AUXS: a nonzero integer (unset = the token itself)"; exit 1; }
  [[ $COND == *_auxf ]] || { echo "AUXS: _auxf conditions only"; exit 1; }
fi
SUITE=${SUITE:-flif-v1-ett-dual-$(date +%Y%m%d)}
RES=${RES:-$W/results/$SUITE}; LOG=${LOG:-$W/log/$SUITE}
mkdir -p "$RES" "$LOG"; RES="$(cd "$RES" && pwd)"; LOG="$(cd "$LOG" && pwd)"
SHA=$(cd "$R" && git rev-parse --short HEAD); TS=$(date +%Y%m%d)
OUT=$LOG/ett_${DS}_p${PL}_${COND}${TX}${LR:+_lr$LR}_seed${S}_${TS}_${SHA}.stdout; t0=$(date +%s)   # MODI 2026-11-23: + BS / WU / LR (runs that differ only in them wrote the same stdout file)
(cd "$C" && CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=${THREADS:-4} $PY ./train_forecast.py \
  --log_dir "$LOG/$DS/p$PL" --seed $S -s -nd 0 --gating attn --no-bias --scheduler reduce -e $E --warm_up_epoch 0 \
  --layers 1 --tau 2.0 --weight_decay ${WD:-0.06} --patience $P \
  --data $DS --data_path $DS.csv --root_path "$W/dataset/ETT-small" --seq_len $SEQ --pred_len $PL --features M --target OT \
  $HP $CF ${LR:+-lr $LR} $AF ${DROP:+--head_dropout $DROP} $PEF $R1F $R2F ${AUXS:+--aux_shift=$AUXS} ${NW:+--num_workers $NW} --tag $COND$TX seed$S > "$OUT" 2>&1)
RC=$?
D=$(ls -td "$LOG/$DS/p$PL"/*/*"+${COND}${TX}+seed${S}+"*"+epoch+${E}+lr+${LRF}+"*/seed${S}_*${AUXS:+_auxs$AUXS} 2>/dev/null | head -1)
CSV="$D/log/final+result.csv"; LCSV="$D/log/last/final+result.csv"
if [ $RC -ne 0 ] || [ ! -s "$CSV" ]; then echo "SKIP(rc=$RC, no result) ds=$DS pl=$PL cond=$COND seed=$S out=$OUT" | tee -a "$RES/raw.txt"; exit 1; fi
VALS=$($PY - "$CSV" "$LCSV" ${PATIENCE:+energy} <<'EOF'
import csv, sys
b = next(csv.DictReader(open(sys.argv[1]))); l = next(csv.DictReader(open(sys.argv[2])))
keys = [k for k in b if k not in ('weights',)]
print(' '.join(f'{k}={b[k]}' for k in keys) + ' ' + ' '.join(f'last_{k}={l[k]}' for k in ('mse', 'mae'))
      + (''.join(f' last_{k}={l[k]}' for k in ('syn_energy_uJ', 'total_fft_uJ', 'total_direct_uJ', 'syops_firing_rate'))
         if sys.argv[3:] == ['energy'] else ''))   # MODI 2026-12-17 (qa20): PATIENCE given
EOF
)
[ -z "$VALS" ] && { echo "SKIP(result parse failed) ds=$DS pl=$PL cond=$COND seed=$S out=$OUT" | tee -a "$RES/raw.txt"; exit 1; }
BE=$(cat "$D/log/best_epoch.txt" 2>/dev/null | tr ' ' ':')
PAR=$(grep -a 'number of parameters' "$OUT" | grep -oE 'parameters : [0-9]+' | grep -oE '[0-9]+'); t1=$(date +%s)
echo "RESULT exp=nsmt_flif_v1_ett_dual ds=$DS pl=$PL cond=$COND seed=$S $VALS best_epoch_val_epochs=$BE params=$PAR time_s=$((t1-t0)) seq_len=$SEQ${LR:+ lr=$LR}${WD:+ wd=$WD}${DROP:+ drop=$DROP} wdx=$WDX vpe=$VPE${BS:+ bs=$BS}${WU:+ wu=$WU}${EMB:+ emb=$EMB}${PATCH:+ patch=$PATCH}${STRIDE:+ stride=$STRIDE}${TL:+ tl=$TL}${PT:+ pt=$PT}${HEAD:+ head=$HEAD}${HRANK:+ hrank=$HRANK}${TAULR:+ taulr=$TAULR}${DHTAU:+ dhtau=$DHTAU}${DHLR:+ dhlr=$DHLR}${HWD:+ hwd=$HWD}${KDW:+ kdw=$KDW}${AUXS:+ auxs=$AUXS}${PREFIX:+ prefix=$PREFIX puse=$PUSE pmode=${PMODE:-real}}${SYNC:+ sync=$SYNC}${PATIENCE:+ patience=$PATIENCE}${NW:+ nw=$NW} pe=$PE sha=$SHA dir=$D" | tee -a "$RES/raw.txt"
