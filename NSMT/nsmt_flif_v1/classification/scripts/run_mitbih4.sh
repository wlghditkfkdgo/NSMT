#!/usr/bin/env bash
# MODI 2026-12-29 (qa40 / E42, low-rank membrane query; pre-registered in docs/MODI_PROJECT_LOG.md): rd_pop_lif_mem also takes the last
#   suffixes _qr16 / _qr32 / _qr64 (--neo_qrank r: the query projection of the reset-before soma membrane is two Linear layers D -> r -> D
#   without bias, then the same query BN and query LIF); rd_pop_lif_mem only (checked before python). The stdout name and the run folder
#   carry COND (folder _nqr<r>). Every other condition and command line: unchanged (check_qa40_cmd.py).
# MODI 2026-12-29 (qa39 / E41; pre-registered in docs/MODI_PROJECT_LOG.md): rd_pop_lif_memd also takes the last suffix _qpos (--neo_qpos 1:
#   the learned position vector of _npos, added to the carried state); rd_pop_lif_memd only (checked before python). HT=1|2 also for
#   rd_pop_lif_memd_nml / _npos / _qpos. Every other condition and command line: unchanged (check_qa39_cmd.py).
# MODI 2026-12-24 (qa33 / E35; to be pre-registered in docs/MODI_PROJECT_LOG.md): rd_pop_lif_memd also takes the last suffixes _nkm
#   (--neo_key_mem graded: K_m, keys = BN(k_linear(the soma membrane the query reads)) once per token) and _nkms (--neo_key_mem lif:
#   K_ms, the same current through the key LIF); rd_pop_lif_memd only (checked before python); folder _nkm / _nkms. HT=1|2 (unset = T_h
#   4, unchanged) sets --hippo_T for rd_pop_lif_memd (no suffix) and spkall_lif only; the stdout name and run folder carry _ht<T>, the
#   RESULT line ht=<T>. Every other condition and every command line accepted before: unchanged (check_qa33_cmd.sh).
# MODI 2026-12-24 (qa35 / E37, dendrite proposal stage 2; to be pre-registered in docs/MODI_PROJECT_LOG.md): rd_pop_lif_memd also takes
#   the last suffixes _dend (--neo_dend graded: S2, the soma-free Neocortex, every site 4 self-firing branches tau 4 / 8 / 16 / 32 with
#   a subtractive reset and no soma, q = BN(Linear(4D, D)(the last layer's 4 branch pre-reset membranes)), graded) and _dendq
#   (--neo_dend lif: S2q = S2 + a query LIF over the T_h steps); rd_pop_lif_memd only (checked before python). The stdout name and the
#   run folder carry COND (folder _ndg / _ndl). Every other condition: unchanged (check_qa35_cmd.sh).
# MODI 2026-12-23 (qa31 / E33, dendrite proposal stage 1; to be pre-registered in docs/MODI_PROJECT_LOG.md): rd_pop_lif_memd also takes
#   the last suffixes _q0 (--neo_qform soma_proj: Q0, q = BN(Linear(D, D)(reset-before soma membrane))), _q1 (--neo_qform branch_proj:
#   Q1, q = BN(Linear(4D, D)(the last layer's 4 branch states))) and _q2 (--neo_qform branch_proj_lif: Q2 = Q1 + a query LIF over the
#   T_h steps); rd_pop_lif_memd only (checked before python). The stdout name and the run folder carry COND (folder _nqf0 / _nqf1 /
#   _nqf2). Every other condition: unchanged (check_qa31_cmd.sh).
# MODI 2026-12-23 (qa27 M_cal; pre-registration draft parallel_20261223/mcal): rd_pop_lif_memd also takes the last suffix _nmlcal
#   (--neo_memoryless --neo_mcal 1: the memoryless control with a fixed Neocortex input gain per spiking site, set once before training
#   from training batches only so that the initial firing matches the state-carrying model's; classification/mcal.py);
#   rd_pop_lif_memd only (checked before python). The stdout name and the run folder carry COND (folder _nomem_ncal). Every other
#   condition: unchanged (check_qa27_cmd.sh).
# MODI 2026-12-28 (qa38 / E40; pre-registered in docs/MODI_PROJECT_LOG.md): rd_pop_lif_spk (= Qs) also takes the last suffix _kv (KVs:
#   --hippo_xattn_mode replace instead of query, nothing else: queries from the hippocampus, keys and values from the Neocortex soma
#   spikes); rd_pop_lif_spk only (checked before python). The stdout name carries COND, the run folder has no _xaquery. Every other
#   condition: unchanged (check_qa38_cmd.py).
# MODI 2026-12-23 (qa29 X1, SpikeWeave-inspired Q/K routing; to be pre-registered in docs/MODI_PROJECT_LOG.md): rd_pop_lif_spk (= Qs, the
#   spike-projected query: the options of nsmt4q_pop_lif_msn_sde) also takes the last suffix _nqk (--neo_key_neo 1: QKs, the attention
#   keys also from the Neocortex soma spikes, values hippocampus); rd_pop_lif_spk only (checked before python). The stdout name and the
#   run folder carry COND (folder _nkey). Every other condition: unchanged (check_qa29_cmd.sh).
# MODI 2026-12-21 (qa22 / E24, multi-timescale query; user request 12-21 "multi-timescale query를 시도해보자"; pre-registered in
#   docs/MODI_PROJECT_LOG.md): rd_pop_lif_memd also takes the last suffixes _mtqm (--neo_mtq member: MQ-m, the query channels in K
#   contiguous blocks, block k = branch k state of the last Neocortex layer) and _mtqs (--neo_mtq soma: MQ-s, each unit's soma reads its
#   block branch only, the query stays the reset-before soma membrane); rd_pop_lif_memd only (checked before python). The stdout
#   name and the run folder carry COND (folder _mtqm / _mtqs). Every other condition: unchanged (check_qa22_cmd.sh).
# MODI 2026-12-15 (user request 12-15 item 1 (가); pre-registered in docs/MODI_PROJECT_LOG.md): rd_pop_lif_memd also takes the last
#   suffixes _lf (--neo_late_fuse 1: late additive fusion, queries from the current token's input current, the Neocortex state added
#   after attention at the output projection neuron), _lfnml (--neo_late_fuse 1 --neo_memoryless: the same with the memoryless state)
#   and _npos (--neo_memoryless --neo_qpos 1: the position-only control, a learned position vector per token added to the memoryless
#   membrane before q_bn); rd_pop_lif_memd only (checked before python). The stdout name and the run folder carry COND (folder _nlf /
#   _nomem / _nqpos). Every other condition: unchanged (check_qa16_cmd.sh).
# MODI 2026-12-15 (user request 12-15 item 4, the 24-anchor context cells; pre-registered in docs/MODI_PROJECT_LOG.md): STRIDE equal to
#   patch / 2 is now accepted when LPAD is set (PATCH=16 STRIDE=8 LPAD=8: the 24 token end points of patch 8 / stride 8, each token the
#   last 16 samples; the default path cannot take a left padding). Without LPAD the rule is unchanged (leave STRIDE unset for patch / 2).
#   Every command line the runner accepted before is produced unchanged (check_qa15_cmd.sh).
# MODI 2026-12-13 (user requests 12-12 items 1, 3, 5, 6, 7; pre-registered in docs/MODI_PROJECT_LOG.md): rd_pop_lif_memd also takes the
#   last suffixes _tepsl / _tepsu (--neo_tau_eps layer / unit: branch time constants tau_k + tanh(eps), eps learnable from 0, one per
#   branch per neuron / per unit and branch; WDX=1), _ntrep (--neo_trep 4: every token alone, its input repeated 4 times, the last
#   repeat's reset-before membrane is the query source) and the combinations with idea B _kd_nml / _kd_nshuf / _kd_ntrep (--neo_kd_w
#   KDW plus --neo_memoryless / --neo_shuffle / --neo_trep 4); rd_pop_lif_memr / rd_pop_lif_spkd = the readouts after reset / spikes
#   (BatchNorm-only query path as memd; no suffix). Env ASM = --attn_scale_mult (a number > 0, not 1; rd_* only) and LPAD =
#   --token_lpad (left padding, needs PATCH and STRIDE; 1 <= LPAD < PATCH); EPOCHS other than 30 now also enters the names. Set:
#   stdout name, --tag and the run folder lookup gain _asm<ASM> / _lp<LPAD> / _e<EPOCHS> (after every other component), RESULT gains
#   asm= / lpad= (epochs= is always there). Unset, and every other condition: unchanged.
# MODI 2026-12-11 (user requests 12-11 items 2, 3, ideas A / B): rd_pop_lif_memd also takes a last suffix _fill (--neo_init first),
#   _hq (--neo_from_hippo 1) or _kd (--neo_kd_w KDW; env KDW required, a plain decimal > 0, WDX=1); env PT = --pop_taus (4 time
#   constants > 1, population Neocortex only). Set: stdout name / --tag / run folder lookup gain _pt<a-b-c-d> / _kdw<KDW>, RESULT gains
#   pt= / kdw=. Unset, and every other condition: unchanged.
# MODI 2026-12-10 (condition U, user request 12-10 item 6): the rd_* family also takes a last suffix _nqu (--neo_query_u0 1: no
#   Neocortex neuron / layer runs, the memd queries are q_bn(u0) with u0 = the Neocortex embedding input current), rd_pop_lif_memd_nqu
#   only (checked before python). The stdout name and the run folder carry COND (folder _nqu). Every other condition: unchanged.
# MODI 2026-12-10 (MIT-BIH with the ETT recipe, user 12-10 "(A) regularization 적용 후 실험 (B) patch 8/ slide 4 실험"): env HWD =
#   --head_wd HWD (weight decay of the classification head weight head.weight only; a number >= 0; needs WDX=1) and DROP =
#   --cls_head_dropout DROP (dropout on the pooled feature in front of the head; a number in (0, 1)). Set: stdout name, --tag and the
#   run folder lookup gain _hwd<HWD> / _hdo<DROP> (after every other component), RESULT gains hwd= / hdrop=. Unset: unchanged.
# MODI 2026-12-02 (Neocortex neuron swap, plan 1-snuggly-galaxy.md; user decisions 12-01 / 12-02): three more rd_* Neocortex neurons,
#   rd_dh_memd = official DH-SNN layers in the Neocortex (--neo_dh 1 on the pop LIF memd query model, DH tau lr 0.02 = --tau_lr 0.02;
#   memd only, no suffix), rd_selflif_<r> = memory+f-LIF (non-population SelectiveFLIF, q 0.5, pearson, shared, alpha 0.7), rd_flif7_<r> =
#   f-LIF alpha 0.7 (its q = 1 control); for these two RESULT carries alpha=0.7. Env TAULR = --tau_lr for the _ltau conditions (checked
#   before python: a number > 0, _ltau only, WDX=1). Env PATCH = --patch_size (even 2-48; unset = 32) and STRIDE = --token_step STRIDE
#   --token_pad 1 (a positive integer <= the patch, not patch / 2 = the default). Set: stdout name, --tag and the run folder lookup gain
#   _p<PATCH> / _s<STRIDE> / _tlr<TAULR> (in this order, after every other component), RESULT gains patch= / stride= / taulr=.
#   Unset, and every other condition: unchanged.
# MODI 2026-11-30 (bidirectional Neocortex + learnable tau, user decision 11-30 "1. 둘 다 2. 평균, 합, 방향별 BN 후 합, 방향마다 채널 절반
#   concat, 채널별 gate"): the rd_* family also takes a last suffix _bd<mean|sum|bnsum|half|gate> (--neo_bidir_merge <m>: a second,
#   reverse-order Neocortex on the shared input projection, last-layer soma membranes merged into the query input; memd readout only)
#   or _ltau (--neo_learn_tau 1: every Neocortex neuron learns its time constants; needs WDX=1). The stdout name and the run folder
#   carry COND (folder _bd<m> / _ltau). Other conditions and the rd_* conditions without these suffixes: unchanged.
# MODI 2026-11-30 (Neocortex memory / order controls of pop LIF (na) on MIT-BIH, user decision 11-30 "진행"): the rd_* family takes a
#   last suffix _nml (--neo_memoryless: every token runs through the Neocortex alone, no state crosses tokens) or _nshuf
#   (--neo_shuffle: the Neocortex reads the tokens in a random order per sample in training, the fixed default_rng(0) order in
#   evaluation, outputs put back), as the ETT runner (11-29): rd_<n>_<spk|mem|memd>[_acc][_nml|_nshuf]. The stdout name and the run
#   folder carry COND (and the folder _nomem / _nshuf). Other conditions and the rd_* conditions without the suffix: unchanged.
# MODI 2026-11-23 (hyperparameter range 2, user decision 11-23): env BS = batch size (unset = 512) and WU = warmup epochs of the
#   cosine schedule, a whole number >= 0 (appends '--lr_warmup $WU'; unset = int(0.2 x epochs) = 6 of 30, as before; 0 = none). When
#   set, the folder tag gains _b<BS> / _w<WU>, the run folder _wu<WU> and RESULT bs= / wu=. Unset: command line, folder and RESULT
#   unchanged.
# MODI 2026-11-21 (4-2 coupling placement, user decision 11-20 "(가) + (나)"): + nsmt4q_pop_<lif|flif>_msn_sde_nc = the base with
#   --neo_current 1 ((가): Neocortex output x learned per-channel alpha into the hippocampus embedding neuron's input current,
#   attention kept) and nsmt4q_pop_<lif|flif>_msn_sde_ncna = + --hippo_attn 0 ((나): no hippocampus attention; the Neocortex is the
#   only token-mixing path). Run folder suffixes _nc / _nc_noattn. Everything else unchanged.
# MODI 2026-11-21 (hyperparameter range 1 adopted by its pre-registered rule; docs/MODI_PROJECT_LOG.md 2026-11-21 01:21 KST): the
#   default is now WDX=1 (--wd_exclude_1d 1; folder tag and run folder _wdx). WDX=0 restores the command line of the runs before
#   11-21 exactly (add PE=1 for the one before 11-20). RESULT always carries wdx=. VPE is ETT only (stops).
# MODI 2026-11-20 (hyperparameter range 1): env WDX=1 appends --wd_exclude_1d 1 (no weight decay on the BatchNorm weights /
#   biases); the folder tag gains _wdx, the run folder _wdx, RESULT wdx=. VPE is ETT only (stops). Unset: unchanged.
# MODI 2026-11-20 (aux-target memory check, user decision 11-20): + nsmt4q_pop_<lif|flif>_msn_sde_{nomem,nshuf}_auxf = the _sde_auxf model
#   with --neo_memoryless / --neo_shuffle; env AUXS = nonzero integer s (_auxf conditions only) appends --aux_shift=s (aux target of token i =
#   token i - s), the folder tag gains _s<s>, the run folder ends in _auxs<s> and RESULT gains auxs=. Unset: unchanged.
# MODI 2026-11-20 (user decision 11-20 "Positional encoding을 OFF하는 것을 default로 하자"): the default is now PE=0 -- no
#   relative position bias ('--ssa_pe 0', run folder suffix _nope). PE=1 restores the bias: the command line of the runs before
#   11-20 exactly. RESULT always carries pe=0 / pe=1. Any other value stops before python.
# MODI 2026-11-19 (positional encoding off, user request 11-19): env PE=0 appends '--ssa_pe 0' (no relative position bias in the
#   attention; the run folder gets the suffix _nope) and RESULT gains pe=0. Unset: command line and RESULT unchanged. Only 0 is accepted.
# MODI 2026-11-19 (full-signal aux, user request 11-19): + nsmt4q_pop_<lif|flif>_{msn,msn_sde}_auxf = the _aux conditions with
#   --keep_ratio 0 (raw patches as the target; it comes after the fixed --keep_ratio 0.15, argparse keeps the last).
# MODI 2026-11-19 (aux loss, user request 11-19): + nsmt4q_pop_<lif|flif>_{msn,msn_sde}_aux = the same flags with AUX = 0.1
#   (loss 0.9 CE + 0.1 reconstruction MSE, keep_ratio 0.15: the ECG framework / NSMT classification default).
# MODI 2026-11-18 (SpikeDE-basis comparison, user decision 11-18 "(가)"): + nsmt4q_pop_<lif|flif>_msn_sde = the msn base with
#   --neuron_all lif (every spikingjelly LIF of the hippocampus -> SpikeDE LIF; the Neocortex keeps its SpikeDE population neuron).
# MODI 2026-11-13 (STFT test): + nsmt4q_pop_<lif|flif>_msn_{stft,fire_stft,fire_same} = msn with the STFT bands as member inputs:
# stft = (na) soma population, tau 4-32; fire_stft = (ga) no soma, 4 independent members with tau 2 (OR); fire_same = (ga) with the unsplit signal.
# MODI 2026-11-13 (frequency bands): + nsmt4q_pop_<lif|flif>_msn_{freq,same,rev} = the Neocortex-MS query population (msn) with
# --neo_band freq / same / rev (one input per member of the population Neocortex embedding); everything else unchanged.
# nsmt_flif_v1: one MIT-BIH run of the ECG model (nsmt_base/classification/ECG) with the neocortex-path neuron replaced.
# MODI 2026-11-08 (membrane shortcut): + nsmt4q_pop_<lif|flif>_{msh,msn,mshn} = the query population with --res_mode ms (hippocampus),
# --neo_res ms (Neocortex) or both; everything else unchanged.
# MODI 2026-11-04 (head test H2): + nsmt4q_pop_<lif|flif>_hattn = the query population with attention pooling in front of the head
# (--head_pool attn); everything else unchanged.
# run_mitbih4.sh (MODI 2026-11-01, query batch on MIT-BIH): copy of run_mitbih3.sh + the query form nsmt4q_<pop_lif|pop_flif>
# (Neocortex as the attention query, hippocampus keys / values; same flags as scripts/run_rhythm_addneo.sh, AUX = 0) and two env
# options: LR (peak learning rate, default 0.01 = unchanged) and VAL (1 = --mitbih_val: fold 0 of a stratified 5-fold split of the
# training file held out as validation, 80 / 20; the last-epoch validation macro-F1 goes into RESULT as val_f1; the test file is still
# tested once with the last-epoch weights). The run folder tag carries COND, LR and VAL so concurrent runs never share a folder.
# run_mitbih3.sh (MODI 2026-10-29, dual-path batch): copy of run_mitbih2.sh + the dual-path models with the B-form settings
# (aux loss weight AUX = 0, --neo_grad 1.0): B form spkneo_<lif|flif|pop_lif|pop_flif> (+ spkneo_lif_nomem) and [NSMT hippocampus
# T=4] nsmt4_<...> (+ nsmt4_lif_nomem), same flags as scripts/run_rhythm_addneo.sh; the other conditions keep AUX = 0.1.
# run_mitbih2.sh (MODI 2026-10-27, generalization batch): copy of run_mitbih.sh + the CinC conditions spk_ssa (Spikformer-style
# SSA, T_h 4), mix_<lif|flif|pop_lif|pop_flif>_bidir (OR) and mixlinmx_<lif|flif|pop_lif|pop_flif> (charge-difference fusion),
# same flags as scripts/run_rhythm6.sh; everything else (ECG framework training, last-epoch test) unchanged.
# Training = the ECG framework's clean 3-seed setting (ECG/scripts/_run_mitbih_3seed.sh): 30 epochs, cosine schedule,
# bs 512, lr 0.01, emb 384, patch 32 (11 tokens), keep_ratio 0.15, aux weight 0.1, CAL-weighted CE; the last-epoch
# weights are tested on the 30% test file (per-epoch "val" columns are that test file; nothing is selected on them).
# Only the condition flags differ.
# usage: COND=<cond> run_mitbih.sh <seed> <gpu>
#   COND: base | neo_lif_both | neo_flif_both | neo_lif_mlp | neo_flif_mlp | no_neo | hippo_only   (default base)
#         stage 6: neo_pop_both | bidir_lif_both | bidir_flif_both | bidir_pop_both  (population f-LIF, bidirectional neocortex)
#   env:  ALPHA (0.5) NEO_TAU (2.0) FDE (pred) H (1.0) MEM (0) POP_TAUS (4,8,16,32) SUITE EPOCHS (30) RES LOG DATA PY THREADS
set -u
S=${1:?}; GPU=${2:?}
W="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"  # task root (nsmt_flif_v1/classification)
R="$(cd "$W/../.." && pwd)"  # NSMT root
PY=${PY:-/home/yschoi/.conda/envs/snn_recall/bin/python}   # Python 3.10, torch 1.12.0+cu113, spikingjelly cupy backend
export LD_LIBRARY_PATH="$(dirname "$(dirname "$PY")")/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
COND=${COND:-base}; ALPHA=${ALPHA:-0.5}; AUX=0.1
NEOX="--neo_tau ${NEO_TAU:-2.0} --fde_method ${FDE:-pred} --fde_step ${H:-1.0} --fde_memory ${MEM:-0}"
case $COND in
  base)          CF="" ;;
  neo_lif_both)  CF="--neo_neuron lif  --neo_where both $NEOX" ;;
  neo_flif_both) CF="--neo_neuron flif --neo_where both --neo_alpha $ALPHA $NEOX" ;;
  neo_lif_mlp)   CF="--neo_neuron lif  --neo_where mlp  $NEOX" ;;
  neo_flif_mlp)  CF="--neo_neuron flif --neo_where mlp  --neo_alpha $ALPHA $NEOX" ;;
  no_neo)        CF="--no_neo" ;;                                  # ECG framework ablation: no neocortex, no cross-attention
  hippo_only)    CF="--hippo_only" ;;                              # MODI decision 7: no neocortex, key/value = hippocampus
  neo_pop_both)  CF="--neo_neuron pop_flif --neo_where both --neo_alpha $ALPHA --pop_taus ${POP_TAUS:-4,8,16,32} $NEOX" ;;   # stage 6
  bidir_lif_both)  CF="--neo_bidir --neo_neuron lif  --neo_where both $NEOX" ;;
  bidir_flif_both) CF="--neo_bidir --neo_neuron flif --neo_where both --neo_alpha $ALPHA $NEOX" ;;
  bidir_pop_both)  CF="--neo_bidir --neo_neuron pop_flif --neo_where both --neo_alpha $ALPHA --pop_taus ${POP_TAUS:-4,8,16,32} $NEOX" ;;
  spk_ssa)           CF="--model myModel --hippo_ssa --hippo_T 4" ;;                                # MODI 2026-10-27
  mix_pop_lif_bidir) CF="--model neoMixer --mixer pop_lif --mixer_bidir --pop_soma_init 0.5" ;;
  mix_pop_flif_bidir) CF="--model neoMixer --mixer pop_flif --mixer_bidir --neo_alpha $ALPHA --pop_soma_init 1.0" ;;
  mixlinmx_lif)      CF="--model neoMixer --mixer lif --mixer_bidir --mixer_comb linmx" ;;
  mixlinmx_flif)     CF="--model neoMixer --mixer flif --mixer_bidir --neo_alpha $ALPHA --mixer_comb linmx" ;;
  mixlinmx_pop_lif)  CF="--model neoMixer --mixer pop_lif --mixer_bidir --pop_soma_init 0.5 --mixer_comb linmx" ;;
  mixlinmx_pop_flif) CF="--model neoMixer --mixer pop_flif --mixer_bidir --neo_alpha $ALPHA --pop_soma_init 1.0 --mixer_comb linmx" ;;
  mixall_lif_bidir)  CF="--model neoMixer --mixer lif --mixer_bidir --neo_alpha $ALPHA $NEOX --neuron_scope all" ;;   # MODI 2026-10-29:
  mixall_flif_bidir) CF="--model neoMixer --mixer flif --mixer_bidir --neo_alpha $ALPHA $NEOX --neuron_scope all" ;;  # the neuron in
  mixall_pop_lif_bidir)  CF="--model neoMixer --mixer pop_lif --mixer_bidir --pop_soma_init 0.5 $NEOX --neuron_scope all" ;;   # every layer
  mixall_pop_flif_bidir) CF="--model neoMixer --mixer pop_flif --mixer_bidir --neo_alpha $ALPHA --pop_soma_init 1.0 $NEOX --neuron_scope all" ;;
  mixlb_flif_bidir)  CF="--model neoMixer --mixer flif --mixer_bidir --neo_alpha $ALPHA $NEOX --neuron_scope lifbase" ;;   # control: spikeDE
  mixlb_pop_lif_bidir)  CF="--model neoMixer --mixer pop_lif --mixer_bidir --pop_soma_init 0.5 $NEOX --neuron_scope lifbase" ;;   # LIF outside
  mixlb_pop_flif_bidir) CF="--model neoMixer --mixer pop_flif --mixer_bidir --neo_alpha $ALPHA --pop_soma_init 1.0 $NEOX --neuron_scope lifbase" ;;
  spkneo_lif)        AUX=0; CF="--model myModel --neo_neuron lif --neo_where both --hippo_T 4 --hippo_xattn --hippo_xattn_mode cat --neo_grad 1.0" ;;
  spkneo_flif)       AUX=0; CF="--model myModel --neo_neuron flif --neo_where both --neo_alpha $ALPHA --hippo_T 4 --hippo_xattn --hippo_xattn_mode cat --neo_grad 1.0" ;;
  spkneo_pop_lif)    AUX=0; CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode cat --neo_grad 1.0" ;;
  spkneo_pop_flif)   AUX=0; CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha $ALPHA --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode cat --neo_grad 1.0" ;;
  spkneo_lif_nomem)  AUX=0; CF="--model myModel --neo_neuron lif --neo_where both --hippo_T 4 --hippo_xattn --hippo_xattn_mode cat --neo_grad 1.0 --neo_memoryless" ;;
  nsmt4_lif)         AUX=0; CF="--model myModel --neo_neuron lif --neo_where both --hippo_T 4 --hippo_xattn --neo_grad 1.0" ;;
  nsmt4_flif)        AUX=0; CF="--model myModel --neo_neuron flif --neo_where both --neo_alpha $ALPHA --hippo_T 4 --hippo_xattn --neo_grad 1.0" ;;
  nsmt4_pop_lif)     AUX=0; CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --neo_grad 1.0" ;;
  nsmt4_pop_flif)    AUX=0; CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha $ALPHA --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --neo_grad 1.0" ;;
  nsmt4q_pop_lif)    AUX=0; CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0" ;;   # MODI 2026-11-01
  nsmt4q_pop_flif)   AUX=0; CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha $ALPHA --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0" ;;
  nsmt4q_pop_lif_hattn)  AUX=0; CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --head_pool attn" ;;   # MODI 2026-11-04 (H2)
  nsmt4q_pop_flif_hattn) AUX=0; CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha $ALPHA --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --head_pool attn" ;;
  nsmt4q_pop_lif_msh)   AUX=0; CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --res_mode ms" ;;   # MODI 2026-11-08 (membrane shortcut)
  nsmt4q_pop_lif_msn)   AUX=0; CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms" ;;
  nsmt4q_pop_lif_mshn)  AUX=0; CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --res_mode ms --neo_res ms" ;;
  nsmt4q_pop_flif_msh)  AUX=0; CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha $ALPHA --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --res_mode ms" ;;
  nsmt4q_pop_flif_msn)  AUX=0; CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha $ALPHA --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms" ;;
  nsmt4q_pop_lif_msn_sde)   AUX=0; CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif" ;;   # MODI 2026-11-18 (SpikeDE basis)
  nsmt4q_pop_flif_msn_sde)  AUX=0; CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha $ALPHA --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif" ;;   # MODI 2026-11-18 (SpikeDE basis)
  nsmt4q_pop_lif_msn_sde_nc)     AUX=0; CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif --neo_current 1" ;;   # MODI 2026-11-21 (4-2 (가))
  nsmt4q_pop_flif_msn_sde_nc)    AUX=0; CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha $ALPHA --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif --neo_current 1" ;;   # MODI 2026-11-21 (4-2 (가))
  nsmt4q_pop_lif_msn_sde_ncna)   AUX=0; CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif --neo_current 1 --hippo_attn 0" ;;   # MODI 2026-11-21 (4-2 (나))
  nsmt4q_pop_flif_msn_sde_ncna)  AUX=0; CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha $ALPHA --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif --neo_current 1 --hippo_attn 0" ;;   # MODI 2026-11-21 (4-2 (나))
  nsmt4q_pop_lif_msn_aux)   AUX=0.1; CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms" ;;   # MODI 2026-11-19 (aux loss): NSMT default 0.9 CE + 0.1 MSE
  nsmt4q_pop_lif_msn_sde_aux)   AUX=0.1; CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif" ;;   # MODI 2026-11-19 (aux loss): NSMT default 0.9 CE + 0.1 MSE
  nsmt4q_pop_flif_msn_aux)  AUX=0.1; CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha $ALPHA --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms" ;;   # MODI 2026-11-19 (aux loss): NSMT default 0.9 CE + 0.1 MSE
  nsmt4q_pop_flif_msn_sde_aux)  AUX=0.1; CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha $ALPHA --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif" ;;   # MODI 2026-11-19 (aux loss): NSMT default 0.9 CE + 0.1 MSE
  nsmt4q_pop_lif_msn_auxf)   AUX=0.1; CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --keep_ratio 0" ;;   # MODI 2026-11-19 (full-signal aux): AUX 0.1, raw patches (overrides the fixed 0.15)
  nsmt4q_pop_lif_msn_sde_auxf)   AUX=0.1; CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif --keep_ratio 0" ;;   # MODI 2026-11-19 (full-signal aux): AUX 0.1, raw patches (overrides the fixed 0.15)
  nsmt4q_pop_flif_msn_auxf)  AUX=0.1; CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha $ALPHA --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --keep_ratio 0" ;;   # MODI 2026-11-19 (full-signal aux): AUX 0.1, raw patches (overrides the fixed 0.15)
  nsmt4q_pop_flif_msn_sde_auxf)  AUX=0.1; CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha $ALPHA --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif --keep_ratio 0" ;;   # MODI 2026-11-19 (full-signal aux): AUX 0.1, raw patches (overrides the fixed 0.15)
  nsmt4q_pop_lif_msn_sde_nomem_auxf) AUX=0.1; CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif --keep_ratio 0 --neo_memoryless" ;;   # MODI 2026-11-20 (aux-target memory check): the _sde_auxf model, Neocortex without memory
  nsmt4q_pop_lif_msn_sde_nshuf_auxf) AUX=0.1; CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif --keep_ratio 0 --neo_shuffle" ;;   # MODI 2026-11-20 (aux-target memory check): the _sde_auxf model, Neocortex reads the tokens in a shuffled order
  nsmt4q_pop_flif_msn_sde_nomem_auxf) AUX=0.1; CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha $ALPHA --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif --keep_ratio 0 --neo_memoryless" ;;   # MODI 2026-11-20 (aux-target memory check): the _sde_auxf model, Neocortex without memory
  nsmt4q_pop_flif_msn_sde_nshuf_auxf) AUX=0.1; CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha $ALPHA --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif --keep_ratio 0 --neo_shuffle" ;;   # MODI 2026-11-20 (aux-target memory check): the _sde_auxf model, Neocortex reads the tokens in a shuffled order
  nsmt4q_pop_flif_mshn) AUX=0; CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha $ALPHA --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --res_mode ms --neo_res ms" ;;
  nsmt4q_pop_lif_msn_freq)AUX=0; CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_band freq" ;;   # MODI 2026-11-13 (frequency bands)
  nsmt4q_pop_lif_msn_same)AUX=0; CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_band same" ;;
  nsmt4q_pop_lif_msn_rev) AUX=0; CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_band rev" ;;
  nsmt4q_pop_flif_msn_freq)AUX=0; CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha $ALPHA --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_band freq" ;;
  nsmt4q_pop_flif_msn_same)AUX=0; CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha $ALPHA --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_band same" ;;
  nsmt4q_pop_flif_msn_rev)AUX=0; CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha $ALPHA --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_band rev" ;;
  nsmt4q_pop_lif_msn_stft)     AUX=0; CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_band stft" ;;   # MODI 2026-11-13 (STFT test): (na) soma, tau 4-32 / (ga) no soma, tau 2 / (ga) control
  nsmt4q_pop_lif_msn_fire_stft)AUX=0; CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_band stft --neo_pop fire --pop_taus 2,2,2,2" ;;
  nsmt4q_pop_lif_msn_fire_same)AUX=0; CF="--model myModel --neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_band same --neo_pop fire --pop_taus 2,2,2,2" ;;
  nsmt4q_pop_flif_msn_stft)    AUX=0; CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha $ALPHA --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_band stft" ;;
  nsmt4q_pop_flif_msn_fire_stft)AUX=0; CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha $ALPHA --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_band stft --neo_pop fire --pop_taus 2,2,2,2" ;;
  nsmt4q_pop_flif_msn_fire_same)AUX=0; CF="--model myModel --neo_neuron pop_flif --neo_where both --neo_alpha $ALPHA --pop_soma_init 1.0 --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neo_band same --neo_pop fire --pop_taus 2,2,2,2" ;;
  nsmt4_lif_nomem)   AUX=0; CF="--model myModel --neo_neuron lif --neo_where both --hippo_T 4 --hippo_xattn --neo_grad 1.0 --neo_memoryless" ;;
  spkall_lif)        CF="--model myModel --hippo_ssa --hippo_T 4 --neuron_all lif" ;;
  spkall_flif)       CF="--model myModel --hippo_ssa --hippo_T 4 --neuron_all flif --neo_alpha $ALPHA" ;;
  spkall_pop_lif)    CF="--model myModel --hippo_ssa --hippo_T 4 --neuron_all pop_lif --pop_soma_init 0.5" ;;
  spkall_pop_flif)   CF="--model myModel --hippo_ssa --hippo_T 4 --neuron_all pop_flif --neo_alpha $ALPHA --pop_soma_init 1.0" ;;
  mix_*)                                                              # stage 7: mix_<none|lif|flif|pop>_<fwd|bidir>[_L<blocks>]
    IFS=_ read -r _ MK MD ML <<< "$COND"; [ "$MK" = pop ] && MK=pop_flif
    CF="--model neoMixer --mixer $MK --neo_alpha $ALPHA --pop_taus ${POP_TAUS:-4,8,16,32} $NEOX"
    [ "$MD" = bidir ] && CF="$CF --mixer_bidir"
    [ -n "${ML:-}" ] && LAYERS=${ML#L} ;;
  rd_*)                                                               # MODI 2026-11-27 (approved plan 1-snuggly-galaxy.md):
    RB=${COND#rd_}; RX=""; AUX=0                                      # rd_<lif|flif|pop_lif>_<spk|mem|memd>[_acc] = the msn SpikeDE
    CX=""; case $RB in *_kd_nml) RB=${RB%_kd_nml}; CX="--neo_kd_w ${KDW:-} --neo_memoryless" ;; *_kd_nshuf) RB=${RB%_kd_nshuf}; CX="--neo_kd_w ${KDW:-} --neo_shuffle" ;;   # MODI 2026-12-13
      *_kd_ntrep) RB=${RB%_kd_ntrep}; CX="--neo_kd_w ${KDW:-} --neo_trep 4" ;; *_ntrep) RB=${RB%_ntrep}; CX="--neo_trep 4" ;;   # MODI 2026-12-13
      *_tepsl) RB=${RB%_tepsl}; CX="--neo_tau_eps layer" ;; *_tepsu) RB=${RB%_tepsu}; CX="--neo_tau_eps unit" ;;   # MODI 2026-12-13
      *_nml) RB=${RB%_nml}; CX="--neo_memoryless" ;; *_nshuf) RB=${RB%_nshuf}; CX="--neo_shuffle" ;; *_bdmean|*_bdsum|*_bdbnsum|*_bdhalf|*_bdgate) BM=${RB##*_bd}; RB=${RB%_bd*}; CX="--neo_bidir_merge $BM" ;;
      *_ltau) RB=${RB%_ltau}; CX="--neo_learn_tau 1" ;; *_nqu) RB=${RB%_nqu}; CX="--neo_query_u0 1" ;;
      *_lfnml) RB=${RB%_lfnml}; CX="--neo_late_fuse 1 --neo_memoryless" ;; *_lf) RB=${RB%_lf}; CX="--neo_late_fuse 1" ;;   # MODI 2026-12-15
      *_npos) RB=${RB%_npos}; CX="--neo_memoryless --neo_qpos 1" ;;   # MODI 2026-12-15
      *_qpos) RB=${RB%_qpos}; CX="--neo_qpos 1" ;;   # MODI 2026-12-29 (qa39): the carried state + the position vector
      *_nmlcal) RB=${RB%_nmlcal}; CX="--neo_memoryless --neo_mcal 1" ;;   # MODI 2026-12-23 (qa27 M_cal)
      *_mtqm) RB=${RB%_mtqm}; CX="--neo_mtq member" ;; *_mtqs) RB=${RB%_mtqs}; CX="--neo_mtq soma" ;;   # MODI 2026-12-21 (qa22)
      *_nqk) RB=${RB%_nqk}; CX="--neo_key_neo 1" ;;   # MODI 2026-12-23 (qa29 X1)
      *_qr16|*_qr32|*_qr64) CX="--neo_qrank ${RB##*_qr}"; RB=${RB%_qr*} ;;   # MODI 2026-12-29 (qa40): low-rank membrane query
      *_kv) RB=${RB%_kv}; CX="@kv" ;;   # MODI 2026-12-28 (qa38 KVs): '@kv' is a marker, never an option (see the CF line below)
      *_q0) RB=${RB%_q0}; CX="--neo_qform soma_proj" ;; *_q1) RB=${RB%_q1}; CX="--neo_qform branch_proj" ;; *_q2) RB=${RB%_q2}; CX="--neo_qform branch_proj_lif" ;;   # MODI 2026-12-23 (qa31)
      *_nkm) RB=${RB%_nkm}; CX="--neo_key_mem graded" ;; *_nkms) RB=${RB%_nkms}; CX="--neo_key_mem lif" ;;   # MODI 2026-12-24 (qa33)
      *_dendq) RB=${RB%_dendq}; CX="--neo_dend lif" ;; *_dend) RB=${RB%_dend}; CX="--neo_dend graded" ;;   # MODI 2026-12-24 (qa35)
      *_fill) RB=${RB%_fill}; CX="--neo_init first" ;; *_hq) RB=${RB%_hq}; CX="--neo_from_hippo 1" ;; *_kd) RB=${RB%_kd}; CX="--neo_kd_w ${KDW:-}" ;; esac   # MODI 2026-12-11   # MODI 2026-11-30 (bidirectional / learnable tau)   # MODI 2026-11-30
    [[ $RB == *_acc ]] && { RB=${RB%_acc}; RX="--aux_past rand"; AUX=0.1; }   # base (rd_pop_lif_spk = nsmt4q_pop_lif_msn_sde) with that
    RR=${RB##*_}; RN=${RB%_*}                                         # Neocortex neuron and readout; _acc = accumulation aux, 0.9 CE + 0.1 MSE
    case $RN in lif) NF="--neo_neuron lif --neo_where both" ;; flif) NF="--neo_neuron flif --neo_where both --neo_alpha $ALPHA" ;;
      pop_lif) NF="--neo_neuron pop_lif --neo_where both --pop_soma_init 0.5" ;;
      flif7) ALPHA=0.7; NF="--neo_neuron flif --neo_where both --neo_alpha 0.7" ;;                          # MODI 2026-12-02 (neuron swap)
      selflif) ALPHA=0.7; NF="--neo_neuron sel_flif --neo_where both --neo_alpha 0.7 --neo_sel_q 0.5 --neo_sel_stat pearson --neo_sel_axis shared" ;;
      dh) NF="--neo_neuron pop_lif --neo_where both --pop_soma_init 0.5 --neo_dh 1 --tau_lr 0.02" ;;
      *) echo "bad cond $COND"; exit 1 ;; esac
    case $RR in spk) ;; mem|memd|memr|spkd) RX="--neo_readout $RR${RX:+ $RX}" ;; *) echo "bad cond $COND"; exit 1 ;; esac   # MODI 2026-12-13: + memr / spkd
    if { [ "$RR" = memr ] || [ "$RR" = spkd ]; } && { [ "$RN" != pop_lif ] || [ -n "$CX" ] || [ "$RX" != "--neo_readout $RR" ]; }; then echo "bad cond $COND: rd_pop_lif_memr / rd_pop_lif_spkd only"; exit 1; fi   # MODI 2026-12-13
    if [[ $CX == *"--neo_trep"* || $CX == --neo_tau_eps* ]] && { [ "$RN" != pop_lif ] || [ "$RR" != memd ] || [ "$RX" != "--neo_readout memd" ]; }; then echo "bad cond $COND: _ntrep / _teps* for rd_pop_lif_memd only"; exit 1; fi   # MODI 2026-12-13
    if [ "$RN" = dh ] && { [ "$RR" != memd ] || [ -n "$CX" ] || [ "$RX" != "--neo_readout memd" ]; }; then echo "bad cond $COND: rd_dh_memd only"; exit 1; fi   # MODI 2026-12-02
    if [[ $CX == --neo_bidir_merge* ]] && { [ "$RR" != memd ] || [[ $RX == *aux_past* ]]; }; then echo "bad cond $COND: _bd<m> needs the memd readout without _acc"; exit 1; fi   # MODI 2026-11-30
    if [ "$CX" = "--neo_learn_tau 1" ] && [ "$RN" != lif ] && [ "$RN" != pop_lif ]; then echo "bad cond $COND: _ltau for lif / pop_lif only"; exit 1; fi   # MODI 2026-11-30
    if [ "$CX" = "--neo_query_u0 1" ] && { [ "$RN" != pop_lif ] || [ "$RR" != memd ] || [ "$RX" != "--neo_readout memd" ]; }; then echo "bad cond $COND: _nqu for rd_pop_lif_memd only"; exit 1; fi   # MODI 2026-12-10
    if [[ $CX == "--neo_late_fuse 1"* || $CX == *"--neo_qpos 1" ]] && { [ "$RN" != pop_lif ] || [ "$RR" != memd ] || [ "$RX" != "--neo_readout memd" ]; }; then echo "bad cond $COND: _lf / _lfnml / _npos / _qpos for rd_pop_lif_memd only"; exit 1; fi   # MODI 2026-12-15
    if [[ $CX == "--neo_mtq "* ]] && { [ "$RN" != pop_lif ] || [ "$RR" != memd ] || [ "$RX" != "--neo_readout memd" ]; }; then echo "bad cond $COND: _mtqm / _mtqs for rd_pop_lif_memd only"; exit 1; fi   # MODI 2026-12-21 (qa22)
    if [[ $CX == *"--neo_mcal 1" ]] && { [ "$RN" != pop_lif ] || [ "$RR" != memd ] || [ "$RX" != "--neo_readout memd" ]; }; then echo "bad cond $COND: _nmlcal for rd_pop_lif_memd only"; exit 1; fi   # MODI 2026-12-23 (qa27 M_cal)
    if [ "$CX" = "--neo_key_neo 1" ] && { [ "$RN" != pop_lif ] || [ "$RR" != spk ] || [ -n "$RX" ]; }; then echo "bad cond $COND: _nqk for rd_pop_lif_spk only"; exit 1; fi   # MODI 2026-12-23 (qa29 X1)
    if [[ $CX == "--neo_qform "* ]] && { [ "$RN" != pop_lif ] || [ "$RR" != memd ] || [ "$RX" != "--neo_readout memd" ]; }; then echo "bad cond $COND: _q0 / _q1 / _q2 for rd_pop_lif_memd only"; exit 1; fi   # MODI 2026-12-23 (qa31)
    if [[ $CX == "--neo_qrank "* ]] && { [ "$RN" != pop_lif ] || [ "$RR" != mem ] || [ "$RX" != "--neo_readout mem" ]; }; then echo "bad cond $COND: _qr16 / _qr32 / _qr64 for rd_pop_lif_mem only"; exit 1; fi   # MODI 2026-12-29 (qa40)
    if [[ $CX == "--neo_key_mem "* ]] && { [ "$RN" != pop_lif ] || [ "$RR" != memd ] || [ "$RX" != "--neo_readout memd" ]; }; then echo "bad cond $COND: _nkm / _nkms for rd_pop_lif_memd only"; exit 1; fi   # MODI 2026-12-24 (qa33)
    if [[ $CX == "--neo_dend "* ]] && { [ "$RN" != pop_lif ] || [ "$RR" != memd ] || [ "$RX" != "--neo_readout memd" ]; }; then echo "bad cond $COND: _dend / _dendq for rd_pop_lif_memd only"; exit 1; fi   # MODI 2026-12-24 (qa35)
    if [[ $CX == "--neo_init first" || $CX == "--neo_from_hippo 1" || $CX == --neo_kd_w* ]] && { [ "$RN" != pop_lif ] || [ "$RR" != memd ] || [ "$RX" != "--neo_readout memd" ]; }; then echo "bad cond $COND: _fill / _hq / _kd for rd_pop_lif_memd only"; exit 1; fi   # MODI 2026-12-11
    if [[ $CX == --neo_kd_w* ]]; then [[ ${KDW:-} =~ ^([0-9]+(\.[0-9]+)?|\.[0-9]+)$ ]] && awk -v v="$KDW" 'BEGIN{exit !(v+0>0)}' || { echo "_kd needs KDW, a plain decimal > 0"; exit 1; }; fi   # MODI 2026-12-11
    if [ "$CX" = "@kv" ]; then   # MODI 2026-12-28 (qa38 / E40, KVs): rd_pop_lif_spk with the two attention inputs exchanged -- queries from
      #   the hippocampus embedding spikes (current patch), keys AND values from the last Neocortex layer's soma spikes (state path);
      #   --hippo_xattn_mode replace = the key / value form of model.py; every module, parameter count and other option as rd_pop_lif_spk
      { [ "$RN" = pop_lif ] && [ "$RR" = spk ] && [ -z "$RX" ]; } || { echo "bad cond $COND: _kv for rd_pop_lif_spk only"; exit 1; }
      CF="--model myModel $NF --hippo_T 4 --hippo_xattn --hippo_xattn_mode replace --neo_grad 1.0 --neo_res ms --neuron_all lif"
    else
    CF="--model myModel $NF --hippo_T 4 --hippo_xattn --hippo_xattn_mode query --neo_grad 1.0 --neo_res ms --neuron_all lif${RX:+ $RX}${CX:+ $CX}"
    fi ;;
  *) echo "bad cond $COND"; exit 1 ;;
esac
HT=${HT:-}                              # MODI 2026-12-24 (qa33): unset = unchanged (T_h 4)
if [ -n "$HT" ]; then
  [ "$HT" = 1 ] || [ "$HT" = 2 ] || { echo "HT: 1 or 2 (unset = T_h 4)"; exit 1; }
  [ "$COND" = rd_pop_lif_memd ] || [ "$COND" = spkall_lif ] || [[ $COND =~ ^rd_pop_lif_memd_(nml|npos|qpos)$ ]] || { echo "HT: rd_pop_lif_memd (also _nml / _npos / _qpos) and spkall_lif only"; exit 1; }   # MODI 2026-12-29 (qa39): + the suffixes
  [[ $CF == *"--hippo_T 4 "* ]] || { echo "HT: no --hippo_T 4 in the condition"; exit 1; }
  [ "$(grep -o -- '--hippo_T [0-9]*' <<< "$CF" | wc -l)" = 1 ] || { echo "HT: --hippo_T not exactly once in the condition"; exit 1; }   # MODI 2026-12-24 (qa33, Codex BV P2)
  CF="${CF/--hippo_T 4 /--hippo_T $HT }"
  [ "$(grep -o -- '--hippo_T [0-9]*' <<< "$CF")" = "--hippo_T $HT" ] || { echo "HT: --hippo_T $HT not set exactly once"; exit 1; }
fi
LAYERS=${LAYERS:-1}
PE=${PE:-0}                             # MODI 2026-11-20: default = no relative position bias (user decision 11-20)
if [ "$PE" != 0 ] && [ "$PE" != 1 ]; then echo "PE: 0 (default, no relative position bias) or 1 (bias on, as before 11-20)"; exit 1; fi
PEF=""; [ "$PE" = 0 ] && PEF="--ssa_pe 0"
WDX=${WDX:-1}                           # MODI 2026-11-21: default = hyperparameter range 1 (adopted); WDX=0 = before 11-21
if [ "$WDX" != 0 ] && [ "$WDX" != 1 ]; then echo "WDX: 1 (default, BN / bias without weight decay) or 0 (as before 11-21)"; exit 1; fi
if [[ $CF == *"--neo_learn_tau 1"* ]] && [ "$WDX" != 1 ]; then echo "_ltau needs WDX=1 (no weight decay on the time constants)"; exit 1; fi   # MODI 2026-11-30
if [[ $CF == *"--neo_tau_eps"* ]] && [ "$WDX" != 1 ]; then echo "_teps* needs WDX=1 (no weight decay on the time constants)"; exit 1; fi   # MODI 2026-12-13
R1F=""; WXT=""; [ "$WDX" = 1 ] && { R1F="--wd_exclude_1d 1"; WXT=_wdx; }
if [ -n "${VPE:-}" ]; then echo "VPE: ETT only"; exit 1; fi
BS=${BS:-}; WU=${WU:-}                  # MODI 2026-11-23 (hyperparameter range 2): unset = unchanged
if [ -n "$BS" ]; then [[ $BS =~ ^[1-9][0-9]*$ ]] || { echo "BS: batch size, a positive integer (unset = 512)"; exit 1; }; fi
if [ -n "$WU" ]; then [[ $WU =~ ^(0|[1-9][0-9]*)$ ]] || { echo "WU: cosine warmup epochs, a whole number >= 0 (unset = 6 of 30)"; exit 1; }; fi
AUXS=${AUXS:-}                          # MODI 2026-11-20 (aux-target memory check): unset = unchanged
if [ -n "$AUXS" ]; then
  [[ $AUXS =~ ^-?[1-9][0-9]*$ ]] || { echo "AUXS: a nonzero integer (unset = the token itself)"; exit 1; }
  [[ $COND == *_auxf ]] || { echo "AUXS: _auxf conditions only"; exit 1; }
fi
if [[ ${CX:-} == "--neo_dend "* ]]; then   # MODI 2026-12-24 (qa35; Codex BX-16): _dend / _dendq need their own SUITE (no stored name: rd*, qa1*,
  #   qa2*, qa30-qa34*) and no RES / LOG inside such a folder, checked on the normalized path (realpath -m)
  case ${SUITE:-} in ''|flif-v1-mitbih-rd*|flif-v1-mitbih-qa1*|flif-v1-mitbih-qa2*|flif-v1-mitbih-qa3[0-4]*) echo "SUITE: _dend / _dendq need their own suite (not flif-v1-mitbih-rd* / qa1* / qa2* / qa30-qa34*)"; exit 1 ;; esac
  for v in "${RES:-}" "${LOG:-}"; do
    [ -z "$v" ] && continue
    rv=$(realpath -m -- "$v") || { echo "RES / LOG: realpath failed"; exit 1; }
    case "$rv/" in */flif-v1-mitbih-rd*/*|*/flif-v1-mitbih-qa1*/*|*/flif-v1-mitbih-qa2*/*|*/flif-v1-mitbih-qa3[0-4]*/*) echo "RES / LOG: not in the stored MIT-BIH folders for _dend / _dendq"; exit 1 ;; esac
  done
fi
SUITE=${SUITE:-flif-v1-mitbih-query-$(date +%Y%m%d)}
EPOCHS=${EPOCHS:-30}
LR=${LR:-0.01}; VAL=${VAL:-0}; VF=""; [ "$VAL" = 1 ] && VF="--mitbih_val"
TLAST=${TLAST:-}                        # MODI 2026-12-28 (qa38): 1 = the test file is evaluated once, after the last epoch (--test_last 1); unset = unchanged
if [ -n "$TLAST" ]; then [ "$TLAST" = 1 ] && [ "$VAL" = 0 ] || { echo "TLAST: 1 with VAL=0 only (unset = the test file is also evaluated after every epoch)"; exit 1; }; VF="--test_last 1"; fi
PATCH=${PATCH:-}; STRIDE=${STRIDE:-}; TAULR=${TAULR:-}   # MODI 2026-12-02 (neuron swap): unset = unchanged
if [ -n "$PATCH" ]; then [[ $PATCH =~ ^[1-9][0-9]*$ ]] && [ $((PATCH % 2)) -eq 0 ] && [ "$PATCH" -le 48 ] || { echo "PATCH: an even number 2-48 (unset = 32)"; exit 1; }; fi
if [ -n "$STRIDE" ]; then PEFF=${PATCH:-32}
  [[ $STRIDE =~ ^[1-9][0-9]*$ ]] && [ "$STRIDE" -le "$PEFF" ] && { [ $((STRIDE * 2)) -ne "$PEFF" ] || [ -n "${LPAD:-}" ]; } || { echo "STRIDE: a positive integer <= the patch $PEFF, not patch / 2 (the default: leave STRIDE unset) unless LPAD is set"; exit 1; }; fi   # MODI 2026-12-15: patch / 2 allowed with LPAD
if [ -n "$TAULR" ]; then [[ $TAULR =~ ^[0-9]*\.?[0-9]+([eE]-?[0-9]+)?$ ]] && awk -v v="$TAULR" 'BEGIN{exit !(v+0>0)}' || { echo "TAULR: a number > 0"; exit 1; }
  [[ $CF == *"--neo_learn_tau 1"* ]] || { echo "TAULR: _ltau conditions only"; exit 1; }; fi
if [[ $CF == *"--tau_lr"* || -n "$TAULR" ]] && [ "$WDX" != 1 ]; then echo "--tau_lr needs WDX=1 (no weight decay on the time constants)"; exit 1; fi
NX="${PATCH:+_p$PATCH}${STRIDE:+_s$STRIDE}${TAULR:+_tlr$TAULR}"; NXF="${PATCH:+--patch_size $PATCH}${STRIDE:+ --token_step $STRIDE --token_pad 1}${TAULR:+ --tau_lr $TAULR}"
HWD=${HWD:-}; DROP=${DROP:-}            # MODI 2026-12-10 (MIT-BIH with the ETT recipe): unset = unchanged
if [ -n "$HWD" ]; then [[ $HWD =~ ^(0|[1-9][0-9]*)(\.[0-9]+)?$ ]] || { echo "HWD: head weight decay, a number >= 0 (e.g. 10)"; exit 1; }
  [ "$WDX" = 1 ] || { echo "HWD needs WDX=1"; exit 1; }; fi
if [ -n "$DROP" ]; then [[ $DROP =~ ^0\.[0-9]*[1-9]$ ]] || { echo "DROP: head dropout, a number in (0, 1) written as 0.x (e.g. 0.1)"; exit 1; }; fi
NX="$NX${HWD:+_hwd$HWD}${DROP:+_hdo$DROP}"; NXF="$NXF${HWD:+ --head_wd $HWD}${DROP:+ --cls_head_dropout $DROP}"
PT=${PT:-}; KDW=${KDW:-}                # MODI 2026-12-11 (user requests 12-11 item 2 / idea B): unset = unchanged
if [ -n "$PT" ]; then [[ $CF == *"--neo_neuron pop_lif"* || $CF == *"--neo_neuron pop_flif"* ]] || { echo "PT: population Neocortex conditions only"; exit 1; }
  [[ $PT =~ ^[0-9]+(\.[0-9]+)?(,[0-9]+(\.[0-9]+)?){3}$ ]] && awk -v s="$PT" 'BEGIN{n=split(s,a,","); for(i=1;i<=n;i++) if(a[i]+0<=1) exit 1}' || { echo "PT: 4 comma-separated time constants, each > 1"; exit 1; }
  [ "$PT" != "4,8,16,32" ] || { echo "PT: 4,8,16,32 is the default (leave PT unset)"; exit 1; }; fi
if [ -n "$KDW" ] && [[ $CF != *"--neo_kd_w"* ]]; then echo "KDW: _kd conditions only"; exit 1; fi
if [[ $CF == *"--neo_kd_w"* ]] && [ "$WDX" != 1 ]; then echo "_kd needs WDX=1"; exit 1; fi
NX="$NX${PT:+_pt${PT//,/-}}${KDW:+_kdw$KDW}"; NXF="$NXF${PT:+ --pop_taus $PT}"
ASM=${ASM:-}; LPAD=${LPAD:-}            # MODI 2026-12-13 (user request 12-12 item 6): unset = unchanged
if [ -n "$ASM" ]; then [[ $ASM =~ ^[0-9]*\.?[0-9]+$ ]] && awk -v v="$ASM" 'BEGIN{exit !(v+0>0 && v+0!=1)}' || { echo "ASM: a plain decimal > 0, not 1"; exit 1; }
  [[ $COND == rd_* ]] || { echo "ASM: rd_* conditions only"; exit 1; }; fi
if [ -n "$LPAD" ]; then [[ $LPAD =~ ^[1-9][0-9]*$ ]] && [ -n "$PATCH" ] && [ -n "$STRIDE" ] && [ "$LPAD" -lt "$PATCH" ] || { echo "LPAD: a whole number 1 .. PATCH-1, with PATCH and STRIDE set"; exit 1; }; fi
EX=""; [ "$EPOCHS" != 30 ] && EX="_e$EPOCHS"
NX="$NX${ASM:+_asm$ASM}${LPAD:+_lp$LPAD}${HT:+_ht$HT}$EX"; NXF="$NXF${ASM:+ --attn_scale_mult $ASM}${LPAD:+ --token_lpad $LPAD}"
TG=${COND}_lr${LR}_v${VAL}${AUXS:+_s$AUXS}$WXT${BS:+_b$BS}${WU:+_w$WU}$NX
RES=${RES:-$W/results/$SUITE}; LOG=${LOG:-$W/log/$SUITE}
DATA=${DATA:-$R/nsmt_base/classification/ECG/data}          # 5class_mitbih_{train_7,test_3}_187.csv (local, not in Git)
mkdir -p "$RES" "$LOG"
RES="$(cd "$RES" && pwd)"; LOG="$(cd "$LOG" && pwd)"
SHA=$(cd "$R" && git rev-parse --short HEAD); TS=$(date +%Y%m%d)
OUT=$LOG/mitbih_${TG}_seed${S}_${TS}_${SHA}.stdout; t0=$(date +%s)
(cd "$W" && CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=${THREADS:-4} $PY ./train.py \
  --model myModel --seed $S --log_dir "$LOG/MITBIH" --gating attn --attn SSA -s --test --print_epoch 1 -nd 0 \
  -e $EPOCHS --warm_up_epoch 0 --num_channels 1 -bs ${BS:-512} -lr $LR --max_lr 0.005 -emb 384 -nh 8 --mlp_ratios 1 \
  --layers $LAYERS --keep_ratio 0.15 --time_layers 2 --alpha $AUX --patch_size 32 --no-bias --scheduler cosine \
  --data UEA --data_path ECG --seq_len 187 --root_path "$DATA" $CF $VF $PEF $R1F ${WU:+--lr_warmup $WU} ${AUXS:+--aux_shift=$AUXS} $NXF --tag $TG seed$S > "$OUT" 2>&1)
RC=$?
D=$(ls -td "$LOG/MITBIH"/*/*"+${TG}+seed${S}+model+"*/seed${S}_*${AUXS:+_auxs$AUXS} 2>/dev/null | head -1)   # the mixer's rho_neo column covers its mixer stacks
CSV="$D/log/final+result.csv"
if [ $RC -ne 0 ] || [ ! -s "$CSV" ]; then echo "SKIP(rc=$RC, no result) cond=$COND seed=$S lr=$LR val=$VAL out=$OUT" | tee -a "$RES/raw.txt"; exit 1; fi
VALS=$($PY - "$CSV" <<'EOF'
import sys
rows = [l.rstrip('\n').split(', ') for l in open(sys.argv[1]) if l.strip()]
h, v = rows[-2], rows[-1]
d = dict(zip(h, v))
keys = ['overall_acc', 'average_acc', 'f1', 'precision', 'sensitivity', 'f1_0', 'f1_1', 'f1_2', 'f1_3', 'f1_4',
        'acc0', 'acc1', 'acc2', 'acc3', 'acc4', 'neuron_lif_uJ', 'neuron_model_fft_uJ', 'neuron_model_direct_uJ',
        'total_fft_uJ', 'total_direct_uJ', 'rho_neo', 'rho_hippo', 'n_test']
out = ' '.join(f'{k}={d[k]}' for k in keys)
out += ' syn_energy_uJ=' + d['energy'].replace(' uJ', '') + ' firing_rate=' + d['firing_rate'].replace(' %', '')
print(out)
EOF
)
[ -z "$VALS" ] && { echo "SKIP(result parse failed) cond=$COND seed=$S out=$OUT" | tee -a "$RES/raw.txt"; exit 1; }
VV=""
if [ "$VAL" = 1 ]; then   # last-epoch validation metrics (selection only)
  VV=$($PY - "$D/log/best_log_0.csv" "$EPOCHS" <<'EOF'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
last = rows[-1]
assert int(last["epoch"]) == int(sys.argv[2]) - 1, "last logged epoch != EPOCHS - 1"
print(f"val_f1={float(last['val_f1']):.6f} val_tot_acc={float(last['val_tot_acc']):.6f}")
EOF
)
  [ -z "$VV" ] && { echo "SKIP(validation parse failed) cond=$COND seed=$S out=$OUT" | tee -a "$RES/raw.txt"; exit 1; }
fi
LRS=$(grep -aoE '^epoch +[0-9]+ \(lr=[0-9.e-]+\)' "$OUT" | grep -oE 'lr=[0-9.e-]+' | cut -d= -f2)
EP=$(echo "$LRS" | grep -c .); LR_FINAL=$(echo "$LRS" | tail -1)
PAR=$(grep -a 'number of parameters' "$OUT" | grep -oE '[0-9]+' | tail -1); t1=$(date +%s)
echo "RESULT exp=nsmt_flif_v1_cls cond=$COND dataset=MITBIH seed=$S lr=$LR val=$VAL $VV $VALS epochs=$EPOCHS epochs_run=$EP lr_final=$LR_FINAL params=$PAR time_s=$((t1-t0)) pe=$PE${AUXS:+ auxs=$AUXS} wdx=$WDX${BS:+ bs=$BS}${WU:+ wu=$WU}${PATCH:+ patch=$PATCH}${STRIDE:+ stride=$STRIDE}${TAULR:+ taulr=$TAULR}${HWD:+ hwd=$HWD}${DROP:+ hdrop=$DROP}${PT:+ pt=$PT}${KDW:+ kdw=$KDW}${ASM:+ asm=$ASM}${HT:+ ht=$HT}${LPAD:+ lpad=$LPAD}${TLAST:+ tlast=$TLAST} sha=$SHA alpha=$ALPHA aux=$AUX dir=$D" | tee -a "$RES/raw.txt"
