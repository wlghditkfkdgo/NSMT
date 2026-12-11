You are the read-only audit agent for this repository (do not create, modify or delete any file; do not run training; you may run
read-only commands such as git diff, grep, python -c for parsing, and `bash -n`). Answer in Korean, English for paper / code terms.

## Context
Branch exp/nsmt-flif-neo, HEAD 2c151cfa2. The working tree holds an uncommitted implementation of the plan you reviewed earlier today
(your review: NSMT/nsmt_flif_v1/forecasting/qa_20261211/codex/out_plan_fabk.md; the plan prompt: prompt_plan_fabk.md in the same
folder). Ignore these pre-existing unrelated modifications: NSMT/docs/ASSESMENT.md, NSMT/docs/ASSESSMENT_WATCH*.md,
NSMT/docs/DOCS_REVIEW_MEMORY.md, NSMT/scripts/watch_f_lif_pop_v3.py, docs/PROJECT_LOG.md.

Changed / new files to audit (paths under NSMT/nsmt_flif_v1/):
- classification/neurons.py, layers.py, model.py, config.py, load_model.py, forecast_wrap.py, train.py, train_forecast.py, utils.py
- classification/scripts/run_mitbih4.sh, forecasting/scripts/run_ett_dual.sh (runners), classification/scripts/run_cvp.sh (new)
- forecasting/scripts/fabk_driver.sh (new driver: stage 1 two full reproduction runs + gate, stage 2 60 training runs, stage 3 18
  cvp jobs + summaries)
- forecasting/summarize_fabk.py + test_summarize_fabk.py (verdicts), forecasting/scripts/check_fabk_cmd.sh (command-line checks)
- classification/check_fabk.py (model-level checks f0-f6), classification/cvp_eval.py (item 5, test-time content-vs-position analysis)
Use `git diff 2c151cfa2 -- <file>` for the modified ones.

The four training changes (each vs the stored base pop LIF (나) rd_pop_lif_memd, recipe unchanged):
- fill: Neocortex branches start at the first token's input current (init_first on encoding_neo + time_block neurons only)
- spt: Neocortex population taus (Euler) 1.156518, 1.581977, 2.541494, 4.520812 (= exp decay for tau 0.5 / 1 / 2 / 4)
- hq (idea A): Neocortex fed by the hippocampus embedding (spikes to the first Neocortex Linear, pre-neuron current as u0), one
  Neocortex trajectory per hippocampus step (T_h = 4 streams), per-step query (q_per_step), encoding_neo deleted, 1 block only
- kd (idea B): rank-D/8 linear decoder (Dropout 0.1, no bias) from the last Neocortex layer's spikes (Mem[-1]) to the detached
  T_h-mean of the hippocampus block output; MSE x lambda added to the training loss only; decoder in its own AdamW group with
  weight decay 1.0; lambda per dataset fixed by the rule 0.1 x first-batch task/kd ratio (MIT-BIH 5, ETTh1 2, ETTh2 1, ETTm1 1,
  ETTm2 0.9)

## Your must-fix list from the plan review (verify each against the actual code; cite file:line)
1. ETTh2 has one Neocortex layer; the last spike = Mem[-1]; fill / spt count the real neurons (3 / 3 / 2 for MIT-BIH / ETTh1 / ETTh2).
2. New flags wired through load_model._neo_kwargs, both forward paths (myModel.forward and Forecaster.step_features), config
   save/load, isolated run paths (folder + stdout) including lambda.
3. fill: allowed only for PopulationFLIF alpha 1, method pred, full history, step 1, soma lif; hippocampus neurons untouched;
   the default path has no extra addition (bitwise parity); v0 is per-forward, not detached, not reused across batches.
4. idea A: shared pre-current, per-step query with BN on [T_h*B, D, N], pooled BN meaning disclosed, the existing q_direct kv[0]
   branch unchanged when the flag is off; weak decoder skipped (also in validation).
5. kd: training-only (MIT-BIH validation runs _training under eval()), task-only validation / checkpoint selection, decoder built in
   a forked RNG after all other initialisation (ETT: after the forecasting head), its own optimizer group exactly once.
6. cvp: ETT donor gap >= seq_len + pred_len, donor tokens formed with the donor's own normalisation, global fixed donor mapping,
   frozen eval BN, fill-model memoff definition, selfswap through the real donor path at full length.
7. recovery ratio undefined below a minimum denominator (no epsilon), 8192 sample unit stated, suite-specific expected sha,
   evaluation sha separate from the checkpoint's training sha, aggregation rules (energy = ratio of means) fixed.

## What to deliver
A. For each of the 7 items: resolved / partly / not resolved, with file:line evidence.
B. Any NEW bug you find in the diff (correctness of the four training changes, the driver order / stop conditions, the verdict code,
   cvp_eval), ranked by severity, each with a concrete failure scenario. Pay special attention to: (i) anything that changes the
   default path (flags off) — a run of the stored conditions must stay bitwise identical; (ii) the hq tensor reshapes
   [T_h,B,N,D] -> [N,T_h*B,1,D] -> [N,B,T_h,D] and the q_bn reshape; (iii) the kd loss being applied in ETT validation / test;
   (iv) whether the fill model checkpoint can be re-loaded by cvp_eval with init_first restored.
C. Anything in the driver that could make the 60-run pool silently produce wrong or mixed results (paths, suites, KDW, PTS, GPU list).
Keep it focused: no style comments. Do not modify files.
