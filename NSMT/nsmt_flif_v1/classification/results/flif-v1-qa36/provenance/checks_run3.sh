#!/usr/bin/env bash
# qa36 / E38 run3 checkout (5e58784d2, tag exp/nsmt-flif-neo-20261228-qa36-prereg4): the checks of docs/MODI_PROJECT_LOG.md 2026-12-28 00:37
# section 7 before the official MIT-BIH re-evaluation; untracked, outputs beside this file.
R3=/home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run3/NSMT
Q=$R3/scripts/queues/qa36v3
export LD_LIBRARY_PATH=/home/yschoi/.conda/envs/snn_recall/lib
PYB="/home/yschoi/.conda/envs/snn_recall/bin/python -I -B"
cd $R3/nsmt_flif_v1/classification || exit 1
echo "checks start $(date '+%F %T') head $(git rev-parse HEAD)" > $Q/checks.out
$PYB scripts/check_qa36_cmd.py $Q/manifest.json > $Q/check_cmd.txt 2>&1; echo "check_cmd exit $?" >> $Q/checks.out
$PYB scripts/test_qa36_checks.py > $Q/test_checks.txt 2>&1; echo "test_checks exit $?" >> $Q/checks.out
$PYB scripts/test_summarize_qa36.py > $Q/test_summarize.txt 2>&1; echo "test_summarize exit $?" >> $Q/checks.out
$PYB scripts/test_qa36_e2e.py > $Q/test_e2e.txt 2>&1; echo "test_e2e exit $?" >> $Q/checks.out
$PYB scripts/recompute_qa36.py --selftest > $Q/recompute_selftest.txt 2>&1; echo "recompute_selftest exit $?" >> $Q/checks.out
CUDA_VISIBLE_DEVICES=${GPU:-3} $PYB check_qa36_build.py /dev/shm/claude_scratch_29521dc8/qa36/build_run3 > $Q/check_build.txt 2>&1; echo "check_build exit $? $(date '+%F %T')" >> $Q/checks.out
echo "git status lines $(git -C $R3 status --porcelain --untracked-files=no | wc -l), untracked .py $(git -C $R3 ls-files --others -- '*.py' | wc -l)" >> $Q/checks.out
