#!/usr/bin/env bash
# qa36 / E38 official MIT-BIH re-evaluation (untracked launcher): run3 checkout = correction 3 commit 5e58784d2
# (SNAPSHOT tag exp/nsmt-flif-neo-20261228-qa36-prereg4), docs/MODI_PROJECT_LOG.md 2026-12-28 00:37 section 7.
# Start only after the 69 MIT-BIH training jobs are done (run1 driver, registered code 29956f7e8); the CF fixes are in this commit.
# Ends with the manager's exit code (CE-09).
cd /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run3/NSMT || exit 1
export LD_LIBRARY_PATH=/home/yschoi/.conda/envs/snn_recall/lib
PYB="/home/yschoi/.conda/envs/snn_recall/bin/python -I -B"
R3=/home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run3/NSMT
O=$R3/scripts/queues/qa36r
[ "$(git rev-parse HEAD)" = "5e58784d28c63507b45aee6cca1b459021b028a1" ] || { echo "run3 is not at the correction 3 commit"; exit 90; }
mkdir -p $O
echo "reeval start $(date '+%F %T') head $(git rev-parse HEAD)" >> $O/manager.out
$PYB nsmt_flif_v1/classification/scripts/qa36_reeval.py --manifest $R3/scripts/queues/qa36v3/manifest.json \
  --state /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run/NSMT/scripts/queues/qa36 --out $O --slots 0:2,1:2,2:2,3:2 >> $O/manager.out 2>&1
rc=$?
echo "reeval exit $rc $(date '+%F %T')" >> $O/manager.out
exit $rc
