#!/usr/bin/env bash
# qa36 / E38 ETT restart (untracked): correction commit bc4aa3939 (tag exp/nsmt-flif-neo-20261227-qa36-prereg2), docs/MODI_PROJECT_LOG.md
# 2026-12-27 23:09 section 8. The 24 ETT jobs from scratch in this checkout (--only); the MIT-BIH jobs run in wt-nsmt-qa36run on the
# registered code. No automatic judge (it needs both tasks and sources.json).
cd /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run2/NSMT || exit 1
export LD_LIBRARY_PATH=/home/yschoi/.conda/envs/snn_recall/lib
PYB="/home/yschoi/.conda/envs/snn_recall/bin/python -I -B"
Q=scripts/queues/qa36e
echo "ett driver start $(date '+%F %T') head $(git rev-parse HEAD)" >> $Q/driver.out
$PYB nsmt_flif_v1/classification/scripts/qa36_driver.py --manifest $Q/manifest.json --state $Q --slots 0:6,1:6,2:6,3:6 --only "$(cat $Q/only_ett.txt)" >> $Q/driver.out 2>&1
echo "ett driver exit $? $(date '+%F %T')" >> $Q/driver.out
