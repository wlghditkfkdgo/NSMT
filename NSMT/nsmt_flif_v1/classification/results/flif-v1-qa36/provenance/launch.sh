#!/usr/bin/env bash
# qa36 / E38 launcher (untracked; pre-registered command, docs/MODI_PROJECT_LOG.md 2026-12-27 20:35 section 10): the driver, then the
# registered judge only when the driver ended with ALL DONE and no STOP file.
cd /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run/NSMT || exit 1
export LD_LIBRARY_PATH=/home/yschoi/.conda/envs/snn_recall/lib
PYB="/home/yschoi/.conda/envs/snn_recall/bin/python -I -B"
Q=scripts/queues/qa36
$PYB nsmt_flif_v1/classification/scripts/qa36_driver.py --manifest $Q/manifest.json --state $Q --slots 0:4,1:4,2:4,3:4 >> $Q/driver.out 2>&1
echo "driver exit $? $(date '+%F %T')" >> $Q/driver.out
if [ ! -e $Q/STOP ] && tail -1 $Q/events.log | grep -q ' ALL DONE$'; then
  $PYB nsmt_flif_v1/classification/scripts/summarize_qa36.py --manifest $Q/manifest.json --state $Q --out nsmt_flif_v1/classification/results/flif-v1-qa36 > $Q/judge.out 2>&1
  echo "judge exit $? $(date '+%F %T')" >> $Q/driver.out
else
  echo "judge not run (STOP or not ALL DONE) $(date '+%F %T')" >> $Q/driver.out
fi
