#!/usr/bin/env bash
# qa36 / E38 restart after Codex audit CC (P1 CC-01, 2026-12-27 20:55 KST): the registered driver code (tag
# exp/nsmt-flif-neo-20261227-qa36-prereg, 29956f7e8) on the MIT-BIH jobs only (--only); the ETT jobs stay stopped and are re-registered.
# No automatic judge (CC-02 / CC-04 judge defects are fixed first).
cd /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa36run/NSMT || exit 1
export LD_LIBRARY_PATH=/home/yschoi/.conda/envs/snn_recall/lib
PYB="/home/yschoi/.conda/envs/snn_recall/bin/python -I -B"
Q=scripts/queues/qa36
echo "mit-only driver start $(date '+%F %T')" >> $Q/driver.out
$PYB nsmt_flif_v1/classification/scripts/qa36_driver.py --manifest $Q/manifest.json --state $Q --slots 0:4,1:4,2:4,3:4 --only "$(cat $Q/only_mitbih.txt)" >> $Q/driver.out 2>&1
echo "mit-only driver exit $? $(date '+%F %T')" >> $Q/driver.out
