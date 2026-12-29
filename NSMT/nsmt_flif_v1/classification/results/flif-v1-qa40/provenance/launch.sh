#!/usr/bin/env bash
cd /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa40run/NSMT
python3 -I -B nsmt_flif_v1/classification/scripts/qa40_driver.py --manifest nsmt_flif_v1/classification/results/flif-v1-qa40/qa40_manifest.json --manifest_sha 33c25294f37e130ef30a3ff664f7229598e9ff2d128c1aba88c912d9ea89d284 --state scripts/queues/qa40 --gpus 0,1,2,3 --per_gpu 4 --mem_cap 44000 --min_disk 15 >> scripts/queues/qa40/driver.out 2>&1
echo "driver exit $? $(date)" >> scripts/queues/qa40/driver.out
