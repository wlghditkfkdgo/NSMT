#!/usr/bin/env bash
cd /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa38run/NSMT
python3 -I -B nsmt_flif_v1/classification/scripts/qa38_driver.py --manifest nsmt_flif_v1/classification/results/flif-v1-qa38/qa38_mit_manifest.json --manifest_sha 370833eec85915c9b087b11c4437622777e68394f03ae7ad5060b4447196d30b --state scripts/queues/qa38 --gpus 0,1,2,3 --per_gpu 4 --mem_cap 44000 >> scripts/queues/qa38/driver.out 2>&1
echo "driver exit $? $(date)" >> scripts/queues/qa38/driver.out
