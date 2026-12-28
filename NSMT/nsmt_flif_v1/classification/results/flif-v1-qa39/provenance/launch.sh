#!/usr/bin/env bash
cd /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa39run/NSMT
python3 -I -B nsmt_flif_v1/classification/scripts/qa38_driver.py --manifest nsmt_flif_v1/classification/results/flif-v1-qa39/qa39_manifest.json --manifest_sha a983c13921cbf0b01397324df1843b802297d643ec000b6ce62f4376d3a83c2b --state scripts/queues/qa39 --gpus 0,1,2,3 --per_gpu 2 --mem_cap 12000 >> scripts/queues/qa39/driver.out 2>&1
echo "driver exit $? $(date)" >> scripts/queues/qa39/driver.out
