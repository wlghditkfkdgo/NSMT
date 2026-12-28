#!/usr/bin/env bash
cd /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa37run/NSMT
python3 -I -B nsmt_flif_v1/classification/scripts/qa37_driver.py --manifest nsmt_flif_v1/classification/results/flif-v1-qa37/qa37_manifest.json --manifest_sha 7d0479f41484a294fcc11bd92624285d1da880947565d0963f5f6eb1ed7f46f5 --state scripts/queues/qa37 --gpus 0,1,2,3 --train 2 --eval 2 >> scripts/queues/qa37/driver.out 2>&1
echo "driver exit $? $(date)" >> scripts/queues/qa37/driver.out
