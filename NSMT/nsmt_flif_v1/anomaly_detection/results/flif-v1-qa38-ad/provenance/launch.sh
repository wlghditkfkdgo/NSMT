#!/usr/bin/env bash
cd /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa38adrun/NSMT
python3 -I -B nsmt_flif_v1/classification/scripts/qa38_driver.py --manifest nsmt_flif_v1/anomaly_detection/results/flif-v1-qa38-ad/qa38_ad_manifest.json --manifest_sha 02c87868fdb613b0c1fb315d9c1cc8fe86c1c3f9b9f2df7f47c13ecdf6621549 --state scripts/queues/qa38_ad --gpus 0,1,2,3 --per_gpu ${PER_GPU:-4} --mem_cap 44000 --also /home/yschoi/CLS_spiking_transformer/wt-nsmt-qa38run/NSMT/scripts/queues/qa38 >> scripts/queues/qa38_ad/driver.out 2>&1
echo "driver exit $? $(date)" >> scripts/queues/qa38_ad/driver.out
