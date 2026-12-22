#!/usr/bin/env bash
# qa21 P2-3 re-evaluation: MSL seed 42, pop LIF (na) and Spikformer(DE), last and best weights, fresh processes, GPUs 0-3
R=/dev/shm/claude_scratch_29521dc8/qa21/reeval
L=/dev/shm/claude_scratch_29521dc8/wt-qa21/NSMT/nsmt_flif_v1/anomaly_detection/log/flif-v1-ad-qa21orig/MSL
cd /dev/shm/claude_scratch_29521dc8/wt-reeval/NSMT/nsmt_flif_v1/classification
g=0; P=()
for c in rd_pop_lif_memd spkall_lif; do
  d=$(dirname "$(dirname "$(find $L -path "*${c}_ep100_pt3_lw+seed42*" -name best_epoch.txt)")")
  for w in last best; do
    ( CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 LD_LIBRARY_PATH=/home/yschoi/.conda/envs/snn_recall/lib /home/yschoi/.conda/envs/snn_recall/bin/python -I -B reeval_ad_qa21.py "$d" $w $R/msl42_${c}_$w $R/argv_msl42_$c.txt > $R/msl42_${c}_$w.out 2>&1; echo "$c $w rc=$?" >> $R/msl42_done.txt ) & P+=($!)
    g=$((g+1))
  done
done
wait "${P[@]}"; echo ALLDONE >> $R/msl42_done.txt
