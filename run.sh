#!/bin/bash
set -e
DEVICE=1
# dataset_name=('NUSWIDE' 'NUSWIDE_NoMean')
dataset_name=('MSCOCO' 'MSCOCO_NoMean' 'NUSWIDE' 'NUSWIDE_NoMean')
bit=(16 32 64 128 256)

for i in ${!dataset_name[@]}; do
    for j in ${!bit[@]}; do
        echo "Running for dataset: ${dataset_name[$i]}, bit: ${bit[$j]}"
        CUDA_VISIBLE_DEVICES=$DEVICE python /data/liuwenhao/PIC-CMH/main.py --dataset ${dataset_name[$i]} --bit ${bit[$j]}
    done
done
