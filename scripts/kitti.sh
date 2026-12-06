#!/bin/bash
for seq in 03 04 06 07 10; do
  python run.py data=KITTI/base tracking=kitti mapping=kitti \
    data.input_folder=data/KITTI/$seq data.output_folder=outputs/KITTI/$seq
done
