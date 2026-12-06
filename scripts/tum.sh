#!/bin/bash
declare -A config=([rgbd_dataset_freiburg1_desk]=fr1 [rgbd_dataset_freiburg2_xyz]=fr2 [rgbd_dataset_freiburg3_long_office_household]=fr3)
for scene in rgbd_dataset_freiburg1_desk rgbd_dataset_freiburg2_xyz rgbd_dataset_freiburg3_long_office_household; do
  python run.py data=TUM_RGBD/${config[$scene]} tracking=tum mapping=tum \
    data.input_folder=data/TUM_RGBD/$scene data.output_folder=outputs/TUM_RGBD/$scene
done
