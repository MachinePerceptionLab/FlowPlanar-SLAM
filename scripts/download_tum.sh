#!/bin/bash
mkdir -p data/TUM_RGBD
cd data/TUM_RGBD
for s in freiburg1/rgbd_dataset_freiburg1_desk freiburg2/rgbd_dataset_freiburg2_xyz freiburg3/rgbd_dataset_freiburg3_long_office_household; do
  wget https://cvg.cit.tum.de/rgbd/dataset/$s.tgz
  tar -xzf $(basename $s).tgz && rm $(basename $s).tgz
done
