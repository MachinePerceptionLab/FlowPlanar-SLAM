#!/bin/bash
# Replica sequences released by the authors of NICE-SLAM
mkdir -p data
cd data
wget https://cvg-data.inf.ethz.ch/nice-slam/data/Replica.zip
unzip -q Replica.zip && rm Replica.zip
