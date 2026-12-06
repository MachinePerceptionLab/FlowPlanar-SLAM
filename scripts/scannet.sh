#!/bin/bash
for scene in scene0000 scene0059 scene0106 scene0169 scene0181 scene0207; do
  python run.py data=ScanNet/$scene tracking=scannet mapping=scannet
done
