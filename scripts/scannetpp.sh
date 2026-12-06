#!/bin/bash
for scene in 2e74812d00 8b5caf3398 281bc17764 b20a261fdf fb05e13ad1; do
  python run.py data=ScanNetPP/$scene tracking=base mapping=scannetpp
done
