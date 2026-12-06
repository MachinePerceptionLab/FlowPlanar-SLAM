#!/bin/bash
for scene in room0 room1 room2 office0 office1 office2 office3 office4; do
  python run.py data=Replica/base tracking=base mapping=replica \
    data.input_folder=data/Replica/$scene data.output_folder=outputs/Replica/$scene
done
