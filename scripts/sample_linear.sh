#!/bin/bash
# Sampling script for linear polymer topology

python sample.py \
    --checkpoint_path checkpoints/linear/final_model.pt \
    --num_samples 1000 \
    --batch_size 64 \
    --num_timesteps 1000 \
    --num_sampling_steps 20 \
    --use_guidance \
    --guidance_scale 0.2 \
    --sigma_T 1.0 \
    --target_bond_length 0.28 \
    --excluded_volume_radius 0.35 \
    --bending_stiffness 1.0 \
    --data_path data/polymer_linear.npz \
    --topology_type linear \
    --n_nodes 50 \
    --output_path samples/linear_samples.npz
