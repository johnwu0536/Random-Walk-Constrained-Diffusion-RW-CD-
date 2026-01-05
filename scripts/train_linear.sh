#!/bin/bash
# Training script for linear polymer topology

python train.py \
    --hidden_dim 256 \
    --num_layers 8 \
    --num_rbf 64 \
    --cutoff 1.2 \
    --node_feat_dim 5 \
    --time_dim 256 \
    --num_timesteps 1000 \
    --target_bond_length 0.28 \
    --excluded_volume_radius 0.35 \
    --bending_stiffness 1.0 \
    --physics_reg_weight 0.01 \
    --lr 1e-4 \
    --beta1 0.9 \
    --beta2 0.999 \
    --weight_decay 1e-2 \
    --grad_clip 1.0 \
    --ema_decay 0.999 \
    --batch_size 256 \
    --num_epochs 100 \
    --num_workers 4 \
    --data_path data/polymer_linear.npz \
    --topology_type linear \
    --log_dir logs/linear \
    --checkpoint_dir checkpoints/linear \
    --save_interval 10000
