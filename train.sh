#!/bin/bash

# ============================================
# KDeep PyTorch Training Script
# ============================================
# Original paper parameters:
#   - epochs: 100
#   - batch_size: 32 (per GPU)
#   - learning_rate: 1e-4
#   - optimizer: Adam (beta1=0.9, beta2=0.999)
# ============================================

# Single GPU training (recommended for most cases)
python main.py ../dataset/data.h5 \
    --gpu 0 \
    --epochs 100 \
    --batch-size 32 \
    --lr 1e-4 \
    -j 8

# Multi-GPU distributed training (uncomment if you have multiple GPUs)
# This will use all available GPUs, with batch_size split across them
# python main.py ../dataset/data.h5 \
#     --multiprocessing-distributed \
#     --epochs 100 \
#     --batch-size 128 \
#     --lr 1e-4 \
#     -j 8
