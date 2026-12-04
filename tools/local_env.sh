#!/usr/bin/env bash
# Local environment template. Copy and fill in machine-specific paths.
#   source tools/local_env.sh

export DETECTRON2_DATASETS="${DETECTRON2_DATASETS:-./datasets}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TIMM_FUSED_ATTN="${TIMM_FUSED_ATTN:-1}"
