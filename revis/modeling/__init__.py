# Copyright (c) Facebook, Inc. and its affiliates.
#
# PMT (frozen ViT + online decoder):
#   backbone/{vit,scale_block,dinov3_layers,revis}.py
#   decoders/video_decoder_online.py
#   matcher.py, flash_attention.py, warmup_poly_schedule.py
#
# REVIS (Risk-Constrained Expert Revision), not split into extra packages:
#   hierarchical_reflection.py  Temporal/Visual experts, Gain Head, Risk Head, action selection
#   adaptive_pareto.py          temporal prediction and suspicion evidence
#   query_state_reflector.py    observation / occupancy
#   proposed_query_strategy.py  QUERY_STRATEGY parser
from .backbone.revis import REVIS
