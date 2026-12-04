# -*- coding: utf-8 -*-
# Copyright (c) 2021-2022, NVIDIA Corporation & Affiliates. All rights reserved.
#
# This work is made available under the Nvidia Source Code License-NC.
# To view a copy of this license, visit
# https://github.com/NVlabs/MinVIS/blob/main/LICENSE

# Copyright (c) Facebook, Inc. and its affiliates.

from detectron2.config import CfgNode as CN

def add_revis_config(cfg):
    """
    Add config for revis.
    """
    # NOTE: configs from original maskformer
    # data config
    # Color augmentation
    cfg.INPUT.COLOR_AUG_SSD = False
    # We retry random cropping until no single category in semantic segmentation GT occupies more
    # than `SINGLE_CATEGORY_MAX_AREA` part of the crop.
    cfg.INPUT.CROP.SINGLE_CATEGORY_MAX_AREA = 1.0
    # Pad image and segmentation GT in dataset mapper.
    cfg.INPUT.SIZE_DIVISIBILITY = -1
    cfg.INPUT.SAMPLING_FRAME_NUM = 2
    cfg.INPUT.SAMPLING_FRAME_RANGE = 20
    cfg.INPUT.SAMPLING_FRAME_SHUFFLE = False
    cfg.INPUT.AUGMENTATIONS = [] # "brightness", "contrast", "saturation", "rotation"

    # solver config
    # weight decay on embedding
    cfg.SOLVER.WEIGHT_DECAY_EMBED = 0.0
    # optimizer
    cfg.SOLVER.OPTIMIZER = "ADAMW"
    cfg.SOLVER.BACKBONE_MULTIPLIER = 0.1

    # mask_former model config
    cfg.MODEL.BACKBONE = CN()

    # loss
    cfg.MODEL.BACKBONE.DEEP_SUPERVISION = True
    cfg.MODEL.BACKBONE.NO_OBJECT_WEIGHT = 0.1
    cfg.MODEL.BACKBONE.CLASS_WEIGHT = 1.0
    cfg.MODEL.BACKBONE.DICE_WEIGHT = 1.0
    cfg.MODEL.BACKBONE.MASK_WEIGHT = 20.0
    cfg.MODEL.BACKBONE.NAME = "REVIS"

    # transformer config
    cfg.MODEL.BACKBONE.NHEADS = 8
    cfg.MODEL.BACKBONE.DROPOUT = 0.1
    cfg.MODEL.BACKBONE.DIM_FEEDFORWARD = 2048
    cfg.MODEL.BACKBONE.ENC_LAYERS = 0
    cfg.MODEL.BACKBONE.DEC_LAYERS = 6
    cfg.MODEL.BACKBONE.PRE_NORM = False
    cfg.MODEL.BACKBONE.WINDOW_INFERENCE = True

    cfg.MODEL.BACKBONE.NUM_OBJECT_QUERIES = 100

    cfg.MODEL.BACKBONE.TRANSFORMER_IN_FEATURE = "res5"
    cfg.MODEL.BACKBONE.ENFORCE_INPUT_PROJ = False

    # mask_former inference config
    cfg.MODEL.BACKBONE.TEST = CN()
    cfg.MODEL.BACKBONE.TEST.SEMANTIC_ON = True
    cfg.MODEL.BACKBONE.TEST.INSTANCE_ON = False
    cfg.MODEL.BACKBONE.TEST.PANOPTIC_ON = False
    cfg.MODEL.BACKBONE.TEST.OBJECT_MASK_THRESHOLD = 0.0
    cfg.MODEL.BACKBONE.TEST.OVERLAP_THRESHOLD = 0.0
    cfg.MODEL.BACKBONE.TEST.SEM_SEG_POSTPROCESSING_BEFORE_INFERENCE = False
    cfg.MODEL.BACKBONE.TEST.WINDOW_INFERENCE = True

    # Sometimes `backbone.size_divisibility` is set to 0 for some backbone (e.g. ResNet)
    # you can use this config to override
    cfg.MODEL.BACKBONE.SIZE_DIVISIBILITY = 32


    # LSJ aug
    cfg.INPUT.IMAGE_SIZE = 1024
    cfg.INPUT.MIN_SCALE = 0.1
    cfg.INPUT.MAX_SCALE = 2.0

   

    # point loss configs
    # Number of points sampled during training for a mask point head.
    cfg.MODEL.BACKBONE.TRAIN_NUM_POINTS = 112 * 112
    # Oversampling parameter for PointRend point sampling during training. Parameter `k` in the
    # original paper.
    cfg.MODEL.BACKBONE.OVERSAMPLE_RATIO = 3.0
    # Importance sampling parameter for PointRend point sampling during training. Parametr `beta` in
    # the original paper.
    cfg.MODEL.BACKBONE.IMPORTANCE_SAMPLE_RATIO = 0.75

    """Add video instance segmentation configuration options."""
    # Input configuration
    cfg.INPUT.REVERSE_AGU = False

    # Mask former test configuration
    cfg.MODEL.BACKBONE.TEST.WINDOW_SIZE = 3
    cfg.MODEL.BACKBONE.TEST.TASK = 'vis'
    cfg.MODEL.BACKBONE.TEST.MAX_NUM = 20

    # Dataset configuration
    cfg.DATASETS.DATASET_RATIO = [1.0]
    cfg.DATASETS.DATASET_NEED_MAP = [False]
    cfg.DATASETS.DATASET_TYPE = ['video_instance']
    cfg.DATASETS.DATASET_TYPE_TEST = ['video_instance']

    # Pseudo data augmentation
    cfg.INPUT.PSEUDO = CN()
    cfg.INPUT.PSEUDO.AUGMENTATIONS = ['rotation']
    cfg.INPUT.PSEUDO.MIN_SIZE_TRAIN = (480, 512, 544, 576, 608, 640, 672, 704, 736, 768)
    cfg.INPUT.PSEUDO.MAX_SIZE_TRAIN = 768
    cfg.INPUT.PSEUDO.MIN_SIZE_TRAIN_SAMPLING = "choice_by_clip"
    cfg.INPUT.PSEUDO.CROP = CN()
    cfg.INPUT.PSEUDO.CROP.ENABLED = False
    cfg.INPUT.PSEUDO.CROP.TYPE = "absolute_range"
    cfg.INPUT.PSEUDO.CROP.SIZE = (384, 600)

    # Large-scale jittering augmentation
    cfg.INPUT.LSJ_AUG = CN()
    cfg.INPUT.LSJ_AUG.ENABLED = False
    cfg.INPUT.LSJ_AUG.IMAGE_SIZE = 1024
    cfg.INPUT.LSJ_AUG.MIN_SCALE = 0.1
    cfg.INPUT.LSJ_AUG.MAX_SCALE = 2.0

    # Training configuration
    cfg.SEED = 42
    cfg.DATALOADER.NUM_WORKERS = 4


    cfg.MODEL.BACKBONE.IMG_SIZE = 640
    cfg.MODEL.BACKBONE.PATCH_SIZE = 16
    cfg.MODEL.BACKBONE.NUM_CLASSES = 133
    cfg.MODEL.BACKBONE.NUM_Q = 200
    cfg.MODEL.BACKBONE.MASKED = False
    cfg.MODEL.BACKBONE.MODEL_NAME = "vit_large_patch14_reg4_dinov2"
    cfg.MODEL.BACKBONE.TRACKER_BLOCKS= [22,23]
    cfg.MODEL.BACKBONE.SEGMENTER_BLOCKS = [20,21,22,23]
    cfg.MODEL.BACKBONE.ATTN_MASK_ANNEALING_ENABLED = True
    cfg.MODEL.BACKBONE.START_STEPS = [14782, 29564, 44346, 59128]
    cfg.MODEL.BACKBONE.END_STEPS = [29564, 44346, 59128, 73910]
    # Unused. Kept so dumped yamls from older runs still merge.
    cfg.MODEL.BACKBONE.DYNAMIC_EVAL = False

    cfg.MODEL.BACKBONE.REID_BRANCH= True
    cfg.MODEL.BACKBONE.HIDDEN_DIM= 1024


    cfg.MODEL.BACKBONE.EXTRA_BN = True
    cfg.MODEL.BACKBONE.NUM_BLOCKS = 6
    cfg.MODEL.BACKBONE.MASKED_ATTN_ENABLED = True
    cfg.MODEL.BACKBONE.INTERACTION_INDICES = [5, 11, 17, 23]
    cfg.MODEL.BACKBONE.RESIDUAL_PROJECTION = True
    cfg.MODEL.BACKBONE.RESIDUAL_PATH = True
    cfg.MODEL.BACKBONE.LEVEL_SCALERS = True
    cfg.MODEL.BACKBONE.DECODER_PE = 'rope'
    cfg.MODEL.BACKBONE.DECODER_TYPE = 'online'
    cfg.MODEL.BACKBONE.FROZEN_ENCODER = True
    cfg.MODEL.BACKBONE.LATERAL_PROJECTION = "mlp"
    cfg.MODEL.BACKBONE.FUSED_QKV = False
    cfg.MODEL.BACKBONE.FLASH_ATTN = True
    # Same as videomt-master: remap YT-21 head ids when evaluating YT-19 / HQ-YT.
    cfg.MODEL.BACKBONE.YTVIS_CLASS_SCHEMA = "ytvis2021"
        


    cfg.SOLVER.LLRD = 0.8
    cfg.SOLVER.POLY_POWER = 0.9
    cfg.SOLVER.WARMUP_STEPS = 6000

    # Official path: QUERY_STRATEGY=revis.
    cfg.MODEL.QUERY_STRATEGY = "revis"

    cfg.MODEL.BACKBONE.SUSPICION = CN()
    cfg.MODEL.BACKBONE.SUSPICION.ENABLED = True
    cfg.MODEL.BACKBONE.SUSPICION.TRACK_LAYERS = 3
    # Split decoder: track layers then one revision, then remaining segmenter layers.
    cfg.MODEL.BACKBONE.SUSPICION.SPLIT_DECODER = True
    cfg.MODEL.BACKBONE.SUSPICION.OBSERVER = "cross_attn"
    cfg.MODEL.BACKBONE.SUSPICION.RESIDUAL_SCALE = 0.1
    cfg.MODEL.BACKBONE.SUSPICION.K_VALUE = 0.1
    # Next-frame memory follows native query updater on segmenter queries (paper Eq. 17).
    cfg.MODEL.BACKBONE.SUSPICION.WRITE_MEMORY = True
    cfg.MODEL.BACKBONE.SUSPICION.OCCUPANCY_GATE = True
    # Freeze the original REVIS and train only query_reflector.
    cfg.MODEL.BACKBONE.SUSPICION.TRAIN_ONLY = False
    cfg.MODEL.BACKBONE.SUSPICION.TRAIN_DECODER = False
    # Last N ViT blocks unfrozen during TRAIN_DECODER (0 = encoder fully frozen).
    cfg.MODEL.BACKBONE.SUSPICION.TRAIN_ENCODER_TAIL = 0
    cfg.MODEL.BACKBONE.SUSPICION.ENCODER_LR = 1e-6
    cfg.MODEL.BACKBONE.SUSPICION.LR = 1e-5
    cfg.MODEL.BACKBONE.SUSPICION.MAX_ITER = 20000
    cfg.MODEL.BACKBONE.SUSPICION.WARMUP_STEPS = 500
    cfg.MODEL.BACKBONE.SUSPICION.CHECKPOINT_PERIOD = 5000
    cfg.MODEL.BACKBONE.SUSPICION.OUTPUT_DIR = ""
    # Decision-theoretic selective correction on the existing QSR residual.
    # baseline: original reflector, no extra parameters.
    # risk_only: train/log the risk head, keep the original correction amplitude.
    # selective_correction: alpha = ALPHA_MAX * r_hat * s_t.
    cfg.MODEL.BACKBONE.SUSPICION.SELECTIVE_CORRECTION = CN()
    cfg.MODEL.BACKBONE.SUSPICION.SELECTIVE_CORRECTION.MODE = "baseline"
    cfg.MODEL.BACKBONE.SUSPICION.SELECTIVE_CORRECTION.ALPHA_MAX = 1.0
    cfg.MODEL.BACKBONE.SUSPICION.SELECTIVE_CORRECTION.HIDDEN_DIM = 64
    cfg.MODEL.BACKBONE.SUSPICION.SELECTIVE_CORRECTION.LOSS_WEIGHT = 1.0
    cfg.MODEL.BACKBONE.SUSPICION.SELECTIVE_CORRECTION.LAMBDA_MASK = 0.5
    cfg.MODEL.BACKBONE.SUSPICION.SELECTIVE_CORRECTION.LAMBDA_CLS = 0.5
    # Cross-frame identity error is not used: per-frame Hungarian matching
    # does not provide a reliable trajectory-ID label.
    cfg.MODEL.BACKBONE.SUSPICION.SELECTIVE_CORRECTION.LAMBDA_ID = 0.0
    # Compatibility node. Paper REVIS does not use this decision catalog.
    # ENABLED=False keeps Risk-Constrained Action Selection as the official path.
    cfg.MODEL.BACKBONE.SUSPICION.DECISION_SELECT = CN()
    cfg.MODEL.BACKBONE.SUSPICION.DECISION_SELECT.ENABLED = False
    # manual: original utility + Pareto pick.
    # adaptive_learnable: ALPD on the same Pareto set; train the reflector + scorer.
    # Default stays manual so existing experiment launch commands are unchanged.
    cfg.MODEL.BACKBONE.SUSPICION.DECISION_SELECT.MODE = "manual"
    cfg.MODEL.BACKBONE.SUSPICION.DECISION_SELECT.PARETO_ENABLED = True
    cfg.MODEL.BACKBONE.SUSPICION.DECISION_SELECT.CANDIDATES = [0.0, 0.25, 0.5, 1.0]
    cfg.MODEL.BACKBONE.SUSPICION.DECISION_SELECT.W_OBS = 1.0
    cfg.MODEL.BACKBONE.SUSPICION.DECISION_SELECT.W_ID = 1.0
    cfg.MODEL.BACKBONE.SUSPICION.DECISION_SELECT.W_COST = 1.0
    cfg.MODEL.BACKBONE.SUSPICION.DECISION_SELECT.MIN_OBS_GAIN = 0.0
    cfg.MODEL.BACKBONE.SUSPICION.DECISION_SELECT.MAX_ID_RISK = 1.0
    cfg.MODEL.BACKBONE.SUSPICION.DECISION_SELECT.OCC_THRESH = 0.5
    # Off by default. When on, accumulate query-space decision stats only.
    cfg.MODEL.BACKBONE.SUSPICION.DECISION_SELECT.DIAGNOSTICS = False
    # Off by default. Stage-wise residual-norm stats only; no graph change.
    cfg.MODEL.BACKBONE.SUSPICION.RESIDUAL_DIAGNOSTICS = False
    # Non-learned scale on the Stage-C reflect residual only. 1.0 is a no-op.
    cfg.MODEL.BACKBONE.SUSPICION.AMPLITUDE_MULTIPLIER = 1.0
    # Off by default. Extra control branch after track layers; does not write memory.
    cfg.MODEL.BACKBONE.SUSPICION.DIRECTION_DIAGNOSTICS = False
    # Off by default. Extra original/negative/random/zero branches; no memory write.
    cfg.MODEL.BACKBONE.SUSPICION.DIRECTION_COUNTERFACTUAL = False
    cfg.MODEL.BACKBONE.SUSPICION.DIRECTION_COUNTERFACTUAL_SEED = 20261024
    # Off by default. decoder_norm / head sensitivity stats on original vs zero.
    cfg.MODEL.BACKBONE.SUSPICION.DIRECTION_ALIGNMENT = False
    # Adaptive Pareto value estimator. Used only when QUERY_STRATEGY=revis.
    cfg.MODEL.BACKBONE.SUSPICION.ADAPTIVE_PARETO = CN()
    cfg.MODEL.BACKBONE.SUSPICION.ADAPTIVE_PARETO.CANDIDATES = [0.0, 0.25, 0.5, 1.0]
    cfg.MODEL.BACKBONE.SUSPICION.ADAPTIVE_PARETO.ENABLE_HIST = True
    cfg.MODEL.BACKBONE.SUSPICION.ADAPTIVE_PARETO.HIDDEN_DIM = 32
    cfg.MODEL.BACKBONE.SUSPICION.ADAPTIVE_PARETO.EXPLORE_EPS = 0.0
    cfg.MODEL.BACKBONE.SUSPICION.ADAPTIVE_PARETO.VALUE_LOSS_WEIGHT = 1.0
    cfg.MODEL.BACKBONE.SUSPICION.ADAPTIVE_PARETO.VALUE_ONLY_TRAIN = False
    cfg.MODEL.BACKBONE.SUSPICION.ADAPTIVE_PARETO.FIXED_LAMBDA = 1.0
    # Convex mix of previous suspicion and current predict-observe evidence.
    cfg.MODEL.BACKBONE.SUSPICION.ADAPTIVE_PARETO.SUSPECT_RHO = 0.5
    # binary: 0.5-threshold IoU + hard class error (too coarse for small residuals).
    # soft: continuous dice + (1 - p_gt). Used only as a detached value target.
    cfg.MODEL.BACKBONE.SUSPICION.ADAPTIVE_PARETO.VALUE_TARGET = "binary"
    # efficiency: original (gain * S_t * occ) / (cost + eps) plus predicted_gain > 0.
    # net_utility: U = G - mu * C, U(NONE)=0; no gain>0 hard gate and no division.
    cfg.MODEL.BACKBONE.SUSPICION.ADAPTIVE_PARETO.DECISION_SCORE_MODE = "efficiency"
    # G is a [0, 1] seg-error difference; C is ||update||/||q|| in [0, 1].
    # Typical |G| is ~0.01–0.05 while C is ~0.02–0.2, so mu=1.0 still prefers NONE.
    cfg.MODEL.BACKBONE.SUSPICION.ADAPTIVE_PARETO.PARETO_UTILITY_MU = 0.1
    # Training-only. Off by default so eval/inference never force VIS.
    cfg.MODEL.BACKBONE.SUSPICION.ADAPTIVE_PARETO.VIS_WARMUP_ENABLED = False
    cfg.MODEL.BACKBONE.SUSPICION.ADAPTIVE_PARETO.VIS_WARMUP_ITERS = 2000
    cfg.MODEL.BACKBONE.SUSPICION.ADAPTIVE_PARETO.VIS_WARMUP_LAMBDA = 1.0
    # Training-only mix of NONE/VIS/HIST/BOTH. Off by default for inference.
    cfg.MODEL.BACKBONE.SUSPICION.ADAPTIVE_PARETO.ACTION_WARMUP_ENABLED = False
    cfg.MODEL.BACKBONE.SUSPICION.ADAPTIVE_PARETO.ACTION_WARMUP_START = 0
    cfg.MODEL.BACKBONE.SUSPICION.ADAPTIVE_PARETO.ACTION_WARMUP_ITERS = 8000
    cfg.MODEL.BACKBONE.SUSPICION.ADAPTIVE_PARETO.ACTION_WARMUP_PROBS = [
        0.25,
        0.25,
        0.25,
        0.25,
    ]
    cfg.MODEL.BACKBONE.SUSPICION.ADAPTIVE_PARETO.ACTION_WARMUP_LAMBDA = 1.0
    cfg.MODEL.BACKBONE.SUSPICION.ADAPTIVE_PARETO.ACTION_WARMUP_ALPHA = 1.0
    # Off by default: original VIS/HIST formulas. Enable independently for ablation.
    cfg.MODEL.BACKBONE.SUSPICION.ADAPTIVE_PARETO.VIS_RELIABILITY_ENABLED = False
    cfg.MODEL.BACKBONE.SUSPICION.ADAPTIVE_PARETO.VIS_RELIABILITY_HIDDEN_DIM = 32
    cfg.MODEL.BACKBONE.SUSPICION.ADAPTIVE_PARETO.VIS_RELIABILITY_INIT_BIAS = -2.0
    cfg.MODEL.BACKBONE.SUSPICION.ADAPTIVE_PARETO.HIST_RESIDUAL_COMPENSATION = False
    cfg.MODEL.BACKBONE.SUSPICION.ADAPTIVE_PARETO.HIST_ETA = 0.1
    # Hierarchical experts. Off by default so the Pareto path and old
    # checkpoints stay unchanged.
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION = CN()
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.ENABLED = False
    # custom | full | three_meta | three_no_meta | single_temporal | single_visual
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.VARIANT = "full"
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.HIDDEN_DIM = 128
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.CAUSE_DIM = 32
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.REPORT_DIM = 32
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.TEMPORAL_EXPERT = True
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.VISUAL_EXPERT = True
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.META_DECISION = True
    # Experts emit Δ; original Pareto catalog scores G vs C. Off = Meta apply.
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.PARETO_ON_EXPERTS = False
    # Sequential gates: Temporal then Visual. No joint BOTH catalog.
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.SERIAL_EXPERTS = False
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.GAIN_LOSS_WEIGHT = 1.0
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.DECISION_LOSS_WEIGHT = 1.0
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.STRENGTH_LOSS_WEIGHT = 0.5
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.ORACLE_EPSILON = 1e-4
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.CANDIDATE_EVAL_ENABLED = True
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.CANDIDATE_EVAL_PROB = 1.0
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.CANDIDATE_EVAL_MAX_EXPERTS = 3
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.APPLY_AT_TEST = True
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.ACTION_MIX_ENABLED = False
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.ACTION_MIX_PROBS = [
        0.25,
        0.25,
        0.25,
        0.25,
    ]
    # Diagnostic: L_T+L_V+L_O on independent candidates. Off by default.
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.INDEPENDENT_SEG_SUP = False
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.INDEPENDENT_STRENGTH = 1.0
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.EXCLUSIVE_SEG_SUP = False
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.EXCLUSIVE_TEMPORAL_THR = 0.07
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.EXCLUSIVE_VISUAL_THR = 0.045
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.EXCLUSIVE_OCC_GATE = 0.5
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.EXPERT_ONLY_TRAIN = False
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.GAIN_ONLY_TRAIN = False
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.JOINT_GAIN_ONLY_TRAIN = False
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.JOINT_GAIN_HIDDEN = 32
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.JOINT_GAIN_LOSS_WEIGHT = 1.0
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.ACTION_RISK_ONLY_TRAIN = False
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.ACTION_RISK_HIDDEN = 32
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.ACTION_RISK_LOSS_WEIGHT = 1.0
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.RISK_THRESHOLD = 0.15
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.RISK_THRESHOLD_MODE = "fixed"
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.RISK_QUANTILE = 0.5
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.NET_UTILITY_LAMBDA = 0.1
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.ACTION_RISK_WEIGHTS = ""
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.INFER_FORCE_EXPERT = "risk_constrained_gain"
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.INFER_FORCE_STRENGTH = 1.0
    cfg.MODEL.BACKBONE.SUSPICION.HIERARCHICAL_REFLECTION.GAIN_MARGIN = 0.002

    # Original first-order query extrapolator (QueryStateCorrector).
    # Off by default so the native REVIS path is unchanged. This hat-Q is not the
    # ECBF guess: z_pred remains last_query_embed, suspicion only gates inject.
    # ENABLED+DECISION: Pareto picks lambda in {0, 0.1, ..., 0.6}, then
    # Q + lambda * (Q_hat - Q) on decoder_norm queries. DECISION=False restores
    # the fixed-ALPHA reproduction path. Do not fold hat-Q into z_pred.
    cfg.MODEL.BACKBONE.QUERY_CORRECTION = CN()
    cfg.MODEL.BACKBONE.QUERY_CORRECTION.ENABLED = False
    cfg.MODEL.BACKBONE.QUERY_CORRECTION.ALPHA = 0.1
    cfg.MODEL.BACKBONE.QUERY_CORRECTION.WRITE_MEMORY = False
    cfg.MODEL.BACKBONE.QUERY_CORRECTION.DECISION = True
    cfg.MODEL.BACKBONE.QUERY_CORRECTION.PARETO_ENABLED = True
    cfg.MODEL.BACKBONE.QUERY_CORRECTION.CANDIDATES = [
        0.0,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
    ]

    # Empty nodes so dumped yamls from retired experiments still merge.
    # Nothing in the current code reads these options.
    cfg.MODEL.BACKBONE.SUSPICION.SUBSPACE_GATE = CN()
    cfg.MODEL.BACKBONE.GRASSMANN_CUSUM = CN()
    cfg.MODEL.BACKBONE.FRGR = CN()
    cfg.MODEL.BACKBONE.TCGR = CN()
    cfg.MODEL.BACKBONE.CLIP_REFLECT = CN()
    cfg.MODEL.BACKBONE.OVVIS = CN()


# Keys written by retired experiments. Old dumped configs still load; the
# options themselves are no longer read.
_RETIRED_BACKBONE_KEYS = (
    "GRASSMANN_CUSUM",
    "FRGR",
    "TCGR",
    "CLIP_REFLECT",
    "OVVIS",
)
_RETIRED_SUSPICION_KEYS = ("SUBSPACE_GATE",)


def drop_retired_config_keys(loaded):
    """Remove retired backbone keys from a yaml dict before it is merged."""
    if not isinstance(loaded, dict):
        return loaded
    model = loaded.get("MODEL")
    if isinstance(model, dict):
        backbone = model.get("BACKBONE")
        if isinstance(backbone, dict):
            removed = [key for key in _RETIRED_BACKBONE_KEYS if key in backbone]
            for key in removed:
                backbone.pop(key, None)
            if removed:
                print(
                    "Ignoring retired MODEL.BACKBONE keys from the config file: "
                    + ", ".join(removed)
                )
    return loaded


def filter_retired_opts(opts):
    """Drop command-line overrides for retired experiments. Pairs are key, value."""
    if not opts:
        return opts
    kept = []
    skipped = []
    i = 0
    while i < len(opts):
        key = str(opts[i])
        retired = any(
            name in key for name in _RETIRED_BACKBONE_KEYS + _RETIRED_SUSPICION_KEYS
        )
        if retired:
            skipped.append(key)
            i += 2 if i + 1 < len(opts) else 1
            continue
        kept.append(opts[i])
        i += 1
    if skipped:
        print("Ignoring retired command-line options: " + ", ".join(skipped))
    return kept


def apply_suspicion_training_cfg(cfg):
    """Copy reflector-only train settings onto SOLVER / OUTPUT_DIR / flags."""
    suspect = cfg.MODEL.BACKBONE.SUSPICION
    if not bool(suspect.TRAIN_ONLY):
        return cfg
    cfg.MODEL.BACKBONE.SUSPICION.ENABLED = True
    if int(suspect.MAX_ITER) > 0:
        cfg.SOLVER.MAX_ITER = int(suspect.MAX_ITER)
    if int(suspect.WARMUP_STEPS) >= 0:
        cfg.SOLVER.WARMUP_STEPS = int(suspect.WARMUP_STEPS)
    if int(suspect.CHECKPOINT_PERIOD) > 0:
        cfg.SOLVER.CHECKPOINT_PERIOD = int(suspect.CHECKPOINT_PERIOD)
    if str(suspect.OUTPUT_DIR).strip():
        cfg.OUTPUT_DIR = str(suspect.OUTPUT_DIR)
    return cfg


def merge_revis_config(cfg, config_file, opts=None):
    """Load a yaml, ignore retired CLI keys, then apply train-only copies."""
    cfg.merge_from_file(config_file)
    cfg.merge_from_list(filter_retired_opts(list(opts) if opts else []))
    apply_suspicion_training_cfg(cfg)
    return cfg

