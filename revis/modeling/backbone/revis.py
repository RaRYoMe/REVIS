# ---------------------------------------------------------------
# © 2025 Mobile Perception Systems Lab at TU/e. All rights reserved.
# Licensed under the MIT License.
#
# Portions of this file are adapted from:
# - the EoMT repository https://github.com/tue-mps/eomt/tree/master/models
# Used under the MIT License.
# ---------------------------------------------------------------
import logging
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from detectron2.modeling import Backbone, BACKBONE_REGISTRY

from .vit import ViT

from .dinov3_layers import DINOv3ViTRopePositionEmbedding, fuse_dinov3_qkv_projections
from ..decoders.video_decoder_online import Decoder as DecoderOnline
from ..query_state_reflector import parse_decision_mode
from ..proposed_query_strategy import parse_query_strategy


def _decision_select_kwargs(cfg) -> dict:
    node = getattr(cfg.MODEL.BACKBONE.SUSPICION, "DECISION_SELECT", None)
    if node is None:
        return {
            "enabled": True,
            "mode": "manual",
            "pareto_enabled": True,
            "candidates": (0.0, 0.25, 0.5, 1.0),
            "w_obs": 1.0,
            "w_id": 1.0,
            "w_cost": 1.0,
            "min_obs_gain": 0.0,
            "max_id_risk": 1.0,
            "occ_thresh": 0.5,
            "diagnostics": False,
        }
    mode = parse_decision_mode(getattr(node, "MODE", "manual"))
    enabled = bool(node.ENABLED)
    if mode == "adaptive_learnable" and not enabled:
        raise ValueError(
            "DECISION_SELECT.MODE=adaptive_learnable requires ENABLED=True."
        )
    return {
        "enabled": enabled,
        "mode": mode,
        "pareto_enabled": bool(node.PARETO_ENABLED),
        "candidates": tuple(float(v) for v in list(node.CANDIDATES)),
        "w_obs": float(node.W_OBS),
        "w_id": float(node.W_ID),
        "w_cost": float(node.W_COST),
        "min_obs_gain": float(node.MIN_OBS_GAIN),
        "max_id_risk": float(node.MAX_ID_RISK),
        "occ_thresh": float(node.OCC_THRESH),
        "diagnostics": bool(getattr(node, "DIAGNOSTICS", False)),
    }


def _selective_correction_kwargs(cfg) -> dict:
    node = getattr(cfg.MODEL.BACKBONE.SUSPICION, "SELECTIVE_CORRECTION", None)
    if node is None:
        payload = {"mode": "baseline", "alpha_max": 1.0, "hidden_dim": 64}
    else:
        mode = str(node.MODE)
        allowed = ("baseline", "risk_only", "selective_correction")
        if mode not in allowed:
            raise ValueError(
                "SUSPICION.SELECTIVE_CORRECTION.MODE must be one of "
                f"{allowed}, got {mode!r}"
            )
        payload = {
            "mode": mode,
            "alpha_max": float(node.ALPHA_MAX),
            "hidden_dim": int(node.HIDDEN_DIM),
        }
    payload["decision"] = _decision_select_kwargs(cfg)
    payload["residual_diagnostics"] = bool(
        getattr(cfg.MODEL.BACKBONE.SUSPICION, "RESIDUAL_DIAGNOSTICS", False)
    )
    payload["amplitude_multiplier"] = float(
        getattr(cfg.MODEL.BACKBONE.SUSPICION, "AMPLITUDE_MULTIPLIER", 1.0)
    )
    payload["direction_diagnostics"] = bool(
        getattr(cfg.MODEL.BACKBONE.SUSPICION, "DIRECTION_DIAGNOSTICS", False)
    )
    payload["direction_counterfactual"] = bool(
        getattr(cfg.MODEL.BACKBONE.SUSPICION, "DIRECTION_COUNTERFACTUAL", False)
    )
    payload["direction_counterfactual_seed"] = int(
        getattr(cfg.MODEL.BACKBONE.SUSPICION, "DIRECTION_COUNTERFACTUAL_SEED", 20261024)
    )
    payload["direction_alignment"] = bool(
        getattr(cfg.MODEL.BACKBONE.SUSPICION, "DIRECTION_ALIGNMENT", False)
    )
    adaptive = getattr(cfg.MODEL.BACKBONE.SUSPICION, "ADAPTIVE_PARETO", None)
    if adaptive is None:
        payload["adaptive_pareto"] = {
            "candidates": (0.0, 0.25, 0.5, 1.0),
            "hidden_dim": 32,
            "explore_eps": 0.2,
            "value_loss_weight": 1.0,
            "fixed_lambda": 1.0,
            "suspect_rho": 0.5,
            "enable_hist": True,
            "decision_score_mode": "efficiency",
            "pareto_utility_mu": 0.1,
            "vis_warmup_enabled": False,
            "vis_warmup_iters": 2000,
            "vis_warmup_lambda": 1.0,
            "action_warmup_enabled": False,
            "action_warmup_start": 0,
            "action_warmup_iters": 8000,
            "action_warmup_probs": (0.25, 0.25, 0.25, 0.25),
            "action_warmup_lambda": 1.0,
            "action_warmup_alpha": 1.0,
            "vis_reliability_enabled": False,
            "vis_reliability_hidden_dim": 32,
            "vis_reliability_init_bias": -2.0,
            "hist_residual_compensation": False,
            "hist_eta": 0.1,
        }
    else:
        payload["adaptive_pareto"] = {
            "candidates": tuple(float(v) for v in list(adaptive.CANDIDATES)),
            "hidden_dim": int(adaptive.HIDDEN_DIM),
            "explore_eps": float(adaptive.EXPLORE_EPS),
            "value_loss_weight": float(adaptive.VALUE_LOSS_WEIGHT),
            "fixed_lambda": float(getattr(adaptive, "FIXED_LAMBDA", 1.0)),
            "value_target": str(getattr(adaptive, "VALUE_TARGET", "binary")),
            "suspect_rho": float(getattr(adaptive, "SUSPECT_RHO", 0.5)),
            "enable_hist": bool(getattr(adaptive, "ENABLE_HIST", True)),
            "decision_score_mode": str(
                getattr(adaptive, "DECISION_SCORE_MODE", "efficiency")
            ),
            "pareto_utility_mu": float(getattr(adaptive, "PARETO_UTILITY_MU", 0.1)),
            "vis_warmup_enabled": bool(getattr(adaptive, "VIS_WARMUP_ENABLED", False)),
            "vis_warmup_iters": int(getattr(adaptive, "VIS_WARMUP_ITERS", 2000)),
            "vis_warmup_lambda": float(getattr(adaptive, "VIS_WARMUP_LAMBDA", 1.0)),
            "action_warmup_enabled": bool(
                getattr(adaptive, "ACTION_WARMUP_ENABLED", False)
            ),
            "action_warmup_start": int(getattr(adaptive, "ACTION_WARMUP_START", 0)),
            "action_warmup_iters": int(getattr(adaptive, "ACTION_WARMUP_ITERS", 8000)),
            "action_warmup_probs": tuple(
                float(v)
                for v in list(getattr(adaptive, "ACTION_WARMUP_PROBS", (0.25, 0.25, 0.25, 0.25)))
            ),
            "action_warmup_lambda": float(getattr(adaptive, "ACTION_WARMUP_LAMBDA", 1.0)),
            "action_warmup_alpha": float(getattr(adaptive, "ACTION_WARMUP_ALPHA", 1.0)),
            "vis_reliability_enabled": bool(
                getattr(adaptive, "VIS_RELIABILITY_ENABLED", False)
            ),
            "vis_reliability_hidden_dim": int(
                getattr(adaptive, "VIS_RELIABILITY_HIDDEN_DIM", 32)
            ),
            "vis_reliability_init_bias": float(
                getattr(adaptive, "VIS_RELIABILITY_INIT_BIAS", -2.0)
            ),
            "hist_residual_compensation": bool(
                getattr(adaptive, "HIST_RESIDUAL_COMPENSATION", False)
            ),
            "hist_eta": float(getattr(adaptive, "HIST_ETA", 0.1)),
        }
    from ..hierarchical_reflection import hierarchical_cfg_from_node

    payload["hierarchical_reflection"] = hierarchical_cfg_from_node(
        getattr(cfg.MODEL.BACKBONE.SUSPICION, "HIERARCHICAL_REFLECTION", None)
    )
    return payload



class REVIS_CLASS(nn.Module):
    def __init__(
        self,
        img_size,
        num_classes,
        name,
        num_frames,
        num_q: int = 200,
        num_blocks: int = 6,
        masked_attn_enabled: bool = True,
        extra_bn: bool = True,
        interaction_indices: List[int] | torch.Tensor = [5, 11, 17, 23],
        lateral_projection: str = "mlp",
        residual_projection: bool = True,
        residual_path: bool = True,
        level_scalers: bool = True, 
        decoder_pe: str = 'rope',
        hidden_dim: Optional[int] = None,
        decoder_type: str = 'online',
        frozen_encoder: bool = True,
        fused_qkv: bool = False,
        suspicion: bool = False,
        suspect_residual_scale: float = 0.01,
        suspect_k_value: float = 0.01,
        suspect_occupancy_gate: bool = True,
        suspect_track_layers: int = 0,
        suspect_write_memory: bool = False,
        suspect_selective: Optional[dict] = None,
        query_strategy: str = "revis",
        query_correction: Optional[dict] = None,
    ):
        super().__init__()

        self.fused_qkv = fused_qkv
        self.query_strategy = query_strategy

        if self.fused_qkv and decoder_pe != 'rope':
            raise ValueError("fused_qkv requires decoder_pe='rope'.")

        self.encoder = ViT(img_size=img_size, backbone_name=name, frozen_encoder=frozen_encoder)
        self.encoder.backbone.patch_embed.strict_img_size = False
        self.encoder.backbone.patch_embed.dynamic_img_pad = False
        self.encoder.backbone.dynamic_img_size = True
        self.num_q = num_q
        self.num_frames = num_frames
        self.num_blocks = num_blocks
        self.masked_attn_enabled = masked_attn_enabled
        self.extra_bn = extra_bn
        # TRAIN_ONLY sets this so SyncBatchNorm running stats stay at the
        # loaded REVIS values. requires_grad=False does not stop those buffers.
        self.freeze_bn_stats = False
        # TRAIN_DECODER + TRAIN_ENCODER_TAIL: last N blocks train; earlier under no_grad.
        self.train_encoder_tail = 0
        self.interaction_indices = interaction_indices
        self.residual_projection = residual_projection
        self.residual_path = residual_path
        self.level_scalers = level_scalers
        self.decoder_pe = decoder_pe
        self.num_levels = len(self.interaction_indices) - 1
        self.decoder_type = decoder_type
       

        
        if self.encoder.is_dinov3:
            self.num_heads = self.encoder.backbone.blocks[0].attention.num_heads
        else:
            self.num_heads = self.encoder.backbone.blocks[0].attn.num_heads

        if self.extra_bn:
            self.bn = nn.ModuleList([nn.SyncBatchNorm(self.encoder.backbone.embed_dim)
             for _ in range(len(self.interaction_indices)) ])

        if not self.encoder.is_dinov3 and self.decoder_pe == 'rope':
            self.rope = DINOv3ViTRopePositionEmbedding(
                hidden_size = self.encoder.backbone.embed_dim,
                num_attention_heads = self.num_heads,
                image_size = self.encoder.image_size[0],
                patch_size = self.encoder.backbone.patch_embed.patch_size[0],
            )
        
        if self.decoder_type == 'online':
            self.decoder = DecoderOnline(
                    embed_dim = self.encoder.backbone.embed_dim,
                    hidden_dim = hidden_dim, # MLP hidden dim
                    num_prefix_tokens = self.encoder.backbone.num_prefix_tokens,
                    grid_size = self.encoder.backbone.patch_embed.grid_size,
                    patch_size = self.encoder.backbone.patch_embed.patch_size,
                    num_classes = num_classes,
                    num_q = num_q,
                    num_blocks = num_blocks,
                    masked_attn_enabled = masked_attn_enabled,
                    interaction_indices = interaction_indices,
                    lateral_projection = lateral_projection,
                    residual_projection = residual_projection,
                    residual_path = residual_path,
                    level_scalers = level_scalers,
                    num_heads = self.num_heads,
                    decoder_pe = decoder_pe,
                    num_frames = num_frames,
                    suspicion = suspicion,
                    suspect_residual_scale = suspect_residual_scale,
                    suspect_k_value = suspect_k_value,
                    suspect_occupancy_gate = suspect_occupancy_gate,
                    suspect_track_layers = suspect_track_layers,
                    suspect_write_memory = suspect_write_memory,
                    suspect_selective = suspect_selective,
                    query_strategy = query_strategy,
                    query_correction = query_correction,
                )

  
    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_bn_stats and self.extra_bn:
            self.bn.eval()
        return self

    def normalize_features(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        normed_features = []
        for i, feature in enumerate(features):
            if self.extra_bn:
                feature = self.bn[i](feature.permute(0, 2, 1)).permute(0, 2, 1)
            normed_features.append(feature)
        return normed_features

   
    def dinov2_forward(
        self,
        x: torch.Tensor,
        encoder_frozen: bool = False,
    ) -> List[torch.Tensor]:
        backbone = self.encoder.backbone

        def _forward_features(x: torch.Tensor) -> torch.Tensor:
            features: List[torch.Tensor] = []

            x = backbone.patch_embed(x)
            _, H, W ,_= x.shape
            x = backbone._pos_embed(x)
            x = backbone.patch_drop(x)
            x = backbone.norm_pre(x)
            
            for idx, block in enumerate(backbone.blocks):
                x = block(x)
                if idx in self.interaction_indices:
                    features.append(backbone.norm(x))

            return features, H, W

        def _forward_features_tail(x: torch.Tensor, n_tail: int) -> torch.Tensor:
            """Early blocks under no_grad; only last n_tail blocks keep the graph."""
            features: List[torch.Tensor] = []
            n_blocks = len(backbone.blocks)
            split = max(0, n_blocks - int(n_tail))

            with torch.no_grad():
                x = backbone.patch_embed(x)
                _, H, W, _ = x.shape
                x = backbone._pos_embed(x)
                x = backbone.patch_drop(x)
                x = backbone.norm_pre(x)
                for idx in range(split):
                    x = backbone.blocks[idx](x)
                    if idx in self.interaction_indices:
                        features.append(backbone.norm(x))

            x = x.detach()
            for idx in range(split, n_blocks):
                x = backbone.blocks[idx](x)
                if idx in self.interaction_indices:
                    features.append(backbone.norm(x))

            return features, H, W

        n_tail = int(getattr(self, "train_encoder_tail", 0) or 0)
        if encoder_frozen:
            with torch.no_grad():
                features, H, W = _forward_features(x) # there is an internal compile bug with inference_mode, so we use no_grad instead
        elif n_tail > 0:
            features, H, W = _forward_features_tail(x, n_tail)
        else:
            features, H, W = _forward_features(x)

        normed_features = self.normalize_features(features)

        return normed_features, H, W
    
    def dinov3_forward(
        self,
        x: torch.Tensor,
        encoder_frozen: bool = False,
    ) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """Forward pass for DINOv3 models with optional frozen encoder."""

        def _forward_features(x: torch.Tensor) -> torch.Tensor:
            features: List[torch.Tensor] = []
            H , W = x.shape[2] // self.encoder.backbone.patch_embed.patch_size[0], x.shape[3] // self.encoder.backbone.patch_embed.patch_size[1]
            rope = self.encoder.backbone.rope_embeddings(x)
            x = self.encoder.backbone.patch_embed(x)
            
            for i, layer_module in enumerate(self.encoder.backbone.blocks):
                x = layer_module(
                    x,
                    attention_mask=None,
                    position_embeddings=rope,
                )

                if i in self.interaction_indices:
                    features.append(self.encoder.backbone.norm(x))
            return features, rope, H, W
        
        if encoder_frozen:
            with torch.no_grad():
                features, rope, H, W = _forward_features(x)
        else:
            features, rope, H, W = _forward_features(x)

        normed_features = self.normalize_features(features)

        return normed_features, rope, H, W

    def eva_forward(
        self,
        x: torch.Tensor,
        encoder_frozen: bool = False,
    ) -> List[torch.Tensor]:

        def _forward_features(x: torch.Tensor) -> torch.Tensor:
            features: List[torch.Tensor] = []
            H , W = x.shape[2] // self.encoder.backbone.patch_embed.patch_size[0], x.shape[3] // self.encoder.backbone.patch_embed.patch_size[1]
            x = self.encoder.backbone.patch_embed(x)
            x, rope = self.encoder.backbone._pos_embed(x)
            x = self.encoder.backbone.norm_pre(x)

            for i, layer_module in enumerate(self.encoder.backbone.blocks):
                    x = layer_module(x, rope=rope)
                    if i in self.interaction_indices:
                        features.append(self.encoder.backbone.norm(x))

            return features, rope, H, W
        
        if encoder_frozen:
            with torch.no_grad():
                features, rope, H, W = _forward_features(x)
        else:
            features, rope, H, W = _forward_features(x)

        normed_features = self.normalize_features(features)

        return normed_features, rope, H, W

    def forward(
        self,
        x: torch.Tensor,
        resume: bool = False,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        # x = (x - self.encoder.pixel_mean) / self.encoder.pixel_std

        # ========== ENCODER FORWARD ==========

        if self.encoder.is_dinov3:
            outputs, rope, H, W = self.dinov3_forward(x, encoder_frozen=self.encoder.is_frozen)
        elif self.encoder.is_eva:
            outputs, _, H, W = self.eva_forward(x, encoder_frozen=self.encoder.is_frozen) # this should return rope
            # EVA rope is not compatible with DINOv3 layers in the decoder, recompute it for simplicity
            if self.decoder_pe == 'rope':
                rope = self.rope(x)
        else:
            outputs, H, W = self.dinov2_forward(x, encoder_frozen=self.encoder.is_frozen)

            if self.decoder_pe == 'rope':
                rope = self.rope(x)

        if self.decoder_pe != 'rope':
            rope = None

        # ========== DECODER FORWARD ==========

        if self.decoder_type == 'online':
            out = self.decoder(outputs, rope, H, W, resume=resume)
        else:
            out = self.decoder(outputs, rope, H, W)

        # Final predictions
        return out

    def _maybe_apply_fused_qkv(self) -> None:
        if not self.fused_qkv or not self.encoder.is_dinov3:
            return

        needs_fusion = any(
            hasattr(module, 'q_proj') and hasattr(module, 'k_proj') and hasattr(module, 'v_proj') and hasattr(module, 'o_proj')
            for _, module in self.named_modules()
        )
        if needs_fusion:
            print("Applying fused QKV projections for DINOv3...")
            fused_count = fuse_dinov3_qkv_projections(self)
            logging.info(f"Applied fused_qkv to {fused_count} attention modules")

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        try:
            incompatible = super().load_state_dict(state_dict, strict=strict, assign=assign)
        except TypeError:
            incompatible = super().load_state_dict(state_dict, strict=strict)

        self._maybe_apply_fused_qkv()
        return incompatible

@BACKBONE_REGISTRY.register()
class REVIS(REVIS_CLASS, Backbone):
    def __init__(self, cfg, input_shape):
        self.img_size=cfg.MODEL.BACKBONE.IMG_SIZE
        self.num_q = cfg.MODEL.BACKBONE.NUM_OBJECT_QUERIES
        self.num_classes=cfg.MODEL.BACKBONE.NUM_CLASSES
        self.name=cfg.MODEL.BACKBONE.MODEL_NAME
        self.num_frames = cfg.INPUT.SAMPLING_FRAME_NUM  
        self.extra_bn = cfg.MODEL.BACKBONE.EXTRA_BN
        self.num_blocks = cfg.MODEL.BACKBONE.NUM_BLOCKS
        self.masked_attn_enabled = cfg.MODEL.BACKBONE.MASKED_ATTN_ENABLED
        self.interaction_indices = cfg.MODEL.BACKBONE.INTERACTION_INDICES
        self.residual_projection = cfg.MODEL.BACKBONE.RESIDUAL_PROJECTION
        self.residual_path = cfg.MODEL.BACKBONE.RESIDUAL_PATH
        self.level_scalers = cfg.MODEL.BACKBONE.LEVEL_SCALERS
        self.decoder_pe = cfg.MODEL.BACKBONE.DECODER_PE
        self.decoder_type = cfg.MODEL.BACKBONE.DECODER_TYPE
        self.frozen_encoder = cfg.MODEL.BACKBONE.FROZEN_ENCODER
        self.lateral_projection = cfg.MODEL.BACKBONE.LATERAL_PROJECTION
        self.start_steps = cfg.MODEL.BACKBONE.START_STEPS
        self.end_steps = cfg.MODEL.BACKBONE.END_STEPS
        self.hidden_dim = cfg.MODEL.BACKBONE.HIDDEN_DIM
        self.fused_qkv = cfg.MODEL.BACKBONE.FUSED_QKV
        self.suspicion = bool(cfg.MODEL.BACKBONE.SUSPICION.ENABLED)
        self.suspect_residual_scale = float(cfg.MODEL.BACKBONE.SUSPICION.RESIDUAL_SCALE)
        self.suspect_k_value = float(cfg.MODEL.BACKBONE.SUSPICION.K_VALUE)
        self.suspect_occupancy_gate = bool(cfg.MODEL.BACKBONE.SUSPICION.OCCUPANCY_GATE)
        self.suspect_track_layers = 0
        self.suspect_write_memory = False
        if self.suspicion:
            write_memory = bool(cfg.MODEL.BACKBONE.SUSPICION.WRITE_MEMORY)
            if bool(cfg.MODEL.BACKBONE.SUSPICION.SPLIT_DECODER):
                track_layers = int(cfg.MODEL.BACKBONE.SUSPICION.TRACK_LAYERS)
                if not (0 < track_layers < self.num_blocks):
                    raise ValueError(
                        "SUSPICION.SPLIT_DECODER needs 0 < TRACK_LAYERS < NUM_BLOCKS, "
                        f"got TRACK_LAYERS={track_layers} NUM_BLOCKS={self.num_blocks}."
                    )
                self.suspect_track_layers = track_layers
                self.suspect_write_memory = write_memory
                logging.info(
                    "SUSPICION stage %s: track layers=%s/%s, reflected query %s memory",
                    "C" if write_memory else "B",
                    track_layers,
                    self.num_blocks,
                    "is written to" if write_memory else "is not written to",
                )
            elif write_memory:
                raise ValueError("SUSPICION.WRITE_MEMORY requires SPLIT_DECODER.")
        self.suspect_selective = _selective_correction_kwargs(cfg)
        self.query_correction = {
            "enabled": False,
            "alpha": 0.1,
            "write_memory": False,
            "decision": True,
            "pareto_enabled": True,
            "candidates": (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6),
        }
        self.query_strategy = parse_query_strategy(
            getattr(cfg.MODEL, "QUERY_STRATEGY", "revis")
        )
        if not self.suspicion:
            raise ValueError(
                "QUERY_STRATEGY=revis requires SUSPICION.ENABLED."
            )
        track_layers = int(cfg.MODEL.BACKBONE.SUSPICION.TRACK_LAYERS)
        if not (0 < track_layers < self.num_blocks):
            raise ValueError(
                f"QUERY_STRATEGY=revis needs 0 < TRACK_LAYERS < NUM_BLOCKS, "
                f"got TRACK_LAYERS={track_layers} NUM_BLOCKS={self.num_blocks}."
            )
        self.suspect_track_layers = track_layers
        logging.info(
            "QUERY_STRATEGY=revis: Q_pred from entry+V, native track %s/%s, "
            "s_obs=||Y_t-Q_pred||/||Q_pred||, REVIS once on q_trk.",
            track_layers,
            self.num_blocks,
        )
        if self.suspect_selective["mode"] != "baseline" and not self.suspicion:
            raise ValueError(
                "SELECTIVE_CORRECTION.MODE=%s requires SUSPICION.ENABLED."
                % self.suspect_selective["mode"]
            )
        if self.suspect_selective["decision"]["enabled"] and not self.suspicion:
            raise ValueError("DECISION_SELECT.ENABLED requires SUSPICION.ENABLED.")
        
        
        super().__init__(
            img_size=self.img_size,
            num_classes=self.num_classes,
            name=self.name,
            num_q = self.num_q,
            num_frames= self.num_frames,
            extra_bn = self.extra_bn,
            num_blocks = self.num_blocks,
            masked_attn_enabled = self.masked_attn_enabled,
            interaction_indices = self.interaction_indices, 
            residual_projection = self.residual_projection,
            residual_path = self.residual_path,
            level_scalers = self.level_scalers,
            decoder_pe = self.decoder_pe,
            decoder_type = self.decoder_type,
            frozen_encoder = self.frozen_encoder,
            lateral_projection= self.lateral_projection,
            hidden_dim = self.hidden_dim,
            fused_qkv = self.fused_qkv,
            suspicion = self.suspicion,
            suspect_residual_scale = self.suspect_residual_scale,
            suspect_k_value = self.suspect_k_value,
            suspect_occupancy_gate = self.suspect_occupancy_gate,
            suspect_track_layers = self.suspect_track_layers,
            suspect_write_memory = self.suspect_write_memory,
            suspect_selective = self.suspect_selective,
            query_strategy = self.query_strategy,
            query_correction = self.query_correction,
        )

       