# ---------------------------------------------------------------
# © 2025 Mobile Perception Systems Lab at TU/e. All rights reserved.
# Licensed under the MIT License.
#
# Portions of this file are adapted from the timm library by Ross Wightman,
# used under the Apache 2.0 License.
# ---------------------------------------------------------------

from typing import Optional, List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import einops
from torch.utils.checkpoint import checkpoint

from timm.layers import trunc_normal_
from ..backbone.scale_block import ScaleBlock, Mask2FormerSinePositionEmbedding
from ..backbone.dinov3_layers import DINOv3ViTLayer
from ..query_state_reflector import QueryStateReflector
from ..hierarchical_reflection import (
    ACTION_BOTH,
    ACTION_NAMES,
    ACTION_NONE,
    ACTION_T,
    ACTION_TEMPORAL,
    ACTION_TV,
    ACTION_V,
    ACTION_VISUAL,
    N_CANDIDATE,
    HierarchicalMultiExpertFramework,
    apply_tv_both_correction,
    assign_risk_constrained_gain_action,
    parse_hierarchical_kwargs,
)
from ..adaptive_pareto import (
    CorrectionValueEstimator,
    DEFAULT_HIST_ETA,
    DEFAULT_TREND_BETA,
    MODE_BOTH,
    MODE_HIST,
    MODE_NONE,
    MODE_VIS,
    apply_decided_correction,
    build_reflect_evidence,
    committed_history_delta,
    compute_entry_velocity,
    compute_temporal_prior,
    decide_correction_action,
    observation_evidence,
    parse_lambda_candidates,
    predict_query_reference,
    summarize_infer_value_stats,
    update_suspect_state,
)
from ..proposed_query_strategy import parse_query_strategy

class Decoder(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        hidden_dim: Optional[int], 
        num_prefix_tokens: int,
        grid_size: Tuple[int, int],
        patch_size: Tuple[int, int],
        num_classes: int,
        num_q: int,
        num_blocks: int = 6,
        masked_attn_enabled: bool = True,
        interaction_indices: List[int] | torch.Tensor = [5, 11, 17, 23],
        lateral_projection: str = "mlp",
        residual_projection: bool = True,
        residual_path: bool = True, # Not used
        level_scalers: bool = True,
        num_heads: int = 16,
        decoder_pe: str = 'rope',
        num_frames: int = 5,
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

        self.embed_dim = embed_dim
        self.num_prefix_tokens = num_prefix_tokens
        self.grid_size = grid_size
        self.patch_size = patch_size
        self.num_q = num_q
        self.num_blocks = num_blocks
        self.masked_attn_enabled = masked_attn_enabled
        self.interaction_indices = interaction_indices
        self.residual_projection = residual_projection
        self.level_scalers = level_scalers
        self.decoder_pe = decoder_pe
        self.mask_classification = True
        self.num_frames = num_frames

        if self.decoder_pe == 'sin':
            self.pe = Mask2FormerSinePositionEmbedding(
                num_pos_feats=embed_dim // 2, normalize=True
            )
        elif self.decoder_pe == 'learnable':
            self.pe = nn.Parameter(torch.randn(1, grid_size[0] * grid_size[1], embed_dim))
            trunc_normal_(self.pe, std=.02)
            
        self.num_levels = len(self.interaction_indices)

        self.register_buffer("attn_mask_probs", torch.ones(num_blocks))

        ##### LATERAL PROJECTIONS #####
        if self.num_levels:
            if lateral_projection == 'linear':
                self.lateral_projections = nn.ModuleList([
                    nn.Linear(embed_dim, embed_dim)
                    for _ in range(self.num_levels)])
            elif lateral_projection == 'mlp':
                self.lateral_projections = nn.ModuleList([
                    nn.Sequential(
                    nn.Linear(embed_dim, embed_dim // 2),
                    nn.GELU(),
                    nn.Linear(embed_dim // 2, embed_dim))
                    for _ in range(self.num_levels)])
            else:
                self.lateral_projections = nn.ModuleList([
                    nn.Identity() 
                    for _ in range(self.num_levels)])

            if self.level_scalers:
                self.scalers = nn.ParameterList([
                    nn.Parameter(torch.ones(embed_dim))
                    for _ in range(self.num_levels)])

        ##### DECODER #####
        self.q = nn.Embedding(num_q, embed_dim)

        self.blocks = nn.ModuleList()
        for _ in range(num_blocks):
            decoder_block = DINOv3ViTLayer(embed_dim, intermediate_size=hidden_dim, num_heads=num_heads)
            self.blocks.append(decoder_block)

        self.decoder_norm = nn.LayerNorm(embed_dim)

        ##### QUERY PROPAGATION #####
        self.query_updater = nn.Linear(embed_dim, embed_dim)
        self.last_query_embed = None
        # Off: no extra parameters, so old checkpoints still load strictly.
        self.query_reflector = None
        self._reflect_states = []
        self._risk_frames = []
        self._risk_valid_frames = []
        self._video_frame_index = 0
        self.suspect_track_layers = 0
        self.suspect_write_memory = False
        self.query_strategy = parse_query_strategy(query_strategy)
        self.adaptive_pareto_candidates = (0.0, 0.25, 0.5, 1.0)
        self.adaptive_pareto_explore_eps = 0.0
        self.adaptive_pareto_suspect_rho = 0.5
        self.adaptive_pareto_enable_hist = True
        self.adaptive_pareto_score_mode = "efficiency"
        self.adaptive_pareto_utility_mu = 0.1
        self.vis_warmup_enabled = False
        self.vis_warmup_iters = 0
        self.vis_warmup_lambda = 1.0
        self.action_warmup_enabled = False
        self.action_warmup_start = 0
        self.action_warmup_iters = 0
        self.action_warmup_probs = (0.25, 0.25, 0.25, 0.25)
        self.action_warmup_lambda = 1.0
        self.action_warmup_alpha = 1.0
        self.vis_reliability_enabled = False
        self.hist_residual_compensation = False
        self.hist_eta = DEFAULT_HIST_ETA
        self.last_reflect_train_stats = None
        self._pareto_s_prior = None
        self._prev_entry_query = None
        self._prev_entry_query2 = None
        self.query_trend_beta = DEFAULT_TREND_BETA
        self._value_frames = []
        self._value_valid_frames = []
        self._value_pick_frames = []
        self._value_lambda_frames = []
        self._value_alpha_frames = []
        self._ref_x_frames = []
        self.last_value_stats = None
        self.last_hier_stats = None
        self.hierarchical_reflector = None
        self.hier_candidate_eval = False
        self.hier_candidate_eval_prob = 1.0
        self.hier_candidate_eval_max_experts = 3
        self.hier_independent_seg_sup = False
        self.hier_expert_seg_grad = False
        self.hier_independent_strength = 1.0
        self.hier_exclusive_seg_sup = False
        self.hier_exclusive_temporal_thr = 0.07
        self.hier_exclusive_visual_thr = 0.045
        self.hier_exclusive_occ_gate = 0.5
        self.hier_gain_margin = 0.002
        _ = query_correction
        if not suspicion:
            raise ValueError("QUERY_STRATEGY=revis requires SUSPICION.")
        selective = dict(suspect_selective or {})
        decision = dict(selective.get("decision") or {})
        decision["enabled"] = False
        decision["mode"] = "manual"
        self.query_reflector = QueryStateReflector(
            embed_dim=embed_dim,
            num_heads=num_heads,
            residual_scale=suspect_residual_scale,
            k_value=suspect_k_value,
            occupancy_gate=suspect_occupancy_gate,
            selective_mode=str(selective.get("mode", "baseline")),
            selective_alpha_max=float(selective.get("alpha_max", 1.0)),
            risk_hidden_dim=int(selective.get("hidden_dim", 64)),
            decision_enabled=False,
            decision_mode="manual",
            decision_pareto=bool(decision.get("pareto_enabled", True)),
            decision_candidates=decision.get("candidates", (0.0, 0.25, 0.5, 1.0)),
            decision_w_obs=float(decision.get("w_obs", 1.0)),
            decision_w_id=float(decision.get("w_id", 1.0)),
            decision_w_cost=float(decision.get("w_cost", 1.0)),
            decision_min_obs_gain=float(decision.get("min_obs_gain", 0.0)),
            decision_max_id_risk=float(decision.get("max_id_risk", 1.0)),
            decision_occ_thresh=float(decision.get("occ_thresh", 0.5)),
            decision_diagnostics=False,
            residual_diagnostics=bool(selective.get("residual_diagnostics", False)),
            amplitude_multiplier=float(selective.get("amplitude_multiplier", 1.0)),
        )
        track_layers = int(suspect_track_layers)
        if not (0 < track_layers < num_blocks):
            raise ValueError(
                "QUERY_STRATEGY=revis needs 0 < TRACK_LAYERS < NUM_BLOCKS, "
                f"got TRACK_LAYERS={track_layers} NUM_BLOCKS={num_blocks}."
            )
        self.suspect_track_layers = track_layers
        self.suspect_write_memory = bool(suspect_write_memory)
        adaptive = dict(selective.get("adaptive_pareto") or {})
        self.adaptive_pareto_candidates = parse_lambda_candidates(
            adaptive.get("candidates", (0.0, 0.25, 0.5, 1.0))
        )
        self.adaptive_pareto_explore_eps = float(adaptive.get("explore_eps", 0.0))
        self.adaptive_pareto_suspect_rho = float(adaptive.get("suspect_rho", 0.5))
        self.adaptive_pareto_enable_hist = bool(adaptive.get("enable_hist", True))
        self.adaptive_pareto_score_mode = str(
            adaptive.get("decision_score_mode", "efficiency")
        )
        self.adaptive_pareto_utility_mu = float(adaptive.get("pareto_utility_mu", 0.1))
        self.vis_warmup_enabled = bool(adaptive.get("vis_warmup_enabled", False))
        self.vis_warmup_iters = int(adaptive.get("vis_warmup_iters", 2000))
        self.vis_warmup_lambda = float(adaptive.get("vis_warmup_lambda", 1.0))
        self.action_warmup_enabled = bool(adaptive.get("action_warmup_enabled", False))
        self.action_warmup_start = int(adaptive.get("action_warmup_start", 0))
        self.action_warmup_iters = int(adaptive.get("action_warmup_iters", 8000))
        probs = tuple(float(v) for v in list(adaptive.get("action_warmup_probs", (0.25, 0.25, 0.25, 0.25))))
        if len(probs) < 4:
            probs = (probs + (0.25, 0.25, 0.25, 0.25))[:4]
        self.action_warmup_probs = probs
        self.action_warmup_lambda = float(adaptive.get("action_warmup_lambda", 1.0))
        self.action_warmup_alpha = float(adaptive.get("action_warmup_alpha", 1.0))
        self.vis_reliability_enabled = bool(
            adaptive.get("vis_reliability_enabled", False)
        )
        self.hist_residual_compensation = bool(
            adaptive.get("hist_residual_compensation", False)
        )
        self.hist_eta = float(adaptive.get("hist_eta", DEFAULT_HIST_ETA))
        self.last_reflect_train_stats = None
        self.query_reflector.value_estimator = CorrectionValueEstimator(
            hidden_dim=int(adaptive.get("hidden_dim", 32))
        )
        hier_cfg = parse_hierarchical_kwargs(
            dict(selective.get("hierarchical_reflection") or {})
        )
        self.hier_candidate_eval = bool(hier_cfg.get("candidate_eval_enabled", True))
        self.hier_candidate_eval_prob = float(hier_cfg.get("candidate_eval_prob", 1.0))
        self.hier_candidate_eval_max_experts = int(
            hier_cfg.get("candidate_eval_max_experts", 3)
        )
        self.hier_apply_at_test = bool(hier_cfg.get("apply_at_test", True))
        self.hier_pareto_on_experts = False
        self.hier_serial_experts = False
        self.hier_independent_seg_sup = bool(hier_cfg.get("independent_seg_sup", False))
        self.hier_expert_seg_grad = bool(
            hier_cfg.get("independent_seg_sup_explicit", False)
        )
        self.hier_independent_strength = float(hier_cfg.get("independent_strength", 1.0))
        self.hier_exclusive_seg_sup = bool(hier_cfg.get("exclusive_seg_sup", False))
        self.hier_exclusive_temporal_thr = float(
            hier_cfg.get("exclusive_temporal_thr", 0.07)
        )
        self.hier_exclusive_visual_thr = float(
            hier_cfg.get("exclusive_visual_thr", 0.045)
        )
        self.hier_exclusive_occ_gate = float(
            hier_cfg.get("exclusive_occ_gate", 0.5)
        )
        if self.hier_exclusive_seg_sup:
            self.hier_independent_seg_sup = True
        self.hier_risk_threshold = float(hier_cfg.get("risk_threshold", 0.15))
        self._infer_action_hist = None
        if bool(hier_cfg.get("enabled", False)):
            self.hierarchical_reflector = HierarchicalMultiExpertFramework(
                embed_dim=embed_dim,
                hidden_dim=int(hier_cfg["hidden_dim"]),
                cause_dim=int(hier_cfg["cause_dim"]),
                report_dim=int(hier_cfg["report_dim"]),
                temporal_expert=bool(hier_cfg["temporal_expert"]),
                visual_expert=bool(hier_cfg["visual_expert"]),
                meta_decision=bool(hier_cfg["meta_decision"]),
                action_mix_enabled=bool(hier_cfg["action_mix_enabled"]),
                action_mix_probs=tuple(hier_cfg["action_mix_probs"]),
                joint_gain_hidden=int(hier_cfg.get("joint_gain_hidden", 32)),
                action_risk_hidden=int(hier_cfg.get("action_risk_hidden", 32)),
            )
            for param in self.query_reflector.value_estimator.parameters():
                param.requires_grad = False
        ##### HEADS #####
        max_patch_size = max(self.patch_size[0], self.patch_size[1])
        num_upscale = max(1, int(math.log2(max_patch_size)) - 2)

        self.upscale = nn.Sequential(
            *[ScaleBlock(embed_dim) for _ in range(num_upscale)],
        )

        self.mask_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        
        self.class_head = nn.Linear(embed_dim, num_classes + 1)

    def _predict(self, x: torch.Tensor, H: int, W: int) -> Tuple[torch.Tensor, torch.Tensor]:
        q = x[:, : self.num_q, :]

        class_logits = self.class_head(q)

        x = x[:, self.num_q + self.num_prefix_tokens :, :]
        x = x.transpose(1, 2).reshape(
            x.shape[0], -1, H, W
        )
        pixels = self.upscale(x)

        mask_logits = torch.einsum(
            "bqc, bchw -> bqhw", self.mask_head(q), pixels
        )

        return mask_logits, class_logits, q

    @torch.compiler.disable
    def _disable_attn_mask(self, attn_mask: torch.Tensor, prob: float) -> torch.Tensor:
        if prob < 1:
            random_queries = (
                torch.rand(attn_mask.shape[0], self.num_q, device=attn_mask.device)
                > prob
            )
            attn_mask[
                :, : self.num_q, self.num_q + self.num_prefix_tokens :
            ][random_queries] = True

        return attn_mask

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_seg_masks):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        if self.mask_classification:
            return [
                {"pred_logits": a, "pred_masks": b}
                for a, b in zip(outputs_class, outputs_seg_masks)
            ]
        else:
            
            return [{"pred_masks": b} for b in outputs_seg_masks]

    def _attn(
        self,
        module: nn.Module,
        x: torch.Tensor,
        mask: Optional[torch.Tensor],
        pe: Optional[torch.Tensor],
    ) -> torch.Tensor:

        if mask is not None:
            mask = mask[:, None, ...].expand(-1, module.num_heads, -1, -1)
        return module(x, mask, pe, self.decoder_pe)

    def _attn_mask(self, x: torch.Tensor, mask_logits: torch.Tensor, i: int, H: int, W: int) -> torch.Tensor:
        attn_mask = torch.ones(
            x.shape[0],
            x.shape[1],
            x.shape[1],
            dtype=torch.bool,
            device=x.device,
        )
        interpolated = F.interpolate(
            mask_logits,
            (H, W),
            mode="bilinear",
        )
        interpolated = interpolated.view(interpolated.size(0), interpolated.size(1), -1)
        
        # Mask query-to-patch interactions
        attn_mask[
            :,
            : self.num_q,
            self.num_q + self.num_prefix_tokens :,
        ] = (
            interpolated > 0
        )
        
        attn_mask = self._disable_attn_mask(
            attn_mask,
            self.attn_mask_probs[i],
        )
            
        return attn_mask

    def block_forward(
        self,
        x: torch.Tensor,
        block: nn.Module,
        attn_mask: Optional[torch.Tensor],
        pe: Optional[torch.Tensor],
    ) -> torch.Tensor:
        
        attn_out = self._attn(block.attention, block.norm1(x), attn_mask, pe=pe)
        x = x + block.layer_scale1(attn_out)

        mlp_out = block.mlp(block.norm2(x))
        x = x + block.layer_scale2(mlp_out)
        return x

    def _clear_memory(self):
        del self.last_query_embed
        self.last_query_embed = None
        if self.query_reflector is not None:
            self.query_reflector.clear()
        self._reflect_states = []
        self._pareto_s_prior = None
        self._prev_entry_query = None
        self._prev_entry_query2 = None
        self._video_frame_index = 0
        return

    def reset_infer_action_hist(self) -> None:
        self._infer_action_hist = {
            "NONE": 0,
            "T": 0,
            "V": 0,
            "TV": 0,
            "n_occ": 0,
            "n_all": 0,
            "risk_rejected_temporal": 0,
            "risk_rejected_visual": 0,
            "risk_rejected_joint": 0,
            "risk_pred_sum_t": 0.0,
            "risk_pred_sum_v": 0.0,
            "risk_pred_sum_tv": 0.0,
            "risk_n": 0,
            "risk_thr_sum": 0.0,
            "risk_thr_n": 0,
            "risk_all_blocked": 0,
            "gain_pred_sum_t": 0.0,
            "gain_pred_sum_v": 0.0,
            "gain_pred_sum_tv": 0.0,
            "gain_pred_selected_sum": 0.0,
            "applied_l2_sum": 0.0,
            "decision_policy": "",
        }

    def infer_action_hist_summary(self) -> dict:
        hist = dict(self._infer_action_hist or {})
        n_occ = int(hist.get("n_occ", 0))
        n_all = int(hist.get("n_all", 0))
        occ_den = max(n_occ, 1)
        all_den = max(n_all, 1)
        summary = dict(hist)
        summary["n_empty"] = max(n_all - n_occ, 0)
        for name in ACTION_NAMES:
            cnt = int(hist.get(name, 0))
            summary[f"{name.lower()}_occ_ratio"] = cnt / occ_den
            summary[f"{name.lower()}_all_ratio"] = cnt / all_den
        summary["occupied_ratio"] = n_occ / all_den
        summary["action_none_ratio"] = summary["none_occ_ratio"]
        summary["action_temp_ratio"] = summary["t_occ_ratio"]
        summary["action_vis_ratio"] = summary["v_occ_ratio"]
        summary["action_temporal_ratio"] = summary["t_occ_ratio"]
        summary["action_visual_ratio"] = summary["v_occ_ratio"]
        summary["action_joint_ratio"] = summary["tv_occ_ratio"]
        n_occ = max(int(hist.get("n_occ", 0)), 1)
        summary["risk_rejected_temporal_count"] = int(
            hist.get("risk_rejected_temporal", 0)
        )
        summary["risk_rejected_visual_count"] = int(
            hist.get("risk_rejected_visual", 0)
        )
        summary["risk_rejected_joint_count"] = int(hist.get("risk_rejected_joint", 0))
        risk_n = max(int(hist.get("risk_n", 0)), 1)
        summary["risk_pred_mean_T"] = float(hist.get("risk_pred_sum_t", 0.0)) / risk_n
        summary["risk_pred_mean_V"] = float(hist.get("risk_pred_sum_v", 0.0)) / risk_n
        summary["risk_pred_mean_TV"] = float(hist.get("risk_pred_sum_tv", 0.0)) / risk_n
        thr_n = max(int(hist.get("risk_thr_n", 0)), 1)
        summary["risk_threshold"] = (
            float(hist.get("risk_thr_sum", 0.0)) / thr_n
            if int(hist.get("risk_thr_n", 0)) > 0
            else float(getattr(self, "hier_risk_threshold", 0.15))
        )
        summary["risk_threshold_mode"] = str(
            getattr(self, "hier_risk_threshold_mode", "fixed")
        )
        summary["risk_quantile"] = float(getattr(self, "hier_risk_quantile", 0.5))
        summary["correction_coverage"] = 1.0 - summary["none_occ_ratio"]
        n_occ = max(int(hist.get("n_occ", 0)), 1)
        rej_t = int(hist.get("risk_rejected_temporal", 0))
        rej_v = int(hist.get("risk_rejected_visual", 0))
        rej_j = int(hist.get("risk_rejected_joint", 0))
        summary["risk_filter_ratio_T"] = rej_t / n_occ
        summary["risk_filter_ratio_V"] = rej_v / n_occ
        summary["risk_filter_ratio_TV"] = rej_j / n_occ
        summary["risk_constraint_pass_ratio"] = 1.0 - (
            (rej_t + rej_v + rej_j) / (3.0 * n_occ)
        )
        summary["none_risk_fallback_ratio"] = (
            int(hist.get("risk_all_blocked", 0)) / n_occ
        )
        summary["gain_pred_mean_T"] = float(hist.get("gain_pred_sum_t", 0.0)) / n_occ
        summary["gain_pred_mean_V"] = float(hist.get("gain_pred_sum_v", 0.0)) / n_occ
        summary["gain_pred_mean_TV"] = float(hist.get("gain_pred_sum_tv", 0.0)) / n_occ
        summary["gain_pred_selected_mean"] = (
            float(hist.get("gain_pred_selected_sum", 0.0)) / n_occ
        )
        summary["applied_l2_mean"] = float(hist.get("applied_l2_sum", 0.0)) / n_occ
        summary["decision_policy"] = str(hist.get("decision_policy") or "")
        return summary

    def _empty_risk(self, query: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        zeros = query.new_zeros(query.shape[0], query.shape[1], 1)
        valid = torch.zeros(
            query.shape[0], query.shape[1], dtype=torch.bool, device=query.device
        )
        return zeros, valid

    def _fusion_propagate(self, new_queries: torch.Tensor) -> torch.Tensor:
        return self.query_updater(new_queries) + self.q.weight[None, :, :]

    def _run_blocks(
        self,
        x_frame: torch.Tensor,
        blocks: nn.ModuleList,
        start: int,
        end: int,
        H: int,
        W: int,
        pe: Optional[torch.Tensor],
        aux_start: Optional[int],
    ):
        """Run decoder blocks ``[start, end)``. Aux predictions are pre-block."""
        masks, classes = [], []
        for j in range(start, end):
            if self.training and aux_start is not None and j >= aux_start:
                mask_logits, class_logits, _ = self._predict(x_frame, H, W)
                masks.append(mask_logits)
                classes.append(class_logits)
            x_frame = self.block_forward(x_frame, blocks[j], None, pe)
        return x_frame, masks, classes

    def _commit_query_memory(self, x_frame: torch.Tensor) -> torch.Tensor:
        """Write Fusion output as the next frame's native Decoder entry."""
        new_queries = x_frame[:, : self.num_q, :]
        self.last_query_embed = self._fusion_propagate(new_queries)
        return x_frame

    def _proposed_occupancy(self, query: torch.Tensor) -> torch.Tensor:
        reflector = self.query_reflector
        if reflector.occupancy_gate:
            return reflector.occupancy_from_logits(self.class_head(query.detach())).detach()
        return torch.ones(
            query.shape[0], query.shape[1], 1, device=query.device, dtype=query.dtype
        )

    def _observe_predicted_query(
        self,
        q_pred: torch.Tensor,
        vis_tokens: torch.Tensor,
        q_trk: torch.Tensor,
    ):
        """Read current-frame vision with ``Q_t_pred``. Occupancy uses ``q_trk``.

        Occupancy is current-frame objectness after tracking, not suspicion.
        Direction ``u_t`` is ``LN(Y_t - Q_t_pred)``.
        """
        reflector = self.query_reflector
        y_t, attn_entropy = reflector.observe(q_pred, vis_tokens)
        occupancy = self._proposed_occupancy(q_trk)
        _s_gate, u_t = reflector.suspect(
            q_pred, y_t, occupancy=occupancy, attn_entropy=attn_entropy
        )
        risk = reflector.predict_risk(q_pred, u_t, occupancy, attn_entropy)
        return y_t, attn_entropy, occupancy, u_t, risk

    def _occupancy_skip_mask(self, occupancy: torch.Tensor, q_trk: torch.Tensor) -> torch.Tensor:
        occ = occupancy
        while occ.dim() > 2:
            occ = occ.squeeze(-1)
        occ = occ.reshape(q_trk.shape[0], q_trk.shape[1])
        return occ < float(self.hier_exclusive_occ_gate)

    def _record_reflect_train_stats(
        self,
        y_t: torch.Tensor,
        q_pred: torch.Tensor,
        delta_vis: torch.Tensor,
        action,
        q_trk: torch.Tensor,
        q_corrected: torch.Tensor,
        vis_warmup: bool,
        g_vis: Optional[torch.Tensor] = None,
    ) -> None:
        with torch.no_grad():
            obs = (y_t - q_pred).float().norm(dim=-1)
            dvis = delta_vis.float().norm(dim=-1)
            applied = (q_corrected - q_trk).float().norm(dim=-1)
            mode = action.mode
            vis_ratio = float((mode == MODE_VIS).float().mean()) if action.execute else 0.0
            dhist = action.delta_hist.float()
            stats = {
                "obs_delta_norm": float(obs.mean()),
                "delta_vis_norm": float(dvis.mean()),
                "delta_vis_rms": float(delta_vis.float().pow(2).mean().sqrt()),
                "delta_hist_rms": float(dhist.pow(2).mean().sqrt()),
                "visual_correction_norm": float(applied.mean()),
                "vis_warmup_active": 1.0 if vis_warmup else 0.0,
                "vis_execution_ratio": vis_ratio,
                "g_vis_mean": (
                    float(g_vis.float().mean()) if g_vis is not None else 1.0
                ),
                "override_policy": action.aux.get("override_policy", "pareto"),
                "execute": bool(action.execute),
                "mode_none_ratio": float((mode == MODE_NONE).float().mean()) if action.execute else 1.0,
                "mode_vis_ratio": vis_ratio,
                "mode_hist_ratio": float((mode == MODE_HIST).float().mean()) if action.execute else 0.0,
                "mode_both_ratio": float((mode == MODE_BOTH).float().mean()) if action.execute else 0.0,
            }
            out_proj = self.query_reflector.out_proj.weight
            stats["out_proj_weight_norm"] = float(out_proj.detach().float().norm())
            self.last_reflect_train_stats = stats
            if not self.training:
                return
            try:
                from detectron2.utils.events import get_event_storage

                storage = get_event_storage()
                for key in (
                    "obs_delta_norm",
                    "delta_vis_norm",
                    "delta_vis_rms",
                    "delta_hist_rms",
                    "visual_correction_norm",
                    "vis_warmup_active",
                    "vis_execution_ratio",
                    "g_vis_mean",
                    "mode_none_ratio",
                    "mode_hist_ratio",
                    "mode_both_ratio",
                    "out_proj_weight_norm",
                ):
                    storage.put_scalar(f"reflector/{key}", stats[key])
            except Exception:
                pass

    def _record_hier_train_stats(
        self,
        hier_out,
        q_trk,
        q_corrected,
        vis_warmup,
        pick=None,
        occupancy=None,
    ) -> None:
        with torch.no_grad():
            applied = (q_corrected - q_trk).float().norm(dim=-1)
            stats = dict(hier_out.stats)
            stats["visual_correction_norm"] = float(applied.mean())
            stats["vis_warmup_active"] = 1.0 if vis_warmup else 0.0
            joint = getattr(hier_out, "pred_joint_gain", None)
            if joint is not None:
                stats["mean_pred_gain_joint"] = float(joint.detach().float().mean())
            if pick is not None and occupancy is not None:
                skip = self._occupancy_skip_mask(occupancy, q_trk)
                occ = ~skip
                n_occ = int(occ.sum().item())
                den = max(n_occ, 1)
                stats["n_occ_slots"] = n_occ
                stats["action_none_ratio"] = float(((pick == ACTION_NONE) & occ).sum()) / den
                stats["action_temporal_ratio"] = float(
                    ((pick == ACTION_TEMPORAL) & occ).sum()
                ) / den
                stats["action_visual_ratio"] = float(
                    ((pick == ACTION_VISUAL) & occ).sum()
                ) / den
                stats["action_joint_ratio"] = float(
                    ((pick == ACTION_BOTH) & occ).sum()
                ) / den
            self.last_reflect_train_stats = stats
            self.last_hier_stats = stats
            if not self.training:
                return
            try:
                from detectron2.utils.events import get_event_storage

                storage = get_event_storage()
                for key, value in stats.items():
                    if isinstance(value, (int, float, bool)):
                        storage.put_scalar(f"hier/{key}", float(value))
            except Exception:
                pass

    def _run_adaptive_pareto_frame(
        self,
        query: torch.Tensor,
        vis: torch.Tensor,
        blocks: nn.ModuleList,
        H: int,
        W: int,
        pe: Optional[torch.Tensor],
        *,
        apply_correction: bool,
    ):
        """Predict, observe, suspect, propose evidence, decide, write once.

        Official decision is REVIS: Risk-Constrained Action Selection over
        {NONE, T, V, TV}. ``query`` is REVIS ``Q_t_entry``. ``Q_t_pred`` is a
        reference only. Track layers consume ``Q_t_entry``. The only Query
        write is ``apply_correction`` on ``q_trk``.
        """
        if str(self.query_strategy) != "revis":
            raise RuntimeError(
                "Official Decoder only runs QUERY_STRATEGY=revis, "
                f"got {self.query_strategy!r}"
            )
        reflector = self.query_reflector
        track_layers = self.suspect_track_layers
        q_entry = query
        v_prev = compute_entry_velocity(
            self._prev_entry_query, self._prev_entry_query2, q_entry
        )
        q_pred, has_pred = predict_query_reference(
            q_entry,
            has_history=bool(apply_correction),
            v_prev=v_prev,
            s_prev=self._pareto_s_prior,
            beta=self.query_trend_beta,
        )
        if q_pred is None:
            q_pred = q_entry
        delta_hist, hist_available = committed_history_delta(
            q_entry, self._prev_entry_query
        )
        self._prev_entry_query2 = self._prev_entry_query
        self._prev_entry_query = q_entry.detach()
        x_frame = torch.cat((q_entry, vis), dim=1)
        x_frame, _, _ = self._run_blocks(
            x_frame, blocks, 0, track_layers, H, W, pe, aux_start=None
        )
        q_trk = x_frame[:, : self.num_q, :]
        patch = x_frame[:, self.num_q :, :]
        y_t, attn_entropy, occupancy, u_t, risk = self._observe_predicted_query(
            q_pred, vis, q_trk
        )
        residual, s_obs = observation_evidence(y_t, q_pred)
        s_prior, prior_valid = compute_temporal_prior(self._pareto_s_prior, s_obs)
        s_t = update_suspect_state(
            s_prior,
            s_obs,
            prior_valid,
            rho=self.adaptive_pareto_suspect_rho,
        )
        scale = reflector.k_value * reflector.reflect_gamma
        g_vis = None
        evidence = build_reflect_evidence(
            q_pred=q_pred,
            y_t=y_t,
            u_t=u_t,
            s_obs=s_obs,
            s_t=s_t,
            occupancy=occupancy,
            risk=risk,
            scale=scale,
            amplitude_multiplier=reflector.amplitude_multiplier,
        )
        cand = torch.tensor(
            self.adaptive_pareto_candidates, device=q_trk.device, dtype=q_trk.dtype
        )
        history_ok = bool(apply_correction) and bool(has_pred)
        vis_warmup = False
        hier_pack = None
        exclusive_assign = None
        apply_at_eval = bool(self.training) or bool(self.hier_apply_at_test)
        if self.hierarchical_reflector is not None:
            hist_delta = delta_hist if delta_hist is not None else torch.zeros_like(q_trk)
            hier_out = self.hierarchical_reflector(
                q_trk=q_trk,
                s_t=s_t,
                s_obs=s_obs,
                vis_residual=y_t - q_pred,
                delta_vis=evidence.delta_vis,
                delta_hist=hist_delta,
                occupancy=occupancy,
                hist_available=bool(hist_available),
                execute=False,
            )
            pick = torch.zeros_like(hier_out.action)
            q_corrected = q_trk
            pred_gain = hier_out.pred_gain.permute(2, 0, 1).contiguous()
            lambda_sel = torch.zeros_like(hier_out.strength)
            if bool(history_ok) and apply_at_eval:
                pick, rejected = assign_risk_constrained_gain_action(
                    hier_out.pred_gain,
                    occupancy,
                    hier_out.pred_joint_gain,
                    hier_out.pred_action_risk,
                    occ_gate=float(self.hier_exclusive_occ_gate),
                    risk_threshold=float(self.hier_risk_threshold),
                )
                q_corrected = apply_tv_both_correction(
                    q_trk,
                    hier_out.delta_stack,
                    pick,
                    1.0,
                )
                lambda_sel = torch.where(
                    pick > 0,
                    hier_out.strength.new_full(hier_out.strength.shape, 1.0),
                    hier_out.strength.new_zeros(hier_out.strength.shape),
                )
                hist = getattr(self, '_infer_action_hist', None)
                if hist is not None:
                    skip = self._occupancy_skip_mask(occupancy, q_trk)
                    keep = ~skip
                    hist['decision_policy'] = 'revis'
                    hist['risk_rejected_temporal'] = int(hist.get('risk_rejected_temporal', 0)) + int((rejected[..., 0] & keep).sum().item())
                    hist['risk_rejected_visual'] = int(hist.get('risk_rejected_visual', 0)) + int((rejected[..., 1] & keep).sum().item())
                    hist['risk_rejected_joint'] = int(hist.get('risk_rejected_joint', 0)) + int((rejected[..., 2] & keep).sum().item())
                    all_blocked = keep & rejected.all(dim=-1)
                    hist['risk_all_blocked'] = int(hist.get('risk_all_blocked', 0)) + int(all_blocked.sum().item())
                    risk_p = hier_out.pred_action_risk
                    hist['risk_pred_sum_t'] = float(hist.get('risk_pred_sum_t', 0.0)) + float(risk_p[..., 0][keep].sum().item())
                    hist['risk_pred_sum_v'] = float(hist.get('risk_pred_sum_v', 0.0)) + float(risk_p[..., 1][keep].sum().item())
                    hist['risk_pred_sum_tv'] = float(hist.get('risk_pred_sum_tv', 0.0)) + float(risk_p[..., 2][keep].sum().item())
                    g_tv = hier_out.pred_gain
                    g_j = hier_out.pred_joint_gain
                    while g_j.dim() > 2:
                        g_j = g_j.squeeze(-1)
                    hist['gain_pred_sum_t'] = float(hist.get('gain_pred_sum_t', 0.0)) + float(g_tv[..., 0][keep].sum().item())
                    hist['gain_pred_sum_v'] = float(hist.get('gain_pred_sum_v', 0.0)) + float(g_tv[..., 1][keep].sum().item())
                    hist['gain_pred_sum_tv'] = float(hist.get('gain_pred_sum_tv', 0.0)) + float(g_j.reshape_as(g_tv[..., 0])[keep].sum().item())
                    selected = g_tv[..., 0].new_zeros(g_tv[..., 0].shape)
                    selected = torch.where(pick == ACTION_TEMPORAL, g_tv[..., 0], selected)
                    selected = torch.where(pick == ACTION_VISUAL, g_tv[..., 1], selected)
                    selected = torch.where(pick == ACTION_BOTH, g_j.reshape_as(g_tv[..., 0]), selected)
                    hist['gain_pred_selected_sum'] = float(hist.get('gain_pred_selected_sum', 0.0)) + float(selected[keep].sum().item())
                    applied = (q_corrected - q_trk).float().norm(dim=-1)
                    hist['applied_l2_sum'] = float(hist.get('applied_l2_sum', 0.0)) + float(applied[keep].sum().item())
                    hist['risk_n'] = int(hist.get('risk_n', 0)) + int(keep.sum().item())
                    n_keep = int(keep.sum().item())
                    hist['risk_thr_sum'] = float(hist.get('risk_thr_sum', 0.0)) + float(self.hier_risk_threshold) * n_keep
                    hist['risk_thr_n'] = int(hist.get('risk_thr_n', 0)) + n_keep
            hist = getattr(self, '_infer_action_hist', None)
            if hist is not None and bool(history_ok):
                occ = occupancy
                while occ.dim() > pick.dim():
                    occ = occ.squeeze(-1)
                occ = occ.reshape(pick.shape)
                keep = occ >= 0.5
                for name, aid in (
                    ("NONE", ACTION_NONE),
                    ("T", ACTION_T),
                    ("V", ACTION_V),
                    ("TV", ACTION_TV),
                ):
                    hist[name] = int(hist.get(name, 0)) + int(((pick == aid) & keep).sum().item())
                hist['n_occ'] = int(hist.get('n_occ', 0)) + int(keep.sum().item())
                hist['n_all'] = int(hist.get('n_all', 0)) + int(pick.numel())
            alpha_sel = q_trk.new_zeros(q_trk.shape[0], q_trk.shape[1])
            valid = (
                torch.ones(q_trk.shape[0], q_trk.shape[1], dtype=torch.bool, device=q_trk.device)
                if history_ok
                else torch.zeros(q_trk.shape[0], q_trk.shape[1], dtype=torch.bool, device=q_trk.device)
            )
            hier_pack = hier_out
            hier_out.stats['override_policy'] = 'revis'
            hier_out.stats['execute'] = bool(history_ok) and apply_at_eval
            self._record_hier_train_stats(
                hier_out, q_trk, q_corrected, vis_warmup, pick=pick, occupancy=occupancy
            )
        else:
            action = decide_correction_action(
                evidence,
                q_trk,
                cand,
                reflector.value_estimator,
                history_ok=history_ok and apply_at_eval,
                training=bool(self.training),
                explore_eps=(float(self.adaptive_pareto_explore_eps) if self.training else 0.0),
                reflector=reflector,
                delta_hist=delta_hist,
                hist_available=bool(hist_available),
                enable_hist=bool(self.adaptive_pareto_enable_hist),
                enable_vis=True,
                score_mode=str(self.adaptive_pareto_score_mode),
                utility_mu=float(self.adaptive_pareto_utility_mu),
                vis_warmup=False,
                action_warmup=False,
            )
            pick = action.pick
            pred_gain = action.pred_gain
            lambda_sel = action.lambda_sel
            alpha_sel = action.alpha_hist
            joint_lam = action.aux.get('joint_lambda')
            joint_alpha = action.aux.get('joint_alpha')
            if joint_lam is not None:
                self._value_joint_lambda = joint_lam.detach()
            if joint_alpha is not None:
                self._value_joint_alpha = joint_alpha.detach()
            if lambda_sel.dim() > 2:
                lambda_sel = lambda_sel.squeeze(-1)
            if alpha_sel.dim() > 2:
                alpha_sel = alpha_sel.squeeze(-1)
            if action.execute:
                q_corrected = apply_decided_correction(
                    reflector.apply_correction, q_trk, action
                )
                valid = torch.ones(q_trk.shape[0], q_trk.shape[1], dtype=torch.bool, device=q_trk.device)
            else:
                q_corrected = q_trk
                valid = torch.zeros(q_trk.shape[0], q_trk.shape[1], dtype=torch.bool, device=q_trk.device)
            self._record_reflect_train_stats(
                y_t, q_pred, evidence.delta_vis, action, q_trk, q_corrected, vis_warmup, g_vis=g_vis
            )
            hist = getattr(self, '_infer_action_hist', None)
            if hist is not None and bool(history_ok) and action.execute:
                mode = action.mode
                occ = occupancy
                while occ.dim() > mode.dim():
                    occ = occ.squeeze(-1)
                occ = occ.reshape(mode.shape)
                keep = occ > 0.5
                names = ('NONE', 'VIS', 'HIST', 'BOTH')
                for i, name in enumerate(names):
                    hist[name] = int(hist.get(name, 0)) + int(((mode == i) & keep).sum().item())
                hist['n_occ'] = int(hist.get('n_occ', 0)) + int(keep.sum().item())
                hist['n_all'] = int(hist.get('n_all', 0)) + int(mode.numel())
            pred_gain = pred_gain.permute(1, 2, 0).contiguous()

        q_main = (
            q_corrected.detach()
            if bool(self.hier_expert_seg_grad)
            else q_corrected
        )
        x_seg = torch.cat((q_main, patch), dim=1)
        x_seg, masks, classes = self._run_blocks(
            x_seg, blocks, track_layers, len(blocks), H, W, pe, aux_start=track_layers
        )
        x_ref = x_seg
        used_ref = False
        expert_xs = [None] * N_CANDIDATE
        expert_eval = q_trk.new_zeros(q_trk.shape[0], q_trk.shape[1], N_CANDIDATE, dtype=torch.bool)
        # L0 uses the same track Query and patch tokens; backbone is not re-encoded.
        if self.training and history_ok:
            with torch.no_grad():
                x_ref, _, _ = self._run_blocks(
                    torch.cat((q_trk, patch), dim=1),
                    blocks,
                    track_layers,
                    len(blocks),
                    H,
                    W,
                    pe,
                    aux_start=None,
                )
            used_ref = True
            independent = (
                hier_pack is not None and bool(self.hier_independent_seg_sup)
            )
            candidate = (
                hier_pack is not None
                and (not independent)
                and self.hier_candidate_eval
                and float(torch.rand((), device=q_trk.device))
                < float(self.hier_candidate_eval_prob)
            )
            if independent or candidate:
                max_k = max(1, min(int(self.hier_candidate_eval_max_experts), N_CANDIDATE))
                order = [i for i, on in enumerate(hier_pack.enabled) if on]
                if (not independent) and len(order) > max_k:
                    perm = torch.randperm(len(order), device=q_trk.device)[:max_k]
                    order = [order[int(i)] for i in perm.tolist()]
                if independent:
                    scale = q_trk.new_full((), float(self.hier_independent_strength))
                    ctx = (
                        torch.enable_grad()
                        if bool(self.hier_expert_seg_grad)
                        else torch.no_grad()
                    )
                else:
                    scale = hier_pack.strength.unsqueeze(-1)
                    ctx = torch.no_grad()
                with ctx:
                    for k in order:
                        q_k = q_trk + scale * hier_pack.delta_stack[k]
                        tok = torch.cat((q_k, patch), dim=1)

                        def _second_half(tokens, _k=k):
                            x_out, _, _ = self._run_blocks(
                                tokens,
                                blocks,
                                track_layers,
                                len(blocks),
                                H,
                                W,
                                pe,
                                aux_start=None,
                            )
                            return x_out

                        if independent and bool(self.hier_expert_seg_grad):
                            x_k = checkpoint(_second_half, tok, use_reentrant=False)
                        else:
                            x_k = _second_half(tok)
                        expert_xs[k] = x_k
                        expert_eval[:, :, k] = True
                    on_t, on_v = hier_pack.enabled[:2]
                    if independent and on_t and on_v and expert_xs[2] is None:
                        q_both = q_trk + scale * (
                            hier_pack.delta_stack[0] + hier_pack.delta_stack[1]
                        )
                        tok_both = torch.cat((q_both, patch), dim=1)
                        if bool(self.hier_expert_seg_grad):
                            expert_xs[2] = checkpoint(
                                _second_half, tok_both, use_reentrant=False
                            )
                        else:
                            expert_xs[2] = _second_half(tok_both)
                        expert_eval[:, :, 2] = True
        self._hier_frame = {
            "pack": hier_pack,
            "expert_xs": expert_xs,
            "expert_eval": expert_eval,
            "exclusive_assign": exclusive_assign
            if hier_pack is not None
            else None,
        }
        self._commit_query_memory(x_seg)
        self._pareto_s_prior = s_t.detach()
        if risk is None:
            stored, risk_valid = self._empty_risk(query)
        else:
            stored = risk
            risk_valid = torch.ones(
                query.shape[0], query.shape[1], dtype=torch.bool, device=query.device
            )
        return (
            x_seg,
            x_ref,
            used_ref,
            masks,
            classes,
            stored,
            risk_valid,
            pred_gain,
            valid,
            pick,
            lambda_sel,
            alpha_sel,
        )

    def _segmenter_adaptive_pareto(
        self,
        x: torch.Tensor,
        blocks: nn.ModuleList,
        H: int,
        W: int,
        pe: Optional[torch.Tensor],
        resume: bool = False,
    ) -> dict:
        mask_logits_per_frame, class_logits_per_frame = [], []
        mask_logits_per_frame_list, class_logits_per_frame_list = [], []

        bt = x.shape[0]
        bs = bt // self.num_frames if self.training else 1
        t = bt // bs
        self._reflect_states = []
        self._risk_frames = []
        self._risk_valid_frames = []
        self._value_frames = []
        self._value_valid_frames = []
        self._value_pick_frames = []
        self._value_lambda_frames = []
        self._value_alpha_frames = []
        self._value_joint_lambda = None
        self._value_joint_alpha = None
        self._ref_x_frames = []
        self._hier_gain_frames = []
        self._hier_joint_frames = []
        self._hier_action_risk_frames = []
        self._hier_risk_frames = []
        self._hier_logit_frames = []
        self._hier_action_frames = []
        self._hier_strength_frames = []
        self._hier_rel_frames = []
        self._hier_eval_frames = []
        self._hier_assign_frames = []
        self._hier_expert_x = [[] for _ in range(N_CANDIDATE)]
        self._hier_expert_mask_f = [[] for _ in range(N_CANDIDATE)]
        self._hier_expert_logit_f = [[] for _ in range(N_CANDIDATE)]
        any_ref = False
        any_hier = False
        any_expert = [False] * N_CANDIDATE
        ind_pred = bool(self.training and self.hier_independent_seg_sup)

        x = einops.rearrange(x, "(b t) n c -> b t n c", t=t)
        x_outputs = []

        for i in range(t):
            memory_ok = (
                self.last_query_embed is not None
                and torch.is_tensor(self.last_query_embed)
            )
            if i == 0 and (resume is False or not memory_ok):
                self._clear_memory()
                q_in = self.q.weight[None, :, :].expand(bs, -1, -1)
                apply_correction = False
            elif not memory_ok:
                self._clear_memory()
                q_in = self.q.weight[None, :, :].expand(bs, -1, -1)
                apply_correction = False
            else:
                q_in = self.last_query_embed
                apply_correction = True
            (
                x_frame,
                x_ref,
                used_ref,
                mask_logits_per_layer,
                class_logits_per_layer,
                risk,
                valid_risk,
                pred_gain,
                valid_val,
                pick,
                lambda_sel,
                alpha_sel,
            ) = self._run_adaptive_pareto_frame(
                q_in, x[:, i, :, :], blocks, H, W, pe,
                apply_correction=apply_correction,
            )
            x_outputs.append(x_frame)
            self._ref_x_frames.append(x_ref)
            any_ref = any_ref or used_ref
            self._value_frames.append(pred_gain)
            self._value_valid_frames.append(valid_val)
            self._value_pick_frames.append(pick)
            self._value_lambda_frames.append(lambda_sel)
            self._value_alpha_frames.append(alpha_sel)
            hier_frame = getattr(self, "_hier_frame", None)
            pack = None if not hier_frame else hier_frame.get("pack")
            if pack is not None:
                any_hier = True
                self._hier_gain_frames.append(pack.pred_gain)
                joint = pack.pred_joint_gain
                if joint is None:
                    joint = pack.pred_gain.new_zeros(pack.pred_gain.shape[:2])
                self._hier_joint_frames.append(joint)
                logit = pack.pred_action_risk_logit
                if logit is None:
                    logit = pack.pred_gain.new_zeros(
                        pack.pred_gain.shape[0], pack.pred_gain.shape[1], 3
                    )
                self._hier_action_risk_frames.append(logit)
                self._hier_risk_frames.append(pack.pred_risk)
                self._hier_logit_frames.append(pack.action_logits)
                self._hier_action_frames.append(pack.action)
                self._hier_strength_frames.append(pack.strength)
                self._hier_rel_frames.append(pack.delta_rel)
                self._hier_eval_frames.append(hier_frame["expert_eval"])
                assign = hier_frame.get("exclusive_assign")
                if assign is None:
                    assign = pack.action.new_zeros(pack.action.shape)
                self._hier_assign_frames.append(assign)
                for k, x_k in enumerate(hier_frame["expert_xs"]):
                    if ind_pred:
                        if x_k is None:
                            self._hier_expert_mask_f[k].append(None)
                            self._hier_expert_logit_f[k].append(None)
                        else:
                            k_norm = self.decoder_norm(x_k)
                            mask_k, cls_k, _ = self._predict(k_norm, H, W)
                            self._hier_expert_mask_f[k].append(mask_k)
                            self._hier_expert_logit_f[k].append(cls_k)
                            any_expert[k] = True
                    elif x_k is None:
                        self._hier_expert_x[k].append(x_frame)
                    else:
                        self._hier_expert_x[k].append(x_k)
                        any_expert[k] = True
            if (
                self.query_reflector is not None
                and self.query_reflector.risk_head is not None
            ):
                self._risk_frames.append(risk)
                self._risk_valid_frames.append(valid_risk)
            self._video_frame_index += 1

            if self.training:
                mask_logits_per_layer = torch.stack(mask_logits_per_layer, dim=0)
                class_logits_per_layer = torch.stack(class_logits_per_layer, dim=0)
                mask_logits_per_frame.append(mask_logits_per_layer)
                class_logits_per_frame.append(class_logits_per_layer)

        if self.training:
            mask_logits_per_frame = torch.stack(mask_logits_per_frame, dim=1)
            class_logits_per_frame = torch.stack(class_logits_per_frame, dim=1)
            for i in range(len(mask_logits_per_frame)):
                mask_logits_per_frame_list.append(
                    mask_logits_per_frame[i].permute(1, 2, 0, 3, 4)
                )
            for i in range(len(class_logits_per_frame)):
                class_logits_per_frame_list.append(
                    class_logits_per_frame[i].permute(1, 0, 2, 3)
                )

        x_outputs = torch.stack(x_outputs, dim=0)
        x_outputs = x_outputs.reshape(t * bs, x_outputs.shape[2], x_outputs.shape[3])
        normed = self.decoder_norm(x_outputs)
        mask_logits, class_logits, _ = self._predict(normed, H, W)
        self._reflect_states = []
        mask_logits = einops.rearrange(mask_logits, "(b t) q h w -> b q t h w", t=t)
        class_logits = einops.rearrange(class_logits, "(b t) q c -> b t q c", t=t)

        out = {
            "pred_logits": class_logits,
            "pred_masks": mask_logits,
            "aux_outputs": self._set_aux_loss(
                class_logits_per_frame_list if self.mask_classification else None,
                mask_logits_per_frame_list,
            ),
        }
        if self.training and bool(self.hier_expert_seg_grad):
            # Expert-only supervision: main path is memory/apply only, not L_seg.
            out["pred_logits"] = out["pred_logits"].detach()
            out["pred_masks"] = out["pred_masks"].detach()
            aux = out.get("aux_outputs") or []
            for item in aux:
                if item.get("pred_logits") is not None:
                    item["pred_logits"] = item["pred_logits"].detach()
                if item.get("pred_masks") is not None:
                    item["pred_masks"] = item["pred_masks"].detach()
        if self._value_frames:
            pred_v = torch.stack(self._value_frames, dim=1)
            valid_v = torch.stack(self._value_valid_frames, dim=1)
            lam_v = torch.stack(self._value_lambda_frames, dim=1)
            alpha_v = torch.stack(self._value_alpha_frames, dim=1)
            grid_v = torch.tensor(
                self.adaptive_pareto_candidates,
                device=pred_v.device,
                dtype=pred_v.dtype,
            )
            cand_v = self._value_joint_lambda
            alpha_cand_v = self._value_joint_alpha
            if cand_v is None or int(cand_v.numel()) != int(pred_v.shape[-1]):
                cand_v = grid_v
            else:
                cand_v = cand_v.to(device=pred_v.device, dtype=pred_v.dtype)
            if alpha_cand_v is None or int(alpha_cand_v.numel()) != int(pred_v.shape[-1]):
                alpha_cand_v = pred_v.new_zeros(pred_v.shape[-1])
            else:
                alpha_cand_v = alpha_cand_v.to(device=pred_v.device, dtype=pred_v.dtype)
            if self.training and not any_hier:
                out["pred_value"] = pred_v
                out["pred_value_valid"] = valid_v
                out["pred_value_pick"] = torch.stack(self._value_pick_frames, dim=1)
                out["pred_value_lambda"] = lam_v
                out["pred_value_alpha"] = alpha_v
                out["pred_value_candidates"] = cand_v
                out["pred_value_alpha_candidates"] = alpha_cand_v
                if any_ref:
                    x_ref = torch.stack(self._ref_x_frames, dim=0)
                    x_ref = x_ref.reshape(t * bs, x_ref.shape[2], x_ref.shape[3])
                    ref_norm = self.decoder_norm(x_ref)
                    mask_ref, cls_ref, _ = self._predict(ref_norm, H, W)
                    out["pred_masks_ref"] = einops.rearrange(
                        mask_ref, "(b t) q h w -> b q t h w", t=t
                    )
                    out["pred_logits_ref"] = einops.rearrange(
                        cls_ref, "(b t) q c -> b t q c", t=t
                    )
            elif self.training and any_hier:
                out["pred_hier_gain"] = torch.stack(self._hier_gain_frames, dim=1)
                out["hier_risk_threshold"] = float(self.hier_risk_threshold)
                if self._hier_joint_frames:
                    out["pred_hier_joint_gain"] = torch.stack(
                        self._hier_joint_frames, dim=1
                    )
                if self._hier_action_risk_frames:
                    out["pred_hier_action_risk_logit"] = torch.stack(
                        self._hier_action_risk_frames, dim=1
                    )
                out["pred_hier_risk"] = torch.stack(self._hier_risk_frames, dim=1)
                out["pred_hier_logits"] = torch.stack(self._hier_logit_frames, dim=1)
                out["pred_hier_action"] = torch.stack(self._hier_action_frames, dim=1)
                out["pred_hier_strength"] = torch.stack(self._hier_strength_frames, dim=1)
                out["pred_hier_delta_rel"] = torch.stack(self._hier_rel_frames, dim=1)
                out["pred_hier_eval"] = torch.stack(self._hier_eval_frames, dim=1)
                if self._hier_assign_frames:
                    out["pred_hier_assign"] = torch.stack(
                        self._hier_assign_frames, dim=1
                    )
                out["hier_enabled"] = torch.tensor(
                    list(self.hierarchical_reflector.enabled_mask),
                    device=pred_v.device,
                    dtype=torch.bool,
                )
                if any_ref:
                    x_ref = torch.stack(self._ref_x_frames, dim=0)
                    x_ref = x_ref.reshape(t * bs, x_ref.shape[2], x_ref.shape[3])
                    ref_norm = self.decoder_norm(x_ref)
                    mask_ref, cls_ref, _ = self._predict(ref_norm, H, W)
                    out["pred_masks_ref"] = einops.rearrange(
                        mask_ref, "(b t) q h w -> b q t h w", t=t
                    )
                    out["pred_logits_ref"] = einops.rearrange(
                        cls_ref, "(b t) q c -> b t q c", t=t
                    )
                expert_masks = []
                expert_logits = []
                for k in range(N_CANDIDATE):
                    if not any_expert[k]:
                        expert_masks.append(None)
                        expert_logits.append(None)
                        continue
                    if self._hier_expert_mask_f[k]:
                        ref_m = next(
                            (x for x in self._hier_expert_mask_f[k] if x is not None),
                            None,
                        )
                        ref_c = next(
                            (x for x in self._hier_expert_logit_f[k] if x is not None),
                            None,
                        )
                        if ref_m is None:
                            expert_masks.append(None)
                            expert_logits.append(None)
                            continue
                        masks_t = [
                            (ref_m.detach() * 0) if item is None else item
                            for item in self._hier_expert_mask_f[k]
                        ]
                        logits_t = [
                            (ref_c.detach() * 0) if item is None else item
                            for item in self._hier_expert_logit_f[k]
                        ]
                        mask_k = torch.stack(masks_t, dim=0)
                        cls_k = torch.stack(logits_t, dim=0)
                        expert_masks.append(
                            einops.rearrange(mask_k, "t b q h w -> b q t h w")
                        )
                        expert_logits.append(
                            einops.rearrange(cls_k, "t b q c -> b t q c")
                        )
                    else:
                        x_k = torch.stack(self._hier_expert_x[k], dim=0)
                        x_k = x_k.reshape(t * bs, x_k.shape[2], x_k.shape[3])
                        k_norm = self.decoder_norm(x_k)
                        mask_k, cls_k, _ = self._predict(k_norm, H, W)
                        expert_masks.append(
                            einops.rearrange(mask_k, "(b t) q h w -> b q t h w", t=t)
                        )
                        expert_logits.append(
                            einops.rearrange(cls_k, "(b t) q c -> b t q c", t=t)
                        )
                if bool(self.hier_independent_seg_sup) and out.get("pred_masks_ref") is not None:
                    for k in range(N_CANDIDATE):
                        if expert_masks[k] is None:
                            continue
                        expert_masks[k] = expert_masks[k].clone()
                        expert_logits[k] = expert_logits[k].clone()
                        expert_masks[k][:, :, 0].copy_(out["pred_masks_ref"][:, :, 0])
                        expert_logits[k][:, 0].copy_(out["pred_logits_ref"][:, 0])
                out["pred_masks_experts"] = expert_masks
                out["pred_logits_experts"] = expert_logits
            else:
                if any_hier and self.last_hier_stats is not None:
                    pass
                else:
                    self.last_value_stats = summarize_infer_value_stats(
                        pred_v, valid_v, lam_v, alpha_v, grid_v
                    )
        reflector = self.query_reflector
        if (
            reflector is not None
            and reflector.risk_head is not None
            and self._risk_frames
        ):
            out["pred_risk"] = torch.stack(self._risk_frames, dim=1)
            out["pred_risk_valid"] = torch.stack(self._risk_valid_frames, dim=1)
        self._risk_frames = []
        self._risk_valid_frames = []
        self._value_frames = []
        self._value_valid_frames = []
        self._value_pick_frames = []
        self._value_lambda_frames = []
        self._value_alpha_frames = []
        self._ref_x_frames = []
        self._hier_gain_frames = []
        self._hier_joint_frames = []
        self._hier_action_risk_frames = []
        self._hier_risk_frames = []
        self._hier_logit_frames = []
        self._hier_action_frames = []
        self._hier_strength_frames = []
        self._hier_rel_frames = []
        self._hier_eval_frames = []
        self._hier_assign_frames = []
        self._hier_expert_x = [[] for _ in range(N_CANDIDATE)]
        self._hier_expert_mask_f = [[] for _ in range(N_CANDIDATE)]
        self._hier_expert_logit_f = [[] for _ in range(N_CANDIDATE)]
        return out

    def segmenter(self, x: torch.Tensor, blocks: nn.ModuleList, H: int, W: int, pe: Optional[torch.Tensor], resume: bool = False) -> dict:
        return self._segmenter_adaptive_pareto(x, blocks, H, W, pe, resume=resume)

    def _lateral_projections_forward(self, lateral_features: List[torch.Tensor]) -> List[torch.Tensor]:
        for i, lateral_feature in enumerate(lateral_features):
            if self.residual_projection:
                lateral_feature = lateral_feature + self.lateral_projections[i](lateral_feature)
            else:
                lateral_feature = self.lateral_projections[i](lateral_feature)
            lateral_features[i] = lateral_feature * self.scalers[i]

        return lateral_features

    def forward(
        self,
        outputs: List[torch.Tensor],
        pe: Optional[torch.Tensor],
        H: int,
        W: int,
        resume: bool = False,
    ) -> dict:
        """Forward pass for video decoder.
        
        Args:
            outputs: List of lateral features from backbone
            pe: Positional encoding
            H: Height of feature map
            W: Width of feature map
            resume: If True, resume from previous state
        
        Returns:
            Dictionary with predictions
        """
        lateral_features = self._lateral_projections_forward(outputs)

        # Sum all lateral features
        x = torch.stack(lateral_features, dim=0).sum(dim=0)

        if self.decoder_pe == 'sin':
            size = torch.Size((x.shape[0], self.embed_dim, self.grid_size[0], self.grid_size[1]))
            pe = self.pe(size, x.device, x.dtype).flatten(2).transpose(1, 2)
        elif self.decoder_pe == 'learnable':
            pe = self.pe
        
        return self.segmenter(x, self.blocks, H, W, pe, resume=resume)
        
        