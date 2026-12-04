"""Temporal prediction, suspicion evidence, and optional legacy residual catalog.

Paper REVIS uses this module for ``Q_pred``, ``s_obs``, and ``S_t`` only.
Risk-Constrained Action Selection over {NONE, T, V, TV} lives in
``hierarchical_reflection.py``. The VIS/HIST catalog below is a compatibility
path when Hierarchical Reflection is off.
"""

from __future__ import annotations

import logging
from typing import NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("revis")

from .query_state_reflector import DEFAULT_DECISION_CANDIDATES, parse_decision_candidates

LAMBDA_CANDIDATES = DEFAULT_DECISION_CANDIDATES
VALUE_FEATURE_NAMES = (
    "s_t",
    "visual_update_rel",
    "query_rms",
    "delta_rel",
    "occupancy",
    "lambda",
    "hist_delta_rel",
    "alpha",
)
DEFAULT_SUSPECT_RHO = 0.5
DEFAULT_TREND_BETA = 0.2
DEFAULT_HIST_ETA = 0.1
DEFAULT_VIS_RELIABILITY_HIDDEN = 32
DEFAULT_VIS_RELIABILITY_INIT_BIAS = -2.0
VALUE_FEATURE_DIM = len(VALUE_FEATURE_NAMES)
# Schema 5: schema 4 plus ||δ_hist||/||Q|| and α so HIST/BOTH share the head.
# visual_update_rel / s_obs = ||Y_t - Q_pred|| / ||Q_pred||.
VALUE_FEATURE_SCHEMA_ID = 5


def parse_lambda_candidates(raw) -> Tuple[float, ...]:
    return parse_decision_candidates(raw)


def is_zero_lambda(candidates: torch.Tensor) -> torch.Tensor:
    """True where ``lambda`` is the no-correction action.

    Compare in float32: under AMP, ``1e-8`` underflows to 0 in fp16, so
    ``abs() < 1e-8`` would miss an exact ``0.0``.
    """
    return candidates.float().abs() < 1e-6


def is_unit_lambda(candidates: torch.Tensor) -> torch.Tensor:
    """True where ``lambda`` is the full-strength action ``1.0``."""
    return (candidates.float() - 1.0).abs() < 1e-6


def compute_temporal_prior(
    prev_suspect: Optional[torch.Tensor],
    like: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """History-only ``S_{t-1}``. Does not read the current frame.

    ``prev_suspect`` is the previous frame's updated suspicion ``S_t``, not the
    occupancy/entropy gate. Missing history yields zeros and ``valid=False``.
    """
    valid = torch.zeros(like.shape[0], like.shape[1], 1, device=like.device, dtype=torch.bool)
    if (
        prev_suspect is None
        or not torch.is_tensor(prev_suspect)
        or prev_suspect.shape != like.shape
        or prev_suspect.device != like.device
    ):
        return like.new_zeros(like.shape[0], like.shape[1], 1), valid
    valid.fill_(True)
    return prev_suspect.to(dtype=like.dtype), valid


def _detached_trend_increment(
    v_prev: Optional[torch.Tensor],
    s_prev: Optional[torch.Tensor],
    like: torch.Tensor,
    beta: float,
) -> Optional[torch.Tensor]:
    """``D_{t-1} = beta * (1 - S_{t-1}) * V_{t-1}``. Missing history → no increment.

    ``S_{t-1}`` must already have been committed. This term is detached so the
    trend cache does not accumulate a cross-frame graph.
    """
    if (
        v_prev is None
        or not torch.is_tensor(v_prev)
        or v_prev.shape != like.shape
        or v_prev.device != like.device
    ):
        return None
    if (
        s_prev is None
        or not torch.is_tensor(s_prev)
        or s_prev.shape[:2] != like.shape[:2]
        or s_prev.device != like.device
    ):
        return None
    s = s_prev.detach().to(dtype=like.dtype)
    if s.dim() == 2:
        s = s.unsqueeze(-1)
    if s.shape != (like.shape[0], like.shape[1], 1):
        return None
    v = v_prev.detach().to(dtype=like.dtype)
    return like.new_tensor(float(beta)) * (1.0 - s) * v


def compute_entry_velocity(
    q_entry_prev: Optional[torch.Tensor],
    q_entry_prev2: Optional[torch.Tensor],
    like: torch.Tensor,
) -> Optional[torch.Tensor]:
    """``V_{t-1} = Q_{t-1}^{entry} - Q_{t-2}^{entry}``. Detached. Missing → None."""
    if (
        q_entry_prev is None
        or q_entry_prev2 is None
        or not torch.is_tensor(q_entry_prev)
        or not torch.is_tensor(q_entry_prev2)
        or q_entry_prev.shape != like.shape
        or q_entry_prev2.shape != like.shape
        or q_entry_prev.device != like.device
        or q_entry_prev2.device != like.device
    ):
        return None
    return (q_entry_prev.detach() - q_entry_prev2.detach()).to(dtype=like.dtype)


def predict_query_reference(
    q_entry: Optional[torch.Tensor],
    *,
    has_history: bool,
    v_prev: Optional[torch.Tensor] = None,
    s_prev: Optional[torch.Tensor] = None,
    beta: float = DEFAULT_TREND_BETA,
) -> Tuple[Optional[torch.Tensor], bool]:
    """Causal ``Q_t_pred`` from native entry Query and committed history.

    ``Q_t_entry`` is REVIS Fusion output
    ``last_query_embed = query_updater(Q_{t-1}_seg) + q.weight`` (frame 0 uses
    ``q.weight``). Slots are index-stable, so the entry difference is aligned
    without matching.

    ``V_{t-1} = Q_{t-1}^{entry} - Q_{t-2}^{entry}``.
    ``Q_t_pred = Q_t_entry + beta * (1 - S_{t-1}) * V_{t-1}``.
    Missing ``V`` / ``S_{t-1}`` leaves ``Q_t_pred = Q_t_entry``.
    Does not read current-frame vision, ``Q_t_seg``, or ``S_t``.
    ``has_history`` only reports whether later-frame correction may run.
    ``Q_t_pred`` is a reference only and must not replace Decoder entry.
    """
    if q_entry is None or not torch.is_tensor(q_entry):
        return None, False
    increment = _detached_trend_increment(v_prev, s_prev, q_entry, beta)
    if increment is None:
        q_pred = q_entry
    else:
        q_pred = q_entry + increment
    return q_pred, bool(has_history)


def compute_query_discrepancy(
    left: torch.Tensor,
    right: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Per-slot ``||left - right|| / ||right||``."""
    if left.shape != right.shape:
        raise ValueError(
            "discrepancy operands must share shape, "
            f"got {tuple(left.shape)} vs {tuple(right.shape)}"
        )
    denom = right.float().norm(dim=-1, keepdim=True).clamp_min(eps)
    return ((left.float() - right.float()).norm(dim=-1, keepdim=True) / denom).to(
        dtype=left.dtype
    )


def observation_evidence(
    y_t: torch.Tensor,
    q_pred: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``s_obs = ||Y_t - Q_pred|| / ||Q_pred||`` in the entry space, ``[0, 1]``.

    ``Y_t`` is the observer readout on ``Q_pred``. Do not pass ``q_trk``.
    """
    if y_t.shape != q_pred.shape:
        raise ValueError(
            "Y_t and Q_t_pred must share shape, "
            f"got {tuple(y_t.shape)} vs {tuple(q_pred.shape)}"
        )
    residual = y_t - q_pred
    s_obs = compute_query_discrepancy(y_t, q_pred, eps=eps).clamp(0.0, 1.0)
    return residual, s_obs


def update_suspect_state(
    s_prior: torch.Tensor,
    s_obs: torch.Tensor,
    prior_valid: torch.Tensor,
    rho: float = DEFAULT_SUSPECT_RHO,
) -> torch.Tensor:
    """Inertia: ``S_t = rho * S_{t-1} + (1-rho) * S_t_obs`` when history exists.

    Both terms are in ``[0, 1]``. No occupancy/entropy multiply here: those
    stay occupancy features, not a second suspicion gate. Missing history
    uses ``S_t_obs`` only. ``rho`` is a constant, not a learned parameter.
    """
    if s_prior.shape != s_obs.shape:
        raise ValueError(
            "S_prior and S_t_obs must share shape, "
            f"got {tuple(s_prior.shape)} vs {tuple(s_obs.shape)}"
        )
    weight = min(max(float(rho), 0.0), 1.0)
    mixed = s_prior * weight + s_obs * (1.0 - weight)
    if prior_valid.dtype != torch.bool:
        prior_valid = prior_valid.bool()
    if prior_valid.shape != s_obs.shape:
        prior_valid = prior_valid.reshape_as(s_obs)
    return torch.where(prior_valid, mixed, s_obs)


def last_dim_layer_norm(x: torch.Tensor) -> torch.Tensor:
    """``LN`` on the last axis. Affine-free, matching ``suspect`` ``u_t``."""
    return F.layer_norm(x.float(), (x.shape[-1],)).to(dtype=x.dtype)


class VisualReliabilityGate(nn.Module):
    """Per-query ``g_vis ∈ (0, 1)`` from ``Concat(LN(Q_pred), LN(Y_t), LN(R_vis))``.

    Last-layer zeros plus a negative bias keep the initial gate conservative.
    """

    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int = DEFAULT_VIS_RELIABILITY_HIDDEN,
        init_bias: float = DEFAULT_VIS_RELIABILITY_INIT_BIAS,
    ):
        super().__init__()
        dim = int(embed_dim)
        hidden = max(int(hidden_dim), 8)
        self.net = nn.Sequential(
            nn.Linear(3 * dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, float(init_bias))

    def forward(
        self,
        q_pred: torch.Tensor,
        y_t: torch.Tensor,
        r_vis: torch.Tensor,
    ) -> torch.Tensor:
        if q_pred.shape != y_t.shape or q_pred.shape != r_vis.shape:
            raise ValueError(
                "reliability gate operands must share shape, "
                f"got Q={tuple(q_pred.shape)} Y={tuple(y_t.shape)} "
                f"R={tuple(r_vis.shape)}"
            )
        x_vis = torch.cat(
            (
                last_dim_layer_norm(q_pred),
                last_dim_layer_norm(y_t),
                last_dim_layer_norm(r_vis),
            ),
            dim=-1,
        )
        g_vis = torch.sigmoid(self.net(x_vis.float())).to(dtype=q_pred.dtype)
        if not torch.isfinite(g_vis).all():
            g_vis = torch.nan_to_num(g_vis, nan=0.0, posinf=0.0, neginf=0.0)
        return g_vis.clamp(0.0, 1.0)


def reliability_guided_vis_delta(
    g_vis: torch.Tensor,
    u_t: torch.Tensor,
    scale: torch.Tensor,
    amplitude_multiplier: float = 1.0,
) -> torch.Tensor:
    """``δ_vis = g_vis * k * γ * LN(R_vis)``. ``u_t`` is already ``LN(R_vis)``."""
    gate = g_vis
    if gate.dim() == 2:
        gate = gate.unsqueeze(-1)
    if gate.shape[:2] != u_t.shape[:2] or gate.shape[-1] != 1:
        raise ValueError(
            "g_vis must broadcast as [B, N, 1] onto u_t, "
            f"got {tuple(g_vis.shape)} vs {tuple(u_t.shape)}"
        )
    return gate.to(dtype=u_t.dtype) * correction_direction(
        u_t, scale, amplitude_multiplier=amplitude_multiplier
    )


def history_trend_ready(
    v_prev: Optional[torch.Tensor],
    s_prev: Optional[torch.Tensor],
    like: torch.Tensor,
) -> bool:
    """True when ``V_{t-1}`` and committed ``S_{t-1}`` can form ``Q_pred``."""
    return _detached_trend_increment(v_prev, s_prev, like, beta=1.0) is not None


def history_prediction_residual_delta(
    q_entry: torch.Tensor,
    q_pred: torch.Tensor,
    *,
    hist_ready: bool,
    eta: float = DEFAULT_HIST_ETA,
) -> Tuple[Optional[torch.Tensor], bool]:
    """``δ_hist = -η LN(Q_entry - Q_pred)``. Missing history → disabled.

    ``Q_pred`` is the causal reference in entry space. The residual is
    detached so HIST adds no extra graph through cached frames.
    """
    if not hist_ready:
        return None, False
    if (
        not torch.is_tensor(q_entry)
        or not torch.is_tensor(q_pred)
        or q_entry.shape != q_pred.shape
        or q_entry.device != q_pred.device
    ):
        return None, False
    e_hist = (q_entry - q_pred).detach().to(dtype=q_entry.dtype)
    if not torch.isfinite(e_hist).all():
        return None, False
    delta = e_hist.new_tensor(-float(eta)) * last_dim_layer_norm(e_hist)
    if not torch.isfinite(delta).all():
        return None, False
    return delta, True


def correction_direction(
    u_t: torch.Tensor,
    scale: torch.Tensor,
    amplitude_multiplier: float = 1.0,
) -> torch.Tensor:
    """``δ_vis = scale * u_t``. Gate / ``S_t`` / risk are not multiplied.

    ``u_t`` is already ``LN(Y_t - Q_pred)`` from observe/suspect. This function
    does not layer-norm again. Stage C ``reflect`` used the same visual
    direction; official Reflect only returns it as evidence.
    """
    delta = scale * u_t
    amp = float(amplitude_multiplier)
    if amp != 1.0:
        delta = delta * delta.new_tensor(amp)
        if not torch.isfinite(delta).all():
            raise RuntimeError(
                f"Non-finite residual after AMPLITUDE_MULTIPLIER={amp}"
            )
    return delta


class ReflectEvidence(NamedTuple):
    """Structured correction evidence. Does not include a written Query."""

    q_pred: torch.Tensor
    y_t: torch.Tensor
    u_t: torch.Tensor
    s_obs: torch.Tensor
    s_t: torch.Tensor
    occupancy: torch.Tensor
    risk: Optional[torch.Tensor]
    delta_vis: torch.Tensor
    inconsistent: torch.Tensor


MODE_NONE = 0
MODE_VIS = 1
MODE_HIST = 2
MODE_BOTH = 3
MODE_NAMES = ("NONE", "VIS", "HIST", "BOTH")
DECISION_SCORE_EFFICIENCY = "efficiency"
DECISION_SCORE_NET_UTILITY = "net_utility"
DECISION_SCORE_MODES = (DECISION_SCORE_EFFICIENCY, DECISION_SCORE_NET_UTILITY)
DEFAULT_PARETO_UTILITY_MU = 0.1


class CorrectionAction(NamedTuple):
    """One Pareto pick shared by value features, cost, and the write site."""

    lambda_sel: torch.Tensor
    delta: torch.Tensor
    update: torch.Tensor
    candidates: torch.Tensor
    pred_gain: torch.Tensor
    cost: torch.Tensor
    pick: torch.Tensor
    execute: bool
    aux: dict
    alpha_hist: torch.Tensor
    delta_hist: torch.Tensor
    mode: torch.Tensor


def build_reflect_evidence(
    *,
    q_pred: torch.Tensor,
    y_t: torch.Tensor,
    u_t: torch.Tensor,
    s_obs: torch.Tensor,
    s_t: torch.Tensor,
    occupancy: torch.Tensor,
    risk: Optional[torch.Tensor],
    scale: torch.Tensor,
    amplitude_multiplier: float = 1.0,
    delta_vis: Optional[torch.Tensor] = None,
) -> ReflectEvidence:
    """Pack visual mismatch evidence. Does not write Query tensors.

    ``δ_vis`` is ``correction_direction(u_t, ...)`` once unless a precomputed
    residual is passed. History trend ``V`` is not a correction direction.
    """
    if delta_vis is None:
        delta_vis = correction_direction(
            u_t, scale, amplitude_multiplier=amplitude_multiplier
        )
    elif delta_vis.shape != u_t.shape:
        raise ValueError(
            "precomputed delta_vis must match u_t, "
            f"got {tuple(delta_vis.shape)} vs {tuple(u_t.shape)}"
        )
    inconsistent = s_obs.reshape_as(s_t) > 0
    return ReflectEvidence(
        q_pred=q_pred,
        y_t=y_t,
        u_t=u_t,
        s_obs=s_obs,
        s_t=s_t,
        occupancy=occupancy,
        risk=risk,
        delta_vis=delta_vis,
        inconsistent=inconsistent,
    )


def committed_history_delta(
    q_commit_tm1: Optional[torch.Tensor],
    q_commit_tm2: Optional[torch.Tensor],
) -> Tuple[Optional[torch.Tensor], bool]:
    """``delta_hist = q_commit[t-1] - q_commit[t-2]``. Detached, causal.

    Both tensors must share slot layout, shape, device, and dtype. Missing,
    mismatched, or non-finite history disables HIST/BOTH.
    """
    if (
        q_commit_tm1 is None
        or q_commit_tm2 is None
        or not torch.is_tensor(q_commit_tm1)
        or not torch.is_tensor(q_commit_tm2)
        or q_commit_tm1.shape != q_commit_tm2.shape
        or q_commit_tm1.device != q_commit_tm2.device
        or q_commit_tm1.dtype != q_commit_tm2.dtype
    ):
        return None, False
    delta = (q_commit_tm1.detach() - q_commit_tm2.detach()).to(dtype=q_commit_tm1.dtype)
    if not torch.isfinite(delta).all():
        return None, False
    return delta, True


def generate_joint_catalog(
    lambdas: torch.Tensor,
    *,
    include_hist: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Joint ``(mode, λ_vis, α_hist)``. BOTH enumerates pairs; no separate add.

    ``NONE=(0,0)``. VIS uses nonzero λ, HIST nonzero α, BOTH nonzero pairs.
    """
    cand = lambdas.reshape(-1).to(dtype=torch.float32)
    nonzero = cand[cand.abs() >= 1e-6]
    lam_rows = [cand.new_tensor(0.0)]
    alpha_rows = [cand.new_tensor(0.0)]
    mode_rows = [cand.new_tensor(MODE_NONE)]
    for value in nonzero:
        lam_rows.append(value)
        alpha_rows.append(cand.new_tensor(0.0))
        mode_rows.append(cand.new_tensor(MODE_VIS))
    if include_hist:
        for value in nonzero:
            lam_rows.append(cand.new_tensor(0.0))
            alpha_rows.append(value)
            mode_rows.append(cand.new_tensor(MODE_HIST))
        for vis in nonzero:
            for hist in nonzero:
                lam_rows.append(vis)
                alpha_rows.append(hist)
                mode_rows.append(cand.new_tensor(MODE_BOTH))
    lam = torch.stack(lam_rows, dim=0)
    alpha = torch.stack(alpha_rows, dim=0)
    mode = torch.stack(mode_rows, dim=0).to(dtype=torch.long)
    strength = lam + alpha
    return lam, alpha, mode, strength


def current_train_iter(explicit: Optional[int] = None) -> int:
    """Detectron2 storage iter, or ``explicit``. Missing storage → 0."""
    if explicit is not None:
        return max(int(explicit), 0)
    try:
        from detectron2.utils.events import get_event_storage

        return max(int(get_event_storage().iter), 0)
    except Exception:
        return 0


def catalog_index_for_mode(
    mode_cat: torch.Tensor,
    lam_cat: torch.Tensor,
    alpha_cat: torch.Tensor,
    mode: int,
    lam: float,
    alpha: float,
) -> int:
    """Nearest catalog row of ``mode`` to requested ``(λ, α)``. Fallback NONE."""
    rows = (mode_cat.long() == int(mode)).nonzero(as_tuple=False).view(-1)
    if rows.numel() == 0:
        none = (mode_cat.long() == MODE_NONE).nonzero(as_tuple=False).view(-1)
        return int(none[0].item()) if none.numel() else 0
    if int(mode) == MODE_NONE:
        return int(rows[0].item())
    if int(mode) == MODE_VIS:
        dist = (lam_cat[rows].float() - float(lam)).abs()
        return int(rows[int(dist.argmin().item())].item())
    if int(mode) == MODE_HIST:
        dist = (alpha_cat[rows].float() - float(alpha)).abs()
        return int(rows[int(dist.argmin().item())].item())
    dist = (lam_cat[rows].float() - float(lam)).abs() + (
        alpha_cat[rows].float() - float(alpha)
    ).abs()
    return int(rows[int(dist.argmin().item())].item())


def apply_train_action_override(
    pick: torch.Tensor,
    mode_cat: torch.Tensor,
    lam_cat: torch.Tensor,
    alpha_cat: torch.Tensor,
    *,
    training: bool,
    vis_warmup: bool,
    action_warmup: bool,
    use_hist: bool,
    vis_lambda: float,
    action_lambda: float,
    action_alpha: float,
    action_probs: Tuple[float, ...],
) -> Tuple[torch.Tensor, str]:
    """Replace Pareto pick. Training-only. VIS warmup wins over action mix."""
    if not training:
        return pick, "pareto"
    none_idx = catalog_index_for_mode(mode_cat, lam_cat, alpha_cat, MODE_NONE, 0.0, 0.0)
    if vis_warmup:
        vis_idx = catalog_index_for_mode(
            mode_cat, lam_cat, alpha_cat, MODE_VIS, vis_lambda, 0.0
        )
        return pick.new_full(pick.shape, vis_idx), "vis_warmup"
    if not action_warmup:
        return pick, "pareto"
    vis_idx = catalog_index_for_mode(
        mode_cat, lam_cat, alpha_cat, MODE_VIS, action_lambda, 0.0
    )
    hist_idx = catalog_index_for_mode(
        mode_cat, lam_cat, alpha_cat, MODE_HIST, 0.0, action_alpha
    )
    both_idx = catalog_index_for_mode(
        mode_cat, lam_cat, alpha_cat, MODE_BOTH, action_lambda, action_alpha
    )
    table = pick.new_tensor([none_idx, vis_idx, hist_idx, both_idx])
    raw = list(action_probs) + [0.0, 0.0, 0.0, 0.0]
    probs = torch.tensor(raw[:4], device=pick.device, dtype=torch.float32).clamp_min(0.0)
    if not use_hist:
        probs[MODE_HIST] = 0.0
        probs[MODE_BOTH] = 0.0
    if float(probs.sum()) <= 0:
        return pick.new_full(pick.shape, none_idx), "action_warmup"
    probs = probs / probs.sum()
    modes = torch.multinomial(probs, pick.numel(), replacement=True).view_as(pick)
    return table[modes], "action_warmup"


def combined_correction_update(
    delta_vis: torch.Tensor,
    lambda_vis: torch.Tensor,
    delta_hist: Optional[torch.Tensor],
    alpha_hist: torch.Tensor,
) -> torch.Tensor:
    """``λ δ_vis + α δ_hist``. Missing history contributes 0."""
    lam = lambda_vis
    if lam.dim() == 2:
        lam = lam.unsqueeze(-1)
    alpha = alpha_hist
    if alpha.dim() == 2:
        alpha = alpha.unsqueeze(-1)
    update = lam.to(dtype=delta_vis.dtype) * delta_vis
    if delta_hist is not None:
        if delta_hist.shape != delta_vis.shape:
            raise ValueError(
                "delta_hist must match delta_vis, "
                f"got {tuple(delta_hist.shape)} vs {tuple(delta_vis.shape)}"
            )
        update = update + alpha.to(dtype=delta_vis.dtype) * delta_hist
    if not torch.isfinite(update).all():
        update = torch.nan_to_num(update, nan=0.0, posinf=0.0, neginf=0.0)
    return update


def combined_correction_cost(
    q_trk: torch.Tensor,
    update: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """``||update|| / ||q_trk||`` in ``[0, 1]``. Cancellation is in ``update``."""
    z_norm = q_trk.float().norm(dim=-1).clamp_min(eps)
    cost = update.float().norm(dim=-1) / z_norm
    return cost.clamp(0.0, 1.0)


def _visual_pick_from_lambda(
    lambda_sel: torch.Tensor,
    visual_cand: torch.Tensor,
) -> torch.Tensor:
    lam = lambda_sel.reshape(*lambda_sel.shape[:2], 1)
    diff = (lam.float() - visual_cand.float().view(1, 1, -1)).abs()
    return diff.argmin(dim=-1)


def _blank_correction_action(
    q_trk: torch.Tensor,
    delta_vis: torch.Tensor,
    cand: torch.Tensor,
    delta_hist: Optional[torch.Tensor],
    *,
    enable_hist: bool = True,
) -> CorrectionAction:
    batch, num_q, _ = q_trk.shape
    zeros = q_trk.new_zeros(batch, num_q, 1)
    lam_cat, alpha_cat, mode_cat, _ = generate_joint_catalog(
        cand, include_hist=bool(enable_hist)
    )
    n = int(lam_cat.numel())
    hist = delta_hist if delta_hist is not None else torch.zeros_like(delta_vis)
    pick = torch.zeros(batch, num_q, dtype=torch.long, device=q_trk.device)
    mode = torch.zeros(batch, num_q, dtype=torch.long, device=q_trk.device)
    return CorrectionAction(
        lambda_sel=zeros,
        delta=delta_vis,
        update=torch.zeros_like(delta_vis),
        candidates=cand,
        pred_gain=q_trk.new_zeros(n, batch, num_q),
        cost=q_trk.new_zeros(n, batch, num_q),
        pick=pick,
        execute=False,
        aux={
            "lambda": zeros,
            "pick": pick,
            "mode": mode,
            "alpha_hist": zeros,
            "hist_scored": False,
            "joint_lambda": lam_cat.to(device=q_trk.device, dtype=q_trk.dtype),
            "joint_alpha": alpha_cat.to(device=q_trk.device, dtype=q_trk.dtype),
            "joint_mode": mode_cat.to(device=q_trk.device),
        },
        alpha_hist=zeros,
        delta_hist=hist,
        mode=mode,
    )


def decide_correction_action(
    evidence: ReflectEvidence,
    q_trk: torch.Tensor,
    candidates: torch.Tensor,
    value_estimator,
    *,
    history_ok: bool,
    training: bool,
    explore_eps: float = 0.0,
    reflector=None,
    delta_hist: Optional[torch.Tensor] = None,
    hist_available: bool = False,
    enable_hist: bool = True,
    enable_vis: bool = True,
    score_mode: str = DECISION_SCORE_EFFICIENCY,
    utility_mu: float = DEFAULT_PARETO_UTILITY_MU,
    vis_warmup: bool = False,
    action_warmup: bool = False,
    vis_lambda: float = 1.0,
    action_lambda: float = 1.0,
    action_alpha: float = 1.0,
    action_probs: Tuple[float, ...] = (0.25, 0.25, 0.25, 0.25),
) -> CorrectionAction:
    """Two-level decision: mode in {NONE,VIS,HIST,BOTH}, then discrete strengths.

    The value head scores the full joint catalog, including HIST/BOTH when
    history is enabled. Combined cost is ``||λ δ_vis + α δ_hist|| / ||q_trk||``.
    Missing history → no execute; HIST/BOTH rows stay in the catalog with
    gain 0 and cost 1 so stacked ``pred_value`` keeps a fixed K.
    """
    delta = evidence.delta_vis
    batch, num_q, dim = q_trk.shape
    cand = candidates.to(device=q_trk.device, dtype=q_trk.dtype)
    zeros_lam = q_trk.new_zeros(batch, num_q, 1)
    include_hist = bool(enable_hist)
    use_hist = include_hist and bool(hist_available) and delta_hist is not None
    if use_hist and delta_hist.shape != delta.shape:
        use_hist = False
        delta_hist = None
    if not history_ok:
        action = _blank_correction_action(
            q_trk, delta, cand, delta_hist, enable_hist=include_hist
        )
        if reflector is not None:
            reflector.last_lambda = zeros_lam
        return action
    lam_cat, alpha_cat, mode_cat, strength = generate_joint_catalog(
        cand, include_hist=include_hist
    )
    lam_cat = lam_cat.to(device=q_trk.device, dtype=q_trk.dtype)
    alpha_cat = alpha_cat.to(device=q_trk.device, dtype=q_trk.dtype)
    mode_cat = mode_cat.to(device=q_trk.device)
    strength = strength.to(device=q_trk.device, dtype=torch.float32)
    n = int(lam_cat.numel())
    features = build_correction_features(
        evidence.s_t,
        evidence.s_obs,
        q_trk,
        delta,
        evidence.occupancy,
        lam_cat,
        delta_hist=delta_hist if use_hist else None,
        alphas=alpha_cat,
    )
    joint_gain = estimate_correction_value(value_estimator, features)
    if not torch.isfinite(joint_gain).all():
        joint_gain = torch.nan_to_num(joint_gain, nan=0.0, posinf=0.0, neginf=0.0)
    lam_b = lam_cat.view(n, 1, 1, 1)
    alpha_b = alpha_cat.view(n, 1, 1, 1)
    update_n = lam_b * delta.unsqueeze(0)
    if use_hist:
        update_n = update_n + alpha_b * delta_hist.unsqueeze(0)
    z_norm = q_trk.float().norm(dim=-1).clamp_min(1e-6)
    joint_cost = update_n.float().norm(dim=-1) / z_norm.unsqueeze(0)
    joint_cost = joint_cost.clamp(0.0, 1.0)
    hist_rows = (mode_cat == MODE_HIST) | (mode_cat == MODE_BOTH)
    if include_hist and (not use_hist) and bool(hist_rows.any()):
        joint_gain = joint_gain.clone()
        joint_cost = joint_cost.clone()
        joint_gain[hist_rows] = 0
        joint_cost[hist_rows] = 1.0
    vis_disable = (mode_cat == MODE_VIS) | (mode_cat == MODE_BOTH)
    if (not bool(enable_vis)) and bool(vis_disable.any()):
        joint_gain = joint_gain.clone()
        joint_cost = joint_cost.clone()
        joint_gain[vis_disable] = 0
        joint_cost[vis_disable] = 1.0
    if not torch.isfinite(joint_cost).all():
        joint_cost = torch.nan_to_num(joint_cost, nan=1.0, posinf=1.0, neginf=1.0)
        joint_gain = torch.where(
            torch.isfinite(joint_cost), joint_gain, joint_gain.new_zeros(())
        )
    _lambda_joint, aux_joint = select_pareto_action(
        joint_gain,
        joint_cost,
        strength,
        suspicion=evidence.s_t,
        occupancy=evidence.occupancy,
        training=bool(training),
        explore_eps=float(explore_eps),
        score_mode=score_mode,
        utility_mu=utility_mu,
    )
    joint_pick, override_policy = apply_train_action_override(
        aux_joint["pick"],
        mode_cat,
        lam_cat,
        alpha_cat,
        training=bool(training),
        vis_warmup=bool(vis_warmup),
        action_warmup=bool(action_warmup),
        use_hist=bool(use_hist),
        vis_lambda=float(vis_lambda),
        action_lambda=float(action_lambda),
        action_alpha=float(action_alpha),
        action_probs=tuple(action_probs),
    )
    aux_joint["pick"] = joint_pick
    aux_joint["override_policy"] = override_policy
    lambda_sel = lam_cat[joint_pick].unsqueeze(-1)
    alpha_sel = alpha_cat[joint_pick].unsqueeze(-1)
    mode_sel = mode_cat[joint_pick]
    vis_pick = _visual_pick_from_lambda(lambda_sel, cand)
    vis_rows = (mode_cat == MODE_NONE) | (mode_cat == MODE_VIS)
    vis_gain = joint_gain[vis_rows]
    vis_cost = joint_cost[vis_rows]
    update = combined_correction_update(
        delta, lambda_sel, delta_hist if use_hist else None, alpha_sel
    )
    aux = dict(aux_joint)
    aux.update(
        {
            "lambda": lambda_sel,
            "pick": joint_pick,
            "vis_pick": vis_pick,
            "joint_pick": joint_pick,
            "mode": mode_sel,
            "alpha_hist": alpha_sel,
            "hist_scored": bool(use_hist),
            "joint_gain": joint_gain,
            "joint_cost": joint_cost,
            "joint_lambda": lam_cat,
            "joint_alpha": alpha_cat,
            "joint_mode": mode_cat,
            "vis_gain": vis_gain,
        }
    )
    if reflector is not None:
        aux_joint["joint_mode"] = mode_cat
        aux_joint["joint_lambda"] = lam_cat
        aux_joint["joint_alpha"] = alpha_cat
        reflector.record_adaptive_pareto_stats(joint_gain, joint_cost, aux_joint)
        reflector.last_lambda = lambda_sel
    hist_out = delta_hist if delta_hist is not None else torch.zeros_like(delta)
    return CorrectionAction(
        lambda_sel=lambda_sel,
        delta=delta,
        update=update,
        candidates=cand,
        pred_gain=joint_gain,
        cost=joint_cost,
        pick=joint_pick,
        execute=True,
        aux=aux,
        alpha_hist=alpha_sel,
        delta_hist=hist_out,
        mode=mode_sel,
    )


def apply_decided_correction(apply_fn, q_trk: torch.Tensor, action: CorrectionAction):
    """Single write: ``q_trk + update``. VIS keeps ``apply(δ_vis, λ)`` for tests."""
    if not action.execute:
        return q_trk
    alpha = action.alpha_hist
    if alpha.dim() == 2:
        alpha = alpha.unsqueeze(-1)
    if bool((alpha.abs() > 1e-8).any()):
        ones = q_trk.new_ones(q_trk.shape[0], q_trk.shape[1], 1)
        return apply_fn(q_trk, action.update, lambda_sel=ones)
    return apply_fn(q_trk, action.delta, lambda_sel=action.lambda_sel)


def correction_cost(
    q_trk: torch.Tensor,
    delta: torch.Tensor,
    candidates: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Proxy ``||lambda * delta|| / ||Q_trk||`` in ``[0, 1]``. Not segmentation risk."""
    k = int(candidates.numel())
    lam = candidates.view(k, 1, 1, 1).to(device=delta.device, dtype=delta.dtype)
    z_norm = q_trk.float().norm(dim=-1, keepdim=True).clamp_min(eps)
    cost = (lam.float() * delta.unsqueeze(0).float()).norm(dim=-1, keepdim=True) / z_norm.unsqueeze(0)
    return cost.squeeze(-1).clamp(0.0, 1.0)


def build_correction_features(
    s_t: torch.Tensor,
    visual_update_rel: torch.Tensor,
    q_trk: torch.Tensor,
    delta: torch.Tensor,
    occupancy: torch.Tensor,
    candidates: torch.Tensor,
    eps: float = 1e-6,
    delta_hist: Optional[torch.Tensor] = None,
    alphas: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Low-dim features ``[K, B, Q, 8]``. Schema ``VALUE_FEATURE_SCHEMA_ID``."""
    batch, num_q, dim = q_trk.shape
    k = int(candidates.numel())
    q_rms = q_trk.float().pow(2).mean(dim=-1, keepdim=True).sqrt()
    q_norm = q_trk.float().norm(dim=-1, keepdim=True).clamp_min(eps)
    delta_rel = delta.float().norm(dim=-1, keepdim=True) / q_norm
    if delta_hist is None:
        hist_rel = q_trk.new_zeros(batch, num_q, 1)
    else:
        hist_rel = delta_hist.float().norm(dim=-1, keepdim=True) / q_norm
        hist_rel = hist_rel.to(dtype=q_trk.dtype)
    occ = occupancy.reshape(batch, num_q, 1).to(dtype=q_trk.dtype)
    state = torch.cat(
        (
            s_t.reshape(batch, num_q, 1).to(dtype=q_trk.dtype),
            visual_update_rel.reshape(batch, num_q, 1).to(dtype=q_trk.dtype),
            q_rms.to(dtype=q_trk.dtype),
            delta_rel.to(dtype=q_trk.dtype),
            occ,
        ),
        dim=-1,
    )
    lam = candidates.view(k, 1, 1, 1).to(device=q_trk.device, dtype=q_trk.dtype)
    if alphas is None:
        alpha = q_trk.new_zeros(k, 1, 1, 1)
    else:
        alpha = alphas.reshape(-1).to(device=q_trk.device, dtype=q_trk.dtype)
        if int(alpha.numel()) != k:
            raise ValueError(
                f"alphas must have {k} entries, got {tuple(alphas.shape)}"
            )
        alpha = alpha.view(k, 1, 1, 1)
    state_k = state.unsqueeze(0).expand(k, batch, num_q, state.shape[-1])
    lam_k = lam.expand(k, batch, num_q, 1)
    hist_k = hist_rel.unsqueeze(0).expand(k, batch, num_q, 1)
    alpha_k = alpha.expand(k, batch, num_q, 1)
    features = torch.cat((state_k, lam_k, hist_k, alpha_k), dim=-1)
    if not torch.isfinite(features).all():
        features = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    return features


class CorrectionValueEstimator(nn.Module):
    """Small MLP: expected segmentation gain of a candidate strength."""

    def __init__(self, hidden_dim: int = 32):
        super().__init__()
        hidden = max(int(hidden_dim), 8)
        self.net = nn.Sequential(
            nn.Linear(VALUE_FEATURE_DIM, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.register_buffer(
            "feature_id",
            torch.tensor(VALUE_FEATURE_SCHEMA_ID, dtype=torch.long),
            persistent=True,
        )
        self.load_report = {
            "action": "init",
            "code_schema": int(VALUE_FEATURE_SCHEMA_ID),
            "checkpoint_schema": None,
            "dropped_keys": [],
        }

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        fid_key = prefix + "feature_id"
        ckpt_id = None
        if fid_key in state_dict:
            raw = state_dict[fid_key]
            ckpt_id = int(raw.item() if torch.is_tensor(raw) else raw)
        has_net = any(
            key.startswith(prefix + "net.") for key in state_dict
        )
        dropped = []
        if has_net and ckpt_id != VALUE_FEATURE_SCHEMA_ID:
            dropped = [key for key in list(state_dict) if key.startswith(prefix)]
            for key in dropped:
                state_dict.pop(key)
            logger.warning(
                "CorrectionValueEstimator: refusing checkpoint schema %s "
                "(code schema %s). Dropped %s value-head tensors and kept "
                "constructor init. Remaining model tensors still load. "
                "This is not a successful value-head load.",
                ckpt_id,
                VALUE_FEATURE_SCHEMA_ID,
                len(dropped),
            )
            self.load_report = {
                "action": "refused_incompatible_schema",
                "code_schema": int(VALUE_FEATURE_SCHEMA_ID),
                "checkpoint_schema": ckpt_id,
                "dropped_keys": list(dropped),
            }
        elif has_net:
            self.load_report = {
                "action": "loaded",
                "code_schema": int(VALUE_FEATURE_SCHEMA_ID),
                "checkpoint_schema": ckpt_id,
                "dropped_keys": [],
            }
        else:
            self.load_report = {
                "action": "kept_constructor_init",
                "code_schema": int(VALUE_FEATURE_SCHEMA_ID),
                "checkpoint_schema": ckpt_id,
                "dropped_keys": [],
            }
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.shape[-1] != VALUE_FEATURE_DIM:
            raise ValueError(
                f"value features must end with dim {VALUE_FEATURE_DIM}, "
                f"got {tuple(features.shape)}"
            )
        return self.net(features.float()).squeeze(-1)


def estimate_correction_value(
    estimator: CorrectionValueEstimator,
    features: torch.Tensor,
) -> torch.Tensor:
    return estimator(features)


def action_mode_from_lambda_alpha(
    lambda_sel: torch.Tensor,
    alpha_sel: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Map executed ``(λ, α)`` to NONE/VIS/HIST/BOTH."""
    lam = lambda_sel.detach().float()
    alpha = alpha_sel.detach().float()
    while lam.dim() > alpha.dim():
        lam = lam.squeeze(-1)
    while alpha.dim() > lam.dim():
        alpha = alpha.squeeze(-1)
    vis = lam.abs() >= float(eps)
    hist = alpha.abs() >= float(eps)
    mode = torch.zeros_like(lam, dtype=torch.long)
    mode = torch.where(vis & ~hist, mode.new_full(mode.shape, MODE_VIS), mode)
    mode = torch.where(~vis & hist, mode.new_full(mode.shape, MODE_HIST), mode)
    mode = torch.where(vis & hist, mode.new_full(mode.shape, MODE_BOTH), mode)
    return mode


def log_value_estimator_status(model, weights_path: str = "", *, eval_only: bool = False) -> dict:
    """Log schema, input dim, last-layer norm. Loud if eval uses an untrained head."""
    decoder = getattr(getattr(model, "backbone", None), "decoder", None)
    est = getattr(getattr(decoder, "query_reflector", None), "value_estimator", None)
    report = {
        "weights": str(weights_path),
        "schema_id": int(VALUE_FEATURE_SCHEMA_ID),
        "feature_dim": int(VALUE_FEATURE_DIM),
        "feature_names": list(VALUE_FEATURE_NAMES),
        "present": est is not None,
    }
    if est is None:
        logger.warning("No CorrectionValueEstimator on the model. weights=%s", weights_path)
        return report
    last = est.net[-1]
    last_norm = float(last.weight.detach().float().norm())
    in_dim = int(est.net[0].weight.shape[1])
    live_id = int(est.feature_id.item()) if hasattr(est, "feature_id") else None
    load_rep = dict(getattr(est, "load_report", {}) or {})
    report.update(
        {
            "live_schema_id": live_id,
            "live_in_dim": in_dim,
            "last_layer_weight_norm": last_norm,
            "last_layer_bias": float(last.bias.detach().float().reshape(-1)[0]),
            "load_report": load_rep,
        }
    )
    logger.info(
        "Value estimator: weights=%s code_schema=%s live_schema=%s in_dim=%s "
        "last_weight_norm=%.6g load_action=%s checkpoint_schema=%s",
        weights_path,
        VALUE_FEATURE_SCHEMA_ID,
        live_id,
        in_dim,
        last_norm,
        load_rep.get("action"),
        load_rep.get("checkpoint_schema"),
    )
    refused = load_rep.get("action") == "refused_incompatible_schema"
    untrained = last_norm <= 1e-12
    if refused:
        logger.warning(
            "Value estimator schema mismatch: checkpoint schema %s vs code "
            "schema %s (in_dim %s vs %s). Schema-4 weights were NOT remapped. "
            "The live head is a fresh schema-5 init, not a trained schema-5 checkpoint.",
            load_rep.get("checkpoint_schema"),
            VALUE_FEATURE_SCHEMA_ID,
            load_rep.get("checkpoint_schema"),
            in_dim,
        )
    if eval_only and (refused or untrained):
        logger.error(
            "Eval is using an untrained or refused value head "
            "(last_weight_norm=%.6g, load_action=%s). Pareto net-utility will "
            "see predicted_gain=0. This is not a trained schema-5 checkpoint.",
            last_norm,
            load_rep.get("action"),
        )
    return report


def build_observed_value_targets(
    pred: torch.Tensor,
    pick: torch.Tensor,
    candidates: torch.Tensor,
    gain_obs: torch.Tensor,
    valid: torch.Tensor,
    alpha_candidates: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Supervise only actions that were actually applied.

    ``G(NONE) = 0``. If ``pick`` is a non-zero ``(λ, α)`` action,
    ``G(pick) = gain_obs``. Other candidates are masked out: they
    are not interpolated from ``gain_obs``. ``pred`` is ``[..., K]``;
    ``pick``, ``gain_obs``, and ``valid`` share the leading shape.
    ``alpha_candidates`` matches ``candidates`` (joint catalog α; 0 if omitted).
    """
    if pred.dim() < 1:
        raise ValueError(f"pred must include a candidate axis, got {tuple(pred.shape)}")
    k = int(pred.shape[-1])
    cand = candidates.to(device=pred.device, dtype=pred.dtype).reshape(-1)
    if cand.numel() != k:
        raise ValueError(
            f"candidates must have {k} entries, got {tuple(cand.shape)}"
        )
    if alpha_candidates is None:
        alpha_cand = cand.new_zeros(cand.shape)
    else:
        alpha_cand = alpha_candidates.to(device=pred.device, dtype=pred.dtype).reshape(-1)
        if alpha_cand.numel() != k:
            raise ValueError(
                f"alpha_candidates must have {k} entries, got {tuple(alpha_cand.shape)}"
            )
    is_none = is_zero_lambda(cand) & is_zero_lambda(alpha_cand)
    if not bool(is_none.any()):
        raise ValueError("candidates must include NONE (lambda=0, alpha=0).")
    zero_idx = int(is_none.nonzero(as_tuple=False)[0].item())
    pick_c = pick.to(device=pred.device, dtype=torch.long).clamp(0, k - 1)
    if pick_c.shape != pred.shape[:-1]:
        raise ValueError(
            f"pick must match pred without K, got {tuple(pick_c.shape)} vs {tuple(pred.shape)}"
        )
    gain = gain_obs.to(device=pred.device, dtype=pred.dtype)
    if gain.shape != pick_c.shape:
        raise ValueError(
            f"gain_obs must match pick, got {tuple(gain.shape)} vs {tuple(pick_c.shape)}"
        )
    use = valid.to(device=pred.device)
    if use.dtype != torch.bool:
        use = use.bool()
    if use.shape != pick_c.shape:
        raise ValueError(
            f"valid must match pick, got {tuple(use.shape)} vs {tuple(pick_c.shape)}"
        )
    lam_pick = cand[pick_c]
    alpha_pick = alpha_cand[pick_c]
    nonzero = (lam_pick.abs() >= 1e-6) | (alpha_pick.abs() >= 1e-6)
    target = pred.new_zeros(pred.shape)
    observed = torch.zeros(pred.shape, dtype=torch.bool, device=pred.device)
    observed[..., zero_idx] = True
    target = target.scatter(-1, pick_c.unsqueeze(-1), gain.unsqueeze(-1))
    target[..., zero_idx] = 0
    observed = observed | (
        nonzero.unsqueeze(-1) & torch.nn.functional.one_hot(pick_c, k).bool()
    )
    mask = use.unsqueeze(-1) & observed
    return target, mask


def _as_slot_values(values: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    x = values.to(device=like.device)
    while x.dim() > like.dim():
        x = x.squeeze(-1)
    if x.shape != like.shape:
        x = x.reshape_as(like)
    return x.float()


def count_nonzero_action_groups(
    lambda_sel: torch.Tensor,
    alpha_sel: torch.Tensor,
    slot_use: torch.Tensor,
    catalog: torch.Tensor,
    eps: float = 1e-6,
) -> dict:
    """Count observed slots that picked nonzero λ / α, and bin by catalog."""
    use = slot_use.reshape(-1).bool()
    lam = _as_slot_values(lambda_sel, slot_use).reshape(-1)[use]
    alpha = _as_slot_values(alpha_sel, slot_use).reshape(-1)[use]
    keys = [f"{float(c):g}" for c in catalog.detach().float().reshape(-1).tolist()]
    lam_group = {k: 0 for k in keys}
    alpha_group = {k: 0 for k in keys}
    for c, key in zip(catalog.detach().float().reshape(-1).tolist(), keys):
        lam_group[key] = int(((lam - float(c)).abs() < eps).sum().item())
        alpha_group[key] = int(((alpha - float(c)).abs() < eps).sum().item())
    return {
        "n_nonzero_lambda": int((lam.abs() >= eps).sum().item()),
        "n_nonzero_alpha": int((alpha.abs() >= eps).sum().item()),
        "lambda_group": lam_group,
        "alpha_group": alpha_group,
        "lambda_candidates": keys,
        "alpha_candidates": keys,
    }


def summarize_infer_value_stats(
    pred: torch.Tensor,
    valid: torch.Tensor,
    lambda_sel: torch.Tensor,
    alpha_sel: torch.Tensor,
    candidates: torch.Tensor,
) -> dict:
    """Same keys as training ``value stats``, without GT targets."""
    use = valid.reshape(*pred.shape[:-1]).bool() if valid.dim() + 1 == pred.dim() else valid.bool()
    if use.shape != pred.shape[:-1]:
        use = use.reshape(pred.shape[:-1])
    pred_f = pred[use].detach().float().reshape(-1)
    n = int(use.sum().item())
    if pred_f.numel() == 0:
        pred_mean = 0.0
        pred_std = 0.0
    else:
        pred_mean = float(pred_f.mean().item())
        pred_std = float(pred_f.std(unbiased=False).item()) if pred_f.numel() > 1 else 0.0
    action_stats = count_nonzero_action_groups(lambda_sel, alpha_sel, use, candidates)
    return {
        "n": n,
        "n_nonzero_lambda": action_stats["n_nonzero_lambda"],
        "n_nonzero_alpha": action_stats["n_nonzero_alpha"],
        "lambda_group": action_stats["lambda_group"],
        "alpha_group": action_stats["alpha_group"],
        "lambda_candidates": action_stats["lambda_candidates"],
        "alpha_candidates": action_stats["alpha_candidates"],
        "target_mean": 0.0,
        "target_std": 0.0,
        "target_min": 0.0,
        "target_max": 0.0,
        "neg_target_ratio": 0.0,
        "pred_mean": pred_mean,
        "pred_std": pred_std,
        "corr": 0.0,
        "has_target": False,
    }


def pareto_nondominated_gain_cost(gain: torch.Tensor, cost: torch.Tensor) -> torch.Tensor:
    """Maximize gain, minimize cost. ``gain``/``cost`` are ``[K, B, Q]``."""
    if gain.shape != cost.shape or gain.dim() != 3:
        raise ValueError(
            "gain and cost must be [K, B, Q], "
            f"got gain={tuple(gain.shape)} cost={tuple(cost.shape)}"
        )
    objectives = torch.stack((gain, -cost), dim=-1)
    left = objectives.unsqueeze(1)
    right = objectives.unsqueeze(0)
    ge = (left >= right - 1e-8).all(dim=-1)
    gt = (left > right + 1e-8).any(dim=-1)
    dominates = ge & gt
    k = gain.shape[0]
    eye = torch.eye(k, device=gain.device, dtype=torch.bool).view(k, k, 1, 1)
    return ~(dominates & ~eye).any(dim=0)


def _slot_suspicion(
    suspicion: Optional[torch.Tensor],
    batch: int,
    num_q: int,
    device: torch.device,
) -> torch.Tensor:
    """Per-slot ``S_t`` in ``[0, 1]``. Missing suspicion is 1 (no extra gate)."""
    if suspicion is None:
        return torch.ones(batch, num_q, device=device, dtype=torch.float32)
    if suspicion.shape[:2] != (batch, num_q):
        raise ValueError(
            f"suspicion must match [B, Q]=[{batch}, {num_q}], "
            f"got {tuple(suspicion.shape)}"
        )
    return suspicion.reshape(batch, num_q).to(device=device, dtype=torch.float32).clamp(0.0, 1.0)


def select_pareto_action(
    predicted_gain: torch.Tensor,
    cost: torch.Tensor,
    candidates: torch.Tensor,
    *,
    suspicion: Optional[torch.Tensor] = None,
    occupancy: Optional[torch.Tensor] = None,
    training: bool = False,
    explore_eps: float = 0.0,
    score_mode: str = DECISION_SCORE_EFFICIENCY,
    utility_mu: float = DEFAULT_PARETO_UTILITY_MU,
) -> Tuple[torch.Tensor, dict]:
    """Pareto filter, then pick by ``score_mode``.

    ``efficiency`` (original): rank ``(gain * S_t * occ) / (cost + eps)``.
    ``suspicion`` / occupancy are ranking weights, not a veto on non-zero λ.
    Inference with no ``predicted_gain > 0`` candidate chooses ``lambda=0``.

    ``net_utility``: rank ``U = G - mu * C`` with ``U(NONE)=0``. NONE gain and
    cost are forced to 0 so a zero-cost row cannot dominate via division or a
    spurious positive NONE prediction. ``predicted_gain > 0`` is not a gate;
    a non-NONE action wins only if it is feasible and ``U > 0``. ``S_t`` is
    not folded into U.

    Shared rules:
    1. Non-dominated candidates stay feasible even if occupancy is low.
    2. ``lambda=0`` (NONE) is always feasible.
    3. Ties take the smaller catalog strength. Training may explore.
    """
    if predicted_gain.shape != cost.shape:
        raise ValueError(
            "predicted_gain and cost must match, "
            f"got {tuple(predicted_gain.shape)} vs {tuple(cost.shape)}"
        )
    mode = str(score_mode).strip().lower()
    if mode not in DECISION_SCORE_MODES:
        raise ValueError(
            "score_mode must be "
            f"{DECISION_SCORE_MODES}, got {score_mode!r}"
        )
    mu = float(utility_mu)
    if mu < 0:
        raise ValueError(f"utility_mu must be >= 0, got {utility_mu}")
    # Decision math stays in fp32. AMP fp16 cannot represent 1e-8 / -1e9.
    gain_f = predicted_gain.float()
    cost_f = cost.float()
    cand = candidates.to(device=gain_f.device, dtype=torch.float32)
    if cand.dim() != 1 or cand.numel() == 0:
        raise ValueError(f"candidates must be 1-D, got {tuple(cand.shape)}")
    k = int(cand.numel())
    _, batch, num_q = gain_f.shape
    s_t = _slot_suspicion(suspicion, batch, num_q, gain_f.device)
    occ = _slot_suspicion(occupancy, batch, num_q, gain_f.device)
    suspect_on = s_t > 1e-6
    is_zero = is_zero_lambda(cand)
    if not bool(is_zero.any()):
        raise ValueError("candidates must include 0.0 as the no-correction action.")
    zero_idx = int(is_zero.nonzero(as_tuple=False)[0].item())
    none_mask = is_zero.view(k, 1, 1)
    if mode == DECISION_SCORE_NET_UTILITY:
        gain_dec = gain_f.clone()
        cost_dec = cost_f.clone()
        gain_dec[zero_idx] = 0
        cost_dec[zero_idx] = 0
    else:
        gain_dec = gain_f
        cost_dec = cost_f
    nd = pareto_nondominated_gain_cost(gain_dec, cost_dec)
    feasible = nd | none_mask
    utility = gain_dec - mu * cost_dec
    utility = torch.where(none_mask, utility.new_zeros(()), utility)
    if mode == DECISION_SCORE_NET_UTILITY:
        positive_u = utility > 0
        has_pos = (feasible & positive_u).any(dim=0)
        allowed = feasible & (none_mask | positive_u)
        preference = utility - cand.view(k, 1, 1) * 1e-6
        preference = torch.where(
            allowed, preference, preference.new_full((), -1e9)
        )
        pick = preference.argmax(dim=0)
    else:
        positive = gain_f > 0
        has_pos = (feasible & positive).any(dim=0)
        ranked_gain = gain_f * s_t.unsqueeze(0) * occ.unsqueeze(0)
        efficiency = ranked_gain / cost_f.clamp_min(1e-6)
        preference = efficiency - cand.view(k, 1, 1) * 1e-6
        preference = torch.where(
            feasible, preference, preference.new_full((), -1e9)
        )
        pick = preference.argmax(dim=0)
        if not training:
            pick = torch.where(has_pos, pick, pick.new_full(pick.shape, zero_idx))
    explore = None
    if training and float(explore_eps) > 0:
        explore = torch.rand(pick.shape, device=pick.device) < float(explore_eps)
        rand = torch.randint(0, k, pick.shape, device=pick.device)
        pick = torch.where(explore, rand, pick)
    hard = cand[pick]
    lambda_sel = hard.unsqueeze(-1)
    lambda_sel = lambda_sel.clamp(0.0, 1.0).to(dtype=predicted_gain.dtype)
    all_bad = ~has_pos
    return lambda_sel, {
        "pick": pick,
        "lambda": lambda_sel,
        "feasible": feasible,
        "nondominated": nd,
        "gain": predicted_gain,
        "cost": cost,
        "utility": utility,
        "has_pos": has_pos,
        "all_bad": all_bad,
        "explore": explore,
        "candidates": cand,
        "suspicion": s_t,
        "occupancy": occ,
        "suspect_on": suspect_on,
        "score_mode": mode,
        "utility_mu": mu,
        "zero_idx": zero_idx,
    }
