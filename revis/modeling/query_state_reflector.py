"""Guess–observe–suspect–reflect for REVIS queries.

Stage A: one-layer patch readout, per-slot soft gate, bounded residual.
Does not split the decoder and does not write into fused memory.

``out_proj`` starts at zero, so ``y_t = z_pred`` and both residuals are 0 at
step 0. ``inject_gamma`` / ``reflect_gamma`` start at 1 so the scaled residual
stays in the graph: ``d(q)/du`` is nonzero and observer weights can train.

The suspect gate reads occupancy and attention entropy. It does not read
``||y-z||`` or ``cos(z, y)``.

Selective correction (optional) keeps that residual direction and only
rescales its amplitude with a lightweight risk head:
``z' = z + alpha_max * r_hat * s_t * scale * u_t``.
This is a continuous, risk-driven gate, not a Bayesian-optimal policy.
"""

from __future__ import annotations

import logging
import math
import time
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("revis")

# Occupancy + normalized attention entropy. Distinct from the retired residual
# gate that also used Linear(2, 1) on ||y-z|| and 1-cos.
# Tagged checkpoints store this value in ``gate_feature_id``.
# Missing tag is not treated as the retired residual gate: stage C saved
# occupancy/entropy weights before the buffer existed.
GATE_FEATURE_ID = 1
GATE_FEATURE_RESIDUAL = 0

SELECTIVE_MODES = ("baseline", "risk_only", "selective_correction")
DECISION_MODES = ("manual", "adaptive_learnable")
DECISION_MODE_ALIASES = {"learnable": "adaptive_learnable"}
NEAR_ZERO_ALPHA = 1e-4
DEFAULT_DECISION_CANDIDATES = (0.0, 0.25, 0.5, 1.0)
# Slot state x_t and candidate metrics phi_t_i. Lambda is not an input.
ALPD_STATE_NAMES = ("uncertainty", "residual", "objectness")
ALPD_CANDIDATE_NAMES = ("gain", "cost")
ALPD_FEATURE_NAMES = ALPD_STATE_NAMES + ALPD_CANDIDATE_NAMES
ALPD_FEATURE_DIM = len(ALPD_FEATURE_NAMES)
ALPD_NAME = "alpd"
LEGACY_LPD_NAME = "lpd"


def _cosine_align(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-slot cosine in the last dim. Returns ``[B, Q, 1]`` (or broadcastable)."""
    a_f = a.float()
    b_f = b.float()
    num = (a_f * b_f).sum(dim=-1, keepdim=True)
    den = a_f.norm(dim=-1, keepdim=True) * b_f.norm(dim=-1, keepdim=True)
    return (num / den.clamp_min(eps)).clamp(-1.0, 1.0)


def parse_decision_candidates(raw) -> Tuple[float, ...]:
    values = [float(v) for v in raw]
    if not values:
        values = list(DEFAULT_DECISION_CANDIDATES)
    clipped = []
    for v in values:
        if v < 0.0 or v > 1.0:
            raise ValueError(
                "DECISION_SELECT candidates must lie in [0, 1] so they cannot "
                f"exceed the existing residual; got {v}"
            )
        clipped.append(v)
    if 0.0 not in clipped:
        clipped.insert(0, 0.0)
    # Unique, stable order.
    uniq = []
    for v in clipped:
        if all(abs(v - u) > 1e-8 for u in uniq):
            uniq.append(v)
    return tuple(uniq)


def pareto_nondominated(objectives: torch.Tensor) -> torch.Tensor:
    """``objectives`` is ``[K, B, Q, 3]`` to maximize. Returns ``[K, B, Q]`` bool."""
    if objectives.dim() != 4 or objectives.shape[-1] != 3:
        raise ValueError(
            "Pareto objectives must be [K, B, Q, 3], "
            f"got {tuple(objectives.shape)}"
        )
    # i dominates j when i >= j in all coords and i > j in at least one.
    left = objectives.unsqueeze(1)
    right = objectives.unsqueeze(0)
    ge = (left >= right - 1e-8).all(dim=-1)
    gt = (left > right + 1e-8).any(dim=-1)
    dominates = ge & gt
    k = objectives.shape[0]
    eye = torch.eye(k, device=objectives.device, dtype=torch.bool).view(k, k, 1, 1)
    dominates = dominates & ~eye
    return ~dominates.any(dim=0)


def evaluate_decision_candidates(
    z: torch.Tensor,
    y: torch.Tensor,
    delta: torch.Tensor,
    occupancy: torch.Tensor,
    hist_query: Optional[torch.Tensor],
    candidates: torch.Tensor,
    *,
    pareto_enabled: bool,
    w_obs: float,
    w_id: float,
    w_cost: float,
    min_obs_gain: float,
    max_id_risk: float,
    occ_thresh: float,
) -> dict:
    """Shared gain / cost / Pareto mask. Does not pick a lambda."""
    if z.shape != delta.shape or y.shape != z.shape:
        raise ValueError(
            "z, y, delta must share shape [B, Q, D], "
            f"got z={tuple(z.shape)} y={tuple(y.shape)} delta={tuple(delta.shape)}"
        )
    if occupancy.shape[:2] != z.shape[:2]:
        raise ValueError(
            f"occupancy must match [B, Q], got {tuple(occupancy.shape)} vs {tuple(z.shape)}"
        )
    if candidates.dim() != 1 or candidates.numel() == 0:
        raise ValueError(f"candidates must be 1-D, got {tuple(candidates.shape)}")
    if candidates.device != z.device:
        candidates = candidates.to(device=z.device)
    batch, num_q, _dim = z.shape
    k = int(candidates.numel())
    occ = occupancy.reshape(batch, num_q).to(device=z.device, dtype=z.dtype)
    lam = candidates.view(k, 1, 1, 1).to(dtype=z.dtype)
    q_k = z.unsqueeze(0) + lam * delta.unsqueeze(0)
    obs_base = _cosine_align(z, y)
    obs_k = _cosine_align(q_k, y.unsqueeze(0).expand_as(q_k))
    gain = obs_k - obs_base.unsqueeze(0)
    z_norm = z.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
    cost = (lam.float() * delta.unsqueeze(0).float()).norm(dim=-1, keepdim=True) / z_norm.unsqueeze(0)
    cost = cost.clamp(0.0, 1.0)
    has_hist = (
        hist_query is not None
        and torch.is_tensor(hist_query)
        and hist_query.shape == z.shape
        and hist_query.device == z.device
    )
    if has_hist:
        id_k = _cosine_align(q_k, hist_query.unsqueeze(0).expand_as(q_k))
        id_risk = (1.0 - id_k).clamp(0.0, 2.0)
    else:
        id_risk = gain.new_zeros(k, batch, num_q, 1)
    gain_f = gain.float()
    id_f = id_risk.float()
    cost_f = cost.float()
    utility = w_obs * gain_f - w_id * id_f - w_cost * cost_f
    is_zero = candidates.abs() < 1e-8
    occupied = occ >= float(occ_thresh)
    # Occupancy is a soft readout, not a veto on every non-zero lambda.
    feasible = gain_f.squeeze(-1) >= float(min_obs_gain)
    if has_hist:
        feasible = feasible & (id_f.squeeze(-1) <= float(max_id_risk))
    feasible = feasible | is_zero.view(k, 1, 1)
    before = feasible.new_ones(k, batch, num_q)
    if pareto_enabled:
        objectives = torch.cat((gain_f, -id_f, -cost_f), dim=-1)
        nd = pareto_nondominated(objectives)
        feasible = feasible & nd
    else:
        nd = before
    utility = torch.where(feasible.unsqueeze(-1), utility, utility.new_full((), -1e9))
    all_bad = ~feasible.any(dim=0)
    return {
        "gain": gain_f,
        "id_risk": id_f,
        "cost": cost_f,
        "utility": utility,
        "feasible": feasible,
        "nondominated": nd,
        "has_hist": has_hist,
        "occupied": occupied,
        "all_bad": all_bad,
        "candidates": candidates,
    }


def select_discrete_lambda(
    z: torch.Tensor,
    y: torch.Tensor,
    delta: torch.Tensor,
    occupancy: torch.Tensor,
    hist_query: Optional[torch.Tensor],
    candidates: torch.Tensor,
    *,
    pareto_enabled: bool,
    w_obs: float,
    w_id: float,
    w_cost: float,
    min_obs_gain: float,
    max_id_risk: float,
    occ_thresh: float,
) -> Tuple[torch.Tensor, dict]:
    """Pick per-slot ``lambda`` in ``candidates`` from query-space proxies.

    Observation gain is cosine alignment of ``z + lambda*delta`` with the
    already-computed readout ``y``. It is not AP. Identity risk is cosine
    drift from the previous incoming query, or omitted when that history
    is missing. Cost is ``||lambda*delta|| / ||z||``.
    """
    aux = evaluate_decision_candidates(
        z,
        y,
        delta,
        occupancy,
        hist_query,
        candidates,
        pareto_enabled=pareto_enabled,
        w_obs=w_obs,
        w_id=w_id,
        w_cost=w_cost,
        min_obs_gain=min_obs_gain,
        max_id_risk=max_id_risk,
        occ_thresh=occ_thresh,
    )
    pick = aux["utility"].squeeze(-1).argmax(dim=0)
    lambda_sel = aux["candidates"][pick].to(dtype=z.dtype).unsqueeze(-1)
    lambda_sel = torch.where(aux["all_bad"].unsqueeze(-1), lambda_sel.new_zeros(()), lambda_sel)
    aux["pick"] = pick
    aux["lambda"] = lambda_sel
    return lambda_sel, aux


def parse_decision_mode(raw) -> str:
    mode = str(raw).strip().lower()
    mode = DECISION_MODE_ALIASES.get(mode, mode)
    if mode not in DECISION_MODES:
        raise ValueError(
            f"DECISION_SELECT.MODE must be one of {DECISION_MODES}, got {raw!r}"
        )
    return mode


def observation_residual(z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per-slot ``||y-z|| / ||z||``. Existing readout residual, not a new encoder."""
    if z.shape != y.shape:
        raise ValueError(
            f"z and y must share shape, got z={tuple(z.shape)} y={tuple(y.shape)}"
        )
    z_n = z.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return (y.float() - z.float()).norm(dim=-1, keepdim=True) / z_n


def _sanitize_alpd_features(features: torch.Tensor) -> torch.Tensor:
    if features.dim() != 4 or features.shape[-1] != ALPD_FEATURE_DIM:
        raise ValueError(
            "ALPD features must be [K, B, Q, "
            f"{ALPD_FEATURE_DIM} {ALPD_FEATURE_NAMES}], got {tuple(features.shape)}"
        )
    if features.dtype not in (torch.float16, torch.float32, torch.float64, torch.bfloat16):
        features = features.float()
    if not torch.isfinite(features).all():
        features = torch.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    return features


class AdaptiveLearnableParetoDecision(nn.Module):
    """State-conditioned linear scorer over already-filtered Pareto candidates.

    Input is ``concat(x_t, phi_t_i)`` where ``x_t`` is the current-slot state
    and ``phi_t_i`` is that candidate's gain/cost. The same Linear is shared
    across candidates. Lambda itself is not a feature.
    """

    def __init__(self, feature_dim: int = ALPD_FEATURE_DIM):
        super().__init__()
        if int(feature_dim) != ALPD_FEATURE_DIM:
            raise ValueError(
                f"ALPD feature_dim must be {ALPD_FEATURE_DIM} "
                f"{ALPD_FEATURE_NAMES}, got {feature_dim}"
            )
        self.feature_dim = int(feature_dim)
        self.scorer = nn.Linear(self.feature_dim, 1)
        nn.init.zeros_(self.scorer.weight)
        nn.init.zeros_(self.scorer.bias)

    def build_features(
        self,
        aux: dict,
        occupancy: torch.Tensor,
        residual: torch.Tensor,
        entropy: torch.Tensor,
    ) -> torch.Tensor:
        gain = aux["gain"]
        cost = aux["cost"]
        k, batch, num_q, _ = gain.shape
        if entropy is None:
            raise ValueError(
                "ALPD requires attn_entropy as uncertainty_t; it is not fabricated."
            )
        if residual is None:
            raise ValueError(
                "ALPD requires observation residual_t; it is not fabricated."
            )
        occ = occupancy.reshape(1, batch, num_q, 1).to(device=gain.device, dtype=gain.dtype)
        ent = entropy.reshape(1, batch, num_q, 1).to(device=gain.device, dtype=gain.dtype)
        res = residual.reshape(1, batch, num_q, 1).to(device=gain.device, dtype=gain.dtype)
        if occ.shape[1:3] != (batch, num_q):
            raise ValueError(
                f"objectness occupancy must match [B, Q], got {tuple(occupancy.shape)}"
            )
        if ent.shape[1:3] != (batch, num_q):
            raise ValueError(
                f"uncertainty entropy must match [B, Q], got {tuple(entropy.shape)}"
            )
        if res.shape[1:3] != (batch, num_q):
            raise ValueError(
                f"residual_t must match [B, Q], got {tuple(residual.shape)}"
            )
        state = torch.cat((ent, res, occ), dim=-1).expand(k, batch, num_q, 3)
        phi = torch.cat((gain, cost), dim=-1)
        return _sanitize_alpd_features(torch.cat((state, phi), dim=-1))

    def choose(
        self,
        aux: dict,
        candidates: torch.Tensor,
        occupancy: torch.Tensor,
        residual: torch.Tensor,
        entropy: torch.Tensor,
        training: bool = False,
    ) -> Tuple[torch.Tensor, dict]:
        # Detach Pareto proxies so ALPD trains the scorer, not the QSR residual
        # definition. Gradients still flow score -> softmax -> lambda_soft.
        features = self.build_features(aux, occupancy, residual, entropy).detach()
        scores = self.scorer(features.float()).squeeze(-1)
        feasible = aux["feasible"]
        all_bad = aux["all_bad"]
        masked = scores.masked_fill(~feasible, scores.new_tensor(-1e9))
        pick = masked.argmax(dim=0)
        hard = candidates[pick].unsqueeze(-1)
        hard = torch.where(all_bad.unsqueeze(-1), hard.new_zeros(()), hard)
        if training:
            neg = torch.finfo(scores.dtype).min
            safe = scores.masked_fill(~feasible, neg)
            safe = torch.where(all_bad.unsqueeze(0), torch.zeros_like(safe), safe)
            probs = torch.softmax(safe, dim=0)
            probs = probs * feasible.to(dtype=probs.dtype)
            denom = probs.sum(dim=0, keepdim=True).clamp_min(1e-8)
            probs = probs / denom
            expected = (probs * candidates.view(-1, 1, 1).to(dtype=probs.dtype)).sum(dim=0)
            expected = torch.where(all_bad, expected.new_zeros(()), expected)
            lambda_sel = expected.unsqueeze(-1)
        else:
            lambda_sel = hard
            probs = None
        out = dict(aux)
        out["pick"] = pick
        out["lambda"] = lambda_sel
        out["alpd_scores"] = scores
        out["alpd_probs"] = probs
        out["alpd_features"] = features
        out["soft"] = bool(training)
        return lambda_sel, out


def _hist_edges(lo: float, hi: float, bins: int, device, dtype) -> torch.Tensor:
    return torch.linspace(lo, hi, bins + 1, device=device, dtype=dtype)


def _accumulate_hist(values: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    """``values`` is ``[K, N]``. Returns ``[K, bins]`` counts. No host sync."""
    k, _n = values.shape
    bins = int(edges.numel()) - 1
    lo = edges[0]
    hi = edges[-1]
    width = (hi - lo).clamp_min(1e-12)
    idx = ((values - lo) / width * bins).long()
    idx = idx.clamp(0, bins - 1)
    hist = values.new_zeros(k, bins)
    hist.scatter_add_(1, idx, torch.ones_like(values))
    return hist


def _quantiles_from_hist(hist: torch.Tensor, edges: torch.Tensor, probs) -> dict:
    cdf = hist.cumsum(dim=-1)
    total = cdf[:, -1:].clamp_min(1.0)
    out = {}
    for p in probs:
        hit = cdf >= (float(p) * total)
        idx = hit.to(dtype=torch.long).argmax(dim=-1)
        lo = edges[idx]
        hi = edges[idx + 1]
        out[f"p{int(round(p * 100)):02d}"] = (0.5 * (lo + hi)).tolist()
    return out


class DecisionDiagnostics:
    """Running query-space decision stats. Host sync only in ``summarize``."""

    _PROBS = (0.05, 0.25, 0.50, 0.75, 0.95)
    _GAIN_RANGE = (-0.2, 0.2)
    _ID_RANGE = (0.0, 2.0)
    _COST_RANGE = (0.0, 0.05)
    _U_RANGE = (-0.2, 0.2)
    _BINS = 80

    def __init__(self, candidates: Tuple[float, ...], weights: Tuple[float, float, float]):
        self.candidates = tuple(float(c) for c in candidates)
        self.w_obs, self.w_id, self.w_cost = (float(v) for v in weights)
        self.reset()

    def reset(self) -> None:
        self._ready = False
        self.n_slots = 0
        self.n_calls = 0
        self.n_has_hist = 0
        self.n_no_hist = 0
        self.device = None
        k = len(self.candidates)
        z = torch.zeros(k)
        self.gain_sum = z.clone()
        self.gain_sumsq = z.clone()
        self.id_sum = z.clone()
        self.id_sumsq = z.clone()
        self.cost_sum = z.clone()
        self.cost_sumsq = z.clone()
        self.u_sum = z.clone()
        self.u_sumsq = z.clone()
        self.gain_min = torch.full((k,), float("inf"))
        self.gain_max = torch.full((k,), float("-inf"))
        self.id_min = torch.full((k,), float("inf"))
        self.id_max = torch.full((k,), float("-inf"))
        self.cost_min = torch.full((k,), float("inf"))
        self.cost_max = torch.full((k,), float("-inf"))
        self.u_min = torch.full((k,), float("inf"))
        self.u_max = torch.full((k,), float("-inf"))
        self.hist_gain = torch.zeros(k, self._BINS)
        self.hist_id = torch.zeros(k, self._BINS)
        self.hist_cost = torch.zeros(k, self._BINS)
        self.hist_u = torch.zeros(k, self._BINS)
        self.n_reject_occ = z.clone()
        self.n_reject_gain = z.clone()
        self.n_reject_id = z.clone()
        self.n_reject_any = z.clone()
        self.n_dominated = z.clone()
        self.n_dominated_feasible = z.clone()
        self.n_feasible_pre = z.clone()
        self.n_feasible_final = z.clone()
        self.n_win = z.clone()
        self.n_win_no_pareto = z.clone()
        self.n_pareto_changed = torch.zeros(())
        self.n_gain_mono = torch.zeros(())
        self.n_gain_argmax_last = torch.zeros(())
        self.n_id_span_small = torch.zeros(())
        self.n_occupied = torch.zeros(())
        self.n_background = torch.zeros(())
        self.n_high_entropy = torch.zeros(())
        self.delta_rel_sum = torch.zeros(())
        self.delta_rel_n = torch.zeros(())
        self.pick_occ = z.clone()
        self.pick_bg = z.clone()
        self.pick_high_ent = z.clone()
        self.pick_low_ent = z.clone()
        self.edges_gain = None
        self.edges_id = None
        self.edges_cost = None
        self.edges_u = None

    def _to_device(self, ref: torch.Tensor) -> None:
        if self._ready and self.device == ref.device:
            return
        device = ref.device
        dtype = torch.float32
        self.device = device
        tensors = (
            "gain_sum", "gain_sumsq", "id_sum", "id_sumsq",
            "cost_sum", "cost_sumsq", "u_sum", "u_sumsq",
            "gain_min", "gain_max", "id_min", "id_max",
            "cost_min", "cost_max", "u_min", "u_max",
            "hist_gain", "hist_id", "hist_cost", "hist_u",
            "n_reject_occ", "n_reject_gain", "n_reject_id", "n_reject_any",
            "n_dominated", "n_dominated_feasible", "n_feasible_pre",
            "n_feasible_final",             "n_win", "n_win_no_pareto",
            "pick_occ", "pick_bg", "pick_high_ent", "pick_low_ent",
            "n_pareto_changed", "n_gain_mono", "n_gain_argmax_last",
            "n_id_span_small", "n_occupied", "n_background", "n_high_entropy",
            "delta_rel_sum", "delta_rel_n",
        )
        for name in tensors:
            setattr(self, name, getattr(self, name).to(device=device, dtype=dtype))
        self.edges_gain = _hist_edges(*self._GAIN_RANGE, self._BINS, device, dtype)
        self.edges_id = _hist_edges(*self._ID_RANGE, self._BINS, device, dtype)
        self.edges_cost = _hist_edges(*self._COST_RANGE, self._BINS, device, dtype)
        self.edges_u = _hist_edges(*self._U_RANGE, self._BINS, device, dtype)
        self._ready = True

    def update(
        self,
        aux: dict,
        candidates: torch.Tensor,
        *,
        w_obs: float,
        w_id: float,
        w_cost: float,
        min_obs_gain: float,
        max_id_risk: float,
        occ_thresh: float,
        entropy: Optional[torch.Tensor] = None,
        pareto_enabled: bool = False,
    ) -> None:
        gain = aux["gain"].detach()
        id_risk = aux["id_risk"].detach()
        cost = aux["cost"].detach()
        occupied = aux["occupied"].detach()
        pick = aux["pick"].detach()
        nd = aux["nondominated"].detach()
        has_hist = bool(aux["has_hist"])
        k, batch, num_q, _ = gain.shape
        self._to_device(gain)
        gain_k = gain.float().reshape(k, -1)
        id_k = id_risk.float().reshape(k, -1)
        cost_k = cost.float().reshape(k, -1)
        raw_u = w_obs * gain_k - w_id * id_k - w_cost * cost_k
        n = int(gain_k.shape[1])
        self.n_slots += n
        self.n_calls += 1
        if has_hist:
            self.n_has_hist += n
        else:
            self.n_no_hist += n
        self.gain_sum += gain_k.sum(dim=1)
        self.gain_sumsq += gain_k.square().sum(dim=1)
        self.id_sum += id_k.sum(dim=1)
        self.id_sumsq += id_k.square().sum(dim=1)
        self.cost_sum += cost_k.sum(dim=1)
        self.cost_sumsq += cost_k.square().sum(dim=1)
        self.u_sum += raw_u.sum(dim=1)
        self.u_sumsq += raw_u.square().sum(dim=1)
        self.gain_min = torch.minimum(self.gain_min, gain_k.min(dim=1).values)
        self.gain_max = torch.maximum(self.gain_max, gain_k.max(dim=1).values)
        self.id_min = torch.minimum(self.id_min, id_k.min(dim=1).values)
        self.id_max = torch.maximum(self.id_max, id_k.max(dim=1).values)
        self.cost_min = torch.minimum(self.cost_min, cost_k.min(dim=1).values)
        self.cost_max = torch.maximum(self.cost_max, cost_k.max(dim=1).values)
        self.u_min = torch.minimum(self.u_min, raw_u.min(dim=1).values)
        self.u_max = torch.maximum(self.u_max, raw_u.max(dim=1).values)
        self.hist_gain += _accumulate_hist(gain_k.clamp(*self._GAIN_RANGE), self.edges_gain)
        self.hist_id += _accumulate_hist(id_k.clamp(*self._ID_RANGE), self.edges_id)
        self.hist_cost += _accumulate_hist(cost_k.clamp(*self._COST_RANGE), self.edges_cost)
        self.hist_u += _accumulate_hist(raw_u.clamp(*self._U_RANGE), self.edges_u)

        cand = candidates.detach().to(device=gain.device, dtype=gain.dtype)
        is_zero = cand.abs() < 1e-8
        occ = occupied.reshape(1, n).to(dtype=torch.bool)
        gain_ok = gain_k >= float(min_obs_gain)
        if has_hist:
            id_ok = id_k <= float(max_id_risk)
        else:
            id_ok = torch.ones_like(gain_ok, dtype=torch.bool)
        reject_occ = (~occ) & (~is_zero.view(k, 1))
        reject_gain = occ & (~gain_ok) & (~is_zero.view(k, 1))
        reject_id = occ & (~id_ok) & (~is_zero.view(k, 1))
        pre = (occ & gain_ok & id_ok) | is_zero.view(k, 1)
        reject_any = ~pre
        nd_flat = nd.reshape(k, n)
        self.n_reject_occ += reject_occ.float().sum(dim=1)
        self.n_reject_gain += reject_gain.float().sum(dim=1)
        self.n_reject_id += reject_id.float().sum(dim=1)
        self.n_reject_any += reject_any.float().sum(dim=1)
        self.n_dominated += (~nd_flat).float().sum(dim=1)
        self.n_dominated_feasible += (pre & (~nd_flat)).float().sum(dim=1)
        self.n_feasible_pre += pre.float().sum(dim=1)
        final = pre & nd_flat if pareto_enabled else pre
        self.n_feasible_final += final.float().sum(dim=1)
        pick_used = pick.reshape(-1).long()
        all_bad = ~final.any(dim=0)
        zero_idx = is_zero.nonzero(as_tuple=False)
        if zero_idx.numel() > 0:
            pick_used = torch.where(all_bad, zero_idx[0, 0].to(pick_used.dtype), pick_used)
        win = torch.nn.functional.one_hot(pick_used, num_classes=k).T.float()
        self.n_win += win.sum(dim=1)
        neg = raw_u.new_full((), -1e9)
        pick_pre = torch.where(pre, raw_u, neg).argmax(dim=0)
        win_pre = torch.nn.functional.one_hot(pick_pre.long(), num_classes=k).T.float()
        self.n_win_no_pareto += win_pre.sum(dim=1)
        if pareto_enabled:
            self.n_pareto_changed += (pick_pre != pick.reshape(-1)).float().sum()
        if k >= 2:
            diffs = gain_k[1:] - gain_k[:-1]
            self.n_gain_mono += (diffs >= -1e-8).all(dim=0).float().sum()
            self.n_gain_argmax_last += (gain_k.argmax(dim=0) == (k - 1)).float().sum()
            id_span = id_k.max(dim=0).values - id_k.min(dim=0).values
            self.n_id_span_small += (id_span < 1e-4).float().sum()
        occ_flat = occupied.reshape(-1)
        self.n_occupied += occ_flat.float().sum()
        self.n_background += (~occ_flat).float().sum()
        self.pick_occ += (win * occ_flat.unsqueeze(0).float()).sum(dim=1)
        self.pick_bg += (win * (~occ_flat).unsqueeze(0).float()).sum(dim=1)
        if entropy is not None:
            ent = entropy.detach().reshape(-1) > 0.5
            self.n_high_entropy += ent.float().sum()
            self.pick_high_ent += (win * ent.unsqueeze(0).float()).sum(dim=1)
            self.pick_low_ent += (win * (~ent).unsqueeze(0).float()).sum(dim=1)
        ones = [i for i, c in enumerate(self.candidates) if abs(c - 1.0) < 1e-8]
        if ones:
            self.delta_rel_sum += cost_k[ones[0]].sum()
            self.delta_rel_n += float(n)

    def _moments(self, sum_t, sumsq_t, n: int) -> dict:
        if n <= 0:
            return {"mean": None, "std": None}
        mean = sum_t / n
        var = (sumsq_t / n) - mean.square()
        std = var.clamp_min(0.0).sqrt()
        return {"mean": mean.tolist(), "std": std.tolist()}

    def summarize(self) -> dict:
        n = max(self.n_slots, 0)
        k = len(self.candidates)
        keys = [f"{c:g}" for c in self.candidates]
        if n == 0 or not self._ready:
            return {
                "n_slots": 0,
                "candidates": keys,
                "note": "no decision calls recorded",
            }
        # One host sync for the whole report.
        cpu = {}
        named = [
            "gain_sum", "gain_sumsq", "id_sum", "id_sumsq",
            "cost_sum", "cost_sumsq", "u_sum", "u_sumsq",
            "gain_min", "gain_max", "id_min", "id_max",
            "cost_min", "cost_max", "u_min", "u_max",
            "hist_gain", "hist_id", "hist_cost", "hist_u",
            "n_reject_occ", "n_reject_gain", "n_reject_id", "n_reject_any",
            "n_dominated", "n_dominated_feasible", "n_feasible_pre",
            "n_feasible_final", "n_win", "n_win_no_pareto",
            "pick_occ", "pick_bg", "pick_high_ent", "pick_low_ent",
            "n_pareto_changed", "n_gain_mono", "n_gain_argmax_last",
            "n_id_span_small", "n_occupied", "n_background", "n_high_entropy",
            "delta_rel_sum", "delta_rel_n",
            "edges_gain", "edges_id", "edges_cost", "edges_u",
        ]
        for name in named:
            cpu[name] = getattr(self, name).detach().cpu()
        gain_m = self._moments(cpu["gain_sum"], cpu["gain_sumsq"], n)
        id_m = self._moments(cpu["id_sum"], cpu["id_sumsq"], n)
        cost_m = self._moments(cpu["cost_sum"], cpu["cost_sumsq"], n)
        u_m = self._moments(cpu["u_sum"], cpu["u_sumsq"], n)

        def pack(name, moments, lo_key, hi_key, hist_key, edges_key):
            per = {}
            qs = _quantiles_from_hist(cpu[hist_key], cpu[edges_key], self._PROBS)
            for i, key in enumerate(keys):
                mean = moments["mean"][i] if moments["mean"] is not None else None
                std = moments["std"][i] if moments["std"] is not None else None
                per[key] = {
                    "mean": mean,
                    "std": std,
                    "min": float(cpu[lo_key][i]),
                    "max": float(cpu[hi_key][i]),
                    "quantiles_hist": {p: qs[p][i] for p in qs},
                }
            return per

        win = cpu["n_win"]
        lam_ratio = {keys[i]: float(win[i] / n) for i in range(k)}
        no_corr = 0.0
        if "0" in lam_ratio:
            no_corr = lam_ratio["0"]
        elif "0.0" in lam_ratio:
            no_corr = lam_ratio["0.0"]
        contrib = {}
        for i, key in enumerate(keys):
            g = gain_m["mean"][i] if gain_m["mean"] else 0.0
            d = id_m["mean"][i] if id_m["mean"] else 0.0
            c = cost_m["mean"][i] if cost_m["mean"] else 0.0
            contrib[key] = {
                "w_obs_G_obs": self.w_obs * g,
                "w_id_G_id": self.w_id * d,
                "w_cost_C_corr": self.w_cost * c,
                "U": self.w_obs * g - self.w_id * d - self.w_cost * c,
                "cost_over_abs_gain": (
                    abs(self.w_cost * c) / max(abs(self.w_obs * g), 1e-12)
                ),
                "id_over_abs_gain": (
                    abs(self.w_id * d) / max(abs(self.w_obs * g), 1e-12)
                ),
            }
        occ_n = int(cpu["n_occupied"])
        bg_n = int(cpu["n_background"])
        high_n = int(cpu["n_high_entropy"])
        low_n = max(n - high_n, 0)
        return {
            "n_slots": n,
            "n_calls": self.n_calls,
            "candidates": keys,
            "weights": {"w_obs": self.w_obs, "w_id": self.w_id, "w_cost": self.w_cost},
            "has_hist_ratio": self.n_has_hist / n,
            "no_hist_ratio": self.n_no_hist / n,
            "lambda_choice_ratio": lam_ratio,
            "no_correction_ratio": no_corr,
            "G_obs": pack("G_obs", gain_m, "gain_min", "gain_max", "hist_gain", "edges_gain"),
            "G_id": pack("G_id", id_m, "id_min", "id_max", "hist_id", "edges_id"),
            "C_corr": pack("C_corr", cost_m, "cost_min", "cost_max", "hist_cost", "edges_cost"),
            "U": pack("U", u_m, "u_min", "u_max", "hist_u", "edges_u"),
            "utility_contributions": contrib,
            "constraint_reject_count": {
                keys[i]: {
                    "occupancy": int(cpu["n_reject_occ"][i]),
                    "min_obs_gain": int(cpu["n_reject_gain"][i]),
                    "max_id_risk": int(cpu["n_reject_id"][i]),
                    "any": int(cpu["n_reject_any"][i]),
                }
                for i in range(k)
            },
            "pareto_dominated_count": {keys[i]: int(cpu["n_dominated"][i]) for i in range(k)},
            "pareto_dominated_among_feasible": {
                keys[i]: int(cpu["n_dominated_feasible"][i]) for i in range(k)
            },
            "feasible_pre_count": {keys[i]: int(cpu["n_feasible_pre"][i]) for i in range(k)},
            "feasible_final_count": {keys[i]: int(cpu["n_feasible_final"][i]) for i in range(k)},
            "win_count": {keys[i]: int(cpu["n_win"][i]) for i in range(k)},
            "win_count_without_pareto": {
                keys[i]: int(cpu["n_win_no_pareto"][i]) for i in range(k)
            },
            "pareto_changed_choice_count": int(cpu["n_pareto_changed"]),
            "pareto_changed_choice_ratio": float(cpu["n_pareto_changed"]) / n,
            "gain_monotone_nondecreasing_ratio": float(cpu["n_gain_mono"]) / n,
            "gain_argmax_is_largest_lambda_ratio": float(cpu["n_gain_argmax_last"]) / n,
            "id_risk_span_lt_1e-4_ratio": float(cpu["n_id_span_small"]) / n,
            "mean_relative_step_lambda1": (
                float(cpu["delta_rel_sum"] / cpu["delta_rel_n"])
                if float(cpu["delta_rel_n"]) > 0
                else None
            ),
            "occupancy_group": {
                "occupied_n": occ_n,
                "background_n": bg_n,
                "occupied_choice": {
                    keys[i]: float(cpu["pick_occ"][i] / occ_n) if occ_n else None
                    for i in range(k)
                },
                "background_choice": {
                    keys[i]: float(cpu["pick_bg"][i] / bg_n) if bg_n else None
                    for i in range(k)
                },
            },
            "entropy_group": {
                "note": "normalized attention entropy; high means > 0.5",
                "high_n": high_n,
                "low_n": low_n,
                "high_choice": {
                    keys[i]: float(cpu["pick_high_ent"][i] / high_n) if high_n else None
                    for i in range(k)
                },
                "low_choice": {
                    keys[i]: float(cpu["pick_low_ent"][i] / low_n) if low_n else None
                    for i in range(k)
                },
            },
            "proxy_note": (
                "G_obs, G_id and C_corr are query-space cosine / norm proxies. "
                "They are not mask AP, instance-ID error, or decoder compute cost."
            ),
            "quantile_note": (
                "Quantiles come from fixed-width histograms "
                f"(G_obs {self._GAIN_RANGE}, G_id {self._ID_RANGE}, "
                f"C_corr {self._COST_RANGE}, U {self._U_RANGE}). "
                "Use min/max if mass sits on a range edge."
            ),
        }


class ResidualAmplitudeDiagnostics:
    """Per-stage residual norms. Host sync only in ``summarize``."""

    _REL_RANGE = (0.0, 2.0)
    _NORM_RANGE = (0.0, 256.0)
    _BINS = 80
    _VECTOR = (
        "z",
        "readout",
        "obs_delta",
        "u",
        "scaled_u",
        "gated",
        "applied",
        "z_corrected",
    )
    _SCALAR = ("s_pre_occ", "s", "occ", "amp", "lambda", "cosine")

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._ready = False
        self.device = None
        self.stats = {
            site: {
                **{name: self._empty_acc() for name in self._VECTOR + self._SCALAR},
                **{f"rel_{name}": self._empty_acc() for name in self._VECTOR},
            }
            for site in ("inject", "reflect")
        }
        self.edges_rel = None
        self.edges_norm = None

    @staticmethod
    def _empty_acc() -> dict:
        return {
            "n": 0,
            "sum": torch.zeros(()),
            "sumsq": torch.zeros(()),
            "min": torch.tensor(float("inf")),
            "max": torch.tensor(float("-inf")),
            "finite": torch.zeros(()),
            "hist": torch.zeros(ResidualAmplitudeDiagnostics._BINS),
            "occ_sum": torch.zeros(()),
            "occ_n_t": torch.zeros(()),
        }

    def _to_device(self, ref: torch.Tensor) -> None:
        if self._ready and self.device == ref.device:
            return
        device = ref.device
        dtype = torch.float32
        self.device = device
        for bucket in self.stats.values():
            for acc in bucket.values():
                for key in ("sum", "sumsq", "min", "max", "finite", "hist", "occ_sum", "occ_n_t"):
                    acc[key] = acc[key].to(device=device, dtype=dtype)
        self.edges_rel = _hist_edges(*self._REL_RANGE, self._BINS, device, dtype)
        self.edges_norm = _hist_edges(*self._NORM_RANGE, self._BINS, device, dtype)
        self._ready = True

    def _push_flat(self, acc: dict, flat: torch.Tensor, occ: torch.Tensor, rel: bool) -> None:
        n = int(flat.numel())
        if n == 0:
            return
        acc["n"] += n
        acc["sum"] += flat.sum()
        acc["sumsq"] += flat.square().sum()
        acc["min"] = torch.minimum(acc["min"], flat.min())
        acc["max"] = torch.maximum(acc["max"], flat.max())
        acc["finite"] += torch.isfinite(flat).float().sum()
        lo, hi = self._REL_RANGE if rel else self._NORM_RANGE
        edges = self.edges_rel if rel else self.edges_norm
        acc["hist"] += _accumulate_hist(flat.clamp(lo, hi).view(1, -1), edges).view(-1)
        if occ.numel() == n:
            mask = occ.float()
            acc["occ_sum"] += (flat * mask).sum()
            acc["occ_n_t"] += mask.sum()

    def update(self, site: str, tensors: dict, occupied: torch.Tensor) -> None:
        if site not in self.stats:
            raise ValueError(f"unknown residual site {site}")
        z = tensors["z"]
        self._to_device(z)
        z_norm = z.detach().float().norm(dim=-1).clamp_min(1e-6)
        occ = occupied.detach().reshape(-1).to(dtype=torch.bool)
        if occ.numel() != z_norm.numel():
            occ = torch.ones_like(z_norm, dtype=torch.bool)

        def as_slots(name: str, value: torch.Tensor) -> torch.Tensor:
            val = value.detach().float()
            if name.startswith("rel_"):
                return val.reshape(-1)
            if val.shape == z.shape or (val.dim() == z.dim() and val.shape[-1] == z.shape[-1]):
                return val.norm(dim=-1).reshape(-1)
            return val.reshape(-1)

        for name in self._VECTOR:
            if name not in tensors:
                continue
            slots = as_slots(name, tensors[name])
            self._push_flat(self.stats[site][name], slots, occ, rel=False)
            if name == "z":
                self._push_flat(self.stats[site]["rel_z"], torch.ones_like(z_norm).reshape(-1), occ, True)
            elif tensors[name].shape == z.shape:
                rel = tensors[name].detach().float().norm(dim=-1) / z_norm
                self._push_flat(self.stats[site][f"rel_{name}"], rel.reshape(-1), occ, True)
        for name in self._SCALAR:
            if name in tensors:
                self._push_flat(
                    self.stats[site][name],
                    tensors[name].detach().float().reshape(-1),
                    occ,
                    rel=False,
                )

    def summarize(self) -> dict:
        if not self._ready:
            return {"n": 0, "note": "no residual stages recorded"}
        out = {"sites": {}, "shrinkage": {}}
        for site, bucket in self.stats.items():
            packed = {}
            for name, acc in bucket.items():
                if acc["n"] <= 0:
                    continue
                rel = name.startswith("rel_")
                edges = self.edges_rel if rel else self.edges_norm
                n = acc["n"]
                mean = float((acc["sum"] / n).detach().cpu())
                var = float((acc["sumsq"] / n).detach().cpu()) - mean * mean
                occ_n = int(acc["occ_n_t"].detach().cpu())
                qs = _quantiles_from_hist(
                    acc["hist"].detach().cpu().view(1, -1),
                    edges.detach().cpu(),
                    (0.50,),
                )
                packed[name] = {
                    "n": n,
                    "mean": mean,
                    "std": max(var, 0.0) ** 0.5,
                    "min": float(acc["min"].detach().cpu()),
                    "max": float(acc["max"].detach().cpu()),
                    "median_hist": qs.get("p50", [None])[0],
                    "finite_ratio": float((acc["finite"] / n).detach().cpu()),
                    "occupied_mean": (
                        float((acc["occ_sum"] / occ_n).detach().cpu()) if occ_n else None
                    ),
                    "occupied_n": occ_n,
                }
            out["sites"][site] = packed
            rels = [
                ("obs_delta", packed.get("rel_obs_delta", {}).get("mean")),
                ("u", packed.get("rel_u", {}).get("mean")),
                ("scaled_u", packed.get("rel_scaled_u", {}).get("mean")),
                ("gated", packed.get("rel_gated", {}).get("mean")),
                ("applied", packed.get("rel_applied", {}).get("mean")),
            ]
            shrink = []
            prev_name, prev = rels[0]
            for name, val in rels[1:]:
                if prev and val is not None and prev > 0:
                    shrink.append(
                        {
                            "from": prev_name,
                            "to": name,
                            "ratio": val / prev,
                            "from_rel": prev,
                            "to_rel": val,
                        }
                    )
                prev_name, prev = name, val
            if shrink:
                worst = min(shrink, key=lambda item: item["ratio"])
                out["shrinkage"][site] = {"steps": shrink, "largest_drop": worst}
            else:
                out["shrinkage"][site] = {"steps": shrink, "largest_drop": None}
        out["formula"] = (
            "inject: z' = z + lambda * s * residual_scale * inject_gamma * LN(y-z); "
            "reflect: q' = q + lambda * s * k_value * reflect_gamma * LN(y-z); "
            "y = z + out_proj(MHA(LN(z), LN(vis))); "
            "s = sigmoid(gate([occ, entropy])) * occ"
        )
        return out


class DirectionHeadDiagnostics:
    """Control vs Reflect head diffs. Host sync only in ``summarize``."""

    GROUPS = ("all", "occupied", "background")

    def __init__(self, occ_thresh: float = 0.5):
        self.occ_thresh = float(occ_thresh)
        self.reset()

    def reset(self) -> None:
        self._ready = False
        self.device = None
        self.n_frames = 0
        self.n_slots = 0
        self.n_occupied = 0
        self.n_background = 0
        self.changed_class_n = torch.zeros(())
        self.changed_maxp_ctrl = torch.zeros(())
        self.changed_maxp_ref = torch.zeros(())
        self.object_ctrl_all = torch.zeros(())
        self.object_ref_all = torch.zeros(())
        self.object_ctrl_occ = torch.zeros(())
        self.object_ref_occ = torch.zeros(())
        self.groups = {name: self._empty_acc() for name in self.GROUPS}

    @staticmethod
    def _empty_acc() -> dict:
        inf = float("inf")
        return {
            "n": 0,
            "reflect_l2_sum": torch.zeros(()),
            "reflect_l2_max": torch.tensor(float("-inf")),
            "post_l2_sum": torch.zeros(()),
            "post_l2_max": torch.tensor(float("-inf")),
            "class_abs_sum": torch.zeros(()),
            "class_abs_n": 0,
            "class_abs_max": torch.tensor(float("-inf")),
            "class_change_sum": torch.zeros(()),
            "mask_abs_sum": torch.zeros(()),
            "mask_abs_n": 0,
            "mask_abs_max": torch.tensor(float("-inf")),
            "prob_abs_sum": torch.zeros(()),
            "binary_sum": torch.zeros(()),
            "binary_n": 0,
            "finite_sum": torch.zeros(()),
            "finite_n": 0,
        }

    def _to_device(self, ref: torch.Tensor) -> None:
        if self._ready and self.device == ref.device:
            return
        device = ref.device
        dtype = torch.float32
        self.device = device
        for name in (
            "changed_class_n",
            "changed_maxp_ctrl",
            "changed_maxp_ref",
            "object_ctrl_all",
            "object_ref_all",
            "object_ctrl_occ",
            "object_ref_occ",
        ):
            setattr(self, name, getattr(self, name).to(device=device, dtype=dtype))
        keys = (
            "reflect_l2_sum",
            "reflect_l2_max",
            "post_l2_sum",
            "post_l2_max",
            "class_abs_sum",
            "class_abs_max",
            "class_change_sum",
            "mask_abs_sum",
            "mask_abs_max",
            "prob_abs_sum",
            "binary_sum",
            "finite_sum",
        )
        for acc in self.groups.values():
            for key in keys:
                acc[key] = acc[key].to(device=device, dtype=dtype)
        self._ready = True

    def update(
        self,
        q_trk: torch.Tensor,
        z_t: torch.Tensor,
        x_ref: torch.Tensor,
        x_ctrl: torch.Tensor,
        occupancy: Optional[torch.Tensor],
        decoder,
        H: int,
        W: int,
    ) -> None:
        """Compare heads on Control (pre-reflect) vs Reflect (post-reflect)."""
        with torch.no_grad():
            self._to_device(q_trk)
            num_q = decoder.num_q
            n_ref = decoder.decoder_norm(x_ref)
            n_ctrl = decoder.decoder_norm(x_ctrl)
            mask_r, class_r, _ = decoder._predict(n_ref, H, W)
            mask_c, class_c, _ = decoder._predict(n_ctrl, H, W)
            q_ref = x_ref[:, :num_q, :].detach().float()
            q_ctrl = x_ctrl[:, :num_q, :].detach().float()
            reflect_l2 = (z_t.detach().float() - q_trk.detach().float()).norm(dim=-1)
            post_l2 = (q_ref - q_ctrl).norm(dim=-1)
            class_abs = (class_r.detach().float() - class_c.detach().float()).abs()
            mask_abs = (mask_r.detach().float() - mask_c.detach().float()).abs()
            prob_abs = (mask_r.detach().float().sigmoid() - mask_c.detach().float().sigmoid()).abs()
            binary = (
                (mask_r.detach() > 0) != (mask_c.detach() > 0)
            ).float()
            pred_r = class_r.detach().argmax(dim=-1)
            pred_c = class_c.detach().argmax(dim=-1)
            class_change = (pred_r != pred_c).float()
            no_obj = class_r.shape[-1] - 1
            obj_r = (pred_r != no_obj).float()
            obj_c = (pred_c != no_obj).float()
            if occupancy is None:
                occ = torch.ones_like(reflect_l2, dtype=torch.bool)
            else:
                occ = occupancy.detach().reshape_as(reflect_l2) >= self.occ_thresh
            bg = ~occ
            maxp_c = class_c.detach().float().softmax(dim=-1).max(dim=-1).values
            maxp_r = class_r.detach().float().softmax(dim=-1).max(dim=-1).values
            changed = class_change.bool()
            self.n_frames += 1
            self.n_slots += int(reflect_l2.numel())
            self.n_occupied += int(occ.sum().item())
            self.n_background += int(bg.sum().item())
            self.object_ctrl_all += obj_c.sum()
            self.object_ref_all += obj_r.sum()
            self.object_ctrl_occ += (obj_c * occ.float()).sum()
            self.object_ref_occ += (obj_r * occ.float()).sum()
            if bool(changed.any()):
                self.changed_class_n += changed.float().sum()
                self.changed_maxp_ctrl += maxp_c[changed].sum()
                self.changed_maxp_ref += maxp_r[changed].sum()
            checks = (class_r, class_c, mask_r, mask_c, z_t, q_trk, x_ref, x_ctrl)
            group_masks = {"all": torch.ones_like(occ), "occupied": occ, "background": bg}
            for name, slot_mask in group_masks.items():
                self._push_group(
                    self.groups[name],
                    slot_mask,
                    reflect_l2,
                    post_l2,
                    class_abs,
                    class_change,
                    mask_abs,
                    prob_abs,
                    binary,
                    checks,
                )

    def _push_group(
        self,
        acc: dict,
        slot_mask: torch.Tensor,
        reflect_l2: torch.Tensor,
        post_l2: torch.Tensor,
        class_abs: torch.Tensor,
        class_change: torch.Tensor,
        mask_abs: torch.Tensor,
        prob_abs: torch.Tensor,
        binary: torch.Tensor,
        checks: tuple,
    ) -> None:
        mask = slot_mask.reshape(-1)
        n = int(mask.sum().item())
        if n <= 0:
            return
        acc["n"] += n
        flat_r = reflect_l2.reshape(-1)[mask]
        flat_p = post_l2.reshape(-1)[mask]
        acc["reflect_l2_sum"] += flat_r.sum()
        acc["reflect_l2_max"] = torch.maximum(acc["reflect_l2_max"], flat_r.max())
        acc["post_l2_sum"] += flat_p.sum()
        acc["post_l2_max"] = torch.maximum(acc["post_l2_max"], flat_p.max())
        cls = class_abs.reshape(class_abs.shape[0], class_abs.shape[1], -1)[slot_mask]
        acc["class_abs_sum"] += cls.sum()
        acc["class_abs_n"] += int(cls.numel())
        acc["class_abs_max"] = torch.maximum(acc["class_abs_max"], cls.max())
        acc["class_change_sum"] += class_change.reshape(-1)[mask].sum()
        msk = mask_abs.reshape(mask_abs.shape[0], mask_abs.shape[1], -1)[slot_mask]
        prb = prob_abs.reshape(prob_abs.shape[0], prob_abs.shape[1], -1)[slot_mask]
        bin_g = binary.reshape(binary.shape[0], binary.shape[1], -1)[slot_mask]
        acc["mask_abs_sum"] += msk.sum()
        acc["mask_abs_n"] += int(msk.numel())
        acc["mask_abs_max"] = torch.maximum(acc["mask_abs_max"], msk.max())
        acc["prob_abs_sum"] += prb.sum()
        acc["binary_sum"] += bin_g.sum()
        acc["binary_n"] += int(bin_g.numel())
        finite = 0
        total = 0
        for tensor in checks:
            val = tensor.detach()
            finite += int(torch.isfinite(val).sum().item())
            total += int(val.numel())
        acc["finite_sum"] += float(finite)
        acc["finite_n"] += total

    def summarize(self) -> dict:
        if not self._ready or self.n_frames == 0:
            return {"n_frames": 0, "note": "no Control/Reflect pairs recorded"}
        groups = {}
        for name, acc in self.groups.items():
            n = acc["n"]
            if n <= 0:
                groups[name] = {"n_slots": 0}
                continue
            class_n = max(acc["class_abs_n"], 1)
            mask_n = max(acc["mask_abs_n"], 1)
            reflect_mean = float((acc["reflect_l2_sum"] / n).detach().cpu())
            post_mean = float((acc["post_l2_sum"] / n).detach().cpu())
            groups[name] = {
                "n_slots": n,
                "reflect_query_l2_mean": reflect_mean,
                "reflect_query_l2_max": float(acc["reflect_l2_max"].detach().cpu()),
                "post_block_query_l2_mean": post_mean,
                "post_block_query_l2_max": float(acc["post_l2_max"].detach().cpu()),
                "query_dilution_ratio": (
                    post_mean / reflect_mean if reflect_mean > 0 else None
                ),
                "class_mae": float((acc["class_abs_sum"] / class_n).detach().cpu()),
                "class_max_abs": float(acc["class_abs_max"].detach().cpu()),
                "class_pred_change_rate": float(
                    (acc["class_change_sum"] / n).detach().cpu()
                ),
                "mask_mae": float((acc["mask_abs_sum"] / mask_n).detach().cpu()),
                "mask_max_abs": float(acc["mask_abs_max"].detach().cpu()),
                "mask_prob_mae": float((acc["prob_abs_sum"] / mask_n).detach().cpu()),
                "binary_mask_change_rate": float(
                    (acc["binary_sum"] / max(acc["binary_n"], 1)).detach().cpu()
                ),
                "finite_ratio": float(
                    (acc["finite_sum"] / max(acc["finite_n"], 1)).detach().cpu()
                ),
            }
        changed_n = float(self.changed_class_n.detach().cpu())
        return {
            "n_frames": self.n_frames,
            "n_slots": self.n_slots,
            "n_occupied": self.n_occupied,
            "n_background": self.n_background,
            "occ_thresh": self.occ_thresh,
            "groups": groups,
            "object_slot_count": {
                "control_all": float(self.object_ctrl_all.detach().cpu()),
                "reflect_all": float(self.object_ref_all.detach().cpu()),
                "control_occupied": float(self.object_ctrl_occ.detach().cpu()),
                "reflect_occupied": float(self.object_ref_occ.detach().cpu()),
                "delta_all": float(
                    (self.object_ref_all - self.object_ctrl_all).detach().cpu()
                ),
                "delta_occupied": float(
                    (self.object_ref_occ - self.object_ctrl_occ).detach().cpu()
                ),
            },
            "changed_class_slots": {
                "n": changed_n,
                "mean_max_softmax_control": (
                    float((self.changed_maxp_ctrl / changed_n).detach().cpu())
                    if changed_n
                    else None
                ),
                "mean_max_softmax_reflect": (
                    float((self.changed_maxp_ref / changed_n).detach().cpu())
                    if changed_n
                    else None
                ),
            },
            "call_chain": (
                "inject(last_query_embed) -> track layers -> q_trk -> "
                "reflect(q_trk)=z_t -> remaining decoder blocks -> x_seg -> "
                "WRITE_MEMORY(x_seg) -> stack x_outputs -> decoder_norm -> "
                "_predict(class_head, mask_head). Frame 0 has no inject/reflect. "
                "Control reruns remaining blocks from q_trk and does not write memory."
            ),
        }


DIRECTION_CF_SEED = 20261024


def matched_random_delta(delta: torch.Tensor, seed: int, step: int) -> torch.Tensor:
    """Unit-random direction with the same per-slot L2 as ``delta``. CPU RNG."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) + int(step))
    noise = torch.randn(delta.shape, generator=gen, dtype=torch.float32)
    noise = noise.to(device=delta.device, dtype=delta.dtype)
    scale = delta.detach().float().norm(dim=-1, keepdim=True)
    unit = noise.float()
    unit = unit / unit.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return (unit * scale).to(dtype=delta.dtype)


class DirectionCounterfactualDiagnostics:
    """original / negative / random_matched vs zero. Host sync in ``summarize``."""

    GROUPS = ("all", "occupied", "background")
    ARMS = ("original", "negative", "random_matched")
    PAIRS = (("original", "negative"), ("original", "random_matched"))
    ZERO_REPEAT_FRAMES = 2

    def __init__(self, occ_thresh: float = 0.5, seed: int = DIRECTION_CF_SEED):
        self.occ_thresh = float(occ_thresh)
        self.seed = int(seed)
        self.reset()

    def reset(self) -> None:
        self._ready = False
        self.device = None
        self.n_frames = 0
        self.n_slots = 0
        self.n_occupied = 0
        self.n_background = 0
        self.finite_ok = True
        self.zero_repeat_checked = 0
        self.zero_repeat_max_abs = 0.0
        self.step = 0
        self.vs_zero = {
            arm: {g: self._empty_acc() for g in self.GROUPS} for arm in self.ARMS
        }
        self.pairwise = {
            f"{a}_vs_{b}": {g: self._empty_acc() for g in self.GROUPS}
            for a, b in self.PAIRS
        }
        self.objects = {
            name: {"all": torch.zeros(()), "occupied": torch.zeros(())}
            for name in ("zero",) + self.ARMS
        }
        self.pre = {g: self._empty_pre() for g in self.GROUPS}
        self.rand_cos_sum = torch.zeros(())
        self.rand_cos_n = 0
        self.response_cos = {
            key: {
                "class_sum": torch.zeros(()),
                "mask_sum": torch.zeros(()),
                "n": 0,
            }
            for key in ("original_vs_negative", "original_vs_random_matched")
        }

    @staticmethod
    def _empty_pre() -> dict:
        return {
            "n": 0,
            "l2_sum": torch.zeros(()),
            "l2_max": torch.tensor(float("-inf")),
            "rel_sum": torch.zeros(()),
            "rel_max": torch.tensor(float("-inf")),
            "rand_l2_sum": torch.zeros(()),
            "neg_l2_sum": torch.zeros(()),
        }

    @staticmethod
    def _empty_acc() -> dict:
        return {
            "n": 0,
            "post_l2_sum": torch.zeros(()),
            "post_l2_max": torch.tensor(float("-inf")),
            "post_rel_sum": torch.zeros(()),
            "class_abs_sum": torch.zeros(()),
            "class_abs_n": 0,
            "class_abs_max": torch.tensor(float("-inf")),
            "class_change_sum": torch.zeros(()),
            "mask_abs_sum": torch.zeros(()),
            "mask_abs_n": 0,
            "mask_abs_max": torch.tensor(float("-inf")),
            "prob_abs_sum": torch.zeros(()),
            "binary_sum": torch.zeros(()),
            "binary_n": 0,
        }

    def _to_device(self, ref: torch.Tensor) -> None:
        if self._ready and self.device == ref.device:
            return
        device = ref.device
        dtype = torch.float32
        self.device = device
        self.rand_cos_sum = self.rand_cos_sum.to(device=device, dtype=dtype)
        for bucket in self.objects.values():
            for key in bucket:
                bucket[key] = bucket[key].to(device=device, dtype=dtype)
        for accs in list(self.vs_zero.values()) + list(self.pairwise.values()):
            for acc in accs.values():
                for key, val in acc.items():
                    if torch.is_tensor(val):
                        acc[key] = val.to(device=device, dtype=dtype)
        for acc in self.pre.values():
            for key, val in acc.items():
                if torch.is_tensor(val):
                    acc[key] = val.to(device=device, dtype=dtype)
        for pack in self.response_cos.values():
            pack["class_sum"] = pack["class_sum"].to(device=device, dtype=dtype)
            pack["mask_sum"] = pack["mask_sum"].to(device=device, dtype=dtype)
        self._ready = True

    def note_zero_repeat(self, x_a: torch.Tensor, x_b: torch.Tensor) -> None:
        diff = (x_a.detach().float() - x_b.detach().float()).abs().max()
        self.zero_repeat_max_abs = max(self.zero_repeat_max_abs, float(diff.cpu()))
        self.zero_repeat_checked += 1
        if not torch.isfinite(diff).all():
            self.finite_ok = False

    def update(
        self,
        q_trk: torch.Tensor,
        delta: torch.Tensor,
        rand_delta: torch.Tensor,
        preds: dict,
        occupancy: Optional[torch.Tensor],
    ) -> None:
        """``preds`` maps arm name to (query, class_logits, mask_logits)."""
        with torch.no_grad():
            self._to_device(q_trk)
            q_z, c_z, m_z = preds["zero"]
            delta_f = delta.detach().float()
            q_base = q_trk.detach().float()
            pre_l2 = delta_f.norm(dim=-1)
            pre_rel = pre_l2 / q_base.norm(dim=-1).clamp_min(1e-6)
            rand_l2 = rand_delta.detach().float().norm(dim=-1)
            neg_l2 = (-delta_f).norm(dim=-1)
            if occupancy is None:
                occ = torch.ones_like(pre_l2, dtype=torch.bool)
            else:
                occ = occupancy.detach().reshape_as(pre_l2) >= self.occ_thresh
            bg = ~occ
            group_masks = {"all": torch.ones_like(occ), "occupied": occ, "background": bg}
            self.n_frames += 1
            self.n_slots += int(pre_l2.numel())
            self.n_occupied += int(occ.sum().item())
            self.n_background += int(bg.sum().item())
            self.rand_cos_sum += _cosine_align(delta_f, rand_delta.detach().float()).sum()
            self.rand_cos_n += int(pre_l2.numel())
            for name, slot_mask in group_masks.items():
                self._push_pre(
                    self.pre[name],
                    slot_mask,
                    pre_l2,
                    pre_rel,
                    rand_l2,
                    neg_l2,
                )
            no_obj = c_z.shape[-1] - 1
            for arm, (q_a, c_a, m_a) in preds.items():
                obj = (c_a.detach().argmax(dim=-1) != no_obj).float()
                self.objects[arm]["all"] += obj.sum()
                self.objects[arm]["occupied"] += (obj * occ.float()).sum()
                if not all(
                    torch.isfinite(t).all()
                    for t in (q_a, c_a, m_a, q_trk, delta, rand_delta)
                ):
                    self.finite_ok = False
            for arm in self.ARMS:
                q_a, c_a, m_a = preds[arm]
                self._push_pair(
                    self.vs_zero[arm],
                    group_masks,
                    q_a,
                    q_z,
                    c_a,
                    c_z,
                    m_a,
                    m_z,
                )
            for left, right in self.PAIRS:
                q_l, c_l, m_l = preds[left]
                q_r, c_r, m_r = preds[right]
                key = f"{left}_vs_{right}"
                self._push_pair(
                    self.pairwise[key],
                    group_masks,
                    q_l,
                    q_r,
                    c_l,
                    c_r,
                    m_l,
                    m_r,
                )
                d_c_l = c_l.detach().float() - c_z.detach().float()
                d_c_r = c_r.detach().float() - c_z.detach().float()
                d_m_l = m_l.detach().float() - m_z.detach().float()
                d_m_r = m_r.detach().float() - m_z.detach().float()
                pack = self.response_cos[
                    "original_vs_negative"
                    if right == "negative"
                    else "original_vs_random_matched"
                ]
                pack["class_sum"] += _cosine_align(d_c_l, d_c_r).sum()
                pack["mask_sum"] += _cosine_align(
                    d_m_l.reshape(*d_m_l.shape[:2], -1),
                    d_m_r.reshape(*d_m_r.shape[:2], -1),
                ).sum()
                pack["n"] += int(pre_l2.numel())
            self.step += 1

    def _push_pre(self, acc, slot_mask, pre_l2, pre_rel, rand_l2, neg_l2) -> None:
        mask = slot_mask.reshape(-1)
        n = int(mask.sum().item())
        if n <= 0:
            return
        acc["n"] += n
        acc["l2_sum"] += pre_l2.reshape(-1)[mask].sum()
        acc["l2_max"] = torch.maximum(acc["l2_max"], pre_l2.reshape(-1)[mask].max())
        acc["rel_sum"] += pre_rel.reshape(-1)[mask].sum()
        acc["rel_max"] = torch.maximum(acc["rel_max"], pre_rel.reshape(-1)[mask].max())
        acc["rand_l2_sum"] += rand_l2.reshape(-1)[mask].sum()
        acc["neg_l2_sum"] += neg_l2.reshape(-1)[mask].sum()

    def _push_pair(self, group_accs, group_masks, q_a, q_b, c_a, c_b, m_a, m_b) -> None:
        q_a = q_a.detach().float()
        q_b = q_b.detach().float()
        post_l2 = (q_a - q_b).norm(dim=-1)
        post_rel = post_l2 / q_b.norm(dim=-1).clamp_min(1e-6)
        class_abs = (c_a.detach().float() - c_b.detach().float()).abs()
        mask_abs = (m_a.detach().float() - m_b.detach().float()).abs()
        prob_abs = (m_a.detach().float().sigmoid() - m_b.detach().float().sigmoid()).abs()
        binary = ((m_a.detach() > 0) != (m_b.detach() > 0)).float()
        class_change = (c_a.detach().argmax(dim=-1) != c_b.detach().argmax(dim=-1)).float()
        for name, slot_mask in group_masks.items():
            acc = group_accs[name]
            mask = slot_mask.reshape(-1)
            n = int(mask.sum().item())
            if n <= 0:
                continue
            acc["n"] += n
            flat = post_l2.reshape(-1)[mask]
            acc["post_l2_sum"] += flat.sum()
            acc["post_l2_max"] = torch.maximum(acc["post_l2_max"], flat.max())
            acc["post_rel_sum"] += post_rel.reshape(-1)[mask].sum()
            cls = class_abs.reshape(class_abs.shape[0], class_abs.shape[1], -1)[slot_mask]
            acc["class_abs_sum"] += cls.sum()
            acc["class_abs_n"] += int(cls.numel())
            acc["class_abs_max"] = torch.maximum(acc["class_abs_max"], cls.max())
            acc["class_change_sum"] += class_change.reshape(-1)[mask].sum()
            msk = mask_abs.reshape(mask_abs.shape[0], mask_abs.shape[1], -1)[slot_mask]
            acc["mask_abs_sum"] += msk.sum()
            acc["mask_abs_n"] += int(msk.numel())
            acc["mask_abs_max"] = torch.maximum(acc["mask_abs_max"], msk.max())
            acc["prob_abs_sum"] += prob_abs.reshape(prob_abs.shape[0], prob_abs.shape[1], -1)[slot_mask].sum()
            bin_g = binary.reshape(binary.shape[0], binary.shape[1], -1)[slot_mask]
            acc["binary_sum"] += bin_g.sum()
            acc["binary_n"] += int(bin_g.numel())

    def _pack_acc(self, acc: dict) -> dict:
        n = acc["n"]
        if n <= 0:
            return {"n_slots": 0}
        class_n = max(acc["class_abs_n"], 1)
        mask_n = max(acc["mask_abs_n"], 1)
        return {
            "n_slots": n,
            "post_block_query_l2_mean": float((acc["post_l2_sum"] / n).detach().cpu()),
            "post_block_query_l2_max": float(acc["post_l2_max"].detach().cpu()),
            "post_block_query_rel_mean": float((acc["post_rel_sum"] / n).detach().cpu()),
            "class_mae": float((acc["class_abs_sum"] / class_n).detach().cpu()),
            "class_max_abs": float(acc["class_abs_max"].detach().cpu()),
            "class_pred_change_rate": float((acc["class_change_sum"] / n).detach().cpu()),
            "mask_mae": float((acc["mask_abs_sum"] / mask_n).detach().cpu()),
            "mask_max_abs": float(acc["mask_abs_max"].detach().cpu()),
            "mask_prob_mae": float((acc["prob_abs_sum"] / mask_n).detach().cpu()),
            "binary_mask_change_rate": float(
                (acc["binary_sum"] / max(acc["binary_n"], 1)).detach().cpu()
            ),
        }

    def summarize(self) -> dict:
        if not self._ready or self.n_frames == 0:
            return {"n_frames": 0, "note": "no counterfactual frames recorded"}
        pre = {}
        for name, acc in self.pre.items():
            n = acc["n"]
            if n <= 0:
                pre[name] = {"n_slots": 0}
                continue
            pre[name] = {
                "n_slots": n,
                "original_l2_mean": float((acc["l2_sum"] / n).detach().cpu()),
                "original_l2_max": float(acc["l2_max"].detach().cpu()),
                "original_rel_mean": float((acc["rel_sum"] / n).detach().cpu()),
                "original_rel_max": float(acc["rel_max"].detach().cpu()),
                "negative_l2_mean": float((acc["neg_l2_sum"] / n).detach().cpu()),
                "random_l2_mean": float((acc["rand_l2_sum"] / n).detach().cpu()),
            }
        vs_zero = {
            arm: {g: self._pack_acc(acc) for g, acc in groups.items()}
            for arm, groups in self.vs_zero.items()
        }
        pairwise = {
            key: {g: self._pack_acc(acc) for g, acc in groups.items()}
            for key, groups in self.pairwise.items()
        }
        objects = {
            arm: {
                "all": float(vals["all"].detach().cpu()),
                "occupied": float(vals["occupied"].detach().cpu()),
            }
            for arm, vals in self.objects.items()
        }
        objects["delta_vs_zero"] = {
            arm: {
                "all": objects[arm]["all"] - objects["zero"]["all"],
                "occupied": objects[arm]["occupied"] - objects["zero"]["occupied"],
            }
            for arm in self.ARMS
        }
        response = {}
        for key, pack in self.response_cos.items():
            n = pack["n"]
            response[key] = {
                "class_delta_cosine": (
                    float((pack["class_sum"] / n).detach().cpu()) if n else None
                ),
                "mask_delta_cosine": (
                    float((pack["mask_sum"] / n).detach().cpu()) if n else None
                ),
            }
        return {
            "n_frames": self.n_frames,
            "n_slots": self.n_slots,
            "n_occupied": self.n_occupied,
            "n_background": self.n_background,
            "occ_thresh": self.occ_thresh,
            "seed": self.seed,
            "finite_ok": bool(self.finite_ok),
            "zero_repeat": {
                "checked_frames": self.zero_repeat_checked,
                "max_abs": self.zero_repeat_max_abs,
                "matches_control": self.zero_repeat_max_abs == 0.0
                and self.zero_repeat_checked > 0,
            },
            "pre_block": pre,
            "random_vs_original_delta_cosine": (
                float((self.rand_cos_sum / self.rand_cos_n).detach().cpu())
                if self.rand_cos_n
                else None
            ),
            "vs_zero": vs_zero,
            "pairwise": pairwise,
            "response_cosine_vs_zero_deltas": response,
            "object_slot_count": objects,
            "note": (
                "All diagnostic arms start from the same q_trk, rerun remaining "
                "decoder blocks, and do not write memory. Differences are vs zero "
                "unless named pairwise. Random directions are diagnosis-only."
            ),
        }


class DirectionAlignmentDiagnostics:
    """decoder_norm / head sensitivity on official original vs zero Control."""

    GROUPS = ("all", "occupied", "background")
    FD_FRAMES = 2
    BOUNDARY = 1.0

    def __init__(self, occ_thresh: float = 0.5, store_pairs: bool = False):
        self.occ_thresh = float(occ_thresh)
        self.store_pairs = bool(store_pairs)
        self.reset()

    def reset(self) -> None:
        self._ready = False
        self.device = None
        self.n_frames = 0
        self.n_slots = 0
        self.n_occupied = 0
        self.n_background = 0
        self.finite_ok = True
        self.fd_frames = 0
        self.fd_rel_sum = torch.zeros(())
        self.fd_n = 0
        self.records = []
        self.groups = {name: self._empty() for name in self.GROUPS}

    @staticmethod
    def _empty() -> dict:
        keys = (
            "n",
            "pre_l2_sum",
            "post_l2_sum",
            "ratio_sum",
            "cos_sum",
            "class_l1_sum",
            "class_l2_sum",
            "class_max_sum",
            "class_max_peak",
            "class_rel_sum",
            "class_gain_sum",
            "class_lin_err_sum",
            "class_top1_sum",
            "class_top3_sum",
            "class_ent_sum",
            "mask_l1_sum",
            "mask_l2_sum",
            "mask_max_sum",
            "mask_max_peak",
            "mask_rel_sum",
            "mask_gain_sum",
            "mask_q_l1_sum",
            "mask_pix_l1_sum",
            "mask_fg_sum",
            "mask_fg_n",
            "mask_bd_sum",
            "mask_bd_n",
            "mask_bg_sum",
            "mask_bg_n",
        )
        acc = {}
        for key in keys:
            if key == "n":
                acc[key] = 0
            elif key.endswith("_n"):
                acc[key] = 0
            elif key.endswith("_peak"):
                acc[key] = torch.tensor(float("-inf"))
            else:
                acc[key] = torch.zeros(())
        return acc

    def _to_device(self, ref: torch.Tensor) -> None:
        if self._ready and self.device == ref.device:
            return
        device = ref.device
        dtype = torch.float32
        self.device = device
        self.fd_rel_sum = self.fd_rel_sum.to(device=device, dtype=dtype)
        for acc in self.groups.values():
            for key, val in acc.items():
                if torch.is_tensor(val):
                    acc[key] = val.to(device=device, dtype=dtype)
        self._ready = True

    @staticmethod
    def _tokens_and_pixels(decoder, normed: torch.Tensor, H: int, W: int):
        q = normed[:, : decoder.num_q, :]
        x = normed[:, decoder.num_q + decoder.num_prefix_tokens :, :]
        x = x.transpose(1, 2).reshape(x.shape[0], -1, H, W)
        return q, decoder.upscale(x)

    def update(self, x_ref, x_ctrl, occupancy, decoder, H: int, W: int) -> None:
        with torch.no_grad():
            self._to_device(x_ref)
            n_ref = decoder.decoder_norm(x_ref)
            n_ctrl = decoder.decoder_norm(x_ctrl)
            q_pre_r = x_ref[:, : decoder.num_q, :].detach().float()
            q_pre_c = x_ctrl[:, : decoder.num_q, :].detach().float()
            q_post_r, pix_r = self._tokens_and_pixels(decoder, n_ref, H, W)
            q_post_c, pix_c = self._tokens_and_pixels(decoder, n_ctrl, H, W)
            q_post_r = q_post_r.detach().float()
            q_post_c = q_post_c.detach().float()
            d_pre = q_pre_r - q_pre_c
            d_post = q_post_r - q_post_c
            pre_l2 = d_pre.norm(dim=-1)
            post_l2 = d_post.norm(dim=-1)
            ratio = post_l2 / pre_l2.clamp_min(1e-8)
            cos = _cosine_align(d_pre, d_post).squeeze(-1)
            class_r = decoder.class_head(q_post_r)
            class_c = decoder.class_head(q_post_c)
            class_lin = F.linear(d_post, decoder.class_head.weight.float())
            d_class = class_r - class_c
            class_l1 = d_class.abs().sum(dim=-1)
            class_l2 = d_class.norm(dim=-1)
            class_max = d_class.abs().amax(dim=-1)
            class_rel = class_l2 / class_c.norm(dim=-1).clamp_min(1e-6)
            class_gain = class_l2 / post_l2.clamp_min(1e-8)
            class_lin_err = (d_class - class_lin).abs().mean(dim=-1)
            abs_c = d_class.abs()
            mass = abs_c.sum(dim=-1).clamp_min(1e-12)
            top1 = abs_c.max(dim=-1).values / mass
            k = min(3, abs_c.shape[-1])
            top3 = abs_c.topk(k, dim=-1).values.sum(dim=-1) / mass
            prob = abs_c / mass.unsqueeze(-1)
            entropy = -(prob * prob.clamp_min(1e-12).log()).sum(dim=-1)
            entropy = entropy / math.log(abs_c.shape[-1])
            mask_r = torch.einsum("bqc,bchw->bqhw", decoder.mask_head(q_post_r), pix_r.float())
            mask_c = torch.einsum("bqc,bchw->bqhw", decoder.mask_head(q_post_c), pix_c.float())
            mask_q = torch.einsum("bqc,bchw->bqhw", decoder.mask_head(q_post_r), pix_c.float())
            mask_p = torch.einsum("bqc,bchw->bqhw", decoder.mask_head(q_post_c), pix_r.float())
            d_mask = mask_r - mask_c
            d_mask_q = mask_q - mask_c
            d_mask_p = mask_p - mask_c
            flat = d_mask.flatten(2)
            mask_l1 = flat.abs().mean(dim=-1)
            mask_l2 = flat.norm(dim=-1)
            mask_max = flat.abs().amax(dim=-1)
            mask_rel = mask_l2 / mask_c.flatten(2).norm(dim=-1).clamp_min(1e-6)
            mask_gain = mask_l2 / post_l2.clamp_min(1e-8)
            mask_q_l1 = d_mask_q.flatten(2).abs().mean(dim=-1)
            mask_p_l1 = d_mask_p.flatten(2).abs().mean(dim=-1)
            abs_m = d_mask.abs()
            fg = (mask_c > 0).float()
            bd = (mask_c.abs() < self.BOUNDARY).float()
            bg = (mask_c <= -self.BOUNDARY).float()
            if occupancy is None:
                occ = torch.ones_like(pre_l2, dtype=torch.bool)
            else:
                occ = occupancy.detach().reshape_as(pre_l2) >= self.occ_thresh
            checks = (d_pre, d_post, d_class, d_mask, class_r, mask_r)
            if not all(torch.isfinite(t).all() for t in checks):
                self.finite_ok = False
            if self.fd_frames < self.FD_FRAMES:
                scale = post_l2.clamp_min(1e-8).unsqueeze(-1)
                step = d_post / scale * 1e-3
                mask_fd = torch.einsum(
                    "bqc,bchw->bqhw",
                    decoder.mask_head(q_post_c + step),
                    pix_c.float(),
                )
                pred = (mask_fd - mask_c) * (scale.unsqueeze(-1) / 1e-3)
                denom = d_mask_q.abs().mean().clamp_min(1e-8)
                self.fd_rel_sum += (pred - d_mask_q).abs().mean() / denom
                self.fd_n += 1
                self.fd_frames += 1
            self.n_frames += 1
            self.n_slots += int(pre_l2.numel())
            self.n_occupied += int(occ.sum().item())
            self.n_background += int((~occ).sum().item())
            group_masks = {
                "all": torch.ones_like(occ),
                "occupied": occ,
                "background": ~occ,
            }
            packed = dict(
                pre_l2=pre_l2,
                post_l2=post_l2,
                ratio=ratio,
                cos=cos,
                class_l1=class_l1,
                class_l2=class_l2,
                class_max=class_max,
                class_rel=class_rel,
                class_gain=class_gain,
                class_lin_err=class_lin_err,
                class_top1=top1,
                class_top3=top3,
                class_ent=entropy,
                mask_l1=mask_l1,
                mask_l2=mask_l2,
                mask_max=mask_max,
                mask_rel=mask_rel,
                mask_gain=mask_gain,
                mask_q_l1=mask_q_l1,
                mask_pix_l1=mask_p_l1,
            )
            for name, slot_mask in group_masks.items():
                self._push(
                    self.groups[name],
                    slot_mask,
                    packed,
                    abs_m,
                    fg,
                    bd,
                    bg,
                )
            if self.store_pairs:
                self.records.append(
                    {
                        "frame_index": int(getattr(decoder, "_video_frame_index", -1)),
                        "class_orig": class_r.detach().float().cpu(),
                        "class_zero": class_c.detach().float().cpu(),
                        "mask_orig": mask_r.detach().half().cpu(),
                        "mask_zero": mask_c.detach().half().cpu(),
                    }
                )

    def _push(self, acc, slot_mask, packed, abs_m, fg, bd, bg) -> None:
        mask = slot_mask.reshape(-1)
        n = int(mask.sum().item())
        if n <= 0:
            return
        acc["n"] += n
        for src, dst in (
            ("pre_l2", "pre_l2_sum"),
            ("post_l2", "post_l2_sum"),
            ("ratio", "ratio_sum"),
            ("cos", "cos_sum"),
            ("class_l1", "class_l1_sum"),
            ("class_l2", "class_l2_sum"),
            ("class_max", "class_max_sum"),
            ("class_rel", "class_rel_sum"),
            ("class_gain", "class_gain_sum"),
            ("class_lin_err", "class_lin_err_sum"),
            ("class_top1", "class_top1_sum"),
            ("class_top3", "class_top3_sum"),
            ("class_ent", "class_ent_sum"),
            ("mask_l1", "mask_l1_sum"),
            ("mask_l2", "mask_l2_sum"),
            ("mask_max", "mask_max_sum"),
            ("mask_rel", "mask_rel_sum"),
            ("mask_gain", "mask_gain_sum"),
            ("mask_q_l1", "mask_q_l1_sum"),
            ("mask_pix_l1", "mask_pix_l1_sum"),
        ):
            acc[dst] += packed[src].reshape(-1)[mask].sum()
        acc["class_max_peak"] = torch.maximum(
            acc["class_max_peak"], packed["class_max"].reshape(-1)[mask].max()
        )
        acc["mask_max_peak"] = torch.maximum(
            acc["mask_max_peak"], packed["mask_max"].reshape(-1)[mask].max()
        )
        slot = slot_mask
        def region(region_mask):
            keep = slot.unsqueeze(-1).unsqueeze(-1) & region_mask.bool()
            if not bool(keep.any()):
                return None, 0
            return abs_m[keep], int(keep.sum().item())

        for key, region_mask in (("fg", fg), ("bd", bd), ("bg", bg)):
            vals, count = region(region_mask)
            if count:
                acc[f"mask_{key}_sum"] += vals.sum()
                acc[f"mask_{key}_n"] += count

    def summarize(self) -> dict:
        if not self._ready or self.n_frames == 0:
            return {"n_frames": 0, "note": "no alignment frames recorded"}
        groups = {}
        for name, acc in self.groups.items():
            n = acc["n"]
            if n <= 0:
                groups[name] = {"n_slots": 0}
                continue

            def mean(key):
                return float((acc[key] / n).detach().cpu())

            groups[name] = {
                "n_slots": n,
                "pre_norm_query_l2_mean": mean("pre_l2_sum"),
                "post_norm_query_l2_mean": mean("post_l2_sum"),
                "norm_l2_ratio_mean": mean("ratio_sum"),
                "pre_post_delta_cosine_mean": mean("cos_sum"),
                "class_l1_mean": mean("class_l1_sum"),
                "class_l2_mean": mean("class_l2_sum"),
                "class_max_mean": mean("class_max_sum"),
                "class_max_peak": float(acc["class_max_peak"].detach().cpu()),
                "class_rel_to_zero_mean": mean("class_rel_sum"),
                "class_gain_vs_post_query_mean": mean("class_gain_sum"),
                "class_linear_jvp_mae": mean("class_lin_err_sum"),
                "class_top1_abs_share": mean("class_top1_sum"),
                "class_top3_abs_share": mean("class_top3_sum"),
                "class_abs_entropy_norm": mean("class_ent_sum"),
                "mask_l1_mean": mean("mask_l1_sum"),
                "mask_l2_mean": mean("mask_l2_sum"),
                "mask_max_mean": mean("mask_max_sum"),
                "mask_max_peak": float(acc["mask_max_peak"].detach().cpu()),
                "mask_rel_to_zero_mean": mean("mask_rel_sum"),
                "mask_gain_vs_post_query_mean": mean("mask_gain_sum"),
                "mask_query_only_l1_mean": mean("mask_q_l1_sum"),
                "mask_pixel_only_l1_mean": mean("mask_pix_l1_sum"),
                "mask_abs_foreground": (
                    float((acc["mask_fg_sum"] / acc["mask_fg_n"]).detach().cpu())
                    if acc["mask_fg_n"]
                    else None
                ),
                "mask_abs_near_boundary": (
                    float((acc["mask_bd_sum"] / acc["mask_bd_n"]).detach().cpu())
                    if acc["mask_bd_n"]
                    else None
                ),
                "mask_abs_far_background": (
                    float((acc["mask_bg_sum"] / acc["mask_bg_n"]).detach().cpu())
                    if acc["mask_bg_n"]
                    else None
                ),
            }
        return {
            "n_frames": self.n_frames,
            "n_slots": self.n_slots,
            "n_occupied": self.n_occupied,
            "n_background": self.n_background,
            "occ_thresh": self.occ_thresh,
            "finite_ok": bool(self.finite_ok),
            "groups": groups,
            "mask_query_fd": {
                "frames": self.fd_n,
                "rel_err_vs_actual_query_delta": (
                    float((self.fd_rel_sum / self.fd_n).detach().cpu())
                    if self.fd_n
                    else None
                ),
                "note": (
                    "Finite-difference along post-norm Query delta with frozen "
                    "zero-branch pixels. Not a training gradient and not a full Jacobian."
                ),
            },
            "class_jvp_note": (
                "class_head is Linear, so W @ d_post is the exact JVP of the "
                "classification head. It is not used in official inference."
            ),
            "region_note": (
                "Mask regions use zero-branch logits: foreground m>0, "
                "near-boundary |m|<1, far-background m<=-1. No ground-truth labels."
            ),
        }


def _divisible_heads(embed_dim: int, num_heads: int) -> int:
    heads = min(max(int(num_heads), 1), embed_dim)
    while heads > 1 and embed_dim % heads != 0:
        heads -= 1
    return max(heads, 1)


def _normalized_attention_entropy(
    attn: torch.Tensor,
    key_padding_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Mean-over-heads entropy of each query's attention, divided by log N.

    ``attn`` is ``[B, H, Q, K]``. Optional ``key_padding_mask`` is ``[B, K]``
    with True marking padded keys. Empty or fully padded rows stay at 0.
    """
    if attn.dim() != 4:
        raise ValueError(f"attention weights must be [B, H, Q, K], got {tuple(attn.shape)}")
    batch, _heads, num_q, num_k = attn.shape
    out = attn.new_zeros(batch, num_q, 1)
    if num_k <= 0:
        return out

    weights = attn.float()
    if key_padding_mask is not None:
        if key_padding_mask.shape != (batch, num_k):
            raise ValueError(
                "key_padding_mask must be [B, K] matching attention, "
                f"got {tuple(key_padding_mask.shape)} vs {(batch, num_k)}"
            )
        valid = (~key_padding_mask.bool())[:, None, None, :].to(dtype=weights.dtype)
        weights = weights * valid
        n_valid = valid.sum(dim=-1).clamp_min(0.0)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        log_n = n_valid.clamp_min(2.0).log()
        occupied = n_valid > 0
    else:
        log_n = weights.new_tensor(math.log(max(num_k, 2)))
        occupied = None

    entropy = -(weights.clamp_min(1e-12).log() * weights).sum(dim=-1)
    entropy = entropy / log_n
    if occupied is not None:
        entropy = entropy * occupied.to(dtype=entropy.dtype)
    entropy = entropy.mean(dim=1)
    return entropy.unsqueeze(-1).to(dtype=attn.dtype)


class QueryRiskHead(nn.Module):
    """Small MLP: projected query and residual plus occupancy/entropy/||u||."""

    def __init__(self, embed_dim: int, hidden_dim: int = 64):
        super().__init__()
        hidden = max(int(hidden_dim), 8)
        self.q_proj = nn.Linear(embed_dim, hidden, bias=False)
        self.u_proj = nn.Linear(embed_dim, hidden, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(hidden * 2 + 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        z_pred: torch.Tensor,
        u_t: torch.Tensor,
        occupancy: torch.Tensor,
        attn_entropy: torch.Tensor,
    ) -> torch.Tensor:
        qh = self.q_proj(z_pred)
        uh = self.u_proj(u_t)
        u_norm = u_t.float().norm(dim=-1, keepdim=True).to(dtype=z_pred.dtype)
        stats = torch.cat(
            (occupancy.to(dtype=z_pred.dtype), attn_entropy.to(dtype=z_pred.dtype), u_norm),
            dim=-1,
        )
        logits = self.mlp(torch.cat((qh, uh, stats), dim=-1))
        return torch.sigmoid(logits).to(dtype=z_pred.dtype)


class QueryStateReflector(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        residual_scale: float = 0.01,
        k_value: float = 0.01,
        occupancy_gate: bool = True,
        suspect_bias: float = -4.0,
        selective_mode: str = "baseline",
        selective_alpha_max: float = 1.0,
        risk_hidden_dim: int = 64,
        decision_enabled: bool = False,
        decision_mode: str = "manual",
        decision_pareto: bool = False,
        decision_candidates=DEFAULT_DECISION_CANDIDATES,
        decision_w_obs: float = 1.0,
        decision_w_id: float = 1.0,
        decision_w_cost: float = 1.0,
        decision_min_obs_gain: float = 0.0,
        decision_max_id_risk: float = 1.0,
        decision_occ_thresh: float = 0.5,
        decision_diagnostics: bool = False,
        residual_diagnostics: bool = False,
        amplitude_multiplier: float = 1.0,
    ):
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_heads = _divisible_heads(embed_dim, num_heads)
        self.head_dim = self.embed_dim // self.num_heads
        self.residual_scale = float(residual_scale)
        self.k_value = float(k_value)
        self.occupancy_gate = bool(occupancy_gate)
        self.suspect_bias = float(suspect_bias)
        mode = str(selective_mode)
        if mode not in SELECTIVE_MODES:
            raise ValueError(
                f"selective_mode must be one of {SELECTIVE_MODES}, got {mode!r}"
            )
        self.selective_mode = mode
        self.selective_alpha_max = float(selective_alpha_max)
        self.risk_head = None
        if mode in ("risk_only", "selective_correction"):
            self.risk_head = QueryRiskHead(embed_dim, hidden_dim=risk_hidden_dim)
        self.decision_enabled = bool(decision_enabled)
        self.decision_mode = parse_decision_mode(decision_mode)
        if self.decision_mode == "adaptive_learnable" and not self.decision_enabled:
            raise ValueError(
                "DECISION_SELECT.MODE=adaptive_learnable requires ENABLED=True."
            )
        self.alpd = (
            AdaptiveLearnableParetoDecision()
            if self.decision_mode == "adaptive_learnable"
            else None
        )
        self._alpd_prev = None
        self.alpd_train_stats = {
            "steps": 0,
            "grad_norm_sum": 0.0,
            "update_abs_sum": 0.0,
            "last_grad_norm": 0.0,
            "last_update_abs": 0.0,
        }
        self.decision_pareto = bool(decision_pareto)
        self.decision_candidates = parse_decision_candidates(decision_candidates)
        self.decision_w_obs = float(decision_w_obs)
        self.decision_w_id = float(decision_w_id)
        self.decision_w_cost = float(decision_w_cost)
        self.decision_min_obs_gain = float(decision_min_obs_gain)
        self.decision_max_id_risk = float(decision_max_id_risk)
        self.decision_occ_thresh = float(decision_occ_thresh)
        self.decision_diagnostics = bool(decision_diagnostics)
        self.decision_diag = (
            DecisionDiagnostics(
                self.decision_candidates,
                (self.decision_w_obs, self.decision_w_id, self.decision_w_cost),
            )
            if self.decision_diagnostics
            else None
        )
        self.residual_diagnostics = bool(residual_diagnostics)
        self.residual_diag = ResidualAmplitudeDiagnostics() if self.residual_diagnostics else None
        self.amplitude_multiplier = float(amplitude_multiplier)
        if self.amplitude_multiplier < 0.0 or not math.isfinite(self.amplitude_multiplier):
            raise ValueError(
                f"AMPLITUDE_MULTIPLIER must be a finite non-negative number, "
                f"got {self.amplitude_multiplier}"
            )
        self._amp_scratch = None
        self._hist_query = None
        self.last_lambda = None
        self.last_decision = None
        self.vis_reliability_gate = None

        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        # Names must not be q_proj/k_proj/v_proj/o_proj: fused_qkv scans those.
        self.query_proj = nn.Linear(embed_dim, embed_dim)
        self.key_proj = nn.Linear(embed_dim, embed_dim)
        self.value_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.gate = nn.Linear(2, 1)
        # Ones, not zeros: a zero scale blocks ``du`` and leaves the observer
        # without a gradient at the identity-safe ``out_proj`` init.
        self.inject_gamma = nn.Parameter(torch.ones(embed_dim))
        self.reflect_gamma = nn.Parameter(torch.ones(embed_dim))
        self.register_buffer(
            "gate_feature_id",
            torch.tensor(GATE_FEATURE_ID, dtype=torch.long),
            persistent=True,
        )

        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, float(suspect_bias))

        self._load_prefix = ""
        self._missing_all = False
        self._reset_residual_gate = False
        self._untagged_gate_loaded = False
        self.load_report = None
        self.last_risk = None
        self.last_alpha = None
        self.reset_correction_stats()
        self.register_load_state_dict_post_hook(self._keep_init_if_absent)

    def clear(self) -> None:
        """Drop per-video caches. Risk head weights are unchanged."""
        self.last_risk = None
        self.last_alpha = None
        self.last_lambda = None
        self.last_decision = None
        self._hist_query = None
        self._amp_scratch = None
        return

    def reset_correction_stats(self) -> None:
        pick = {f"{c:g}": 0 for c in self.decision_candidates}
        self.correction_stats = {
            "n": 0,
            "alpha_sum": 0.0,
            "alpha_abs_sum": 0.0,
            "near_zero": 0,
            "risk_sum": 0.0,
            "risk_n": 0,
            "lambda_sum": 0.0,
            "lambda_zero": 0,
            "lambda_n": 0,
            "pick": pick,
            "cand_before": 0,
            "cand_after_pareto": 0,
            "gain_sum": 0.0,
            "id_sum": 0.0,
            "cost_sum": 0.0,
            "metric_n": 0,
            "decide_ms": 0.0,
            "decide_calls": 0,
            "no_hist": 0,
            "background": 0,
            "fallback": 0,
            "feasible_final": 0,
            "residual_l2_sum": 0.0,
            "residual_n": 0,
            "rel_sum": 0.0,
            "rel_n": 0,
            "gain_k_sum": {},
            "cost_k_sum": {},
            "feas_k_sum": {},
            "util_k_sum": {},
            "pareto_k_sum": {},
            "sel_k_sum": {},
            "value_slot_n": 0,
            "mode_pick": {"NONE": 0, "VIS": 0, "HIST": 0, "BOTH": 0},
            "sel_gain_sum": 0.0,
            "sel_cost_sum": 0.0,
            "sel_util_sum": 0.0,
            "suspect_sum": 0.0,
            "util_mode_sum": {"NONE": 0.0, "VIS": 0.0, "HIST": 0.0, "BOTH": 0.0},
            "util_mode_n": {"NONE": 0, "VIS": 0, "HIST": 0, "BOTH": 0},
            "cand_meta": [],
            "score_mode": None,
            "utility_mu": None,
        }
        if self.decision_diag is not None:
            self.decision_diag.reset()
        if self.residual_diag is not None:
            self.residual_diag.reset()
        self._amp_scratch = None

    def risk_parameter_count(self) -> int:
        if self.risk_head is None:
            return 0
        return sum(p.numel() for p in self.risk_head.parameters())

    def alpd_parameter_count(self) -> int:
        if self.alpd is None:
            return 0
        return sum(p.numel() for p in self.alpd.parameters())

    def accumulate_alpd_step_stats(self) -> None:
        """Record ALPD grad norm and update size. Does not change tensors."""
        if self.alpd is None:
            return
        grad_sq = 0.0
        update_abs = 0.0
        snapshot = []
        for param in self.alpd.parameters():
            current = param.detach().float().cpu()
            snapshot.append(current)
            if param.grad is not None:
                grad_sq += float(param.grad.detach().float().pow(2).sum().item())
        if self._alpd_prev is not None:
            for prev, current in zip(self._alpd_prev, snapshot):
                update_abs += float((current - prev).abs().sum().item())
        grad_norm = math.sqrt(grad_sq)
        stats = self.alpd_train_stats
        stats["steps"] += 1
        stats["grad_norm_sum"] += grad_norm
        stats["update_abs_sum"] += update_abs
        stats["last_grad_norm"] = grad_norm
        stats["last_update_abs"] = update_abs
        self._alpd_prev = snapshot

    def _compatible(self, z_pred: torch.Tensor, vis_tokens: torch.Tensor) -> bool:
        if z_pred.dim() != 3 or vis_tokens.dim() != 3:
            return False
        return (
            z_pred.shape[0] == vis_tokens.shape[0]
            and z_pred.shape[-1] == vis_tokens.shape[-1] == self.embed_dim
            and z_pred.shape[-1] == self.num_heads * self.head_dim
        )

    def observe(
        self,
        z_pred: torch.Tensor,
        vis_tokens: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Read current-frame tokens with ``z_pred`` as queries.

        Attention uses ``LN(z_pred)`` / ``LN(vis)``. The output is additive on
        the raw residual-stream Query: ``y_t = z_pred + out_proj(attn v)``.
        ``y_t - z_pred`` is therefore the visual readout update, not an
        independent predicted-vs-observed state error.
        Returns ``(y_t, attn_entropy)``.
        """
        q = self.norm_q(z_pred)
        kv = self.norm_kv(vis_tokens)
        batch, num_q, _ = q.shape
        num_kv = kv.shape[1]
        heads = self.num_heads
        head_dim = self.head_dim
        scale = head_dim ** -0.5

        qh = self.query_proj(q).view(batch, num_q, heads, head_dim).transpose(1, 2)
        kh = self.key_proj(kv).view(batch, num_kv, heads, head_dim).transpose(1, 2)
        vh = self.value_proj(kv).view(batch, num_kv, heads, head_dim).transpose(1, 2)
        logits = torch.matmul(qh.float(), kh.float().transpose(-2, -1)) * scale
        if key_padding_mask is not None:
            pad = key_padding_mask.bool()
            logits = logits.masked_fill(pad[:, None, None, :], torch.finfo(logits.dtype).min)
            logits = logits.masked_fill((~pad).sum(dim=-1).eq(0)[:, None, None, None], 0.0)
        attn = torch.softmax(logits, dim=-1)
        readout = torch.matmul(attn.to(dtype=vh.dtype), vh)
        readout = readout.transpose(1, 2).contiguous().view(batch, num_q, -1)
        obs_delta = self.out_proj(readout)
        y_t = z_pred + obs_delta
        if self.residual_diag is not None:
            self._amp_scratch = {
                "z": z_pred.detach(),
                "readout": readout.detach(),
                "obs_delta": obs_delta.detach(),
                "y": y_t.detach(),
            }
        entropy = _normalized_attention_entropy(attn, key_padding_mask)
        return y_t, entropy.to(dtype=z_pred.dtype)

    def suspect(
        self,
        z_pred: torch.Tensor,
        y_t: torch.Tensor,
        occupancy: Optional[torch.Tensor] = None,
        attn_entropy: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per-slot occupancy/entropy gate ``s_t`` and ``u_t = LN(y-z)``.

        ``y - z`` is the visual readout update from ``observe``. ``u_t`` is its
        direction. ``s_t`` does not read that residual; it is a linear gate on
        detached occupancy and attention entropy.
        """
        delta = y_t - z_pred
        u_t = F.layer_norm(delta.float(), (delta.shape[-1],)).to(dtype=z_pred.dtype)

        if attn_entropy is None:
            raise ValueError("suspect requires attn_entropy from observe.")
        if attn_entropy.shape[:2] != z_pred.shape[:2] or attn_entropy.shape[-1] != 1:
            raise ValueError(
                "attn_entropy must be [B, Q, 1] matching z_pred, "
                f"got {tuple(attn_entropy.shape)} vs {tuple(z_pred.shape)}"
            )

        if occupancy is None:
            occupancy = torch.ones(
                z_pred.shape[0],
                z_pred.shape[1],
                1,
                device=z_pred.device,
                dtype=z_pred.dtype,
            )
        elif occupancy.shape[:2] != z_pred.shape[:2] or occupancy.shape[-1] != 1:
            raise ValueError(
                "occupancy must be [B, Q, 1] matching z_pred, "
                f"got {tuple(occupancy.shape)} vs {tuple(z_pred.shape)}"
            )

        occ = occupancy.detach().to(dtype=z_pred.dtype)
        features = torch.cat((occ, attn_entropy.to(dtype=z_pred.dtype)), dim=-1)
        s_pre = torch.sigmoid(self.gate(features)).to(dtype=z_pred.dtype)
        s_t = s_pre * occ if self.occupancy_gate else s_pre
        if self.residual_diag is not None:
            scratch = self._amp_scratch if isinstance(self._amp_scratch, dict) else {}
            scratch.update(
                {
                    "raw_delta": delta.detach(),
                    "u": u_t.detach(),
                    "s_pre_occ": s_pre.detach(),
                    "s": s_t.detach(),
                    "occ": occ.detach(),
                }
            )
            self._amp_scratch = scratch
        return s_t, u_t

    def predict_risk(
        self,
        z_pred: torch.Tensor,
        u_t: torch.Tensor,
        occupancy: torch.Tensor,
        attn_entropy: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """``r_hat = sigmoid(f_theta(x_t))``. None in baseline mode."""
        if self.risk_head is None:
            self.last_risk = None
            return None
        # Detach inputs so L_risk trains the head, not the observer.
        risk = self.risk_head(
            z_pred.detach(),
            u_t.detach(),
            occupancy.detach(),
            attn_entropy.detach(),
        )
        self.last_risk = risk
        return risk

    def correction_amplitude(
        self,
        s_t: torch.Tensor,
        risk: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Existing suspect gate, optionally multiplied by predicted risk.

        Visual support ``s_t`` is the occupancy/entropy gate already produced
        by ``suspect``. No extra similarity formula is introduced.
        """
        if self.selective_mode == "selective_correction" and risk is not None:
            return s_t * risk * self.selective_alpha_max
        return s_t

    def compute_correction_delta(
        self,
        s_t: torch.Tensor,
        u_t: torch.Tensor,
        scale: torch.Tensor,
        risk: Optional[torch.Tensor] = None,
        apply_amplitude_multiplier: bool = False,
    ) -> torch.Tensor:
        """Residual candidate ``amp * scale * u_t``. Does not change a query."""
        amp = self.correction_amplitude(s_t, risk)
        delta = amp * scale * u_t
        if apply_amplitude_multiplier and self.amplitude_multiplier != 1.0:
            delta = delta * delta.new_tensor(self.amplitude_multiplier)
            if not torch.isfinite(delta).all():
                raise RuntimeError(
                    "Non-finite residual after AMPLITUDE_MULTIPLIER="
                    f"{self.amplitude_multiplier}"
                )
        return delta

    def apply_correction(
        self,
        base: torch.Tensor,
        delta: torch.Tensor,
        lambda_sel: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply ``lambda * delta``. ``lambda = 0`` leaves a zero update."""
        if base.shape != delta.shape:
            raise ValueError(
                "base and delta must share shape, "
                f"got base={tuple(base.shape)} delta={tuple(delta.shape)}"
            )
        if lambda_sel is None:
            lam = base.new_ones(base.shape[0], base.shape[1], 1)
        else:
            if lambda_sel.shape[:2] != base.shape[:2]:
                raise ValueError(
                    "lambda_sel must match [B, Q], "
                    f"got {tuple(lambda_sel.shape)} vs {tuple(base.shape)}"
                )
            lam = lambda_sel.to(device=base.device, dtype=base.dtype)
            if lam.dim() == 2:
                lam = lam.unsqueeze(-1)
            lam = lam.clamp(0.0, 1.0)
        residual = lam * delta
        self.last_lambda = lambda_sel
        self.last_alpha = lam
        self._record_correction_stats(lam, None)
        self._record_applied_lambda(lam)
        self._record_residual_norm(residual, base=base)
        return base + residual

    def _apply_residual(
        self,
        base: torch.Tensor,
        s_t: torch.Tensor,
        u_t: torch.Tensor,
        scale: torch.Tensor,
        risk: Optional[torch.Tensor] = None,
        lambda_sel: Optional[torch.Tensor] = None,
        apply_amplitude_multiplier: bool = False,
    ) -> torch.Tensor:
        amp = self.correction_amplitude(s_t, risk)
        delta = amp * scale * u_t
        if lambda_sel is None:
            applied = amp
            residual = delta
        else:
            if lambda_sel.shape[:2] != base.shape[:2]:
                raise ValueError(
                    "lambda_sel must match [B, Q], "
                    f"got {tuple(lambda_sel.shape)} vs {tuple(base.shape)}"
                )
            lam = lambda_sel.to(device=base.device, dtype=base.dtype)
            if lam.dim() == 2:
                lam = lam.unsqueeze(-1)
            lam = lam.clamp(0.0, 1.0)
            applied = lam * amp
            residual = lam * delta
        if apply_amplitude_multiplier and self.amplitude_multiplier != 1.0:
            residual = residual * residual.new_tensor(self.amplitude_multiplier)
            if not torch.isfinite(residual).all():
                raise RuntimeError(
                    "Non-finite residual after AMPLITUDE_MULTIPLIER="
                    f"{self.amplitude_multiplier}"
                )
        self.last_alpha = applied
        self.last_lambda = lambda_sel
        self._record_correction_stats(applied, risk)
        self._record_residual_norm(residual)
        out = base + residual
        if self.residual_diag is not None:
            self._record_residual_amplitude(
                base, residual, out, amp, scale, u_t, lambda_sel, lam=None if lambda_sel is None else lam
            )
        return out

    def _record_residual_amplitude(
        self,
        base: torch.Tensor,
        residual: torch.Tensor,
        out: torch.Tensor,
        amp: torch.Tensor,
        scale: torch.Tensor,
        u_t: torch.Tensor,
        lambda_sel: Optional[torch.Tensor],
        lam: Optional[torch.Tensor],
    ) -> None:
        if self.residual_diag is None:
            return
        scratch = self._amp_scratch if isinstance(self._amp_scratch, dict) else {}
        scaled_u = scale * u_t
        gated = amp * scaled_u
        if lam is None:
            if lambda_sel is None:
                lam = amp.new_ones(amp.shape[0], amp.shape[1], 1)
            else:
                lam = lambda_sel
                if lam.dim() == 2:
                    lam = lam.unsqueeze(-1)
        occ = scratch.get("occ")
        if occ is None:
            occ = amp.new_ones(amp.shape[0], amp.shape[1], 1)
        occupied = occ.reshape(*occ.shape[:2]) >= float(self.decision_occ_thresh)
        site = getattr(self, "_residual_site", "inject")
        payload = {
            "z": base,
            "u": u_t,
            "scaled_u": scaled_u,
            "gated": gated,
            "applied": residual,
            "z_corrected": out,
            "s": scratch.get("s", amp),
            "occ": occ,
            "amp": amp,
            "lambda": lam.detach() if torch.is_tensor(lam) else amp.new_ones(amp.shape[0], amp.shape[1], 1),
        }
        if "readout" in scratch:
            payload["readout"] = scratch["readout"]
        if "obs_delta" in scratch:
            payload["obs_delta"] = scratch["obs_delta"]
        elif "raw_delta" in scratch:
            payload["obs_delta"] = scratch["raw_delta"]
        if "s_pre_occ" in scratch:
            payload["s_pre_occ"] = scratch["s_pre_occ"]
        payload["cosine"] = _cosine_align(base, out)
        self.residual_diag.update(site, payload, occupied)

    def decide_lambda(
        self,
        z_pred: torch.Tensor,
        y_t: torch.Tensor,
        s_t: torch.Tensor,
        u_t: torch.Tensor,
        occupancy: torch.Tensor,
        scale: torch.Tensor,
        risk: Optional[torch.Tensor] = None,
        attn_entropy: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Select ``lambda`` for the already-formed residual."""
        if not self.decision_enabled:
            ones = z_pred.new_ones(z_pred.shape[0], z_pred.shape[1], 1)
            self.last_lambda = ones
            return ones
        started = time.perf_counter()
        with torch.no_grad():
            amp = self.correction_amplitude(s_t, risk)
            delta = amp * scale * u_t
            cand = torch.tensor(
                self.decision_candidates,
                device=z_pred.device,
                dtype=z_pred.dtype,
            )
            eval_kwargs = dict(
                pareto_enabled=self.decision_pareto,
                w_obs=self.decision_w_obs,
                w_id=self.decision_w_id,
                w_cost=self.decision_w_cost,
                min_obs_gain=self.decision_min_obs_gain,
                max_id_risk=self.decision_max_id_risk,
                occ_thresh=self.decision_occ_thresh,
            )
            if self.decision_mode == "manual":
                lambda_sel, aux = select_discrete_lambda(
                    z_pred,
                    y_t,
                    delta,
                    occupancy,
                    self._hist_query,
                    cand,
                    **eval_kwargs,
                )
            else:
                aux = evaluate_decision_candidates(
                    z_pred,
                    y_t,
                    delta,
                    occupancy,
                    self._hist_query,
                    cand,
                    **eval_kwargs,
                )
        if self.decision_mode == "adaptive_learnable":
            if self.alpd is None:
                raise RuntimeError(
                    "MODE=adaptive_learnable constructed no ALPD module."
                )
            with torch.no_grad():
                residual_t = observation_residual(z_pred, y_t)
            lambda_sel, aux = self.alpd.choose(
                aux,
                cand,
                occupancy,
                residual_t,
                attn_entropy,
                training=bool(self.training),
            )
        elapsed = (time.perf_counter() - started) * 1000.0
        self.last_decision = aux
        self.last_lambda = lambda_sel
        self._record_decision_stats(aux, elapsed)
        if self.decision_diag is not None:
            self.decision_diag.update(
                aux,
                cand,
                w_obs=self.decision_w_obs,
                w_id=self.decision_w_id,
                w_cost=self.decision_w_cost,
                min_obs_gain=self.decision_min_obs_gain,
                max_id_risk=self.decision_max_id_risk,
                occ_thresh=self.decision_occ_thresh,
                entropy=attn_entropy,
                pareto_enabled=self.decision_pareto,
            )
        self._hist_query = z_pred.detach()
        return lambda_sel

    def _record_decision_stats(self, aux: dict, elapsed_ms: float) -> None:
        with torch.no_grad():
            lam = aux["lambda"].detach().float().reshape(-1)
            pick = aux["pick"].detach().reshape(-1)
            n = int(lam.numel())
            stats = self.correction_stats
            stats["lambda_n"] += n
            stats["lambda_sum"] += float(lam.sum().item())
            stats["lambda_zero"] += int((lam.abs() < NEAR_ZERO_ALPHA).sum().item())
            stats["decide_ms"] += float(elapsed_ms)
            stats["decide_calls"] += 1
            if not aux["has_hist"]:
                stats["no_hist"] += n
            stats["background"] += int((~aux["occupied"]).sum().item())
            stats["fallback"] += int(aux["all_bad"].sum().item())
            stats["feasible_final"] += int(aux["feasible"].sum().item())
            k = len(self.decision_candidates)
            stats["cand_before"] += n * k
            if self.decision_pareto:
                stats["cand_after_pareto"] += int(aux["nondominated"].sum().item())
            else:
                stats["cand_after_pareto"] += n * k
            for i, cand in enumerate(self.decision_candidates):
                key = f"{cand:g}"
                stats["pick"][key] = stats["pick"].get(key, 0) + int((pick == i).sum().item())
            chosen = pick.view(1, *aux["pick"].shape)
            gather_idx = chosen.unsqueeze(-1)
            gain_ch = aux["gain"].gather(0, gather_idx).reshape(-1)
            id_ch = aux["id_risk"].gather(0, gather_idx).reshape(-1)
            cost_ch = aux["cost"].gather(0, gather_idx).reshape(-1)
            stats["gain_sum"] += float(gain_ch.sum().item())
            stats["id_sum"] += float(id_ch.sum().item())
            stats["cost_sum"] += float(cost_ch.sum().item())
            stats["metric_n"] += n

    def _record_applied_lambda(self, lam: torch.Tensor) -> None:
        """Record the lambda actually written into Query, not ALPD diagnostics."""
        with torch.no_grad():
            flat = lam.detach().float().reshape(-1)
            stats = self.correction_stats
            stats["lambda_n"] += int(flat.numel())
            stats["lambda_sum"] += float(flat.sum().item())
            stats["lambda_zero"] += int((flat.abs() < 1e-6).sum().item())
            pick = stats.get("pick")
            if isinstance(pick, dict) and pick:
                assigned = torch.zeros_like(flat, dtype=torch.bool)
                for key in pick:
                    value = float(key)
                    hit = (flat - value).abs() < 1e-4
                    pick[key] += int(hit.sum().item())
                    assigned = assigned | hit
                if bool((~assigned).any()):
                    stats["fallback"] += int((~assigned).sum().item())

    def _record_correction_stats(
        self, amp: torch.Tensor, risk: Optional[torch.Tensor]
    ) -> None:
        with torch.no_grad():
            flat = amp.detach().float().reshape(-1)
            self.correction_stats["n"] += int(flat.numel())
            self.correction_stats["alpha_sum"] += float(flat.sum().item())
            self.correction_stats["alpha_abs_sum"] += float(flat.abs().sum().item())
            self.correction_stats["near_zero"] += int(
                (flat.abs() < NEAR_ZERO_ALPHA).sum().item()
            )
            if risk is not None:
                rflat = risk.detach().float().reshape(-1)
                self.correction_stats["risk_sum"] += float(rflat.sum().item())
                self.correction_stats["risk_n"] += int(rflat.numel())

    def _record_residual_norm(
        self, residual: torch.Tensor, base: Optional[torch.Tensor] = None
    ) -> None:
        with torch.no_grad():
            norms = residual.detach().float().norm(dim=-1).reshape(-1)
            self.correction_stats["residual_l2_sum"] += float(norms.sum().item())
            self.correction_stats["residual_n"] += int(norms.numel())
            if base is not None and base.shape == residual.shape:
                base_n = base.detach().float().norm(dim=-1).reshape(-1)
                rel = norms / (base_n + 1e-6)
                self.correction_stats["rel_sum"] += float(rel.sum().item())
                self.correction_stats["rel_n"] += int(rel.numel())

    def record_adaptive_pareto_stats(
        self,
        predicted_gain: torch.Tensor,
        cost: torch.Tensor,
        aux: dict,
    ) -> None:
        """Eval/train counters for predicted gain, cost, and Pareto feasibility."""
        with torch.no_grad():
            gain = predicted_gain.detach().float()
            cost_f = cost.detach().float()
            feas = aux.get("feasible")
            nd = aux.get("nondominated")
            cand = aux.get("candidates")
            utility = aux.get("utility")
            pick = aux.get("pick")
            mode_cat = aux.get("joint_mode")
            lam_cat = aux.get("joint_lambda")
            alpha_cat = aux.get("joint_alpha")
            s_t = aux.get("suspicion")
            k = int(gain.shape[0])
            n_slot = int(gain[0].numel()) if k else 0
            stats = self.correction_stats
            stats["value_slot_n"] += n_slot
            if aux.get("score_mode") is not None:
                stats["score_mode"] = str(aux.get("score_mode"))
            if aux.get("utility_mu") is not None:
                stats["utility_mu"] = float(aux.get("utility_mu"))
            mode_names = ("NONE", "VIS", "HIST", "BOTH")
            if mode_cat is not None:
                keys = []
                lam_list = (
                    lam_cat.detach().float().reshape(-1).tolist()
                    if lam_cat is not None
                    else [0.0] * k
                )
                alpha_list = (
                    alpha_cat.detach().float().reshape(-1).tolist()
                    if alpha_cat is not None
                    else [0.0] * k
                )
                mode_list = mode_cat.detach().reshape(-1).tolist()
                for i in range(k):
                    mode_i = int(mode_list[i])
                    name = mode_names[mode_i] if 0 <= mode_i < len(mode_names) else str(mode_i)
                    keys.append(f"{name}:{float(lam_list[i]):g}:{float(alpha_list[i]):g}")
            elif cand is None:
                keys = [str(i) for i in range(k)]
            else:
                keys = [f"{float(v):g}" for v in cand.detach().float().reshape(-1).tolist()]
            if not stats["cand_meta"] and k:
                meta = []
                for i in range(k):
                    mode_i = 0
                    if mode_cat is not None:
                        mode_i = int(mode_cat.detach().reshape(-1)[i].item())
                    lam_i = 0.0
                    alpha_i = 0.0
                    if lam_cat is not None:
                        lam_i = float(lam_cat.detach().reshape(-1)[i].item())
                    if alpha_cat is not None:
                        alpha_i = float(alpha_cat.detach().reshape(-1)[i].item())
                    name = mode_names[mode_i] if 0 <= mode_i < len(mode_names) else str(mode_i)
                    meta.append(
                        {
                            "index": i,
                            "key": keys[i],
                            "mode": name,
                            "lambda": lam_i,
                            "alpha": alpha_i,
                        }
                    )
                stats["cand_meta"] = meta
            util_f = None if utility is None else utility.detach().float()
            if util_f is None:
                util_f = gain.new_zeros(gain.shape)
            nd_f = None if nd is None else nd.detach().float()
            for i, key in enumerate(keys):
                stats["gain_k_sum"][key] = stats["gain_k_sum"].get(key, 0.0) + float(
                    gain[i].sum().item()
                )
                stats["cost_k_sum"][key] = stats["cost_k_sum"].get(key, 0.0) + float(
                    cost_f[i].sum().item()
                )
                stats["util_k_sum"][key] = stats["util_k_sum"].get(key, 0.0) + float(
                    util_f[i].sum().item()
                )
                if feas is not None:
                    stats["feas_k_sum"][key] = stats["feas_k_sum"].get(key, 0.0) + float(
                        feas[i].detach().float().sum().item()
                    )
                if nd_f is not None:
                    stats["pareto_k_sum"][key] = stats["pareto_k_sum"].get(key, 0.0) + float(
                        nd_f[i].sum().item()
                    )
                mode_i = 0
                if mode_cat is not None:
                    mode_i = int(mode_cat.detach().reshape(-1)[i].item())
                name = mode_names[mode_i] if 0 <= mode_i < len(mode_names) else "NONE"
                stats["util_mode_sum"][name] = stats["util_mode_sum"].get(name, 0.0) + float(
                    util_f[i].sum().item()
                )
                stats["util_mode_n"][name] = stats["util_mode_n"].get(name, 0) + n_slot
            if pick is not None and n_slot:
                pick_i = pick.detach().reshape(-1)
                for idx in pick_i.tolist():
                    key = keys[int(idx)] if 0 <= int(idx) < len(keys) else keys[0]
                    stats["sel_k_sum"][key] = stats["sel_k_sum"].get(key, 0) + 1
                pick_b = pick.detach().long().clamp(0, k - 1)
                gather = pick_b.unsqueeze(0)
                sel_gain = gain.gather(0, gather).reshape(-1)
                sel_cost = cost_f.gather(0, gather).reshape(-1)
                sel_util = util_f.gather(0, gather).reshape(-1)
                stats["sel_gain_sum"] += float(sel_gain.sum().item())
                stats["sel_cost_sum"] += float(sel_cost.sum().item())
                stats["sel_util_sum"] += float(sel_util.sum().item())
                if mode_cat is not None:
                    mode_sel = mode_cat.detach().reshape(-1)[pick_i.clamp(0, k - 1)]
                    for m in mode_sel.tolist():
                        name = mode_names[int(m)] if 0 <= int(m) < len(mode_names) else "NONE"
                        stats["mode_pick"][name] = stats["mode_pick"].get(name, 0) + 1
            if s_t is not None:
                s_flat = s_t.detach().float().reshape(-1)
                stats["suspect_sum"] += float(s_flat.sum().item())

    def inject(
        self,
        z_pred: torch.Tensor,
        s_t: torch.Tensor,
        u_t: torch.Tensor,
        risk: Optional[torch.Tensor] = None,
        y_t: Optional[torch.Tensor] = None,
        occupancy: Optional[torch.Tensor] = None,
        lambda_sel: Optional[torch.Tensor] = None,
        attn_entropy: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """ECBF v1 decoder-entry residual: ``q_in = z_pred + s ⊙ u``.

        ``z_pred`` is the memory guess. ``u_t = 0`` or ``s_t = 0`` keeps it.
        Does not substitute QueryStateCorrector ``z_hat``.
        """
        scale = self.residual_scale * self.inject_gamma
        if lambda_sel is None and self.decision_enabled:
            if y_t is None or occupancy is None:
                lambda_sel = z_pred.new_zeros(z_pred.shape[0], z_pred.shape[1], 1)
                self.last_lambda = lambda_sel
            else:
                lambda_sel = self.decide_lambda(
                    z_pred, y_t, s_t, u_t, occupancy, scale, risk,
                    attn_entropy=attn_entropy,
                )
        self._residual_site = "inject"
        return self._apply_residual(
            z_pred, s_t, u_t, scale, risk, lambda_sel=lambda_sel
        )

    def reflect(
        self,
        q_trk: torch.Tensor,
        s_t: torch.Tensor,
        u_t: torch.Tensor,
        risk: Optional[torch.Tensor] = None,
        lambda_sel: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Retired Stage-C write. Official adaptive_pareto must not call this."""
        self._residual_site = "reflect"
        return self._apply_residual(
            q_trk,
            s_t,
            u_t,
            self.k_value * self.reflect_gamma,
            risk,
            lambda_sel=lambda_sel,
            apply_amplitude_multiplier=True,
        )

    def occupancy_from_logits(self, class_logits: torch.Tensor) -> torch.Tensor:
        """``1 - P(no-object)``. No-object is the last class of the REVIS head."""
        no_object = class_logits.float().softmax(dim=-1)[..., -1:]
        return (1.0 - no_object).to(dtype=class_logits.dtype)

    def _reset_gate_identity(self) -> None:
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, self.suspect_bias)
        self.gate_feature_id.fill_(GATE_FEATURE_ID)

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
        self._load_prefix = prefix
        own = {prefix + key for key in self.state_dict().keys()}
        present = [key for key in own if key in state_dict]
        self._missing_all = not present
        self._reset_residual_gate = False
        self._untagged_gate_loaded = False
        self._incompatible_gate_id = None
        self.load_report = {
            "prefix": prefix,
            "strict": bool(strict),
            "checkpoint_keys": sorted(present),
            "action": "pending",
        }

        version_key = prefix + "gate_feature_id"
        gate_w = prefix + "gate.weight"
        gate_b = prefix + "gate.bias"
        ckpt_id = None
        if version_key in state_dict:
            raw = state_dict[version_key]
            ckpt_id = int(raw.item() if torch.is_tensor(raw) else raw)
        self.load_report["checkpoint_gate_feature_id"] = ckpt_id
        self.load_report["code_gate_feature_id"] = int(GATE_FEATURE_ID)

        if gate_w in state_dict:
            weight = state_dict[gate_w]
            if not torch.is_tensor(weight):
                raise RuntimeError(f"{gate_w} is not a tensor.")
            expected = tuple(self.gate.weight.shape)
            got = tuple(weight.shape)
            self.load_report["checkpoint_gate_weight"] = got
            if got != expected:
                raise RuntimeError(
                    "QueryStateReflector gate.weight shape is incompatible: "
                    f"checkpoint {got} vs module {expected}. "
                    "Refusing to map these tensors."
                )
        if gate_b in state_dict:
            bias = state_dict[gate_b]
            if torch.is_tensor(bias):
                expected_b = tuple(self.gate.bias.shape)
                got_b = tuple(bias.shape)
                self.load_report["checkpoint_gate_bias"] = got_b
                if got_b != expected_b:
                    raise RuntimeError(
                        "QueryStateReflector gate.bias shape is incompatible: "
                        f"checkpoint {got_b} vs module {expected_b}."
                    )

        if (not self._missing_all) and ckpt_id is not None and ckpt_id != GATE_FEATURE_ID:
            self._reset_residual_gate = True
            self._incompatible_gate_id = ckpt_id
            state_dict.pop(gate_w, None)
            state_dict.pop(gate_b, None)
            state_dict.pop(version_key, None)
        elif (not self._missing_all) and ckpt_id is None and gate_w in state_dict:
            # Stage C occupancy/entropy weights predate the version buffer.
            self._untagged_gate_loaded = True

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    @staticmethod
    def _drop_missing_risk_head(module, incompatible_keys, report) -> None:
        prefix = getattr(module, "_load_prefix", "")
        risk_keys = {
            prefix + key
            for key in module.state_dict().keys()
            if key.startswith("risk_head.")
        }
        if not risk_keys:
            leftover_risk = [
                key
                for key in incompatible_keys.unexpected_keys
                if key.startswith(prefix + "risk_head.")
            ]
            if leftover_risk:
                report["unexpected_risk_head"] = leftover_risk
                logger.warning(
                    "QueryStateReflector: checkpoint has risk_head tensors but "
                    "MODE=baseline constructed no risk head. Unexpected keys "
                    "are kept visible: %s",
                    leftover_risk[:8],
                )
            return
        missing_risk = [key for key in incompatible_keys.missing_keys if key in risk_keys]
        if not missing_risk:
            return
        incompatible_keys.missing_keys[:] = [
            key for key in incompatible_keys.missing_keys if key not in risk_keys
        ]
        report["missing_risk_head_kept_init"] = missing_risk
        logger.info(
            "QueryStateReflector: checkpoint is missing %d risk_head tensors; "
            "kept constructor init. Example: %s",
            len(missing_risk),
            ", ".join(missing_risk[:8]),
        )

    @staticmethod
    def _drop_alpd_keys(module, incompatible_keys, report) -> None:
        prefix = getattr(module, "_load_prefix", "")
        alpd_keys = {
            prefix + key
            for key in module.state_dict().keys()
            if key.startswith(ALPD_NAME + ".")
        }
        unexpected_scorer = [
            key
            for key in incompatible_keys.unexpected_keys
            if key.startswith(prefix + ALPD_NAME + ".")
            or key.startswith(prefix + LEGACY_LPD_NAME + ".")
        ]
        if unexpected_scorer:
            drop = set(unexpected_scorer)
            incompatible_keys.unexpected_keys[:] = [
                key for key in incompatible_keys.unexpected_keys if key not in drop
            ]
            legacy = [
                key
                for key in unexpected_scorer
                if key.startswith(prefix + LEGACY_LPD_NAME + ".")
            ]
            current = [
                key
                for key in unexpected_scorer
                if key.startswith(prefix + ALPD_NAME + ".")
            ]
            if current:
                report["unexpected_alpd_ignored"] = current
            if legacy:
                report["unexpected_lpd_ignored"] = legacy
            logger.info(
                "QueryStateReflector: checkpoint has decision-scorer tensors "
                "but MODE=%s does not use them. Ignored %d keys. Example: %s",
                getattr(module, "decision_mode", "manual"),
                len(unexpected_scorer),
                ", ".join(unexpected_scorer[:8]),
            )
        if not alpd_keys:
            return
        missing_alpd = [key for key in incompatible_keys.missing_keys if key in alpd_keys]
        if not missing_alpd:
            return
        incompatible_keys.missing_keys[:] = [
            key for key in incompatible_keys.missing_keys if key not in alpd_keys
        ]
        report["missing_alpd_kept_init"] = missing_alpd
        logger.info(
            "QueryStateReflector: checkpoint is missing %d ALPD tensors; "
            "kept constructor init. Example: %s",
            len(missing_alpd),
            ", ".join(missing_alpd[:8]),
        )

    @staticmethod
    def _drop_missing_value_estimator(module, incompatible_keys, report) -> None:
        prefix = getattr(module, "_load_prefix", "")
        value_keys = {
            prefix + key
            for key in module.state_dict().keys()
            if key.startswith("value_estimator.")
        }
        if not value_keys:
            leftover = [
                key
                for key in incompatible_keys.unexpected_keys
                if key.startswith(prefix + "value_estimator.")
            ]
            if leftover:
                drop = set(leftover)
                incompatible_keys.unexpected_keys[:] = [
                    key for key in incompatible_keys.unexpected_keys if key not in drop
                ]
                report["unexpected_value_estimator_ignored"] = leftover
            return
        missing = [key for key in incompatible_keys.missing_keys if key in value_keys]
        if not missing:
            return
        incompatible_keys.missing_keys[:] = [
            key for key in incompatible_keys.missing_keys if key not in value_keys
        ]
        estimator = getattr(module, "value_estimator", None)
        schema_report = dict(getattr(estimator, "load_report", {}) or {})
        refused = schema_report.get("action") == "refused_incompatible_schema"
        report["value_estimator_load"] = schema_report
        report["missing_value_estimator_kept_init"] = missing
        if refused:
            logger.warning(
                "QueryStateReflector: value_estimator schema %s is not code "
                "schema %s. Refused %s tensors; kept constructor init. "
                "Other checkpoint tensors still load. IncompatibleKeys will "
                "not list these as missing so the rest of the model can load "
                "strictly. Example: %s",
                schema_report.get("checkpoint_schema"),
                schema_report.get("code_schema"),
                len(missing),
                ", ".join(missing[:8]),
            )
        else:
            logger.info(
                "QueryStateReflector: checkpoint is missing %d value_estimator "
                "tensors; kept constructor init. Example: %s",
                len(missing),
                ", ".join(missing[:8]),
            )

    @staticmethod
    def _drop_vis_reliability_gate_keys(module, incompatible_keys, report) -> None:
        prefix = getattr(module, "_load_prefix", "")
        tag = "vis_reliability_gate."
        gate_keys = {
            prefix + key
            for key in module.state_dict().keys()
            if key.startswith(tag)
        }
        unexpected = [
            key
            for key in incompatible_keys.unexpected_keys
            if key.startswith(prefix + tag)
        ]
        if unexpected:
            drop = set(unexpected)
            incompatible_keys.unexpected_keys[:] = [
                key for key in incompatible_keys.unexpected_keys if key not in drop
            ]
            report["unexpected_vis_reliability_gate_ignored"] = unexpected
            logger.info(
                "QueryStateReflector: ignored %d vis_reliability_gate tensors "
                "from a checkpoint that this config does not use. Example: %s",
                len(unexpected),
                ", ".join(unexpected[:8]),
            )
        if not gate_keys:
            return
        missing = [key for key in incompatible_keys.missing_keys if key in gate_keys]
        if not missing:
            return
        incompatible_keys.missing_keys[:] = [
            key for key in incompatible_keys.missing_keys if key not in gate_keys
        ]
        report["missing_vis_reliability_gate_kept_init"] = missing
        logger.info(
            "QueryStateReflector: checkpoint is missing %d vis_reliability_gate "
            "tensors; kept constructor init. Example: %s",
            len(missing),
            ", ".join(missing[:8]),
        )

    @staticmethod
    def _keep_init_if_absent(module, incompatible_keys) -> None:
        """Handle missing reflector keys without silently remapping semantics."""
        prefix = getattr(module, "_load_prefix", "")
        own = {prefix + key for key in module.state_dict().keys()}
        version_key = prefix + "gate_feature_id"
        report = getattr(module, "load_report", None) or {}

        if getattr(module, "_missing_all", False):
            incompatible_keys.missing_keys[:] = [
                key for key in incompatible_keys.missing_keys if key not in own
            ]
            report["action"] = "keep_identity_init"
            report["missing_keys"] = []
            report["unexpected_keys"] = list(incompatible_keys.unexpected_keys)
            module.load_report = report
            logger.info(
                "QueryStateReflector: checkpoint has no reflector tensors; "
                "kept constructor init (out_proj=0, gate bias=%s).",
                module.suspect_bias,
            )
            return

        if getattr(module, "_reset_residual_gate", False):
            module._reset_gate_identity()
            reset = {
                prefix + "gate.weight",
                prefix + "gate.bias",
                version_key,
            }
            leftover = [key for key in incompatible_keys.missing_keys if key not in reset]
            incompatible_keys.missing_keys[:] = leftover
            QueryStateReflector._drop_missing_risk_head(module, incompatible_keys, report)
            QueryStateReflector._drop_alpd_keys(module, incompatible_keys, report)
            QueryStateReflector._drop_missing_value_estimator(module, incompatible_keys, report)
            QueryStateReflector._drop_vis_reliability_gate_keys(
                module, incompatible_keys, report
            )
            report["action"] = "reject_incompatible_gate_id"
            report["checkpoint_gate_feature_id"] = getattr(module, "_incompatible_gate_id", None)
            report["loaded_gate"] = False
            report["missing_keys"] = list(incompatible_keys.missing_keys)
            report["unexpected_keys"] = list(incompatible_keys.unexpected_keys)
            module.load_report = report
            logger.warning(
                "QueryStateReflector: checkpoint gate_feature_id=%s is not "
                "occupancy/entropy (%s). Did not copy gate.weight/gate.bias; "
                "reset them to identity-safe init. Other reflector keys loaded.",
                getattr(module, "_incompatible_gate_id", None),
                GATE_FEATURE_ID,
            )
            if leftover:
                logger.warning(
                    "QueryStateReflector still missing keys after gate reject: %s",
                    ", ".join(leftover[:16]),
                )
            return

        if version_key in incompatible_keys.missing_keys:
            module.gate_feature_id.fill_(GATE_FEATURE_ID)
            incompatible_keys.missing_keys[:] = [
                key for key in incompatible_keys.missing_keys if key != version_key
            ]
            QueryStateReflector._drop_missing_risk_head(module, incompatible_keys, report)
            QueryStateReflector._drop_alpd_keys(module, incompatible_keys, report)
            QueryStateReflector._drop_missing_value_estimator(module, incompatible_keys, report)
            QueryStateReflector._drop_vis_reliability_gate_keys(
                module, incompatible_keys, report
            )
            report["action"] = (
                "load_untagged_occupancy_entropy_gate"
                if getattr(module, "_untagged_gate_loaded", False)
                else "load_gate_set_missing_feature_id"
            )
            report["loaded_gate"] = True
            report["gate_weight"] = tuple(module.gate.weight.shape)
            report["gate_bias"] = float(module.gate.bias.detach().reshape(-1)[0].item())
            report["missing_keys"] = list(incompatible_keys.missing_keys)
            report["unexpected_keys"] = list(incompatible_keys.unexpected_keys)
            module.load_report = report
            logger.info(
                "QueryStateReflector: loaded gate.weight/bias from an untagged "
                "checkpoint (no gate_feature_id). Treated as occupancy/entropy "
                "id=%s. gate.bias=%.6f weight=%s. missing=%s unexpected=%s",
                GATE_FEATURE_ID,
                report["gate_bias"],
                tuple(module.gate.weight.detach().cpu().view(-1).tolist()),
                report["missing_keys"],
                report["unexpected_keys"],
            )
            return

        QueryStateReflector._drop_missing_risk_head(module, incompatible_keys, report)
        QueryStateReflector._drop_alpd_keys(module, incompatible_keys, report)
        QueryStateReflector._drop_missing_value_estimator(module, incompatible_keys, report)
        QueryStateReflector._drop_vis_reliability_gate_keys(
            module, incompatible_keys, report
        )
        report["action"] = "load_tagged_occupancy_entropy_gate"
        report["loaded_gate"] = True
        report["gate_bias"] = float(module.gate.bias.detach().reshape(-1)[0].item())
        report["missing_keys"] = list(incompatible_keys.missing_keys)
        report["unexpected_keys"] = list(incompatible_keys.unexpected_keys)
        module.load_report = report
        if report["missing_keys"] or report["unexpected_keys"]:
            logger.warning(
                "QueryStateReflector load leftovers missing=%s unexpected=%s",
                report["missing_keys"],
                report["unexpected_keys"],
            )


def apply_query_reflection(
    x_outputs: torch.Tensor,
    reflector: QueryStateReflector,
    states: List[Optional[Tuple[torch.Tensor, torch.Tensor]]],
    num_q: int,
    t: int,
    bs: int,
    captured: Optional[List] = None,
) -> torch.Tensor:
    """Replace query tokens of reflected frames. Prefix and patch stay put.

    ``captured`` receives one entry per frame: ``None``, or
    ``(q_before, delta_ref)`` detached. Callers that do not pass it keep the
    original reflection tensor.
    """
    if (
        not states
        or x_outputs.dim() != 3
        or t <= 0
        or bs <= 0
        or x_outputs.shape[0] != t * bs
        or x_outputs.shape[1] < num_q
    ):
        return x_outputs
    if len(states) == t:
        frame_offset = 0
    elif len(states) == t - 1:
        frame_offset = 1
    else:
        return x_outputs

    queries = x_outputs[:, :num_q, :]
    pieces = []
    changed = False
    for i in range(t):
        q_trk = queries[i * bs : (i + 1) * bs]
        state_index = i - frame_offset
        if state_index < 0 or state_index >= len(states) or states[state_index] is None:
            if captured is not None:
                captured.append(None)
            pieces.append(q_trk)
            continue
        packed = states[state_index]
        lambda_sel = None
        if len(packed) == 4:
            s_t, u_t, risk, lambda_sel = packed
        elif len(packed) == 3:
            s_t, u_t, risk = packed
        elif len(packed) == 2:
            s_t, u_t = packed
            risk = None
        else:
            if captured is not None:
                captured.append(None)
            pieces.append(q_trk)
            continue
        if (
            s_t.shape[:2] != q_trk.shape[:2]
            or u_t.shape != q_trk.shape
            or s_t.dtype != q_trk.dtype
            or u_t.dtype != q_trk.dtype
            or s_t.device != q_trk.device
            or u_t.device != q_trk.device
        ):
            if captured is not None:
                captured.append(None)
            pieces.append(q_trk)
            continue
        if risk is not None and (
            risk.shape[:2] != q_trk.shape[:2] or risk.device != q_trk.device
        ):
            risk = None
        if lambda_sel is not None and (
            lambda_sel.shape[:2] != q_trk.shape[:2] or lambda_sel.device != q_trk.device
        ):
            lambda_sel = None
        q_new = reflector.reflect(q_trk, s_t, u_t, risk, lambda_sel=lambda_sel)
        if captured is not None:
            captured.append((q_trk.detach(), (q_new - q_trk).detach()))
        if q_new is not q_trk:
            changed = True
        pieces.append(q_new)
    if not changed:
        return x_outputs
    reflected = torch.cat(pieces, dim=0)
    return torch.cat((reflected, x_outputs[:, num_q:, :]), dim=1)


REFLECTOR_NAME = "query_reflector"


def is_reflector_param(name: str) -> bool:
    parts = name.split(".")
    return REFLECTOR_NAME in parts or "hierarchical_reflector" in parts


def is_decoder_param(name: str) -> bool:
    """Online Decoder, including the nested query_reflector."""
    return "decoder" in name.split(".")


def is_alpd_param(name: str) -> bool:
    return ALPD_NAME in name.split(".") and is_reflector_param(name)


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


def is_value_estimator_param(name: str) -> bool:
    return "value_estimator" in name.split(".") and is_reflector_param(name)


_EXPERT_DELTA_SKIP = (
    "gain_head",
    "risk_head",
    "encoder",
    "meta",
    "joint_gain",
    "action_risk",
)
_EXPERT_NAMES = ("temporal", "visual")


def is_expert_delta_param(name: str) -> bool:
    """Parameters on the Expert residual graph (not Meta / gain / risk)."""
    parts = name.split(".")
    if "hierarchical_reflector" not in parts:
        return False
    if any(token in parts for token in _EXPERT_DELTA_SKIP):
        return False
    return any(token in parts for token in _EXPERT_NAMES)


def is_hier_gain_param(name: str) -> bool:
    """T/V predicted-gain heads only. Does not train delta_Q or Decoder."""
    parts = name.split(".")
    if "hierarchical_reflector" not in parts:
        return False
    if "gain_head" not in parts:
        return False
    return any(token in parts for token in ("temporal", "visual"))


def is_joint_gain_param(name: str) -> bool:
    parts = name.split(".")
    return "hierarchical_reflector" in parts and "joint_gain" in parts


def is_action_risk_param(name: str) -> bool:
    parts = name.split(".")
    return "hierarchical_reflector" in parts and "action_risk" in parts


def freeze_non_action_risk_parameters(model: nn.Module) -> dict:
    n_train = 0
    n_frozen = 0
    names = []
    for name, param in model.named_parameters():
        train = is_action_risk_param(name)
        param.requires_grad = train
        n = int(param.numel())
        if train:
            n_train += n
            names.append(name)
        else:
            n_frozen += n
    if n_train == 0:
        raise RuntimeError("ACTION_RISK_ONLY_TRAIN found no action_risk parameters.")
    return {"trainable": n_train, "frozen": n_frozen, "names": names}


def action_risk_param_groups(model: nn.Module, lr: float, weight_decay: float):
    groups = []
    extras = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if not is_action_risk_param(name):
            extras.append(name)
            continue
        groups.append(
            {
                "params": [param],
                "lr": float(lr),
                "weight_decay": float(weight_decay),
                "name": name,
            }
        )
    if extras:
        raise RuntimeError(
            "ACTION_RISK_ONLY_TRAIN expected only action_risk tensors, also found: "
            + ", ".join(extras[:8])
        )
    if not groups:
        raise RuntimeError("ACTION_RISK_ONLY_TRAIN optimizer has no parameter groups.")
    return groups


def freeze_non_joint_gain_parameters(model: nn.Module) -> dict:
    n_train = 0
    n_frozen = 0
    names = []
    for name, param in model.named_parameters():
        train = is_joint_gain_param(name)
        param.requires_grad = train
        n = int(param.numel())
        if train:
            n_train += n
            names.append(name)
        else:
            n_frozen += n
    if n_train == 0:
        raise RuntimeError(
            "JOINT_GAIN_ONLY_TRAIN found no joint_gain parameters."
        )
    return {"trainable": n_train, "frozen": n_frozen, "names": names}


def joint_gain_param_groups(model: nn.Module, lr: float, weight_decay: float):
    groups = []
    extras = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if not is_joint_gain_param(name):
            extras.append(name)
            continue
        groups.append(
            {
                "params": [param],
                "lr": float(lr),
                "weight_decay": float(weight_decay),
                "name": name,
            }
        )
    if extras:
        raise RuntimeError(
            "JOINT_GAIN_ONLY_TRAIN expected only joint_gain tensors, also found: "
            + ", ".join(extras[:8])
        )
    if not groups:
        raise RuntimeError("JOINT_GAIN_ONLY_TRAIN optimizer has no parameter groups.")
    return groups


def freeze_non_hier_gain_parameters(model: nn.Module) -> dict:
    n_train = 0
    n_frozen = 0
    names = []
    for name, param in model.named_parameters():
        train = is_hier_gain_param(name)
        param.requires_grad = train
        n = int(param.numel())
        if train:
            n_train += n
            names.append(name)
        else:
            n_frozen += n
    if n_train == 0:
        raise RuntimeError("GAIN_ONLY_TRAIN found no temporal/visual gain_head parameters.")
    return {"trainable": n_train, "frozen": n_frozen, "names": names}


def hier_gain_param_groups(model: nn.Module, lr: float, weight_decay: float):
    groups = []
    extras = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if not is_hier_gain_param(name):
            extras.append(name)
            continue
        groups.append(
            {
                "params": [param],
                "lr": float(lr),
                "weight_decay": float(weight_decay),
                "name": name,
            }
        )
    if extras:
        raise RuntimeError(
            "GAIN_ONLY_TRAIN expected only gain_head tensors, also found: "
            + ", ".join(extras[:8])
        )
    if not groups:
        raise RuntimeError("GAIN_ONLY_TRAIN optimizer has no parameter groups.")
    return groups


def freeze_non_expert_delta_parameters(model: nn.Module) -> dict:
    """Freeze REVIS/Meta/diagnostics. Train Expert params that emit delta_Q."""
    n_train = 0
    n_frozen = 0
    names = []
    for name, param in model.named_parameters():
        train = is_expert_delta_param(name)
        param.requires_grad = train
        n = int(param.numel())
        if train:
            n_train += n
            names.append(name)
        else:
            n_frozen += n
    if n_train == 0:
        raise RuntimeError("EXPERT_ONLY_TRAIN found no Expert residual parameters.")
    return {"trainable": n_train, "frozen": n_frozen, "names": names}


def expert_delta_param_groups(model: nn.Module, lr: float, weight_decay: float):
    groups = []
    extras = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if not is_expert_delta_param(name):
            extras.append(name)
            continue
        groups.append(
            {
                "params": [param],
                "lr": float(lr),
                "weight_decay": float(weight_decay),
                "name": name,
            }
        )
    if extras:
        raise RuntimeError(
            "EXPERT_ONLY_TRAIN expected only Expert residual tensors, also found: "
            + ", ".join(extras[:8])
        )
    if not groups:
        raise RuntimeError("No trainable Expert residual parameters for the optimizer.")
    return groups


def freeze_value_estimator_parameters(model: nn.Module) -> int:
    """Keep the value head out of Phase-1 residual training."""
    n = 0
    for name, param in model.named_parameters():
        if is_value_estimator_param(name):
            param.requires_grad = False
            n += int(param.numel())
    return n


def freeze_non_value_estimator_parameters(model: nn.Module) -> int:
    """Freeze REVIS and reflector body. Train only CorrectionValueEstimator."""
    n_value = 0
    for name, param in model.named_parameters():
        if is_value_estimator_param(name):
            param.requires_grad = True
            n_value += int(param.numel())
        else:
            param.requires_grad = False
    if n_value == 0:
        raise RuntimeError(
            "QUERY_STRATEGY=revis TRAIN_ONLY needs a value_estimator."
        )
    return n_value


def freeze_non_decoder_parameters(model: nn.Module) -> None:
    """Freeze encoder / extra BN / criterion. Train Decoder + reflector."""
    found = False
    for name, param in model.named_parameters():
        train = is_decoder_param(name)
        found = found or train
        param.requires_grad = train
    if not found:
        raise RuntimeError(
            "TRAIN_DECODER is set but no decoder parameters exist."
        )


def _encoder_backbone_blocks(model: nn.Module):
    """Return (revis_module, vit_encoder, blocks_module) or (None, None, None)."""
    root = unwrap_model(model)
    revis = getattr(root, "backbone", None)
    if revis is None:
        return None, None, None
    vit = getattr(revis, "encoder", None)
    if vit is None:
        return None, None, None
    bb = getattr(vit, "backbone", None)
    blocks = getattr(bb, "blocks", None) if bb is not None else None
    if blocks is None:
        return None, None, None
    return revis, vit, blocks


def is_encoder_tail_param(name: str, tail_block_ids) -> bool:
    """Match ``...encoder.backbone.blocks.{i}...`` for i in tail_block_ids."""
    marker = "encoder.backbone.blocks."
    if marker not in name:
        return False
    try:
        idx = int(name.split(marker, 1)[1].split(".", 1)[0])
    except (TypeError, ValueError, IndexError):
        return False
    return idx in tail_block_ids


def unfreeze_encoder_tail_blocks(model: nn.Module, n_blocks: int) -> dict:
    """Unfreeze the last ``n_blocks`` ViT blocks; enable partial-graph forward."""
    n_blocks = int(n_blocks)
    if n_blocks <= 0:
        return {"n_blocks": 0, "tail_ids": [], "trainable": 0, "names": []}

    revis, vit, blocks = _encoder_backbone_blocks(model)
    if blocks is None:
        raise RuntimeError(
            "TRAIN_ENCODER_TAIL>0 but model has no encoder.backbone.blocks."
        )
    total = len(blocks)
    if n_blocks > total:
        raise RuntimeError(
            f"TRAIN_ENCODER_TAIL={n_blocks} exceeds encoder depth {total}."
        )
    tail_ids = list(range(total - n_blocks, total))
    tail_set = set(tail_ids)

    names = []
    n_train = 0
    for name, param in unwrap_model(model).named_parameters():
        if is_encoder_tail_param(name, tail_set):
            param.requires_grad = True
            names.append(name)
            n_train += int(param.numel())

    for idx in tail_ids:
        blocks[idx].train()

    # Leave early blocks under no_grad inside dinov2_forward via train_encoder_tail.
    vit.is_frozen = False
    revis.train_encoder_tail = n_blocks

    if n_train == 0:
        raise RuntimeError(
            f"TRAIN_ENCODER_TAIL={n_blocks} matched no encoder parameters."
        )
    return {
        "n_blocks": n_blocks,
        "tail_ids": tail_ids,
        "trainable": n_train,
        "names": names,
    }


def freeze_non_reflector_parameters(model: nn.Module, decision_mode: str = "manual") -> None:
    """Freeze the REVIS body. Train the full QueryStateReflector, including ALPD."""
    mode = parse_decision_mode(decision_mode)
    found = False
    found_alpd = False
    for name, param in model.named_parameters():
        train = is_reflector_param(name)
        found = found or train
        found_alpd = found_alpd or is_alpd_param(name)
        param.requires_grad = train
    if not found:
        raise RuntimeError(
            "SUSPICION.TRAIN_ONLY is set but no query_reflector parameters "
            "exist. Enable MODEL.BACKBONE.SUSPICION.ENABLED."
        )
    decoder = getattr(getattr(unwrap_model(model), "backbone", None), "decoder", None)
    strategy = getattr(decoder, "query_strategy", "original") if decoder is not None else "original"
    if (
        mode == "adaptive_learnable"
        and not found_alpd
        and strategy != "adaptive_pareto"
    ):
        raise RuntimeError(
            "DECISION_SELECT.MODE=adaptive_learnable but no ALPD parameters exist. "
            "Construct QueryStateReflector with decision_mode='adaptive_learnable'."
        )


def reflector_parameter_stats(model: nn.Module) -> dict:
    trainable = 0
    frozen = 0
    reflector = 0
    alpd = 0
    value = 0
    names = []
    alpd_names = []
    value_names = []
    for name, param in model.named_parameters():
        n = param.numel()
        if is_reflector_param(name):
            reflector += n
            names.append(name)
        if is_alpd_param(name):
            alpd += n
            alpd_names.append(name)
        if is_value_estimator_param(name):
            value += n
            value_names.append(name)
        if param.requires_grad:
            trainable += n
        else:
            frozen += n
    return {
        "trainable": trainable,
        "frozen": frozen,
        "reflector": reflector,
        "alpd": alpd,
        "value_estimator": value,
        "reflector_names": names,
        "alpd_names": alpd_names,
        "value_estimator_names": value_names,
    }


def reflector_only_param_groups(model: nn.Module, lr: float, weight_decay: float):
    """AdamW groups that contain only reflector parameters."""
    groups = []
    extras = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if not is_reflector_param(name):
            extras.append(name)
            continue
        groups.append({"params": [param], "lr": float(lr), "weight_decay": float(weight_decay), "name": name})
    if extras:
        raise RuntimeError(
            "TRAIN_ONLY expected only query_reflector gradients, also found: "
            + ", ".join(extras[:8])
        )
    if not groups:
        raise RuntimeError("No trainable QueryStateReflector parameters for the optimizer.")
    return groups


def decoder_and_reflector_param_groups(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    encoder_lr: float = 0.0,
    encoder_tail_ids=None,
):
    """AdamW groups for Decoder (+ optional encoder tail with ``encoder_lr``)."""
    groups = []
    extras = []
    tail_set = set(encoder_tail_ids or ())
    allow_encoder = bool(tail_set) and float(encoder_lr) > 0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if is_decoder_param(name):
            groups.append(
                {
                    "params": [param],
                    "lr": float(lr),
                    "weight_decay": float(weight_decay),
                    "name": name,
                }
            )
            continue
        if allow_encoder and is_encoder_tail_param(name, tail_set):
            groups.append(
                {
                    "params": [param],
                    "lr": float(encoder_lr),
                    "weight_decay": float(weight_decay),
                    "name": name,
                }
            )
            continue
        extras.append(name)
    if extras:
        raise RuntimeError(
            "TRAIN_DECODER expected only decoder"
            + (" / encoder-tail" if allow_encoder else "")
            + " gradients, also found: "
            + ", ".join(extras[:8])
        )
    if not groups:
        raise RuntimeError("No trainable Decoder parameters for the optimizer.")
    return groups


def format_reflector_train_log(stats: dict) -> str:
    return (
        "QueryStateReflector training: "
        f"reflector params={stats['reflector']}, "
        f"alpd params={stats.get('alpd', 0)}, "
        f"value_estimator params={stats.get('value_estimator', 0)}, "
        f"trainable={stats['trainable']}, "
        f"frozen={stats['frozen']}"
    )


def summarize_decision_diagnostics(reflector: "QueryStateReflector") -> Optional[dict]:
    diag = getattr(reflector, "decision_diag", None)
    if diag is None:
        return None
    return diag.summarize()


def summarize_direction_diagnostics(decoder) -> Optional[dict]:
    diag = getattr(decoder, "direction_diag", None)
    if diag is None:
        return None
    return diag.summarize()


def summarize_direction_counterfactual(decoder) -> Optional[dict]:
    diag = getattr(decoder, "direction_cf_diag", None)
    if diag is None:
        return None
    return diag.summarize()


def summarize_direction_alignment(decoder) -> Optional[dict]:
    diag = getattr(decoder, "direction_align_diag", None)
    if diag is None:
        return None
    return diag.summarize()


def summarize_residual_diagnostics(reflector: "QueryStateReflector") -> Optional[dict]:
    diag = getattr(reflector, "residual_diag", None)
    if diag is None:
        return None
    report = diag.summarize()
    report["parameters"] = {
        "residual_scale": float(reflector.residual_scale),
        "k_value": float(reflector.k_value),
        "occupancy_gate": bool(reflector.occupancy_gate),
        "selective_mode": reflector.selective_mode,
        "inject_gamma_mean": float(reflector.inject_gamma.detach().float().mean()),
        "inject_gamma_min": float(reflector.inject_gamma.detach().float().min()),
        "inject_gamma_max": float(reflector.inject_gamma.detach().float().max()),
        "reflect_gamma_mean": float(reflector.reflect_gamma.detach().float().mean()),
        "reflect_gamma_min": float(reflector.reflect_gamma.detach().float().min()),
        "reflect_gamma_max": float(reflector.reflect_gamma.detach().float().max()),
        "gate_bias": float(reflector.gate.bias.detach().reshape(-1)[0]),
        "gate_weight": [float(v) for v in reflector.gate.weight.detach().float().reshape(-1)],
        "out_proj_weight_abs_mean": float(reflector.out_proj.weight.detach().float().abs().mean()),
        "out_proj_bias_abs_mean": float(reflector.out_proj.bias.detach().float().abs().mean()),
        "expected_s_from_bias": float(torch.sigmoid(reflector.gate.bias.detach().float().reshape(-1)[0])),
    }
    return report


def _mean_by_key(sums: dict, n: int) -> dict:
    if n <= 0:
        return {str(k): 0.0 for k in sums}
    return {str(k): float(v) / n for k, v in sums.items()}


def _summarize_pareto_decision_stats(stats: dict) -> dict:
    mode_pick = dict(stats.get("mode_pick") or {})
    n_sel = int(sum(int(v) for v in mode_pick.values()))
    slot_n = max(int(stats.get("value_slot_n", 0)), 0)
    util_sum = dict(stats.get("util_mode_sum") or {})
    util_n = dict(stats.get("util_mode_n") or {})
    mean_u_mode = {}
    for name in ("NONE", "VIS", "HIST", "BOTH"):
        den = int(util_n.get(name, 0))
        mean_u_mode[name] = (
            float(util_sum.get(name, 0.0)) / den if den else 0.0
        )
    candidates = []
    meta = list(stats.get("cand_meta") or [])
    sel_k = dict(stats.get("sel_k_sum") or {})
    pareto_k = dict(stats.get("pareto_k_sum") or {})
    gain_k = dict(stats.get("gain_k_sum") or {})
    cost_k = dict(stats.get("cost_k_sum") or {})
    util_k = dict(stats.get("util_k_sum") or {})
    for row in meta:
        key = row["key"]
        candidates.append(
            {
                "mode": row["mode"],
                "lambda": row["lambda"],
                "alpha": row["alpha"],
                "predicted_gain": (
                    float(gain_k.get(key, 0.0)) / slot_n if slot_n else 0.0
                ),
                "correction_cost": (
                    float(cost_k.get(key, 0.0)) / slot_n if slot_n else 0.0
                ),
                "net_utility": (
                    float(util_k.get(key, 0.0)) / slot_n if slot_n else 0.0
                ),
                "is_pareto": (
                    float(pareto_k.get(key, 0.0)) / slot_n if slot_n else 0.0
                ),
                "is_selected": int(sel_k.get(key, 0)),
            }
        )
    return {
        "none_ratio": (float(mode_pick.get("NONE", 0)) / n_sel if n_sel else 0.0),
        "vis_ratio": (float(mode_pick.get("VIS", 0)) / n_sel if n_sel else 0.0),
        "hist_ratio": (float(mode_pick.get("HIST", 0)) / n_sel if n_sel else 0.0),
        "both_ratio": (float(mode_pick.get("BOTH", 0)) / n_sel if n_sel else 0.0),
        "mean_predicted_gain": (
            float(stats.get("sel_gain_sum", 0.0)) / n_sel if n_sel else 0.0
        ),
        "mean_selected_correction_cost": (
            float(stats.get("sel_cost_sum", 0.0)) / n_sel if n_sel else 0.0
        ),
        "mean_net_utility": (
            float(stats.get("sel_util_sum", 0.0)) / n_sel if n_sel else 0.0
        ),
        "mean_suspicion_score": (
            float(stats.get("suspect_sum", 0.0)) / slot_n if slot_n else 0.0
        ),
        "mean_net_utility_by_mode": mean_u_mode,
        "decision_candidates": candidates,
    }


def summarize_correction_stats(stats: dict) -> dict:
    n = max(int(stats.get("n", 0)), 0)
    risk_n = max(int(stats.get("risk_n", 0)), 0)
    lam_n = max(int(stats.get("lambda_n", 0)), 0)
    metric_n = max(int(stats.get("metric_n", 0)), 0)
    calls = max(int(stats.get("decide_calls", 0)), 0)
    pick = dict(stats.get("pick") or {})
    pick_ratio = {
        key: (float(val) / lam_n if lam_n else 0.0) for key, val in pick.items()
    }
    return {
        "n_query_slots": n,
        "mean_correction_amplitude": (
            float(stats["alpha_abs_sum"]) / n if n else 0.0
        ),
        "near_zero_correction_ratio": (
            float(stats["near_zero"]) / n if n else 0.0
        ),
        "mean_predicted_risk": (
            float(stats["risk_sum"]) / risk_n if risk_n else None
        ),
        "mean_selected_lambda": (
            float(stats.get("lambda_sum", 0.0)) / lam_n if lam_n else None
        ),
        "no_correction_ratio": (
            float(stats.get("lambda_zero", 0)) / lam_n if lam_n else None
        ),
        "lambda_choice_ratio": pick_ratio,
        "pareto_candidates_before_mean": (
            float(stats.get("cand_before", 0)) / lam_n if lam_n else None
        ),
        "pareto_candidates_after_mean": (
            float(stats.get("cand_after_pareto", 0)) / lam_n if lam_n else None
        ),
        "mean_obs_gain": (
            float(stats.get("gain_sum", 0.0)) / metric_n if metric_n else None
        ),
        "mean_id_risk": (
            float(stats.get("id_sum", 0.0)) / metric_n if metric_n else None
        ),
        "mean_correction_cost": (
            float(stats.get("cost_sum", 0.0)) / metric_n if metric_n else None
        ),
        "mean_decision_ms": (
            float(stats.get("decide_ms", 0.0)) / calls if calls else None
        ),
        "fallback_count": int(stats.get("fallback", 0)),
        "fallback_ratio": (
            float(stats.get("fallback", 0)) / lam_n if lam_n else None
        ),
        "mean_feasible_candidates": (
            float(stats.get("feasible_final", 0)) / lam_n if lam_n else None
        ),
        "mean_residual_l2": (
            float(stats.get("residual_l2_sum", 0.0)) / max(int(stats.get("residual_n", 0)), 1)
            if int(stats.get("residual_n", 0))
            else None
        ),
        "mean_rel_residual": (
            float(stats.get("rel_sum", 0.0)) / max(int(stats.get("rel_n", 0)), 1)
            if int(stats.get("rel_n", 0))
            else None
        ),
        "mean_pred_gain_by_lambda": _mean_by_key(
            stats.get("gain_k_sum") or {}, int(stats.get("value_slot_n", 0))
        ),
        "mean_cost_by_lambda": _mean_by_key(
            stats.get("cost_k_sum") or {}, int(stats.get("value_slot_n", 0))
        ),
        "feasible_ratio_by_lambda": _mean_by_key(
            stats.get("feas_k_sum") or {}, int(stats.get("value_slot_n", 0))
        ),
        "decision_score_mode": stats.get("score_mode"),
        "pareto_utility_mu": stats.get("utility_mu"),
        **_summarize_pareto_decision_stats(stats),
        "harmful_correction_rate": None,
        "harmful_correction_rate_note": (
            "Not computed. A harmful correction would require comparing "
            "segmentation quality with and without the residual on the same "
            "query, which this pipeline does not evaluate."
        ),
        "near_zero_threshold": NEAR_ZERO_ALPHA,
        "obs_gain_note": (
            "obs_gain is cosine(z+lambda*delta, y) - cosine(z, y) using the "
            "QSR readout y, not mask AP."
        ),
        "id_risk_note": (
            "id_risk is 1 - cosine(z+lambda*delta, previous incoming query). "
            "It is not a tracked instance-ID error."
        ),
    }
