"""REVIS: Risk-Constrained Expert Revision on native track queries.

Official path: Temporal Prediction and Suspicion Modeling (``s_obs``, ``S_t``)
→ Temporal Expert / Visual Expert + Joint Correction (Gain Head) + Risk Head
→ Risk-Constrained Action Selection over {NONE, T, V, TV}
→ one Expert Revision write.

Config node ``HIERARCHICAL_REFLECTION`` and module name
``hierarchical_reflector`` stay for checkpoints. Suspicion scalars stay
``s_obs`` / ``S_t``.

Per-query tensors keep layout ``[B, N, C]``. Missing history is zeros plus
``hist_available=False``.
"""

from __future__ import annotations

import logging
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .adaptive_pareto import last_dim_layer_norm

PROBLEM_NO_ISSUE = 0
PROBLEM_TEMPORAL = 1
PROBLEM_VISUAL = 2
PROBLEM_MIXED = 3
PROBLEM_NAMES = ("NO_ISSUE", "TEMPORAL", "VISUAL", "MIXED")
N_PROBLEM = 5  # keep problem-head width; unused slot is historical OBJECT

ACTION_NONE = 0
ACTION_T = 1
ACTION_V = 2
ACTION_TV = 3
ACTION_TEMP = ACTION_T
ACTION_VIS = ACTION_V
ACTION_BOTH = ACTION_TV
ACTION_TEMPORAL = ACTION_T
ACTION_VISUAL = ACTION_V
ACTION_NAMES = ("NONE", "T", "V", "TV")
N_ACTION = len(ACTION_NAMES)
EXPERT_NAMES = ("temporal", "visual")
N_EXPERT = len(EXPERT_NAMES)
N_CANDIDATE = 3  # T, V, TV observed-gain slots

DEFAULT_HIDDEN = 128
DEFAULT_CAUSE_DIM = 32
DEFAULT_REPORT_DIM = 32
DEFAULT_ORACLE_EPS = 1e-4
DEFAULT_EXCLUSIVE_TEMPORAL_THR = 0.07
DEFAULT_EXCLUSIVE_VISUAL_THR = 0.045
DEFAULT_EXCLUSIVE_OCC_GATE = 0.5
DEFAULT_GAIN_MARGIN = 0.002
DEFAULT_JOINT_GAIN_HIDDEN = 32
DEFAULT_ACTION_RISK_HIDDEN = 32
DEFAULT_RISK_THRESHOLD = 0.15
DEFAULT_NET_UTILITY_LAMBDA = 0.1
N_RISK_ACTION = 3
ACTION_RISK_SCHEMA = 1

logger = logging.getLogger("revis")

def _finite(x: torch.Tensor) -> torch.Tensor:
    if torch.is_tensor(x) and not torch.isfinite(x).all():
        return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x


def _neg_inf(x: torch.Tensor) -> torch.Tensor:
    """AMP-safe disabled-logit fill. fp16 cannot store -1e9."""
    return x.new_tensor(float(torch.finfo(x.dtype).min) / 4)


def _rel_norm(delta: torch.Tensor, query: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    denom = query.float().norm(dim=-1, keepdim=True).clamp_min(eps)
    return (delta.float().norm(dim=-1, keepdim=True) / denom).to(dtype=query.dtype)


def _cosine(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    a_f = a.float()
    b_f = b.float()
    num = (a_f * b_f).sum(dim=-1, keepdim=True)
    den = a_f.norm(dim=-1, keepdim=True) * b_f.norm(dim=-1, keepdim=True)
    return (num / den.clamp_min(eps)).clamp(-1.0, 1.0).to(dtype=a.dtype)


def _as_bn1(value, like: torch.Tensor) -> torch.Tensor:
    batch, num_q = int(like.shape[0]), int(like.shape[1])
    if torch.is_tensor(value):
        out = value.to(device=like.device, dtype=like.dtype)
        out = out.reshape(out.shape[0], -1)
        if out.shape[1] == 1:
            out = out.expand(-1, num_q)
        return out[:, :num_q].reshape(batch, num_q, 1)
    fill = 1.0 if bool(value) else 0.0
    return like.new_full((batch, num_q, 1), fill)


def assign_risk_constrained_gain_action(
    pred_gain: torch.Tensor,
    occupancy: torch.Tensor,
    joint_gain: torch.Tensor,
    pred_action_risk: torch.Tensor,
    occ_gate: float = DEFAULT_EXCLUSIVE_OCC_GATE,
    risk_threshold: float = DEFAULT_RISK_THRESHOLD,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Occupied: argmax Gain among {NONE} and risk-feasible {T,V,TV}.

    Empty slots are NONE. ``pred_action_risk`` is sigmoid probability [..., 3]
    for T / V / TV. NONE risk is 0 and always feasible.
    """
    if pred_gain.dim() == 2:
        g = pred_gain.unsqueeze(0)
    else:
        g = pred_gain
    g_t = g[..., 0]
    g_v = g[..., 1]
    occ = occupancy
    while occ.dim() > g_t.dim():
        occ = occ.squeeze(-1)
    occ = occ.reshape_as(g_t).to(dtype=g_t.dtype)
    occupied = occ >= float(occ_gate)
    g_j = joint_gain
    while g_j.dim() > g_t.dim():
        g_j = g_j.squeeze(-1)
    g_j = g_j.reshape_as(g_t).to(dtype=g_t.dtype)
    risk = pred_action_risk
    while risk.dim() < g_t.dim() + 1:
        risk = risk.unsqueeze(0)
    risk = risk.reshape(g_t.shape[0], g_t.shape[1], N_RISK_ACTION).to(dtype=g_t.dtype)
    if torch.is_tensor(risk_threshold):
        thr = risk_threshold.to(device=g_t.device, dtype=g_t.dtype)
        if int(thr.numel()) == 1:
            thr = thr.reshape(())
        elif int(thr.numel()) == N_RISK_ACTION:
            thr = thr.reshape(1, 1, N_RISK_ACTION)
        else:
            thr = thr.reshape_as(risk)
    else:
        thr = g_t.new_tensor(float(risk_threshold))
    feasible = occupied.unsqueeze(-1) & (risk <= thr)
    blocked = _neg_inf(g_t).expand_as(g_t)
    none = g_t.new_zeros(g_t.shape)
    scores = torch.stack(
        (
            none,
            torch.where(feasible[..., 0], g_t, blocked),
            torch.where(feasible[..., 1], g_v, blocked),
            torch.where(feasible[..., 2], g_j, blocked),
        ),
        dim=-1,
    )
    pick_i = scores.argmax(dim=-1)
    id_lut = pick_i.new_tensor(
        [ACTION_NONE, ACTION_TEMPORAL, ACTION_VISUAL, ACTION_BOTH]
    )
    pick = id_lut[pick_i]
    pick = torch.where(occupied, pick, pick.new_zeros(pick.shape))
    rejected = occupied.unsqueeze(-1) & (risk > thr)
    return pick, rejected


assign_revis_action = assign_risk_constrained_gain_action


def apply_tv_both_correction(
    q_trk: torch.Tensor,
    delta_stack: torch.Tensor,
    action: torch.Tensor,
    strength: float,
) -> torch.Tensor:
    """One Expert Revision: write Δ_T, Δ_V, or Joint Correction Δ_T+Δ_V. NONE is identity."""
    gathered = q_trk.new_zeros(q_trk.shape)
    delta_t = delta_stack[0]
    delta_v = delta_stack[1]
    gathered = torch.where((action == ACTION_TEMPORAL).unsqueeze(-1), delta_t, gathered)
    gathered = torch.where((action == ACTION_VISUAL).unsqueeze(-1), delta_v, gathered)
    gathered = torch.where(
        (action == ACTION_BOTH).unsqueeze(-1), delta_t + delta_v, gathered
    )
    scale = q_trk.new_full(action.shape, float(strength)).unsqueeze(-1)
    scale = torch.where(action.unsqueeze(-1) > 0, scale, scale.new_zeros(scale.shape))
    return _finite(q_trk + scale * gathered)


apply_expert_revision = apply_tv_both_correction


def _rms(query: torch.Tensor) -> torch.Tensor:
    return query.float().pow(2).mean(dim=-1, keepdim=True).sqrt().to(dtype=query.dtype)


def _linear_macs(tokens: int, in_f: int, out_f: int) -> int:
    return int(tokens) * int(in_f) * int(out_f)


class BottleneckMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        hidden = max(int(hidden), 8)
        self.net = nn.Sequential(
            nn.Linear(int(in_dim), hidden),
            nn.GELU(),
            nn.Linear(hidden, int(out_dim)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.float()).to(dtype=x.dtype)


class SharedStateEncoder(nn.Module):
    """Per-query shared state. Does not take λ/α. Fuses S_t with s_obs."""

    def __init__(self, embed_dim: int, hidden: int = DEFAULT_HIDDEN):
        super().__init__()
        self.hidden = max(int(hidden), 8)
        dim = int(embed_dim)
        h4 = max(self.hidden // 4, 8)
        self.q_proj = nn.Linear(dim, self.hidden)
        self.vis_res_proj = nn.Linear(dim, h4)
        self.dvis_proj = nn.Linear(dim, h4)
        self.dhist_proj = nn.Linear(dim, h4)
        self.s_fuse = nn.Linear(3, h4)
        self.scalar_proj = nn.Linear(5, h4)
        fused = self.hidden + 5 * h4
        self.out = nn.Linear(fused, self.hidden)
        self.h4 = h4

    def forward(
        self,
        q_trk: torch.Tensor,
        s_t: torch.Tensor,
        s_obs: torch.Tensor,
        vis_residual: torch.Tensor,
        delta_vis: torch.Tensor,
        delta_hist: torch.Tensor,
        occupancy: torch.Tensor,
        hist_available: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        s_t = s_t.reshape(q_trk.shape[0], q_trk.shape[1], 1).to(dtype=q_trk.dtype)
        s_obs = s_obs.reshape_as(s_t).to(dtype=q_trk.dtype)
        occ = occupancy.reshape_as(s_t).to(dtype=q_trk.dtype)
        hist_f = hist_available.reshape_as(s_t).to(dtype=q_trk.dtype)
        q_h = self.q_proj(last_dim_layer_norm(q_trk))
        vis_h = self.vis_res_proj(last_dim_layer_norm(vis_residual))
        dvis_h = self.dvis_proj(last_dim_layer_norm(delta_vis))
        dhist_h = self.dhist_proj(last_dim_layer_norm(delta_hist))
        s_pair = torch.cat((s_t, s_obs, s_t - s_obs), dim=-1)
        s_ctx = F.gelu(self.s_fuse(s_pair.float())).to(dtype=q_trk.dtype)
        scalars = torch.cat(
            (
                occ,
                _rms(q_trk),
                _rel_norm(delta_vis, q_trk),
                _rel_norm(delta_hist, q_trk) * hist_f,
                hist_f,
            ),
            dim=-1,
        )
        sc_h = F.gelu(self.scalar_proj(scalars.float())).to(dtype=q_trk.dtype)
        packed = torch.cat((q_h, vis_h, dvis_h, dhist_h, s_ctx, sc_h), dim=-1)
        shared = self.out(_finite(packed).float()).to(dtype=q_trk.dtype)
        shared = _finite(shared)
        return {
            "shared": shared,
            "s_ctx": s_ctx,
            "s_t": s_t,
            "s_obs": s_obs,
            "occ": occ,
            "q_rms": _rms(q_trk),
            "vis_h": vis_h,
            "dvis_h": dvis_h,
            "dhist_h": dhist_h,
            "hist_f": hist_f,
            "q_h": q_h,
        }


class ReflectionExpert(nn.Module):
    """Diagnosis → cause → residual delta_Q plus gain/risk heads."""

    def __init__(
        self,
        hidden: int,
        embed_dim: int,
        spec_dim: int,
        cause_dim: int = DEFAULT_CAUSE_DIM,
    ):
        super().__init__()
        hidden = max(int(hidden), 8)
        self.hidden = hidden
        self.cause_dim = int(cause_dim)
        self.spec_proj = nn.Linear(int(spec_dim), hidden)
        self.body = BottleneckMLP(2 * hidden, hidden, hidden)
        self.problem_head = nn.Linear(hidden, N_PROBLEM)
        self.severity_head = nn.Linear(hidden, 1)
        self.cause_head = nn.Linear(hidden + N_PROBLEM + 1, self.cause_dim)
        self.sol_in = nn.Linear(hidden + self.cause_dim + N_PROBLEM, hidden)
        self.sol_out = nn.Linear(hidden, int(embed_dim))
        nn.init.zeros_(self.sol_out.weight)
        nn.init.zeros_(self.sol_out.bias)
        self.gain_head = nn.Linear(hidden + self.cause_dim, 1)
        self.risk_head = nn.Linear(hidden + self.cause_dim, 1)

    def forward(self, shared: torch.Tensor, spec: torch.Tensor) -> Dict[str, torch.Tensor]:
        spec_h = F.gelu(self.spec_proj(spec.float())).to(dtype=shared.dtype)
        h = self.body(torch.cat((shared, spec_h), dim=-1))
        problem_logits = self.problem_head(h.float())
        severity = torch.sigmoid(self.severity_head(h.float()))
        cause_in = torch.cat((h.float(), problem_logits, severity), dim=-1)
        cause = torch.tanh(self.cause_head(cause_in))
        sol_h = F.gelu(
            self.sol_in(torch.cat((h.float(), cause, problem_logits), dim=-1))
        )
        delta_q = self.sol_out(sol_h).to(dtype=shared.dtype)
        gain_in = torch.cat((h.float(), cause), dim=-1)
        pred_gain = self.gain_head(gain_in).squeeze(-1)
        pred_risk = torch.relu(self.risk_head(gain_in)).squeeze(-1)
        return {
            "problem_logits": problem_logits.to(dtype=shared.dtype),
            "problem_severity": severity.to(dtype=shared.dtype),
            "cause_embedding": cause.to(dtype=shared.dtype),
            "delta_Q": _finite(delta_q),
            "predicted_gain": _finite(pred_gain),
            "predicted_risk": _finite(pred_risk),
        }


class JointGainHead(nn.Module):
    """Gain Head for Joint Correction: G_TV from [s_obs, S_t, G_T, G_V]."""

    def __init__(self, hidden: int = DEFAULT_JOINT_GAIN_HIDDEN):
        super().__init__()
        hidden = max(int(hidden), 8)
        self.net = nn.Sequential(
            nn.Linear(4, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        s_obs: torch.Tensor,
        s_t: torch.Tensor,
        gain_t: torch.Tensor,
        gain_v: torch.Tensor,
    ) -> torch.Tensor:
        def _bn1(value: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
            out = value.reshape(like.shape[0], like.shape[1], -1)[..., :1]
            return out.to(device=like.device, dtype=like.dtype)

        like = gain_t.reshape(gain_t.shape[0], gain_t.shape[1], 1)
        packed = torch.cat(
            (
                _bn1(s_obs, like),
                _bn1(s_t, like),
                gain_t.detach().reshape(like.shape),
                gain_v.detach().reshape(like.shape),
            ),
            dim=-1,
        )
        return _finite(self.net(_finite(packed).float()).squeeze(-1)).to(dtype=gain_t.dtype)


class ActionRiskHead(nn.Module):
    """Risk Head: T/V/TV risk logits from encoder ``h`` plus 3-way one-hot."""

    def __init__(self, state_dim: int, hidden: int = DEFAULT_ACTION_RISK_HIDDEN):
        super().__init__()
        hidden = max(int(hidden), 8)
        self.net = nn.Sequential(
            nn.Linear(int(state_dim) + N_RISK_ACTION, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
        )
        self.register_buffer(
            "schema", torch.tensor([ACTION_RISK_SCHEMA], dtype=torch.int64)
        )

    def forward(self, shared: torch.Tensor) -> torch.Tensor:
        h = shared.detach()
        batch, num_q, _ = h.shape
        eye = torch.eye(N_RISK_ACTION, device=h.device, dtype=h.dtype)
        cond = eye.view(1, 1, N_RISK_ACTION, N_RISK_ACTION).expand(
            batch, num_q, N_RISK_ACTION, N_RISK_ACTION
        )
        packed = torch.cat(
            (h.unsqueeze(2).expand(batch, num_q, N_RISK_ACTION, -1), cond),
            dim=-1,
        )
        logits = self.net(_finite(packed).float()).squeeze(-1)
        return _finite(logits).to(dtype=shared.dtype)


def pack_action_risk_checkpoint(
    framework: "HierarchicalMultiExpertFramework",
    *,
    source_gain_ckpt: str = "",
    iteration: int = 0,
    config: Optional[dict] = None,
) -> dict:
    return {
        "schema": int(ACTION_RISK_SCHEMA),
        "model_version": "action_risk_head",
        "risk_label": "y_risk_a = 1[G_a < 0] for a in {T, V, TV}; G_a = E_NONE - E_a",
        "source_gain_ckpt": str(source_gain_ckpt or ""),
        "iteration": int(iteration),
        "config": dict(config or {}),
        "action_risk": framework.action_risk.state_dict(),
    }


def load_action_risk_checkpoint(
    framework: "HierarchicalMultiExpertFramework",
    blob: dict,
) -> None:
    if not isinstance(blob, dict):
        raise RuntimeError("ActionRiskHead checkpoint must be a dict.")
    schema = int(blob.get("schema", -1))
    if schema != int(ACTION_RISK_SCHEMA):
        raise RuntimeError(
            f"ActionRiskHead schema mismatch: got {schema}, expected {ACTION_RISK_SCHEMA}."
        )
    weights = blob.get("action_risk")
    if not isinstance(weights, dict):
        raise RuntimeError("ActionRiskHead checkpoint missing action_risk state_dict.")
    framework.action_risk.load_state_dict(weights, strict=True)


class MetaDecisionExpert(nn.Module):
    """Choose NONE or one expert. Does not concatenate full N×D deltas."""

    def __init__(self, hidden: int, cause_dim: int, report_dim: int):
        super().__init__()
        hidden = max(int(hidden), 8)
        report_dim = max(int(report_dim), 8)
        self.report_dim = report_dim
        raw = N_PROBLEM + 1 + int(cause_dim) + 1 + 1 + 1
        self.cause_dim = int(cause_dim)
        self.shared_proj = nn.Linear(hidden, report_dim)
        self.report_proj = nn.Linear(raw, report_dim)
        # shared + 2 reports + gains + risks + amps + TV cosine
        in_dim = 3 * report_dim + 2 + 2 + 2 + 1
        self.body = BottleneckMLP(in_dim, hidden, hidden)
        self.action_head = nn.Linear(hidden, N_ACTION)
        self.strength_head = nn.Linear(hidden, 1)
        self.conf_head = nn.Linear(hidden, 1)

    def _compress_report(
        self,
        report: Dict[str, torch.Tensor],
        delta_rel: torch.Tensor,
    ) -> torch.Tensor:
        raw = torch.cat(
            (
                report["problem_logits"].float(),
                report["problem_severity"].float(),
                report["cause_embedding"].float(),
                report["predicted_gain"].float().unsqueeze(-1),
                report["predicted_risk"].float().unsqueeze(-1),
                delta_rel.float(),
            ),
            dim=-1,
        )
        return self.report_proj(_finite(raw))

    def forward(
        self,
        shared: torch.Tensor,
        reports: Sequence[Optional[Dict[str, torch.Tensor]]],
        enabled: Sequence[bool],
        q_trk: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        batch, num_q, _ = q_trk.shape
        zeros_delta = q_trk.new_zeros(q_trk.shape)
        deltas = []
        rels = []
        gains = []
        risks = []
        compressed = []
        for i in range(N_EXPERT):
            if enabled[i] and reports[i] is not None:
                delta = reports[i]["delta_Q"]
                rel = _rel_norm(delta, q_trk)
                compressed.append(self._compress_report(reports[i], rel))
                deltas.append(delta)
                rels.append(rel)
                gains.append(reports[i]["predicted_gain"])
                risks.append(reports[i]["predicted_risk"])
            else:
                dummy = {
                    "problem_logits": q_trk.new_zeros(batch, num_q, N_PROBLEM),
                    "problem_severity": q_trk.new_zeros(batch, num_q, 1),
                    "cause_embedding": q_trk.new_zeros(batch, num_q, self.cause_dim),
                    "predicted_gain": q_trk.new_zeros(batch, num_q),
                    "predicted_risk": q_trk.new_ones(batch, num_q),
                    "delta_Q": zeros_delta,
                }
                rel = q_trk.new_zeros(batch, num_q, 1)
                compressed.append(self._compress_report(dummy, rel))
                deltas.append(zeros_delta)
                rels.append(rel)
                gains.append(q_trk.new_zeros(batch, num_q))
                risks.append(q_trk.new_ones(batch, num_q))
        cos01 = _cosine(deltas[0], deltas[1])
        feat = torch.cat(
            (
                self.shared_proj(shared.float()),
                compressed[0],
                compressed[1],
                torch.stack(gains, dim=-1).float(),
                torch.stack(risks, dim=-1).float(),
                torch.cat(rels, dim=-1).float(),
                cos01.float(),
            ),
            dim=-1,
        )
        h = self.body(_finite(feat).to(dtype=shared.dtype))
        h32 = h.float()
        logits = self.action_head(h32)
        mask = logits.new_zeros(N_ACTION)
        mask[ACTION_NONE] = 1
        for i, on in enumerate(enabled):
            if on:
                mask[i + 1] = 1
        if len(enabled) >= 2 and enabled[0] and enabled[1]:
            mask[ACTION_BOTH] = 1
        logits = logits.masked_fill(mask.view(1, 1, -1) < 0.5, _neg_inf(logits))
        logits = logits.float()
        strength = torch.sigmoid(self.strength_head(h32)).squeeze(-1)
        conf = torch.sigmoid(self.conf_head(h32)).squeeze(-1)
        return {
            "action_logits": logits.to(dtype=shared.dtype),
            "correction_strength": _finite(strength).to(dtype=q_trk.dtype),
            "decision_confidence": _finite(conf).to(dtype=q_trk.dtype),
            "delta_cos": cos01,
        }


class HierarchicalOutput(NamedTuple):
    action: torch.Tensor
    action_logits: torch.Tensor
    strength: torch.Tensor
    confidence: torch.Tensor
    q_corr: torch.Tensor
    reports: Tuple[Optional[Dict[str, torch.Tensor]], ...]
    pred_gain: torch.Tensor
    pred_risk: torch.Tensor
    delta_stack: torch.Tensor
    delta_rel: torch.Tensor
    delta_cos: torch.Tensor
    enabled: Tuple[bool, bool]
    used_meta: bool
    stats: dict
    pred_joint_gain: Optional[torch.Tensor] = None
    pred_action_risk_logit: Optional[torch.Tensor] = None
    pred_action_risk: Optional[torch.Tensor] = None


def parse_hierarchical_kwargs(raw: Optional[dict] = None) -> dict:
    src = dict(raw or {})
    variant = str(src.get("variant", "custom")).strip().lower()
    temporal = bool(src.get("temporal_expert", True))
    visual = bool(src.get("visual_expert", True))
    meta = bool(src.get("meta_decision", True))
    if variant == "three_no_meta":
        temporal, visual, meta = True, True, False
    elif variant in ("three_meta", "full"):
        temporal = bool(src.get("temporal_expert", True))
        visual = bool(src.get("visual_expert", True))
        meta = bool(src.get("meta_decision", True))
        if variant == "three_meta":
            temporal, visual, meta = True, True, True
    elif variant == "single_temporal":
        temporal, visual, meta = True, False, False
    elif variant == "single_visual":
        temporal, visual, meta = False, True, False
    return {
        "enabled": bool(src.get("enabled", False)),
        "variant": variant,
        "hidden_dim": int(src.get("hidden_dim", DEFAULT_HIDDEN)),
        "cause_dim": int(src.get("cause_dim", DEFAULT_CAUSE_DIM)),
        "report_dim": int(src.get("report_dim", DEFAULT_REPORT_DIM)),
        "temporal_expert": temporal,
        "visual_expert": visual,
        "meta_decision": meta,
        "pareto_on_experts": bool(src.get("pareto_on_experts", False)),
        "serial_experts": bool(src.get("serial_experts", False)),
        "gain_loss_weight": float(src.get("gain_loss_weight", 1.0)),
        "decision_loss_weight": float(src.get("decision_loss_weight", 1.0)),
        "strength_loss_weight": float(src.get("strength_loss_weight", 0.5)),
        "oracle_epsilon": float(src.get("oracle_epsilon", DEFAULT_ORACLE_EPS)),
        "candidate_eval_enabled": bool(src.get("candidate_eval_enabled", True)),
        "candidate_eval_prob": float(src.get("candidate_eval_prob", 1.0)),
        "candidate_eval_max_experts": int(src.get("candidate_eval_max_experts", 3)),
        "apply_at_test": bool(src.get("apply_at_test", True)),
        "action_mix_enabled": bool(src.get("action_mix_enabled", False)),
        "action_mix_probs": tuple(
            float(v) for v in list(src.get("action_mix_probs", (0.25, 0.25, 0.25, 0.25)))
        ),
        "independent_seg_sup_explicit": bool(
            src["independent_seg_sup_explicit"]
            if "independent_seg_sup_explicit" in src
            else src.get("independent_seg_sup", False)
        ),
        "independent_seg_sup": bool(src.get("independent_seg_sup", False))
        or bool(src.get("exclusive_seg_sup", False)),
        "independent_strength": float(src.get("independent_strength", 1.0)),
        "exclusive_seg_sup": bool(src.get("exclusive_seg_sup", False)),
        "exclusive_temporal_thr": float(
            src.get("exclusive_temporal_thr", DEFAULT_EXCLUSIVE_TEMPORAL_THR)
        ),
        "exclusive_visual_thr": float(
            src.get("exclusive_visual_thr", DEFAULT_EXCLUSIVE_VISUAL_THR)
        ),
        "exclusive_occ_gate": float(
            src.get("exclusive_occ_gate", DEFAULT_EXCLUSIVE_OCC_GATE)
        ),
        "expert_only_train": bool(src.get("expert_only_train", False)),
        "infer_force_expert": str(src.get("infer_force_expert", "") or "").strip().lower(),
        "infer_force_strength": float(src.get("infer_force_strength", 1.0)),
        "gain_margin": float(src.get("gain_margin", DEFAULT_GAIN_MARGIN)),
        "joint_gain_hidden": int(src.get("joint_gain_hidden", DEFAULT_JOINT_GAIN_HIDDEN)),
        "joint_gain_only_train": bool(src.get("joint_gain_only_train", False)),
        "joint_gain_loss_weight": float(src.get("joint_gain_loss_weight", 1.0)),
        "action_risk_hidden": int(
            src.get("action_risk_hidden", DEFAULT_ACTION_RISK_HIDDEN)
        ),
        "action_risk_only_train": bool(src.get("action_risk_only_train", False)),
        "action_risk_loss_weight": float(src.get("action_risk_loss_weight", 1.0)),
        "risk_threshold": float(src.get("risk_threshold", DEFAULT_RISK_THRESHOLD)),
        "risk_threshold_mode": str(
            src.get("risk_threshold_mode", "fixed") or "fixed"
        ).strip().lower(),
        "risk_quantile": float(src.get("risk_quantile", 0.5)),
    }


class HierarchicalMultiExpertFramework(nn.Module):
    """REVIS experts: Temporal / Visual revision, Joint Gain, Action Risk."""
    def __init__(
        self,
        embed_dim: int,
        hidden_dim: int = DEFAULT_HIDDEN,
        cause_dim: int = DEFAULT_CAUSE_DIM,
        report_dim: int = DEFAULT_REPORT_DIM,
        temporal_expert: bool = True,
        visual_expert: bool = True,
        meta_decision: bool = True,
        action_mix_enabled: bool = False,
        action_mix_probs: Sequence[float] = (0.25, 0.25, 0.25, 0.25),
        joint_gain_hidden: int = DEFAULT_JOINT_GAIN_HIDDEN,
        action_risk_hidden: int = DEFAULT_ACTION_RISK_HIDDEN,
        **_ignored,
    ):
        super().__init__()
        hidden = max(int(hidden_dim), 8)
        self.embed_dim = int(embed_dim)
        self.hidden = hidden
        self.cause_dim = int(cause_dim)
        self.enabled_mask = (
            bool(temporal_expert),
            bool(visual_expert),
        )
        if not any(self.enabled_mask):
            raise ValueError("At least one reflection expert must be enabled.")
        self.use_meta = bool(meta_decision)
        self.action_mix_enabled = bool(action_mix_enabled)
        probs = tuple(float(v) for v in list(action_mix_probs) + [0, 0, 0, 0])[:4]
        self.action_mix_probs = probs
        self.encoder = SharedStateEncoder(embed_dim, hidden)
        h4 = self.encoder.h4
        # temporal: S_t, s_ctx, dhist, hist_flag
        self.temporal = (
            ReflectionExpert(hidden, embed_dim, 1 + h4 + h4 + 1, cause_dim)
            if self.enabled_mask[0]
            else None
        )
        # visual: s_obs, vis_h, dvis_h
        self.visual = (
            ReflectionExpert(hidden, embed_dim, 1 + h4 + h4, cause_dim)
            if self.enabled_mask[1]
            else None
        )
        self.meta = (
            MetaDecisionExpert(hidden, cause_dim, report_dim) if self.use_meta else None
        )
        self.joint_gain = JointGainHead(joint_gain_hidden)
        self.action_risk = ActionRiskHead(self.hidden, action_risk_hidden)

    def _blank_report(self, q_trk: torch.Tensor) -> Dict[str, torch.Tensor]:
        b, n, d = q_trk.shape
        return {
            "problem_logits": q_trk.new_zeros(b, n, N_PROBLEM),
            "problem_severity": q_trk.new_zeros(b, n, 1),
            "cause_embedding": q_trk.new_zeros(b, n, self.cause_dim),
            "delta_Q": q_trk.new_zeros(b, n, d),
            "predicted_gain": q_trk.new_zeros(b, n),
            "predicted_risk": q_trk.new_zeros(b, n),
        }

    def _mix_action(self, pick: torch.Tensor) -> torch.Tensor:
        if not (self.training and self.action_mix_enabled):
            return pick
        probs = torch.tensor(
            self.action_mix_probs, device=pick.device, dtype=torch.float32
        ).clamp_min(0.0)
        if not self.enabled_mask[0]:
            probs[ACTION_TEMPORAL] = 0
        if not self.enabled_mask[1]:
            probs[ACTION_VISUAL] = 0
        if not (self.enabled_mask[0] and self.enabled_mask[1]):
            probs[ACTION_BOTH] = 0
        if float(probs.sum()) <= 0:
            return pick
        probs = probs / probs.sum()
        return torch.multinomial(probs, pick.numel(), replacement=True).view_as(pick)

    def _heuristic_action(
        self,
        reports: Sequence[Optional[Dict[str, torch.Tensor]]],
        like: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, n, _ = like.shape
        gains = like.new_zeros(b, n, N_ACTION)
        for i, on in enumerate(self.enabled_mask):
            if on and reports[i] is not None:
                gains[:, :, i + 1] = reports[i]["predicted_gain"]
        action = gains.argmax(dim=-1)
        strength = like.new_ones(b, n)
        none = action == ACTION_NONE
        strength = torch.where(none, strength.new_zeros(strength.shape), strength)
        return action, strength

    def forward(
        self,
        q_trk: torch.Tensor,
        s_t: torch.Tensor,
        s_obs: torch.Tensor,
        vis_residual: torch.Tensor,
        delta_vis: torch.Tensor,
        delta_hist: torch.Tensor,
        occupancy: torch.Tensor,
        hist_available,
        *,
        execute: bool = True,
    ) -> HierarchicalOutput:
        if vis_residual.shape != q_trk.shape or delta_vis.shape != q_trk.shape:
            raise ValueError("visual tensors must match q_trk")
        if delta_hist.shape != q_trk.shape:
            raise ValueError("delta_hist must match q_trk")
        if torch.is_tensor(hist_available):
            hist_flag = hist_available.to(device=q_trk.device, dtype=q_trk.dtype)
            if hist_flag.dim() < 3:
                hist_flag = hist_flag.reshape(q_trk.shape[0], q_trk.shape[1], 1)
                if hist_flag.shape[1] == 1:
                    hist_flag = hist_flag.expand(-1, q_trk.shape[1], -1)
        else:
            hist_flag = q_trk.new_full(
                (q_trk.shape[0], q_trk.shape[1], 1),
                1.0 if bool(hist_available) else 0.0,
            )
        enc = self.encoder(
            q_trk,
            s_t,
            s_obs,
            vis_residual,
            delta_vis,
            delta_hist,
            occupancy,
            hist_flag,
        )
        shared = enc["shared"]
        reports: List[Optional[Dict[str, torch.Tensor]]] = [None, None]
        if self.temporal is not None:
            spec = torch.cat(
                (enc["s_t"], enc["s_ctx"], enc["dhist_h"], enc["hist_f"]), dim=-1
            )
            reports[0] = self.temporal(shared, spec)
        if self.visual is not None:
            spec = torch.cat((enc["s_obs"], enc["vis_h"], enc["dvis_h"]), dim=-1)
            reports[1] = self.visual(shared, spec)

        filled = tuple(
            r if r is not None else self._blank_report(q_trk) for r in reports
        )
        pred_gain = torch.stack([r["predicted_gain"] for r in filled], dim=-1)
        pred_risk = torch.stack([r["predicted_risk"] for r in filled], dim=-1)
        pred_joint_gain = self.joint_gain(
            enc["s_obs"],
            enc["s_t"],
            pred_gain[..., 0],
            pred_gain[..., 1],
        )
        pred_action_risk_logit = self.action_risk(shared)
        pred_action_risk = torch.sigmoid(pred_action_risk_logit.float()).to(
            dtype=pred_action_risk_logit.dtype
        )
        delta_stack = torch.stack([r["delta_Q"] for r in filled], dim=0)
        delta_rel = torch.stack(
            [_rel_norm(r["delta_Q"], q_trk).squeeze(-1) for r in filled], dim=-1
        )
        used_meta = bool(self.meta is not None)
        if used_meta:
            decision = self.meta(shared, reports, self.enabled_mask, q_trk)
            action_logits = decision["action_logits"]
            strength = decision["correction_strength"]
            conf = decision["decision_confidence"]
            action = action_logits.argmax(dim=-1)
            delta_cos = decision["delta_cos"]
        else:
            action, strength = self._heuristic_action(reports, q_trk)
            action_logits = q_trk.new_zeros(q_trk.shape[0], q_trk.shape[1], N_ACTION)
            for i, on in enumerate(self.enabled_mask):
                if on:
                    action_logits[:, :, i + 1] = filled[i]["predicted_gain"]
            conf = pred_gain.max(dim=-1).values.sigmoid()
            delta_cos = _cosine(filled[0]["delta_Q"], filled[1]["delta_Q"])
        action = self._mix_action(action)
        if not execute:
            action = torch.zeros_like(action)
            strength = torch.zeros_like(strength)
            q_corr = q_trk
        else:
            gathered = delta_stack.new_zeros(q_trk.shape)
            for i in range(N_EXPERT):
                hit = (action == (i + 1)).unsqueeze(-1)
                gathered = torch.where(hit, filled[i]["delta_Q"], gathered)
            scale = strength.unsqueeze(-1)
            q_corr = q_trk + scale * gathered
            q_corr = _finite(q_corr)
        with torch.no_grad():
            counts = [
                float((action == i).float().mean()) for i in range(N_ACTION)
            ]
        stats = {
            "action_none_ratio": counts[0],
            "action_temporal_ratio": counts[1],
            "action_visual_ratio": counts[2],
            "action_both_ratio": counts[3],
            "mean_strength": float(strength.detach().float().mean()),
            "mean_pred_gain_temporal": float(pred_gain[..., 0].detach().float().mean()),
            "mean_pred_gain_visual": float(pred_gain[..., 1].detach().float().mean()),
            "mean_pred_gain_joint": float(pred_joint_gain.detach().float().mean()),
            "mean_pred_risk_temporal": float(
                pred_action_risk[..., 0].detach().float().mean()
            ),
            "mean_pred_risk_visual": float(
                pred_action_risk[..., 1].detach().float().mean()
            ),
            "mean_pred_risk_joint": float(
                pred_action_risk[..., 2].detach().float().mean()
            ),
            "mean_delta_cos": float(delta_cos.detach().float().mean()),
            "used_meta": used_meta,
            "execute": bool(execute),
        }
        return HierarchicalOutput(
            action=action.long(),
            action_logits=action_logits,
            strength=strength,
            confidence=conf,
            q_corr=q_corr,
            reports=tuple(reports),
            pred_gain=pred_gain,
            pred_risk=pred_risk,
            delta_stack=delta_stack,
            delta_rel=delta_rel,
            delta_cos=delta_cos,
            enabled=self.enabled_mask,
            used_meta=used_meta,
            stats=stats,
            pred_joint_gain=pred_joint_gain,
            pred_action_risk_logit=pred_action_risk_logit,
            pred_action_risk=pred_action_risk,
        )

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
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        joint_prefix = prefix + "joint_gain."
        dropped = [key for key in list(missing_keys) if key.startswith(joint_prefix)]
        for key in dropped:
            missing_keys.remove(key)
        if dropped:
            logger.info(
                "JointGainHead missing in checkpoint (%s keys); kept random init.",
                len(dropped),
            )
        risk_prefix = prefix + "action_risk."
        present = [key for key in state_dict if key.startswith(risk_prefix)]
        missing_risk = [key for key in list(missing_keys) if key.startswith(risk_prefix)]
        if present:
            schema_key = risk_prefix + "schema"
            if schema_key in state_dict:
                got = int(state_dict[schema_key].reshape(-1)[0].item())
                if got != int(ACTION_RISK_SCHEMA):
                    raise RuntimeError(
                        "ActionRiskHead schema mismatch: "
                        f"got {got}, expected {ACTION_RISK_SCHEMA}."
                    )
            if missing_risk:
                raise RuntimeError(
                    "Incomplete ActionRiskHead in checkpoint: "
                    + ", ".join(missing_risk[:8])
                )
        else:
            for key in missing_risk:
                missing_keys.remove(key)
            if missing_risk:
                logger.info(
                    "ActionRiskHead missing in checkpoint (%s keys); "
                    "Gain-only mode keeps random init.",
                    len(missing_risk),
                )

    def parameter_count(self) -> int:
        return sum(int(p.numel()) for p in self.parameters())

    def count_macs(self, batch: int = 1, num_q: int = 200) -> int:
        """Approximate Linear MACs for one frame (no Decoder blocks)."""
        tokens = int(batch) * int(num_q)
        macs = 0
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                macs += _linear_macs(tokens, mod.in_features, mod.out_features)
        return macs


def hierarchical_cfg_from_node(node) -> dict:
    if node is None:
        return parse_hierarchical_kwargs({"enabled": False})
    return parse_hierarchical_kwargs(
        {
            "enabled": bool(getattr(node, "ENABLED", False)),
            "variant": str(getattr(node, "VARIANT", "full")),
            "hidden_dim": int(getattr(node, "HIDDEN_DIM", DEFAULT_HIDDEN)),
            "cause_dim": int(getattr(node, "CAUSE_DIM", DEFAULT_CAUSE_DIM)),
            "report_dim": int(getattr(node, "REPORT_DIM", DEFAULT_REPORT_DIM)),
            "temporal_expert": bool(getattr(node, "TEMPORAL_EXPERT", True)),
            "visual_expert": bool(getattr(node, "VISUAL_EXPERT", True)),
            "meta_decision": bool(getattr(node, "META_DECISION", True)),
            "pareto_on_experts": bool(getattr(node, "PARETO_ON_EXPERTS", False)),
            "serial_experts": bool(getattr(node, "SERIAL_EXPERTS", False)),
            "gain_loss_weight": float(getattr(node, "GAIN_LOSS_WEIGHT", 1.0)),
            "decision_loss_weight": float(getattr(node, "DECISION_LOSS_WEIGHT", 1.0)),
            "strength_loss_weight": float(getattr(node, "STRENGTH_LOSS_WEIGHT", 0.5)),
            "oracle_epsilon": float(getattr(node, "ORACLE_EPSILON", DEFAULT_ORACLE_EPS)),
            "candidate_eval_enabled": bool(getattr(node, "CANDIDATE_EVAL_ENABLED", True)),
            "candidate_eval_prob": float(getattr(node, "CANDIDATE_EVAL_PROB", 1.0)),
            "candidate_eval_max_experts": int(
                getattr(node, "CANDIDATE_EVAL_MAX_EXPERTS", 3)
            ),
            "apply_at_test": bool(getattr(node, "APPLY_AT_TEST", True)),
            "action_mix_enabled": bool(getattr(node, "ACTION_MIX_ENABLED", False)),
            "action_mix_probs": tuple(
                float(v)
                for v in list(
                    getattr(node, "ACTION_MIX_PROBS", (0.25, 0.25, 0.25, 0.25))
                )
            ),
            "independent_seg_sup": bool(getattr(node, "INDEPENDENT_SEG_SUP", False)),
            "independent_strength": float(getattr(node, "INDEPENDENT_STRENGTH", 1.0)),
            "exclusive_seg_sup": bool(getattr(node, "EXCLUSIVE_SEG_SUP", False)),
            "exclusive_temporal_thr": float(
                getattr(node, "EXCLUSIVE_TEMPORAL_THR", DEFAULT_EXCLUSIVE_TEMPORAL_THR)
            ),
            "exclusive_visual_thr": float(
                getattr(node, "EXCLUSIVE_VISUAL_THR", DEFAULT_EXCLUSIVE_VISUAL_THR)
            ),
            "exclusive_occ_gate": float(
                getattr(node, "EXCLUSIVE_OCC_GATE", DEFAULT_EXCLUSIVE_OCC_GATE)
            ),
            "expert_only_train": bool(getattr(node, "EXPERT_ONLY_TRAIN", False)),
            "infer_force_expert": str(
                getattr(node, "INFER_FORCE_EXPERT", "") or ""
            ).strip().lower(),
            "infer_force_strength": float(getattr(node, "INFER_FORCE_STRENGTH", 1.0)),
            "gain_margin": float(getattr(node, "GAIN_MARGIN", DEFAULT_GAIN_MARGIN)),
            "joint_gain_hidden": int(
                getattr(node, "JOINT_GAIN_HIDDEN", DEFAULT_JOINT_GAIN_HIDDEN)
            ),
            "joint_gain_only_train": bool(
                getattr(node, "JOINT_GAIN_ONLY_TRAIN", False)
            ),
            "joint_gain_loss_weight": float(
                getattr(node, "JOINT_GAIN_LOSS_WEIGHT", 1.0)
            ),
            "action_risk_hidden": int(
                getattr(node, "ACTION_RISK_HIDDEN", DEFAULT_ACTION_RISK_HIDDEN)
            ),
            "action_risk_only_train": bool(
                getattr(node, "ACTION_RISK_ONLY_TRAIN", False)
            ),
            "action_risk_loss_weight": float(
                getattr(node, "ACTION_RISK_LOSS_WEIGHT", 1.0)
            ),
            "risk_threshold": float(
                getattr(node, "RISK_THRESHOLD", DEFAULT_RISK_THRESHOLD)
            ),
            "risk_threshold_mode": str(
                getattr(node, "RISK_THRESHOLD_MODE", "fixed") or "fixed"
            ).strip().lower(),
            "risk_quantile": float(getattr(node, "RISK_QUANTILE", 0.5)),
            "net_utility_lambda": float(
                getattr(node, "NET_UTILITY_LAMBDA", DEFAULT_NET_UTILITY_LAMBDA)
            ),
        }
    )


def build_oracle_action(
    gains: torch.Tensor,
    enabled: Sequence[bool],
    epsilon: float = DEFAULT_ORACLE_EPS,
) -> torch.Tensor:
    """``action = argmax({0, G1, G2, G3})`` with NONE if all G <= epsilon.

    ``gains`` is ``[..., 3]``. Disabled experts are treated as -inf.
    """
    none = gains.new_zeros(gains.shape[:-1] + (1,))
    padded = [none]
    for i in range(N_EXPERT):
        col = gains[..., i : i + 1]
        if not enabled[i]:
            col = col.new_full(col.shape, float(_neg_inf(col)))
        padded.append(col)
    scores = torch.cat(padded, dim=-1)
    action = scores.argmax(dim=-1)
    best = scores[..., 1:].max(dim=-1).values
    return torch.where(best > float(epsilon), action, action.new_zeros(action.shape))


def build_strength_target(
    action: torch.Tensor,
    gains: torch.Tensor,
    delta_rel: torch.Tensor,
    epsilon: float = DEFAULT_ORACLE_EPS,
) -> torch.Tensor:
    """Map selected expert benefit to a [0, 1] strength label."""
    bshape = action.shape
    target = gains.new_zeros(bshape)
    for i in range(N_EXPERT):
        hit = action == (i + 1)
        g = gains[..., i]
        c = delta_rel[..., i].clamp_min(0.0)
        val = (g / (g.abs() + c + 1e-6)).clamp(0.0, 1.0)
        val = torch.where(g > float(epsilon), val, val.new_zeros(val.shape))
        target = torch.where(hit, val, target)
    return target


Revis = HierarchicalMultiExpertFramework
RiskConstrainedExpertRevision = HierarchicalMultiExpertFramework
