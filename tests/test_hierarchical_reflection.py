"""Forward checks for hierarchical multi-expert reflection."""
import importlib
import sys
import types
import unittest
from pathlib import Path

import torch

_VIDEO = Path(__file__).resolve().parents[1]


def _install_pkg(name: str, path: Path) -> None:
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    module.__package__ = name
    sys.modules[name] = module


def _load_revis_modules():
    if "revis.modeling.query_state_reflector" not in sys.modules:
        _install_pkg("revis", _VIDEO / "revis")
        _install_pkg("revis.modeling", _VIDEO / "revis" / "modeling")
        _install_pkg("revis.modeling.backbone", _VIDEO / "revis" / "modeling" / "backbone")
        _install_pkg("revis.modeling.decoders", _VIDEO / "revis" / "modeling" / "decoders")
        _install_pkg("revis.utils", _VIDEO / "revis" / "utils")
        importlib.import_module("revis.modeling.query_state_reflector")
    importlib.import_module("revis.modeling.decoders.video_decoder_online")
    importlib.import_module("revis.modeling.hierarchical_reflection")


_load_revis_modules()

from revis.modeling.decoders.video_decoder_online import Decoder  # noqa: E402
from revis.modeling.hierarchical_reflection import (  # noqa: E402
    ACTION_BOTH,
    ACTION_NONE,
    ACTION_RISK_SCHEMA,
    ACTION_TEMPORAL,
    ACTION_VISUAL,
    HierarchicalMultiExpertFramework,
    N_ACTION,
    N_CANDIDATE,
    N_EXPERT,
    N_PROBLEM,
    assign_risk_constrained_gain_action,
    build_oracle_action,
    load_action_risk_checkpoint,
    pack_action_risk_checkpoint,
    parse_hierarchical_kwargs,
)


def _make_decoder(**kwargs) -> Decoder:
    params = dict(
        embed_dim=32,
        hidden_dim=64,
        num_prefix_tokens=1,
        grid_size=(2, 2),
        patch_size=(4, 4),
        num_classes=2,
        num_q=3,
        num_blocks=2,
        masked_attn_enabled=False,
        interaction_indices=[0],
        lateral_projection="mlp",
        num_heads=4,
        decoder_pe="learnable",
        num_frames=3,
        suspicion=True,
        suspect_track_layers=1,
        suspect_occupancy_gate=False,
        query_strategy="adaptive_pareto",
        suspect_selective={
            "decision": {"enabled": False},
            "adaptive_pareto": {"candidates": (0.0, 0.25), "hidden_dim": 8},
            "hierarchical_reflection": {
                "enabled": True,
                "hidden_dim": 16,
                "cause_dim": 8,
                "report_dim": 8,
                "temporal_expert": True,
                "visual_expert": True,
                "meta_decision": True,
                "candidate_eval_enabled": True,
                "candidate_eval_prob": 1.0,
                "apply_at_test": True,
                "action_mix_enabled": False,
            },
        },
    )
    params.update(kwargs)
    return Decoder(**params)


def _features(decoder: Decoder, t: int = 3, bs: int = 1) -> torch.Tensor:
    n = decoder.num_prefix_tokens + decoder.grid_size[0] * decoder.grid_size[1]
    return torch.randn(bs * t, n, decoder.embed_dim)


class HierarchicalUnitTest(unittest.TestCase):
    def test_shapes_and_zero_init_delta(self):
        torch.manual_seed(0)
        net = HierarchicalMultiExpertFramework(
            embed_dim=32, hidden_dim=16, cause_dim=8, report_dim=8
        )
        b, n, d = 2, 4, 32
        q = torch.randn(b, n, d)
        ones = torch.ones(b, n, 1)
        out = net(
            q_trk=q,
            s_t=ones * 0.3,
            s_obs=ones * 0.4,
            vis_residual=torch.randn_like(q),
            delta_vis=torch.randn_like(q) * 0.01,
            delta_hist=torch.zeros_like(q),
            occupancy=ones,
            hist_available=False,
            execute=True,
        )
        self.assertEqual(tuple(out.q_corr.shape), (b, n, d))
        self.assertEqual(tuple(out.action.shape), (b, n))
        self.assertEqual(tuple(out.action_logits.shape), (b, n, N_ACTION))
        self.assertEqual(tuple(out.pred_gain.shape), (b, n, N_EXPERT))
        self.assertEqual(tuple(out.pred_joint_gain.shape), (b, n))
        self.assertEqual(tuple(out.pred_action_risk_logit.shape), (b, n, 3))
        self.assertEqual(tuple(out.pred_action_risk.shape), (b, n, 3))
        self.assertTrue(((out.pred_action_risk >= 0) & (out.pred_action_risk <= 1)).all())
        self.assertEqual(tuple(out.delta_stack.shape), (N_EXPERT, b, n, d))
        self.assertTrue(torch.allclose(out.q_corr, q, atol=1e-6))
        self.assertTrue(torch.isfinite(out.q_corr).all())
        for report in out.reports:
            self.assertEqual(tuple(report["problem_logits"].shape), (b, n, N_PROBLEM))
            self.assertEqual(tuple(report["delta_Q"].shape), (b, n, d))
            self.assertTrue(torch.allclose(report["delta_Q"], torch.zeros_like(q), atol=1e-6))

    def test_first_frame_execute_false_is_identity(self):
        net = HierarchicalMultiExpertFramework(embed_dim=16, hidden_dim=16)
        q = torch.randn(1, 5, 16)
        ones = torch.ones(1, 5, 1)
        out = net(
            q_trk=q,
            s_t=ones,
            s_obs=ones,
            vis_residual=torch.zeros_like(q),
            delta_vis=torch.zeros_like(q),
            delta_hist=torch.zeros_like(q),
            occupancy=ones,
            hist_available=False,
            execute=False,
        )
        self.assertTrue(torch.equal(out.q_corr, q))
        self.assertTrue((out.action == ACTION_NONE).all())
        self.assertTrue(torch.isfinite(out.q_corr).all())

    def test_meta_forward_under_fp16_autocast(self):
        from revis.modeling.hierarchical_reflection import _neg_inf

        half = torch.zeros(1, 2, 4, dtype=torch.float16)
        filled = half.masked_fill(torch.tensor([False, True, True, True]), _neg_inf(half))
        self.assertTrue(torch.isfinite(filled).all())
        if not torch.cuda.is_available():
            return
        net = HierarchicalMultiExpertFramework(
            embed_dim=32, hidden_dim=16, cause_dim=8, report_dim=8
        ).cuda()
        q = torch.randn(1, 3, 32, device="cuda")
        ones = torch.ones(1, 3, 1, device="cuda")
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            out = net(
                q_trk=q,
                s_t=ones,
                s_obs=ones,
                vis_residual=torch.zeros_like(q),
                delta_vis=torch.zeros_like(q),
                delta_hist=torch.zeros_like(q),
                occupancy=ones,
                hist_available=True,
                execute=True,
            )
        self.assertTrue(torch.isfinite(out.action_logits.float()).all())
        self.assertTrue(torch.isfinite(out.q_corr.float()).all())

    def test_oracle_none_when_gains_tiny(self):
        gains = torch.tensor([[[1e-6, 0.0, -0.2]]])
        action = build_oracle_action(gains, (True, True, True), epsilon=1e-4)
        self.assertEqual(int(action.item()), ACTION_NONE)

    def test_hier_gains_match_on_none_ref(self):
        from revis.criterion_revis import VideoSetCriterion

        class DummyMatcher:
            def __init__(self):
                self.last = None

            def __call__(self, outputs, targets):
                self.last = outputs
                return [(torch.tensor([0]), torch.tensor([0]))]

        matcher = DummyMatcher()
        crit = VideoSetCriterion(
            num_classes=2,
            matcher=matcher,
            weight_dict={},
            eos_coef=0.1,
            losses=["labels"],
            num_points=1,
            oversample_ratio=1.0,
            importance_sample_ratio=1.0,
            value_target="soft",
        )
        ref_logits = torch.zeros(1, 3, 3)
        ref_masks = torch.zeros(1, 3, 1, 2, 2)
        fallback = [(torch.tensor([1]), torch.tensor([1]))]
        got = crit._hier_none_indices(
            {"pred_logits_ref": ref_logits, "pred_masks_ref": ref_masks},
            [{}],
            fallback,
        )
        self.assertIs(matcher.last["pred_logits"], ref_logits)
        self.assertIs(matcher.last["pred_masks"], ref_masks)
        self.assertEqual(int(got[0][0].item()), 0)

class HierarchicalDecoderTest(unittest.TestCase):
    def test_forward_train_eval_and_nan(self):
        torch.manual_seed(1)
        decoder = _make_decoder()
        self.assertIsNotNone(decoder.hierarchical_reflector)
        n_new = decoder.hierarchical_reflector.parameter_count()
        macs = decoder.hierarchical_reflector.count_macs(batch=1, num_q=200)
        decoder.train()
        out = decoder.segmenter(_features(decoder), decoder.blocks, H=2, W=2, pe=decoder.pe)
        self.assertIn("pred_logits", out)
        self.assertIn("pred_hier_gain", out)
        self.assertIn("hier_risk_threshold", out)
        self.assertNotIn("pred_value", out)
        self.assertEqual(tuple(out["pred_hier_gain"].shape[-1:]), (N_EXPERT,))
        self.assertTrue(torch.isfinite(out["pred_masks"]).all())
        self.assertTrue(torch.isfinite(out["pred_logits"]).all())
        decoder.eval()
        with torch.no_grad():
            out_e = decoder.segmenter(
                _features(decoder), decoder.blocks, H=2, W=2, pe=decoder.pe
            )
        self.assertNotIn("pred_hier_gain", out_e)
        self.assertTrue(torch.isfinite(out_e["pred_masks"]).all())
        decoder._clear_memory()
        decoder.eval()
        with torch.no_grad():
            out0 = decoder.segmenter(
                _features(decoder, t=1), decoder.blocks, H=2, W=2, pe=decoder.pe
            )
        self.assertTrue(torch.isfinite(out0["pred_masks"]).all())
        orig = _make_decoder(
            suspect_selective={
                "decision": {"enabled": False},
                "adaptive_pareto": {"candidates": (0.0, 0.25), "hidden_dim": 8},
                "hierarchical_reflection": {"enabled": False},
            }
        )
        self.assertIsNone(orig.hierarchical_reflector)
        self.assertGreater(n_new, 0)
        self.assertGreater(macs, 0)
        print("HIER_PARAMS", n_new)
        print("HIER_MACS_B1_Q200", macs)

    def test_eval_skips_residual_when_apply_at_test_false(self):
        decoder = _make_decoder(
            suspect_selective={
                "decision": {"enabled": False},
                "adaptive_pareto": {"candidates": (0.0, 0.25), "hidden_dim": 8},
                "hierarchical_reflection": {
                    "enabled": True,
                    "hidden_dim": 16,
                    "cause_dim": 8,
                    "report_dim": 8,
                    "apply_at_test": False,
                    "candidate_eval_enabled": True,
                    "action_mix_enabled": False,
                },
            }
        )
        decoder.eval()
        with torch.no_grad():
            decoder.segmenter(_features(decoder), decoder.blocks, H=2, W=2, pe=decoder.pe)
        self.assertFalse(bool(decoder.last_hier_stats["execute"]))

    def test_independent_fills_tv_sum_as_both(self):
        decoder = _make_decoder(
            suspect_selective={
                "decision": {"enabled": False},
                "adaptive_pareto": {"candidates": (0.0, 0.25), "hidden_dim": 8},
                "hierarchical_reflection": {
                    "enabled": True,
                    "hidden_dim": 16,
                    "cause_dim": 8,
                    "report_dim": 8,
                    "meta_decision": False,
                    "exclusive_seg_sup": True,
                    "independent_strength": 1.0,
                    "candidate_eval_enabled": False,
                    "action_mix_enabled": False,
                },
            }
        )
        decoder.train()
        out = decoder.segmenter(
            _features(decoder), decoder.blocks, H=2, W=2, pe=decoder.pe
        )
        masks = out.get("pred_masks_experts")
        self.assertIsInstance(masks, list)
        self.assertEqual(len(masks), N_CANDIDATE)
        self.assertIsNotNone(masks[0])
        self.assertIsNotNone(masks[1])
        self.assertIsNotNone(masks[2])

    def test_independent_seg_sup_keeps_expert_graph(self):
        decoder = _make_decoder(
            suspect_selective={
                "decision": {"enabled": False},
                "adaptive_pareto": {"candidates": (0.0, 0.25), "hidden_dim": 8},
                "hierarchical_reflection": {
                    "enabled": True,
                    "hidden_dim": 16,
                    "cause_dim": 8,
                    "report_dim": 8,
                    "independent_seg_sup": True,
                    "independent_strength": 1.0,
                    "candidate_eval_enabled": False,
                    "action_mix_enabled": False,
                },
            }
        )
        decoder.train()
        out = decoder.segmenter(_features(decoder), decoder.blocks, H=2, W=2, pe=decoder.pe)
        self.assertFalse(out["pred_masks"].requires_grad)
        masks = out.get("pred_masks_experts")
        self.assertIsInstance(masks, list)
        self.assertEqual(len(masks), N_CANDIDATE)
        for item in masks:
            self.assertIsNotNone(item)
            self.assertTrue(item.requires_grad)

    def test_expert_delta_param_filter(self):
        from revis.modeling.query_state_reflector import is_expert_delta_param

        self.assertTrue(
            is_expert_delta_param(
                "backbone.decoder.hierarchical_reflector.visual.sol_out.weight"
            )
        )
        self.assertTrue(
            is_expert_delta_param(
                "backbone.decoder.hierarchical_reflector.temporal.sol_in.bias"
            )
        )
        self.assertFalse(
            is_expert_delta_param(
                "backbone.decoder.hierarchical_reflector.object.body.net.0.weight"
            )
        )
        self.assertTrue(
            is_expert_delta_param(
                "backbone.decoder.hierarchical_reflector.visual.problem_head.weight"
            )
        )
        self.assertFalse(
            is_expert_delta_param(
                "backbone.decoder.hierarchical_reflector.visual.gain_head.weight"
            )
        )
        self.assertFalse(
            is_expert_delta_param(
                "backbone.decoder.hierarchical_reflector.encoder.out.weight"
            )
        )
        self.assertFalse(
            is_expert_delta_param(
                "backbone.decoder.hierarchical_reflector.meta.action_head.weight"
            )
        )
        self.assertFalse(
            is_expert_delta_param("backbone.decoder.blocks.3.attn.qkv.weight")
        )
        self.assertFalse(
            is_expert_delta_param(
                "backbone.decoder.hierarchical_reflector.joint_gain.net.0.weight"
            )
        )

    def test_joint_gain_detach_and_ckpt_and_freeze(self):
        from revis.modeling.query_state_reflector import (
            freeze_non_hier_gain_parameters,
            freeze_non_joint_gain_parameters,
            is_hier_gain_param,
            is_joint_gain_param,
        )

        net = HierarchicalMultiExpertFramework(
            embed_dim=16, hidden_dim=16, cause_dim=8, report_dim=8
        )
        q = torch.randn(1, 3, 16)
        ones = torch.ones(1, 3, 1)
        g_t = net.temporal.gain_head.weight
        g_v = net.visual.gain_head.weight
        out = net(
            q_trk=q,
            s_t=ones * 0.2,
            s_obs=ones * 0.4,
            vis_residual=torch.randn_like(q),
            delta_vis=torch.randn_like(q) * 0.01,
            delta_hist=torch.zeros_like(q),
            occupancy=ones,
            hist_available=True,
            execute=False,
        )
        (out.pred_joint_gain.sum() + out.pred_gain.sum()).backward()
        self.assertIsNotNone(net.joint_gain.net[0].weight.grad)
        self.assertIsNotNone(g_t.grad)
        net.zero_grad()
        out = net(
            q_trk=q,
            s_t=ones * 0.2,
            s_obs=ones * 0.4,
            vis_residual=torch.randn_like(q),
            delta_vis=torch.randn_like(q) * 0.01,
            delta_hist=torch.zeros_like(q),
            occupancy=ones,
            hist_available=True,
            execute=False,
        )
        out.pred_joint_gain.sum().backward()
        self.assertIsNotNone(net.joint_gain.net[0].weight.grad)
        self.assertIsNone(net.temporal.gain_head.weight.grad)
        self.assertIsNone(net.visual.gain_head.weight.grad)
        self.assertIsNone(net.temporal.sol_out.weight.grad)

        class Wrap(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.backbone = torch.nn.Module()
                self.backbone.decoder = torch.nn.Module()
                self.backbone.decoder.hierarchical_reflector = inner

        wrapped = Wrap(net)
        freeze_non_joint_gain_parameters(wrapped)
        for name, param in wrapped.named_parameters():
            if is_joint_gain_param(name):
                self.assertTrue(param.requires_grad)
            else:
                self.assertFalse(param.requires_grad)
        freeze_non_hier_gain_parameters(wrapped)
        for name, param in wrapped.named_parameters():
            if is_hier_gain_param(name):
                self.assertTrue(param.requires_grad)
            else:
                self.assertFalse(param.requires_grad)
                self.assertFalse(is_joint_gain_param(name) and param.requires_grad)

        missing = {
            k: v
            for k, v in net.state_dict().items()
            if not k.startswith("joint_gain.")
        }
        fresh = HierarchicalMultiExpertFramework(
            embed_dim=16, hidden_dim=16, cause_dim=8, report_dim=8
        )
        incompatible = fresh.load_state_dict(missing, strict=False)
        leftover = [
            k for k in incompatible.missing_keys if not k.startswith("joint_gain.")
        ]
        self.assertEqual(leftover, [])
        decoder = _make_decoder(
            suspect_selective={
                "decision": {"enabled": False},
                "adaptive_pareto": {"candidates": (0.0, 0.25), "hidden_dim": 8},
                "hierarchical_reflection": {
                    "enabled": True,
                    "hidden_dim": 16,
                    "cause_dim": 8,
                    "report_dim": 8,
                    "meta_decision": False,
                    "apply_at_test": True,
                    "exclusive_seg_sup": True,
                    "exclusive_occ_gate": 0.5,
                },
            }
        )
        decoder.eval()
        with torch.no_grad():
            decoder.segmenter(_features(decoder), decoder.blocks, H=2, W=2, pe=decoder.pe)
            out = decoder.segmenter(
                _features(decoder), decoder.blocks, H=2, W=2, pe=decoder.pe
            )
        self.assertEqual(tuple(out["pred_masks"].shape[:2]), (1, 3))
        self.assertIn("mean_pred_gain_joint", decoder.last_hier_stats)

    def test_risk_constrained_selector_cases(self):
        occ = torch.tensor([[0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.1]])
        gain = torch.tensor(
            [
                [
                    [0.40, 0.10, 0.0],
                    [0.10, 0.50, 0.0],
                    [0.10, 0.20, 0.0],
                    [0.30, 0.20, 0.0],
                    [-0.10, -0.20, 0.0],
                    [0.10, 0.40, 0.0],
                    [0.90, 0.90, 0.0],
                ]
            ]
        )
        joint = torch.tensor([[0.20, 0.20, 0.80, 0.10, -0.05, 0.05, 0.90]])
        risk = torch.tensor(
            [
                [
                    [0.90, 0.05, 0.05],
                    [0.05, 0.05, 0.05],
                    [0.05, 0.05, 0.90],
                    [0.90, 0.90, 0.90],
                    [0.05, 0.05, 0.05],
                    [0.90, 0.05, 0.90],
                    [0.01, 0.01, 0.01],
                ]
            ]
        )
        pick, rejected = assign_risk_constrained_gain_action(
            gain, occ, joint, risk, occ_gate=0.5, risk_threshold=0.20
        )
        self.assertEqual(int(pick[0, 0]), ACTION_BOTH)
        self.assertEqual(int(pick[0, 1]), ACTION_VISUAL)
        self.assertEqual(int(pick[0, 2]), ACTION_VISUAL)
        self.assertEqual(int(pick[0, 3]), ACTION_NONE)
        self.assertEqual(int(pick[0, 4]), ACTION_NONE)
        self.assertEqual(int(pick[0, 5]), ACTION_VISUAL)
        self.assertEqual(int(pick[0, 6]), ACTION_NONE)
        self.assertTrue(bool(rejected[0, 0, 0]))
        self.assertTrue(bool(rejected[0, 2, 2]))

    def test_action_risk_only_grads_and_ckpt(self):
        from revis.modeling.query_state_reflector import (
            freeze_non_action_risk_parameters,
            is_action_risk_param,
            is_hier_gain_param,
            is_joint_gain_param,
        )

        net = HierarchicalMultiExpertFramework(
            embed_dim=16, hidden_dim=16, cause_dim=8, report_dim=8
        )
        q = torch.randn(1, 3, 16)
        ones = torch.ones(1, 3, 1)
        out = net(
            q_trk=q,
            s_t=ones * 0.2,
            s_obs=ones * 0.4,
            vis_residual=torch.randn_like(q),
            delta_vis=torch.randn_like(q) * 0.01,
            delta_hist=torch.zeros_like(q),
            occupancy=ones,
            hist_available=True,
            execute=False,
        )
        out.pred_action_risk_logit.sum().backward()
        self.assertIsNotNone(net.action_risk.net[0].weight.grad)
        self.assertIsNone(net.temporal.gain_head.weight.grad)
        self.assertIsNone(net.joint_gain.net[0].weight.grad)
        self.assertIsNone(net.temporal.sol_out.weight.grad)
        self.assertIsNone(net.encoder.out.weight.grad)

        class Wrap(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.backbone = torch.nn.Module()
                self.backbone.decoder = torch.nn.Module()
                self.backbone.decoder.hierarchical_reflector = inner

        wrapped = Wrap(net)
        freeze_non_action_risk_parameters(wrapped)
        for name, param in wrapped.named_parameters():
            if is_action_risk_param(name):
                self.assertTrue(param.requires_grad)
            else:
                self.assertFalse(param.requires_grad)
                self.assertFalse(is_joint_gain_param(name) and param.requires_grad)
                self.assertFalse(is_hier_gain_param(name) and param.requires_grad)

        missing = {
            k: v
            for k, v in net.state_dict().items()
            if not k.startswith("action_risk.")
        }
        fresh = HierarchicalMultiExpertFramework(
            embed_dim=16, hidden_dim=16, cause_dim=8, report_dim=8
        )
        incompatible = fresh.load_state_dict(missing, strict=False)
        leftover = [
            k
            for k in incompatible.missing_keys
            if not k.startswith("action_risk.") and not k.startswith("joint_gain.")
        ]
        self.assertEqual(leftover, [])
        blob = pack_action_risk_checkpoint(net, source_gain_ckpt="gain.pth", iteration=1)
        load_action_risk_checkpoint(fresh, blob)
        bad = dict(blob)
        bad["schema"] = ACTION_RISK_SCHEMA + 1
        with self.assertRaises(RuntimeError):
            load_action_risk_checkpoint(fresh, bad)

    def test_risk_constrained_eval_hist_accumulates(self):
        decoder = _make_decoder(
            suspect_selective={
                "decision": {"enabled": False},
                "adaptive_pareto": {"candidates": (0.0, 0.25), "hidden_dim": 8},
                "hierarchical_reflection": {
                    "enabled": True,
                    "hidden_dim": 16,
                    "cause_dim": 8,
                    "report_dim": 8,
                    "meta_decision": False,
                    "apply_at_test": True,
                    "exclusive_seg_sup": True,
                    "exclusive_occ_gate": 0.5,
                    "risk_threshold": 0.20,
                },
            }
        )
        decoder.eval()
        decoder.reset_infer_action_hist()
        with torch.no_grad():
            decoder.segmenter(_features(decoder), decoder.blocks, H=2, W=2, pe=decoder.pe)
            decoder.segmenter(_features(decoder), decoder.blocks, H=2, W=2, pe=decoder.pe)
        hist = decoder.infer_action_hist_summary()
        self.assertGreater(int(hist.get("n_occ", 0)), 0)
        ratios = (
            hist["action_none_ratio"]
            + hist["action_temporal_ratio"]
            + hist["action_visual_ratio"]
            + hist["action_joint_ratio"]
        )
        self.assertAlmostEqual(ratios, 1.0, places=5)
        self.assertIn("risk_rejected_temporal_count", hist)
        self.assertAlmostEqual(float(hist["risk_threshold"]), 0.20, places=5)
        self.assertEqual(hist.get("decision_policy"), "revis")
        self.assertEqual(
            decoder.last_hier_stats.get("override_policy"), "revis"
        )
        self.assertNotIn("exclusive_none_ratio", decoder.last_hier_stats)
        self.assertIn("risk_constraint_pass_ratio", hist)
        self.assertIn("gain_pred_mean_T", hist)
        self.assertIn("applied_l2_mean", hist)


if __name__ == "__main__":
    unittest.main()
