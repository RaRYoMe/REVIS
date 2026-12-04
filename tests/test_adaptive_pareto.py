"""Forward checks for QUERY_STRATEGY=revis."""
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
    importlib.import_module("revis.modeling.adaptive_pareto")
    importlib.import_module("revis.modeling.proposed_query_strategy")


_load_revis_modules()

from revis.modeling.adaptive_pareto import (  # noqa: E402
    DEFAULT_HIST_ETA,
    DEFAULT_TREND_BETA,
    DEFAULT_VIS_RELIABILITY_INIT_BIAS,
    DECISION_SCORE_NET_UTILITY,
    MODE_BOTH,
    MODE_HIST,
    MODE_NONE,
    MODE_VIS,
    VALUE_FEATURE_SCHEMA_ID,
    VisualReliabilityGate,
    action_mode_from_lambda_alpha,
    apply_train_action_override,
    build_observed_value_targets,
    catalog_index_for_mode,
    apply_decided_correction,
    build_reflect_evidence,
    combined_correction_update,
    committed_history_delta,
    compute_entry_velocity,
    compute_query_discrepancy,
    compute_temporal_prior,
    correction_cost,
    correction_direction,
    count_nonzero_action_groups,
    history_prediction_residual_delta,
    history_trend_ready,
    last_dim_layer_norm,
    reliability_guided_vis_delta,
    summarize_infer_value_stats,
    decide_correction_action,
    generate_joint_catalog,
    observation_evidence,
    predict_query_reference,
    select_pareto_action,
    update_suspect_state,
)
from revis.modeling.query_state_reflector import (  # noqa: E402
    decoder_and_reflector_param_groups,
    freeze_non_decoder_parameters,
    freeze_non_reflector_parameters,
    freeze_non_value_estimator_parameters,
    reflector_only_param_groups,
)
from revis.modeling.decoders.video_decoder_online import Decoder  # noqa: E402
from revis.modeling.proposed_query_strategy import parse_query_strategy  # noqa: E402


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
    )
    params.update(kwargs)
    return Decoder(**params)


def _features(decoder: Decoder, t: int = 3, bs: int = 1) -> torch.Tensor:
    n = decoder.num_prefix_tokens + decoder.grid_size[0] * decoder.grid_size[1]
    return torch.randn(bs * t, n, decoder.embed_dim)


def _nonzero_reflector(decoder: Decoder) -> None:
    torch.nn.init.normal_(decoder.query_reflector.out_proj.weight, std=0.08)
    decoder.query_reflector.out_proj.bias.data.zero_()
    decoder.query_reflector.gate.bias.data.fill_(4.0)
    decoder.query_reflector.reflect_gamma.data.fill_(4.0)
    decoder.query_reflector.inject_gamma.data.fill_(4.0)


class ParseTest(unittest.TestCase):
    def test_parse_includes_adaptive_pareto(self):
        self.assertEqual(parse_query_strategy("revis"), "revis")
        self.assertEqual(parse_query_strategy("adaptive_pareto"), "revis")
        with self.assertRaises(ValueError):
            parse_query_strategy("original")


class AdaptiveParetoBranchTest(unittest.TestCase):
    def _decoder(self, **kwargs) -> Decoder:
        params = dict(
            suspicion=True,
            num_blocks=2,
            suspect_track_layers=1,
            suspect_occupancy_gate=False,
            query_strategy="adaptive_pareto",
            suspect_selective={
                "decision": {"enabled": False},
                "adaptive_pareto": {
                    "candidates": (0.0, 0.25, 0.5, 1.0),
                    "hidden_dim": 16,
                    "explore_eps": 0.0,
                },
            },
        )
        params.update(kwargs)
        return _make_decoder(**params)

    def test_builds_and_forwards(self):
        decoder = self._decoder()
        _nonzero_reflector(decoder)
        decoder.train()
        out = decoder.segmenter(_features(decoder), decoder.blocks, H=2, W=2, pe=decoder.pe)
        self.assertIn("pred_logits", out)
        self.assertIn("pred_masks", out)
        self.assertIn("pred_value", out)
        self.assertIn("pred_value_lambda", out)
        self.assertIn("pred_value_alpha", out)
        self.assertEqual(out["pred_value_lambda"].shape[:3], out["pred_value"].shape[:3])
        self.assertEqual(out["pred_value_alpha"].shape, out["pred_value_lambda"].shape)
        self.assertEqual(int(out["pred_value"].shape[-1]), 16)
        self.assertEqual(int(out["pred_value_candidates"].numel()), 16)
        self.assertEqual(int(out["pred_value_alpha_candidates"].numel()), 16)
        self.assertEqual(out["pred_logits"].shape[1], 3)

    def test_train_eval_main_predictions_match_without_explore(self):
        torch.manual_seed(0)
        decoder = self._decoder()
        _nonzero_reflector(decoder)
        decoder.query_reflector.value_estimator.net[-1].weight.data.fill_(0.2)
        decoder.query_reflector.value_estimator.net[-1].bias.data.fill_(0.1)
        x = _features(decoder, t=3)
        decoder.train()
        out_tr = decoder.segmenter(x, decoder.blocks, H=2, W=2, pe=decoder.pe)
        decoder.eval()
        with torch.no_grad():
            out_ev = decoder.segmenter(x, decoder.blocks, H=2, W=2, pe=decoder.pe)
        self.assertTrue(torch.allclose(out_tr["pred_masks"], out_ev["pred_masks"], atol=1e-5))
        self.assertTrue(torch.allclose(out_tr["pred_logits"], out_ev["pred_logits"], atol=1e-5))

    def test_eval_omits_labels_and_value_tensors(self):
        decoder = self._decoder()
        _nonzero_reflector(decoder)
        decoder.eval()
        with torch.no_grad():
            out = decoder.segmenter(_features(decoder), decoder.blocks, H=2, W=2, pe=decoder.pe)
        self.assertNotIn("pred_value", out)
        self.assertNotIn("pred_masks_ref", out)
        self.assertIsNotNone(decoder.last_value_stats)
        self.assertIn("lambda_group", decoder.last_value_stats)
        self.assertFalse(decoder.last_value_stats["has_target"])

    def test_first_frame_skips_correction(self):
        decoder = self._decoder()
        _nonzero_reflector(decoder)
        calls = {"n": 0}
        orig = decoder.query_reflector.apply_correction

        def _counted(base, delta, lambda_sel=None):
            calls["n"] += 1
            return orig(base, delta, lambda_sel=lambda_sel)

        decoder.query_reflector.apply_correction = _counted
        decoder.train()
        decoder.segmenter(_features(decoder, t=3), decoder.blocks, H=2, W=2, pe=decoder.pe)
        self.assertEqual(calls["n"], 2)

    def test_missing_history_is_identity(self):
        prior, valid = compute_temporal_prior(None, torch.zeros(1, 2, 1))
        self.assertFalse(bool(valid.any()))
        self.assertTrue(torch.equal(prior, torch.zeros(1, 2, 1)))
        q_pred, ok = predict_query_reference(torch.zeros(1, 2, 4), has_history=False)
        self.assertFalse(ok)
        self.assertIsNotNone(q_pred)
        self.assertTrue(torch.equal(q_pred, torch.zeros(1, 2, 4)))

    def test_prediction_is_native_entry_without_trend(self):
        entry = torch.randn(1, 2, 4)
        q_pred, ok = predict_query_reference(entry, has_history=True)
        self.assertTrue(ok)
        self.assertIs(q_pred, entry)

    def test_suspect_inertia_mixes_history_and_observation(self):
        prior = torch.ones(1, 2, 1) * 0.8
        obs = torch.ones(1, 2, 1) * 0.2
        valid = torch.ones(1, 2, 1, dtype=torch.bool)
        mixed = update_suspect_state(prior, obs, valid, rho=0.5)
        self.assertTrue(torch.allclose(mixed, torch.full_like(obs, 0.5)))
        cold = update_suspect_state(prior, obs, torch.zeros_like(valid), rho=0.5)
        self.assertTrue(torch.equal(cold, obs))

    def test_observation_evidence_uses_predict_minus_observe(self):
        q_pred = torch.zeros(1, 2, 4)
        y_t = torch.zeros(1, 2, 4)
        y_t[..., 0] = 3.0
        residual, s_obs = observation_evidence(y_t, q_pred)
        self.assertTrue(torch.allclose(residual, y_t - q_pred))
        self.assertTrue((s_obs >= 0).all() and (s_obs <= 1).all())

    def test_correction_enters_output_path(self):
        torch.manual_seed(6)
        from revis.modeling.query_state_reflector import QueryStateReflector

        decoder = self._decoder()
        _nonzero_reflector(decoder)
        decoder.query_reflector.value_estimator.net[-1].weight.data.fill_(0.5)
        decoder.query_reflector.value_estimator.net[-1].bias.data.fill_(0.5)
        features = _features(decoder)
        decoder.train()

        def _ones(base, delta, lambda_sel=None):
            return QueryStateReflector.apply_correction(
                decoder.query_reflector,
                base,
                delta,
                lambda_sel=base.new_ones(base.shape[0], base.shape[1], 1),
            )

        decoder.query_reflector.apply_correction = _ones
        out_one = decoder.segmenter(features.clone(), decoder.blocks, H=2, W=2, pe=decoder.pe)

        decoder2 = self._decoder()
        decoder2.load_state_dict(decoder.state_dict(), strict=True)
        decoder2.train()

        def _zeros(base, delta, lambda_sel=None):
            return QueryStateReflector.apply_correction(
                decoder2.query_reflector,
                base,
                delta,
                lambda_sel=base.new_zeros(base.shape[0], base.shape[1], 1),
            )

        decoder2.query_reflector.apply_correction = _zeros
        out_zero = decoder2.segmenter(features.clone(), decoder2.blocks, H=2, W=2, pe=decoder2.pe)
        self.assertFalse(torch.equal(out_one["pred_masks"], out_zero["pred_masks"]))

    def test_one_apply_correction_per_later_frame(self):
        decoder = self._decoder()
        _nonzero_reflector(decoder)
        calls = {"n": 0}
        orig = decoder.query_reflector.apply_correction

        def _counted(base, delta, lambda_sel=None):
            calls["n"] += 1
            return orig(base, delta, lambda_sel=lambda_sel)

        decoder.query_reflector.apply_correction = _counted
        decoder.eval()
        with torch.no_grad():
            decoder.segmenter(_features(decoder, t=3), decoder.blocks, H=2, W=2, pe=decoder.pe)
        self.assertEqual(calls["n"], 2)

    def test_no_entry_inject(self):
        decoder = self._decoder()
        _nonzero_reflector(decoder)
        calls = {"n": 0}
        orig = decoder.query_reflector.inject

        def _count(*args, **kwargs):
            calls["n"] += 1
            return orig(*args, **kwargs)

        decoder.query_reflector.inject = _count
        decoder.segmenter(_features(decoder), decoder.blocks, H=2, W=2, pe=decoder.pe)
        self.assertEqual(calls["n"], 0)

    def test_reflect_does_not_write_query(self):
        decoder = self._decoder()
        _nonzero_reflector(decoder)
        calls = {"n": 0}
        orig = decoder.query_reflector.reflect

        def _count(*args, **kwargs):
            calls["n"] += 1
            return orig(*args, **kwargs)

        decoder.query_reflector.reflect = _count
        decoder.segmenter(_features(decoder), decoder.blocks, H=2, W=2, pe=decoder.pe)
        self.assertEqual(calls["n"], 0)

    def test_gradients_reach_reflector_and_value_estimator(self):
        torch.manual_seed(9)
        decoder = self._decoder()
        _nonzero_reflector(decoder)
        decoder.query_reflector.value_estimator.net[-1].weight.data.fill_(0.2)
        decoder.train()
        out = decoder.segmenter(_features(decoder), decoder.blocks, H=2, W=2, pe=decoder.pe)
        loss = out["pred_logits"].float().pow(2).mean() + out["pred_masks"].float().pow(2).mean()
        if "pred_value" in out:
            loss = loss + out["pred_value"].float().pow(2).mean()
        loss.backward()
        gamma = decoder.query_reflector.reflect_gamma.grad
        out_proj = decoder.query_reflector.out_proj.weight.grad
        value_w = decoder.query_reflector.value_estimator.net[0].weight.grad
        self.assertIsNotNone(gamma)
        self.assertIsNotNone(out_proj)
        self.assertGreater(gamma.abs().sum().item() + out_proj.abs().sum().item(), 0.0)
        self.assertIsNotNone(value_w)
        self.assertGreater(value_w.abs().sum().item(), 0.0)

    def test_official_checkpoint_reloads(self):
        src = self._decoder()
        dst = self._decoder()
        incompatible = dst.load_state_dict(src.state_dict(), strict=True)
        self.assertEqual(incompatible.missing_keys, [])
        self.assertEqual(incompatible.unexpected_keys, [])

    def test_fp16_candidates_still_see_lambda_zero(self):
        gain = torch.zeros(4, 1, 2, dtype=torch.float16)
        cost = torch.tensor(
            [[[0.0, 0.0]], [[0.1, 0.1]], [[0.2, 0.2]], [[0.3, 0.3]]],
            dtype=torch.float16,
        )
        cand = torch.tensor([0.0, 0.25, 0.5, 1.0], dtype=torch.float16)
        lam, aux = select_pareto_action(gain, cost, cand, training=False)
        self.assertTrue(torch.equal(aux["pick"], torch.zeros_like(aux["pick"])))
        self.assertTrue(torch.allclose(lam.float(), torch.zeros_like(lam, dtype=torch.float32)))

    def test_pareto_picks_zero_without_positive_gain(self):
        gain = torch.tensor([[[-0.1, -0.2]], [[-0.05, -0.01]], [[-0.2, -0.3]], [[-0.4, -0.1]]])
        cost = torch.tensor([[[0.0, 0.0]], [[0.1, 0.1]], [[0.2, 0.2]], [[0.3, 0.3]]])
        cand = torch.tensor([0.0, 0.25, 0.5, 1.0])
        lam, aux = select_pareto_action(gain, cost, cand, training=False)
        self.assertTrue(torch.equal(lam, torch.zeros_like(lam)))
        self.assertTrue(torch.equal(aux["pick"], torch.zeros_like(aux["pick"])))

    def test_pareto_zero_suspicion_ranks_but_does_not_veto(self):
        gain = torch.tensor([[[0.0, 0.0]], [[0.4, 0.4]], [[0.5, 0.5]], [[0.2, 0.2]]])
        cost = torch.tensor([[[0.0, 0.0]], [[0.1, 0.1]], [[0.2, 0.2]], [[0.3, 0.3]]])
        cand = torch.tensor([0.0, 0.25, 0.5, 1.0])
        suspicion = torch.tensor([[0.0, 1.0]])
        lam, aux = select_pareto_action(
            gain, cost, cand, suspicion=suspicion, training=False
        )
        self.assertTrue(torch.allclose(lam[0, 0], torch.zeros(1)))
        self.assertGreater(float(lam[0, 1]), 0.0)
        self.assertFalse(bool(aux["suspect_on"][0, 0]))
        self.assertTrue(bool(aux["suspect_on"][0, 1]))
        self.assertTrue(bool(aux["feasible"][1, 0, 0]))

    def test_low_occupancy_does_not_veto_nonzero_lambda(self):
        gain = torch.tensor([[[0.0]], [[0.4]], [[0.8]], [[0.2]]])
        cost = torch.tensor([[[0.0]], [[0.1]], [[0.2]], [[0.3]]])
        cand = torch.tensor([0.0, 0.25, 0.5, 1.0])
        occ = torch.tensor([[0.1]])
        lam, aux = select_pareto_action(
            gain, cost, cand, occupancy=occ, training=False
        )
        self.assertGreater(float(lam), 0.0)
        self.assertTrue(bool(aux["feasible"][1, 0, 0]))

    def test_training_explore_samples_unsuspected_slots(self):
        torch.manual_seed(0)
        gain = torch.zeros(4, 8, 5)
        cost = torch.tensor([0.0, 0.1, 0.2, 0.3]).view(4, 1, 1).expand(4, 8, 5)
        cand = torch.tensor([0.0, 0.25, 0.5, 1.0])
        suspicion = torch.zeros(8, 5)
        lam, aux = select_pareto_action(
            gain, cost, cand, suspicion=suspicion, training=True, explore_eps=1.0
        )
        self.assertTrue(torch.allclose(lam.squeeze(-1), cand[aux["pick"]]))
        self.assertGreater(float(lam.max()), 0.0)

    def test_discrepancy_is_zero_for_identical_queries(self):
        q = torch.randn(2, 3, 8)
        d = compute_query_discrepancy(q, q.clone())
        self.assertTrue(torch.allclose(d, torch.zeros_like(d), atol=1e-6))

    def test_train_always_builds_l0_reference(self):
        decoder = self._decoder()
        _nonzero_reflector(decoder)
        decoder.train()
        out = decoder.segmenter(_features(decoder), decoder.blocks, H=2, W=2, pe=decoder.pe)
        self.assertIn("pred_masks_ref", out)
        self.assertIn("pred_logits_ref", out)

    def test_observe_residual_is_additive_visual_update(self):
        decoder = self._decoder()
        z = torch.randn(1, decoder.num_q, decoder.embed_dim)
        vis = torch.randn(1, decoder.num_prefix_tokens + 4, decoder.embed_dim)
        y0, _ = decoder.query_reflector.observe(z, vis)
        self.assertTrue(torch.allclose(y0, z, atol=1e-5))
        _nonzero_reflector(decoder)
        y, _ = decoder.query_reflector.observe(z, vis)
        self.assertEqual(y.shape, z.shape)
        self.assertFalse(torch.allclose(y, z, atol=1e-5))
        residual, s_obs = observation_evidence(y, z)
        self.assertTrue(torch.allclose(residual, y - z))
        self.assertTrue((s_obs >= 0).all() and (s_obs <= 1).all())

    def test_stale_value_head_weights_are_discarded(self):
        src = self._decoder()
        src.query_reflector.value_estimator.net[-1].weight.data.fill_(0.5)
        src.query_reflector.value_estimator.net[-1].bias.data.fill_(0.5)
        state = src.state_dict()
        for key in list(state):
            if key.endswith("value_estimator.feature_id"):
                state.pop(key)
        dst = self._decoder()
        incompatible = dst.load_state_dict(state, strict=True)
        self.assertEqual(list(incompatible.missing_keys), [])
        last = dst.query_reflector.value_estimator.net[-1]
        self.assertTrue(torch.equal(last.weight, torch.zeros_like(last.weight)))
        self.assertTrue(torch.equal(last.bias, torch.zeros_like(last.bias)))
        self.assertEqual(int(dst.query_reflector.value_estimator.feature_id.item()), VALUE_FEATURE_SCHEMA_ID)
        self.assertEqual(VALUE_FEATURE_SCHEMA_ID, 5)
        self.assertEqual(
            dst.query_reflector.value_estimator.load_report["action"],
            "refused_incompatible_schema",
        )

    def test_train_and_eval_apply_the_same_hard_lambda(self):
        gain = torch.tensor([[[0.0, 0.0]], [[0.4, 0.4]], [[0.8, 0.1]], [[0.2, 0.05]]])
        cost = torch.tensor([[[0.0, 0.0]], [[0.1, 0.1]], [[0.2, 0.2]], [[0.3, 0.3]]])
        cand = torch.tensor([0.0, 0.25, 0.5, 1.0])
        suspicion = torch.tensor([[0.0, 0.9]])
        lam_tr, aux_tr = select_pareto_action(
            gain, cost, cand, suspicion=suspicion, training=True, explore_eps=0.0
        )
        lam_ev, aux_ev = select_pareto_action(
            gain, cost, cand, suspicion=suspicion, training=False, explore_eps=0.2
        )
        self.assertTrue(torch.equal(aux_tr["pick"], aux_ev["pick"]))
        self.assertTrue(torch.allclose(lam_tr, lam_ev))
        self.assertTrue(torch.allclose(lam_ev.squeeze(-1), cand[aux_ev["pick"]]))
        self.assertTrue(torch.allclose(lam_ev[0, 0], torch.zeros(1)))

    def test_training_explore_writes_sampled_lambda(self):
        torch.manual_seed(0)
        gain = torch.zeros(4, 8, 5)
        cost = torch.tensor([0.0, 0.1, 0.2, 0.3]).view(4, 1, 1).expand(4, 8, 5)
        cand = torch.tensor([0.0, 0.25, 0.5, 1.0])
        lam, aux = select_pareto_action(
            gain, cost, cand, training=True, explore_eps=1.0
        )
        self.assertTrue(torch.allclose(lam.squeeze(-1), cand[aux["pick"]]))
        self.assertGreater(float(lam.max()), 0.0)

    def test_value_head_only_optimizer_groups(self):
        decoder = self._decoder()
        freeze_non_reflector_parameters(decoder)
        freeze_non_value_estimator_parameters(decoder)
        groups = reflector_only_param_groups(decoder, lr=1e-5, weight_decay=0.0)
        self.assertTrue(all("value_estimator" in g["name"] for g in groups))
        self.assertEqual(len(groups), 4)
        for name, param in decoder.named_parameters():
            if "value_estimator" in name:
                self.assertTrue(param.requires_grad)
            else:
                self.assertFalse(param.requires_grad)

    def test_train_only_unfreezes_full_reflector(self):
        decoder = self._decoder()
        freeze_non_reflector_parameters(decoder)
        groups = reflector_only_param_groups(decoder, lr=1e-5, weight_decay=0.0)
        names = [g["name"] for g in groups]
        self.assertTrue(any("value_estimator" in n for n in names))
        self.assertTrue(any("out_proj" in n for n in names))
        self.assertTrue(any(n.endswith("gate.weight") or n.endswith("gate.bias") for n in names))
        self.assertTrue(any("reflect_gamma" in n for n in names))
        for name, param in decoder.named_parameters():
            if "query_reflector" in name.split("."):
                self.assertTrue(param.requires_grad, name)
            else:
                self.assertFalse(param.requires_grad, name)

    def test_train_decoder_unfreezes_decoder_keeps_encoder_frozen(self):
        class Toy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = torch.nn.Linear(4, 4)
                self.decoder = torch.nn.Linear(4, 4)
                self.bn = torch.nn.Linear(4, 4)

        model = Toy()
        freeze_non_decoder_parameters(model)
        groups = decoder_and_reflector_param_groups(model, lr=1e-5, weight_decay=0.0)
        names = [g["name"] for g in groups]
        self.assertTrue(any(n.startswith("decoder") for n in names))
        self.assertFalse(any("encoder" in n.split(".") for n in names))
        self.assertFalse(model.encoder.weight.requires_grad)
        self.assertFalse(model.bn.weight.requires_grad)
        self.assertTrue(model.decoder.weight.requires_grad)

    def test_matching_value_schema_loads(self):
        src = self._decoder()
        src.query_reflector.value_estimator.net[-1].bias.data.fill_(0.25)
        dst = self._decoder()
        incompatible = dst.load_state_dict(src.state_dict(), strict=True)
        self.assertEqual(list(incompatible.missing_keys), [])
        self.assertTrue(
            torch.allclose(
                dst.query_reflector.value_estimator.net[-1].bias,
                src.query_reflector.value_estimator.net[-1].bias,
            )
        )
        self.assertEqual(
            dst.query_reflector.value_estimator.load_report["action"], "loaded"
        )
        self.assertEqual(
            dst.query_reflector.value_estimator.load_report["checkpoint_schema"],
            VALUE_FEATURE_SCHEMA_ID,
        )

    def test_schema3_value_head_is_refused_other_weights_load(self):
        src = self._decoder()
        src.query_reflector.out_proj.weight.data.fill_(0.31)
        src.query_reflector.value_estimator.net[-1].weight.data.fill_(0.5)
        src.query_reflector.value_estimator.net[-1].bias.data.fill_(0.5)
        state = src.state_dict()
        for key, value in list(state.items()):
            if key.endswith("value_estimator.feature_id"):
                state[key] = torch.tensor(3, dtype=value.dtype)
        dst = self._decoder()
        incompatible = dst.load_state_dict(state, strict=True)
        self.assertEqual(list(incompatible.missing_keys), [])
        self.assertTrue(
            torch.allclose(
                dst.query_reflector.out_proj.weight,
                src.query_reflector.out_proj.weight,
            )
        )
        last = dst.query_reflector.value_estimator.net[-1]
        self.assertTrue(torch.equal(last.weight, torch.zeros_like(last.weight)))
        self.assertEqual(
            dst.query_reflector.value_estimator.load_report["action"],
            "refused_incompatible_schema",
        )
        self.assertEqual(
            dst.query_reflector.value_estimator.load_report["checkpoint_schema"], 3
        )
        self.assertEqual(int(dst.query_reflector.value_estimator.feature_id.item()), 5)

    def test_observe_reads_q_pred_not_entry_when_trend_exists(self):
        decoder = self._decoder()
        _nonzero_reflector(decoder)
        decoder.eval()
        seen = []
        orig = decoder.query_reflector.observe

        def _cap(z_pred, vis_tokens, key_padding_mask=None):
            seen.append(z_pred.detach().clone())
            return orig(z_pred, vis_tokens, key_padding_mask=key_padding_mask)

        decoder.query_reflector.observe = _cap
        vis = torch.randn(1, decoder.num_prefix_tokens + 4, decoder.embed_dim)
        q_entry = torch.randn(1, decoder.num_q, decoder.embed_dim)
        decoder._clear_memory()
        decoder._pareto_s_prior = torch.zeros(1, decoder.num_q, 1)
        decoder._prev_entry_query = torch.zeros_like(q_entry)
        decoder._prev_entry_query2 = -torch.ones_like(q_entry)
        with torch.no_grad():
            decoder._run_adaptive_pareto_frame(
                q_entry, vis, decoder.blocks, 2, 2, decoder.pe, apply_correction=True
            )
        v_prev = compute_entry_velocity(
            torch.zeros_like(q_entry), -torch.ones_like(q_entry), q_entry
        )
        q_pred, _ = predict_query_reference(
            q_entry,
            has_history=True,
            v_prev=v_prev,
            s_prev=torch.zeros(1, decoder.num_q, 1),
            beta=decoder.query_trend_beta,
        )
        self.assertEqual(len(seen), 1)
        self.assertTrue(torch.allclose(seen[0], q_pred))
        self.assertFalse(torch.allclose(seen[0], q_entry))

    def test_second_frame_reads_committed_suspect(self):
        decoder = self._decoder()
        _nonzero_reflector(decoder)
        decoder.eval()
        with torch.no_grad():
            decoder.segmenter(_features(decoder, t=3), decoder.blocks, H=2, W=2, pe=decoder.pe)
        self.assertIsNotNone(decoder._pareto_s_prior)
        self.assertEqual(tuple(decoder._pareto_s_prior.shape), (1, decoder.num_q, 1))
        self.assertFalse(hasattr(decoder, "_pareto_q_pred") and decoder._pareto_q_pred is not None)

    def test_lambda_zero_leaves_track_query(self):
        from revis.modeling.query_state_reflector import QueryStateReflector

        decoder = self._decoder()
        _nonzero_reflector(decoder)
        captured = {}
        orig = decoder.query_reflector.apply_correction

        def _zero(base, delta, lambda_sel=None):
            out = QueryStateReflector.apply_correction(
                decoder.query_reflector,
                base,
                delta,
                lambda_sel=base.new_zeros(base.shape[0], base.shape[1], 1),
            )
            captured["base"] = base.detach().clone()
            captured["out"] = out.detach().clone()
            return orig(base, delta, lambda_sel=base.new_zeros(base.shape[0], base.shape[1], 1))

        decoder.query_reflector.apply_correction = _zero
        decoder.eval()
        with torch.no_grad():
            decoder.segmenter(_features(decoder, t=2), decoder.blocks, H=2, W=2, pe=decoder.pe)
        self.assertTrue(torch.equal(captured["base"], captured["out"]))

    def test_memory_is_fusion_of_corrected_segment_query(self):
        decoder = self._decoder()
        _nonzero_reflector(decoder)
        decoder.eval()
        vis = torch.randn(1, decoder.num_prefix_tokens + 4, decoder.embed_dim)
        q_entry = torch.randn(1, decoder.num_q, decoder.embed_dim)
        decoder._clear_memory()
        decoder._pareto_s_prior = torch.zeros(1, decoder.num_q, 1)
        with torch.no_grad():
            x_seg, *_ = decoder._run_adaptive_pareto_frame(
                q_entry, vis, decoder.blocks, 2, 2, decoder.pe, apply_correction=True
            )
        expected = decoder.query_updater(x_seg[:, : decoder.num_q, :]) + decoder.q.weight[None, :, :]
        self.assertTrue(torch.allclose(decoder.last_query_embed, expected))

    def test_zero_trend_pred_equals_entry(self):
        entry = torch.randn(2, 3, 8)
        zeros = torch.zeros_like(entry)
        s_prev = torch.zeros(2, 3, 1)
        q_pred, ok = predict_query_reference(
            entry, has_history=True, v_prev=zeros, s_prev=s_prev, beta=DEFAULT_TREND_BETA
        )
        self.assertTrue(ok)
        self.assertTrue(torch.allclose(q_pred, entry))

    def test_trend_uses_committed_suspect_not_current(self):
        entry = torch.ones(1, 2, 4)
        v_prev = torch.ones(1, 2, 4)
        s_prev = torch.full((1, 2, 1), 0.5)
        q_pred, _ = predict_query_reference(
            entry, has_history=True, v_prev=v_prev, s_prev=s_prev, beta=0.2
        )
        expected = entry + 0.2 * (1.0 - s_prev) * v_prev
        self.assertTrue(torch.allclose(q_pred, expected))
        inspect = predict_query_reference.__code__.co_varnames
        self.assertNotIn("vis", inspect)
        self.assertNotIn("q_trk", inspect)
        self.assertNotIn("q_seg", inspect)

    def test_entry_velocity_needs_two_past_entries(self):
        q0 = torch.zeros(1, 2, 4)
        q1 = torch.ones(1, 2, 4)
        q2 = torch.full((1, 2, 4), 3.0)
        self.assertIsNone(compute_entry_velocity(None, None, q0))
        self.assertIsNone(compute_entry_velocity(q0, None, q1))
        v = compute_entry_velocity(q1, q0, q2)
        self.assertTrue(torch.equal(v, q1 - q0))
        q_pred, _ = predict_query_reference(
            q2, has_history=True, v_prev=v, s_prev=torch.zeros(1, 2, 1), beta=0.2
        )
        self.assertTrue(torch.allclose(q_pred, q2 + 0.2 * v))

    def test_video_clear_drops_trend_and_suspect(self):
        decoder = self._decoder()
        decoder._prev_entry_query = torch.ones(1, decoder.num_q, decoder.embed_dim)
        decoder._prev_entry_query2 = torch.zeros(1, decoder.num_q, decoder.embed_dim)
        decoder._pareto_s_prior = torch.ones(1, decoder.num_q, 1)
        decoder._clear_memory()
        self.assertIsNone(decoder._prev_entry_query)
        self.assertIsNone(decoder._prev_entry_query2)
        self.assertIsNone(decoder._pareto_s_prior)
        self.assertIsNone(decoder.last_query_embed)

    def test_native_decoder_still_consumes_entry(self):
        decoder = self._decoder()
        _nonzero_reflector(decoder)
        decoder.eval()
        captured = {}
        orig = decoder.block_forward

        def _cap(x_frame, block, attn_mask, pe):
            if "q0" not in captured:
                captured["q0"] = x_frame[:, : decoder.num_q, :].detach().clone()
            return orig(x_frame, block, attn_mask, pe)

        decoder.block_forward = _cap
        vis = torch.randn(1, decoder.num_prefix_tokens + 4, decoder.embed_dim)
        q_entry = torch.randn(1, decoder.num_q, decoder.embed_dim)
        decoder._clear_memory()
        decoder._pareto_s_prior = torch.zeros(1, decoder.num_q, 1)
        decoder._prev_entry_query = torch.zeros_like(q_entry)
        decoder._prev_entry_query2 = -torch.ones_like(q_entry)
        with torch.no_grad():
            decoder._run_adaptive_pareto_frame(
                q_entry, vis, decoder.blocks, 2, 2, decoder.pe, apply_correction=True
            )
        self.assertTrue(torch.equal(captured["q0"], q_entry))
        self.assertFalse(torch.equal(decoder.last_query_embed, captured["q0"]))

    def test_s_obs_compares_y_t_to_q_pred(self):
        decoder = self._decoder()
        _nonzero_reflector(decoder)
        decoder.eval()
        vis = torch.randn(1, decoder.num_prefix_tokens + 4, decoder.embed_dim)
        q_entry = torch.randn(1, decoder.num_q, decoder.embed_dim)
        decoder._clear_memory()
        decoder._pareto_s_prior = torch.zeros(1, decoder.num_q, 1)
        decoder._prev_entry_query = torch.zeros_like(q_entry)
        decoder._prev_entry_query2 = -torch.ones_like(q_entry)
        seen = {}
        orig_obs = observation_evidence

        def _cap(left, right, eps=1e-6):
            seen["left"] = left.detach().clone()
            seen["right"] = right.detach().clone()
            return orig_obs(left, right, eps=eps)

        import revis.modeling.decoders.video_decoder_online as dec_mod

        prev = dec_mod.observation_evidence
        dec_mod.observation_evidence = _cap
        try:
            with torch.no_grad():
                decoder._run_adaptive_pareto_frame(
                    q_entry, vis, decoder.blocks, 2, 2, decoder.pe, apply_correction=True
                )
        finally:
            dec_mod.observation_evidence = prev
        v_prev = compute_entry_velocity(
            torch.zeros_like(q_entry), -torch.ones_like(q_entry), q_entry
        )
        q_pred, _ = predict_query_reference(
            q_entry,
            has_history=True,
            v_prev=v_prev,
            s_prev=torch.zeros(1, decoder.num_q, 1),
            beta=decoder.query_trend_beta,
        )
        self.assertEqual(tuple(seen["left"].shape), tuple(q_entry.shape))
        self.assertTrue(torch.allclose(seen["right"], q_pred))
        self.assertFalse(torch.allclose(seen["left"], q_pred))

    def test_observed_value_targets_zero_pick_does_not_label_nonzero(self):
        pred = torch.zeros(2, 3, 4)
        pick = torch.zeros(2, 3, dtype=torch.long)
        cand = torch.tensor([0.0, 0.25, 0.5, 1.0])
        gain = torch.ones(2, 3)
        valid = torch.ones(2, 3, dtype=torch.bool)
        target, mask = build_observed_value_targets(pred, pick, cand, gain, valid)
        self.assertTrue(torch.equal(target[..., 0], torch.zeros(2, 3)))
        self.assertFalse(bool(mask[..., 1].any()))
        self.assertFalse(bool(mask[..., 2].any()))
        self.assertFalse(bool(mask[..., 3].any()))
        self.assertTrue(bool(mask[..., 0].all()))

    def test_observed_value_targets_label_pick_and_zero_only(self):
        pred = torch.zeros(1, 2, 4)
        pick = torch.tensor([[1, 3]])
        cand = torch.tensor([0.0, 0.25, 0.5, 1.0])
        gain = torch.tensor([[0.4, -0.2]])
        valid = torch.ones(1, 2, dtype=torch.bool)
        target, mask = build_observed_value_targets(pred, pick, cand, gain, valid)
        self.assertEqual(float(target[0, 0, 0]), 0.0)
        self.assertAlmostEqual(float(target[0, 0, 1]), 0.4, places=5)
        self.assertFalse(bool(mask[0, 0, 2]))
        self.assertEqual(float(target[0, 1, 0]), 0.0)
        self.assertAlmostEqual(float(target[0, 1, 3]), -0.2, places=5)
        self.assertFalse(bool(mask[0, 1, 1]))
        self.assertFalse(bool(mask[0, 1, 2]))

    def test_zero_pick_value_loss_does_not_grad_nonzero_preds(self):
        pred = torch.randn(2, 2, 4, requires_grad=True)
        pick = torch.zeros(2, 2, dtype=torch.long)
        cand = torch.tensor([0.0, 0.25, 0.5, 1.0])
        gain = torch.ones(2, 2)
        valid = torch.ones(2, 2, dtype=torch.bool)
        target, mask = build_observed_value_targets(pred, pick, cand, gain, valid)
        loss = (pred[mask] - target[mask]).pow(2).mean()
        loss.backward()
        self.assertIsNotNone(pred.grad)
        self.assertGreater(float(pred.grad[..., 0].abs().sum()), 0.0)
        self.assertEqual(float(pred.grad[..., 1:].abs().sum()), 0.0)

    def test_count_nonzero_action_groups_bins_lambda_and_alpha(self):
        lam = torch.tensor([[0.0, 0.25, 0.0]])
        alpha = torch.tensor([[0.0, 0.0, 0.5]])
        use = torch.ones(1, 3, dtype=torch.bool)
        cand = torch.tensor([0.0, 0.25, 0.5, 1.0])
        stats = count_nonzero_action_groups(lam, alpha, use, cand)
        self.assertEqual(stats["n_nonzero_lambda"], 1)
        self.assertEqual(stats["n_nonzero_alpha"], 1)
        self.assertEqual(stats["lambda_group"]["0"], 2)
        self.assertEqual(stats["lambda_group"]["0.25"], 1)
        self.assertEqual(stats["alpha_group"]["0"], 2)
        self.assertEqual(stats["alpha_group"]["0.5"], 1)
        self.assertEqual(stats["lambda_candidates"], ["0", "0.25", "0.5", "1"])
        self.assertEqual(stats["alpha_candidates"], ["0", "0.25", "0.5", "1"])

    def test_summarize_infer_value_stats_uses_pred_not_target(self):
        pred = torch.tensor([[[[1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 0.0, 0.0]]]])
        valid = torch.tensor([[True, False]])
        lam = torch.tensor([[0.25, 0.0]])
        alpha = torch.tensor([[0.0, 0.0]])
        cand = torch.tensor([0.0, 0.25, 0.5, 1.0])
        stats = summarize_infer_value_stats(pred, valid, lam, alpha, cand)
        self.assertEqual(stats["n"], 1)
        self.assertEqual(stats["n_nonzero_lambda"], 1)
        self.assertAlmostEqual(stats["pred_mean"], 2.5)
        self.assertEqual(stats["target_mean"], 0.0)
        self.assertFalse(stats["has_target"])

    def test_pareto_candidates_unchanged(self):
        decoder = self._decoder()
        self.assertEqual(tuple(decoder.adaptive_pareto_candidates), (0.0, 0.25, 0.5, 1.0))
        n_before = sum(p.numel() for p in decoder.parameters())
        decoder2 = self._decoder()
        n_after = sum(p.numel() for p in decoder2.parameters())
        self.assertEqual(n_before, n_after)

    def test_resume_empty_memory_does_not_invent_history(self):
        decoder = self._decoder()
        _nonzero_reflector(decoder)
        decoder.last_query_embed = None
        decoder._prev_entry_query = None
        decoder._prev_entry_query2 = None
        decoder._pareto_s_prior = None
        calls = {"n": 0}
        orig = decoder.query_reflector.apply_correction

        def _counted(base, delta, lambda_sel=None):
            calls["n"] += 1
            return orig(base, delta, lambda_sel=lambda_sel)

        decoder.query_reflector.apply_correction = _counted
        decoder.eval()
        with torch.no_grad():
            decoder.segmenter(
                _features(decoder, t=3),
                decoder.blocks,
                H=2,
                W=2,
                pe=decoder.pe,
                resume=True,
            )
        self.assertEqual(calls["n"], 2)
        self.assertIsNotNone(decoder.last_query_embed)

    def test_suspect_committed_after_frame_is_next_prior(self):
        decoder = self._decoder()
        _nonzero_reflector(decoder)
        decoder.eval()
        vis = torch.randn(1, decoder.num_prefix_tokens + 4, decoder.embed_dim)
        q_entry = torch.randn(1, decoder.num_q, decoder.embed_dim)
        decoder._clear_memory()
        decoder._pareto_s_prior = torch.zeros(1, decoder.num_q, 1)
        decoder._prev_entry_query = torch.zeros_like(q_entry)
        decoder._prev_entry_query2 = -torch.ones_like(q_entry)
        seen = []
        orig = predict_query_reference

        def _cap(q_entry, *, has_history, v_prev=None, s_prev=None, beta=DEFAULT_TREND_BETA):
            seen.append(None if s_prev is None else s_prev.detach().clone())
            return orig(
                q_entry,
                has_history=has_history,
                v_prev=v_prev,
                s_prev=s_prev,
                beta=beta,
            )

        import revis.modeling.decoders.video_decoder_online as dec_mod

        prev = dec_mod.predict_query_reference
        dec_mod.predict_query_reference = _cap
        try:
            with torch.no_grad():
                decoder._run_adaptive_pareto_frame(
                    q_entry, vis, decoder.blocks, 2, 2, decoder.pe, apply_correction=True
                )
                committed = decoder._pareto_s_prior.detach().clone()
                decoder._run_adaptive_pareto_frame(
                    q_entry, vis, decoder.blocks, 2, 2, decoder.pe, apply_correction=True
                )
        finally:
            dec_mod.predict_query_reference = prev
        self.assertEqual(len(seen), 2)
        self.assertTrue(torch.allclose(seen[1], committed))

    def test_apply_uses_same_delta_and_lambda_as_cost(self):
        decoder = self._decoder()
        _nonzero_reflector(decoder)
        decoder.eval()
        captured = {}
        orig = decoder.query_reflector.apply_correction

        def _cap(base, delta, lambda_sel=None):
            captured["base"] = base.detach().clone()
            captured["delta"] = delta.detach().clone()
            captured["lam"] = None if lambda_sel is None else lambda_sel.detach().clone()
            out = orig(base, delta, lambda_sel=lambda_sel)
            captured["out"] = out.detach().clone()
            return out

        decoder.query_reflector.apply_correction = _cap
        vis = torch.randn(1, decoder.num_prefix_tokens + 4, decoder.embed_dim)
        q_entry = torch.randn(1, decoder.num_q, decoder.embed_dim)
        decoder._clear_memory()
        decoder._pareto_s_prior = torch.zeros(1, decoder.num_q, 1)
        decoder._prev_entry_query = torch.zeros_like(q_entry)
        decoder._prev_entry_query2 = -torch.ones_like(q_entry)
        with torch.no_grad():
            decoder._run_adaptive_pareto_frame(
                q_entry, vis, decoder.blocks, 2, 2, decoder.pe, apply_correction=True
            )
        cand = torch.tensor(
            decoder.adaptive_pareto_candidates,
            device=captured["delta"].device,
            dtype=captured["delta"].dtype,
        )
        self.assertTrue((cand == 0).any())
        expected = captured["base"] + captured["lam"] * captured["delta"]
        self.assertTrue(torch.allclose(captured["out"], expected))
        cost = correction_cost(captured["base"], captured["delta"], cand)
        self.assertEqual(tuple(cost.shape[:1]), (int(cand.numel()),))
        zero_idx = int((cand == 0).nonzero(as_tuple=False)[0])
        self.assertTrue(torch.allclose(cost[zero_idx], torch.zeros_like(cost[zero_idx])))

    def test_mutated_query_strategy_cannot_enter_forward(self):
        decoder = self._decoder()
        decoder.eval()
        decoder.query_strategy = "fixed_correction"
        with self.assertRaises(RuntimeError):
            decoder.segmenter(_features(decoder, t=3), decoder.blocks, H=2, W=2, pe=decoder.pe)

    def test_reflect_evidence_does_not_write_query(self):
        q_pred = torch.randn(1, 2, 8)
        q_trk = torch.randn(1, 2, 8)
        q_entry = torch.randn(1, 2, 8)
        q_pred_c, q_trk_c, q_entry_c = q_pred.clone(), q_trk.clone(), q_entry.clone()
        y_t = q_pred + 0.3
        u_t = torch.nn.functional.layer_norm((y_t - q_pred).float(), (8,)).to(q_pred.dtype)
        s_obs = torch.ones(1, 2, 1) * 0.4
        s_t = torch.ones(1, 2, 1) * 0.5
        occ = torch.ones(1, 2, 1)
        scale = torch.ones(8)
        evidence = build_reflect_evidence(
            q_pred=q_pred,
            y_t=y_t,
            u_t=u_t,
            s_obs=s_obs,
            s_t=s_t,
            occupancy=occ,
            risk=None,
            scale=scale,
            amplitude_multiplier=1.0,
        )
        self.assertTrue(torch.equal(q_pred, q_pred_c))
        self.assertTrue(torch.equal(q_trk, q_trk_c))
        self.assertTrue(torch.equal(q_entry, q_entry_c))
        self.assertTrue(torch.allclose(evidence.delta_vis, scale * u_t))
        self.assertTrue(bool(evidence.inconsistent.all()))

    def test_visual_direction_not_history_trend(self):
        q_pred = torch.zeros(1, 2, 4)
        y_t = torch.zeros(1, 2, 4)
        y_t[..., 0] = 2.0
        u_t = torch.nn.functional.layer_norm((y_t - q_pred).float(), (4,))
        v_prev = torch.ones(1, 2, 4)
        scale = torch.ones(4) * 0.5
        evidence = build_reflect_evidence(
            q_pred=q_pred,
            y_t=y_t,
            u_t=u_t,
            s_obs=torch.ones(1, 2, 1) * 0.2,
            s_t=torch.ones(1, 2, 1) * 0.2,
            occupancy=torch.ones(1, 2, 1),
            risk=None,
            scale=scale,
        )
        self.assertTrue(torch.allclose(evidence.delta_vis, correction_direction(u_t, scale)))
        self.assertFalse(torch.allclose(evidence.delta_vis, v_prev))
        self.assertFalse(torch.allclose(evidence.u_t, v_prev))

    def test_decide_can_pick_lambda_zero(self):
        q_trk = torch.randn(1, 2, 4)
        evidence = build_reflect_evidence(
            q_pred=q_trk,
            y_t=q_trk,
            u_t=torch.zeros_like(q_trk),
            s_obs=torch.zeros(1, 2, 1),
            s_t=torch.zeros(1, 2, 1),
            occupancy=torch.ones(1, 2, 1),
            risk=None,
            scale=torch.ones(4),
        )
        decoder = self._decoder()
        cand = torch.tensor(decoder.adaptive_pareto_candidates)
        action = decide_correction_action(
            evidence,
            q_trk,
            cand,
            decoder.query_reflector.value_estimator,
            history_ok=True,
            training=False,
            reflector=decoder.query_reflector,
        )
        self.assertTrue(torch.equal(action.lambda_sel, torch.zeros_like(action.lambda_sel)))
        self.assertIs(action.delta, evidence.delta_vis)

    def test_decide_no_history_does_not_execute(self):
        q_trk = torch.randn(1, 2, 4)
        evidence = build_reflect_evidence(
            q_pred=q_trk,
            y_t=q_trk + 1,
            u_t=torch.ones_like(q_trk),
            s_obs=torch.ones(1, 2, 1),
            s_t=torch.ones(1, 2, 1),
            occupancy=torch.ones(1, 2, 1),
            risk=None,
            scale=torch.ones(4),
        )
        decoder = self._decoder()
        action = decide_correction_action(
            evidence,
            q_trk,
            torch.tensor(decoder.adaptive_pareto_candidates),
            decoder.query_reflector.value_estimator,
            history_ok=False,
            training=False,
            reflector=decoder.query_reflector,
        )
        self.assertFalse(action.execute)
        self.assertTrue(torch.equal(action.lambda_sel, torch.zeros_like(action.lambda_sel)))

    def test_action_cost_matches_executed_update(self):
        decoder = self._decoder()
        _nonzero_reflector(decoder)
        decoder.query_reflector.value_estimator.net[-1].weight.data.fill_(0.4)
        decoder.query_reflector.value_estimator.net[-1].bias.data.fill_(0.4)
        q_trk = torch.randn(1, decoder.num_q, decoder.embed_dim)
        u_t = torch.randn_like(q_trk)
        evidence = build_reflect_evidence(
            q_pred=q_trk,
            y_t=q_trk + u_t,
            u_t=u_t,
            s_obs=torch.ones(1, decoder.num_q, 1) * 0.3,
            s_t=torch.ones(1, decoder.num_q, 1) * 0.4,
            occupancy=torch.ones(1, decoder.num_q, 1),
            risk=None,
            scale=decoder.query_reflector.k_value * decoder.query_reflector.reflect_gamma,
        )
        cand = torch.tensor(decoder.adaptive_pareto_candidates)
        action = decide_correction_action(
            evidence,
            q_trk,
            cand,
            decoder.query_reflector.value_estimator,
            history_ok=True,
            training=False,
            reflector=decoder.query_reflector,
        )
        self.assertIs(action.delta, evidence.delta_vis)
        self.assertEqual(tuple(action.cost.shape), tuple(action.pred_gain.shape))
        out = apply_decided_correction(
            decoder.query_reflector.apply_correction, q_trk, action
        )
        self.assertTrue(torch.allclose(out, q_trk + action.update))
        pick_cost = action.cost.permute(1, 2, 0).gather(
            -1, action.pick.unsqueeze(-1)
        ).squeeze(-1)
        executed_rel = action.update.float().norm(dim=-1) / q_trk.float().norm(dim=-1).clamp_min(1e-6)
        self.assertTrue(torch.allclose(pick_cost, executed_rel.clamp(0, 1), atol=1e-5))

    def test_entry_cache_is_not_corrected_query(self):
        decoder = self._decoder()
        _nonzero_reflector(decoder)
        decoder.eval()
        vis = torch.randn(1, decoder.num_prefix_tokens + 4, decoder.embed_dim)
        q_entry = torch.randn(1, decoder.num_q, decoder.embed_dim)
        decoder._clear_memory()
        decoder._pareto_s_prior = torch.zeros(1, decoder.num_q, 1)
        decoder._prev_entry_query = torch.zeros_like(q_entry)
        decoder._prev_entry_query2 = -torch.ones_like(q_entry)
        captured = {}
        orig = decoder.query_reflector.apply_correction
        orig_block = decoder.block_forward

        def _cap(base, delta, lambda_sel=None):
            out = orig(base, delta, lambda_sel=lambda_sel)
            captured["corrected"] = out.detach().clone()
            return out

        queries = []

        def _bf(x_frame, block, attn_mask, pe):
            queries.append(x_frame[:, : decoder.num_q, :].detach().clone())
            return orig_block(x_frame, block, attn_mask, pe)

        decoder.query_reflector.apply_correction = _cap
        decoder.block_forward = _bf
        with torch.no_grad():
            decoder._run_adaptive_pareto_frame(
                q_entry, vis, decoder.blocks, 2, 2, decoder.pe, apply_correction=True
            )
        self.assertTrue(torch.equal(decoder._prev_entry_query, q_entry))
        self.assertFalse(torch.equal(decoder._prev_entry_query, captured["corrected"]))
        self.assertTrue(torch.equal(queries[0], q_entry))
        self.assertTrue(torch.allclose(queries[1], captured["corrected"]))

    def test_joint_catalog_vis_and_hist_modes(self):
        cand = torch.tensor([0.0, 0.25, 0.5, 1.0])
        lam, alpha, mode, _ = generate_joint_catalog(cand, include_hist=False)
        self.assertEqual(int(lam.numel()), 4)
        self.assertTrue(torch.equal(mode, torch.tensor([MODE_NONE, MODE_VIS, MODE_VIS, MODE_VIS])))
        self.assertTrue(torch.equal(alpha, torch.zeros_like(alpha)))
        lam_h, alpha_h, mode_h, _ = generate_joint_catalog(cand, include_hist=True)
        self.assertEqual(int(lam_h.numel()), 16)
        self.assertEqual(int((mode_h == MODE_HIST).sum()), 3)
        self.assertEqual(int((mode_h == MODE_BOTH).sum()), 9)
        both = (mode_h == MODE_BOTH)
        self.assertTrue((lam_h[both].abs() >= 1e-6).all())
        self.assertTrue((alpha_h[both].abs() >= 1e-6).all())

    def test_mode_formulas_match_execution(self):
        q_trk = torch.randn(1, 2, 4)
        d_vis = torch.randn(1, 2, 4)
        d_hist = torch.randn(1, 2, 4)
        none = combined_correction_update(d_vis, torch.zeros(1, 2, 1), d_hist, torch.zeros(1, 2, 1))
        self.assertTrue(torch.allclose(q_trk + none, q_trk))
        vis = combined_correction_update(d_vis, torch.full((1, 2, 1), 0.5), d_hist, torch.zeros(1, 2, 1))
        self.assertTrue(torch.allclose(vis, 0.5 * d_vis))
        hist = combined_correction_update(d_vis, torch.zeros(1, 2, 1), d_hist, torch.full((1, 2, 1), 0.25))
        self.assertTrue(torch.allclose(hist, 0.25 * d_hist))
        both = combined_correction_update(d_vis, torch.full((1, 2, 1), 0.5), d_hist, torch.full((1, 2, 1), 0.25))
        self.assertTrue(torch.allclose(both, 0.5 * d_vis + 0.25 * d_hist))

    def test_hist_candidates_need_matching_commits(self):
        a = torch.randn(1, 2, 4)
        delta, ok = committed_history_delta(None, a)
        self.assertFalse(ok)
        self.assertIsNone(delta)
        delta, ok = committed_history_delta(a, torch.randn(1, 3, 4))
        self.assertFalse(ok)
        delta, ok = committed_history_delta(a, torch.zeros_like(a))
        self.assertTrue(ok)
        self.assertTrue(torch.allclose(delta, a))

    def test_observed_value_targets_hist_pick_is_labeled(self):
        cand = torch.tensor([0.0, 0.25, 0.5, 1.0])
        lam, alpha, _, _ = generate_joint_catalog(cand, include_hist=True)
        pred = torch.zeros(1, 2, int(lam.numel()))
        # First HIST row: λ=0, α=0.25.
        hist_idx = int(
            ((lam.abs() < 1e-6) & ((alpha - 0.25).abs() < 1e-6)).nonzero(as_tuple=False)[0]
        )
        pick = torch.tensor([[hist_idx, 0]])
        gain = torch.tensor([[0.3, 1.0]])
        valid = torch.ones(1, 2, dtype=torch.bool)
        target, mask = build_observed_value_targets(
            pred, pick, lam, gain, valid, alpha_candidates=alpha
        )
        self.assertEqual(float(target[0, 0, 0]), 0.0)
        self.assertAlmostEqual(float(target[0, 0, hist_idx]), 0.3, places=5)
        self.assertTrue(bool(mask[0, 0, hist_idx]))
        self.assertTrue(bool(mask[0, 0, 0]))
        self.assertTrue(bool(mask[0, 1, 0]))
        self.assertFalse(bool(mask[0, 1, hist_idx]))

    def test_hist_positive_gain_can_select_hist(self):
        decoder = self._decoder()
        est = decoder.query_reflector.value_estimator
        est.net[0].weight.data.zero_()
        est.net[0].bias.data.zero_()
        est.net[2].weight.data.zero_()
        est.net[2].bias.data.zero_()
        est.net[0].weight.data[0, 7] = 4.0
        est.net[2].weight.data[0, 0] = 1.0
        q_trk = torch.randn(1, decoder.num_q, decoder.embed_dim)
        d_hist = torch.randn_like(q_trk)
        evidence = build_reflect_evidence(
            q_pred=q_trk,
            y_t=q_trk,
            u_t=torch.zeros_like(q_trk),
            s_obs=torch.zeros(1, decoder.num_q, 1),
            s_t=torch.ones(1, decoder.num_q, 1),
            occupancy=torch.ones(1, decoder.num_q, 1),
            risk=None,
            scale=torch.ones(decoder.embed_dim),
        )
        action = decide_correction_action(
            evidence,
            q_trk,
            torch.tensor(decoder.adaptive_pareto_candidates),
            est,
            history_ok=True,
            training=False,
            delta_hist=d_hist,
            hist_available=True,
            enable_hist=True,
        )
        self.assertTrue(bool(action.aux["hist_scored"]))
        self.assertTrue(((action.mode == MODE_HIST) | (action.mode == MODE_BOTH)).all())
        self.assertTrue((action.alpha_hist.abs() > 1e-6).all())

    def test_hist_gain_zero_does_not_beat_none(self):
        decoder = self._decoder()
        q_trk = torch.randn(1, decoder.num_q, decoder.embed_dim)
        d_vis = torch.randn_like(q_trk)
        d_hist = torch.randn_like(q_trk)
        evidence = build_reflect_evidence(
            q_pred=q_trk,
            y_t=q_trk,
            u_t=torch.zeros_like(q_trk),
            s_obs=torch.zeros(1, decoder.num_q, 1),
            s_t=torch.zeros(1, decoder.num_q, 1),
            occupancy=torch.ones(1, decoder.num_q, 1),
            risk=None,
            scale=torch.ones(decoder.embed_dim),
        )
        action = decide_correction_action(
            evidence,
            q_trk,
            torch.tensor(decoder.adaptive_pareto_candidates),
            decoder.query_reflector.value_estimator,
            history_ok=True,
            training=False,
            delta_hist=d_hist,
            hist_available=True,
            enable_hist=True,
        )
        self.assertTrue((action.alpha_hist.abs() < 1e-6).all())
        self.assertTrue(((action.mode == MODE_NONE) | (action.mode == MODE_VIS)).all())

    def test_nan_history_disables_hist(self):
        q = torch.ones(1, 2, 4)
        bad = q.clone()
        bad[0, 0, 0] = float("nan")
        delta, ok = committed_history_delta(q, bad)
        self.assertFalse(ok)
        self.assertIsNone(delta)

    def test_apply_decided_none_is_identity(self):
        decoder = self._decoder()
        q_trk = torch.randn(1, decoder.num_q, decoder.embed_dim)
        evidence = build_reflect_evidence(
            q_pred=q_trk,
            y_t=q_trk,
            u_t=torch.zeros_like(q_trk),
            s_obs=torch.zeros(1, decoder.num_q, 1),
            s_t=torch.zeros(1, decoder.num_q, 1),
            occupancy=torch.ones(1, decoder.num_q, 1),
            risk=None,
            scale=torch.ones(decoder.embed_dim),
        )
        action = decide_correction_action(
            evidence,
            q_trk,
            torch.tensor(decoder.adaptive_pareto_candidates),
            decoder.query_reflector.value_estimator,
            history_ok=False,
            training=False,
        )
        out = apply_decided_correction(decoder.query_reflector.apply_correction, q_trk, action)
        self.assertTrue(torch.equal(out, q_trk))
        self.assertFalse(action.execute)

    def test_first_frame_does_not_read_hist_delta(self):
        decoder = self._decoder()
        _nonzero_reflector(decoder)
        decoder.eval()
        decoder._clear_memory()
        self.assertIsNone(decoder._prev_entry_query)
        with torch.no_grad():
            decoder.segmenter(_features(decoder, t=1), decoder.blocks, H=2, W=2, pe=decoder.pe)
        self.assertIsNotNone(decoder._prev_entry_query)


class NetUtilityDecisionTest(unittest.TestCase):
    def _run(self, gain, cost, cand, mu=0.1, **kwargs):
        return select_pareto_action(
            gain,
            cost,
            cand,
            training=False,
            score_mode=DECISION_SCORE_NET_UTILITY,
            utility_mu=mu,
            **kwargs,
        )

    def test_positive_utility_wins(self):
        gain = torch.tensor([[[0.0]], [[0.5]], [[0.2]], [[0.1]]])
        cost = torch.tensor([[[0.0]], [[0.1]], [[0.2]], [[0.3]]])
        cand = torch.tensor([0.0, 0.25, 0.5, 1.0])
        lam, aux = self._run(gain, cost, cand, mu=1.0)
        self.assertGreater(float(lam), 0.0)
        self.assertEqual(int(aux["pick"].item()), 1)
        self.assertGreater(float(aux["utility"][1]), 0.0)

    def test_high_cost_positive_gain_picks_none(self):
        gain = torch.tensor([[[0.0]], [[0.2]], [[0.2]], [[0.2]]])
        cost = torch.tensor([[[0.0]], [[0.9]], [[0.9]], [[0.9]]])
        cand = torch.tensor([0.0, 0.25, 0.5, 1.0])
        lam, aux = self._run(gain, cost, cand, mu=1.0)
        self.assertTrue(torch.equal(lam, torch.zeros_like(lam)))
        self.assertEqual(int(aux["pick"].item()), 0)
        self.assertTrue((aux["utility"][1:] < 0).all())

    def test_negative_gain_does_not_win(self):
        gain = torch.tensor([[[-0.1]], [[-0.4]], [[-0.2]], [[-0.8]]])
        cost = torch.tensor([[[0.0]], [[0.01]], [[0.02]], [[0.03]]])
        cand = torch.tensor([0.0, 0.25, 0.5, 1.0])
        lam, aux = self._run(gain, cost, cand, mu=0.1)
        self.assertTrue(torch.equal(lam, torch.zeros_like(lam)))
        self.assertEqual(int(aux["pick"].item()), 0)

    def test_all_zero_gain_picks_none(self):
        gain = torch.zeros(4, 1, 1)
        cost = torch.tensor([[[0.0]], [[0.1]], [[0.2]], [[0.3]]])
        cand = torch.tensor([0.0, 0.25, 0.5, 1.0])
        lam, aux = self._run(gain, cost, cand, mu=0.1)
        self.assertTrue(torch.equal(lam, torch.zeros_like(lam)))
        self.assertEqual(int(aux["pick"].item()), 0)

    def test_none_does_not_divide_and_cannot_win_via_zero_cost(self):
        gain = torch.tensor([[[1.0]], [[0.5]], [[0.2]], [[0.1]]])
        cost = torch.tensor([[[0.0]], [[0.1]], [[0.2]], [[0.3]]])
        cand = torch.tensor([0.0, 0.25, 0.5, 1.0])
        lam, aux = self._run(gain, cost, cand, mu=0.1)
        self.assertEqual(float(aux["utility"][0]), 0.0)
        self.assertGreater(float(lam), 0.0)
        self.assertEqual(int(aux["pick"].item()), 1)
        eff, aux_eff = select_pareto_action(
            gain, cost, cand, training=False, score_mode="efficiency"
        )
        self.assertTrue(torch.equal(eff, torch.zeros_like(eff)))

    def test_pareto_frontier_still_keeps_tradeoffs_and_none(self):
        gain = torch.tensor([[[0.0]], [[0.8]], [[0.2]], [[-0.5]]])
        cost = torch.tensor([[[0.0]], [[0.8]], [[0.1]], [[0.4]]])
        cand = torch.tensor([0.0, 0.25, 0.5, 1.0])
        _, aux = self._run(gain, cost, cand, mu=0.1)
        nd = aux["nondominated"].reshape(-1)
        self.assertTrue(bool(nd[0]))
        self.assertTrue(bool(nd[1]))
        self.assertTrue(bool(nd[2]))
        self.assertFalse(bool(nd[3]))
        self.assertTrue(bool(aux["feasible"][0, 0, 0]))
        self.assertEqual(int(aux["pick"].item()), 1)


if __name__ == "__main__":
    unittest.main()
