"""CPU checks for the optional QueryStateReflector path."""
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


_load_revis_modules()

from revis.modeling.decoders.video_decoder_online import Decoder  # noqa: E402
from revis.modeling.query_state_reflector import (  # noqa: E402
    ALPD_FEATURE_DIM,
    ALPD_FEATURE_NAMES,
    GATE_FEATURE_ID,
    GATE_FEATURE_RESIDUAL,
    QueryStateReflector,
    evaluate_decision_candidates,
    freeze_non_reflector_parameters,
    observation_residual,
    pareto_nondominated,
    parse_decision_mode,
    reflector_only_param_groups,
    reflector_parameter_stats,
    select_discrete_lambda,
    summarize_correction_stats,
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
        query_strategy="adaptive_pareto",
        suspect_selective={"decision": {"enabled": False}},
    )
    params.update(kwargs)
    params["suspicion"] = True
    if not (0 < int(params.get("suspect_track_layers") or 0) < int(params["num_blocks"])):
        params["suspect_track_layers"] = 1
    return Decoder(**params)


def _features(decoder: Decoder, t: int = 3, bs: int = 1) -> torch.Tensor:
    n = decoder.num_prefix_tokens + decoder.grid_size[0] * decoder.grid_size[1]
    return torch.randn(bs * t, n, decoder.embed_dim)


class ReflectorMathTest(unittest.TestCase):
    def test_zero_init_is_identity(self):
        torch.manual_seed(0)
        reflector = QueryStateReflector(embed_dim=8, num_heads=2)
        z = torch.randn(2, 4, 8)
        vis = torch.randn(2, 6, 8)
        y, entropy = reflector.observe(z, vis)
        self.assertTrue(torch.equal(y, z))
        self.assertEqual(tuple(entropy.shape), (2, 4, 1))
        self.assertTrue(torch.isfinite(entropy).all())
        occ = torch.ones(2, 4, 1)
        s, u = reflector.suspect(z, y, occupancy=occ, attn_entropy=entropy)
        self.assertTrue(torch.equal(reflector.inject(z, s, u), z))
        q = torch.randn_like(z)
        self.assertTrue(torch.equal(reflector.reflect(q, s, u), q))
        self.assertTrue(torch.equal(u, torch.zeros_like(u)))

    def test_suspect_uses_occupancy_and_entropy_not_residual(self):
        torch.manual_seed(0)
        reflector = QueryStateReflector(embed_dim=8, num_heads=2, occupancy_gate=True)
        reflector.gate.weight.data[0, 0] = 1.0
        reflector.gate.weight.data[0, 1] = -1.0
        reflector.gate.bias.data.zero_()
        z = torch.randn(2, 4, 8)
        vis = torch.randn(2, 6, 8)
        y, entropy = reflector.observe(z, vis)
        occ = torch.tensor([[[0.1], [0.9], [0.2], [0.8]]]).expand(2, 4, 1).clone()
        s_base, u_base = reflector.suspect(z, y, occupancy=occ, attn_entropy=entropy)

        y_shift = y + torch.randn_like(y)
        s_shift, u_shift = reflector.suspect(
            z, y_shift, occupancy=occ, attn_entropy=entropy
        )
        self.assertTrue(torch.equal(s_base, s_shift))
        self.assertFalse(torch.equal(u_base, u_shift))

        occ2 = occ.flip(1)
        s_occ, _ = reflector.suspect(z, y, occupancy=occ2, attn_entropy=entropy)
        self.assertFalse(torch.equal(s_base, s_occ))
        entropy2 = (1.0 - entropy).clamp(0, 1)
        s_ent, _ = reflector.suspect(z, y, occupancy=occ, attn_entropy=entropy2)
        self.assertFalse(torch.equal(s_base, s_ent))

    def test_observe_entropy_handles_padding_and_heads(self):
        torch.manual_seed(1)
        reflector = QueryStateReflector(embed_dim=8, num_heads=2)
        z = torch.randn(1, 3, 8)
        vis = torch.randn(1, 5, 8)
        mask = torch.zeros(1, 5, dtype=torch.bool)
        mask[:, 3:] = True
        y, entropy = reflector.observe(z, vis, key_padding_mask=mask)
        self.assertEqual(tuple(y.shape), (1, 3, 8))
        self.assertEqual(tuple(entropy.shape), (1, 3, 1))
        self.assertTrue((entropy >= 0).all())
        self.assertTrue((entropy <= 1 + 1e-5).all())
        self.assertTrue(torch.isfinite(entropy).all())
        self.assertTrue(torch.isfinite(y).all())

    def test_old_residual_gate_is_dropped_not_copied(self):
        torch.manual_seed(2)
        current = QueryStateReflector(embed_dim=8, num_heads=2)
        old = QueryStateReflector(embed_dim=8, num_heads=2)
        torch.nn.init.normal_(old.gate.weight, std=0.5)
        old.gate.bias.data.fill_(2.0)
        torch.nn.init.normal_(old.query_proj.weight, std=0.05)
        state = old.state_dict()
        state["gate_feature_id"] = torch.tensor(GATE_FEATURE_RESIDUAL, dtype=torch.long)
        self.assertEqual(int(current.gate_feature_id.item()), GATE_FEATURE_ID)
        incompatible = current.load_state_dict(state, strict=True)
        self.assertEqual(incompatible.missing_keys, [])
        self.assertEqual(incompatible.unexpected_keys, [])
        self.assertTrue(torch.equal(current.query_proj.weight, old.query_proj.weight))
        self.assertTrue(torch.equal(current.gate.weight, torch.zeros_like(current.gate.weight)))
        self.assertTrue(torch.allclose(current.gate.bias, torch.full_like(current.gate.bias, -4.0)))
        self.assertEqual(int(current.gate_feature_id.item()), GATE_FEATURE_ID)
        self.assertEqual(current.load_report["action"], "reject_incompatible_gate_id")

    def test_untagged_occupancy_gate_is_loaded(self):
        torch.manual_seed(3)
        current = QueryStateReflector(embed_dim=8, num_heads=2)
        trained = QueryStateReflector(embed_dim=8, num_heads=2)
        trained.gate.weight.data[:] = torch.tensor([[0.018, 0.021]])
        trained.gate.bias.data.fill_(-3.957)
        torch.nn.init.normal_(trained.query_proj.weight, std=0.05)
        state = trained.state_dict()
        state.pop("gate_feature_id")
        incompatible = current.load_state_dict(state, strict=True)
        self.assertEqual(incompatible.missing_keys, [])
        self.assertEqual(incompatible.unexpected_keys, [])
        self.assertTrue(torch.equal(current.gate.weight, trained.gate.weight))
        self.assertTrue(torch.equal(current.gate.bias, trained.gate.bias))
        self.assertTrue(torch.equal(current.query_proj.weight, trained.query_proj.weight))
        self.assertEqual(int(current.gate_feature_id.item()), GATE_FEATURE_ID)
        self.assertEqual(current.load_report["action"], "load_untagged_occupancy_entropy_gate")
        self.assertTrue(current.load_report["loaded_gate"])

    def test_old_checkpoint_loads_strictly_into_enabled_module(self):
        reflector = QueryStateReflector(embed_dim=8, num_heads=2)
        incompatible = reflector.load_state_dict({}, strict=True)
        self.assertEqual(incompatible.missing_keys, [])
        self.assertEqual(incompatible.unexpected_keys, [])


@unittest.skip("original inject/reflect decoder path retired")
class DecoderReflectorTest(unittest.TestCase):
    def test_disabled_state_dict_matches_original(self):
        off = _make_decoder(suspicion=False)
        self.assertIsNone(off.query_reflector)
        keys = list(off.state_dict().keys())
        self.assertFalse(any(key.startswith("query_reflector.") for key in keys))

    def test_enabled_accepts_old_checkpoint(self):
        off = _make_decoder(suspicion=False)
        on = _make_decoder(suspicion=True)
        incompatible = on.load_state_dict(off.state_dict(), strict=True)
        self.assertEqual(incompatible.missing_keys, [])
        self.assertEqual(incompatible.unexpected_keys, [])
        self.assertIsNotNone(on.query_reflector)
        self.assertFalse(hasattr(on, "query_tcgr") and on.query_tcgr is not None)

    def test_off_and_zero_init_on_match_train_and_eval(self):
        torch.manual_seed(0)
        off = _make_decoder(suspicion=False)
        on = _make_decoder(suspicion=True)
        on.load_state_dict(off.state_dict(), strict=True)
        features = _features(off)

        off.train()
        on.train()
        out_off = off.segmenter(features.clone(), off.blocks, H=2, W=2, pe=off.pe)
        mem_off = off.last_query_embed.clone()
        out_on = on.segmenter(features.clone(), on.blocks, H=2, W=2, pe=on.pe)
        self.assertTrue(torch.equal(out_off["pred_logits"], out_on["pred_logits"]))
        self.assertTrue(torch.equal(out_off["pred_masks"], out_on["pred_masks"]))
        self.assertTrue(torch.equal(mem_off, on.last_query_embed))
        for aux_off, aux_on in zip(out_off["aux_outputs"], out_on["aux_outputs"]):
            self.assertTrue(torch.equal(aux_off["pred_logits"], aux_on["pred_logits"]))
            self.assertTrue(torch.equal(aux_off["pred_masks"], aux_on["pred_masks"]))

        off.eval()
        on.eval()
        with torch.no_grad():
            eval_off = off.segmenter(features.clone(), off.blocks, H=2, W=2, pe=off.pe)
            eval_on = on.segmenter(features.clone(), on.blocks, H=2, W=2, pe=on.pe)
        self.assertTrue(torch.equal(eval_off["pred_logits"], eval_on["pred_logits"]))
        self.assertTrue(torch.equal(eval_off["pred_masks"], eval_on["pred_masks"]))

        on.train()
        train_again = on.segmenter(features.clone(), on.blocks, H=2, W=2, pe=on.pe)
        on.eval()
        with torch.no_grad():
            eval_again = on.segmenter(features.clone(), on.blocks, H=2, W=2, pe=on.pe)
        self.assertTrue(torch.equal(train_again["pred_logits"], eval_again["pred_logits"]))
        self.assertTrue(torch.equal(train_again["pred_masks"], eval_again["pred_masks"]))

    def test_first_frame_skips_and_resume_uses_history(self):
        torch.manual_seed(1)
        decoder = _make_decoder(suspicion=True, num_frames=1)
        decoder.query_reflector.inject_gamma.data.fill_(2.0)
        decoder.eval()
        frame0 = _features(decoder, t=1)
        frame1 = _features(decoder, t=1)
        with torch.no_grad():
            decoder.segmenter(frame0, decoder.blocks, H=2, W=2, pe=decoder.pe, resume=False)
            memory = decoder.last_query_embed.clone()
            decoder.segmenter(frame1, decoder.blocks, H=2, W=2, pe=decoder.pe, resume=True)
            self.assertIsNotNone(decoder.last_query_embed)
            self.assertEqual(memory.shape, decoder.last_query_embed.shape)

    def test_stage_b_zero_init_matches_and_reflect_skips_memory(self):
        torch.manual_seed(4)
        off = _make_decoder(suspicion=False, num_blocks=2)
        on = _make_decoder(
            suspicion=True,
            num_blocks=2,
            suspect_track_layers=1,
            suspect_occupancy_gate=False,
            suspect_selective={"decision": {"enabled": False}},
        )
        on.load_state_dict(off.state_dict(), strict=True)
        self.assertEqual(on.suspect_track_layers, 1)
        features = _features(off)
        off.train()
        on.train()
        with torch.no_grad():
            out_off = off.segmenter(features.clone(), off.blocks, H=2, W=2, pe=off.pe)
            mem_off = off.last_query_embed.clone()
            out_on = on.segmenter(features.clone(), on.blocks, H=2, W=2, pe=on.pe)
        self.assertTrue(torch.equal(out_off["pred_logits"], out_on["pred_logits"]))
        self.assertTrue(torch.equal(out_off["pred_masks"], out_on["pred_masks"]))
        self.assertTrue(torch.equal(mem_off, on.last_query_embed))
        self.assertEqual(len(out_off["aux_outputs"]), 2)
        self.assertEqual(len(out_on["aux_outputs"]), 1)

        changed = _make_decoder(
            suspicion=True,
            num_blocks=2,
            suspect_track_layers=1,
            suspect_occupancy_gate=False,
            suspect_selective={"decision": {"enabled": False}},
        )
        changed.load_state_dict(on.state_dict(), strict=True)
        torch.nn.init.normal_(changed.query_reflector.out_proj.weight, std=0.05)
        changed.query_reflector.out_proj.bias.data.zero_()
        changed.query_reflector.reflect_gamma.data.fill_(8.0)
        changed.query_reflector.gate.bias.data.fill_(8.0)
        held = _make_decoder(
            suspicion=True,
            num_blocks=2,
            suspect_track_layers=1,
            suspect_occupancy_gate=False,
            suspect_selective={"decision": {"enabled": False}},
        )
        held.load_state_dict(changed.state_dict(), strict=True)
        held.query_reflector.reflect_gamma.data.zero_()
        changed.train()
        held.train()
        out_changed = changed.segmenter(features.clone(), changed.blocks, H=2, W=2, pe=changed.pe)
        mem_changed = changed.last_query_embed.detach().clone()
        with torch.no_grad():
            out_held = held.segmenter(features.clone(), held.blocks, H=2, W=2, pe=held.pe)
        self.assertTrue(torch.equal(mem_changed, held.last_query_embed))
        self.assertFalse(torch.equal(out_changed["pred_logits"], out_held["pred_logits"]))
        loss = out_changed["pred_logits"].float().pow(2).mean()
        loss.backward()
        grad = changed.query_reflector.reflect_gamma.grad
        self.assertIsNotNone(grad)
        self.assertGreater(grad.abs().sum().item(), 0.0)

    def test_stage_c_zero_init_matches_and_reflect_enters_memory(self):
        torch.manual_seed(6)
        off = _make_decoder(suspicion=False, num_blocks=2)
        on = _make_decoder(
            suspicion=True,
            num_blocks=2,
            suspect_track_layers=1,
            suspect_write_memory=True,
            suspect_occupancy_gate=False,
            suspect_selective={"decision": {"enabled": False}},
        )
        on.load_state_dict(off.state_dict(), strict=True)
        self.assertTrue(on.suspect_write_memory)
        features = _features(off)
        off.train()
        on.train()
        with torch.no_grad():
            out_off = off.segmenter(features.clone(), off.blocks, H=2, W=2, pe=off.pe)
            mem_off = off.last_query_embed.clone()
            out_on = on.segmenter(features.clone(), on.blocks, H=2, W=2, pe=on.pe)
        self.assertTrue(torch.equal(out_off["pred_logits"], out_on["pred_logits"]))
        self.assertTrue(torch.equal(out_off["pred_masks"], out_on["pred_masks"]))
        self.assertTrue(torch.equal(mem_off, on.last_query_embed))

        stage_b = _make_decoder(
            suspicion=True,
            num_blocks=2,
            suspect_track_layers=1,
            suspect_write_memory=False,
            suspect_occupancy_gate=False,
            suspect_selective={"decision": {"enabled": False}},
        )
        stage_c = _make_decoder(
            suspicion=True,
            num_blocks=2,
            suspect_track_layers=1,
            suspect_write_memory=True,
            suspect_occupancy_gate=False,
            suspect_selective={"decision": {"enabled": False}},
        )
        stage_b.load_state_dict(on.state_dict(), strict=True)
        torch.nn.init.normal_(stage_b.query_reflector.out_proj.weight, std=0.05)
        stage_b.query_reflector.out_proj.bias.data.zero_()
        stage_b.query_reflector.reflect_gamma.data.fill_(8.0)
        stage_b.query_reflector.gate.bias.data.fill_(8.0)
        stage_c.load_state_dict(stage_b.state_dict(), strict=True)
        stage_b.train()
        stage_c.train()
        with torch.no_grad():
            stage_b.segmenter(features.clone(), stage_b.blocks, H=2, W=2, pe=stage_b.pe)
            mem_b = stage_b.last_query_embed.clone()
            stage_c.segmenter(features.clone(), stage_c.blocks, H=2, W=2, pe=stage_c.pe)
        self.assertFalse(torch.equal(mem_b, stage_c.last_query_embed))

    def test_direction_diagnostics_do_not_change_official_path(self):
        torch.manual_seed(21)
        off = _make_decoder(
            suspicion=True,
            num_blocks=2,
            suspect_track_layers=1,
            suspect_write_memory=True,
            suspect_occupancy_gate=False,
            suspect_selective={
                "direction_diagnostics": False,
                "decision": {"enabled": False},
            },
        )
        on = _make_decoder(
            suspicion=True,
            num_blocks=2,
            suspect_track_layers=1,
            suspect_write_memory=True,
            suspect_occupancy_gate=False,
            suspect_selective={
                "direction_diagnostics": True,
                "decision": {"enabled": False},
            },
        )
        on.load_state_dict(off.state_dict(), strict=True)
        torch.nn.init.normal_(off.query_reflector.out_proj.weight, std=0.05)
        off.query_reflector.out_proj.bias.data.zero_()
        off.query_reflector.reflect_gamma.data.fill_(4.0)
        off.query_reflector.gate.bias.data.fill_(8.0)
        on.load_state_dict(off.state_dict(), strict=True)
        self.assertIsNotNone(on.direction_diag)
        self.assertIsNone(off.direction_diag)
        features = _features(off)
        off.eval()
        on.eval()
        with torch.no_grad():
            out_off = off.segmenter(features.clone(), off.blocks, H=2, W=2, pe=off.pe)
            mem_off = off.last_query_embed.clone()
            out_on = on.segmenter(features.clone(), on.blocks, H=2, W=2, pe=on.pe)
        self.assertTrue(torch.equal(out_off["pred_logits"], out_on["pred_logits"]))
        self.assertTrue(torch.equal(out_off["pred_masks"], out_on["pred_masks"]))
        self.assertTrue(torch.equal(mem_off, on.last_query_embed))
        report = on.direction_diag.summarize()
        self.assertGreater(report["n_frames"], 0)
        self.assertGreater(report["groups"]["all"]["reflect_query_l2_mean"], 0.0)
        self.assertAlmostEqual(report["groups"]["all"]["finite_ratio"], 1.0)

    def test_direction_control_matches_when_reflect_is_identity(self):
        torch.manual_seed(22)
        decoder = _make_decoder(
            suspicion=True,
            num_blocks=2,
            suspect_track_layers=1,
            suspect_write_memory=True,
            suspect_occupancy_gate=False,
            suspect_selective={
                "direction_diagnostics": True,
                "decision": {"enabled": False},
            },
        )
        decoder.query_reflector.reflect_gamma.data.zero_()
        decoder.eval()
        features = _features(decoder)
        with torch.no_grad():
            decoder.segmenter(features.clone(), decoder.blocks, H=2, W=2, pe=decoder.pe)
        report = decoder.direction_diag.summarize()
        self.assertGreater(report["n_frames"], 0)
        self.assertAlmostEqual(report["groups"]["all"]["reflect_query_l2_mean"], 0.0, places=6)
        self.assertAlmostEqual(report["groups"]["all"]["class_mae"], 0.0, places=6)
        self.assertAlmostEqual(report["groups"]["all"]["mask_mae"], 0.0, places=6)
        self.assertEqual(report["groups"]["all"]["class_pred_change_rate"], 0.0)

    def test_direction_alignment_does_not_change_official_path(self):
        torch.manual_seed(25)
        off = _make_decoder(
            suspicion=True,
            num_blocks=2,
            suspect_track_layers=1,
            suspect_write_memory=True,
            suspect_occupancy_gate=False,
            suspect_selective={"decision": {"enabled": False}},
        )
        on = _make_decoder(
            suspicion=True,
            num_blocks=2,
            suspect_track_layers=1,
            suspect_write_memory=True,
            suspect_occupancy_gate=False,
            suspect_selective={
                "direction_alignment": True,
                "decision": {"enabled": False},
            },
        )
        torch.nn.init.normal_(off.query_reflector.out_proj.weight, std=0.05)
        off.query_reflector.out_proj.bias.data.zero_()
        off.query_reflector.reflect_gamma.data.fill_(4.0)
        off.query_reflector.gate.bias.data.fill_(8.0)
        on.load_state_dict(off.state_dict(), strict=True)
        features = _features(off)
        off.eval()
        on.eval()
        with torch.no_grad():
            out_off = off.segmenter(features.clone(), off.blocks, H=2, W=2, pe=off.pe)
            mem_off = off.last_query_embed.clone()
            out_on = on.segmenter(features.clone(), on.blocks, H=2, W=2, pe=on.pe)
        self.assertTrue(torch.equal(out_off["pred_logits"], out_on["pred_logits"]))
        self.assertTrue(torch.equal(out_off["pred_masks"], out_on["pred_masks"]))
        self.assertTrue(torch.equal(mem_off, on.last_query_embed))
        report = on.direction_align_diag.summarize()
        self.assertGreater(report["n_frames"], 0)
        self.assertTrue(report["finite_ok"])
        self.assertGreater(report["groups"]["all"]["pre_norm_query_l2_mean"], 0.0)
        self.assertLess(report["groups"]["all"]["class_linear_jvp_mae"], 1e-5)

    def test_gt_align_helpers_and_store_pairs(self):
        if str(_VIDEO) not in sys.path:
            sys.path.insert(0, str(_VIDEO))
        from gt_align_diag import binary_iou_dice, hungarian_match, pairwise_iou

        pred = torch.zeros(2, 2, 2, dtype=torch.bool)
        pred[0, 0, :] = True
        gt = torch.zeros(1, 2, 2, dtype=torch.bool)
        gt[0, 0, :] = True
        iou = pairwise_iou(pred, gt)
        self.assertAlmostEqual(float(iou[0, 0]), 1.0)
        pairs = hungarian_match(iou, min_iou=0.5)
        self.assertEqual(pairs[0][:2], (0, 0))
        iou_v, dice_v = binary_iou_dice(pred[0], gt[0])
        self.assertAlmostEqual(iou_v, 1.0)
        self.assertAlmostEqual(dice_v, 1.0)
        torch.manual_seed(27)
        decoder = _make_decoder(
            suspicion=True,
            num_blocks=2,
            suspect_track_layers=1,
            suspect_write_memory=True,
            suspect_occupancy_gate=False,
            suspect_selective={"direction_alignment": True},
        )
        decoder.direction_align_diag.store_pairs = True
        decoder.query_reflector.reflect_gamma.data.fill_(2.0)
        decoder.eval()
        with torch.no_grad():
            decoder.segmenter(
                _features(decoder), decoder.blocks, H=2, W=2, pe=decoder.pe
            )
        self.assertGreater(len(decoder.direction_align_diag.records), 0)
        rec = decoder.direction_align_diag.records[0]
        self.assertIn("class_orig", rec)
        self.assertEqual(rec["class_orig"].shape[1], decoder.num_q)

    def test_direction_alignment_zero_when_identity(self):
        torch.manual_seed(26)
        decoder = _make_decoder(
            suspicion=True,
            num_blocks=2,
            suspect_track_layers=1,
            suspect_write_memory=True,
            suspect_occupancy_gate=False,
            suspect_selective={"direction_alignment": True},
        )
        decoder.query_reflector.reflect_gamma.data.zero_()
        decoder.eval()
        with torch.no_grad():
            decoder.segmenter(
                _features(decoder), decoder.blocks, H=2, W=2, pe=decoder.pe
            )
        report = decoder.direction_align_diag.summarize()
        self.assertAlmostEqual(
            report["groups"]["all"]["pre_norm_query_l2_mean"], 0.0, places=6
        )
        self.assertAlmostEqual(report["groups"]["all"]["class_l2_mean"], 0.0, places=6)
        self.assertAlmostEqual(report["groups"]["all"]["mask_l1_mean"], 0.0, places=6)

    def test_direction_counterfactual_isolated_and_norm_matched(self):
        torch.manual_seed(23)
        off = _make_decoder(
            suspicion=True,
            num_blocks=2,
            suspect_track_layers=1,
            suspect_write_memory=True,
            suspect_occupancy_gate=False,
            suspect_selective={"decision": {"enabled": False}},
        )
        on = _make_decoder(
            suspicion=True,
            num_blocks=2,
            suspect_track_layers=1,
            suspect_write_memory=True,
            suspect_occupancy_gate=False,
            suspect_selective={
                "direction_counterfactual": True,
                "direction_counterfactual_seed": 20261024,
                "decision": {"enabled": False},
            },
        )
        torch.nn.init.normal_(off.query_reflector.out_proj.weight, std=0.05)
        off.query_reflector.out_proj.bias.data.zero_()
        off.query_reflector.reflect_gamma.data.fill_(4.0)
        off.query_reflector.gate.bias.data.fill_(8.0)
        on.load_state_dict(off.state_dict(), strict=True)
        self.assertIsNotNone(on.direction_cf_diag)
        features = _features(off)
        off.eval()
        on.eval()
        with torch.no_grad():
            out_off = off.segmenter(features.clone(), off.blocks, H=2, W=2, pe=off.pe)
            mem_off = off.last_query_embed.clone()
            out_on = on.segmenter(features.clone(), on.blocks, H=2, W=2, pe=on.pe)
        self.assertTrue(torch.equal(out_off["pred_logits"], out_on["pred_logits"]))
        self.assertTrue(torch.equal(out_off["pred_masks"], out_on["pred_masks"]))
        self.assertTrue(torch.equal(mem_off, on.last_query_embed))
        report = on.direction_cf_diag.summarize()
        self.assertGreater(report["n_frames"], 0)
        self.assertTrue(report["finite_ok"])
        self.assertTrue(report["zero_repeat"]["matches_control"])
        pre = report["pre_block"]["all"]
        self.assertAlmostEqual(pre["original_l2_mean"], pre["negative_l2_mean"], places=6)
        self.assertAlmostEqual(pre["original_l2_mean"], pre["random_l2_mean"], places=6)
        self.assertGreater(pre["original_l2_mean"], 0.0)
        self.assertEqual(
            report["vs_zero"]["original"]["all"]["class_pred_change_rate"],
            report["vs_zero"]["original"]["all"]["class_pred_change_rate"],
        )

    def test_direction_counterfactual_zero_when_identity(self):
        torch.manual_seed(24)
        decoder = _make_decoder(
            suspicion=True,
            num_blocks=2,
            suspect_track_layers=1,
            suspect_write_memory=True,
            suspect_occupancy_gate=False,
            suspect_selective={"direction_counterfactual": True},
        )
        decoder.query_reflector.reflect_gamma.data.zero_()
        decoder.eval()
        with torch.no_grad():
            decoder.segmenter(
                _features(decoder), decoder.blocks, H=2, W=2, pe=decoder.pe
            )
        report = decoder.direction_cf_diag.summarize()
        self.assertAlmostEqual(
            report["vs_zero"]["original"]["all"]["class_mae"], 0.0, places=6
        )
        self.assertAlmostEqual(
            report["vs_zero"]["negative"]["all"]["mask_mae"], 0.0, places=6
        )
        self.assertAlmostEqual(
            report["vs_zero"]["random_matched"]["all"]["class_mae"], 0.0, places=6
        )

    def test_reflection_does_not_write_memory(self):
        torch.manual_seed(2)
        off = _make_decoder(suspicion=False)
        on = _make_decoder(suspicion=True)
        on.load_state_dict(off.state_dict(), strict=True)
        on.query_reflector.reflect_gamma.data.fill_(1.0)
        features = _features(off)
        off.train()
        on.train()
        off.segmenter(features.clone(), off.blocks, H=2, W=2, pe=off.pe)
        on.segmenter(features.clone(), on.blocks, H=2, W=2, pe=on.pe)
        self.assertTrue(torch.equal(off.last_query_embed, on.last_query_embed))


@unittest.skip("original inject/reflect train loop retired")
class ReflectorTrainLoopTest(unittest.TestCase):
    def test_freeze_and_optimizer_only_contain_reflector(self):
        decoder = _make_decoder(
            suspicion=True,
            suspect_selective={"decision": {"enabled": False}},
        )
        freeze_non_reflector_parameters(decoder)
        stats = reflector_parameter_stats(decoder)
        self.assertGreater(stats["reflector"], 0)
        self.assertEqual(stats["trainable"], stats["reflector"])
        self.assertGreater(stats["frozen"], 0)
        groups = reflector_only_param_groups(decoder, lr=1e-5, weight_decay=0.0)
        self.assertTrue(all("query_reflector" in g["name"] for g in groups))
        self.assertEqual(sum(g["params"][0].numel() for g in groups), stats["reflector"])

    def test_forward_loss_backward_updates_reflector_only(self):
        torch.manual_seed(3)
        decoder = _make_decoder(
            suspicion=True,
            suspect_selective={"decision": {"enabled": False}},
        )
        freeze_non_reflector_parameters(decoder)
        frozen_before = {
            name: param.detach().clone()
            for name, param in decoder.named_parameters()
            if not param.requires_grad
        }
        reflector_before = {
            name: param.detach().clone()
            for name, param in decoder.named_parameters()
            if param.requires_grad
        }
        optimizer = torch.optim.AdamW(
            reflector_only_param_groups(decoder, lr=1e-2, weight_decay=0.0)
        )
        decoder.train()
        features = _features(decoder)
        nonzero_grad_names = set()
        changed_names = set()
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            out = decoder.segmenter(features.clone(), decoder.blocks, H=2, W=2, pe=decoder.pe)
            loss = out["pred_logits"].float().pow(2).mean() + out["pred_masks"].float().pow(2).mean()
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for name, param in decoder.named_parameters():
                if not param.requires_grad:
                    self.assertIsNone(param.grad)
                    continue
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)
                if param.grad.abs().sum().item() > 0:
                    nonzero_grad_names.add(name)
            optimizer.step()
            for name, param in decoder.named_parameters():
                if param.requires_grad and not torch.equal(param.detach(), reflector_before[name]):
                    changed_names.add(name)

        self.assertIn("query_reflector.out_proj.weight", nonzero_grad_names)
        self.assertIn("query_reflector.query_proj.weight", nonzero_grad_names)
        self.assertTrue(nonzero_grad_names, "reflector received no gradients")
        self.assertTrue(changed_names, "reflector parameters did not update")
        for name, value in frozen_before.items():
            self.assertTrue(torch.equal(dict(decoder.named_parameters())[name].detach(), value), name)

        stats = reflector_parameter_stats(decoder)
        self.assertEqual(stats["trainable"], stats["reflector"])


@unittest.skip("original selective inject path retired")
class SelectiveCorrectionTest(unittest.TestCase):
    def test_risk_only_matches_baseline_residual(self):
        torch.manual_seed(0)
        base = QueryStateReflector(embed_dim=8, num_heads=2)
        risk_only = QueryStateReflector(
            embed_dim=8, num_heads=2, selective_mode="risk_only"
        )
        risk_only.load_state_dict(base.state_dict(), strict=True)
        torch.nn.init.normal_(base.out_proj.weight, std=0.05)
        risk_only.out_proj.load_state_dict(base.out_proj.state_dict())
        z = torch.randn(2, 4, 8)
        vis = torch.randn(2, 6, 8)
        occ = torch.ones(2, 4, 1)
        y, ent = base.observe(z, vis)
        y2, ent2 = risk_only.observe(z, vis)
        self.assertTrue(torch.allclose(y, y2))
        s, u = base.suspect(z, y, occupancy=occ, attn_entropy=ent)
        s2, u2 = risk_only.suspect(z, y2, occupancy=occ, attn_entropy=ent2)
        risk = risk_only.predict_risk(z, u2, occ, ent2)
        self.assertIsNotNone(risk)
        self.assertTrue(torch.equal(base.inject(z, s, u), risk_only.inject(z, s2, u2, risk)))

    def test_selective_zero_risk_is_identity(self):
        torch.manual_seed(1)
        reflector = QueryStateReflector(
            embed_dim=8,
            num_heads=2,
            occupancy_gate=False,
            selective_mode="selective_correction",
            selective_alpha_max=1.0,
        )
        torch.nn.init.normal_(reflector.out_proj.weight, std=0.2)
        reflector.gate.bias.data.fill_(8.0)
        z = torch.randn(1, 3, 8)
        vis = torch.randn(1, 5, 8)
        occ = torch.ones(1, 3, 1)
        y, ent = reflector.observe(z, vis)
        s, u = reflector.suspect(z, y, occupancy=occ, attn_entropy=ent)
        risk = torch.zeros(1, 3, 1, dtype=z.dtype)
        out = reflector.inject(z, s, u, risk)
        self.assertTrue(torch.allclose(out, z, atol=1e-5))

    def test_selective_changes_residual_relative_to_baseline(self):
        torch.manual_seed(2)
        base = QueryStateReflector(embed_dim=8, num_heads=2, occupancy_gate=False)
        sel = QueryStateReflector(
            embed_dim=8,
            num_heads=2,
            occupancy_gate=False,
            selective_mode="selective_correction",
        )
        sel.load_state_dict(base.state_dict(), strict=True)
        torch.nn.init.normal_(base.out_proj.weight, std=0.2)
        sel.out_proj.load_state_dict(base.out_proj.state_dict())
        base.gate.bias.data.fill_(8.0)
        sel.gate.bias.data.fill_(8.0)
        z = torch.randn(1, 3, 8)
        vis = torch.randn(1, 5, 8)
        occ = torch.ones(1, 3, 1)
        y, ent = base.observe(z, vis)
        s, u = base.suspect(z, y, occupancy=occ, attn_entropy=ent)
        y2, ent2 = sel.observe(z, vis)
        s2, u2 = sel.suspect(z, y2, occupancy=occ, attn_entropy=ent2)
        risk = torch.full((1, 3, 1), 0.25, dtype=z.dtype)
        out_base = base.inject(z, s, u)
        out_sel = sel.inject(z, s2, u2, risk)
        self.assertFalse(torch.allclose(out_base, out_sel))

    def test_old_checkpoint_keeps_risk_head_init(self):
        base = QueryStateReflector(embed_dim=8, num_heads=2)
        risk_only = QueryStateReflector(
            embed_dim=8, num_heads=2, selective_mode="risk_only"
        )
        before = {k: v.detach().clone() for k, v in risk_only.risk_head.state_dict().items()}
        incompatible = risk_only.load_state_dict(base.state_dict(), strict=True)
        self.assertEqual(incompatible.missing_keys, [])
        self.assertEqual(incompatible.unexpected_keys, [])
        self.assertTrue(risk_only.load_report.get("missing_risk_head_kept_init"))
        for key, value in before.items():
            self.assertTrue(torch.equal(risk_only.risk_head.state_dict()[key], value))

    def test_decoder_risk_only_matches_baseline_forward(self):
        torch.manual_seed(4)
        off = _make_decoder(suspicion=True)
        on = _make_decoder(
            suspicion=True,
            suspect_selective={"mode": "risk_only", "alpha_max": 1.0, "hidden_dim": 16},
        )
        on.load_state_dict(off.state_dict(), strict=True)
        features = _features(off)
        off.eval()
        on.eval()
        with torch.no_grad():
            out_off = off.segmenter(features.clone(), off.blocks, H=2, W=2, pe=off.pe)
            out_on = on.segmenter(features.clone(), on.blocks, H=2, W=2, pe=on.pe)
        self.assertTrue(torch.allclose(out_off["pred_logits"], out_on["pred_logits"]))
        self.assertTrue(torch.allclose(out_off["pred_masks"], out_on["pred_masks"]))
        self.assertIn("pred_risk", out_on)
        self.assertFalse(bool(out_on["pred_risk_valid"][:, 0].any()))
        self.assertTrue(bool(out_on["pred_risk_valid"][:, 1].all()))

    def test_risk_head_in_optimizer_and_has_gradient(self):
        torch.manual_seed(5)
        decoder = _make_decoder(
            suspicion=True,
            suspect_selective={"mode": "risk_only", "hidden_dim": 16},
        )
        freeze_non_reflector_parameters(decoder)
        groups = reflector_only_param_groups(decoder, lr=1e-2, weight_decay=0.0)
        names = [g["name"] for g in groups]
        self.assertTrue(any("risk_head" in name for name in names))
        optimizer = torch.optim.AdamW(groups)
        decoder.train()
        features = _features(decoder)
        optimizer.zero_grad(set_to_none=True)
        out = decoder.segmenter(features.clone(), decoder.blocks, H=2, W=2, pe=decoder.pe)
        self.assertIn("pred_risk", out)
        loss = out["pred_risk"].float().pow(2).mean()
        loss.backward()
        risk_grad = False
        for name, param in decoder.named_parameters():
            if "risk_head" in name and param.grad is not None and param.grad.abs().sum() > 0:
                risk_grad = True
        self.assertTrue(risk_grad)

    def test_risk_loss_skips_unmatched_and_empty(self):
        try:
            from revis.criterion_revis import VideoSetCriterion
        except Exception as exc:
            self.skipTest("VideoSetCriterion import unavailable: %s" % exc)

        class DummyMatcher:
            def __call__(self, outputs, targets):
                return [(torch.tensor([0]), torch.tensor([0]))]

        criterion = VideoSetCriterion(
            num_classes=2,
            matcher=DummyMatcher(),
            weight_dict={"loss_ce": 1.0, "loss_mask": 1.0, "loss_dice": 1.0, "loss_risk": 1.0},
            eos_coef=0.1,
            losses=["labels"],
            num_points=8,
            oversample_ratio=1.0,
            importance_sample_ratio=0.0,
        )
        pred_risk = torch.tensor([[[0.2], [0.9]]], requires_grad=True)
        outputs = {
            "pred_risk": pred_risk,
            "pred_risk_valid": torch.tensor([[True, True]]),
            "pred_logits": torch.tensor([[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]]]),
            "pred_masks": torch.ones(1, 2, 1, 4, 4),
        }
        targets = [
            {
                "labels": torch.tensor([0]),
                "ids": torch.tensor([[3]]),
                "masks": torch.ones(1, 1, 4, 4),
            }
        ]
        indices = [(torch.tensor([0]), torch.tensor([0]))]
        losses = criterion.loss_risk(outputs, targets, indices)
        self.assertIn("loss_risk", losses)
        self.assertEqual(criterion.last_risk_stats["used"], 1)
        self.assertEqual(criterion.last_risk_stats["unmatched"], 1)
        losses["loss_risk"].backward()
        self.assertIsNotNone(pred_risk.grad)
        self.assertGreater(pred_risk.grad[0, 0].abs().sum().item(), 0.0)
        self.assertEqual(float(pred_risk.grad[0, 1].abs().sum().item()), 0.0)

        empty = [
            {
                "labels": torch.tensor([0]),
                "ids": torch.tensor([[-1]]),
                "masks": torch.zeros(1, 1, 4, 4),
            }
        ]
        skip = criterion.loss_risk(outputs, empty, indices)
        self.assertEqual(float(skip["loss_risk"].item()), 0.0)
        self.assertEqual(criterion.last_risk_stats["used"], 0)


@unittest.skip("DECISION_SELECT/ALPD is not on the official path")
class DecisionSelectTest(unittest.TestCase):
    def _reflector(self, **kwargs):
        params = dict(
            embed_dim=8,
            num_heads=2,
            occupancy_gate=False,
            decision_enabled=True,
            decision_pareto=False,
            decision_candidates=(0.0, 0.25, 0.5, 1.0),
            decision_min_obs_gain=0.0,
            decision_max_id_risk=1.0,
            decision_occ_thresh=0.5,
        )
        params.update(kwargs)
        reflector = QueryStateReflector(**params)
        torch.nn.init.normal_(reflector.out_proj.weight, std=0.2)
        reflector.gate.bias.data.fill_(8.0)
        return reflector

    def test_disabled_matches_original_and_adds_no_parameters(self):
        torch.manual_seed(0)
        off = QueryStateReflector(embed_dim=8, num_heads=2)
        on = QueryStateReflector(embed_dim=8, num_heads=2, decision_enabled=False)
        on.load_state_dict(off.state_dict(), strict=True)
        self.assertEqual(set(off.state_dict().keys()), set(on.state_dict().keys()))
        z = torch.randn(1, 3, 8)
        vis = torch.randn(1, 5, 8)
        occ = torch.ones(1, 3, 1)
        y, ent = off.observe(z, vis)
        s, u = off.suspect(z, y, occupancy=occ, attn_entropy=ent)
        y2, ent2 = on.observe(z, vis)
        s2, u2 = on.suspect(z, y2, occupancy=occ, attn_entropy=ent2)
        self.assertTrue(torch.equal(off.inject(z, s, u), on.inject(z, s2, u2, y_t=y2, occupancy=occ)))

    def test_background_query_is_not_corrected(self):
        torch.manual_seed(1)
        reflector = self._reflector()
        z = torch.randn(1, 2, 8)
        vis = torch.randn(1, 6, 8)
        occ = torch.tensor([[[0.0], [0.9]]])
        y, ent = reflector.observe(z, vis)
        s, u = reflector.suspect(z, y, occupancy=occ, attn_entropy=ent)
        out = reflector.inject(z, s, u, y_t=y, occupancy=occ)
        self.assertTrue(torch.allclose(out[:, :1], z[:, :1], atol=1e-5))
        self.assertEqual(float(reflector.last_lambda[0, 0]), 0.0)

    def test_no_history_does_not_crash(self):
        torch.manual_seed(2)
        reflector = self._reflector()
        self.assertIsNone(reflector._hist_query)
        z = torch.randn(1, 2, 8)
        vis = torch.randn(1, 6, 8)
        occ = torch.ones(1, 2, 1)
        y, ent = reflector.observe(z, vis)
        s, u = reflector.suspect(z, y, occupancy=occ, attn_entropy=ent)
        out = reflector.inject(z, s, u, y_t=y, occupancy=occ)
        self.assertTrue(torch.isfinite(out).all())
        self.assertIsNotNone(reflector._hist_query)
        self.assertFalse(bool(reflector.last_decision["has_hist"]))

    def test_all_nonzero_candidates_fail_falls_back_to_zero(self):
        torch.manual_seed(3)
        reflector = self._reflector(decision_min_obs_gain=10.0)
        z = torch.randn(1, 2, 8)
        vis = torch.randn(1, 6, 8)
        occ = torch.ones(1, 2, 1)
        y, ent = reflector.observe(z, vis)
        s, u = reflector.suspect(z, y, occupancy=occ, attn_entropy=ent)
        out = reflector.inject(z, s, u, y_t=y, occupancy=occ)
        self.assertTrue(torch.allclose(out, z, atol=1e-5))
        self.assertTrue(torch.equal(reflector.last_lambda, torch.zeros(1, 2, 1)))

    def test_normal_choice_stays_in_candidate_set(self):
        torch.manual_seed(4)
        reflector = self._reflector()
        z = torch.randn(2, 3, 8)
        vis = torch.randn(2, 7, 8)
        occ = torch.ones(2, 3, 1)
        y, ent = reflector.observe(z, vis)
        s, u = reflector.suspect(z, y, occupancy=occ, attn_entropy=ent)
        out = reflector.inject(z, s, u, y_t=y, occupancy=occ)
        self.assertTrue(torch.isfinite(out).all())
        allowed = {0.0, 0.25, 0.5, 1.0}
        for value in reflector.last_lambda.reshape(-1).tolist():
            self.assertTrue(any(abs(value - cand) < 1e-6 for cand in allowed))
        self.assertLessEqual(float(reflector.last_lambda.max()), 1.0)

    def test_first_frame_decoder_skips_decision(self):
        decoder = _make_decoder(
            suspicion=True,
            num_frames=1,
            suspect_selective={
                "mode": "baseline",
                "decision": {"enabled": True, "pareto_enabled": False},
            },
        )
        decoder.eval()
        frame0 = _features(decoder, t=1)
        with torch.no_grad():
            decoder.segmenter(frame0, decoder.blocks, H=2, W=2, pe=decoder.pe, resume=False)
        self.assertIsNone(decoder.query_reflector.last_decision)
        self.assertEqual(decoder.query_reflector.correction_stats["lambda_n"], 0)

    def test_pareto_off_and_on_differ_only_in_filtering(self):
        torch.manual_seed(5)
        objectives = torch.tensor(
            [
                [[[0.0, 0.0, 0.0]]],
                [[[0.2, -0.1, -0.2]]],
                [[[0.1, -0.1, -0.4]]],
                [[[-0.1, -0.5, -0.9]]],
            ],
            dtype=torch.float32,
        )
        nd = pareto_nondominated(objectives)
        self.assertEqual(tuple(nd.shape), (4, 1, 1))
        self.assertTrue(bool(nd[0, 0, 0]))
        self.assertTrue(bool(nd[1, 0, 0]))
        self.assertFalse(bool(nd[2, 0, 0]))
        off = self._reflector(decision_pareto=False)
        on = self._reflector(decision_pareto=True)
        z = torch.randn(1, 2, 8)
        vis = torch.randn(1, 6, 8)
        occ = torch.ones(1, 2, 1)
        y, ent = off.observe(z, vis)
        s, u = off.suspect(z, y, occupancy=occ, attn_entropy=ent)
        off.inject(z, s, u, y_t=y, occupancy=occ)
        y2, ent2 = on.observe(z, vis)
        s2, u2 = on.suspect(z, y2, occupancy=occ, attn_entropy=ent2)
        on.inject(z, s2, u2, y_t=y2, occupancy=occ)
        self.assertEqual(
            off.correction_stats["cand_after_pareto"],
            off.correction_stats["cand_before"],
        )
        self.assertLessEqual(
            on.correction_stats["cand_after_pareto"],
            on.correction_stats["cand_before"],
        )
        summary = summarize_correction_stats(on.correction_stats)
        self.assertIn("lambda_choice_ratio", summary)
        self.assertIsNone(summary["harmful_correction_rate"])

    def test_diagnostics_do_not_change_output_or_parameters(self):
        torch.manual_seed(11)
        off = self._reflector(decision_pareto=True, residual_scale=0.01)
        on = self._reflector(
            decision_pareto=True,
            residual_scale=0.01,
            decision_diagnostics=True,
        )
        on.load_state_dict(off.state_dict(), strict=True)
        self.assertEqual(off.risk_parameter_count(), on.risk_parameter_count())
        self.assertEqual(set(off.state_dict().keys()), set(on.state_dict().keys()))
        z = torch.randn(2, 4, 8)
        vis = torch.randn(2, 7, 8)
        occ = torch.tensor([[[[0.1], [0.8], [0.9], [0.2]]]]).reshape(1, 4, 1).repeat(2, 1, 1)
        y, ent = off.observe(z, vis)
        s, u = off.suspect(z, y, occupancy=occ, attn_entropy=ent)
        out_off = off.inject(z, s, u, y_t=y, occupancy=occ, attn_entropy=ent)
        y2, ent2 = on.observe(z, vis)
        s2, u2 = on.suspect(z, y2, occupancy=occ, attn_entropy=ent2)
        out_on = on.inject(z, s2, u2, y_t=y2, occupancy=occ, attn_entropy=ent2)
        self.assertTrue(torch.equal(out_off, out_on))
        self.assertTrue(torch.equal(off.last_lambda, on.last_lambda))
        z2 = torch.randn(2, 4, 8)
        vis2 = torch.randn(2, 7, 8)
        y, ent = off.observe(z2, vis2)
        s, u = off.suspect(z2, y, occupancy=occ, attn_entropy=ent)
        out_off2 = off.inject(z2, s, u, y_t=y, occupancy=occ, attn_entropy=ent)
        y2, ent2 = on.observe(z2, vis2)
        s2, u2 = on.suspect(z2, y2, occupancy=occ, attn_entropy=ent2)
        out_on2 = on.inject(z2, s2, u2, y_t=y2, occupancy=occ, attn_entropy=ent2)
        self.assertTrue(torch.equal(out_off2, out_on2))
        self.assertTrue(torch.equal(off.last_lambda, on.last_lambda))
        report = on.decision_diag.summarize()
        self.assertGreater(report["n_slots"], 0)
        self.assertIn("G_obs", report)
        self.assertIn("proxy_note", report)

    def test_residual_diagnostics_do_not_change_output(self):
        torch.manual_seed(12)
        off = self._reflector(residual_scale=0.01)
        on = self._reflector(residual_scale=0.01, residual_diagnostics=True)
        on.load_state_dict(off.state_dict(), strict=True)
        z = torch.randn(2, 4, 8)
        vis = torch.randn(2, 7, 8)
        occ = torch.ones(2, 4, 1)
        y, ent = off.observe(z, vis)
        s, u = off.suspect(z, y, occupancy=occ, attn_entropy=ent)
        out_off = off.inject(z, s, u, y_t=y, occupancy=occ)
        y2, ent2 = on.observe(z, vis)
        s2, u2 = on.suspect(z, y2, occupancy=occ, attn_entropy=ent2)
        out_on = on.inject(z, s2, u2, y_t=y2, occupancy=occ)
        self.assertTrue(torch.equal(out_off, out_on))
        self.assertTrue(torch.equal(off.last_lambda, on.last_lambda))
        report = on.residual_diag.summarize()
        self.assertIn("inject", report["sites"])
        self.assertGreater(report["sites"]["inject"]["z"]["n"], 0)
        self.assertAlmostEqual(report["sites"]["inject"]["z"]["finite_ratio"], 1.0)

    def test_amplitude_multiplier_one_matches_and_only_scales_reflect(self):
        torch.manual_seed(13)
        base = self._reflector(residual_scale=0.01, decision_enabled=False)
        one = self._reflector(
            residual_scale=0.01, decision_enabled=False, amplitude_multiplier=1.0
        )
        ten = self._reflector(
            residual_scale=0.01, decision_enabled=False, amplitude_multiplier=10.0
        )
        one.load_state_dict(base.state_dict(), strict=True)
        ten.load_state_dict(base.state_dict(), strict=True)
        z = torch.randn(1, 3, 8)
        vis = torch.randn(1, 5, 8)
        occ = torch.ones(1, 3, 1)
        y, ent = base.observe(z, vis)
        s, u = base.suspect(z, y, occupancy=occ, attn_entropy=ent)
        inj_base = base.inject(z, s, u, y_t=y, occupancy=occ)
        ref_base = base.reflect(z + 0.3, s, u, lambda_sel=base.last_lambda)
        y1, e1 = one.observe(z, vis)
        s1, u1 = one.suspect(z, y1, occupancy=occ, attn_entropy=e1)
        inj_one = one.inject(z, s1, u1, y_t=y1, occupancy=occ)
        ref_one = one.reflect(z + 0.3, s1, u1, lambda_sel=one.last_lambda)
        self.assertTrue(torch.equal(inj_base, inj_one))
        self.assertTrue(torch.equal(ref_base, ref_one))
        y2, e2 = ten.observe(z, vis)
        s2, u2 = ten.suspect(z, y2, occupancy=occ, attn_entropy=e2)
        inj_ten = ten.inject(z, s2, u2, y_t=y2, occupancy=occ)
        ref_ten = ten.reflect(z + 0.3, s2, u2, lambda_sel=ten.last_lambda)
        self.assertTrue(torch.equal(inj_base, inj_ten))
        self.assertFalse(torch.equal(ref_base, ref_ten))
        d_base = ref_base - (z + 0.3)
        d_ten = ref_ten - (z + 0.3)
        self.assertTrue(torch.allclose(d_ten, d_base * 10.0, rtol=1e-5, atol=1e-6))

    def test_missing_observation_does_not_correct(self):
        reflector = self._reflector()
        z = torch.randn(1, 2, 8)
        vis = torch.randn(1, 5, 8)
        occ = torch.ones(1, 2, 1)
        y, ent = reflector.observe(z, vis)
        s, u = reflector.suspect(z, y, occupancy=occ, attn_entropy=ent)
        out = reflector.inject(z, s, u, occupancy=occ)
        self.assertTrue(torch.allclose(out, z, atol=1e-5))

    def test_manual_mode_matches_select_discrete_lambda(self):
        torch.manual_seed(31)
        reflector = self._reflector(decision_pareto=True)
        z = torch.randn(2, 3, 8)
        vis = torch.randn(2, 6, 8)
        occ = torch.ones(2, 3, 1)
        y, ent = reflector.observe(z, vis)
        s, u = reflector.suspect(z, y, occupancy=occ, attn_entropy=ent)
        scale = reflector.residual_scale * reflector.inject_gamma
        amp = reflector.correction_amplitude(s)
        delta = amp * scale * u
        cand = torch.tensor(reflector.decision_candidates, device=z.device, dtype=z.dtype)
        expected, _ = select_discrete_lambda(
            z, y, delta, occ, reflector._hist_query, cand,
            pareto_enabled=True, w_obs=1.0, w_id=1.0, w_cost=1.0,
            min_obs_gain=0.0, max_id_risk=1.0, occ_thresh=0.5,
        )
        got = reflector.decide_lambda(z, y, s, u, occ, scale, attn_entropy=ent)
        self.assertTrue(torch.equal(got, expected))
        self.assertEqual(reflector.decision_mode, "manual")
        self.assertIsNone(reflector.alpd)

    def test_evaluate_then_manual_pick_matches_original_function(self):
        torch.manual_seed(32)
        z = torch.randn(2, 4, 8)
        y = z + 0.05 * torch.randn_like(z)
        delta = 0.02 * torch.randn_like(z)
        occ = torch.tensor([[0.1, 0.8, 0.9, 0.4], [0.7, 0.2, 0.95, 0.6]]).unsqueeze(-1)
        hist = z + 0.01 * torch.randn_like(z)
        cand = torch.tensor([0.0, 0.25, 0.5, 1.0])
        kwargs = dict(
            pareto_enabled=True, w_obs=1.0, w_id=1.0, w_cost=1.0,
            min_obs_gain=0.0, max_id_risk=1.0, occ_thresh=0.5,
        )
        lam_a, aux_a = select_discrete_lambda(z, y, delta, occ, hist, cand, **kwargs)
        aux_b = evaluate_decision_candidates(z, y, delta, occ, hist, cand, **kwargs)
        pick = aux_b["utility"].squeeze(-1).argmax(dim=0)
        lam_b = cand[pick].unsqueeze(-1)
        lam_b = torch.where(aux_b["all_bad"].unsqueeze(-1), lam_b.new_zeros(()), lam_b)
        self.assertTrue(torch.equal(lam_a, lam_b))
        self.assertTrue(torch.equal(aux_a["feasible"], aux_b["feasible"]))
        self.assertTrue(torch.equal(aux_a["nondominated"], aux_b["nondominated"]))


@unittest.skip("DECISION_SELECT/ALPD is not on the official path")
class AdaptiveLearnableDecisionTest(unittest.TestCase):
    def _reflector(self, **kwargs):
        params = dict(
            embed_dim=8,
            num_heads=2,
            occupancy_gate=False,
            decision_enabled=True,
            decision_mode="adaptive_learnable",
            decision_pareto=True,
            decision_candidates=(0.0, 0.25, 0.5, 1.0),
        )
        params.update(kwargs)
        reflector = QueryStateReflector(**params)
        torch.nn.init.normal_(reflector.out_proj.weight, std=0.2)
        reflector.gate.bias.data.fill_(8.0)
        return reflector

    def test_mode_alias_and_feature_layout(self):
        self.assertEqual(parse_decision_mode("learnable"), "adaptive_learnable")
        self.assertEqual(parse_decision_mode("adaptive_learnable"), "adaptive_learnable")
        self.assertEqual(ALPD_FEATURE_NAMES, ("uncertainty", "residual", "objectness", "gain", "cost"))
        self.assertEqual(ALPD_FEATURE_DIM, 5)
        with self.assertRaises(ValueError):
            parse_decision_mode("utility")

    def test_manual_state_dict_has_no_alpd(self):
        manual = QueryStateReflector(embed_dim=8, num_heads=2, decision_enabled=True)
        alpd = self._reflector()
        self.assertFalse(any(k.startswith("alpd.") for k in manual.state_dict()))
        self.assertFalse(any(k.startswith("lpd.") or ".lpd." in k for k in alpd.state_dict()))
        self.assertTrue(any(k.startswith("alpd.") for k in alpd.state_dict()))
        self.assertEqual(alpd.alpd_parameter_count(), 6)

    def test_old_checkpoint_loads_into_both_modes(self):
        old = QueryStateReflector(embed_dim=8, num_heads=2, decision_enabled=True)
        torch.nn.init.normal_(old.out_proj.weight, std=0.05)
        state = old.state_dict()
        manual = QueryStateReflector(embed_dim=8, num_heads=2, decision_enabled=True)
        alpd = self._reflector()
        before = {k: v.detach().clone() for k, v in alpd.alpd.state_dict().items()}
        inc_m = manual.load_state_dict(state, strict=True)
        inc_a = alpd.load_state_dict(state, strict=True)
        self.assertEqual(inc_m.missing_keys, [])
        self.assertEqual(inc_m.unexpected_keys, [])
        self.assertEqual(inc_a.missing_keys, [])
        self.assertEqual(inc_a.unexpected_keys, [])
        self.assertTrue(alpd.load_report.get("missing_alpd_kept_init"))
        for key, value in before.items():
            self.assertTrue(torch.equal(alpd.alpd.state_dict()[key], value))

    def test_manual_loads_alpd_checkpoint(self):
        alpd = self._reflector()
        alpd.alpd.scorer.weight.data.fill_(0.3)
        manual = QueryStateReflector(embed_dim=8, num_heads=2, decision_enabled=True)
        inc = manual.load_state_dict(alpd.state_dict(), strict=True)
        self.assertEqual(inc.missing_keys, [])
        self.assertEqual(inc.unexpected_keys, [])
        self.assertTrue(manual.load_report.get("unexpected_alpd_ignored"))
        self.assertFalse(manual.load_report.get("unexpected_lpd_ignored"))
        self.assertFalse(hasattr(manual, "lpd"))
        self.assertIsNone(manual.alpd)

    def test_manual_ignores_legacy_lpd_keys(self):
        manual = QueryStateReflector(embed_dim=8, num_heads=2, decision_enabled=True)
        state = manual.state_dict()
        state["lpd.scorer.weight"] = torch.ones(1, 6)
        state["lpd.scorer.bias"] = torch.ones(1)
        inc = manual.load_state_dict(state, strict=True)
        self.assertEqual(inc.missing_keys, [])
        self.assertEqual(inc.unexpected_keys, [])
        self.assertTrue(manual.load_report.get("unexpected_lpd_ignored"))

    def test_eval_outputs_feasible_discrete_lambda(self):
        torch.manual_seed(40)
        reflector = self._reflector()
        reflector.alpd.scorer.weight.data.normal_(0.0, 0.5)
        reflector.eval()
        z = torch.randn(2, 3, 8)
        vis = torch.randn(2, 6, 8)
        occ = torch.ones(2, 3, 1)
        y, ent = reflector.observe(z, vis)
        s, u = reflector.suspect(z, y, occupancy=occ, attn_entropy=ent)
        out = reflector.inject(z, s, u, y_t=y, occupancy=occ, attn_entropy=ent)
        self.assertTrue(torch.isfinite(out).all())
        allowed = {0.0, 0.25, 0.5, 1.0}
        for value in reflector.last_lambda.reshape(-1).tolist():
            self.assertTrue(any(abs(value - cand) < 1e-6 for cand in allowed))
        feasible = reflector.last_decision["feasible"]
        pick = reflector.last_decision["pick"]
        all_bad = reflector.last_decision["all_bad"]
        for b in range(2):
            for q in range(3):
                if all_bad[b, q]:
                    self.assertEqual(float(reflector.last_lambda[b, q]), 0.0)
                else:
                    self.assertTrue(bool(feasible[int(pick[b, q]), b, q]))
        feats = reflector.last_decision["alpd_features"]
        self.assertEqual(tuple(feats.shape[-1:]), (ALPD_FEATURE_DIM,))
        self.assertTrue(torch.allclose(feats[0, ..., :3], feats[-1, ..., :3], atol=1e-6))
        self.assertFalse(torch.equal(feats[0, ..., 3:], feats[-1, ..., 3:]))

    def test_features_vary_with_frame_state(self):
        torch.manual_seed(45)
        reflector = self._reflector()
        reflector.eval()
        z1 = torch.randn(1, 3, 8)
        z2 = torch.randn(1, 3, 8) * 2.0
        vis = torch.randn(1, 6, 8)
        occ1 = torch.tensor([[[0.2], [0.9], [0.7]]])
        occ2 = torch.tensor([[[0.95], [0.1], [0.4]]])
        y1, ent1 = reflector.observe(z1, vis)
        s1, u1 = reflector.suspect(z1, y1, occupancy=occ1, attn_entropy=ent1)
        reflector.inject(z1, s1, u1, y_t=y1, occupancy=occ1, attn_entropy=ent1)
        feat1 = reflector.last_decision["alpd_features"].clone()
        y2, ent2 = reflector.observe(z2, vis)
        s2, u2 = reflector.suspect(z2, y2, occupancy=occ2, attn_entropy=ent2)
        reflector.inject(z2, s2, u2, y_t=y2, occupancy=occ2, attn_entropy=ent2)
        feat2 = reflector.last_decision["alpd_features"]
        self.assertFalse(torch.allclose(feat1, feat2, atol=1e-6))
        self.assertFalse(torch.allclose(feat1[..., 0:3], feat2[..., 0:3], atol=1e-6))
        res1 = observation_residual(z1, y1)
        self.assertTrue(torch.allclose(feat1[0, ..., 1:2], res1, atol=1e-5))

    def test_train_soft_lambda_updates_reflector_and_alpd(self):
        torch.manual_seed(41)
        decoder = _make_decoder(
            suspicion=True,
            num_blocks=2,
            suspect_track_layers=1,
            suspect_write_memory=True,
            suspect_occupancy_gate=False,
            suspect_selective={
                "decision": {
                    "enabled": True,
                    "mode": "adaptive_learnable",
                    "pareto_enabled": True,
                },
            },
        )
        torch.nn.init.normal_(decoder.query_reflector.out_proj.weight, std=0.05)
        decoder.query_reflector.out_proj.bias.data.zero_()
        decoder.query_reflector.reflect_gamma.data.fill_(8.0)
        decoder.query_reflector.inject_gamma.data.fill_(8.0)
        decoder.query_reflector.gate.bias.data.fill_(8.0)
        freeze_non_reflector_parameters(decoder, decision_mode="adaptive_learnable")
        stats = reflector_parameter_stats(decoder)
        self.assertEqual(stats["trainable"], stats["reflector"])
        self.assertEqual(stats["alpd"], 6)
        self.assertGreater(stats["reflector"], stats["alpd"])
        groups = reflector_only_param_groups(decoder, lr=1e-2, weight_decay=0.0)
        self.assertTrue(any("alpd" in g["name"] for g in groups))
        self.assertTrue(any("out_proj" in g["name"] for g in groups))
        self.assertTrue(all("query_reflector" in g["name"] for g in groups))
        optimizer = torch.optim.AdamW(groups)
        decoder.train()
        features = _features(decoder)
        optimizer.zero_grad(set_to_none=True)
        out = decoder.segmenter(features.clone(), decoder.blocks, H=2, W=2, pe=decoder.pe)
        loss = out["pred_logits"].float().pow(2).mean() + out["pred_masks"].float().pow(2).mean()
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        alpd_grad = 0.0
        body_grad = 0.0
        for name, param in decoder.named_parameters():
            if not param.requires_grad:
                self.assertNotIn("query_reflector", name.split("."))
                self.assertIsNone(param.grad, name)
                continue
            self.assertIn("query_reflector", name.split("."))
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)
            mag = float(param.grad.detach().abs().sum().item())
            if "alpd" in name.split("."):
                alpd_grad += mag
            else:
                body_grad += mag
        self.assertGreater(alpd_grad, 0.0)
        self.assertGreater(body_grad, 0.0)
        before_alpd = [p.detach().clone() for p in decoder.query_reflector.alpd.parameters()]
        before_body = decoder.query_reflector.out_proj.weight.detach().clone()
        optimizer.step()
        decoder.query_reflector.accumulate_alpd_step_stats()
        changed = False
        for prev, param in zip(before_alpd, decoder.query_reflector.alpd.parameters()):
            if not torch.equal(prev, param.detach()):
                changed = True
        self.assertTrue(changed)
        self.assertFalse(torch.equal(before_body, decoder.query_reflector.out_proj.weight.detach()))
        self.assertGreater(decoder.query_reflector.alpd_train_stats["last_grad_norm"], 0.0)
        lam = decoder.query_reflector.last_lambda
        self.assertTrue(torch.isfinite(lam).all())
        self.assertTrue(bool(decoder.query_reflector.last_decision["soft"]))
        self.assertIn("feasible", decoder.query_reflector.last_decision)
        self.assertIn("nondominated", decoder.query_reflector.last_decision)

    def test_save_reload_eval_reproducible(self):
        torch.manual_seed(42)
        first = self._reflector()
        first.alpd.scorer.weight.data.normal_(0.0, 0.4)
        first.alpd.scorer.bias.data.normal_(0.0, 0.1)
        second = self._reflector()
        inc = second.load_state_dict(first.state_dict(), strict=True)
        self.assertEqual(inc.missing_keys, [])
        self.assertEqual(inc.unexpected_keys, [])
        first.eval()
        second.eval()
        z = torch.randn(2, 3, 8)
        vis = torch.randn(2, 6, 8)
        occ = torch.ones(2, 3, 1)
        y, ent = first.observe(z, vis)
        s, u = first.suspect(z, y, occupancy=occ, attn_entropy=ent)
        out_a = first.inject(z, s, u, y_t=y, occupancy=occ, attn_entropy=ent)
        y2, ent2 = second.observe(z, vis)
        s2, u2 = second.suspect(z, y2, occupancy=occ, attn_entropy=ent2)
        out_b = second.inject(z, s2, u2, y_t=y2, occupancy=occ, attn_entropy=ent2)
        self.assertTrue(torch.equal(out_a, out_b))
        self.assertTrue(torch.equal(first.last_lambda, second.last_lambda))

    def test_alpd_fallback_and_single_candidate(self):
        torch.manual_seed(43)
        reflector = self._reflector(decision_min_obs_gain=10.0)
        reflector.eval()
        z = torch.randn(1, 2, 8)
        vis = torch.randn(1, 6, 8)
        occ = torch.ones(1, 2, 1)
        y, ent = reflector.observe(z, vis)
        s, u = reflector.suspect(z, y, occupancy=occ, attn_entropy=ent)
        out = reflector.inject(z, s, u, y_t=y, occupancy=occ, attn_entropy=ent)
        self.assertTrue(torch.allclose(out, z, atol=1e-5))
        self.assertTrue(torch.equal(reflector.last_lambda, torch.zeros(1, 2, 1)))
        self.assertEqual(int(reflector.last_decision["pick"].abs().sum().item()), 0)

        one = self._reflector(decision_candidates=(0.0,))
        one.eval()
        y, ent = one.observe(z, vis)
        s, u = one.suspect(z, y, occupancy=occ, attn_entropy=ent)
        one.inject(z, s, u, y_t=y, occupancy=occ, attn_entropy=ent)
        for value in one.last_lambda.reshape(-1).tolist():
            self.assertAlmostEqual(value, 0.0, places=6)

    def test_decoder_manual_and_alpd_forward(self):
        torch.manual_seed(44)
        manual = _make_decoder(
            suspicion=True,
            num_blocks=2,
            suspect_track_layers=1,
            suspect_write_memory=True,
            suspect_occupancy_gate=False,
            suspect_selective={
                "decision": {"enabled": True, "mode": "manual", "pareto_enabled": True},
            },
        )
        alpd = _make_decoder(
            suspicion=True,
            num_blocks=2,
            suspect_track_layers=1,
            suspect_write_memory=True,
            suspect_occupancy_gate=False,
            suspect_selective={
                "decision": {
                    "enabled": True,
                    "mode": "adaptive_learnable",
                    "pareto_enabled": True,
                },
            },
        )
        alpd.load_state_dict(manual.state_dict(), strict=True)
        features = _features(manual)
        manual.eval()
        alpd.eval()
        with torch.no_grad():
            out_m = manual.segmenter(features.clone(), manual.blocks, H=2, W=2, pe=manual.pe)
            out_a = alpd.segmenter(features.clone(), alpd.blocks, H=2, W=2, pe=alpd.pe)
        self.assertTrue(torch.isfinite(out_m["pred_logits"]).all())
        self.assertTrue(torch.isfinite(out_a["pred_logits"]).all())
        self.assertIsNone(manual.query_reflector.alpd)
        self.assertIsNotNone(alpd.query_reflector.alpd)


if __name__ == "__main__":
    unittest.main()
