#!/usr/bin/env python
"""Start-up checks before REVIS finetune. Does not build the model on GPU.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path


VIDEO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_ID = 5


def _fail(message: str) -> None:
    print("PREFLIGHT FAIL: " + message, file=sys.stderr)
    raise SystemExit(1)


def _ok(message: str) -> None:
    print("PREFLIGHT: " + message)


def _load_checkpoint_state(path: Path) -> dict:
    import torch

    try:
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(str(path), map_location="cpu")
    if torch.is_tensor(payload):
        _fail("checkpoint is a tensor, not a state dict: " + str(path))
    if not isinstance(payload, dict):
        _fail("checkpoint is not a dict: " + str(path))
    if "model" in payload and isinstance(payload["model"], dict):
        return payload["model"]
    return payload


def _inspect_value_head(state: dict) -> dict:
    value_keys = sorted(key for key in state if "value_estimator" in key)
    fid_keys = [key for key in value_keys if key.endswith("value_estimator.feature_id")]
    schema = None
    if fid_keys:
        raw = state[fid_keys[0]]
        import torch

        schema = int(raw.item() if torch.is_tensor(raw) else raw)
    last_abs_max = None
    last_keys = [key for key in value_keys if key.endswith("value_estimator.net.2.weight")]
    if last_keys:
        import torch

        tensor = state[last_keys[0]]
        if torch.is_tensor(tensor):
            last_abs_max = float(tensor.detach().float().abs().max().item())
    action = "kept_constructor_init"
    if value_keys and schema == SCHEMA_ID:
        action = "loaded_schema5"
    elif value_keys and schema is None:
        action = "refused_untagged_value_head"
    elif value_keys and schema != SCHEMA_ID:
        action = "refused_incompatible_schema"
    return {
        "action": action,
        "code_schema": SCHEMA_ID,
        "checkpoint_schema": schema,
        "n_value_keys": len(value_keys),
        "example_keys": value_keys[:8],
        "value_last_abs_max": last_abs_max,
        "n_state_keys": len(state),
    }


def _yaml_query_strategy(cfg_path: Path) -> str:
    text = cfg_path.read_text(encoding="utf-8")
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("QUERY_STRATEGY:"):
            return stripped.split(":", 1)[1].strip().strip("'\"")
    return ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--flow", required=True)
    parser.add_argument("--train-entry", required=True)
    parser.add_argument("--python", required=True)
    parser.add_argument("--datasets", required=True)
    parser.add_argument("--train-only", required=True)
    parser.add_argument("--train-decoder", required=True)
    parser.add_argument("--finetune-stage", required=True)
    parser.add_argument("--enable-value-loss", required=True)
    parser.add_argument("--explore-eps", required=True)
    parser.add_argument("--enable-decision", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument(
        "--train-images",
        default="",
        help="Train image root. Empty: YT-21/train/JPEGImages under --datasets.",
    )
    parser.add_argument(
        "--train-json",
        default="",
        help="Train annotation json. Empty: YT-21/train/instances.json under --datasets.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Allow OUTPUT_DIR that already has checkpoints; trainer will resume.",
    )
    args = parser.parse_args()

    cfg = Path(args.cfg)
    weights = Path(args.weights)
    out = Path(args.out)
    train_entry = Path(args.train_entry)
    report_path = Path(args.report)

    if args.flow not in ("revis", "adaptive_pareto"):
        _fail("FLOW must be revis, got " + args.flow)
    if args.finetune_stage not in ("reflector", "decoder"):
        _fail("FINETUNE_STAGE must be reflector or decoder, got " + args.finetune_stage)
    if args.finetune_stage == "reflector":
        if args.train_only != "True" or args.train_decoder != "False":
            _fail("reflector stage requires TRAIN_ONLY=True TRAIN_DECODER=False")
    else:
        if args.train_only != "False" or args.train_decoder != "True":
            _fail("decoder stage requires TRAIN_ONLY=False TRAIN_DECODER=True")
    if args.enable_value_loss != "True":
        _fail("official finetune requires ENABLE_VALUE_LOSS=True")
    if args.enable_decision != "False":
        _fail("DECISION_SELECT/ALPD must stay off, got ENABLE_DECISION=" + args.enable_decision)
    try:
        explore = float(args.explore_eps)
    except ValueError:
        _fail("EXPLORE_EPS is not a float: " + args.explore_eps)
    if explore != 0.0:
        _fail("EXPLORE_EPS must be 0.0, got " + args.explore_eps)

    python = Path(args.python)
    if not python.is_file():
        _fail("python interpreter missing: " + str(python))
    if not cfg.is_file():
        _fail("official yaml missing: " + str(cfg))
    if not train_entry.is_file():
        _fail("train entry missing: " + str(train_entry))
    if not weights.is_file():
        _fail("init checkpoint missing: " + str(weights))

    strategy = _yaml_query_strategy(cfg)
    if strategy not in ("revis", "adaptive_pareto"):
        _fail("yaml QUERY_STRATEGY must be revis, got " + repr(strategy))

    datasets = Path(args.datasets)
    if args.train_images:
        train_images = Path(args.train_images)
    else:
        train_images = datasets / "YT-21" / "train" / "JPEGImages"
    if args.train_json:
        train_json = Path(args.train_json)
    else:
        train_json = datasets / "YT-21" / "train" / "instances.json"
    if not train_images.is_dir() or not train_json.is_file():
        _fail(
            "train data missing: images="
            + str(train_images)
            + " json="
            + str(train_json)
        )

    if importlib.util.find_spec("torch") is None:
        _fail("required python module missing: torch")

    sys.path.insert(0, str(VIDEO_ROOT))
    from revis.modeling.adaptive_pareto import VALUE_FEATURE_SCHEMA_ID
    from revis.modeling.proposed_query_strategy import parse_query_strategy

    if int(VALUE_FEATURE_SCHEMA_ID) != SCHEMA_ID:
        _fail("code schema is %s, preflight expects %s" % (VALUE_FEATURE_SCHEMA_ID, SCHEMA_ID))
    if parse_query_strategy("revis") != "revis":
        _fail("parse_query_strategy rejected revis")

    state = _load_checkpoint_state(weights)
    value_report = _inspect_value_head(state)
    if value_report["action"] == "loaded_schema5":
        _ok(
            "value head schema 5 tensors are present in the checkpoint "
            "(%s keys). They will load by name." % value_report["n_value_keys"]
        )
    elif value_report["action"] == "kept_constructor_init":
        _ok(
            "checkpoint has no value_estimator tensors. Official start from "
            "native REVIS weights: schema 5 value head keeps constructor init "
            "(last layer zeros). This is not a loaded pretrained value head."
        )
    else:
        _ok(
            "checkpoint value head schema=%s is not code schema %s. "
            "Official load will refuse those tensors and keep constructor "
            "init. Remaining REVIS tensors still load. action=%s"
            % (
                value_report["checkpoint_schema"],
                SCHEMA_ID,
                value_report["action"],
            )
        )

    if out.exists():
        blocked = []
        for name in ("last_checkpoint",):
            if (out / name).exists():
                blocked.append(name)
        blocked.extend(path.name for path in out.glob("model_*.pth"))
        if blocked and args.resume:
            _ok(
                "resume: OUTPUT_DIR already has "
                + ", ".join(blocked[:8])
                + "; trainer will continue from last_checkpoint"
            )
        elif blocked:
            _fail(
                "OUTPUT_DIR already has experiment files and must not be overwritten: "
                + str(out)
                + " ("
                + ", ".join(blocked[:8])
                + ")"
            )

    report = {
        "flow": args.flow,
        "cfg": str(cfg),
        "weights": str(weights),
        "out": str(out),
        "train_entry": str(train_entry),
        "train_only": args.train_only,
        "train_decoder": args.train_decoder,
        "finetune_stage": args.finetune_stage,
        "enable_value_loss": args.enable_value_loss,
        "explore_eps": explore,
        "enable_decision": args.enable_decision,
        "trainable": (
            "stage=reflector: TRAIN_ONLY freezes native REVIS; optimizer is "
            "query_reflector only. "
            "stage=decoder: encoder stays frozen; Decoder (including "
            "query_reflector) is trainable. VALUE_LOSS_WEIGHT=1.0 keeps "
            "the value head trainable."
            if args.finetune_stage == "decoder"
            else
            "TRAIN_ONLY=True freezes native REVIS; optimizer groups are "
            "query_reflector only (observer, gate, gamma, value_estimator). "
            "VALUE_LOSS_WEIGHT=1.0 keeps the value head trainable."
        ),
        "value_head": value_report,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    _ok("wrote " + str(report_path))
    _ok("official finetune preflight passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
