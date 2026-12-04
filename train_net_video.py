# ---------------------------------------------------------------
# © 2025 Mobile Perception Systems Lab at TU/e. All rights reserved.
# Licensed under the MIT License.
#
# This file is based on the MaskFormer Training Script from detectron2.
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# ---------------------------------------------------------------

try:
    from shapely.errors import ShapelyDeprecationWarning
    import warnings

    warnings.filterwarnings("ignore", category=ShapelyDeprecationWarning)
except Exception:
    pass

import logging
import os
from collections import OrderedDict
from typing import Any, Dict, List, Optional

import torch

import detectron2.utils.comm as comm
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.engine import (
    DefaultTrainer,
    default_argument_parser,
    default_setup,
    launch,
)
from detectron2.evaluation import (
    DatasetEvaluator,
    inference_on_dataset,
    print_csv_format,
    verify_results,
)
from detectron2.projects.deeplab import add_deeplab_config
from detectron2.utils.logger import setup_logger

from revis import (
    YTVISDatasetMapper,
    CocoClipDatasetMapper,
    PanopticDatasetVideoMapper,
    SemanticDatasetVideoMapper,
    YTVISEvaluator,
    VPSEvaluator,
    VSSEvaluator,
    add_revis_config,
    merge_revis_config,
    build_combined_loader,
    build_detection_train_loader,
    build_detection_test_loader,
)
from revis.modeling.flash_attention import configure_flash_attn
from revis.modeling.query_state_reflector import (
    freeze_non_action_risk_parameters,
    freeze_non_decoder_parameters,
    freeze_non_expert_delta_parameters,
    freeze_non_hier_gain_parameters,
    freeze_non_joint_gain_parameters,
    unfreeze_encoder_tail_blocks,
)
from revis.modeling.warmup_poly_schedule import WarmupPolySchedule
from torch.optim import AdamW

try:
    import wandb
except Exception:
    wandb = None


def _unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def _iter_infer_hist_modules(model):
    root = _unwrap_model(model)
    for module in root.modules():
        if hasattr(module, "reset_infer_action_hist") and hasattr(
            module, "infer_action_hist_summary"
        ):
            yield module


def _reset_infer_action_hist(model):
    for module in _iter_infer_hist_modules(model):
        module.reset_infer_action_hist()


def _log_infer_action_hist(logger, model):
    for module in _iter_infer_hist_modules(model):
        hist = module.infer_action_hist_summary()
        compact = {
            k: hist.get(k)
            for k in (
                "NONE",
                "T",
                "V",
                "TV",
                "n_occ",
                "n_all",
                "correction_coverage",
                "decision_policy",
                "applied_l2_mean",
            )
            if k in hist
        }
        logger.info("REVIS infer action hist: %s", compact)
        print(f"REVIS infer action hist: {compact}", flush=True)


class Trainer(DefaultTrainer):
    """Extension of the Trainer class adapted to MaskFormer."""

    @classmethod
    def prepare_decoder_finetune(cls, cfg, model, stage="decoder"):
        hier = getattr(cfg.MODEL.BACKBONE.SUSPICION, "HIERARCHICAL_REFLECTION", None)
        if hier is not None and bool(getattr(hier, "EXPERT_ONLY_TRAIN", False)):
            freeze_non_expert_delta_parameters(model)
            return stage
        if hier is not None and bool(getattr(hier, "GAIN_ONLY_TRAIN", False)):
            freeze_non_hier_gain_parameters(model)
            return stage
        if hier is not None and bool(getattr(hier, "JOINT_GAIN_ONLY_TRAIN", False)):
            freeze_non_joint_gain_parameters(model)
            return stage
        if hier is not None and bool(getattr(hier, "ACTION_RISK_ONLY_TRAIN", False)):
            freeze_non_action_risk_parameters(model)
            return stage
        freeze_non_decoder_parameters(model)
        n_tail = int(getattr(cfg.MODEL.BACKBONE.SUSPICION, "TRAIN_ENCODER_TAIL", 0) or 0)
        if n_tail > 0:
            unfreeze_encoder_tail_blocks(model, n_tail)
        return stage

    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
            os.makedirs(output_folder, exist_ok=True)

        evaluator_dict = {
            "vis": YTVISEvaluator,
            "vss": VSSEvaluator,
            "vps": VPSEvaluator,
        }
        assert cfg.MODEL.BACKBONE.TEST.TASK in evaluator_dict.keys()
        return evaluator_dict[cfg.MODEL.BACKBONE.TEST.TASK](
            dataset_name, cfg, True, output_folder
        )

    @classmethod
    def build_train_loader(cls, cfg):
        assert (
            len(cfg.DATASETS.DATASET_RATIO)
            == len(cfg.DATASETS.TRAIN)
            == len(cfg.DATASETS.DATASET_NEED_MAP)
            == len(cfg.DATASETS.DATASET_TYPE)
        )
        mapper_dict = {
            "video_instance": YTVISDatasetMapper,
            "video_panoptic": PanopticDatasetVideoMapper,
            "video_semantic": SemanticDatasetVideoMapper,
            "image_instance": CocoClipDatasetMapper,
        }
        mappers = []
        for dataset_name, dataset_type, dataset_need_map in zip(
            cfg.DATASETS.TRAIN, cfg.DATASETS.DATASET_TYPE, cfg.DATASETS.DATASET_NEED_MAP
        ):
            if dataset_type not in mapper_dict:
                raise NotImplementedError
            _mapper = mapper_dict[dataset_type]
            mappers.append(
                _mapper(
                    cfg,
                    is_train=True,
                    is_tgt=not dataset_need_map,
                    src_dataset_name=dataset_name,
                )
            )
        assert len(mappers) > 0, "No dataset is chosen!"

        if len(mappers) == 1:
            return build_detection_train_loader(
                cfg, mapper=mappers[0], dataset_name=cfg.DATASETS.TRAIN[0]
            )
        loaders = [
            build_detection_train_loader(cfg, mapper=mapper, dataset_name=dataset_name)
            for mapper, dataset_name in zip(mappers, cfg.DATASETS.TRAIN)
        ]
        return build_combined_loader(cfg, loaders, cfg.DATASETS.DATASET_RATIO)

    @classmethod
    def build_test_loader(cls, cfg, dataset_name, dataset_type):
        mapper_dict = {
            "video_instance": YTVISDatasetMapper,
            "video_panoptic": PanopticDatasetVideoMapper,
            "video_semantic": SemanticDatasetVideoMapper,
        }
        if dataset_type not in mapper_dict:
            raise NotImplementedError
        mapper = mapper_dict[dataset_type](cfg, is_train=False)
        return build_detection_test_loader(cfg, dataset_name, mapper=mapper)

    @classmethod
    def build_optimizer(cls, cfg, model):
        cls.prepare_decoder_finetune(cfg, model)
        lr = float(cfg.SOLVER.BASE_LR)
        suspect = getattr(cfg.MODEL.BACKBONE, "SUSPICION", None)
        if suspect is not None and bool(getattr(suspect, "TRAIN_DECODER", False)):
            lr = float(getattr(suspect, "LR", lr) or lr)
        param_groups = [
            {"params": [param], "lr": lr, "name": name}
            for name, param in model.named_parameters()
            if param.requires_grad
        ]
        if not param_groups:
            raise RuntimeError("optimizer has no trainable parameters")
        n_tensors = len(param_groups)
        n_params = sum(p["params"][0].numel() for p in param_groups)
        print(f"[optimizer] lr={lr:g} tensors={n_tensors} params={n_params}")
        return AdamW(param_groups, weight_decay=cfg.SOLVER.WEIGHT_DECAY)

    @classmethod
    def build_lr_scheduler(cls, cfg, optimizer):
        return WarmupPolySchedule(
            optimizer,
            warmup_steps=cfg.SOLVER.WARMUP_STEPS,
            total_steps=cfg.SOLVER.MAX_ITER,
            poly_power=cfg.SOLVER.POLY_POWER,
        )

    @classmethod
    def test(cls, cfg, model, evaluators=None):
        from torch.cuda.amp import autocast

        logger = logging.getLogger(__name__)
        if isinstance(evaluators, DatasetEvaluator):
            evaluators = [evaluators]
        if evaluators is not None:
            assert len(cfg.DATASETS.TEST) == len(evaluators), "{} != {}".format(
                len(cfg.DATASETS.TEST), len(evaluators)
            )

        results = OrderedDict()
        for idx, dataset_name in enumerate(cfg.DATASETS.TEST):
            dataset_type = cfg.DATASETS.DATASET_TYPE_TEST[idx]
            data_loader = cls.build_test_loader(cfg, dataset_name, dataset_type)
            if evaluators is not None:
                evaluator = evaluators[idx]
            else:
                try:
                    evaluator = cls.build_evaluator(cfg, dataset_name)
                except NotImplementedError:
                    logger.warning(
                        "No evaluator found. Use `DefaultTrainer.test(evaluators=)`, "
                        "or implement its `build_evaluator` method."
                    )
                    results[dataset_name] = {}
                    continue
            _reset_infer_action_hist(model)
            with autocast():
                results_i = inference_on_dataset(model, data_loader, evaluator)
            results[dataset_name] = results_i
            if comm.is_main_process():
                assert isinstance(
                    results_i, dict
                ), "Evaluator must return a dict on the main process. Got {} instead.".format(
                    results_i
                )
                logger.info(
                    "Evaluation results for {} in csv format:".format(dataset_name)
                )
                print_csv_format(results_i)
                _log_infer_action_hist(logger, model)

        if len(results) == 1:
            results = list(results.values())[0]
        return results


def setup(args):
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_revis_config(cfg)
    merge_revis_config(cfg, args.config_file, args.opts)
    cfg.freeze()
    default_setup(cfg, args)
    setup_logger(output=cfg.OUTPUT_DIR, distributed_rank=comm.get_rank(), name="revis")
    configure_flash_attn(bool(cfg.MODEL.BACKBONE.FLASH_ATTN))

    wandb_mode = os.environ.get("WANDB_MODE", "")
    if comm.get_rank() == 0 and wandb is not None and wandb_mode != "disabled":
        wandb.init(
            id=cfg.OUTPUT_DIR.rstrip("/").rsplit("/", 1)[-1],
            project="revis",
            config=cfg,
            sync_tensorboard=True,
            resume="allow",
            dir=cfg.OUTPUT_DIR,
            settings=wandb.Settings(start_method="fork"),
        )
        wandb.define_metric("trainer/global_step")
        wandb.define_metric("*", step_metric="trainer/global_step")

    return cfg


def main(args):
    cfg = setup(args)

    if args.eval_only:
        model = Trainer.build_model(cfg)
        DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
            cfg.MODEL.WEIGHTS, resume=args.resume
        )
        raw_model = model.module if hasattr(model, "module") else model
        if cfg.MODEL.BACKBONE.get("FUSED_QKV", False):
            raw_model.backbone._maybe_apply_fused_qkv()
        res = Trainer.test(cfg, model)
        if cfg.TEST.AUG.ENABLED:
            raise NotImplementedError
        if comm.is_main_process():
            verify_results(cfg, res)
        return res

    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    return trainer.train()


if __name__ == "__main__":
    parser = default_argument_parser()
    args = parser.parse_args()
    if not args.dist_url:
        args.dist_url = "tcp://127.0.0.1:50263"
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        args=(args,),
    )
