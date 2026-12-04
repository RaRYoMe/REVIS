#!/usr/bin/env python3
"""Official HQ-YTVIS Tube-Boundary AP / Tube-Mask AP evaluator.

Uses SysCV/vmt cocoapi_hq logic (Ke et al., ECCV 2022) via tools/eval/hqvis_api,
with system pycocotools.mask for RLE ops (compatible with current NumPy).

Example:
  python tools/eval/eval_hqvis_boundary.py \\
    --gt $DETECTRON2_DATASETS/HQ-VIS/ytvis_hq-val.json \\
    --pred /path/to/inference/results.json \\
    --out /path/to/inference
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hqvis_api.ytvos import YTVOS  # noqa: E402
from hqvis_api.ytvoseval import YTVOSeval  # noqa: E402


def _summarize(coco_eval: YTVOSeval) -> dict:
    s = coco_eval.stats
    return {
        "AP": float(s[0] * 100),
        "AP50": float(s[1] * 100),
        "AP75": float(s[2] * 100),
        "APs": float(s[3] * 100),
        "APm": float(s[4] * 100),
        "APl": float(s[5] * 100),
        "AR1": float(s[6] * 100),
        "AR10": float(s[7] * 100),
    }


def evaluate_one(gt_json: str, pred_json: str, iou_type: str, get_boundary: bool) -> dict:
    print(f"\n===== HQ eval iouType={iou_type} get_boundary={get_boundary} =====")
    print(f"GT:   {gt_json}")
    print(f"Pred: {pred_json}")
    ytvos = YTVOS(gt_json, get_boundary=get_boundary)
    if len(ytvos.anns) == 0:
        raise RuntimeError(f"no annotations in {gt_json}")
    dets = ytvos.loadRes(pred_json)
    ev = YTVOSeval(ytvos, dets, iou_type)
    ev.params.vidIds = ytvos.getVidIds()
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return _summarize(ev)


def main() -> None:
    parser = argparse.ArgumentParser(description="HQ-YTVIS AP^B / AP^M evaluation")
    parser.add_argument(
        "--gt",
        required=True,
        help="HQ-YTVIS annotation json (val or test)",
    )
    parser.add_argument("--pred", required=True, help="prediction results.json")
    parser.add_argument(
        "--out",
        default="",
        help="directory to write hq_scores.json / hq_scores.txt (default: pred dir)",
    )
    parser.add_argument(
        "--skip-mask",
        action="store_true",
        help="only run Tube-Boundary AP (skip Tube-Mask AP)",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.gt):
        raise SystemExit(f"GT not found: {args.gt}")
    if not os.path.isfile(args.pred):
        raise SystemExit(f"pred not found: {args.pred}")

    out_dir = args.out or str(Path(args.pred).resolve().parent)
    os.makedirs(out_dir, exist_ok=True)

    boundary = evaluate_one(args.gt, args.pred, iou_type="boundary", get_boundary=True)
    results = {
        "APB": boundary["AP"],
        "APB50": boundary["AP50"],
        "APB75": boundary["AP75"],
        "ARB1": boundary["AR1"],
        "ARB10": boundary["AR10"],
        "boundary_full": boundary,
    }

    if not args.skip_mask:
        mask = evaluate_one(args.gt, args.pred, iou_type="segm", get_boundary=False)
        results.update(
            {
                "APM": mask["AP"],
                "APM50": mask["AP50"],
                "APM75": mask["AP75"],
                "ARM1": mask["AR1"],
                "ARM10": mask["AR10"],
                "mask_full": mask,
            }
        )

    json_path = os.path.join(out_dir, "hq_scores.json")
    txt_path = os.path.join(out_dir, "hq_scores.txt")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    lines = [
        f"APB: {results['APB']:.4f}",
        f"APB50: {results['APB50']:.4f}",
        f"APB75: {results['APB75']:.4f}",
        f"ARB1: {results['ARB1']:.4f}",
        f"ARB10: {results['ARB10']:.4f}",
    ]
    if "APM" in results:
        lines += [
            f"APM: {results['APM']:.4f}",
            f"APM50: {results['APM50']:.4f}",
            f"APM75: {results['APM75']:.4f}",
            f"ARM1: {results['ARM1']:.4f}",
            f"ARM10: {results['ARM10']:.4f}",
        ]
    with open(txt_path, "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n===== HQ summary =====")
    print("\n".join(lines))
    print(f"wrote {json_path}")
    print(f"wrote {txt_path}")


if __name__ == "__main__":
    main()
