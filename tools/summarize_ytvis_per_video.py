"""Per-video YTVIS AP from official results.json. Read-only."""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from detectron2.data import MetadataCatalog

from revis.data_video.datasets.ytvis_api.ytvos import YTVOS
from revis.data_video.datasets.ytvis_api.ytvoseval import YTVOSeval


def metrics_from_eval(coco_eval) -> dict:
    names = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AR1", "AR10"]
    return {
        name: float(coco_eval.stats[idx] * 100) if coco_eval.stats[idx] >= 0 else float("nan")
        for idx, name in enumerate(names)
    }


def evaluate_predictions(coco_gt, predictions, vid_ids=None):
    results = copy.deepcopy(predictions)
    for item in results:
        item.pop("bbox", None)
    coco_dt = coco_gt.loadRes(results)
    coco_eval = YTVOSeval(coco_gt, coco_dt)
    coco_eval.params.maxDets = [1, 10, 100]
    if vid_ids is not None:
        coco_eval.params.vidIds = list(vid_ids)
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    return coco_eval


def per_video_metrics(gt_json: str, predictions: list) -> tuple[dict, list]:
    coco_gt = YTVOS(gt_json)
    vid_ids = sorted({int(p["video_id"]) for p in predictions})
    overall = evaluate_predictions(coco_gt, predictions, vid_ids=vid_ids)
    overall_m = metrics_from_eval(overall)
    rows = []
    for vid in vid_ids:
        subset = [p for p in predictions if int(p["video_id"]) == vid]
        if not subset:
            continue
        ev = evaluate_predictions(coco_gt, subset, vid_ids=[vid])
        row = {"video_id": vid, **metrics_from_eval(ev)}
        rows.append(row)
    aps = np.array([r["AP"] for r in rows], dtype=np.float64)
    summary = {
        "overall": overall_m,
        "n_videos": len(rows),
        "video_ap_mean": float(np.nanmean(aps)) if len(aps) else float("nan"),
        "video_ap_median": float(np.nanmedian(aps)) if len(aps) else float("nan"),
    }
    return summary, rows


def gain_vs_none(rows, none_rows) -> dict:
    none_map = {int(r["video_id"]): r["AP"] for r in none_rows}
    gains = []
    for r in rows:
        base = none_map.get(int(r["video_id"]))
        if base is None or np.isnan(base) or np.isnan(r["AP"]):
            continue
        gains.append(float(r["AP"] - base))
    arr = np.array(gains, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "positive_ratio": float((arr > 1e-6).mean()),
        "negative_ratio": float((arr < -1e-6).mean()),
        "zero_ratio": float((np.abs(arr) <= 1e-6).mean()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--dataset", default="ytvis_2021_val")
    parser.add_argument("--none-results", default="")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    # Ensure YTVIS metadata is registered.
    import revis.data_video.datasets.builtin  # noqa: F401

    predictions = json.loads(Path(args.results).read_text())
    meta = MetadataCatalog.get(args.dataset)
    summary, rows = per_video_metrics(meta.json_file, predictions)
    report = {"summary": summary, "videos": rows}
    if args.none_results:
        none_pred = json.loads(Path(args.none_results).read_text())
        _, none_rows = per_video_metrics(meta.json_file, none_pred)
        report["gain_vs_none"] = gain_vs_none(rows, none_rows)
        report["none_videos"] = none_rows
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text)


if __name__ == "__main__":
    main()
