#!/usr/bin/env python3
"""Standalone CPU COCO evaluator reproducing Table II metrics for PGFDet (Ours-Y & Ours-R) on C-RGBS."""
from __future__ import annotations

import argparse
import contextlib
import gzip
import io
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

SCENARIOS = [
    ("Q1_clean_clean", "Clean RGB + Clean Sonar"),
    ("Q2_sev_rgb_clean_sonar", "Level-2 RGB + Clean Sonar"),
    ("Q2b_blind_rgb_clean_sonar", "Level-3 RGB (Unseen) + Clean Sonar"),
    ("Q3m_clean_rgb_med_sonar", "Clean RGB + Level-1 Sonar"),
    ("Q3s_clean_rgb_str_sonar", "Clean RGB + Level-2 Sonar"),
    ("Q4m_mod_rgb_med_sonar", "Level-1 RGB + Level-1 Sonar"),
    ("Q4s_sev_rgb_med_sonar", "Level-2 RGB + Level-1 Sonar (Unseen)"),
    ("Q4e_sev_rgb_str_sonar", "Level-2 RGB + Level-2 Sonar"),
    ("Q4b_blind_rgb_med_sonar", "Level-3 RGB (Unseen) + Level-1 Sonar"),
]
Q8_NAMES = [s[0] for s in SCENARIOS if s[0] != "Q1_clean_clean"]


def load_json_maybe_gz(path: Path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(path.read_text(encoding="utf-8"))


def eval_coco(gt_dict: dict, detections: List[dict]) -> Dict[str, float]:
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt_dict
        coco_gt.createIndex()
        if not detections:
            return {"AP": 0.0, "AP50": 0.0, "AP75": 0.0}
        coco_dt = coco_gt.loadRes(detections)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return {
        "AP": round(float(ev.stats[0]), 5),
        "AP50": round(float(ev.stats[1]), 5),
        "AP75": round(float(ev.stats[2]), 5),
    }


def evaluate_model(repo_root: Path, model_dir_name: str, label: str) -> Dict[str, float]:
    rgb_gt = json.loads((repo_root / "crgbs/annotations/crgbs_rgb_test.json").read_text(encoding="utf-8"))
    sonar_gt = json.loads((repo_root / "crgbs/annotations/crgbs_sonar_test.json").read_text(encoding="utf-8"))
    pred_dir = repo_root / "results" / model_dir_name / "predictions"

    rgb_res, sonar_res = {}, {}
    print(f"\n=== {label} ({model_dir_name}) ===")
    print(f"{'Scenario':30s} | {'RGB AP':>7s} {'AP50':>7s} {'AP75':>7s} | {'Sonar AP':>8s} {'AP50':>7s} {'AP75':>7s}")
    print("-" * 88)
    for sc, _ in SCENARIOS:
        r_dts = load_json_maybe_gz(pred_dir / f"{sc}_rgb.json.gz")
        s_dts = load_json_maybe_gz(pred_dir / f"{sc}_sonar.json.gz")
        rgb_res[sc] = eval_coco(rgb_gt, r_dts)
        sonar_res[sc] = eval_coco(sonar_gt, s_dts)
        print(
            f"{sc:30s} | {rgb_res[sc]['AP']*100:7.2f} {rgb_res[sc]['AP50']*100:7.2f} {rgb_res[sc]['AP75']*100:7.2f} | "
            f"{sonar_res[sc]['AP']*100:8.2f} {sonar_res[sc]['AP50']*100:7.2f} {sonar_res[sc]['AP75']*100:7.2f}"
        )

    def avg(d: dict, keys: List[str], m: str) -> float:
        return round(float(np.mean([d[k][m] * 100.0 for k in keys])), 2)

    t2 = {
        "Clean RGB AP": round(rgb_res["Q1_clean_clean"]["AP"] * 100.0, 2),
        "Clean Sonar AP": round(sonar_res["Q1_clean_clean"]["AP"] * 100.0, 2),
        "Deg. RGB Mean AP": avg(rgb_res, Q8_NAMES, "AP"),
        "Deg. RGB Mean AP50": avg(rgb_res, Q8_NAMES, "AP50"),
        "Deg. RGB Mean AP75": avg(rgb_res, Q8_NAMES, "AP75"),
        "Deg. RGB Lv.3 AP": avg(rgb_res, ["Q2b_blind_rgb_clean_sonar", "Q4b_blind_rgb_med_sonar"], "AP"),
        "Deg. RGB Lv.3 AP75": avg(rgb_res, ["Q2b_blind_rgb_clean_sonar", "Q4b_blind_rgb_med_sonar"], "AP75"),
        "Deg. Sonar Mean AP": avg(sonar_res, Q8_NAMES, "AP"),
        "Deg. Sonar Mean AP50": avg(sonar_res, Q8_NAMES, "AP50"),
        "Deg. Sonar Mean AP75": avg(sonar_res, Q8_NAMES, "AP75"),
        "Deg. Sonar Lv.2 AP": avg(sonar_res, ["Q3s_clean_rgb_str_sonar", "Q4e_sev_rgb_str_sonar"], "AP"),
    }
    print("\nTable II Summary (%):")
    for k, v in t2.items():
        print(f"  {k:22s}: {v:.2f}")
    return t2


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify PGFDet Table II metrics on C-RGBS from released COCO predictions.")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--models", nargs="+", default=["ours_y", "ours_r"], choices=["ours_y", "ours_r"])
    args = parser.parse_args()

    labels = {"ours_y": "Ours-Y (PGFDet, YOLO26-s)", "ours_r": "Ours-R (PGFDet, RT-DETR-l)"}
    for m in args.models:
        evaluate_model(args.repo_root, m, labels[m])


if __name__ == "__main__":
    main()
