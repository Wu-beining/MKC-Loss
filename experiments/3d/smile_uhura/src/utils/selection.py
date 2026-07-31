from __future__ import annotations

from typing import Dict, Mapping


DEFAULT_COMPOSITE_WEIGHTS = {
    "cldice": 0.40,
    "dice": 0.35,
    "iou": 0.25,
}


def get_selection_config(cfg) -> tuple[str, Dict[str, float]]:
    selection_cfg = getattr(cfg, "selection", {})
    metric_name = str(getattr(selection_cfg, "val_selection_metric", "composite")).lower()
    raw_weights = getattr(selection_cfg, "composite_weights", DEFAULT_COMPOSITE_WEIGHTS)
    weights = {
        "cldice": float(getattr(raw_weights, "cldice", raw_weights.get("cldice", DEFAULT_COMPOSITE_WEIGHTS["cldice"]))),
        "dice": float(getattr(raw_weights, "dice", raw_weights.get("dice", DEFAULT_COMPOSITE_WEIGHTS["dice"]))),
        "iou": float(getattr(raw_weights, "iou", raw_weights.get("iou", DEFAULT_COMPOSITE_WEIGHTS["iou"]))),
    }
    return metric_name, weights


def compute_composite_score(metrics: Mapping[str, float], weights: Mapping[str, float]) -> float:
    return (
        float(weights["cldice"]) * float(metrics.get("cldice_mean_no_bg", 0.0))
        + float(weights["dice"]) * float(metrics.get("dice_mean_no_bg", 0.0))
        + float(weights["iou"]) * float(metrics.get("iou_mean_no_bg", 0.0))
    )


def is_better_candidate(candidate: Mapping[str, float], incumbent: Mapping[str, float] | None, eps: float = 1e-8) -> bool:
    if incumbent is None:
        return True

    cand_score = float(candidate.get("composite_score", float("-inf")))
    best_score = float(incumbent.get("composite_score", float("-inf")))
    if cand_score > best_score + eps:
        return True
    if cand_score < best_score - eps:
        return False

    cand_dice = float(candidate.get("dice_mean_no_bg", float("-inf")))
    best_dice = float(incumbent.get("dice_mean_no_bg", float("-inf")))
    if cand_dice > best_dice + eps:
        return True
    if cand_dice < best_dice - eps:
        return False

    cand_iou = float(candidate.get("iou_mean_no_bg", float("-inf")))
    best_iou = float(incumbent.get("iou_mean_no_bg", float("-inf")))
    if cand_iou > best_iou + eps:
        return True
    if cand_iou < best_iou - eps:
        return False

    cand_hd95 = float(candidate.get("hd95_mean_no_bg", float("inf")))
    best_hd95 = float(incumbent.get("hd95_mean_no_bg", float("inf")))
    if cand_hd95 + eps < best_hd95:
        return True
    return False
