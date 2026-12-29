"""模型無關之原始高清大圖層級驗證／測試評測引擎（`core/evaluator.py`）。

======================================================================
【檔案職責】
提供全專案三個實驗統一且最精簡必要之原圖層級評測管線（嚴格鎖定同口徑，不包含
跨實驗主觀比較段落，跨實驗比較留待所有實驗跑完後統一讀取產出 JSON/CSV 設計）：

1. **原圖前處理（選用）→ 統一高清切片 → `BaseTileDetector.predict_tiles()` → 座標還原合併**：
   - 若指定 `image_preprocess_fn`（例如 `core.copperize.recolor_copper_pil`），
     一律在**整張高清原圖層級**先執行色調前處理，再交由 `core/tiling.py` 切塊推論與還原合併，
     確保與離線訓練 100% 一致。
2. **只產出最核心必要數據（與所有實驗完全統一口徑）**：
   - `predictions_sweep.json`：原圖合併後全量預測框（`score >= sweep_conf_min`，原始浮點精度），
     供後續跨實驗比較免重跑 GPU 直接讀取。
   - `eval_results.json`：原圖 COCO mAP（`AP_50_95`, `AP_50`, `AP_75`, 逐類 AP）＋
     選定門檻下之 Macro/Micro Precision / Recall / F1 ＋ 逐類指標 ＋（若有）範圍外類別統計。
   - `best_conf.json`：F1 Sweep 必須數據（`best_conf`, `macro_f1/p/r`, `micro_f1/p/r`, `tp/pred/gt`）。
   - `threshold_sweep.csv`：`conf = 0.05 ~ 0.95`（步長 `0.01`）完整兩階段配對掃描表。
   - `per_class_metrics.csv` 與 `confusion_matrix_counts.csv`。
   - 基礎圖表（強制透過 `core/plot_utils.py` 載入繁體中文字型，絕不變方框）：
     `f1_sweep_curve.png`、`confusion_matrix.png`。
3. **支援兩種門檻模式（防偷看 test）**：
   - `fixed_conf=None`（如 `val` 或 Zero-shot 基準掃描）：以 F1 Sweep 選出最高 Macro-F1 門檻作為運作點。
   - `fixed_conf=<float>`（如把 `val` 掃出的 `best_conf` 鎖定套用到未見 `test`）：以鎖定門檻計算最終
     P/R/F1 與混淆矩陣（同時仍保留 `threshold_sweep.csv` 與 `predictions_sweep.json` 備查）。

【相依關係】
- 上游依賴：`core/tiling.py`、`core/plot_utils.py`、`models/base.py`。
- 下游被誰呼叫：各主實驗 notebook 與未來新模型統一呼叫。
======================================================================
"""

from __future__ import annotations

import csv
import json
import shutil
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from core.plot_utils import configure_cjk_font
from core.tiling import (
    TileConfig,
    merge_tile_predictions,
    slice_pil_image_for_inference,
)
from models.base import BaseTileDetector, validate_tile_predictions


@dataclass
class EvalRunConfig:
    """原圖層級評測設定（完全模型無關、僅算必要核心指標）。"""

    experiment_name: str
    full_eval_dir: Path  # 可指向 full_val 或 full_test
    eval_output_dir: Path
    output_eval_dir: Path | None = None
    eval_batch_size: int = 8
    low_conf_thresh: float = 0.001
    iou_thresh: float = 0.50
    sweep_conf_min: float = 0.05
    sweep_conf_max: float = 0.95
    sweep_conf_step: float = 0.01
    fixed_conf: float | None = None  # 若指定（例如由 val 鎖定的 best_conf），最終指標與混淆矩陣採此固定門檻
    image_preprocess_fn: Callable[[Image.Image], Image.Image] | None = None  # 原圖層級前處理（如 Otsu 銅色化）
    preprocess_name: str = "raw_rgb"
    save_plots: bool = True
    require_pycocotools: bool = True
    tile_config: TileConfig = field(default_factory=TileConfig)


# ======================================================================
# 1. 既有乾淨程式碼移植區（來源：legacy/PCB_實驗組_膨脹侵蝕.ipynb 步驟 9）
# ======================================================================
def _iou_xywh(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0.0 else 0.0


def match_image_two_stage(
    gts: list[dict[str, Any]],
    preds: list[dict[str, Any]],
    iou_thresh: float = 0.50,
) -> dict[str, Any]:
    """兩階段一對一配對（同類優先不搶 TP → 剩餘跨類計入 Miscls → 剩餘計入 BG 漏檢／誤報）。"""
    preds_sorted = sorted(preds, key=lambda p: -float(p.get("score", 0.0) or 0.0))
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    tp_pairs = []

    for pi, p in enumerate(preds_sorted):
        p_cls = p["cls"]
        pb = p["bbox"]
        best_iou = 0.0
        best_gi = -1
        for gi, g in enumerate(gts):
            if gi in matched_gt or g["cls"] != p_cls:
                continue
            iou = _iou_xywh(g["bbox"], pb)
            if iou > best_iou:
                best_iou = iou
                best_gi = gi
        if best_gi >= 0 and best_iou >= iou_thresh:
            matched_gt.add(best_gi)
            matched_pred.add(pi)
            tp_pairs.append((best_gi, pi, p_cls))

    cross_cands = []
    for gi, g in enumerate(gts):
        if gi in matched_gt:
            continue
        g_cls = g["cls"]
        gb = g["bbox"]
        for pi, p in enumerate(preds_sorted):
            if pi in matched_pred:
                continue
            p_cls = p["cls"]
            if p_cls == g_cls:
                continue
            iou = _iou_xywh(gb, p["bbox"])
            if iou >= iou_thresh:
                score = float(p.get("score", 0.0) or 0.0)
                cross_cands.append((iou, score, gi, pi, g_cls, p_cls))
    cross_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)

    miscls_pairs = []
    for _, _, gi, pi, g_cls, p_cls in cross_cands:
        if gi in matched_gt or pi in matched_pred:
            continue
        matched_gt.add(gi)
        matched_pred.add(pi)
        miscls_pairs.append((gi, pi, g_cls, p_cls))

    missed_bg = [gts[gi]["cls"] for gi in range(len(gts)) if gi not in matched_gt]
    extra_bg = [preds_sorted[pi]["cls"] for pi in range(len(preds_sorted)) if pi not in matched_pred]
    return {
        "matched": len(tp_pairs),
        "tp_pairs": tp_pairs,
        "miscls_pairs": miscls_pairs,
        "missed_bg": missed_bg,
        "extra_bg": extra_bg,
        "missed": missed_bg + [g_cls for _, _, g_cls, _ in miscls_pairs],
        "extra": extra_bg + [p_cls for _, _, _, p_cls in miscls_pairs],
    }


def compute_detection_confusion_matrix(
    gt_by_name: dict[str, list[dict[str, Any]]],
    pred_by_name: dict[str, list[dict[str, Any]]],
    class_names: list[str],
    iou_thresh: float = 0.50,
) -> np.ndarray:
    """以兩階段配對建立 (N+1)x(N+1) 混淆矩陣（Row=GT, Col=Pred, index N=Background）。"""
    n_cls = len(class_names)
    bg_idx = n_cls
    cls_to_idx = {name: i for i, name in enumerate(class_names)}
    cm = np.zeros((n_cls + 1, n_cls + 1), dtype=np.int64)

    all_fnames = sorted(set(gt_by_name.keys()) | set(pred_by_name.keys()))
    for fname in all_fnames:
        gts = [g for g in gt_by_name.get(fname, []) if g["cls"] in cls_to_idx]
        preds = [p for p in pred_by_name.get(fname, []) if p["cls"] in cls_to_idx]
        m = match_image_two_stage(gts, preds, iou_thresh=iou_thresh)

        for _, _, cls_name in m["tp_pairs"]:
            ci = cls_to_idx[cls_name]
            cm[ci, ci] += 1
        for _, _, g_cls, p_cls in m["miscls_pairs"]:
            cm[cls_to_idx[g_cls], cls_to_idx[p_cls]] += 1
        for g_cls in m["missed_bg"]:
            cm[cls_to_idx[g_cls], bg_idx] += 1
        for p_cls in m["extra_bg"]:
            cm[bg_idx, cls_to_idx[p_cls]] += 1

    return cm


def summarize_confusion_matrix(cm: np.ndarray, class_names: list[str]) -> dict[str, Any]:
    """從 (N+1)x(N+1) 混淆矩陣計算逐類 Precision/Recall/F1 與 Macro/Micro 平均。"""
    n_cls = len(class_names)
    bg_idx = n_cls
    rows = []
    precs, recs, f1s = [], [], []
    for i, name in enumerate(class_names):
        tp = int(cm[i, i])
        gt_total = int(cm[i, :].sum())
        pred_total = int(cm[:, i].sum())
        fn_bg = int(cm[i, bg_idx])
        fp_bg = int(cm[bg_idx, i])
        miscls_gt = gt_total - tp - fn_bg

        prec = tp / pred_total if pred_total > 0 else 0.0
        rec = tp / gt_total if gt_total > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)
        rows.append(
            {
                "Class": name,
                "GT總數": gt_total,
                "Pred總數": pred_total,
                "TP(正確)": tp,
                "類別誤判(Miscls)": miscls_gt,
                "漏檢(FN_BG)": fn_bg,
                "背景多檢(FP_BG)": fp_bg,
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1": round(f1, 4),
            }
        )

    total_tp = int(np.trace(cm[:n_cls, :n_cls]))
    total_gt = int(cm[:n_cls, :].sum())
    total_pred = int(cm[:, :n_cls].sum())
    micro_p = total_tp / total_pred if total_pred > 0 else 0.0
    micro_r = total_tp / total_gt if total_gt > 0 else 0.0
    micro_f1 = (2.0 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0
    macro_p = float(np.mean(precs)) if precs else 0.0
    macro_r = float(np.mean(recs)) if recs else 0.0
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0

    return {
        "rows": rows,
        "total_tp": total_tp,
        "total_gt": total_gt,
        "total_pred": total_pred,
        "micro_precision": micro_p,
        "micro_recall": micro_r,
        "micro_f1": micro_f1,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
    }


def run_f1_sweep(
    gt_by_name: dict[str, list[dict[str, Any]]],
    pred_by_name_all: dict[str, list[dict[str, Any]]],
    class_names: list[str],
    iou_thresh: float = 0.50,
    conf_min: float = 0.05,
    conf_max: float = 0.95,
    conf_step: float = 0.01,
) -> tuple[float, list[dict[str, Any]], np.ndarray, dict[str, Any]]:
    """對 [conf_min, conf_max] 執行兩階段配對 F1 Sweep，選出 Macro-F1 最大之最佳門檻。"""
    n_cls = len(class_names)
    bg_idx = n_cls
    cls_to_idx = {name: i for i, name in enumerate(class_names)}
    all_fnames = sorted(set(gt_by_name.keys()) | set(pred_by_name_all.keys()))

    precomputed = []
    for fname in all_fnames:
        gts = [g for g in gt_by_name.get(fname, []) if g["cls"] in cls_to_idx]
        preds = [
            p
            for p in pred_by_name_all.get(fname, [])
            if p["cls"] in cls_to_idx and float(p.get("score", 0.0) or 0.0) >= conf_min
        ]
        preds.sort(key=lambda p: -float(p.get("score", 0.0) or 0.0))

        gt_cls = [cls_to_idx[g["cls"]] for g in gts]
        pred_cls = [cls_to_idx[p["cls"]] for p in preds]
        pred_scores = [float(p.get("score", 0.0) or 0.0) for p in preds]

        same_cls_edges = []
        for pi, p in enumerate(preds):
            p_idx = pred_cls[pi]
            pb = p["bbox"]
            edges = []
            for gi, g in enumerate(gts):
                if gt_cls[gi] != p_idx:
                    continue
                iou = _iou_xywh(g["bbox"], pb)
                if iou >= iou_thresh and iou > 0.0:
                    edges.append((gi, iou))
            edges.sort(key=lambda x: (-x[1], x[0]))
            same_cls_edges.append(edges)

        cross_pairs = []
        for gi, g in enumerate(gts):
            g_idx = gt_cls[gi]
            gb = g["bbox"]
            for pi, p in enumerate(preds):
                p_idx = pred_cls[pi]
                if g_idx == p_idx:
                    continue
                iou = _iou_xywh(gb, p["bbox"])
                if iou >= iou_thresh:
                    cross_pairs.append((iou, pred_scores[pi], gi, pi, g_idx, p_idx))
        cross_pairs.sort(key=lambda x: (x[0], x[1]), reverse=True)

        precomputed.append((gt_cls, pred_cls, pred_scores, same_cls_edges, cross_pairs))

    n_steps = int(round((conf_max - conf_min) / conf_step))
    thresholds = [round(conf_min + k * conf_step, 4) for k in range(n_steps + 1)]

    sweep_rows: list[dict[str, Any]] = []
    best_key = (-1.0, -1.0, -1.0)
    best_conf = thresholds[0]
    best_cm = np.zeros((n_cls + 1, n_cls + 1), dtype=np.int64)
    best_summary: dict[str, Any] = {}

    for th in thresholds:
        cm = np.zeros((n_cls + 1, n_cls + 1), dtype=np.int64)
        for gt_cls, pred_cls, pred_scores, same_cls_edges, cross_pairs in precomputed:
            matched_gt: set[int] = set()
            matched_pred: set[int] = set()

            for pi, sc in enumerate(pred_scores):
                if sc < th:
                    break
                for gi, _ in same_cls_edges[pi]:
                    if gi not in matched_gt:
                        matched_gt.add(gi)
                        matched_pred.add(pi)
                        ci = pred_cls[pi]
                        cm[ci, ci] += 1
                        break

            for _, sc, gi, pi, g_idx, p_idx in cross_pairs:
                if sc < th or gi in matched_gt or pi in matched_pred:
                    continue
                matched_gt.add(gi)
                matched_pred.add(pi)
                cm[g_idx, p_idx] += 1

            for gi, g_idx in enumerate(gt_cls):
                if gi not in matched_gt:
                    cm[g_idx, bg_idx] += 1
            for pi, p_idx in enumerate(pred_cls):
                if pred_scores[pi] < th:
                    break
                if pi not in matched_pred:
                    cm[bg_idx, p_idx] += 1

        summary = summarize_confusion_matrix(cm, class_names)
        sweep_rows.append(
            {
                "conf": th,
                "macro_f1": round(summary["macro_f1"], 6),
                "macro_precision": round(summary["macro_precision"], 6),
                "macro_recall": round(summary["macro_recall"], 6),
                "micro_f1": round(summary["micro_f1"], 6),
                "micro_precision": round(summary["micro_precision"], 6),
                "micro_recall": round(summary["micro_recall"], 6),
                "tp": summary["total_tp"],
                "pred": summary["total_pred"],
                "gt": summary["total_gt"],
            }
        )
        key = (summary["macro_f1"], summary["micro_f1"], summary["macro_recall"])
        if key > best_key:
            best_key = key
            best_conf = th
            best_cm = cm
            best_summary = summary

    return best_conf, sweep_rows, best_cm, best_summary


# ======================================================================
# 2. 必要報表與基礎圖表輸出輔助（強制繁體中文字型）
# ======================================================================
def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _compute_coco_map(
    val_gt_json: Path,
    coco_results: list[dict[str, Any]],
    class_names: list[str],
    require_pycocotools: bool = True,
) -> dict[str, Any]:
    """透過 `pycocotools` 計算原圖層級 COCO mAP（含逐類 AP@50:95 與 AP50）。"""
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as exc:
        if require_pycocotools:
            raise RuntimeError("缺少 pycocotools，請安裝 pycocotools>=2.0.7。") from exc
        return {"coco_eval_skipped": True, "reason": "pycocotools_not_installed"}

    coco_gt = COCO(str(val_gt_json))
    if not coco_results:
        return {
            "AP_50_95": 0.0,
            "AP_50": 0.0,
            "AP_75": 0.0,
            "per_class_AP_50_95": {c: 0.0 for c in class_names},
            "per_class_AP_50": {c: 0.0 for c in class_names},
        }

    coco_dt = coco_gt.loadRes(coco_results)
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    stat_names = [
        "AP_50_95",
        "AP_50",
        "AP_75",
        "AP_small",
        "AP_medium",
        "AP_large",
        "AR_max1",
        "AR_max10",
        "AR_max100",
        "AR_small",
        "AR_medium",
        "AR_large",
    ]
    out: dict[str, Any] = {k: round(float(v), 5) for k, v in zip(stat_names, coco_eval.stats)}

    precisions = coco_eval.eval["precision"]  # [T, R, K, A, M]
    per_cls_ap: dict[str, float] = {}
    per_cls_ap50: dict[str, float] = {}
    for ci, cname in enumerate(class_names):
        p_all = precisions[:, :, ci, 0, 2]
        valid_all = p_all[p_all > -1]
        per_cls_ap[cname] = round(float(valid_all.mean()), 4) if valid_all.size > 0 else 0.0

        p_50 = precisions[0, :, ci, 0, 2]
        valid_50 = p_50[p_50 > -1]
        per_cls_ap50[cname] = round(float(valid_50.mean()), 4) if valid_50.size > 0 else 0.0

    out["per_class_AP_50_95"] = per_cls_ap
    out["per_class_AP_50"] = per_cls_ap50
    return out


def _save_essential_plots(
    *,
    out_dir: Path,
    exp_name: str,
    eval_res: int,
    iou_thresh: float,
    active_conf: float,
    conf_source_label: str,
    sweep_rows: list[dict[str, Any]],
    cm: np.ndarray,
    active_summary: dict[str, Any],
    class_names: list[str],
) -> list[Path]:
    """只輸出最必要之 2 張基礎圖（F1 Sweep 曲線＋混淆矩陣），確保繁體中文正確顯示。"""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] 未安裝 matplotlib，略過輸出 PNG 圖表。")
        return []

    configure_cjk_font()
    saved: list[Path] = []
    confs = [r["conf"] for r in sweep_rows]

    # 1. F1 Sweep 曲線
    fig_sw, ax_sw = plt.subplots(figsize=(9.5, 5.0))
    ax_sw.plot(confs, [r["macro_f1"] for r in sweep_rows], linewidth=2.2, color="#D84315", label="Macro-F1")
    ax_sw.plot(confs, [r["macro_precision"] for r in sweep_rows], linewidth=1.7, color="#1565C0", label="Macro-Precision")
    ax_sw.plot(confs, [r["macro_recall"] for r in sweep_rows], linewidth=1.7, color="#2E7D32", label="Macro-Recall")
    ax_sw.plot(confs, [r["micro_f1"] for r in sweep_rows], linewidth=1.5, linestyle=":", color="#6A1B9A", label="Micro-F1")
    ax_sw.axvline(
        active_conf,
        color="#333333",
        linestyle="--",
        linewidth=1.4,
        label=f"{conf_source_label} conf={active_conf:.2f} (Macro-F1={active_summary['macro_f1']:.4f})",
    )
    ax_sw.set_title(
        f"[{exp_name}] 原圖 F1 Sweep 曲線（切片解析度 {eval_res}×{eval_res}, IoU≥{iou_thresh:.2f}）",
        fontsize=12,
        fontweight="bold",
    )
    ax_sw.set_xlabel("信心度門檻 (Confidence Threshold)", fontsize=10.5)
    ax_sw.set_ylabel("分數 (Score)", fontsize=10.5)
    ax_sw.set_xlim(min(confs), max(confs))
    ax_sw.set_ylim(0.0, 1.0)
    ax_sw.grid(True, alpha=0.3)
    ax_sw.legend(loc="lower left", fontsize=9.5)
    fig_sw.tight_layout()
    sw_png = out_dir / "f1_sweep_curve.png"
    fig_sw.savefig(str(sw_png), dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig_sw)
    saved.append(sw_png)

    # 2. (N+1)x(N+1) 混淆矩陣
    n_cls = len(class_names)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(np.float64), row_sums, out=np.zeros_like(cm, dtype=np.float64), where=row_sums > 0)
    y_labels = list(class_names) + ["BG(背景/多檢)"]
    x_labels = list(class_names) + ["BG(背景/漏檢)"]

    fig_cm, axes = plt.subplots(1, 2, figsize=(16.0, 6.8))
    for ax, mat, title, fmt, vmax in [
        (axes[0], cm, "混淆矩陣（數量 Counts）", "d", cm.max() if cm.max() > 0 else 1),
        (axes[1], cm_norm, "正規化混淆矩陣（依列比例）", ".2f", 1.0),
    ]:
        im = ax.imshow(mat, interpolation="nearest", cmap="Blues", vmin=0, vmax=vmax)
        fig_cm.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("模型預測類別 (Predicted)", fontsize=10.5)
        ax.set_ylabel("人工標註真實類別 (Ground Truth)", fontsize=10.5)
        ax.set_xticks(range(len(x_labels)))
        ax.set_yticks(range(len(y_labels)))
        ax.set_xticklabels(x_labels, rotation=35, ha="right", fontsize=9.5)
        ax.set_yticklabels(y_labels, fontsize=9.5)
        th = vmax * 0.55
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                if cm[r, c] == 0:
                    continue
                val = mat[r, c]
                txt = f"{int(val)}" if fmt == "d" else f"{val:.2f}"
                ax.text(c, r, txt, ha="center", va="center", color="white" if val > th else "#1A1A1A", fontweight="bold")
        ax.axhline(n_cls - 0.5, color="#666666", linewidth=1.2, linestyle="--")
        ax.axvline(n_cls - 0.5, color="#666666", linewidth=1.2, linestyle="--")

    fig_cm.suptitle(
        f"[{exp_name}] 原圖混淆矩陣（{conf_source_label} conf≥{active_conf:.2f}, IoU≥{iou_thresh:.2f}）",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig_cm.tight_layout(rect=[0, 0, 1, 0.94])
    cm_png = out_dir / "confusion_matrix.png"
    fig_cm.savefig(str(cm_png), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig_cm)
    saved.append(cm_png)

    return saved


# ======================================================================
# 3. 主評測入口（對任何 BaseTileDetector 皆可零修改呼叫）
# ======================================================================
def run_full_image_evaluation(
    detector: BaseTileDetector,
    cfg: EvalRunConfig,
) -> dict[str, Any]:
    """對原始高清驗證／測試集執行「（選用整圖前處理）→ 切片批次推論 → 座標還原合併 → 核心指標 → 跨平台輸出備份」。"""
    if not isinstance(detector, BaseTileDetector):
        raise TypeError("detector 必須繼承 models.base.BaseTileDetector！")

    val_gt_json = cfg.full_eval_dir / "_annotations.coco.json"
    val_img_dir = cfg.full_eval_dir / "images"
    if not val_gt_json.is_file() or not val_img_dir.is_dir():
        raise FileNotFoundError(f"找不到原始高清評測資料夾：{val_gt_json} 或 {val_img_dir}")

    cfg.eval_output_dir.mkdir(parents=True, exist_ok=True)
    gt_coco = json.loads(val_gt_json.read_text(encoding="utf-8"))
    gt_categories = [str(c["name"]) for c in sorted(gt_coco["categories"], key=lambda x: int(x["id"]))]
    class_names = list(detector.class_names)
    if class_names != gt_categories:
        raise RuntimeError(
            f"[FAIL-FAST] 模型類別順序 ({class_names}) 與資料集 GT 類別 ({gt_categories}) 不一致！"
        )

    # 若模型有統計範圍外類別（例如 9 類模型），開始前先歸零
    if hasattr(detector, "reset_stats") and callable(getattr(detector, "reset_stats")):
        detector.reset_stats()

    n_cls = len(class_names)
    t_start = time.perf_counter()

    coco_results: list[dict[str, Any]] = []
    sweep_annotations: list[dict[str, Any]] = []
    pred_by_name_all: dict[str, list[dict[str, Any]]] = defaultdict(list)
    sweep_ann_id = 1
    total_tiles_inferred = 0

    images_meta = gt_coco["images"]
    print(
        f"=== [{cfg.experiment_name}] 原圖層級評測啟動 | model={detector.model_name} | "
        f"preprocess={cfg.preprocess_name} | {len(images_meta)} 張原圖 | "
        f"tile={cfg.tile_config.tile_size} (overlap={cfg.tile_config.overlap}, merge={cfg.tile_config.merge_strategy}) ==="
    )

    for idx, img_info in enumerate(images_meta, start=1):
        img_id = int(img_info["id"])
        fname = Path(img_info["file_name"]).name
        img_path = val_img_dir / fname
        if not img_path.is_file():
            raise FileNotFoundError(f"找不到原圖：{img_path}")

        with Image.open(img_path) as raw_im:
            rgb_im = raw_im.convert("RGB")
        iw, ih = rgb_im.size

        # 1. 選用原圖層級色調前處理（例如 Otsu 銅色化：一律先對整張原圖做完再切片，杜絕門檻飄移）
        active_im = cfg.image_preprocess_fn(rgb_im) if cfg.image_preprocess_fn is not None else rgb_im

        # 2. 前處理：統一高清大圖切片
        tiles, windows = slice_pil_image_for_inference(active_im, cfg.tile_config)
        total_tiles_inferred += len(tiles)

        # 3. 推論：透過模型無關介面執行批次切片推論（保留低門檻與原始浮點精度）
        per_tile_preds = detector.predict_tiles(
            tiles,
            conf=float(cfg.low_conf_thresh),
            batch_size=int(cfg.eval_batch_size),
        )
        validate_tile_predictions(per_tile_preds, len(tiles), n_cls)

        # 4. 後處理：還原回原始大圖像素座標並執行跨區塊去重合併
        merged_preds = merge_tile_predictions(per_tile_preds, windows, iw, ih, cfg.tile_config)

        for det in merged_preds:
            x, y, w, h = (float(v) for v in det["bbox_xywh"])
            sc = float(det["score"])
            cid0 = int(det["class_id"])
            coco_results.append(
                {
                    "image_id": img_id,
                    "category_id": cid0 + 1,
                    "bbox": [x, y, w, h],
                    "score": sc,
                }
            )
            if sc >= cfg.sweep_conf_min:
                sweep_annotations.append(
                    {
                        "id": sweep_ann_id,
                        "image_id": img_id,
                        "category_id": cid0 + 1,
                        "bbox": [x, y, w, h],
                        "area": w * h,
                        "score": sc,
                        "iscrowd": 0,
                    }
                )
                sweep_ann_id += 1
                pred_by_name_all[fname].append(
                    {
                        "cls": class_names[cid0],
                        "bbox": [x, y, w, h],
                        "score": sc,
                    }
                )

        if idx % 20 == 0 or idx == len(images_meta):
            print(f"  進度：{idx}/{len(images_meta)} 張原圖（累計推論 {total_tiles_inferred} 塊切片）")

    elapsed_sec = round(time.perf_counter() - t_start, 2)

    # 儲存全量原圖預測結果（供日後設計跨實驗比較時直接讀取，完全免重跑 GPU）
    pred_sweep_path = cfg.eval_output_dir / "predictions_sweep.json"
    pred_sweep_payload = {
        "experiment_name": cfg.experiment_name,
        "preprocess_name": cfg.preprocess_name,
        "model_info": detector.get_model_info(),
        "tile_config": cfg.tile_config.to_dict(),
        "min_score": float(cfg.sweep_conf_min),
        "images": [
            {
                "id": int(im["id"]),
                "file_name": Path(im["file_name"]).name,
                "width": int(im["width"]),
                "height": int(im["height"]),
            }
            for im in images_meta
        ],
        "annotations": sweep_annotations,
        "categories": gt_coco["categories"],
    }
    pred_sweep_path.write_text(json.dumps(pred_sweep_payload), encoding="utf-8")

    # 計算原圖 COCO mAP
    coco_metrics = _compute_coco_map(
        val_gt_json, coco_results, class_names, require_pycocotools=cfg.require_pycocotools
    )

    # 整理原圖 GT 並執行兩階段配對 F1 Sweep
    gt_cat = {int(c["id"]): str(c["name"]) for c in gt_coco["categories"]}
    gt_id_to_name = {int(im["id"]): Path(im["file_name"]).name for im in images_meta}
    gt_by_name: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ann in gt_coco["annotations"]:
        gt_by_name[gt_id_to_name[int(ann["image_id"])]].append(
            {
                "cls": gt_cat[int(ann["category_id"])],
                "bbox": [float(v) for v in ann["bbox"]],
                "score": None,
            }
        )
    for fn in gt_id_to_name.values():
        gt_by_name.setdefault(fn, [])
        pred_by_name_all.setdefault(fn, [])

    sweep_best_conf, sweep_rows, sweep_best_cm, sweep_best_summary = run_f1_sweep(
        gt_by_name,
        pred_by_name_all,
        class_names=class_names,
        iou_thresh=cfg.iou_thresh,
        conf_min=cfg.sweep_conf_min,
        conf_max=cfg.sweep_conf_max,
        conf_step=cfg.sweep_conf_step,
    )

    # 若指定 fixed_conf（例如由 val 鎖定套用到 test），以該鎖定門檻計算最終混淆矩陣與 P/R/F1
    if cfg.fixed_conf is not None:
        active_conf = float(cfg.fixed_conf)
        conf_source_label = "固定門檻(val鎖定)"
        pred_by_name_active = {
            fn: [p for p in ps if p["score"] >= active_conf] for fn, ps in pred_by_name_all.items()
        }
        active_cm = compute_detection_confusion_matrix(
            gt_by_name, pred_by_name_active, class_names=class_names, iou_thresh=cfg.iou_thresh
        )
        active_summary = summarize_confusion_matrix(active_cm, class_names=class_names)
    else:
        active_conf = float(sweep_best_conf)
        conf_source_label = "F1 Sweep最佳"
        active_cm = sweep_best_cm
        active_summary = sweep_best_summary

    # 匯出 best_conf.json（對齊 BUNDLE_SPEC.md，記錄運作門檻與核心指標）
    best_conf_path = cfg.eval_output_dir / "best_conf.json"
    best_conf_payload = {
        "experiment_name": cfg.experiment_name,
        "model_name": detector.model_name,
        "preprocess_name": cfg.preprocess_name,
        "best_conf": float(active_conf),
        "conf_source": "fixed_from_val" if cfg.fixed_conf is not None else "max_macro_f1_sweep",
        "sweep_best_conf_on_this_split": float(sweep_best_conf),
        "matching": "two_stage_eval500",
        "eval_scope": "full_image_after_tiling_merge",
        "eval_resolution": int(detector.eval_resolution),
        "iou_thresh": float(cfg.iou_thresh),
        "sweep_range": [float(cfg.sweep_conf_min), float(cfg.sweep_conf_max), float(cfg.sweep_conf_step)],
        "tile_config": cfg.tile_config.to_dict(),
        "macro_f1": round(active_summary["macro_f1"], 6),
        "macro_precision": round(active_summary["macro_precision"], 6),
        "macro_recall": round(active_summary["macro_recall"], 6),
        "micro_f1": round(active_summary["micro_f1"], 6),
        "micro_precision": round(active_summary["micro_precision"], 6),
        "micro_recall": round(active_summary["micro_recall"], 6),
        "total_tp": int(active_summary["total_tp"]),
        "total_pred": int(active_summary["total_pred"]),
        "total_gt": int(active_summary["total_gt"]),
    }
    best_conf_path.write_text(json.dumps(best_conf_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # 匯出最必要 CSV 報表
    sweep_csv_path = cfg.eval_output_dir / "threshold_sweep.csv"
    _write_csv(
        sweep_csv_path,
        [
            "conf", "macro_f1", "macro_precision", "macro_recall",
            "micro_f1", "micro_precision", "micro_recall", "tp", "pred", "gt",
        ],
        sweep_rows,
    )
    per_class_csv_path = cfg.eval_output_dir / "per_class_metrics.csv"
    _write_csv(
        per_class_csv_path,
        [
            "Class", "GT總數", "Pred總數", "TP(正確)", "類別誤判(Miscls)",
            "漏檢(FN_BG)", "背景多檢(FP_BG)", "Precision", "Recall", "F1",
        ],
        active_summary["rows"],
    )
    cm_csv_path = cfg.eval_output_dir / "confusion_matrix_counts.csv"
    y_labels = list(class_names) + ["BG(背景/多檢)"]
    x_labels = list(class_names) + ["BG(背景/漏檢)"]
    with cm_csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["GT\\Pred"] + x_labels)
        for r_idx, row_lbl in enumerate(y_labels):
            writer.writerow([row_lbl] + [int(v) for v in active_cm[r_idx]])

    extra_stats = (
        detector.get_extra_eval_stats()
        if hasattr(detector, "get_extra_eval_stats") and callable(getattr(detector, "get_extra_eval_stats"))
        else {}
    )

    eval_results_path = cfg.eval_output_dir / "eval_results.json"
    eval_results = {
        "experiment_name": cfg.experiment_name,
        "preprocess_name": cfg.preprocess_name,
        "model_info": detector.get_model_info(),
        "tile_config": cfg.tile_config.to_dict(),
        "num_full_images": len(images_meta),
        "total_tiles_inferred": total_tiles_inferred,
        "elapsed_sec": elapsed_sec,
        "coco_metrics": coco_metrics,
        "active_conf_summary": best_conf_payload,
        "per_class_metrics": active_summary["rows"],
        "extra_model_stats": extra_stats,
    }
    eval_results_path.write_text(json.dumps(eval_results, indent=2, ensure_ascii=False), encoding="utf-8")

    saved_artifacts = [
        pred_sweep_path,
        best_conf_path,
        sweep_csv_path,
        per_class_csv_path,
        cm_csv_path,
        eval_results_path,
    ]
    if cfg.save_plots:
        plot_paths = _save_essential_plots(
            out_dir=cfg.eval_output_dir,
            exp_name=cfg.experiment_name,
            eval_res=detector.eval_resolution,
            iou_thresh=cfg.iou_thresh,
            active_conf=active_conf,
            conf_source_label=conf_source_label,
            sweep_rows=sweep_rows,
            cm=active_cm,
            active_summary=active_summary,
            class_names=class_names,
        )
        saved_artifacts.extend(plot_paths)

    if cfg.output_eval_dir is not None:
        cfg.output_eval_dir.mkdir(parents=True, exist_ok=True)
        for fp in saved_artifacts:
            if fp.is_file():
                shutil.copy2(fp, cfg.output_eval_dir / fp.name)
        print(f"[BACKUP] 已將 {len(saved_artifacts)} 個核心評測檔備份至：{cfg.output_eval_dir}")

    print(
        f"[OK] 原圖評測完成（{elapsed_sec:.1f}s）| {conf_source_label} conf={active_conf:.2f} | "
        f"Macro-F1={active_summary['macro_f1']:.4f} (P={active_summary['macro_precision']:.4f}, "
        f"R={active_summary['macro_recall']:.4f}) | AP50={coco_metrics.get('AP_50', 'N/A')} | "
        f"AP50:95={coco_metrics.get('AP_50_95', 'N/A')}"
    )
    return eval_results


def _run_offline_smoke_test() -> None:
    """純本機免 PyTorch 管線閉環自檢（同時測試原圖與 Otsu 銅色化回呼＋固定門檻模式）。"""
    import tempfile
    from core.copperize import recolor_copper_pil
    from core.tiling import compute_tile_grid, project_gt_boxes_to_tile

    test_classes = ["SH", "SP", "SC", "OP", "MB"]

    class _MockDetector(BaseTileDetector):
        def __init__(self, lookup: dict[tuple[int, int], list[dict[str, Any]]]) -> None:
            self._lookup = lookup

        @property
        def model_name(self) -> str:
            return "mock_detector"

        @property
        def class_names(self) -> list[str]:
            return list(test_classes)

        @property
        def eval_resolution(self) -> int:
            return 640

        def predict_tiles(self, tile_images, conf: float = 0.001, batch_size: int = 8):
            _ = batch_size
            return [
                [dict(b) for b in self._lookup.get((i, len(tile_images)), []) if b["score"] >= conf]
                for i in range(len(tile_images))
            ]

    with tempfile.TemporaryDirectory(prefix="pcb_eval5_selftest_") as tmp:
        tp = Path(tmp)
        fe = tp / "full_test"
        (fe / "images").mkdir(parents=True)
        Image.new("RGB", (1000, 800), (20, 110, 45)).save(fe / "images" / "mock_01.jpg")
        gt_boxes = [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [100.0, 120.0, 64.0, 64.0], "area": 4096.0, "iscrowd": 0},
            {"id": 2, "image_id": 1, "category_id": 4, "bbox": [520.0, 300.0, 60.0, 60.0], "area": 3600.0, "iscrowd": 0},
        ]
        coco = {
            "images": [{"id": 1, "file_name": "images/mock_01.jpg", "width": 1000, "height": 800}],
            "annotations": gt_boxes,
            "categories": [{"id": i + 1, "name": c} for i, c in enumerate(test_classes)],
        }
        (fe / "_annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")

        tcfg = TileConfig(tile_size=640, overlap=0.25, merge_strategy="ios_nms")
        wins = compute_tile_grid(1000, 800, tcfg.tile_size, tcfg.overlap)
        gt_xyxy = [
            {"class_id": a["category_id"] - 1, "bbox_xyxy": [a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]}
            for a in gt_boxes
        ]
        lookup = {}
        for wi, w in enumerate(wins):
            proj = project_gt_boxes_to_tile(gt_xyxy, w)
            lookup[(wi, len(wins))] = [
                {"class_id": p["class_id"], "score": 0.88, "bbox_xyxy": p["bbox_xyxy"]} for p in proj
            ]

        res = run_full_image_evaluation(
            detector=_MockDetector(lookup),
            cfg=EvalRunConfig(
                experiment_name="selftest_copper_fixed",
                full_eval_dir=fe,
                eval_output_dir=tp / "out",
                output_eval_dir=tp / "backup_out",
                fixed_conf=0.50,
                image_preprocess_fn=recolor_copper_pil,
                preprocess_name="otsu_copper",
                save_plots=False,
                require_pycocotools=False,
                tile_config=tcfg,
            ),
        )
        assert res["active_conf_summary"]["best_conf"] == 0.50
        assert res["active_conf_summary"]["micro_f1"] == 1.0
        assert (tp / "backup_out" / "eval_results.json").is_file()
    print("[OK] core/evaluator.py generic copper preprocessing and fixed-threshold self-check passed!")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    _run_offline_smoke_test()
