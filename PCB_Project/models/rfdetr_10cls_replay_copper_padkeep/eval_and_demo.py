"""統一 10 類雙考場定量評測 ＋ 外部 4 類觸發觀察 ＋ 高解析度 Demo 展示產出（`eval_and_demo.py`）。

======================================================================
【檔案職責（零修改 `core/evaluator.py`，完全複用模型無關核心引擎）】
1. **考場 A：PKU 高清大圖 6 類考場（`run_exam_a_pku_6cls`）**：
   - 使用 `RFDETR10ClsEvalView.for_exam_a_pku_6cls(detector)` 零額外顯存投影至 PKU 6 類
     `["MH", "MB", "OC", "SH", "SP", "SC"]`，直接呼叫原版 `core/evaluator.py`：
     * `pku_full_val`（120 張，母板 `08, 11`）→ 整張原圖 Otsu 銅色化（保留焊盤色） → 切片推論合併 → F1 Sweep 鎖定 `best_conf_pku`。
     * `pku_full_test`（120 張，母板 `07, 12`）→ 套用 `fixed_conf=best_conf_pku` 輸出 6 類 COCO mAP、Macro/Micro P/R/F1 與混淆矩陣。
2. **考場 B：DsPCBSD+ 9 類防遺忘考場（`run_exam_b_dspcbsd_9cls`）**：
   - 使用 `RFDETR10ClsEvalView.for_exam_b_dspcbsd_9cls(detector)` 投影至原 9 類 `SH..BMFO`，
     以 `TileConfig(enabled=False)`（不切片）與 `image_preprocess_fn=None`（不銅色化）直接呼叫原版 `core/evaluator.py`
     評估全部 2,051 張 `dspcbsd_full_val`，並獨立彙整 `HB, CS, CFO, BMFO` 四個獨有類防遺忘報表。
3. **完整 10 類 Demo 展示與外部 4 類去重觸發觀察（`run_10cls_demo_and_external4_analysis`）**：
   - 使用原生 10 類 `RFDETR10ClsMorphDetector` 對 `pku_full_test`（120 張）執行整張原圖 Otsu 銅色化（保留焊盤色） →
     切片推論 → IoS-NMS 跨區塊合併去重，產出：
     * `demo_outputs/pku_test_10cls_predictions_copper_padkeep.json`（合併去重後之完整 10 類原圖預測）
     * `demo_outputs/external_4cls_triggers.json`（`HB/CS/CFO/BMFO` 於 PKU 120 張測試圖之多門檻觸發次數、覆蓋圖數、信心度分位數與逐圖清單，絕不混入 6 類誤報扣分）
     * `demo_outputs/gallery/*.png`（涵蓋全部 PKU 6 類之高解析度 10 類標註展示圖，含 10 類獨立配色與繁體中文圖例）
     * `demo_outputs/external_4cls_cases/*.png`（PKU 上觸發外部 4 類之案例高解析度標註圖，供人工檢閱與簡報呈現）
======================================================================
"""

from __future__ import annotations

import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from core.constants import DEFECT_CATALOG, DEFECT_COLOR_MAP
from core.copperize_padkeep import recolor_copper_padkeep_pil
from core.evaluator import EvalRunConfig, run_full_image_evaluation
from core.plot_utils import load_pil_font
from core.tiling import (
    TileConfig,
    merge_tile_predictions,
    slice_pil_image_for_inference,
)
from models.base import BaseTileDetector, validate_tile_predictions
from models.rfdetr_10cls_replay_copper.constants import (
    DSPCBSD_UNIQUE_4_CLASS_CODES,
    UNIFIED_10_CLASS_CODES,
    UNIFIED_10_NUM_CLASSES,
)
from models.rfdetr_10cls_replay_copper.model import RFDETR10ClsEvalView


def _quantiles(vals: list[float]) -> dict[str, float | None]:
    if not vals:
        return {"min": None, "p25": None, "median": None, "p75": None, "p90": None, "max": None}
    s = sorted(vals)

    def _q(q: float) -> float:
        idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
        return round(float(s[idx]), 4)

    return {
        "min": _q(0.0),
        "p25": _q(0.25),
        "median": _q(0.50),
        "p75": _q(0.75),
        "p90": _q(0.90),
        "max": _q(1.0),
    }


def render_10cls_demo_image(
    pil_image: Image.Image,
    detections: list[dict[str, Any]],
    *,
    title_text: str,
    conf_thresh: float,
    highlight_codes: set[str] | None = None,
    max_long_side: int = 2200,
) -> Image.Image:
    """在原始高清大圖上繪製 10 類獨立配色偵測框、信心度標籤與頂部繁體中文 10 類圖例。"""
    src = pil_image.convert("RGB")
    orig_w, orig_h = src.size
    scale = 1.0
    if max(orig_w, orig_h) > max_long_side:
        scale = float(max_long_side) / float(max(orig_w, orig_h))
        vis_w = max(1, int(round(orig_w * scale)))
        vis_h = max(1, int(round(orig_h * scale)))
        canvas_img = src.resize((vis_w, vis_h), Image.LANCZOS)
    else:
        vis_w, vis_h = orig_w, orig_h
        canvas_img = src.copy()

    # 頂部標題＋10 類繁體中文圖例列（兩排各 5 類）
    banner_h = 116
    out = Image.new("RGB", (vis_w, vis_h + banner_h), (24, 26, 30))
    out.paste(canvas_img, (0, banner_h))
    draw = ImageDraw.Draw(out)

    font_title = load_pil_font(22)
    font_legend = load_pil_font(16)
    font_box = load_pil_font(max(16, int(round(vis_w / 95))))

    draw.text((16, 10), title_text, fill=(245, 245, 245), font=font_title)

    # 10 類繁體中文色塊圖例
    col_w = max(180, (vis_w - 32) // 5)
    for idx, code in enumerate(UNIFIED_10_CLASS_CODES):
        row = idx // 5
        col = idx % 5
        x0 = 16 + col * col_w
        y0 = 46 + row * 32
        rgb = DEFECT_COLOR_MAP[code]
        zh = str(DEFECT_CATALOG[code]["zh"])
        draw.rectangle([x0, y0 + 3, x0 + 18, y0 + 21], fill=rgb, outline=(255, 255, 255), width=1)
        tag = f"{idx}:{code} {zh}"
        if highlight_codes and code in highlight_codes:
            tag += " ★"
        draw.text((x0 + 24, y0), tag, fill=(235, 235, 235), font=font_legend)

    # 繪製所有達門檻之偵測框（先畫普通類，再畫高亮類確保外部 4 類不被遮蓋）
    filtered = [d for d in detections if float(d["score"]) >= conf_thresh]
    hl = highlight_codes or set()
    ordered = sorted(filtered, key=lambda d: (str(d["class_name"]) in hl, float(d["score"])))

    for det in ordered:
        code = str(det["class_name"])
        score = float(det["score"])
        x1, y1, x2, y2 = (float(v) * scale for v in det["bbox_xyxy"])
        y1_s = y1 + banner_h
        y2_s = y2 + banner_h
        rgb = DEFECT_COLOR_MAP.get(code, (255, 255, 0))
        is_hl = code in hl
        line_w = 5 if is_hl else 3

        draw.rectangle([x1, y1_s, x2, y2_s], outline=rgb, width=line_w)
        zh = str(DEFECT_CATALOG.get(code, {}).get("zh", code))
        lbl = f"{code}({zh}) {score:.2f}" + (" [外部4類]" if is_hl else "")
        tb = draw.textbbox((0, 0), lbl, font=font_box)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty1 = max(banner_h, y1_s - th - 6)
        tx2 = min(vis_w - 1, x1 + tw + 10)
        draw.rectangle([x1, ty1, tx2, ty1 + th + 6], fill=rgb)
        # 依色塊亮度選用黑字或白字以確保高對比可讀性
        lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
        txt_col = (15, 15, 15) if lum > 155 else (255, 255, 255)
        draw.text((x1 + 5, ty1 + 2), lbl, fill=txt_col, font=font_box)

    return out


def run_exam_a_pku_6cls(
    detector: BaseTileDetector,
    *,
    experiment_name: str,
    pku_full_val_dir: Path,
    pku_full_test_dir: Path,
    work_eval_root: Path,
    output_save_dir: Path | None,
    tile_config: TileConfig,
    eval_batch_size: int = 8,
    save_plots: bool = True,
    require_pycocotools: bool = True,
) -> dict[str, Any]:
    """考場 A：PKU 高清大圖 6 類評測（`val` 鎖門檻 → `test` 鎖定門檻最終評測，整張原圖 Otsu 銅色化（保留焊盤色））。"""
    pku_view = RFDETR10ClsEvalView.for_exam_a_pku_6cls(detector)

    val_res = run_full_image_evaluation(
        detector=pku_view,
        cfg=EvalRunConfig(
            experiment_name=f"{experiment_name}_pku_val",
            full_eval_dir=pku_full_val_dir,
            eval_output_dir=work_eval_root / "eval_pku_val",
            output_eval_dir=(output_save_dir / "eval_pku_val") if output_save_dir is not None else None,
            eval_batch_size=eval_batch_size,
            fixed_conf=None,
            image_preprocess_fn=recolor_copper_padkeep_pil,
            preprocess_name="otsu_copper_padkeep",
            save_plots=save_plots,
            require_pycocotools=require_pycocotools,
            tile_config=tile_config,
        ),
    )
    locked_conf = float(val_res["active_conf_summary"]["best_conf"])
    print(f"\n[OK][考場 A] 由 pku_full_val（120 張未見母板 08/11）鎖定最佳門檻 best_conf_pku = {locked_conf:.2f}")

    test_res = run_full_image_evaluation(
        detector=pku_view,
        cfg=EvalRunConfig(
            experiment_name=f"{experiment_name}_pku_test",
            full_eval_dir=pku_full_test_dir,
            eval_output_dir=work_eval_root / "eval_pku_test",
            output_eval_dir=(output_save_dir / "eval_pku_test") if output_save_dir is not None else None,
            eval_batch_size=eval_batch_size,
            fixed_conf=locked_conf,
            image_preprocess_fn=recolor_copper_padkeep_pil,
            preprocess_name="otsu_copper_padkeep",
            save_plots=save_plots,
            require_pycocotools=require_pycocotools,
            tile_config=tile_config,
        ),
    )
    return {"locked_conf_pku": locked_conf, "val_eval": val_res, "test_eval": test_res}


def run_exam_b_dspcbsd_9cls(
    detector: BaseTileDetector,
    *,
    experiment_name: str,
    dspcbsd_full_val_dir: Path,
    work_eval_root: Path,
    output_save_dir: Path | None,
    eval_batch_size: int = 8,
    save_plots: bool = True,
    require_pycocotools: bool = True,
) -> dict[str, Any]:
    """考場 B：DsPCBSD+ 完整 `val`（2,051 張，不切片、不銅色化）9 類防遺忘評測。"""
    ds_view = RFDETR10ClsEvalView.for_exam_b_dspcbsd_9cls(detector)
    no_tile_cfg = TileConfig(enabled=False)

    ds_eval = run_full_image_evaluation(
        detector=ds_view,
        cfg=EvalRunConfig(
            experiment_name=f"{experiment_name}_dspcbsd_val",
            full_eval_dir=dspcbsd_full_val_dir,
            eval_output_dir=work_eval_root / "eval_dspcbsd_val",
            output_eval_dir=(output_save_dir / "eval_dspcbsd_val") if output_save_dir is not None else None,
            eval_batch_size=eval_batch_size,
            fixed_conf=None,
            image_preprocess_fn=None,
            preprocess_name="raw_rgb_no_tile",
            save_plots=save_plots,
            require_pycocotools=require_pycocotools,
            tile_config=no_tile_cfg,
        ),
    )

    # 獨立彙整 DsPCBSD+ 獨有 4 類（HB, CS, CFO, BMFO）防遺忘關鍵報表
    per_cls_rows = {row["Class"]: row for row in ds_eval.get("per_class_metrics", [])}
    ap50_map = ds_eval.get("coco_metrics", {}).get("per_class_AP_50", {})
    ap5095_map = ds_eval.get("coco_metrics", {}).get("per_class_AP_50_95", {})

    unique4_summary = {}
    for code in DSPCBSD_UNIQUE_4_CLASS_CODES:
        row = per_cls_rows.get(code, {})
        unique4_summary[code] = {
            "AP_50": ap50_map.get(code),
            "AP_50_95": ap5095_map.get(code),
            "Precision": row.get("Precision"),
            "Recall": row.get("Recall"),
            "F1": row.get("F1"),
            "GT": row.get("GT總數"),
            "TP": row.get("TP(正確)"),
            "FN_BG": row.get("漏檢(FN_BG)"),
            "FP_BG": row.get("背景多檢(FP_BG)"),
        }

    anti_forgetting_payload = {
        "experiment_name": experiment_name,
        "exam": "Exam B: DsPCBSD+ 9-Class Anti-Forgetting Validation (2051 images, raw RGB, no tiling)",
        "overall_9cls_AP_50": ds_eval.get("coco_metrics", {}).get("AP_50"),
        "overall_9cls_AP_50_95": ds_eval.get("coco_metrics", {}).get("AP_50_95"),
        "best_conf_dspcbsd": ds_eval.get("active_conf_summary", {}).get("best_conf"),
        "macro_f1_9cls": ds_eval.get("active_conf_summary", {}).get("macro_f1"),
        "micro_f1_9cls": ds_eval.get("active_conf_summary", {}).get("micro_f1"),
        "unique_4cls_metrics": unique4_summary,
    }
    summary_path = work_eval_root / "eval_dspcbsd_val" / "dspcbsd_anti_forgetting_summary.json"
    summary_path.write_text(json.dumps(anti_forgetting_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if output_save_dir is not None:
        dst = output_save_dir / "eval_dspcbsd_val" / summary_path.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(summary_path, dst)

    print("\n=== [考場 B] DsPCBSD+ 獨有 4 類防遺忘指標摘要 ===")
    for code, m in unique4_summary.items():
        print(
            f"  {code:<5}: AP50={m['AP_50']} | AP50:95={m['AP_50_95']} | "
            f"P={m['Precision']} | R={m['Recall']} | F1={m['F1']} (TP={m['TP']}/{m['GT']})"
        )
    return {"dspcbsd_eval": ds_eval, "anti_forgetting_summary": anti_forgetting_payload}


def run_10cls_demo_and_external4_analysis(
    detector: BaseTileDetector,
    *,
    experiment_name: str,
    pku_full_test_dir: Path,
    demo_output_dir: Path,
    output_demo_dir: Path | None,
    tile_config: TileConfig,
    conf_thresh: float,
    eval_batch_size: int = 8,
    min_save_score: float = 0.05,
    max_gallery_images: int = 12,
    max_ext4_cases: int = 12,
) -> dict[str, Any]:
    """對 PKU 測試大圖（120 張）跑完整 10 類原圖推論合併 → 外部 4 類觸發統計 → 渲染高解析度 Demo 展示圖。"""
    if list(detector.class_names) != list(UNIFIED_10_CLASS_CODES):
        raise RuntimeError(
            f"[FAIL-FAST] Demo 展示需使用原生 10 類偵測器！實得 class_names={detector.class_names}"
        )

    gt_json = pku_full_test_dir / "_annotations.coco.json"
    img_dir = pku_full_test_dir / "images"
    if not gt_json.is_file() or not img_dir.is_dir():
        raise FileNotFoundError(f"[FAIL-FAST] 找不到 PKU 測試集：{gt_json} / {img_dir}")

    gt_coco = json.loads(gt_json.read_text(encoding="utf-8"))
    images_meta = gt_coco["images"]
    demo_output_dir.mkdir(parents=True, exist_ok=True)
    gallery_dir = demo_output_dir / "gallery"
    ext4_dir = demo_output_dir / "external_4cls_cases"
    gallery_dir.mkdir(parents=True, exist_ok=True)
    ext4_dir.mkdir(parents=True, exist_ok=True)

    ext4_set = set(DSPCBSD_UNIQUE_4_CLASS_CODES)
    t0 = time.perf_counter()
    print(
        f"\n=== [{experiment_name}] 完整 10 類 PKU 測試大圖推論（外部 4 類觀察＋高解析度 Demo 渲染）"
        f"| {len(images_meta)} 張原圖 | demo conf≥{conf_thresh:.2f} ==="
    )

    all_annotations: list[dict[str, Any]] = []
    per_image_dets: dict[str, list[dict[str, Any]]] = {}
    ann_id = 1

    # 外部 4 類多門檻統計
    probe_thresholds = sorted({round(conf_thresh, 4), 0.10, 0.25, 0.50})
    ext4_scores_by_cls: dict[str, list[float]] = {c: [] for c in DSPCBSD_UNIQUE_4_CLASS_CODES}
    ext4_images_at_active: list[dict[str, Any]] = []

    for idx, im_meta in enumerate(images_meta, start=1):
        img_id = int(im_meta["id"])
        fname = Path(im_meta["file_name"]).name
        img_path = img_dir / fname
        with Image.open(img_path) as raw_im:
            rgb_im = raw_im.convert("RGB")
        iw, ih = rgb_im.size

        copper_im = recolor_copper_padkeep_pil(rgb_im)
        tiles, windows = slice_pil_image_for_inference(copper_im, tile_config)
        per_tile_preds = detector.predict_tiles(tiles, conf=min_save_score, batch_size=eval_batch_size)
        validate_tile_predictions(per_tile_preds, len(tiles), UNIFIED_10_NUM_CLASSES)
        merged = merge_tile_predictions(per_tile_preds, windows, iw, ih, tile_config)

        kept_for_img: list[dict[str, Any]] = []
        ext4_hits_here: list[dict[str, Any]] = []
        for det in merged:
            cid0 = int(det["class_id"])
            code = UNIFIED_10_CLASS_CODES[cid0]
            sc = float(det["score"])
            x, y, w, h = (float(v) for v in det["bbox_xywh"])
            rec = {
                "class_id": cid0,
                "class_name": code,
                "score": sc,
                "bbox_xyxy": [float(v) for v in det["bbox_xyxy"]],
                "bbox_xywh": [x, y, w, h],
            }
            kept_for_img.append(rec)
            all_annotations.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cid0 + 1,
                    "class_name": code,
                    "bbox": [x, y, w, h],
                    "area": w * h,
                    "score": sc,
                    "iscrowd": 0,
                }
            )
            ann_id += 1
            if code in ext4_set:
                ext4_scores_by_cls[code].append(sc)
                if sc >= conf_thresh:
                    ext4_hits_here.append(rec)

        per_image_dets[fname] = kept_for_img
        if ext4_hits_here:
            ext4_images_at_active.append(
                {
                    "image_name": fname,
                    "num_external_4cls_boxes": len(ext4_hits_here),
                    "max_score": round(max(d["score"] for d in ext4_hits_here), 4),
                    "classes_triggered": sorted({d["class_name"] for d in ext4_hits_here}),
                    "boxes": ext4_hits_here,
                }
            )

        if idx % 30 == 0 or idx == len(images_meta):
            print(f"  10 類原圖推論進度：{idx}/{len(images_meta)}")

    elapsed_sec = round(time.perf_counter() - t0, 2)

    # 1. 輸出合併去重後之完整 10 類預測 JSON
    pred_10cls_path = demo_output_dir / "pku_test_10cls_predictions_copper_padkeep.json"
    pred_10cls_payload = {
        "experiment_name": experiment_name,
        "preprocess_name": "otsu_copper_padkeep",
        "model_info": detector.get_model_info(),
        "tile_config": tile_config.to_dict(),
        "min_save_score": min_save_score,
        "active_demo_conf": conf_thresh,
        "elapsed_sec": elapsed_sec,
        "images": [
            {
                "id": int(im["id"]),
                "file_name": Path(im["file_name"]).name,
                "width": int(im["width"]),
                "height": int(im["height"]),
            }
            for im in images_meta
        ],
        "annotations": all_annotations,
        "categories": [{"id": i + 1, "name": c} for i, c in enumerate(UNIFIED_10_CLASS_CODES)],
    }
    pred_10cls_path.write_text(json.dumps(pred_10cls_payload), encoding="utf-8")

    # 2. 輸出外部 4 類觸發觀察統計 JSON
    by_threshold: dict[str, Any] = {}
    for th in probe_thresholds:
        cls_counts = {c: sum(1 for s in ext4_scores_by_cls[c] if s >= th) for c in DSPCBSD_UNIQUE_4_CLASS_CODES}
        n_imgs_triggered = sum(
            1
            for dets in per_image_dets.values()
            if any(d["class_name"] in ext4_set and d["score"] >= th for d in dets)
        )
        by_threshold[f"conf>={th:.2f}"] = {
            "total_boxes": int(sum(cls_counts.values())),
            "images_with_trigger": int(n_imgs_triggered),
            "per_class_counts": cls_counts,
        }

    ext4_images_at_active.sort(key=lambda x: (-x["max_score"], -x["num_external_4cls_boxes"], x["image_name"]))
    ext4_report = {
        "experiment_name": experiment_name,
        "scope": "PKU full_test (120 images, post IoS-NMS deduplicated 10-class predictions)",
        "active_conf_pku": conf_thresh,
        "min_score_recorded": min_save_score,
        "score_quantiles_above_min_score": {
            c: {"count": len(ext4_scores_by_cls[c]), **_quantiles(ext4_scores_by_cls[c])}
            for c in DSPCBSD_UNIQUE_4_CLASS_CODES
        },
        "trigger_counts_by_threshold": by_threshold,
        "triggered_images_at_active_conf": ext4_images_at_active,
    }
    ext4_json_path = demo_output_dir / "external_4cls_triggers.json"
    ext4_json_path.write_text(json.dumps(ext4_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3. 渲染代表性 PKU 測試大圖 Demo 展示集（依檔名中 PKU 瑕疵類型平均挑選涵蓋全 6 類）
    by_defect_group: dict[str, list[str]] = defaultdict(list)
    for im_meta in images_meta:
        fname = Path(im_meta["file_name"]).name
        parts = Path(fname).stem.split("_")
        defect_key = "_".join(parts[1:-1]) if len(parts) >= 3 else "other"
        by_defect_group[defect_key].append(fname)

    gallery_selected: list[str] = []
    group_keys = sorted(by_defect_group.keys())
    per_group_quota = max(1, max_gallery_images // max(1, len(group_keys)))
    for gk in group_keys:
        cands = sorted(
            by_defect_group[gk],
            key=lambda fn: (
                -sum(1 for d in per_image_dets[fn] if d["score"] >= conf_thresh),
                fn,
            ),
        )
        gallery_selected.extend(cands[:per_group_quota])
    gallery_selected = gallery_selected[:max_gallery_images]

    saved_gallery: list[Path] = []
    for fname in gallery_selected:
        with Image.open(img_dir / fname) as im:
            vis = render_10cls_demo_image(
                im,
                per_image_dets[fname],
                title_text=f"統一 10 類 PCB 瑕疵偵測展示｜{fname}（conf≥{conf_thresh:.2f}）",
                conf_thresh=conf_thresh,
                highlight_codes=ext4_set,
            )
        out_png = gallery_dir / f"demo_10cls_{Path(fname).stem}_copper_padkeep.png"
        vis.save(out_png, format="PNG")
        saved_gallery.append(out_png)

    # 4. 獨立渲染「PKU 測試圖觸發外部 4 類（HB/CS/CFO/BMFO）」案例圖
    saved_ext4_cases: list[Path] = []
    for item in ext4_images_at_active[:max_ext4_cases]:
        fname = item["image_name"]
        triggered_str = ",".join(item["classes_triggered"])
        with Image.open(img_dir / fname) as im:
            vis = render_10cls_demo_image(
                im,
                per_image_dets[fname],
                title_text=(
                    f"外部 4 類觸發案例（{triggered_str}｜最高分 {item['max_score']:.2f}）｜"
                    f"{fname}（conf≥{conf_thresh:.2f}）"
                ),
                conf_thresh=conf_thresh,
                highlight_codes=ext4_set,
            )
        out_png = ext4_dir / f"ext4_{triggered_str}_{Path(fname).stem}.png"
        vis.save(out_png, format="PNG")
        saved_ext4_cases.append(out_png)

    # 5. 即時備份全部 demo_outputs 至持久輸出目錄
    if output_demo_dir is not None:
        if output_demo_dir.exists():
            shutil.rmtree(output_demo_dir)
        shutil.copytree(demo_output_dir, output_demo_dir)
        print(f"[BACKUP] 已將完整 10 類 Demo 與外部 4 類觸發結果備份至：{output_demo_dir}")

    print(
        f"[OK][Demo & 外部 4 類觀察] 耗時 {elapsed_sec:.1f}s | Gallery 展示圖={len(saved_gallery)} 張 | "
        f"外部 4 類觸發案例圖（conf≥{conf_thresh:.2f}）={len(saved_ext4_cases)} 張 | "
        f"觸發統計={by_threshold.get(f'conf>={conf_thresh:.2f}')}"
    )
    return {
        "predictions_10cls_json": pred_10cls_path,
        "external_4cls_triggers_json": ext4_json_path,
        "external_4cls_report": ext4_report,
        "gallery_images": [str(p) for p in saved_gallery],
        "external_4cls_case_images": [str(p) for p in saved_ext4_cases],
    }


def run_10cls_dual_exam_and_demo(
    detector: BaseTileDetector,
    *,
    experiment_name: str,
    data_root_dir: Path,
    work_eval_root: Path,
    output_save_dir: Path | None,
    tile_config: TileConfig | None = None,
    eval_batch_size: int = 8,
    save_plots: bool = True,
    require_pycocotools: bool = True,
) -> dict[str, Any]:
    """一次完成考場 A（PKU 6 類）、考場 B（DsPCBSD+ 9 類防遺忘）與 10 類 Demo 展示＋外部 4 類觀察。"""
    tcfg = tile_config or TileConfig()

    exam_a = run_exam_a_pku_6cls(
        detector,
        experiment_name=experiment_name,
        pku_full_val_dir=data_root_dir / "pku_full_val",
        pku_full_test_dir=data_root_dir / "pku_full_test",
        work_eval_root=work_eval_root,
        output_save_dir=output_save_dir,
        tile_config=tcfg,
        eval_batch_size=eval_batch_size,
        save_plots=save_plots,
        require_pycocotools=require_pycocotools,
    )

    exam_b = run_exam_b_dspcbsd_9cls(
        detector,
        experiment_name=experiment_name,
        dspcbsd_full_val_dir=data_root_dir / "dspcbsd_full_val",
        work_eval_root=work_eval_root,
        output_save_dir=output_save_dir,
        eval_batch_size=eval_batch_size,
        save_plots=save_plots,
        require_pycocotools=require_pycocotools,
    )

    demo_res = run_10cls_demo_and_external4_analysis(
        detector,
        experiment_name=experiment_name,
        pku_full_test_dir=data_root_dir / "pku_full_test",
        demo_output_dir=work_eval_root / "demo_outputs",
        output_demo_dir=(output_save_dir / "demo_outputs") if output_save_dir is not None else None,
        tile_config=tcfg,
        conf_thresh=float(exam_a["locked_conf_pku"]),
        eval_batch_size=eval_batch_size,
    )

    return {"exam_a": exam_a, "exam_b": exam_b, "demo": demo_res}


def _run_offline_dual_exam_smoke_test() -> None:
    """純本機免 PyTorch 閉環自檢：驗證考場 A（10→6）、考場 B（10→9 不切片不銅色化）與 10 類 Demo 渲染。"""
    import tempfile
    from core.tiling import compute_tile_grid, project_gt_boxes_to_tile
    from models.rfdetr_10cls_replay_copper.constants import DSPCBSD_9_CLASS_CODES, EXAM_A_PKU6_CLASS_CODES

    class _Mock10ClsDetector(BaseTileDetector):
        def __init__(self, tile_lookup: dict[tuple[int, int], list[dict[str, Any]]], whole_preds: list[dict[str, Any]]) -> None:
            self._tile_lookup = tile_lookup
            self._whole_preds = whole_preds

        @property
        def model_name(self) -> str:
            return "mock_10cls_replay"

        @property
        def class_names(self) -> list[str]:
            return list(UNIFIED_10_CLASS_CODES)

        @property
        def eval_resolution(self) -> int:
            return 704

        def predict_tiles(self, tile_images, conf: float = 0.001, batch_size: int = 8):
            _ = batch_size
            if len(tile_images) == 1 and tile_images[0].size == (226, 226):
                return [[dict(b) for b in self._whole_preds if b["score"] >= conf]]
            return [
                [dict(b) for b in self._tile_lookup.get((i, len(tile_images)), []) if b["score"] >= conf]
                for i in range(len(tile_images))
            ]

    with tempfile.TemporaryDirectory(prefix="pcb_10cls_dual_smoke_") as tmp:
        tp = Path(tmp)
        data_root = tp / "data"

        # 建置迷你考場 A（PKU 6 類：val + test 各 1 張 1000x800 原圖，含 0:MH 與 3:SH）
        for split in ("pku_full_val", "pku_full_test"):
            d = data_root / split
            (d / "images").mkdir(parents=True)
            Image.new("RGB", (1000, 800), (20, 115, 48)).save(d / "images" / "07_missing_hole_01.jpg")
            coco = {
                "images": [{"id": 1, "file_name": "images/07_missing_hole_01.jpg", "width": 1000, "height": 800}],
                "annotations": [
                    {"id": 1, "image_id": 1, "category_id": 1, "bbox": [100.0, 120.0, 64.0, 64.0], "area": 4096.0, "iscrowd": 0},
                    {"id": 2, "image_id": 1, "category_id": 4, "bbox": [520.0, 300.0, 60.0, 60.0], "area": 3600.0, "iscrowd": 0},
                ],
                "categories": [{"id": i + 1, "name": c} for i, c in enumerate(EXAM_A_PKU6_CLASS_CODES)],
            }
            (d / "_annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")

        # 建置迷你考場 B（DsPCBSD+ 9 類：1 張 226x226，含 5:HB 與 8:BMFO）
        ds_dir = data_root / "dspcbsd_full_val"
        (ds_dir / "images").mkdir(parents=True)
        Image.new("RGB", (226, 226), (50, 42, 38)).save(ds_dir / "images" / "ds_0001.jpg")
        ds_coco = {
            "images": [{"id": 1, "file_name": "images/ds_0001.jpg", "width": 226, "height": 226}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 6, "bbox": [40.0, 50.0, 30.0, 30.0], "area": 900.0, "iscrowd": 0},
                {"id": 2, "image_id": 1, "category_id": 9, "bbox": [120.0, 110.0, 28.0, 28.0], "area": 784.0, "iscrowd": 0},
            ],
            "categories": [{"id": i + 1, "name": c} for i, c in enumerate(DSPCBSD_9_CLASS_CODES)],
        }
        (ds_dir / "_annotations.coco.json").write_text(json.dumps(ds_coco), encoding="utf-8")

        # 準備 Mock 10 類預測（PKU 圖預測 9:MH、0:SH，外加一個外部 4 類 5:HB 測試隔離與觸發記錄！）
        tcfg = TileConfig(enabled=True, tile_size=640, overlap=0.25, merge_strategy="ios_nms")
        wins = compute_tile_grid(1000, 800, tcfg.tile_size, tcfg.overlap)
        pku_10cls_gt = [
            {"class_id": 9, "bbox_xyxy": [100.0, 120.0, 164.0, 184.0]},  # MH -> Exam A id 0
            {"class_id": 0, "bbox_xyxy": [520.0, 300.0, 580.0, 360.0]},  # SH -> Exam A id 3
            {"class_id": 5, "bbox_xyxy": [200.0, 200.0, 250.0, 250.0]},  # HB (外部 4 類，不應扣 6 類分！)
        ]
        tile_lookup = {}
        for wi, w in enumerate(wins):
            proj = project_gt_boxes_to_tile(pku_10cls_gt, w)
            tile_lookup[(wi, len(wins))] = [
                {"class_id": p["class_id"], "score": 0.90 if p["class_id"] != 5 else 0.72, "bbox_xyxy": p["bbox_xyxy"]}
                for p in proj
            ]
        whole_preds = [
            {"class_id": 5, "score": 0.88, "bbox_xyxy": [40.0, 50.0, 70.0, 80.0]},    # HB
            {"class_id": 8, "score": 0.85, "bbox_xyxy": [120.0, 110.0, 148.0, 138.0]},  # BMFO
            {"class_id": 9, "score": 0.65, "bbox_xyxy": [10.0, 10.0, 30.0, 30.0]},     # MH (考場 B 外部類，不應扣 9 類分)
        ]

        res = run_10cls_dual_exam_and_demo(
            _Mock10ClsDetector(tile_lookup, whole_preds),
            experiment_name="selftest_10cls",
            data_root_dir=data_root,
            work_eval_root=tp / "work_eval",
            output_save_dir=tp / "backup_out",
            tile_config=tcfg,
            save_plots=False,
            require_pycocotools=False,
        )
        # 外部 4 類 HB 不應計入考場 A 6 類誤報，因此考場 A micro_f1 必須 == 1.0
        assert res["exam_a"]["test_eval"]["active_conf_summary"]["micro_f1"] == 1.0
        # 外部 1 類 MH 不應計入考場 B 9 類誤報，因此考場 B micro_f1 必須 == 1.0
        assert res["exam_b"]["dspcbsd_eval"]["active_conf_summary"]["micro_f1"] == 1.0
        # 外部 4 類觸發觀察必須精準抓到 1 個去重後的 HB 框並產出案例圖與展示圖
        ext4 = res["demo"]["external_4cls_report"]
        assert ext4["score_quantiles_above_min_score"]["HB"]["count"] == 1
        assert len(res["demo"]["gallery_images"]) == 1
        assert len(res["demo"]["external_4cls_case_images"]) == 1
        assert (tp / "backup_out" / "demo_outputs" / "external_4cls_triggers.json").is_file()
        assert (tp / "backup_out" / "eval_dspcbsd_val" / "dspcbsd_anti_forgetting_summary.json").is_file()
    print("[OK] models/rfdetr_10cls_replay_copper_padkeep/eval_and_demo.py 雙考場＋10類 Demo 渲染閉環自檢通過！")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    _run_offline_dual_exam_smoke_test()
