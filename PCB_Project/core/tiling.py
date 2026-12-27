"""統一高清大圖切片與座標還原合併模組（Single Source of Truth）。

======================================================================
【檔案職責】
本模組是全專案**唯一**負責高清大圖切片（Tiling）與跨區塊預測合併（Stitching / Merge）的
真相來源，同時服務兩端，確保離線訓練與線上推論的像素比例尺、視窗滑動規則與座標系統 100% 對齊：

1. 離線資料準備端（供 `scripts/prepare_dataset_6cls.py`、`prepare_dataset_5cls.py`、`prepare_dataset.py` 呼叫）：
   - `compute_tile_grid(image_w, image_h, tile_size, overlap)`：
     計算覆蓋整張高清大圖的滑動視窗清單，右／下邊界採往回貼齊策略（維持固定 `tile_size`，不補黑邊）。
   - `project_gt_boxes_to_tile(gt_boxes_xyxy, window, min_box_area, min_visibility)`：
     將原圖像素 GT 框投影至單一切片局部座標，自動裁切越界並過濾邊界碎片框。

2. 線上推論前／後處理端（供 `core/evaluator.py` 與未來交付推論入口共用）：
   - `slice_pil_image_for_inference(pil_image, config)`：
     將任意解析度 RGB `PIL.Image` 切為帶 Overlap 切片與對應視窗表（若原圖已 `<= tile_size` 則自動免切）。
   - `merge_tile_predictions(per_tile_detections, windows, image_w, image_h, config)`：
     將各切片局部預測框還原回原圖像素座標，並以同類 `ios_nms`（預設）／`nms`／`wbf` 去重合併。

【相依關係】
- 上游依賴：`core/constants.py` + 標準庫 + `PIL.Image`（**完全免 PyTorch**，本機與雲端皆可直接執行）。
- 下游被誰呼叫：`scripts/prepare_dataset_6cls.py`（及 `prepare_dataset_5cls.py` / `prepare_dataset.py`）、`core/evaluator.py`、以及後續推論入口 `pcb_infer.py`。
======================================================================
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any

from core.constants import (
    DEFAULT_BG_TILE_RATIO,
    DEFAULT_MERGE_IOS_THRESH,
    DEFAULT_MERGE_IOU_THRESH,
    DEFAULT_MERGE_STRATEGY,
    DEFAULT_MIN_BOX_AREA,
    DEFAULT_MIN_VISIBILITY,
    DEFAULT_TILE_OVERLAP,
    DEFAULT_TILE_SIZE,
)


@dataclass(frozen=True)
class TileConfig:
    """高清大圖切片與跨區塊合併設定（會同步序列化寫入設定檔與 checkpoint）。"""

    enabled: bool = True
    tile_size: int = DEFAULT_TILE_SIZE
    overlap: float = DEFAULT_TILE_OVERLAP
    min_box_area: float = DEFAULT_MIN_BOX_AREA
    min_visibility: float = DEFAULT_MIN_VISIBILITY
    bg_tile_ratio: float = DEFAULT_BG_TILE_RATIO
    merge_strategy: str = DEFAULT_MERGE_STRATEGY
    merge_iou_thresh: float = DEFAULT_MERGE_IOU_THRESH
    merge_ios_thresh: float = DEFAULT_MERGE_IOS_THRESH

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "TileConfig":
        if not data:
            return cls()
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)


@dataclass(frozen=True)
class TileWindow:
    """單一滑動視窗在原始高清大圖中的像素座標（左閉右開 `[x1, x2) × [y1, y2)`）。"""

    tile_index: int
    row: int
    col: int
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1


def _compute_axis_starts(length: int, window_size: int, overlap: float) -> list[int]:
    """計算單一軸向（X 或 Y）的滑動起點清單；最後一格貼齊邊界並去重。"""
    if length <= window_size:
        return [0]
    stride = max(1, int(round(window_size * (1.0 - overlap))))
    starts: list[int] = []
    pos = 0
    while pos + window_size < length:
        starts.append(pos)
        pos += stride
    last_start = max(0, length - window_size)
    if not starts or starts[-1] != last_start:
        starts.append(last_start)
    return starts


def compute_tile_grid(
    image_width: int,
    image_height: int,
    tile_size: int = DEFAULT_TILE_SIZE,
    overlap: float = DEFAULT_TILE_OVERLAP,
) -> list[TileWindow]:
    """計算覆蓋整張高清大圖的滑動視窗清單（最後一欄／列貼齊邊界，確保不補黑邊）。"""
    iw, ih = int(image_width), int(image_height)
    ts = int(tile_size)
    ov = float(overlap)
    if iw <= 0 or ih <= 0:
        raise ValueError(f"影像尺寸必須為正整數，收到：({iw}, {ih})")
    if ts <= 0:
        raise ValueError(f"tile_size 必須為正整數，收到：{ts}")
    if not (0.0 <= ov < 1.0):
        raise ValueError(f"overlap 必須介於 [0.0, 1.0)，收到：{ov}")

    if iw <= ts and ih <= ts:
        return [TileWindow(tile_index=0, row=0, col=0, x1=0, y1=0, x2=iw, y2=ih)]

    xs = _compute_axis_starts(iw, ts, ov)
    ys = _compute_axis_starts(ih, ts, ov)
    eff_w = min(ts, iw)
    eff_h = min(ts, ih)

    windows: list[TileWindow] = []
    idx = 0
    for r, y1 in enumerate(ys):
        for c, x1 in enumerate(xs):
            windows.append(
                TileWindow(
                    tile_index=idx,
                    row=r,
                    col=c,
                    x1=x1,
                    y1=y1,
                    x2=x1 + eff_w,
                    y2=y1 + eff_h,
                )
            )
            idx += 1
    return windows


def project_gt_boxes_to_tile(
    gt_boxes_xyxy: list[dict[str, Any]],
    window: TileWindow,
    min_box_area: float = DEFAULT_MIN_BOX_AREA,
    min_visibility: float = DEFAULT_MIN_VISIBILITY,
) -> list[dict[str, Any]]:
    """將原始高清大圖 GT 框投影至單一切片局部座標，自動裁切越界並過濾碎片框。

    輸入每筆元素至少包含：
      - `class_id`: int (0-based)
      - `bbox_xyxy`: [x1, y1, x2, y2]（原圖像素座標）
    回傳切片局部座標標註清單（含 `bbox_xyxy`, `bbox_xywh`, `area`, `visibility`）。
    """
    projected: list[dict[str, Any]] = []
    wx1, wy1, wx2, wy2 = float(window.x1), float(window.y1), float(window.x2), float(window.y2)

    for box in gt_boxes_xyxy:
        gx1, gy1, gx2, gy2 = (float(v) for v in box["bbox_xyxy"])
        orig_w = gx2 - gx1
        orig_h = gy2 - gy1
        orig_area = orig_w * orig_h
        if orig_w <= 0.0 or orig_h <= 0.0 or orig_area <= 0.0:
            continue

        ix1 = max(gx1, wx1)
        iy1 = max(gy1, wy1)
        ix2 = min(gx2, wx2)
        iy2 = min(gy2, wy2)
        iw = ix2 - ix1
        ih = iy2 - iy1
        if iw <= 0.0 or ih <= 0.0:
            continue

        inter_area = iw * ih
        visibility = inter_area / orig_area
        if inter_area < float(min_box_area) or visibility < float(min_visibility):
            continue

        lx1 = ix1 - wx1
        ly1 = iy1 - wy1
        lx2 = ix2 - wx1
        ly2 = iy2 - wy1
        item = dict(box)
        item["bbox_xyxy"] = [lx1, ly1, lx2, ly2]
        item["bbox_xywh"] = [lx1, ly1, lx2 - lx1, ly2 - ly1]
        item["area"] = inter_area
        item["visibility"] = round(visibility, 4)
        projected.append(item)

    return projected


def slice_pil_image_for_inference(
    pil_image: Any,
    config: TileConfig | None = None,
) -> tuple[list[Any], list[TileWindow]]:
    """【線上推論前處理】將任意解析度 RGB PIL.Image 切分為帶重疊之切片與視窗座標表。"""
    cfg = config or TileConfig()
    iw, ih = pil_image.size
    if not cfg.enabled or (iw <= cfg.tile_size and ih <= cfg.tile_size):
        full_win = TileWindow(tile_index=0, row=0, col=0, x1=0, y1=0, x2=iw, y2=ih)
        return [pil_image], [full_win]

    windows = compute_tile_grid(iw, ih, tile_size=cfg.tile_size, overlap=cfg.overlap)
    tiles = [pil_image.crop((w.x1, w.y1, w.x2, w.y2)) for w in windows]
    return tiles, windows


def _box_iou_and_ios_xyxy(
    box_a: list[float], box_b: list[float]
) -> tuple[float, float]:
    """回傳兩框 `[x1, y1, x2, y2]` 的 `(IoU, IoS)`，其中 `IoS = inter / min(area_a, area_b)`。"""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0, 0.0

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0, 0.0

    union = area_a + area_b - inter
    iou = inter / union if union > 0.0 else 0.0
    smaller = min(area_a, area_b)
    ios = inter / smaller if smaller > 0.0 else 0.0
    return iou, ios


def _dedup_class_ios_nms(
    boxes: list[dict[str, Any]],
    iou_thresh: float,
    ios_thresh: float | None,
) -> list[dict[str, Any]]:
    """單一類別內執行 NMS 或 IoS+NMS 去重（依 score 由高到低排序）。"""
    ordered = sorted(boxes, key=lambda d: -float(d["score"]))
    kept: list[dict[str, Any]] = []
    for cand in ordered:
        suppressed = False
        for k in kept:
            iou, ios = _box_iou_and_ios_xyxy(k["bbox_xyxy"], cand["bbox_xyxy"])
            if iou >= iou_thresh or (ios_thresh is not None and ios >= ios_thresh):
                suppressed = True
                break
        if not suppressed:
            kept.append(cand)
    return kept


def _dedup_class_wbf(
    boxes: list[dict[str, Any]],
    iou_thresh: float,
    ios_thresh: float,
) -> list[dict[str, Any]]:
    """單一類別內執行 Weighted Boxes Fusion（以分數加權平均座標、保留群聚最高分避免分數偏移）。"""
    ordered = sorted(boxes, key=lambda d: -float(d["score"]))
    clusters: list[dict[str, Any]] = []

    for cand in ordered:
        cbox = cand["bbox_xyxy"]
        cscore = float(cand["score"])
        best_idx = -1
        best_metric = -1.0
        for idx, cl in enumerate(clusters):
            iou, ios = _box_iou_and_ios_xyxy(cl["fused_box"], cbox)
            if iou >= iou_thresh or ios >= ios_thresh:
                metric = max(iou, ios)
                if metric > best_metric:
                    best_metric = metric
                    best_idx = idx

        if best_idx < 0:
            clusters.append(
                {
                    "template": cand,
                    "fused_box": list(cbox),
                    "weight_sum": max(cscore, 1e-6),
                    "weighted_coords": [v * max(cscore, 1e-6) for v in cbox],
                    "max_score": cscore,
                }
            )
        else:
            cl = clusters[best_idx]
            w = max(cscore, 1e-6)
            cl["weight_sum"] += w
            for j in range(4):
                cl["weighted_coords"][j] += cbox[j] * w
            cl["fused_box"] = [v / cl["weight_sum"] for v in cl["weighted_coords"]]
            if cscore > cl["max_score"]:
                cl["max_score"] = cscore

    merged: list[dict[str, Any]] = []
    for cl in clusters:
        x1, y1, x2, y2 = cl["fused_box"]
        item = dict(cl["template"])
        item["score"] = cl["max_score"]
        item["bbox_xyxy"] = [x1, y1, x2, y2]
        item["bbox_xywh"] = [x1, y1, x2 - x1, y2 - y1]
        merged.append(item)
    return merged


def merge_tile_predictions(
    per_tile_detections: list[list[dict[str, Any]]],
    windows: list[TileWindow],
    image_width: int,
    image_height: int,
    config: TileConfig | None = None,
) -> list[dict[str, Any]]:
    """【線上推論後處理】將各切片局部預測框還原回原圖像素座標並執行跨區塊去重合併。"""
    if len(per_tile_detections) != len(windows):
        raise ValueError(
            f"切片偵測結果數量（{len(per_tile_detections)}）與視窗數量（{len(windows)}）不一致！"
        )

    cfg = config or TileConfig()
    iw, ih = float(image_width), float(image_height)
    by_class: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for dets, win in zip(per_tile_detections, windows):
        ox, oy = float(win.x1), float(win.y1)
        for det in dets:
            if "bbox_xyxy" in det:
                lx1, ly1, lx2, ly2 = (float(v) for v in det["bbox_xyxy"])
            elif "bbox_xywh" in det:
                lx, ly, lw, lh = (float(v) for v in det["bbox_xywh"])
                lx1, ly1, lx2, ly2 = lx, ly, lx + lw, ly + lh
            else:
                raise KeyError("切片預測框必須包含 'bbox_xyxy' 或 'bbox_xywh' 欄位。")

            gx1 = max(0.0, min(lx1 + ox, iw))
            gy1 = max(0.0, min(ly1 + oy, ih))
            gx2 = max(0.0, min(lx2 + ox, iw))
            gy2 = max(0.0, min(ly2 + oy, ih))
            if gx2 <= gx1 or gy2 <= gy1:
                continue

            cid = int(det["class_id"])
            item = dict(det)
            item["class_id"] = cid
            item["score"] = float(det["score"])
            item["bbox_xyxy"] = [gx1, gy1, gx2, gy2]
            item["bbox_xywh"] = [gx1, gy1, gx2 - gx1, gy2 - gy1]
            by_class[cid].append(item)

    # 單張免切片推論且無跨區塊重疊時，直接依分數排序回傳（免破壞原端到端輸出）
    if len(windows) <= 1:
        flat = [d for cls_list in by_class.values() for d in cls_list]
        flat.sort(key=lambda d: -float(d["score"]))
        return flat

    strategy = cfg.merge_strategy.lower().strip()
    merged_all: list[dict[str, Any]] = []
    for cid, cls_boxes in by_class.items():
        _ = cid
        if strategy == "ios_nms":
            kept = _dedup_class_ios_nms(cls_boxes, cfg.merge_iou_thresh, cfg.merge_ios_thresh)
        elif strategy == "nms":
            kept = _dedup_class_ios_nms(cls_boxes, cfg.merge_iou_thresh, None)
        elif strategy == "wbf":
            kept = _dedup_class_wbf(cls_boxes, cfg.merge_iou_thresh, cfg.merge_ios_thresh)
        else:
            raise ValueError(f"不支援的跨區塊合併策略：{cfg.merge_strategy}（可用：ios_nms / nms / wbf）")
        merged_all.extend(kept)

    merged_all.sort(key=lambda d: -float(d["score"]))
    return merged_all


def run_tiling_self_test() -> None:
    """純 Python 座標閉環自檢：驗證切塊邊界覆蓋、GT 投影與還原合併零誤差。"""
    w, h = 3056, 2464
    cfg = TileConfig(tile_size=640, overlap=0.25, merge_strategy="ios_nms")
    windows = compute_tile_grid(w, h, cfg.tile_size, cfg.overlap)
    assert len(windows) > 1
    assert all(win.width == 640 and win.height == 640 for win in windows)
    assert max(win.x2 for win in windows) == w and max(win.y2 for win in windows) == h
    assert min(win.x1 for win in windows) == 0 and min(win.y1 for win in windows) == 0

    # 模擬 3 個瑕疵框（其中第 2 個刻意落在切片接縫 x=640 附近）
    gt = [
        {"class_id": 0, "bbox_xyxy": [100.0, 120.0, 164.0, 184.0]},
        {"class_id": 2, "bbox_xyxy": [590.0, 480.0, 660.0, 545.0]},
        {"class_id": 5, "bbox_xyxy": [2950.0, 2380.0, 3020.0, 2440.0]},
    ]
    per_tile_preds = []
    for win in windows:
        local = project_gt_boxes_to_tile(gt, win, cfg.min_box_area, cfg.min_visibility)
        # 完整框給高分 0.95，被切邊殘片給較低分 0.75（模擬真實偵測器行為）
        for item in local:
            item["score"] = 0.95 if item["visibility"] >= 0.999 else 0.75
        per_tile_preds.append(local)

    restored = merge_tile_predictions(per_tile_preds, windows, w, h, cfg)
    assert len(restored) == len(gt), f"合併後框數錯誤：預期 {len(gt)}，實得 {len(restored)}"
    for g in gt:
        matched = any(
            r["class_id"] == g["class_id"]
            and max(abs(a - b) for a, b in zip(r["bbox_xyxy"], g["bbox_xyxy"])) < 1e-6
            for r in restored
        )
        assert matched, f"原圖框還原失敗：{g}"
    print(f"[OK] core/tiling.py 座標閉環自檢通過（{w}x{h} -> {len(windows)} 切片 -> 還原合併 {len(restored)}/3 框，誤差 0.0 px）")


if __name__ == "__main__":
    run_tiling_self_test()
