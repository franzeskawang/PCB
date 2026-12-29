"""統一 10 類 PCB 瑕疵經驗回放資料集準備與打包腳本（組長本機專用，免 GPU／禁訓練）。

======================================================================
【檔案職責（嚴格對齊 EXPERIMENT_10CLS_BLUEPRINT.md 與 CONSTRUCTION_BLUEPRINT_10CLS.md）】
1. **來源 A：PKU-Market-PCB（693 張乾淨原圖，6 / 2 / 2 母板編號三向 Group Split）**：
   - `train`（6 塊母板：`01, 04, 05, 06, 09, 10` → 453 張原圖）
   - `val`  （2 塊未見母板：`08, 11` → 120 張原圖）
   - `test` （2 塊完全未見母板：`07, 12` → 120 張原圖）
   - 一律於**整張高清原圖層級**執行 `core.copperize.recolor_copper_pil`（Otsu 銅色化）後，
     送 `core.tiling`（`640×640, overlap=0.25, bg_tile_ratio=0.15, seed=42`）切出 3,395 張訓練切片
     與 1,272 張驗證切片，類別對應統一 10 類（`1:SH, 2:SP, 3:SC, 4:OP, 5:MB, 10:MH`），
     每張標記 `"domain": "pku"` 與 `"board_id"`，檔名前綴 `pku__`。
2. **來源 B：DsPCBSD+（8,208 train / 2,051 val，維持原始裸銅 RGB，絕不重複銅色化）**：
   - 固定隨機種子 `seed=42` 執行**多標籤類別均衡分層抽樣**：
     * `train`：8,208 → **3,400 張**（優先保障稀少類與獨有 4 類 `HB, CS, CFO, BMFO` 充分覆蓋）
     * `val`  ：2,051 → **600 張**（供雙域 Early Stopping 監控）
   - 類別對應統一 10 類（`1..9`: `SH..BMFO`），每張標記 `"domain": "dspcbsd"`，檔名前綴 `dspcbsd__`。
3. **統一 10 類混合訓練／驗證 COCO（`train_mixed_coco/{train,valid}/`）**：
   - `train`：約 6,795 張（PKU 3,395 + DsPCBSD+ 3,400），`image_id` 自 `1` 起編。
   - `valid`：約 1,872 張（PKU 1,272 + DsPCBSD+ 600），`image_id` 自 `1_000_001` 起編（與 train 徹底零衝突）。
4. **雙考場獨立評測目錄**：
   - 考場 A：`pku_full_val/`（120 張原始 RGB 原圖，6 類 `MH, MB, OC, SH, SP, SC`）與 `pku_full_test/`（120 張）。
   - 考場 B：`dspcbsd_full_val/`（全部 2,051 張原始 RGB 原圖，9 類 `SH..BMFO`）。
5. **Manifest、自動 Preflight 自檢與壓縮打包**：
   - 輸出 `split_manifest_10cls_replay_copper.json`（同步至 `data/splits/` 與 `data/prepared_10cls_replay_copper/`）。
   - 自動呼叫 `models.rfdetr_10cls_replay_copper.preflight.check_10cls_replay_dataset_integrity()` 驗證零洩漏。
   - 支援 `--pack-zip PCB_Project/data/pcb_10cls_replay_copper_dataset.zip` 一鍵產出跨平台資料壓縮包。
6. **純 RGB 版（實驗 5）**：由 `scripts/prepare_dataset_10cls_replay_rawrgb.py` 以 `main(raw_rgb=True)` 共用本檔流程，
   唯一差異為 PKU 切片不做銅色化（另有清單檔名與前處理標記）。
======================================================================
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.constants import (  # noqa: E402
    DEFAULT_BG_TILE_RATIO,
    DEFAULT_MIN_BOX_AREA,
    DEFAULT_MIN_VISIBILITY,
    DEFAULT_SPLIT_SEED,
    DEFAULT_TILE_OVERLAP,
    DEFAULT_TILE_SIZE,
    EXCLUDED_DIR_NAMES,
    PKU_EXPECTED_RAW_IMAGE_COUNT,
    SPLIT_6_2_2_TEST_BOARD_IDS,
    SPLIT_6_2_2_TRAIN_BOARD_IDS,
    SPLIT_6_2_2_VAL_BOARD_IDS,
)
from core.copperize import recolor_copper_pil  # noqa: E402
from core.tiling import TileConfig, compute_tile_grid, project_gt_boxes_to_tile  # noqa: E402
from models.rfdetr_10cls_replay_copper.constants import (  # noqa: E402
    DOMAIN_DSPCBSD,
    DOMAIN_PKU,
    DSPCBSD_9_CLASS_CODES,
    DSPCBSD_9_CLASSES,
    DSPCBSD_9_NUM_CLASSES,
    DSPCBSD_EXPECTED_TRAIN_COUNT,
    DSPCBSD_EXPECTED_VAL_COUNT,
    EXAM_A_PKU6_CLASS_CODES,
    EXAM_A_PKU6_CLASSES,
    EXAM_A_PKU6_XML_NAME_TO_ID,
    PKU_XML_NAME_TO_UNIFIED_10_ID,
    REPLAY_DSPCBSD_TRAIN_TARGET,
    REPLAY_DSPCBSD_VAL_TARGET,
    TRAIN_IMAGE_ID_START,
    UNIFIED_10_CLASS_CODES,
    UNIFIED_10_CLASSES,
    VALID_IMAGE_ID_START,
)
from models.rfdetr_10cls_replay_copper.preflight import check_10cls_replay_dataset_integrity  # noqa: E402
from models.rfdetr_10cls_replay_rgb_coloraug.constants import (  # noqa: E402
    PKU_MANIFEST_PREPROCESS_TAG,
    STRONG_COLOR_AUG_CONFIG,
)
from models.rfdetr_10cls_replay_rgb_coloraug.preflight import check_10cls_rawrgb_dataset_integrity  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


# ======================================================================
# 1. PKU-Market-PCB 載入與 6/2/2 母板 Group Split
# ======================================================================
def _parse_pku_xml_both(xml_path: Path, img_w: int, img_h: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """同時解析為統一 10 類框（供混合訓練）與考場 A 6 類框（供 full_val / full_test）。"""
    root = ET.parse(xml_path).getroot()
    boxes_10: list[dict[str, Any]] = []
    boxes_6: list[dict[str, Any]] = []
    for obj in root.findall("object"):
        raw_name = (obj.findtext("name") or "").strip().lower()
        if raw_name not in PKU_XML_NAME_TO_UNIFIED_10_ID:
            raise RuntimeError(f"PKU XML {xml_path.name} 包含未知類別：{raw_name}")
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        x1 = max(0.0, min(float(bnd.findtext("xmin", "0")), float(img_w)))
        y1 = max(0.0, min(float(bnd.findtext("ymin", "0")), float(img_h)))
        x2 = max(0.0, min(float(bnd.findtext("xmax", "0")), float(img_w)))
        y2 = max(0.0, min(float(bnd.findtext("ymax", "0")), float(img_h)))
        if x2 <= x1 or y2 <= y1:
            continue

        cid10 = PKU_XML_NAME_TO_UNIFIED_10_ID[raw_name]
        boxes_10.append(
            {
                "class_id": cid10,
                "class_name": UNIFIED_10_CLASS_CODES[cid10],
                "bbox_xyxy": [x1, y1, x2, y2],
                "bbox_xywh": [x1, y1, x2 - x1, y2 - y1],
            }
        )
        cid6 = EXAM_A_PKU6_XML_NAME_TO_ID[raw_name]
        boxes_6.append(
            {
                "class_id": cid6,
                "class_name": EXAM_A_PKU6_CLASS_CODES[cid6],
                "bbox_xyxy": [x1, y1, x2, y2],
                "bbox_xywh": [x1, y1, x2 - x1, y2 - y1],
            }
        )
    return boxes_10, boxes_6


def load_clean_pku_records(raw_pku_dir: Path) -> list[dict[str, Any]]:
    img_dir = raw_pku_dir / "images"
    ann_dir = raw_pku_dir / "annotations"
    if not img_dir.is_dir() or not ann_dir.is_dir():
        raise FileNotFoundError(f"找不到乾淨 PKU 原圖目錄：{raw_pku_dir}")

    img_files = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    for p in img_files:
        low = p.name.lower()
        for ex in EXCLUDED_DIR_NAMES:
            if ex in low:
                raise RuntimeError(f"PKU 防洩漏檢查失敗！偵測到禁用檔名：{p.name}")
    if len(img_files) != PKU_EXPECTED_RAW_IMAGE_COUNT:
        raise RuntimeError(f"PKU 原圖數不符！預期 {PKU_EXPECTED_RAW_IMAGE_COUNT}，實得 {len(img_files)}")

    records: list[dict[str, Any]] = []
    for img_path in img_files:
        xml_path = ann_dir / f"{img_path.stem}.xml"
        if not xml_path.is_file():
            raise FileNotFoundError(f"PKU 影像缺少 XML：{xml_path}")
        with Image.open(img_path) as im:
            iw, ih = im.size
        boxes_10, boxes_6 = _parse_pku_xml_both(xml_path, iw, ih)
        if not boxes_10:
            raise RuntimeError(f"PKU 影像無有效標註框：{img_path.name}")

        board_id = img_path.stem.split("_")[0]
        cls6_counts = Counter(b["class_name"] for b in boxes_6)
        records.append(
            {
                "stem": img_path.stem,
                "image_name": img_path.name,
                "xml_name": xml_path.name,
                "board_id": board_id,
                "width": iw,
                "height": ih,
                "primary_class_6": cls6_counts.most_common(1)[0][0],
                "num_boxes": len(boxes_6),
                "class6_counts": dict(cls6_counts),
                "boxes_10": boxes_10,
                "boxes_6": boxes_6,
            }
        )
    print(f"[OK] 載入乾淨 PKU 原圖：{len(records)} 張")
    return records


def split_pku_6_2_2(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    tr_b = set(SPLIT_6_2_2_TRAIN_BOARD_IDS)
    va_b = set(SPLIT_6_2_2_VAL_BOARD_IDS)
    te_b = set(SPLIT_6_2_2_TEST_BOARD_IDS)
    assert tr_b.isdisjoint(va_b) and tr_b.isdisjoint(te_b) and va_b.isdisjoint(te_b)

    all_b = {r["board_id"] for r in records}
    if all_b != (tr_b | va_b | te_b):
        raise RuntimeError(f"PKU 母板編號未完全覆蓋！實際={sorted(all_b)}")

    out: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for r in records:
        if r["board_id"] in tr_b:
            out["train"].append(r)
        elif r["board_id"] in va_b:
            out["val"].append(r)
        else:
            out["test"].append(r)
    for k in out:
        out[k].sort(key=lambda r: r["image_name"])
    return out


# ======================================================================
# 2. DsPCBSD+ 載入與多標籤類別均衡經驗回放抽樣（seed=42）
# ======================================================================
def load_dspcbsd_split_records(raw_dspcbsd_dir: Path, split: str, expected_count: int) -> list[dict[str, Any]]:
    img_dir = raw_dspcbsd_dir / "images" / split
    lbl_dir = raw_dspcbsd_dir / "labels" / split
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        raise FileNotFoundError(
            f"找不到 DsPCBSD+ 目錄：{img_dir} / {lbl_dir}（請先執行 python scripts/download_dspcbsd.py）"
        )

    img_files = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if len(img_files) != expected_count:
        raise RuntimeError(f"DsPCBSD+ {split} 張數不符！預期 {expected_count}，實得 {len(img_files)}")

    records: list[dict[str, Any]] = []
    for img_path in img_files:
        with Image.open(img_path) as im:
            iw, ih = im.size
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        boxes: list[dict[str, Any]] = []
        if lbl_path.is_file():
            for line in lbl_path.read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cid = int(float(parts[0]))
                if not (0 <= cid < DSPCBSD_9_NUM_CLASSES):
                    raise RuntimeError(f"DsPCBSD+ {lbl_path.name} 類別越界：{cid}")
                cx, cy, bw_n, bh_n = map(float, parts[1:5])
                bw = bw_n * iw
                bh = bh_n * ih
                x1 = max(0.0, min((cx - bw_n / 2.0) * iw, float(iw)))
                y1 = max(0.0, min((cy - bh_n / 2.0) * ih, float(ih)))
                bw = max(0.0, min(bw, float(iw) - x1))
                bh = max(0.0, min(bh, float(ih) - y1))
                if bw <= 0 or bh <= 0:
                    continue
                boxes.append(
                    {
                        "class_id": cid,
                        "class_name": DSPCBSD_9_CLASS_CODES[cid],
                        "bbox_xyxy": [x1, y1, x1 + bw, y1 + bh],
                        "bbox_xywh": [x1, y1, bw, bh],
                    }
                )
        cls_set = sorted({int(b["class_id"]) for b in boxes})
        records.append(
            {
                "stem": img_path.stem,
                "image_name": img_path.name,
                "image_path": img_path,
                "label_path": lbl_path if lbl_path.is_file() else None,
                "width": iw,
                "height": ih,
                "class_ids": cls_set,
                "boxes": boxes,
            }
        )
    print(f"[OK] 載入 DsPCBSD+ {split:<5}：{len(records):,} 張")
    return records


def sample_dspcbsd_class_balanced(
    records: list[dict[str, Any]],
    target_count: int,
    seed: int = DEFAULT_SPLIT_SEED,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """固定隨機種子之多標籤類別均衡分層抽樣（優先保障稀少類與 HB/CS/CFO/BMFO 獨有 4 類充分覆蓋）。"""
    if target_count >= len(records):
        selected = list(records)
    else:
        rng = random.Random(seed)
        n = len(records)

        # 建立每類對應的影像索引清單
        by_class: dict[int, list[int]] = {c: [] for c in range(DSPCBSD_9_NUM_CLASSES)}
        for idx, rec in enumerate(records):
            for cid in rec["class_ids"]:
                by_class[cid].append(idx)
        for cid in by_class:
            rng.shuffle(by_class[cid])

        selected_set: set[int] = set()
        sel_cls_img_counts: Counter[int] = Counter()

        # 階段 1：由最稀少類別開始，逐類確保達到基礎均衡配額（target_count // 9，或該類全收）
        per_class_floor = max(1, target_count // DSPCBSD_9_NUM_CLASSES)
        classes_by_rarity = sorted(range(DSPCBSD_9_NUM_CLASSES), key=lambda c: (len(by_class[c]), c))
        for cid in classes_by_rarity:
            if len(selected_set) >= target_count:
                break
            for idx in by_class[cid]:
                if sel_cls_img_counts[cid] >= per_class_floor or len(selected_set) >= target_count:
                    break
                if idx in selected_set:
                    continue
                selected_set.add(idx)
                for c_in in records[idx]["class_ids"]:
                    sel_cls_img_counts[c_in] += 1

        # 階段 2：剩餘名額採「當前最少覆蓋類別優先」輪詢補齊至精準 target_count
        pointers = {c: 0 for c in range(DSPCBSD_9_NUM_CLASSES)}
        while len(selected_set) < target_count:
            ordered_c = sorted(range(DSPCBSD_9_NUM_CLASSES), key=lambda c: (sel_cls_img_counts[c], c))
            added_any = False
            for cid in ordered_c:
                pool = by_class[cid]
                ptr = pointers[cid]
                while ptr < len(pool) and pool[ptr] in selected_set:
                    ptr += 1
                pointers[cid] = ptr
                if ptr < len(pool):
                    pick = pool[ptr]
                    pointers[cid] = ptr + 1
                    selected_set.add(pick)
                    for c_in in records[pick]["class_ids"]:
                        sel_cls_img_counts[c_in] += 1
                    added_any = True
                    break
            if not added_any:
                # 若所有有標註圖皆已選完，以剩餘背景圖補齊
                rem = [i for i in range(n) if i not in selected_set]
                rng.shuffle(rem)
                for pick in rem:
                    if len(selected_set) >= target_count:
                        break
                    selected_set.add(pick)
                break

        selected = [records[i] for i in sorted(selected_set)]

    def _cls_stats(recs: list[dict[str, Any]]) -> tuple[dict[str, int], dict[str, int]]:
        ic: Counter[str] = Counter()
        bc: Counter[str] = Counter()
        for r in recs:
            for c in r["class_ids"]:
                ic[DSPCBSD_9_CLASS_CODES[c]] += 1
            for b in r["boxes"]:
                bc[b["class_name"]] += 1
        return (
            {c: ic[c] for c in DSPCBSD_9_CLASS_CODES},
            {c: bc[c] for c in DSPCBSD_9_CLASS_CODES},
        )

    before_img, before_box = _cls_stats(records)
    after_img, after_box = _cls_stats(selected)
    for c in DSPCBSD_9_CLASS_CODES:
        assert after_img[c] > 0, f"均衡抽樣後類別 {c} 影像數為 0！"

    report = {
        "seed": seed,
        "pool_images": len(records),
        "sampled_images": len(selected),
        "before_class_image_counts": before_img,
        "after_class_image_counts": after_img,
        "before_class_box_counts": before_box,
        "after_class_box_counts": after_box,
    }
    return selected, report


# ======================================================================
# 3. 輸出混合 10 類 COCO（PKU 銅色化切片 + DsPCBSD+ 原圖，全域零重疊 image_id）
# ======================================================================
def export_mixed_10cls_coco_split(
    *,
    raw_pku_dir: Path,
    pku_split_records: list[dict[str, Any]],
    dspcbsd_sampled_records: list[dict[str, Any]],
    out_split_dir: Path,
    tile_cfg: TileConfig,
    seed: int,
    image_id_start: int,
    split_label: str,
    raw_rgb: bool = False,
) -> dict[str, Any]:
    if out_split_dir.exists():
        shutil.rmtree(out_split_dir)
    out_img_dir = out_split_dir / "images"
    out_img_dir.mkdir(parents=True, exist_ok=True)

    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": int(c["id"]) + 1, "name": str(c["code"])} for c in UNIFIED_10_CLASSES],
    }

    img_id = int(image_id_start)
    ann_id = 1
    cls_box_counter: Counter[str] = Counter()
    domain_img_counter: Counter[str] = Counter()
    domain_box_counter: Counter[str] = Counter()

    # --- (A) PKU 端：整張原圖 Otsu 銅色化 → 切片（與 prepare_dataset_6cls.py 完全相同之切塊抽樣規則）---
    rng = random.Random(seed)
    raw_pku_img_dir = raw_pku_dir / "images"
    pos_candidates: list[dict[str, Any]] = []
    bg_candidates: list[dict[str, Any]] = []
    pku_source_stems: set[str] = set()

    for rec in pku_split_records:
        pku_source_stems.add(rec["stem"])
        windows = compute_tile_grid(
            rec["width"], rec["height"], tile_size=tile_cfg.tile_size, overlap=tile_cfg.overlap
        )
        for win in windows:
            local_boxes = project_gt_boxes_to_tile(
                rec["boxes_10"],
                win,
                min_box_area=tile_cfg.min_box_area,
                min_visibility=tile_cfg.min_visibility,
            )
            entry = {"rec": rec, "window": win, "boxes": local_boxes}
            if local_boxes:
                pos_candidates.append(entry)
            else:
                bg_candidates.append(entry)

    n_bg_target = min(len(bg_candidates), int(round(len(pos_candidates) * tile_cfg.bg_tile_ratio)))
    rng.shuffle(bg_candidates)
    selected_bg = bg_candidates[:n_bg_target]
    selected_pku = pos_candidates + selected_bg
    selected_pku.sort(key=lambda e: (e["rec"]["image_name"], e["window"].tile_index))

    by_src_pku: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in selected_pku:
        by_src_pku[entry["rec"]["image_name"]].append(entry)

    for img_name in sorted(by_src_pku.keys()):
        entries = by_src_pku[img_name]
        with Image.open(raw_pku_img_dir / img_name) as im:
            rgb_full = im.convert("RGB")
        # 關鍵：一律在整張原圖層級先做 Otsu 銅色化再切塊，杜絕單塊 Otsu 門檻飄移
        pku_full = rgb_full if raw_rgb else recolor_copper_pil(rgb_full, copper_is_bright=True)

        for entry in entries:
            rec = entry["rec"]
            win = entry["window"]
            tile_fname = f"pku__{rec['stem']}__r{win.row:02d}_c{win.col:02d}_x{win.x1}_y{win.y1}.jpg"
            pku_full.crop((win.x1, win.y1, win.x2, win.y2)).save(
                out_img_dir / tile_fname, format="JPEG", quality=95
            )
            coco["images"].append(
                {
                    "id": img_id,
                    "file_name": f"images/{tile_fname}",
                    "width": win.width,
                    "height": win.height,
                    "domain": DOMAIN_PKU,
                    "source_image": rec["image_name"],
                    "board_id": rec["board_id"],
                    "tile_offset_xy": [win.x1, win.y1],
                }
            )
            domain_img_counter[DOMAIN_PKU] += 1
            for b in entry["boxes"]:
                x, y, bw, bh = (float(v) for v in b["bbox_xywh"])
                cid0 = int(b["class_id"])
                coco["annotations"].append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": cid0 + 1,
                        "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                        "area": round(bw * bh, 2),
                        "iscrowd": 0,
                    }
                )
                cls_box_counter[UNIFIED_10_CLASS_CODES[cid0]] += 1
                domain_box_counter[DOMAIN_PKU] += 1
                ann_id += 1
            img_id += 1

    # --- (B) DsPCBSD+ 端：維持原始裸銅 RGB（絕不重複銅色化）---
    for rec in sorted(dspcbsd_sampled_records, key=lambda r: r["image_name"]):
        dst_fname = f"dspcbsd__{rec['image_name']}"
        shutil.copy2(rec["image_path"], out_img_dir / dst_fname)
        coco["images"].append(
            {
                "id": img_id,
                "file_name": f"images/{dst_fname}",
                "width": rec["width"],
                "height": rec["height"],
                "domain": DOMAIN_DSPCBSD,
                "source_image": rec["image_name"],
            }
        )
        domain_img_counter[DOMAIN_DSPCBSD] += 1
        for b in rec["boxes"]:
            x, y, bw, bh = (float(v) for v in b["bbox_xywh"])
            cid0 = int(b["class_id"])
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cid0 + 1,
                    "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                    "area": round(bw * bh, 2),
                    "iscrowd": 0,
                }
            )
            cls_box_counter[UNIFIED_10_CLASS_CODES[cid0]] += 1
            domain_box_counter[DOMAIN_DSPCBSD] += 1
            ann_id += 1
        img_id += 1

    (out_split_dir / "_annotations.coco.json").write_text(json.dumps(coco, indent=2), encoding="utf-8")

    stats = {
        "split": split_label,
        "image_id_range": [int(image_id_start), img_id - 1],
        "total_images": len(coco["images"]),
        "total_boxes": len(coco["annotations"]),
        "domain_image_counts": dict(domain_img_counter),
        "domain_box_counts": dict(domain_box_counter),
        "pku_positive_tiles": len(pos_candidates),
        "pku_background_tiles_sampled": len(selected_bg),
        "class_box_counts": {c: cls_box_counter[c] for c in UNIFIED_10_CLASS_CODES},
        "pku_source_stems": sorted(pku_source_stems),
    }
    print(
        f"[OK] 混合 10 類 {split_label:<5} 完成：共 {stats['total_images']:,} 張 "
        f"(PKU={domain_img_counter[DOMAIN_PKU]:,} 銅色切片 + DsPCBSD+={domain_img_counter[DOMAIN_DSPCBSD]:,} 原圖)，"
        f"{stats['total_boxes']:,} 個框"
    )
    return stats


# ======================================================================
# 4. 輸出雙考場評測目錄（考場 A: PKU 6 類原圖｜考場 B: DsPCBSD+ 9 類原圖）
# ======================================================================
def export_exam_a_pku_6cls_dir(
    raw_pku_dir: Path,
    split_records: list[dict[str, Any]],
    out_dir: Path,
    split_title: str,
    raw_rgb: bool = False,
) -> dict[str, Any]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_img_dir = out_dir / "images"
    out_lbl_dir = out_dir / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    raw_img_dir = raw_pku_dir / "images"
    raw_ann_dir = raw_pku_dir / "annotations"

    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": int(c["id"]) + 1, "name": str(c["code"])} for c in EXAM_A_PKU6_CLASSES],
    }
    size_counter: Counter[str] = Counter()
    cls_box_counter: Counter[str] = Counter()
    cls_img_counter: Counter[str] = Counter()
    featured_by_class: dict[str, list[dict[str, Any]]] = {c: [] for c in EXAM_A_PKU6_CLASS_CODES}

    ann_id = 1
    for img_id, rec in enumerate(split_records, start=1):
        shutil.copy2(raw_img_dir / rec["image_name"], out_img_dir / rec["image_name"])
        shutil.copy2(raw_ann_dir / rec["xml_name"], out_lbl_dir / rec["xml_name"])
        size_counter[f"{rec['width']}x{rec['height']}"] += 1
        coco["images"].append(
            {
                "id": img_id,
                "file_name": f"images/{rec['image_name']}",
                "width": rec["width"],
                "height": rec["height"],
            }
        )
        seen_cls: set[str] = set()
        for b in rec["boxes_6"]:
            x, y, bw, bh = (float(v) for v in b["bbox_xywh"])
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": int(b["class_id"]) + 1,
                    "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                    "area": round(bw * bh, 2),
                    "iscrowd": 0,
                }
            )
            cname = str(b["class_name"])
            cls_box_counter[cname] += 1
            seen_cls.add(cname)
            ann_id += 1
        for cname in seen_cls:
            cls_img_counter[cname] += 1
            if len(featured_by_class[cname]) < 3:
                featured_by_class[cname].append(
                    {
                        "image_name": rec["image_name"],
                        "primary_class": rec["primary_class_6"],
                        "num_boxes": rec["num_boxes"],
                        "width": rec["width"],
                        "height": rec["height"],
                    }
                )

    (out_dir / "_annotations.coco.json").write_text(json.dumps(coco, indent=2), encoding="utf-8")
    yaml_lines = ["path: .", "val: images", f"nc: {len(EXAM_A_PKU6_CLASSES)}", "names:"]
    for c in EXAM_A_PKU6_CLASSES:
        yaml_lines.append(f"  {c['id']}: {c['code']}  # {c['en']} ({c['zh']})")
    (out_dir / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    info = {
        "dataset_name": f"Exam A: PKU-Market-PCB Full 6-Class{' Raw RGB' if raw_rgb else ''} ({split_title})",
        "label_format": "voc_xml",
        "num_images": len(split_records),
        "num_annotations": len(coco["annotations"]),
        "image_sizes": dict(size_counter.most_common()),
        "class_box_counts": {c: cls_box_counter[c] for c in EXAM_A_PKU6_CLASS_CODES},
        "class_image_counts": {c: cls_img_counter[c] for c in EXAM_A_PKU6_CLASS_CODES},
        "featured_samples": [item for c in EXAM_A_PKU6_CLASS_CODES for item in featured_by_class[c]],
    }
    (out_dir / "dataset_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] 考場 A ({split_title}) 完成：{len(split_records)} 張高清原圖、{len(coco['annotations'])} 個框")
    return info


def export_exam_b_dspcbsd_9cls_dir(
    val_records: list[dict[str, Any]],
    out_dir: Path,
) -> dict[str, Any]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_img_dir = out_dir / "images"
    out_lbl_dir = out_dir / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": int(c["id"]) + 1, "name": str(c["code"])} for c in DSPCBSD_9_CLASSES],
    }
    size_counter: Counter[str] = Counter()
    cls_box_counter: Counter[str] = Counter()
    cls_img_counter: Counter[str] = Counter()
    featured_by_class: dict[str, list[dict[str, Any]]] = {c: [] for c in DSPCBSD_9_CLASS_CODES}

    ann_id = 1
    for img_id, rec in enumerate(sorted(val_records, key=lambda r: r["image_name"]), start=1):
        shutil.copy2(rec["image_path"], out_img_dir / rec["image_name"])
        if rec["label_path"] is not None and rec["label_path"].is_file():
            shutil.copy2(rec["label_path"], out_lbl_dir / rec["label_path"].name)
        size_counter[f"{rec['width']}x{rec['height']}"] += 1
        coco["images"].append(
            {
                "id": img_id,
                "file_name": f"images/{rec['image_name']}",
                "width": rec["width"],
                "height": rec["height"],
            }
        )
        seen_cls: set[str] = set()
        for b in rec["boxes"]:
            x, y, bw, bh = (float(v) for v in b["bbox_xywh"])
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": int(b["class_id"]) + 1,
                    "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                    "area": round(bw * bh, 2),
                    "iscrowd": 0,
                }
            )
            cname = str(b["class_name"])
            cls_box_counter[cname] += 1
            seen_cls.add(cname)
            ann_id += 1
        for cname in seen_cls:
            cls_img_counter[cname] += 1
            if len(featured_by_class[cname]) < 3:
                featured_by_class[cname].append(
                    {
                        "image_name": rec["image_name"],
                        "num_boxes": len(rec["boxes"]),
                        "width": rec["width"],
                        "height": rec["height"],
                    }
                )

    (out_dir / "_annotations.coco.json").write_text(json.dumps(coco, indent=2), encoding="utf-8")
    yaml_lines = ["path: .", "val: images", f"nc: {len(DSPCBSD_9_CLASSES)}", "names:"]
    for c in DSPCBSD_9_CLASSES:
        yaml_lines.append(f"  {c['id']}: {c['code']}  # {c['en']} ({c['zh']})")
    (out_dir / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    info = {
        "dataset_name": "Exam B: DsPCBSD+ 9-Class Anti-Forgetting Validation (Full 2,051 images)",
        "label_format": "yolo_txt",
        "num_images": len(val_records),
        "num_boxes": len(coco["annotations"]),
        "image_sizes": dict(size_counter.most_common(10)),
        "class_box_counts": {c: cls_box_counter[c] for c in DSPCBSD_9_CLASS_CODES},
        "class_image_counts": {c: cls_img_counter[c] for c in DSPCBSD_9_CLASS_CODES},
        "featured_samples": [item for c in DSPCBSD_9_CLASS_CODES for item in featured_by_class[c]],
    }
    (out_dir / "dataset_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] 考場 B (DsPCBSD+ full val) 完成：{len(val_records):,} 張原圖、{len(coco['annotations']):,} 個框")
    return info


def pack_10cls_zip(prepared_dir: Path, zip_out: Path) -> Path:
    zip_out.parent.mkdir(parents=True, exist_ok=True)
    if zip_out.exists():
        zip_out.unlink()
    file_count = 0
    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in sorted(prepared_dir.rglob("*")):
            if fp.is_file():
                zf.write(fp, fp.relative_to(prepared_dir).as_posix())
                file_count += 1
    size_mb = zip_out.stat().st_size / (1024 * 1024)
    print(f"[OK] 統一 10 類回放資料包打包完成：{zip_out}（{file_count:,} 個檔案，{size_mb:.2f} MB）")
    return zip_out


def main(raw_rgb: bool = False) -> None:
    variant = "rawrgb" if raw_rgb else "copper"
    manifest_name = f"split_manifest_10cls_replay_{variant}.json"
    check_integrity = check_10cls_rawrgb_dataset_integrity if raw_rgb else check_10cls_replay_dataset_integrity
    parser = argparse.ArgumentParser(description="統一 10 類經驗回放資料集準備與打包腳本")
    parser.add_argument("--raw-pku-dir", type=Path, default=PROJECT_ROOT / "data" / "raw_pku_pcb")
    parser.add_argument("--raw-dspcbsd-dir", type=Path, default=PROJECT_ROOT / "data" / "raw_dspcbsd")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "splits" / manifest_name,
    )
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data" / f"prepared_10cls_replay_{variant}")
    parser.add_argument("--dspcbsd-train-target", type=int, default=REPLAY_DSPCBSD_TRAIN_TARGET)
    parser.add_argument("--dspcbsd-val-target", type=int, default=REPLAY_DSPCBSD_VAL_TARGET)
    parser.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)
    parser.add_argument("--overlap", type=float, default=DEFAULT_TILE_OVERLAP)
    parser.add_argument("--min-box-area", type=float, default=DEFAULT_MIN_BOX_AREA)
    parser.add_argument("--min-visibility", type=float, default=DEFAULT_MIN_VISIBILITY)
    parser.add_argument("--bg-tile-ratio", type=float, default=DEFAULT_BG_TILE_RATIO)
    parser.add_argument("--seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument("--pack-zip", type=Path, default=None, help="選用：輸出跨平台 .zip 壓縮檔路徑")
    parser.add_argument("--verify-only", action="store_true", help="僅對現有 --out-dir 執行 Preflight 零洩漏自檢")
    args = parser.parse_args()

    if args.verify_only:
        rep = check_integrity(args.out_dir, args.out_dir / manifest_name)
        print("[OK] --verify-only 自檢通過：", json.dumps(rep, indent=2, ensure_ascii=False))
        return

    tile_cfg = TileConfig(
        enabled=True,
        tile_size=args.tile_size,
        overlap=args.overlap,
        min_box_area=args.min_box_area,
        min_visibility=args.min_visibility,
        bg_tile_ratio=args.bg_tile_ratio,
    )

    print("=== [步驟 1/5] 載入乾淨 PKU 693 張與 DsPCBSD+ (8,208 train / 2,051 val) ===")
    pku_records = load_clean_pku_records(args.raw_pku_dir)
    pku_splits = split_pku_6_2_2(pku_records)

    ds_train_all = load_dspcbsd_split_records(args.raw_dspcbsd_dir, "train", DSPCBSD_EXPECTED_TRAIN_COUNT)
    ds_val_all = load_dspcbsd_split_records(args.raw_dspcbsd_dir, "val", DSPCBSD_EXPECTED_VAL_COUNT)

    print("\n=== [步驟 2/5] 執行 DsPCBSD+ 1:1 類別均衡經驗回放分層抽樣（seed=42） ===")
    ds_train_sampled, ds_train_sample_rep = sample_dspcbsd_class_balanced(
        ds_train_all, target_count=args.dspcbsd_train_target, seed=args.seed
    )
    ds_val_sampled, ds_val_sample_rep = sample_dspcbsd_class_balanced(
        ds_val_all, target_count=args.dspcbsd_val_target, seed=args.seed
    )
    print(f"  train 回放抽樣：{ds_train_sample_rep['sampled_images']:,}/{ds_train_sample_rep['pool_images']:,} | 各類圖數={ds_train_sample_rep['after_class_image_counts']}")
    print(f"  val   監控抽樣：{ds_val_sample_rep['sampled_images']:,}/{ds_val_sample_rep['pool_images']:,} | 各類圖數={ds_val_sample_rep['after_class_image_counts']}")

    print("\n=== [步驟 3/5] 合併產出統一 10 類混合訓練／驗證 COCO（train_mixed_coco） ===")
    mixed_root = args.out_dir / "train_mixed_coco"
    tr_mixed_stats = export_mixed_10cls_coco_split(
        raw_pku_dir=args.raw_pku_dir,
        pku_split_records=pku_splits["train"],
        dspcbsd_sampled_records=ds_train_sampled,
        out_split_dir=mixed_root / "train",
        tile_cfg=tile_cfg,
        seed=args.seed,
        image_id_start=TRAIN_IMAGE_ID_START,
        split_label="train",
        raw_rgb=raw_rgb,
    )
    va_mixed_stats = export_mixed_10cls_coco_split(
        raw_pku_dir=args.raw_pku_dir,
        pku_split_records=pku_splits["val"],
        dspcbsd_sampled_records=ds_val_sampled,
        out_split_dir=mixed_root / "valid",
        tile_cfg=tile_cfg,
        seed=args.seed + 1,
        image_id_start=VALID_IMAGE_ID_START,
        split_label="valid",
        raw_rgb=raw_rgb,
    )
    assert set(tr_mixed_stats["pku_source_stems"]).isdisjoint(set(va_mixed_stats["pku_source_stems"])), (
        "PKU 切片原圖洩漏！"
    )

    print("\n=== [步驟 4/5] 產出雙考場獨立評測目錄（考場 A: PKU 6類｜考場 B: DsPCBSD+ 9類） ===")
    export_exam_a_pku_6cls_dir(args.raw_pku_dir, pku_splits["val"], args.out_dir / "pku_full_val", "Validation Boards 08/11", raw_rgb)
    export_exam_a_pku_6cls_dir(args.raw_pku_dir, pku_splits["test"], args.out_dir / "pku_full_test", "Test Boards 07/12", raw_rgb)
    ds_full_val_info = export_exam_b_dspcbsd_9cls_dir(ds_val_all, args.out_dir / "dspcbsd_full_val")

    print(f"\n=== [步驟 5/5] 寫入 {manifest_name} 並執行 Preflight 零洩漏自檢 ===")

    def _pku_summary(recs: list[dict[str, Any]]) -> dict[str, Any]:
        ci = Counter(r["primary_class_6"] for r in recs)
        cb: Counter[str] = Counter()
        bi = Counter(r["board_id"] for r in recs)
        for r in recs:
            for c, n in r["class6_counts"].items():
                cb[c] += n
        return {
            "num_images": len(recs),
            "num_boxes": sum(r["num_boxes"] for r in recs),
            "class_image_counts": {c: ci[c] for c in EXAM_A_PKU6_CLASS_CODES},
            "class_box_counts": {c: cb[c] for c in EXAM_A_PKU6_CLASS_CODES},
            "board_image_counts": dict(sorted(bi.items())),
        }

    def _pku_strip(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "stem": r["stem"],
            "image_name": r["image_name"],
            "xml_name": r["xml_name"],
            "board_id": r["board_id"],
            "width": r["width"],
            "height": r["height"],
            "primary_class_6": r["primary_class_6"],
            "num_boxes": r["num_boxes"],
        }

    dataset_fields: dict[str, Any] = {
        "dataset": "Unified 10-Class PCB Replay Dataset (PKU 6/2/2 Otsu-Copper Tiles + DsPCBSD+ 1:1 Balanced Raw Replay)",
    }
    if raw_rgb:
        dataset_fields = {
            "dataset": "Unified 10-Class PCB Replay Dataset - Pure Raw RGB (PKU 6/2/2 Raw RGB Tiles + DsPCBSD+ 1:1 Balanced Raw Replay)",
            "experiment_variant": "pure_rgb_strong_color_domain_randomization",
            "pku_preprocess": PKU_MANIFEST_PREPROCESS_TAG,
            "dspcbsd_preprocess": "raw_rgb",
            "intended_train_aug_config": STRONG_COLOR_AUG_CONFIG,
        }

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        **dataset_fields,
        "classes": list(UNIFIED_10_CLASS_CODES),
        "exam_a_pku6_classes": list(EXAM_A_PKU6_CLASS_CODES),
        "exam_b_dspcbsd9_classes": list(DSPCBSD_9_CLASS_CODES),
        "seed": args.seed,
        "tile_config": tile_cfg.to_dict(),
        "pku_split_policy": "board_id_group_split_6_train_2_val_2_test",
        "pku_board_ids": {
            "train": list(SPLIT_6_2_2_TRAIN_BOARD_IDS),
            "val": list(SPLIT_6_2_2_VAL_BOARD_IDS),
            "test": list(SPLIT_6_2_2_TEST_BOARD_IDS),
        },
        "pku_summary": {k: _pku_summary(v) for k, v in pku_splits.items()},
        "pku_splits": {k: [_pku_strip(r) for r in v] for k, v in pku_splits.items()},
        "dspcbsd_replay_sampling": {
            "train": ds_train_sample_rep,
            "valid": ds_val_sample_rep,
        },
        "mixed_coco_stats": {
            "train": {k: v for k, v in tr_mixed_stats.items() if k != "pku_source_stems"},
            "valid": {k: v for k, v in va_mixed_stats.items() if k != "pku_source_stems"},
        },
        "dspcbsd_full_val_summary": {
            "num_images": ds_full_val_info["num_images"],
            "num_boxes": ds_full_val_info["num_boxes"],
            "class_box_counts": ds_full_val_info["class_box_counts"],
        },
    }

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False)
    args.manifest.write_text(manifest_text, encoding="utf-8")
    out_manifest = args.out_dir / manifest_name
    out_manifest.write_text(manifest_text, encoding="utf-8")
    print(f"[OK] 已寫入並同步 {manifest_name} 至：{out_manifest}")

    # 自動呼叫 10 類 Preflight 驗證零洩漏與檔案一致性
    check_integrity(args.out_dir, out_manifest)
    print("[OK] 10 類多域資料集零洩漏與完整性自檢 100% 通過！")

    if args.pack_zip is not None:
        pack_10cls_zip(args.out_dir, args.pack_zip)

    print("\n[ALL DONE] 統一 10 類經驗回放資料集準備全部完成！")


if __name__ == "__main__":
    main()
