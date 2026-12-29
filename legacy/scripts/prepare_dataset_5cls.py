"""PKU-Market-PCB 外部 5 類（6 / 2 / 2 母板三向 Group Split）資料集準備腳本（組長本機專用）。

======================================================================
【檔案職責】
本腳本專為外部 5 類實驗（現行實驗 1 Zero-shot 純推論評測集，以及留存備查之早期外部 5 類微調）
一次性產出乾淨、零洩漏之雙版本（原圖 RGB 版 ＋ Otsu 銅色化版）資料集，確保使用完全相同的
母板切分、切片視窗與背景負樣本抽樣名單（唯一差異只有像素色調）：

1. **嚴格篩選外部 5 類乾淨原圖（578 張）**：
   - 來源：`data/raw_pku_pcb/`（693 張乾淨原圖與 VOC XML，已排除 `rotation/` 與 `PCB_USED/`）。
   - 排除 PKU 獨有類別 `missing_hole`（115 張），僅保留與 DsPCBSD+ 共同的 5 類：
     `0: SH (short)`, `1: SP (spur)`, `2: SC (spurious_copper)`, `3: OP (open_circuit)`, `4: MB (mouse_bite)`。
   - 斷言總數 == 578 張、100% 標註框皆屬於上述 5 類。

2. **6 / 2 / 2 母板編號三向 Group Split（零母板背景洩漏、零偷看 test）**：
   - `train`（6 塊母板：`01, 04, 05, 06, 09, 10` → 378 張原圖）：供早期外部 5 類微調訓練留存使用。
   - `val`  （2 塊未見母板：`08, 11` → 100 張原圖，5 類各精準 20 張）：供早期外部 5 類微調 Early Stopping 與 F1 Sweep 鎖定 `best_conf`。
   - `test` （2 塊完全未見母板：`07, 12` → 100 張原圖，5 類各精準 20 張）：實驗 1（外部 5 類 Zero-shot）與早期 5 類微調共同考場。
   - 強制斷言 `train_boards ∩ val_boards = ∅`、`train_boards ∩ test_boards = ∅`、`val_boards ∩ test_boards = ∅`。

3. **雙版本同步切片（唯一變因 = 是否先做整張原圖 Otsu 銅色化）**：
   - 先於固定種子（`seed=42`）選定 `train` 與 `val` 的每張正樣本切片＋抽樣背景切片清單；
   - 接著對同一份切片清單分別從「原圖 RGB」與「整張原圖先經 `core.copperize.recolor_copper_pil()` 銅色化後」
     裁切並輸出至：
     * `data/prepared_pku_5cls/tiles_coco_raw/{train,valid}/`（早期外部 5 類原圖微調用）
     * `data/prepared_pku_5cls/tiles_coco_copper/{train,valid}/`（早期外部 5 類銅色化微調用）
   - 兩個版本的 `_annotations.coco.json`、切片檔名與標註框座標 **逐位元 100% 完全一致**！

4. **輸出原始高清驗證／測試集（供原圖層級評測）**：
   - `data/prepared_pku_5cls/full_val/`（2 塊母板 `08, 11`，100 張原圖 + VOC XML + COCO GT + `data.yaml`）
   - `data/prepared_pku_5cls/full_test/`（2 塊母板 `07, 12`，100 張原圖 + VOC XML + COCO GT + `data.yaml`）
   - 同步寫入不可變 `data/splits/split_manifest_5cls.json` 與 `data/prepared_pku_5cls/split_manifest_5cls.json`。

5. **視覺預覽與跨平台資料包打包**：
   - 自動產出 5 張（覆蓋 5 類與不同母板）之「原圖 vs Otsu 銅色化」並列預覽圖（支援繁體中文標題）。
   - 支援 `--pack-zip`（向下相容 `--pack-drive-zip`）打包 `data/pku_5cls_6_2_2_dataset.zip`（跨 Colab / Kaggle / 本機共用，自動略過預覽圖）。

【相依關係】
- 上游依賴：`core/constants.py`、`core/tiling.py`、`core/copperize.py`、`core/plot_utils.py`、`models/rfdetr_9cls_zeroshot/constants.py`、`data/raw_pku_pcb/`。
- 下游產出：`data/prepared_pku_5cls/` 與 `data/splits/split_manifest_5cls.json`。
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_ROOT = PROJECT_ROOT / "PCB_Project"  # 根目錄 models/ 已無 rfdetr_9cls_zeroshot，改用代跑包內的 core/ 與 models/
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from core.constants import (  # noqa: E402
    DEFAULT_BG_TILE_RATIO,
    DEFAULT_MIN_BOX_AREA,
    DEFAULT_MIN_VISIBILITY,
    DEFAULT_SPLIT_SEED,
    DEFAULT_TILE_OVERLAP,
    DEFAULT_TILE_SIZE,
    EXCLUDED_DIR_NAMES,
    SPLIT_6_2_2_TEST_BOARD_IDS,
    SPLIT_6_2_2_TRAIN_BOARD_IDS,
    SPLIT_6_2_2_VAL_BOARD_IDS,
)
from core.copperize import recolor_copper_pil  # noqa: E402
from core.plot_utils import configure_cjk_font  # noqa: E402
from core.tiling import (  # noqa: E402
    TileConfig,
    compute_tile_grid,
    project_gt_boxes_to_tile,
)
from models.rfdetr_9cls_zeroshot.constants import (  # noqa: E402
    PKU5_CLASS_CODES,
    PKU5_CLASSES,
    PKU5_EXCLUDED_XML_NAMES,
    PKU5_EXPECTED_RAW_IMAGE_COUNT,
    PKU5_XML_NAME_TO_ID,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_voc_xml_5cls(xml_path: Path, img_w: int, img_h: int) -> tuple[list[dict[str, Any]], bool]:
    """解析 VOC XML；若該圖屬於排除類別（missing_hole），回傳 `([], True)` 以便過濾。"""
    root = ET.parse(xml_path).getroot()
    boxes: list[dict[str, Any]] = []
    has_excluded = False

    for obj in root.findall("object"):
        raw_name = (obj.findtext("name") or "").strip().lower()
        if raw_name in PKU5_EXCLUDED_XML_NAMES:
            has_excluded = True
            continue
        if raw_name not in PKU5_XML_NAME_TO_ID:
            raise RuntimeError(f"XML {xml_path.name} 包含未知類別：{raw_name}")
        cid = PKU5_XML_NAME_TO_ID[raw_name]
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        x1 = max(0.0, min(float(bnd.findtext("xmin", "0")), float(img_w)))
        y1 = max(0.0, min(float(bnd.findtext("ymin", "0")), float(img_h)))
        x2 = max(0.0, min(float(bnd.findtext("xmax", "0")), float(img_w)))
        y2 = max(0.0, min(float(bnd.findtext("ymax", "0")), float(img_h)))
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append(
            {
                "class_id": cid,
                "class_name": PKU5_CLASSES[cid]["code"],
                "bbox_xyxy": [x1, y1, x2, y2],
                "bbox_xywh": [x1, y1, x2 - x1, y2 - y1],
            }
        )

    if has_excluded and boxes:
        raise RuntimeError(f"影像 {xml_path.name} 同時混有排除類別與目標 5 類，請人工檢查！")
    return boxes, has_excluded


def load_clean_5cls_records(raw_dir: Path) -> list[dict[str, Any]]:
    """載入並驗證 PKU-Market-PCB 乾淨外部 5 類原圖（預期 578 張）。"""
    img_dir = raw_dir / "images"
    ann_dir = raw_dir / "annotations"
    if not img_dir.is_dir() or not ann_dir.is_dir():
        raise FileNotFoundError(
            f"找不到乾淨原圖目錄：{raw_dir}（請先執行 python scripts/download_pku_pcb.py）"
        )

    img_files = sorted(
        p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    for p in img_files:
        low = p.name.lower()
        for ex in EXCLUDED_DIR_NAMES:
            if ex in low:
                raise RuntimeError(f"防洩漏檢查失敗！偵測到禁用檔名：{p.name}")

    records: list[dict[str, Any]] = []
    skipped_excluded = 0
    for img_path in img_files:
        xml_path = ann_dir / f"{img_path.stem}.xml"
        if not xml_path.exists():
            raise FileNotFoundError(f"影像 {img_path.name} 缺少對應 XML：{xml_path}")
        with Image.open(img_path) as im:
            iw, ih = im.size
        boxes, is_excluded = parse_voc_xml_5cls(xml_path, iw, ih)
        if is_excluded:
            skipped_excluded += 1
            continue
        if not boxes:
            raise RuntimeError(f"影像 {img_path.name} 無任何有效 5 類標註框！")

        board_id = img_path.stem.split("_")[0]
        cls_counts = Counter(b["class_name"] for b in boxes)
        primary_class = cls_counts.most_common(1)[0][0]
        records.append(
            {
                "stem": img_path.stem,
                "image_name": img_path.name,
                "xml_name": xml_path.name,
                "board_id": board_id,
                "width": iw,
                "height": ih,
                "primary_class": primary_class,
                "num_boxes": len(boxes),
                "class_counts": dict(cls_counts),
                "boxes": boxes,
            }
        )

    if len(records) != PKU5_EXPECTED_RAW_IMAGE_COUNT:
        raise RuntimeError(
            f"外部 5 類乾淨原圖數不符！預期 {PKU5_EXPECTED_RAW_IMAGE_COUNT} 張，實得 {len(records)} 張（排除 {skipped_excluded} 張）。"
        )
    print(f"[OK] 載入外部 5 類乾淨原圖：{len(records)} 張（已排除 missing_hole 共 {skipped_excluded} 張）")
    return records


def build_6_2_2_board_split(
    records: list[dict[str, Any]],
    manifest_path: Path,
    tile_cfg: TileConfig,
    train_boards: tuple[str, ...] = SPLIT_6_2_2_TRAIN_BOARD_IDS,
    val_boards: tuple[str, ...] = SPLIT_6_2_2_VAL_BOARD_IDS,
    test_boards: tuple[str, ...] = SPLIT_6_2_2_TEST_BOARD_IDS,
    seed: int = DEFAULT_SPLIT_SEED,
) -> dict[str, Any]:
    """依母板編號執行 6 / 2 / 2 三向 Group Split，強制斷言三者零母板與零原圖重疊。"""
    tr_set, va_set, te_set = set(train_boards), set(val_boards), set(test_boards)
    assert tr_set.isdisjoint(va_set), f"train 與 val 共享母板：{tr_set & va_set}"
    assert tr_set.isdisjoint(te_set), f"train 與 test 共享母板：{tr_set & te_set}"
    assert va_set.isdisjoint(te_set), f"val 與 test 共享母板：{va_set & te_set}"

    all_boards = {r["board_id"] for r in records}
    covered = tr_set | va_set | te_set
    if all_boards != covered:
        raise RuntimeError(f"母板分配未完整覆蓋 10 塊母板！實際={sorted(all_boards)}，指定={sorted(covered)}")

    splits_map: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for r in records:
        bid = r["board_id"]
        if bid in tr_set:
            splits_map["train"].append(r)
        elif bid in va_set:
            splits_map["val"].append(r)
        else:
            splits_map["test"].append(r)

    for k in splits_map:
        splits_map[k].sort(key=lambda r: r["image_name"])

    def _summarize(recs: list[dict[str, Any]]) -> dict[str, Any]:
        cls_img = Counter(r["primary_class"] for r in recs)
        cls_box: Counter[str] = Counter()
        board_cnt = Counter(r["board_id"] for r in recs)
        for r in recs:
            for c, n in r["class_counts"].items():
                cls_box[c] += n
        return {
            "num_images": len(recs),
            "num_boxes": sum(r["num_boxes"] for r in recs),
            "class_image_counts": {c: cls_img[c] for c in PKU5_CLASS_CODES},
            "class_box_counts": {c: cls_box[c] for c in PKU5_CLASS_CODES},
            "board_image_counts": dict(sorted(board_cnt.items())),
        }

    def _strip(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "stem": r["stem"],
            "image_name": r["image_name"],
            "xml_name": r["xml_name"],
            "board_id": r["board_id"],
            "width": r["width"],
            "height": r["height"],
            "primary_class": r["primary_class"],
            "num_boxes": r["num_boxes"],
        }

    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": "PKU-Market-PCB External 5-Class (excluding missing_hole, rotation, PCB_USED)",
        "total_images": PKU5_EXPECTED_RAW_IMAGE_COUNT,
        "split_policy": "board_id_group_split_6_train_2_val_2_test",
        "train_board_ids": sorted(tr_set),
        "val_board_ids": sorted(va_set),
        "test_board_ids": sorted(te_set),
        "seed": seed,
        "classes": list(PKU5_CLASS_CODES),
        "tile_config": tile_cfg.to_dict(),
        "summary": {k: _summarize(v) for k, v in splits_map.items()},
        "splits": {k: [_strip(r) for r in v] for k, v in splits_map.items()},
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def export_dual_tiled_coco_split(
    raw_dir: Path,
    split_records: list[dict[str, Any]],
    out_raw_split_dir: Path,
    out_copper_split_dir: Path,
    tile_cfg: TileConfig,
    seed: int,
    split_label: str,
) -> dict[str, Any]:
    """同步產出「原圖 RGB 切片」與「整張原圖 Otsu 銅色化切片」，確保兩者切片清單與標註 100% 相同。"""
    for d in (out_raw_split_dir, out_copper_split_dir):
        if d.exists():
            shutil.rmtree(d)
        (d / "images").mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    raw_img_dir = raw_dir / "images"

    pos_candidates: list[dict[str, Any]] = []
    bg_candidates: list[dict[str, Any]] = []
    source_stems: set[str] = set()

    for rec in split_records:
        source_stems.add(rec["stem"])
        windows = compute_tile_grid(
            rec["width"], rec["height"], tile_size=tile_cfg.tile_size, overlap=tile_cfg.overlap
        )
        for win in windows:
            local_boxes = project_gt_boxes_to_tile(
                rec["boxes"],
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

    selected_all = pos_candidates + selected_bg
    selected_all.sort(key=lambda e: (e["rec"]["image_name"], e["window"].tile_index))

    by_src_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in selected_all:
        by_src_image[entry["rec"]["image_name"]].append(entry)

    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": c["id"] + 1, "name": c["code"]} for c in PKU5_CLASSES],
    }
    cls_box_counter: Counter[str] = Counter()
    img_id = 1
    ann_id = 1

    for img_name in sorted(by_src_image.keys()):
        entries = by_src_image[img_name]
        with Image.open(raw_img_dir / img_name) as im:
            rgb_full = im.convert("RGB")
        # 關鍵：一律在「整張高清原圖層級」完成 Otsu 銅色化，再依相同視窗切塊，杜絕單塊 Otsu 門檻飄移
        copper_full = recolor_copper_pil(rgb_full, copper_is_bright=True)

        for entry in entries:
            rec = entry["rec"]
            win = entry["window"]
            tile_fname = f"{rec['stem']}__r{win.row:02d}_c{win.col:02d}_x{win.x1}_y{win.y1}.jpg"
            crop_box = (win.x1, win.y1, win.x2, win.y2)

            rgb_full.crop(crop_box).save(out_raw_split_dir / "images" / tile_fname, format="JPEG", quality=95)
            copper_full.crop(crop_box).save(out_copper_split_dir / "images" / tile_fname, format="JPEG", quality=95)

            coco["images"].append(
                {
                    "id": img_id,
                    "file_name": f"images/{tile_fname}",
                    "width": win.width,
                    "height": win.height,
                    "source_image": rec["image_name"],
                    "tile_offset_xy": [win.x1, win.y1],
                }
            )
            for box in entry["boxes"]:
                x, y, bw, bh = (float(v) for v in box["bbox_xywh"])
                coco["annotations"].append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": int(box["class_id"]) + 1,
                        "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                        "area": round(bw * bh, 2),
                        "iscrowd": 0,
                    }
                )
                cls_box_counter[PKU5_CLASS_CODES[int(box["class_id"])]] += 1
                ann_id += 1
            img_id += 1

    coco_text = json.dumps(coco, indent=2)
    (out_raw_split_dir / "_annotations.coco.json").write_text(coco_text, encoding="utf-8")
    (out_copper_split_dir / "_annotations.coco.json").write_text(coco_text, encoding="utf-8")

    stats = {
        "split": split_label,
        "source_full_images": len(source_stems),
        "positive_tiles": len(pos_candidates),
        "background_tiles_sampled": len(selected_bg),
        "background_tiles_total_available": len(bg_candidates),
        "total_tiles": len(coco["images"]),
        "total_tile_boxes": len(coco["annotations"]),
        "class_tile_box_counts": {c: cls_box_counter[c] for c in PKU5_CLASS_CODES},
        "source_stems": sorted(source_stems),
    }
    print(
        f"[OK] 雙版本切片 {split_label:<5} 完成：{stats['source_full_images']} 張原圖 -> "
        f"{stats['total_tiles']} 切片（正樣本 {stats['positive_tiles']} + 背景 {stats['background_tiles_sampled']}），"
        f"{stats['total_tile_boxes']} 個切片框（原圖版 & 銅色化版 100% 同步）"
    )
    return stats


def export_full_eval_split(
    raw_dir: Path,
    split_records: list[dict[str, Any]],
    out_dir: Path,
    split_title: str,
) -> dict[str, Any]:
    """輸出原始高清大圖驗證／測試集（images/ + VOC XML labels/ + 原圖 COCO GT + data.yaml + dataset_info.json）。"""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_img_dir = out_dir / "images"
    out_lbl_dir = out_dir / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    raw_img_dir = raw_dir / "images"
    raw_ann_dir = raw_dir / "annotations"

    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": c["id"] + 1, "name": c["code"]} for c in PKU5_CLASSES],
    }
    size_counter: Counter[str] = Counter()
    cls_box_counter: Counter[str] = Counter()
    cls_img_counter: Counter[str] = Counter()
    featured_by_class: dict[str, list[dict[str, Any]]] = {c: [] for c in PKU5_CLASS_CODES}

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
            cname = b["class_name"]
            cls_box_counter[cname] += 1
            seen_cls.add(cname)
            ann_id += 1
        for cname in seen_cls:
            cls_img_counter[cname] += 1
            if len(featured_by_class[cname]) < 3:
                featured_by_class[cname].append(
                    {
                        "image_name": rec["image_name"],
                        "primary_class": rec["primary_class"],
                        "num_boxes": rec["num_boxes"],
                        "width": rec["width"],
                        "height": rec["height"],
                    }
                )

    (out_dir / "_annotations.coco.json").write_text(json.dumps(coco, indent=2), encoding="utf-8")

    yaml_lines = ["path: .", "val: images", f"nc: {len(PKU5_CLASSES)}", "names:"]
    for c in PKU5_CLASSES:
        yaml_lines.append(f"  {c['id']}: {c['code']}  # {c['en']} ({c['zh']})")
    (out_dir / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    dataset_info = {
        "dataset_name": f"PKU-Market-PCB External 5-Class ({split_title})",
        "label_format": "voc_xml",
        "num_images": len(split_records),
        "num_annotations": len(coco["annotations"]),
        "image_sizes": dict(size_counter.most_common()),
        "class_box_counts": {c: cls_box_counter[c] for c in PKU5_CLASS_CODES},
        "class_image_counts": {c: cls_img_counter[c] for c in PKU5_CLASS_CODES},
        "featured_samples": [item for c in PKU5_CLASS_CODES for item in featured_by_class[c]],
    }
    (out_dir / "dataset_info.json").write_text(
        json.dumps(dataset_info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[OK] {split_title} 完成：{len(split_records)} 張高清原圖、{len(coco['annotations'])} 個原圖 GT 框")
    return dataset_info


def generate_copperize_preview(
    raw_dir: Path,
    records: list[dict[str, Any]],
    out_png: Path,
) -> Path:
    """從不同母板與 5 類各抽 1 張原圖，產出「原圖 vs Otsu 銅色化（全圖＋局部 640×640 瑕疵放大）」預覽圖。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    font_name = configure_cjk_font()
    raw_img_dir = raw_dir / "images"

    # 挑選 5 張涵蓋不同母板（包含 test 母板 07/12 與 train 母板）與 5 類瑕疵的代表樣本
    preferred_boards = ["07", "12", "01", "08", "04"]
    chosen: list[dict[str, Any]] = []
    for cls_code, pref_b in zip(PKU5_CLASS_CODES, preferred_boards):
        cand = next(
            (r for r in records if r["primary_class"] == cls_code and r["board_id"] == pref_b),
            None,
        )
        if cand is None:
            cand = next(r for r in records if r["primary_class"] == cls_code)
        chosen.append(cand)

    fig, axes = plt.subplots(len(chosen), 4, figsize=(18.0, 4.1 * len(chosen)))
    col_titles = [
        "原始高清大圖（縮放預覽）",
        "Otsu 銅色化大圖（僅改色調）",
        "局部 640×640 原圖切片（含瑕疵）",
        "局部 640×640 銅色化切片（含瑕疵）",
    ]
    for ri, rec in enumerate(chosen):
        with Image.open(raw_img_dir / rec["image_name"]) as im:
            rgb_full = im.convert("RGB")
        copper_full = recolor_copper_pil(rgb_full, copper_is_bright=True)

        # 以第 1 個瑕疵框為中心裁一塊 640×640 局部切片方便肉眼檢視細銅線與瑕疵邊緣自然度
        bx1, by1, bx2, by2 = rec["boxes"][0]["bbox_xyxy"]
        cx, cy = int((bx1 + bx2) / 2), int((by1 + by2) / 2)
        x0 = max(0, min(cx - 320, rec["width"] - 640))
        y0 = max(0, min(cy - 320, rec["height"] - 640))
        crop_box = (x0, y0, min(rec["width"], x0 + 640), min(rec["height"], y0 + 640))

        rgb_crop = rgb_full.crop(crop_box)
        cop_crop = copper_full.crop(crop_box)

        # 全圖縮小以加速繪製且不失視覺檢視清晰度
        rgb_thumb = rgb_full.copy()
        rgb_thumb.thumbnail((800, 800), Image.LANCZOS)
        cop_thumb = copper_full.copy()
        cop_thumb.thumbnail((800, 800), Image.LANCZOS)

        imgs = [rgb_thumb, cop_thumb, rgb_crop, cop_crop]
        for ci, panel_im in enumerate(imgs):
            ax = axes[ri, ci]
            ax.imshow(panel_im)
            title = col_titles[ci] if ri == 0 else ""
            if ci == 0:
                row_tag = f"{rec['image_name']}（母板 {rec['board_id']}｜{rec['primary_class']}）"
                title = f"{title}\n{row_tag}" if title else row_tag
            ax.set_title(title, fontsize=10.5, fontweight="bold")
            ax.axis("off")

    fig.suptitle(
        "PKU-Market-PCB 外部 5 類：Otsu 銅色化前處理視覺確認（全圖全局 Otsu ＋ 640×640 局部細節對照）",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] Otsu 銅色化視覺確認對照圖已儲存：{out_png}（字型：{font_name}）")
    return out_png


def pack_5cls_dataset_zip(prepared_dir: Path, zip_out: Path) -> Path:
    """打包 data/prepared_pku_5cls/ 成跨平台（Colab / Kaggle / 本機）共用資料集 zip。"""
    zip_out.parent.mkdir(parents=True, exist_ok=True)
    if zip_out.exists():
        zip_out.unlink()
    file_count = 0
    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in sorted(prepared_dir.rglob("*")):
            if not fp.is_file() or fp.name == "copperize_preview.png":
                continue
            zf.write(fp, fp.relative_to(prepared_dir).as_posix())
            file_count += 1
    size_mb = zip_out.stat().st_size / (1024 * 1024)
    print(f"[OK] 外部 5 類 6/2/2 資料集打包完成：{zip_out}（{file_count} 個檔案，{size_mb:.2f} MB）")
    return zip_out


def main() -> None:
    parser = argparse.ArgumentParser(description="PKU-Market-PCB 外部 5 類（6/2/2 母板）雙版本資料集準備腳本")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data" / "raw_pku_pcb")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "splits" / "split_manifest_5cls.json",
    )
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data" / "prepared_pku_5cls")
    parser.add_argument(
        "--preview-out",
        type=Path,
        default=PROJECT_ROOT / "data" / "prepared_pku_5cls" / "copperize_preview.png",
    )
    parser.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)
    parser.add_argument("--overlap", type=float, default=DEFAULT_TILE_OVERLAP)
    parser.add_argument("--min-box-area", type=float, default=DEFAULT_MIN_BOX_AREA)
    parser.add_argument("--min-visibility", type=float, default=DEFAULT_MIN_VISIBILITY)
    parser.add_argument("--bg-tile-ratio", type=float, default=DEFAULT_BG_TILE_RATIO)
    parser.add_argument("--seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument("--preview-only", action="store_true", help="僅產出 Otsu 銅色化視覺確認圖")
    parser.add_argument(
        "--pack-zip",
        "--pack-drive-zip",
        dest="pack_zip",
        action="store_true",
        help="打包 data/pku_5cls_6_2_2_dataset.zip（跨 Colab / Kaggle / 本機共用）",
    )
    args = parser.parse_args()

    tile_cfg = TileConfig(
        enabled=True,
        tile_size=args.tile_size,
        overlap=args.overlap,
        min_box_area=args.min_box_area,
        min_visibility=args.min_visibility,
        bg_tile_ratio=args.bg_tile_ratio,
    )

    records = load_clean_5cls_records(args.raw_dir)
    generate_copperize_preview(args.raw_dir, records, args.preview_out)
    if args.preview_only:
        return

    print("\n=== [步驟 1/3] 執行外部 5 類 6/2/2 母板編號三向 Group Split ===")
    by_name = {r["image_name"]: r for r in records}
    manifest = build_6_2_2_board_split(records, args.manifest, tile_cfg, seed=args.seed)
    train_records = [by_name[x["image_name"]] for x in manifest["splits"]["train"]]
    val_records = [by_name[x["image_name"]] for x in manifest["splits"]["val"]]
    test_records = [by_name[x["image_name"]] for x in manifest["splits"]["test"]]
    print(
        f"[OK] 6/2/2 切分完成：train={len(train_records)} 張 ({manifest['summary']['train']['num_boxes']} 框) | "
        f"val={len(val_records)} 張 ({manifest['summary']['val']['num_boxes']} 框) | "
        f"test={len(test_records)} 張 ({manifest['summary']['test']['num_boxes']} 框) | 母板零重疊"
    )

    print("\n=== [步驟 2/3] 同步產出雙版本切片 COCO（tiles_coco_raw & tiles_coco_copper） ===")
    raw_tiles_root = args.out_dir / "tiles_coco_raw"
    cop_tiles_root = args.out_dir / "tiles_coco_copper"
    tr_stats = export_dual_tiled_coco_split(
        args.raw_dir, train_records, raw_tiles_root / "train", cop_tiles_root / "train",
        tile_cfg, seed=args.seed, split_label="train",
    )
    va_stats = export_dual_tiled_coco_split(
        args.raw_dir, val_records, raw_tiles_root / "valid", cop_tiles_root / "valid",
        tile_cfg, seed=args.seed + 1, split_label="valid",
    )
    assert set(tr_stats["source_stems"]).isdisjoint(set(va_stats["source_stems"])), (
        "切片洩漏：train 與 valid 共享原圖！"
    )

    print("\n=== [步驟 3/3] 產出原始高清 full_val/（母板 08,11）與 full_test/（母板 07,12） ===")
    export_full_eval_split(args.raw_dir, val_records, args.out_dir / "full_val", "Validation Boards 08/11")
    export_full_eval_split(args.raw_dir, test_records, args.out_dir / "full_test", "Test Boards 07/12")

    manifest["tile_stats"] = {
        "train": {k: v for k, v in tr_stats.items() if k != "source_stems"},
        "valid": {k: v for k, v in va_stats.items() if k != "source_stems"},
    }
    args.manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.copy2(args.manifest, args.out_dir / "split_manifest_5cls.json")
    print(f"[OK] 已寫入並同步 split_manifest_5cls.json 至：{args.out_dir / 'split_manifest_5cls.json'}")

    if args.pack_zip:
        pack_5cls_dataset_zip(args.out_dir, PROJECT_ROOT / "data" / "pku_5cls_6_2_2_dataset.zip")

    print("\n[ALL DONE] 外部 5 類 6/2/2 雙版本資料集準備全部完成！")


if __name__ == "__main__":
    main()
