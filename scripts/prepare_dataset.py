"""[歷史留存：早期 8/2 切分] PKU-Market-PCB 原圖層級固定切分 ＋ 離線高清大圖切片產出腳本（組長本機專用；現行 6/2/2 切分請改用 `scripts/prepare_dataset_6cls.py`）。

======================================================================
【檔案職責】
本腳本嚴格遵守「先原圖切分、後切片」的零資料洩漏鐵律，於組長本機一次性產出全團隊共用的標準資料集：
1. 步驟 1 — 原始 693 張高清大圖 **母板編號 Group Split（8 塊母板 train / 2 塊完全未見母板 val）**：
   - 依 PKU-Market-PCB 檔名前兩碼母板編號（`01, 04, 05, 06, 07, 08, 09, 10, 11, 12`）整塊切分，
     預設 `val` 使用兩塊完全未見母板（`07`, `12`：120 張原圖、603 個框，6 類各精準 20 張），
     其餘 8 塊母板全部歸入 `train`（573 張原圖、2,350 個框）。
   - 輸出不可變切分清單 `data/splits/split_manifest.json`。
   - 強制斷言 `train_images ∩ val_images = ∅` 且 **`train_boards ∩ val_boards = ∅`**（0 共享母板背景、0 同位置瑕疵重疊），
     總數 == 693，嚴格排除 `rotation` 與 `PCB_USED`。
2. 步驟 2 — 呼叫 `core/tiling.py` 產出離線切片訓練集與驗證集（RF-DETR COCO 格式）：
   - 輸出至 `data/prepared_pku_pcb/tiles_coco/{train,valid}/`（含 `_annotations.coco.json` 與 `images/`）。
   - `train` 與 `valid` 保留全部含瑕疵切片，並依 `bg_tile_ratio` 固定種子抽樣無瑕疵背景切片。
   - 強制斷言兩個切片資料集之間絕無任何共享來源原圖。
3. 步驟 3 — 產出原始高清大圖驗證集 `data/prepared_pku_pcb/full_val/`：
   - 內含 2 塊未見母板之 120 張原始高清 `images/`、對應 VOC XML `labels/`、原圖 `_annotations.coco.json`、
     相對路徑 `data.yaml` 與含 6 類精選範例之 `dataset_info.json`（對齊 `core/evaluator.py` 與 `BUNDLE_SPEC.md`）。
4. 步驟 4 — （選用 `--pack-zip`）將 `data/prepared_pku_pcb/` 打包成 `data/pku_6cls_8_2_dataset.zip`（跨 Colab / Kaggle / 本機共用）。

【相依關係】
- 上游依賴：`core/constants.py`、`core/tiling.py`、`data/raw_pku_pcb/`、`PIL.Image`（免 PyTorch）。
- 下游產出：`data/splits/split_manifest.json` 與 `data/prepared_pku_pcb/`（供訓練與原圖評估使用）。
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
    build_class_schema,
)
from core.tiling import (  # noqa: E402
    TileConfig,
    compute_tile_grid,
    project_gt_boxes_to_tile,
)

EXPECTED_RAW_IMAGE_COUNT = PKU_EXPECTED_RAW_IMAGE_COUNT
LEGACY_8_2_VAL_BOARD_IDS: tuple[str, ...] = ("07", "12")
PKU_CLASSES = build_class_schema(("MH", "MB", "OC", "SH", "SP", "SC"))
CLASS_CODES = [str(c["code"]) for c in PKU_CLASSES]
XML_NAME_TO_ID = {str(c["xml_name"]): int(c["id"]) for c in PKU_CLASSES}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_voc_xml(xml_path: Path, img_w: int, img_h: int) -> list[dict[str, Any]]:
    """解析單份 PKU-Market-PCB VOC XML 標註，回傳裁切至原圖邊界內之標準框清單。"""
    root = ET.parse(xml_path).getroot()
    boxes: list[dict[str, Any]] = []
    for obj in root.findall("object"):
        raw_name = (obj.findtext("name") or "").strip().lower()
        if raw_name not in XML_NAME_TO_ID:
            raise RuntimeError(f"XML {xml_path.name} 包含未知類別：{raw_name}")
        cid = XML_NAME_TO_ID[raw_name]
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
                "class_name": PKU_CLASSES[cid]["code"],
                "bbox_xyxy": [x1, y1, x2, y2],
                "bbox_xywh": [x1, y1, x2 - x1, y2 - y1],
            }
        )
    return boxes


def load_raw_records(raw_dir: Path) -> list[dict[str, Any]]:
    """載入並驗證 `data/raw_pku_pcb` 全部 693 張乾淨原圖與標註記錄。"""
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

    if len(img_files) != EXPECTED_RAW_IMAGE_COUNT:
        raise RuntimeError(
            f"乾淨原圖總數不符！預期 {EXPECTED_RAW_IMAGE_COUNT} 張，實得 {len(img_files)} 張。"
        )

    records: list[dict[str, Any]] = []
    for img_path in img_files:
        xml_path = ann_dir / f"{img_path.stem}.xml"
        if not xml_path.exists():
            raise FileNotFoundError(f"影像 {img_path.name} 缺少對應 XML 標註：{xml_path}")
        with Image.open(img_path) as im:
            iw, ih = im.size
        boxes = parse_voc_xml(xml_path, iw, ih)
        if not boxes:
            raise RuntimeError(f"影像 {img_path.name} 無任何有效標註框！")

        # PKU 檔名慣例為 "<board_id>_<defect>_<idx>.jpg"（如 "01_missing_hole_01.jpg"）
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
    return records


def build_board_group_split(
    records: list[dict[str, Any]],
    manifest_path: Path,
    tile_cfg: TileConfig,
    val_board_ids: tuple[str, ...] = LEGACY_8_2_VAL_BOARD_IDS,
    seed: int = DEFAULT_SPLIT_SEED,
) -> dict[str, Any]:
    """依母板編號（board_id）做嚴格 Group Split（8 塊母板 train / 2 塊未見母板 val），輸出 `split_manifest.json`。"""
    all_boards = sorted({r["board_id"] for r in records})
    val_boards_norm = tuple(sorted({str(b).strip().zfill(2) for b in val_board_ids}))
    missing = [b for b in val_boards_norm if b not in all_boards]
    if missing:
        raise ValueError(f"指定的 val 母板編號不存在：{missing}（可用母板：{all_boards}）")
    if len(val_boards_norm) == 0 or len(val_boards_norm) >= len(all_boards):
        raise ValueError(f"val 母板數量不合法：{val_boards_norm}（總母板數：{len(all_boards)}）")

    val_board_set = set(val_boards_norm)
    train_board_ids = tuple(b for b in all_boards if b not in val_board_set)

    train_recs = sorted(
        [r for r in records if r["board_id"] not in val_board_set],
        key=lambda r: r["image_name"],
    )
    val_recs = sorted(
        [r for r in records if r["board_id"] in val_board_set],
        key=lambda r: r["image_name"],
    )

    train_names = {r["image_name"] for r in train_recs}
    val_names = {r["image_name"] for r in val_recs}
    train_boards_actual = {r["board_id"] for r in train_recs}
    val_boards_actual = {r["board_id"] for r in val_recs}
    assert train_names.isdisjoint(val_names), "嚴重錯誤：train 與 val 出現重疊原圖！"
    assert train_boards_actual.isdisjoint(val_boards_actual), "嚴重錯誤：train 與 val 出現共享母板！"
    assert len(train_names) + len(val_names) == EXPECTED_RAW_IMAGE_COUNT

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
            "class_image_counts": {c: cls_img[c] for c in CLASS_CODES},
            "class_box_counts": {c: cls_box[c] for c in CLASS_CODES},
            "board_image_counts": dict(sorted(board_cnt.items())),
        }

    def _strip_boxes(r: dict[str, Any]) -> dict[str, Any]:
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
        "dataset": "PKU-Market-PCB (clean 693 original images)",
        "total_images": EXPECTED_RAW_IMAGE_COUNT,
        "split_policy": "board_id_group_split_8_train_2_unseen_val",
        "train_board_ids": list(train_board_ids),
        "val_board_ids": list(val_boards_norm),
        "val_image_ratio": round(len(val_recs) / float(EXPECTED_RAW_IMAGE_COUNT), 4),
        "seed": seed,
        "classes": [c["code"] for c in PKU_CLASSES],
        "tile_config": tile_cfg.to_dict(),
        "summary": {
            "train": _summarize(train_recs),
            "val": _summarize(val_recs),
        },
        "splits": {
            "train": [_strip_boxes(r) for r in train_recs],
            "val": [_strip_boxes(r) for r in val_recs],
        },
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def export_tiled_coco_split(
    raw_dir: Path,
    split_records: list[dict[str, Any]],
    out_split_dir: Path,
    tile_cfg: TileConfig,
    seed: int,
    split_label: str,
) -> dict[str, Any]:
    """將單一 split（train 或 val）原圖呼叫 `core.tiling` 切塊並輸出 RF-DETR COCO 格式。"""
    if out_split_dir.exists():
        shutil.rmtree(out_split_dir)
    out_img_dir = out_split_dir / "images"
    out_img_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    raw_img_dir = raw_dir / "images"

    pos_candidates: list[dict[str, Any]] = []
    bg_candidates: list[dict[str, Any]] = []
    source_stems_used: set[str] = set()

    for rec in split_records:
        source_stems_used.add(rec["stem"])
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

    # 依 bg_tile_ratio 抽樣定量無瑕疵背景切片（避免整張大圖推論時背景誤報暴增）
    n_bg_target = min(len(bg_candidates), int(round(len(pos_candidates) * tile_cfg.bg_tile_ratio)))
    rng.shuffle(bg_candidates)
    selected_bg = bg_candidates[:n_bg_target]

    selected_all = pos_candidates + selected_bg
    # 依原圖與視窗位置排序，讓 COCO 標註順序完全確定且方便依原圖一次開檔裁切
    selected_all.sort(key=lambda e: (e["rec"]["image_name"], e["window"].tile_index))

    by_src_image: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in selected_all:
        by_src_image[entry["rec"]["image_name"]].append(entry)

    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": c["id"] + 1, "name": c["code"]} for c in PKU_CLASSES],
    }
    cls_box_counter: Counter[str] = Counter()
    img_id = 1
    ann_id = 1

    for img_name in sorted(by_src_image.keys()):
        entries = by_src_image[img_name]
        with Image.open(raw_img_dir / img_name) as im:
            rgb = im.convert("RGB")
            for entry in entries:
                rec = entry["rec"]
                win = entry["window"]
                tile_fname = (
                    f"{rec['stem']}__r{win.row:02d}_c{win.col:02d}_x{win.x1}_y{win.y1}.jpg"
                )
                tile_im = rgb.crop((win.x1, win.y1, win.x2, win.y2))
                tile_im.save(out_img_dir / tile_fname, format="JPEG", quality=95)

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
                    cls_box_counter[CLASS_CODES[int(box["class_id"])]] += 1
                    ann_id += 1
                img_id += 1

    ann_path = out_split_dir / "_annotations.coco.json"
    ann_path.write_text(json.dumps(coco, indent=2), encoding="utf-8")

    stats = {
        "split": split_label,
        "source_full_images": len(source_stems_used),
        "positive_tiles": len(pos_candidates),
        "background_tiles_sampled": len(selected_bg),
        "background_tiles_total_available": len(bg_candidates),
        "total_tiles": len(coco["images"]),
        "total_tile_boxes": len(coco["annotations"]),
        "class_tile_box_counts": {c: cls_box_counter[c] for c in CLASS_CODES},
        "source_stems": sorted(source_stems_used),
    }
    print(
        f"[OK] 切片 {split_label:<5} 完成：{stats['source_full_images']} 張原圖 -> "
        f"{stats['total_tiles']} 切片（正樣本 {stats['positive_tiles']} + 背景 {stats['background_tiles_sampled']}），"
        f"{stats['total_tile_boxes']} 個切片標註框"
    )
    return stats


def export_full_val_dataset(
    raw_dir: Path,
    val_records: list[dict[str, Any]],
    out_full_val_dir: Path,
) -> dict[str, Any]:
    """輸出原始高清驗證集（images/ + VOC XML labels/ + 原圖 COCO GT + data.yaml + dataset_info.json）。"""
    if out_full_val_dir.exists():
        shutil.rmtree(out_full_val_dir)
    out_img_dir = out_full_val_dir / "images"
    out_lbl_dir = out_full_val_dir / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    raw_img_dir = raw_dir / "images"
    raw_ann_dir = raw_dir / "annotations"

    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": c["id"] + 1, "name": c["code"]} for c in PKU_CLASSES],
    }
    size_counter: Counter[str] = Counter()
    cls_box_counter: Counter[str] = Counter()
    cls_img_counter: Counter[str] = Counter()
    featured_by_class: dict[str, list[dict[str, Any]]] = {c: [] for c in CLASS_CODES}

    ann_id = 1
    for img_id, rec in enumerate(val_records, start=1):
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

    (out_full_val_dir / "_annotations.coco.json").write_text(
        json.dumps(coco, indent=2), encoding="utf-8"
    )

    # 相對路徑 data.yaml（符合 BUNDLE_SPEC.md，類別數與順序對齊 PKU_CLASSES）
    yaml_lines = [
        "path: .",
        "val: images",
        f"nc: {len(PKU_CLASSES)}",
        "names:",
    ]
    for c in PKU_CLASSES:
        yaml_lines.append(f"  {c['id']}: {c['code']}  # {c['en']} ({c['zh']})")
    (out_full_val_dir / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    featured_samples = [
        item for c in CLASS_CODES for item in featured_by_class[c]
    ]
    dataset_info = {
        "dataset_name": "PKU-Market-PCB (Full-Resolution Validation Split)",
        "label_format": "voc_xml",
        "num_images": len(val_records),
        "num_annotations": len(coco["annotations"]),
        "image_sizes": dict(size_counter.most_common()),
        "class_box_counts": {c: cls_box_counter[c] for c in CLASS_CODES},
        "class_image_counts": {c: cls_img_counter[c] for c in CLASS_CODES},
        "featured_samples": featured_samples,
    }
    (out_full_val_dir / "dataset_info.json").write_text(
        json.dumps(dataset_info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[OK] 原始高清驗證集 full_val 完成：{len(val_records)} 張原圖、{len(coco['annotations'])} 個原圖 GT 框"
    )
    return dataset_info


def pack_6cls_dataset_zip(prepared_dir: Path, zip_out: Path) -> Path:
    """將 prepared_pku_pcb（含 tiles_coco/、full_val/、split_manifest.json）打包成跨平台共用資料集 zip。"""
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
    print(f"[OK] 資料集 zip 打包完成：{zip_out}（{file_count} 個檔案，{size_mb:.2f} MB）")
    return zip_out


def main() -> None:
    parser = argparse.ArgumentParser(description="PKU-Market-PCB 原圖層級切分與離線切片腳本")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "data" / "raw_pku_pcb")
    parser.add_argument(
        "--manifest", type=Path, default=PROJECT_ROOT / "data" / "splits" / "split_manifest.json"
    )
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data" / "prepared_pku_pcb")
    parser.add_argument(
        "--val-boards",
        nargs="+",
        default=list(LEGACY_8_2_VAL_BOARD_IDS),
        help="作為驗證集的未見母板編號清單（預設：07 12，其餘 8 塊母板全歸 train）",
    )
    parser.add_argument("--tile-size", type=int, default=DEFAULT_TILE_SIZE)
    parser.add_argument("--overlap", type=float, default=DEFAULT_TILE_OVERLAP)
    parser.add_argument("--min-box-area", type=float, default=DEFAULT_MIN_BOX_AREA)
    parser.add_argument("--min-visibility", type=float, default=DEFAULT_MIN_VISIBILITY)
    parser.add_argument("--bg-tile-ratio", type=float, default=DEFAULT_BG_TILE_RATIO)
    parser.add_argument("--seed", type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument(
        "--pack-zip",
        "--pack-drive-zip",
        dest="pack_zip",
        action="store_true",
        help="打包 data/pku_6cls_8_2_dataset.zip（跨 Colab / Kaggle / 本機共用）",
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

    print("=== [步驟 1/3] 載入 693 張乾淨原圖並執行母板編號 Group Split（8 塊母板 train / 2 塊未見母板 val） ===")
    records = load_raw_records(args.raw_dir)
    by_name = {r["image_name"]: r for r in records}
    manifest = build_board_group_split(
        records, args.manifest, tile_cfg, val_board_ids=tuple(args.val_boards), seed=args.seed
    )
    train_records = [by_name[item["image_name"]] for item in manifest["splits"]["train"]]
    val_records = [by_name[item["image_name"]] for item in manifest["splits"]["val"]]
    print(
        f"[OK] 母板 Group Split 完成並寫入 {args.manifest}：\n"
        f"     train ({len(manifest['train_board_ids'])} 塊母板 {manifest['train_board_ids']}): "
        f"{len(train_records)} 張 ({manifest['summary']['train']['num_boxes']} 框)\n"
        f"     val   ({len(manifest['val_board_ids'])} 塊未見母板 {manifest['val_board_ids']}): "
        f"{len(val_records)} 張 ({manifest['summary']['val']['num_boxes']} 框) | 共享母板=0 | 共享原圖=0"
    )

    print("\n=== [步驟 2/3] 呼叫 core/tiling.py 產出切片 COCO 資料集（train / valid） ===")
    tiles_root = args.out_dir / "tiles_coco"
    train_tile_stats = export_tiled_coco_split(
        args.raw_dir, train_records, tiles_root / "train", tile_cfg, seed=args.seed, split_label="train"
    )
    val_tile_stats = export_tiled_coco_split(
        args.raw_dir, val_records, tiles_root / "valid", tile_cfg, seed=args.seed + 1, split_label="valid"
    )
    assert set(train_tile_stats["source_stems"]).isdisjoint(set(val_tile_stats["source_stems"])), (
        "資料洩漏檢查失敗：train 與 valid 切片集出現相同來源原圖！"
    )
    train_tile_boards = {s.split("_")[0] for s in train_tile_stats["source_stems"]}
    val_tile_boards = {s.split("_")[0] for s in val_tile_stats["source_stems"]}
    assert train_tile_boards.isdisjoint(val_tile_boards), (
        f"母板洩漏檢查失敗：train 與 valid 切片集出現共享母板 {train_tile_boards & val_tile_boards}！"
    )

    print("\n=== [步驟 3/3] 產出原始高清驗證集 full_val/ ===")
    full_val_dir = args.out_dir / "full_val"
    export_full_val_dataset(args.raw_dir, val_records, full_val_dir)

    # 將切分統計與切片統計同步寫回 manifest，並複製一份至 prepared_pku_pcb/ 供 core/preflight.py（DatasetCheckSpec）核對
    manifest["tile_stats"] = {
        "train": {k: v for k, v in train_tile_stats.items() if k != "source_stems"},
        "valid": {k: v for k, v in val_tile_stats.items() if k != "source_stems"},
    }
    args.manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.copy2(args.manifest, args.out_dir / "split_manifest.json")
    print(f"[OK] 已更新並同步 split_manifest.json 至：{args.out_dir / 'split_manifest.json'}")

    if args.pack_zip:
        pack_6cls_dataset_zip(args.out_dir, PROJECT_ROOT / "data" / "pku_6cls_8_2_dataset.zip")

    print("\n[ALL DONE] 資料集切分與高清切片準備全部完成（零資料洩漏驗證通過）！")


if __name__ == "__main__":
    main()
