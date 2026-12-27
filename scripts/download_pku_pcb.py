"""PKU-Market-PCB（Kaggle `akhatova/pcb-defects`）下載、解壓與防洩漏清洗腳本。

======================================================================
【檔案規劃與職責】
本腳本供組長於本機執行（純檔案下載與整理，免 GPU／免訓練），完成以下工作：
1. 從 Kaggle 公開下載端點（或本地已下載壓縮檔 `--zip-path`）取得 `akhatova/pcb-defects` 壓縮檔。
2. 嚴格過濾並清洗原始壓縮檔，僅萃取 **693 張原始高清大圖**（`images/<defect>/`）與對應
   **693 份 VOC XML 標註檔**（`Annotations/<defect>/`）：
   - **絕對排除** `rotation/`（旋轉擴增圖）與 `PCB_USED/`（無瑕疵母板），避免資料洩漏。
3. 將乾淨資料整理至統一目錄結構：
   ```text
   data/raw_pku_pcb/
   ├── images/          # 693 張原始高清大圖（扁平化不重複檔名）
   ├── annotations/     # 693 份對應 VOC XML（與影像檔名 1:1 對應）
   └── dataset_audit.json  # 完整盤點報告（總張數、尺寸分佈、6 類框數、瑕疵框大小分佈）
   ```
4. 執行嚴格斷言驗證：
   - 確認影像總數 == 693、XML 總數 == 693、每張圖皆有唯一對應 XML、所有標註類別皆屬於 6 類定義。
   - 若張數不符或發現異常，立即 `raise RuntimeError`。

【相依關係】
- 上游依賴：
  * `core/constants.py`（讀取 `PKU_EXPECTED_RAW_IMAGE_COUNT=693`、`PKU_KAGGLE_DATASET_SLUG`、`EXCLUDED_DIR_NAMES`、`build_class_schema`）
  * 標準庫（`urllib.request`、`zipfile`、`xml.etree.ElementTree`、`json`、`pathlib`），完全免 PyTorch。
- 下游被誰呼叫：
  * 產出的 `data/raw_pku_pcb/` 與 `dataset_audit.json` 為 `scripts/prepare_dataset_6cls.py`、`scripts/prepare_dataset_5cls.py` 與 `scripts/prepare_dataset.py` 的共同輸入來源。

【使用方式】
  python scripts/download_pku_pcb.py
  python scripts/download_pku_pcb.py --zip-path <本地手動下載的 pcb-defects.zip>
======================================================================
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.constants import (  # noqa: E402
    EXCLUDED_DIR_NAMES,
    PKU_EXPECTED_RAW_IMAGE_COUNT,
    PKU_KAGGLE_DATASET_SLUG,
    build_class_schema,
)

EXPECTED_RAW_IMAGE_COUNT = PKU_EXPECTED_RAW_IMAGE_COUNT
KAGGLE_DATASET_SLUG = PKU_KAGGLE_DATASET_SLUG
PKU_CLASSES = build_class_schema(("MH", "MB", "OC", "SH", "SP", "SC"))
XML_NAME_TO_ID = {str(c["xml_name"]): int(c["id"]) for c in PKU_CLASSES}

KAGGLE_PUBLIC_DOWNLOAD_URL = (
    f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_DATASET_SLUG}"
)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def _is_excluded_member(parts: tuple[str, ...]) -> bool:
    lower_parts = [p.lower() for p in parts]
    for ex in EXCLUDED_DIR_NAMES:
        if any(ex in part for part in lower_parts):
            return True
    return False


def download_kaggle_zip(dest_zip: Path) -> Path:
    """從 Kaggle 公開下載端點下載 `akhatova/pcb-defects` 壓縮檔。"""
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        KAGGLE_PUBLIC_DOWNLOAD_URL,
        headers={"User-Agent": "Mozilla/5.0 (compatible; PKU-PCB-Downloader/1.0)"},
    )
    print(f"[INFO] 正在下載 {KAGGLE_DATASET_SLUG} -> {dest_zip} ...")
    with urllib.request.urlopen(req, timeout=180) as resp, dest_zip.open("wb") as out_f:
        shutil.copyfileobj(resp, out_f, length=1 << 20)
    size_mb = dest_zip.stat().st_size / (1024 * 1024)
    print(f"[OK] 下載完成：{dest_zip.name} ({size_mb:.2f} MB)")
    if not zipfile.is_zipfile(dest_zip):
        dest_zip.unlink(missing_ok=True)
        raise RuntimeError(
            "下載檔案不是有效 ZIP（可能受 Kaggle 登入限制），請改由 Kaggle 頁面手動下載並指定 --zip-path。"
        )
    return dest_zip


def extract_clean_pku_dataset(zip_path: Path, out_dir: Path) -> dict:
    """僅萃取 693 張乾淨原圖與對應 XML，嚴格排除 `rotation/` 與 `PCB_USED/`，並產出盤點報告。"""
    images_dir = out_dir / "images"
    ann_dir = out_dir / "annotations"
    if images_dir.exists():
        shutil.rmtree(images_dir)
    if ann_dir.exists():
        shutil.rmtree(ann_dir)
    images_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)

    excluded_count = 0
    extracted_images: dict[str, str] = {}
    extracted_xmls: dict[str, str] = {}

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            member_path = Path(info.filename)
            if _is_excluded_member(member_path.parts):
                excluded_count += 1
                continue

            suffix = member_path.suffix.lower()
            parts_lower = [p.lower() for p in member_path.parts]

            if suffix in IMAGE_EXTS and "images" in parts_lower:
                stem = member_path.stem
                if stem in extracted_images:
                    raise RuntimeError(f"發現重複影像檔名：{stem} ({info.filename})")
                dst = images_dir / member_path.name
                with zf.open(info, "r") as src_f, dst.open("wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
                extracted_images[stem] = member_path.name
            elif suffix == ".xml" and "annotations" in parts_lower:
                stem = member_path.stem
                if stem in extracted_xmls:
                    raise RuntimeError(f"發現重複 XML 檔名：{stem} ({info.filename})")
                dst = ann_dir / member_path.name
                with zf.open(info, "r") as src_f, dst.open("wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)
                extracted_xmls[stem] = member_path.name

    img_stems = set(extracted_images.keys())
    xml_stems = set(extracted_xmls.keys())
    if img_stems != xml_stems:
        only_img = sorted(img_stems - xml_stems)[:5]
        only_xml = sorted(xml_stems - img_stems)[:5]
        raise RuntimeError(
            f"影像與 XML 未 1:1 配對！缺 XML={only_img}，缺影像={only_xml}"
        )

    if len(extracted_images) != EXPECTED_RAW_IMAGE_COUNT:
        raise RuntimeError(
            f"乾淨原圖張數驗證失敗！預期 {EXPECTED_RAW_IMAGE_COUNT} 張，實得 {len(extracted_images)} 張。"
        )

    # 解析所有 693 份 XML，統計影像解析度、各類框數與框寬高分位數（供切片與形態學 kernel 設計參考）
    size_counter: Counter[str] = Counter()
    class_box_counter: Counter[str] = Counter()
    class_img_counter: Counter[str] = Counter()
    box_widths: list[float] = []
    box_heights: list[float] = []
    total_boxes = 0

    for stem in sorted(extracted_xmls.keys()):
        xml_file = ann_dir / extracted_xmls[stem]
        root = ET.parse(xml_file).getroot()
        size_node = root.find("size")
        if size_node is not None:
            w = int(float(size_node.findtext("width", "0")))
            h = int(float(size_node.findtext("height", "0")))
            size_counter[f"{w}x{h}"] += 1

        img_classes: set[str] = set()
        for obj in root.findall("object"):
            raw_name = (obj.findtext("name") or "").strip().lower()
            if raw_name not in XML_NAME_TO_ID:
                raise RuntimeError(f"XML {xml_file.name} 出現未知類別：{raw_name}")
            cls_code = PKU_CLASSES[XML_NAME_TO_ID[raw_name]]["code"]
            bnd = obj.find("bndbox")
            if bnd is None:
                continue
            xmin = float(bnd.findtext("xmin", "0"))
            ymin = float(bnd.findtext("ymin", "0"))
            xmax = float(bnd.findtext("xmax", "0"))
            ymax = float(bnd.findtext("ymax", "0"))
            bw = max(0.0, xmax - xmin)
            bh = max(0.0, ymax - ymin)
            if bw <= 0 or bh <= 0:
                continue
            class_box_counter[cls_code] += 1
            img_classes.add(cls_code)
            box_widths.append(bw)
            box_heights.append(bh)
            total_boxes += 1

        for c in img_classes:
            class_img_counter[c] += 1

    box_widths.sort()
    box_heights.sort()

    def _pct(arr: list[float], q: float) -> float:
        if not arr:
            return 0.0
        idx = min(len(arr) - 1, max(0, int(round((len(arr) - 1) * q))))
        return round(arr[idx], 1)

    audit = {
        "dataset": KAGGLE_DATASET_SLUG,
        "clean_image_count": len(extracted_images),
        "clean_annotation_count": len(extracted_xmls),
        "excluded_archive_entries": excluded_count,
        "excluded_patterns": list(EXCLUDED_DIR_NAMES),
        "total_boxes": total_boxes,
        "class_box_counts": dict(class_box_counter),
        "class_image_counts": dict(class_img_counter),
        "image_sizes": dict(size_counter.most_common()),
        "box_width_px_quantiles": {
            "min": _pct(box_widths, 0.0),
            "p25": _pct(box_widths, 0.25),
            "median": _pct(box_widths, 0.50),
            "p75": _pct(box_widths, 0.75),
            "max": _pct(box_widths, 1.0),
        },
        "box_height_px_quantiles": {
            "min": _pct(box_heights, 0.0),
            "p25": _pct(box_heights, 0.25),
            "median": _pct(box_heights, 0.50),
            "p75": _pct(box_heights, 0.75),
            "max": _pct(box_heights, 1.0),
        },
    }
    audit_path = out_dir / "dataset_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] 清洗與盤點完成：{audit['clean_image_count']} 張乾淨原圖、{total_boxes} 個標註框（已排除 {excluded_count} 個擴增/母板項目）")
    print(f"[OK] 盤點報告已寫入：{audit_path}")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="下載並清洗 PKU-Market-PCB（693 張乾淨原圖）")
    parser.add_argument("--zip-path", type=Path, default=None, help="選用：本地已下載之 pcb-defects.zip 路徑")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw_pku_pcb",
        help="清洗後輸出目錄（預設 data/raw_pku_pcb）",
    )
    parser.add_argument("--keep-zip", action="store_true", help="是否保留原始下載之 zip 壓縮檔")
    args = parser.parse_args()

    zip_path = args.zip_path
    downloaded_here = False
    if zip_path is None:
        zip_path = PROJECT_ROOT / "data" / "_tmp_pku_pcb.zip"
        download_kaggle_zip(zip_path)
        downloaded_here = True
    elif not zip_path.exists():
        raise FileNotFoundError(f"找不到指定的 ZIP 檔：{zip_path}")

    try:
        extract_clean_pku_dataset(zip_path, args.out_dir)
    finally:
        if downloaded_here and not args.keep_zip and zip_path.exists():
            zip_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
