"""DsPCBSD+（Kaggle `enisteper1/dataset-of-pcb-surface-defects-dspcbsd`）下載、清洗與盤點腳本。

======================================================================
【檔案職責（組長本機專用，純檔案下載與整理，免 GPU／禁訓練）】
1. 支援三種取得來源：
   - 預設從 Kaggle 公開下載端點（或 Kaggle CLI）下載 `enisteper1/dataset-of-pcb-surface-defects-dspcbsd`；
   - 或透過 `--zip-path <archive.zip>` 讀取本地已下載之壓縮檔；
   - 或透過 `--yolo-dir <Data_YOLO>` 直接讀取本地已解壓之 YOLO 目錄。
2. 自動定位 `Data_YOLO/{images,labels}/{train,val}`（相容不同外層資料夾包法）並清洗整理至：
   ```text
   data/raw_dspcbsd/
   ├── images/{train,val}/     # 8,208 張 train + 2,051 張 val 實拍裸銅原圖（不銅色化）
   ├── labels/{train,val}/     # 對應 YOLO .txt 標註檔（0..8 共 9 類）
   └── dataset_audit.json      # 完整盤點報告（張數、解析度分佈、9 類影像數／框數與框大小分位數）
   ```
3. 嚴格斷言 `train == 8,208`、`val == 2,051`、所有標註類別 `∈ 0..8`。

【使用方式】
  python scripts/download_dspcbsd.py
  python scripts/download_dspcbsd.py --zip-path <本地 archive.zip>
  python scripts/download_dspcbsd.py --yolo-dir <本地 Data_YOLO 資料夾>
======================================================================
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.rfdetr_10cls_replay_copper.constants import (  # noqa: E402
    DSPCBSD_9_CLASS_CODES,
    DSPCBSD_9_NUM_CLASSES,
    DSPCBSD_EXPECTED_TRAIN_COUNT,
    DSPCBSD_EXPECTED_VAL_COUNT,
    DSPCBSD_KAGGLE_DATASET_SLUG,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def download_kaggle_dataset_zip(slug: str, dest_zip: Path) -> Path:
    """嘗試從 Kaggle 公開端點下載資料集壓縮檔；若遇認證限制則嘗試 Kaggle CLI。"""
    dest_zip.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://www.kaggle.com/api/v1/datasets/download/{slug}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; PCB-DsPCBSD-Downloader/1.0)"},
    )
    print(f"[INFO] 正在從 Kaggle 下載 {slug} -> {dest_zip} ...")
    try:
        with urllib.request.urlopen(req, timeout=300) as resp, dest_zip.open("wb") as out_f:
            shutil.copyfileobj(resp, out_f, length=1 << 20)
        if zipfile.is_zipfile(dest_zip):
            size_mb = dest_zip.stat().st_size / (1024 * 1024)
            print(f"[OK] 下載完成：{dest_zip.name} ({size_mb:.2f} MB)")
            return dest_zip
        dest_zip.unlink(missing_ok=True)
    except Exception as exc:
        print(f"[WARN] Kaggle 公開直連下載失敗（{exc}），改嘗試 Kaggle CLI ...")
        dest_zip.unlink(missing_ok=True)

    # 備援：嘗試系統已設定認證之 kaggle CLI
    kaggle_exe = shutil.which("kaggle")
    if kaggle_exe:
        dl_dir = dest_zip.parent / "_tmp_kaggle_cli"
        dl_dir.mkdir(parents=True, exist_ok=True)
        res = subprocess.run(
            [kaggle_exe, "datasets", "download", "-d", slug, "-p", str(dl_dir)],
            check=False,
        )
        if res.returncode == 0:
            zips = sorted(dl_dir.glob("*.zip"))
            if zips:
                shutil.move(str(zips[0]), str(dest_zip))
                shutil.rmtree(dl_dir, ignore_errors=True)
                print(f"[OK] 透過 Kaggle CLI 下載完成：{dest_zip.name}")
                return dest_zip
        shutil.rmtree(dl_dir, ignore_errors=True)

    raise RuntimeError(
        f"無法自動下載 Kaggle 資料集 {slug}（可能需 Kaggle 帳號登入或網路受限）。\n"
        f"請手動前往 https://www.kaggle.com/datasets/{slug} 下載 ZIP 後執行：\n"
        f"  python scripts/download_dspcbsd.py --zip-path <下載的壓縮檔路徑>"
    )


def _find_yolo_root(search_root: Path) -> Path | None:
    """遞迴尋找內含 images/{train,val} 與 labels/{train,val} 的 YOLO 根目錄。"""
    candidates = [
        search_root,
        search_root / "Data_YOLO",
        search_root / "DsPCBSD+" / "Data_YOLO",
    ]
    for cand in candidates:
        if (
            (cand / "images" / "train").is_dir()
            and (cand / "images" / "val").is_dir()
            and (cand / "labels" / "train").is_dir()
            and (cand / "labels" / "val").is_dir()
        ):
            return cand.resolve()

    for img_dir in sorted(search_root.rglob("images")):
        if not img_dir.is_dir():
            continue
        parent = img_dir.parent
        if (
            (img_dir / "train").is_dir()
            and (img_dir / "val").is_dir()
            and (parent / "labels" / "train").is_dir()
            and (parent / "labels" / "val").is_dir()
        ):
            return parent.resolve()
    return None


def _extract_yolo_from_zip(zip_path: Path, out_dir: Path) -> None:
    """直接從 ZIP 檔精準萃取 YOLO images/{train,val} 與 labels/{train,val} 至 out_dir。"""
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        d = out_dir / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    extracted = Counter()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            parts = Path(info.filename).parts
            parts_low = [p.lower() for p in parts]
            fname = parts[-1]
            suffix = Path(fname).suffix.lower()

            # 尋找路徑中的 ("images"|"labels", "train"|"val") 區段
            target_kind = None
            target_split = None
            for i in range(len(parts_low) - 2):
                if parts_low[i] in ("images", "labels") and parts_low[i + 1] in ("train", "val"):
                    target_kind = parts_low[i]
                    target_split = parts_low[i + 1]
                    break
            if target_kind is None or target_split is None:
                continue

            if target_kind == "images" and suffix in IMAGE_EXTS:
                dst = out_dir / "images" / target_split / fname
            elif target_kind == "labels" and suffix == ".txt":
                dst = out_dir / "labels" / target_split / fname
            else:
                continue

            if dst.exists():
                raise RuntimeError(f"ZIP 內發現重複檔名：{target_kind}/{target_split}/{fname}")
            with zf.open(info, "r") as src_f, dst.open("wb") as dst_f:
                shutil.copyfileobj(src_f, dst_f)
            extracted[f"{target_kind}/{target_split}"] += 1

    print(f"[OK] ZIP 萃取統計：{dict(extracted)}")


def _copy_yolo_from_dir(yolo_dir: Path, out_dir: Path) -> None:
    """從本地已解壓之 YOLO 目錄乾淨複製至 out_dir。"""
    resolved = _find_yolo_root(yolo_dir)
    if resolved is None:
        raise FileNotFoundError(f"在 {yolo_dir} 下找不到含 images/{{train,val}} 與 labels/{{train,val}} 之 YOLO 目錄！")

    for kind in ("images", "labels"):
        for split in ("train", "val"):
            src_d = resolved / kind / split
            dst_d = out_dir / kind / split
            if dst_d.exists():
                shutil.rmtree(dst_d)
            dst_d.mkdir(parents=True, exist_ok=True)
            allowed = IMAGE_EXTS if kind == "images" else {".txt"}
            for fp in sorted(src_d.iterdir()):
                if fp.is_file() and fp.suffix.lower() in allowed:
                    shutil.copy2(fp, dst_d / fp.name)


def audit_and_verify_dspcbsd(
    out_dir: Path,
    *,
    slug: str = DSPCBSD_KAGGLE_DATASET_SLUG,
    expected_train: int = DSPCBSD_EXPECTED_TRAIN_COUNT,
    expected_val: int = DSPCBSD_EXPECTED_VAL_COUNT,
) -> dict[str, Any]:
    """嚴格驗證 DsPCBSD+ train/val 張數、9 類標籤合法性並產出 dataset_audit.json。"""
    split_audits: dict[str, Any] = {}
    expected_counts = {"train": expected_train, "val": expected_val}

    for split in ("train", "val"):
        img_dir = out_dir / "images" / split
        lbl_dir = out_dir / "labels" / split
        imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if len(imgs) != expected_counts[split]:
            raise RuntimeError(
                f"[FAIL-FAST] DsPCBSD+ {split} 影像數驗證失敗！預期 {expected_counts[split]} 張，實得 {len(imgs)} 張。"
            )

        size_counter: Counter[str] = Counter()
        cls_box_counter: Counter[str] = Counter()
        cls_img_counter: Counter[str] = Counter()
        box_ws: list[float] = []
        box_hs: list[float] = []
        total_boxes = 0
        empty_label_imgs = 0

        for img_path in imgs:
            with Image.open(img_path) as im:
                iw, ih = im.size
            size_counter[f"{iw}x{ih}"] += 1

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                empty_label_imgs += 1
                continue

            seen_cls: set[str] = set()
            for line in lbl_path.read_text(encoding="utf-8", errors="replace").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cid = int(float(parts[0]))
                if not (0 <= cid < DSPCBSD_9_NUM_CLASSES):
                    raise RuntimeError(
                        f"[FAIL-FAST] {lbl_path.name} 出現超出 9 類範圍之類別編號：{cid}！"
                    )
                bw = float(parts[3]) * iw
                bh = float(parts[4]) * ih
                if bw <= 0 or bh <= 0:
                    continue
                cname = DSPCBSD_9_CLASS_CODES[cid]
                cls_box_counter[cname] += 1
                seen_cls.add(cname)
                box_ws.append(bw)
                box_hs.append(bh)
                total_boxes += 1

            if not seen_cls:
                empty_label_imgs += 1
            for c in seen_cls:
                cls_img_counter[c] += 1

        box_ws.sort()
        box_hs.sort()

        def _pct(arr: list[float], q: float) -> float:
            if not arr:
                return 0.0
            idx = min(len(arr) - 1, max(0, int(round((len(arr) - 1) * q))))
            return round(arr[idx], 1)

        split_audits[split] = {
            "num_images": len(imgs),
            "empty_or_bg_images": empty_label_imgs,
            "total_boxes": total_boxes,
            "class_image_counts": {c: cls_img_counter[c] for c in DSPCBSD_9_CLASS_CODES},
            "class_box_counts": {c: cls_box_counter[c] for c in DSPCBSD_9_CLASS_CODES},
            "top_image_sizes": dict(size_counter.most_common(10)),
            "box_width_px_quantiles": {"min": _pct(box_ws, 0.0), "median": _pct(box_ws, 0.5), "max": _pct(box_ws, 1.0)},
            "box_height_px_quantiles": {"min": _pct(box_hs, 0.0), "median": _pct(box_hs, 0.5), "max": _pct(box_hs, 1.0)},
        }
        print(
            f"[OK] DsPCBSD+ {split:<5} 驗證通過：{len(imgs):,} 張影像、{total_boxes:,} 個標註框 | "
            f"各類框數={split_audits[split]['class_box_counts']}"
        )

    audit = {
        "dataset": slug,
        "classes_9": list(DSPCBSD_9_CLASS_CODES),
        "splits": split_audits,
    }
    audit_path = out_dir / "dataset_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] 盤點報告已寫入：{audit_path}")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description="下載、清洗並驗證 DsPCBSD+（8,208 train + 2,051 val）")
    parser.add_argument("--kaggle-slug", type=str, default=DSPCBSD_KAGGLE_DATASET_SLUG)
    parser.add_argument("--zip-path", type=Path, default=None, help="選用：本地已下載之 DsPCBSD+ ZIP 路徑")
    parser.add_argument("--yolo-dir", type=Path, default=None, help="選用：本地已解壓之 Data_YOLO 目錄路徑")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw_dspcbsd",
        help="清洗後輸出目錄（預設 data/raw_dspcbsd）",
    )
    parser.add_argument("--keep-zip", action="store_true", help="是否保留自動下載之暫存 ZIP 壓縮檔")
    args = parser.parse_args()

    if args.yolo_dir is not None:
        _copy_yolo_from_dir(args.yolo_dir, args.out_dir)
    else:
        zip_path = args.zip_path
        downloaded_here = False
        if zip_path is None:
            zip_path = PROJECT_ROOT / "data" / "_tmp_dspcbsd.zip"
            download_kaggle_dataset_zip(args.kaggle_slug, zip_path)
            downloaded_here = True
        elif not zip_path.is_file():
            raise FileNotFoundError(f"找不到指定的 ZIP 檔：{zip_path}")

        try:
            _extract_yolo_from_zip(zip_path, args.out_dir)
        finally:
            if downloaded_here and not args.keep_zip and zip_path.exists():
                zip_path.unlink(missing_ok=True)

    audit_and_verify_dspcbsd(args.out_dir, slug=args.kaggle_slug)


if __name__ == "__main__":
    main()
