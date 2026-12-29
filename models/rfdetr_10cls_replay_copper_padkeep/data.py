"""合成「保留焊盤色」的 10 類回放資料集（`models/rfdetr_10cls_replay_copper_padkeep/data.py`）。

======================================================================
【檔案職責】
10 類資料包內的 PKU 切片只有銅色版，焊盤原色要從 6 類資料包的 `tiles_coco_raw` 取回
（兩邊切片視窗相同，檔名只差 `pku__` 前綴）。輸出目錄與原 10 類資料集同結構，
可直接通過 `models/rfdetr_10cls_replay_copper/preflight.py` 的完整驗證：
- PKU 切片：原圖切片＋銅色切片 -> `core.copperize_padkeep.blend_pads`。
- DsPCBSD+ 圖、兩個考場、標註與 manifest：原封複製（DsPCBSD+ 本來就是裸銅，不需處理）。
======================================================================
"""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from core.copperize_padkeep import blend_pads
from models.rfdetr_10cls_replay_copper.constants import DOMAIN_PKU

MANIFEST_NAME = "split_manifest_10cls_replay_copper.json"
LEGACY_MANIFEST_NAME = "split_manifest_10cls_replay.json"  # 現有資料包 zip 內的舊檔名，內容相同
FULL_EVAL_DIRS = ("pku_full_val", "pku_full_test", "dspcbsd_full_val")


def _write_atomic(dst: Path, write) -> None:
    """先寫暫存檔再改名，中斷時不會留下半個檔案被誤認為已完成。"""
    if dst.exists():
        return
    tmp = dst.with_name(dst.name + ".tmp")
    write(tmp)
    tmp.replace(dst)


def build_padkeep_replay_dataset(
    replay_dir: Path, pku_raw_tiles_dir: Path, out_dir: Path, workers: int = 4
) -> Path:
    """由 10 類資料集 `replay_dir` 與 6 類的 `tiles_coco_raw` 合成新資料集；重跑會接續。"""
    replay_dir, pku_raw_tiles_dir, out_dir = Path(replay_dir), Path(pku_raw_tiles_dir), Path(out_dir)
    manifest = next(
        (p for p in (replay_dir / MANIFEST_NAME, replay_dir / LEGACY_MANIFEST_NAME) if p.is_file()), None
    )
    if manifest is None:
        raise FileNotFoundError(f"[FAIL-FAST] {replay_dir} 內找不到 {MANIFEST_NAME}")

    with ThreadPoolExecutor(workers) as pool:
        for split in ("train", "valid"):
            src_dir = replay_dir / "train_mixed_coco" / split
            dst_dir = out_dir / "train_mixed_coco" / split
            (dst_dir / "images").mkdir(parents=True, exist_ok=True)
            images = json.loads((src_dir / "_annotations.coco.json").read_text(encoding="utf-8"))["images"]

            def convert(im: dict) -> None:
                src, dst = src_dir / im["file_name"], dst_dir / im["file_name"]
                if im["domain"] != DOMAIN_PKU:
                    _write_atomic(dst, lambda tmp: shutil.copyfile(src, tmp))
                    return
                raw_path = pku_raw_tiles_dir / split / "images" / src.name.removeprefix("pku__")

                def write(tmp: Path) -> None:
                    with Image.open(raw_path) as raw, Image.open(src) as copper:
                        out = blend_pads(np.asarray(raw.convert("RGB")), np.asarray(copper.convert("RGB")))
                    Image.fromarray(out).save(tmp, format="JPEG", quality=95)

                _write_atomic(dst, write)

            list(pool.map(convert, images))
            shutil.copyfile(src_dir / "_annotations.coco.json", dst_dir / "_annotations.coco.json")
            n_pku = sum(im["domain"] == DOMAIN_PKU for im in images)
            print(f"[OK] {split}：{n_pku} 張 PKU 切片已保留焊盤色，{len(images) - n_pku} 張 DsPCBSD+ 原封複製")

        for name in FULL_EVAL_DIRS:
            files = [p for p in (replay_dir / name).rglob("*") if p.is_file()]
            if not files:
                raise FileNotFoundError(f"[FAIL-FAST] 缺少考場目錄：{replay_dir / name}")
            for d in {p.parent.relative_to(replay_dir) for p in files}:
                (out_dir / d).mkdir(parents=True, exist_ok=True)
            list(
                pool.map(
                    lambda p: _write_atomic(out_dir / p.relative_to(replay_dir), lambda tmp: shutil.copyfile(p, tmp)),
                    files,
                )
            )

    shutil.copyfile(manifest, out_dir / MANIFEST_NAME)
    print(f"[OK] 保留焊盤色 10 類資料集：{out_dir}")
    return out_dir
