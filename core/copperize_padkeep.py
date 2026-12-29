"""保留焊盤色的銅色化前處理（`core/copperize_padkeep.py`，方案 2）。

======================================================================
【檔案職責】
`core/copperize.py` 對綠漆板只取綠色通道，「綠色的缺孔」與「灰粉色的裸焊盤」因此都變成
深淺不一的銅色。本模組沿用其輸出作為底圖，再把裸露焊盤改塗銀白 `PAD_RGB`：
底材深灰、銅線銅色、焊盤銀白，被綠漆填住的缺孔維持深色。不改任何幾何與標註框。

【演算法】
- 蓋綠漆處 `min(R, B) / G` 接近 0；裸焊盤三通道接近，比值高。
- 比值與亮度都夠高的像素才混入銀白；白色文字（絲印）同樣無綠漆，也會變銀白。
- 焊盤判斷是逐像素計算、不含整張圖的統計門檻，所以能直接由既有的
  `tiles_coco_raw` ＋ `tiles_coco_copper` 切片合成，不會有切片層級的門檻飄移。

【限制】
只支援綠漆板（PKU-Market-PCB）；其他板色直接回傳原本的銅色化結果。

【相依關係】
- 上游依賴：`core/copperize.py`、`numpy`、`PIL.Image`。
- 下游被誰呼叫：`notebooks/PCB_6cls_copper_padkeep.ipynb`。
======================================================================
"""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from core.copperize import board_signal, recolor_copper

PAD_RGB: np.ndarray = np.array([225, 222, 215], dtype=np.float32)

# 演算法控制常數（鎖定，嚴禁實驗中途更動）：權重由 START 起線性升到 START + RANGE 為 1
BARE_RATIO_START: float = 0.35
BARE_RATIO_RANGE: float = 0.30
BRIGHTNESS_START: float = 40.0
BRIGHTNESS_RANGE: float = 30.0


def blend_pads(raw_rgb: np.ndarray, copper_rgb: np.ndarray) -> np.ndarray:
    """依綠漆板原圖 `raw_rgb` 找出裸焊盤，在同位置的銅色圖 `copper_rgb` 上塗銀白。"""
    if raw_rgb.shape != copper_rgb.shape:
        raise ValueError(f"原圖與銅色圖尺寸不符：{raw_rgb.shape} vs {copper_rgb.shape}")
    raw = raw_rgb.astype(np.float32)
    bare = np.minimum(raw[..., 0], raw[..., 2]) / np.maximum(raw[..., 1], 1.0)
    weight = np.clip((bare - BARE_RATIO_START) / BARE_RATIO_RANGE, 0.0, 1.0) * np.clip(
        (raw.max(axis=-1) - BRIGHTNESS_START) / BRIGHTNESS_RANGE, 0.0, 1.0
    )
    weight = weight[..., None]
    return (copper_rgb * (1.0 - weight) + PAD_RGB * weight).clip(0, 255).astype(np.uint8)


def recolor_copper_padkeep(rgb: np.ndarray) -> np.ndarray:
    """對整張原圖做銅色化並保留焊盤色；非綠漆板回傳一般銅色化結果。"""
    copper = recolor_copper(rgb)
    signal, _, painted = board_signal(rgb)
    if not (painted and np.array_equal(signal, rgb[..., 1])):
        return copper
    return blend_pads(rgb, copper)


def recolor_copper_padkeep_pil(pil_image: Any) -> Any:
    """`recolor_copper_padkeep` 的 PIL 版，可直接傳給 `EvalRunConfig.image_preprocess_fn`。"""
    from PIL import Image

    return Image.fromarray(recolor_copper_padkeep(np.asarray(pil_image.convert("RGB"), dtype=np.uint8)))


def build_padkeep_tiles(data_dir: Path, out_dir: Path, workers: int = 4) -> Path:
    """由 `data_dir` 的 raw／copper 切片合成 `out_dir/{train,valid}`，標註檔原封複製。

    已有的切片會略過，中斷後重跑可接續。僅適用於全為綠漆板的 PKU 切片。
    """
    from PIL import Image

    for split in ("train", "valid"):
        raw_dir = Path(data_dir) / "tiles_coco_raw" / split
        copper_dir = Path(data_dir) / "tiles_coco_copper" / split
        ann_bytes = (raw_dir / "_annotations.coco.json").read_bytes()
        if ann_bytes != (copper_dir / "_annotations.coco.json").read_bytes():
            raise RuntimeError(f"{split} 的 raw 與 copper 切片標註不一致，不能合成")
        names = [im["file_name"] for im in json.loads(ann_bytes)["images"]]
        dst_dir = Path(out_dir) / split
        (dst_dir / "images").mkdir(parents=True, exist_ok=True)

        def convert(name: str) -> None:
            dst = dst_dir / name
            if dst.exists():
                return
            with Image.open(raw_dir / name) as raw, Image.open(copper_dir / name) as copper:
                out = blend_pads(np.asarray(raw.convert("RGB")), np.asarray(copper.convert("RGB")))
            # 先寫暫存檔再改名，中斷時不會留下半張圖被誤認為已完成
            tmp = dst.with_suffix(".tmp")
            Image.fromarray(out).save(tmp, format="JPEG", quality=95)
            tmp.replace(dst)

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(convert, names))
        shutil.copyfile(raw_dir / "_annotations.coco.json", dst_dir / "_annotations.coco.json")
        print(f"[OK] 保留焊盤色切片 {split}：{len(names)} 張 -> {dst_dir}")
    return Path(out_dir)


def _self_test() -> None:
    """綠漆板上：裸焊盤要變銀白，缺孔、銅線、底材要與一般銅色化完全相同。"""
    board = np.full((64, 64, 3), (5, 45, 12), dtype=np.uint8)  # 底材
    board[:, :24] = (8, 90, 20)  # 覆漆銅線
    board[24:56, 32:60] = (115, 110, 100)  # 裸焊盤
    board[36:44, 42:50] = (4, 50, 15)  # 被綠漆填住的缺孔
    out, copper = recolor_copper_padkeep(board), recolor_copper(board)
    assert np.abs(out[30, 36].astype(int) - PAD_RGB).max() <= 1
    for y, x in ((40, 46), (10, 10), (5, 40)):
        assert np.array_equal(out[y, x], copper[y, x])
    gray = np.repeat(board[..., 1:2], 3, axis=2)  # 無漆灰階板不可被整片塗白
    assert np.array_equal(recolor_copper_padkeep(gray), recolor_copper(gray))
    print("[OK] copperize_padkeep 自我檢查通過")


if __name__ == "__main__":
    _self_test()
