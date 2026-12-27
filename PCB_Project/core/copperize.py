"""Otsu 銅色化影像前處理模組（`core/copperize.py`，純 NumPy、單一真相來源）。

======================================================================
【檔案職責】
本模組實作「僅改像素色調、不改任何幾何形狀與標註框座標」的 Otsu 銅色化前處理，
將外部資料集（例如綠油基板之 PKU-Market-PCB）轉換為貼近 DsPCBSD+ 外觀的
「底材深灰 `[32, 28, 26]` → 銅線銅色 `[196, 134, 100]`」色調，用於縮小跨資料集色彩域偏移。

【嚴格呼叫規範（防門檻飄移與變量控制）】
1. **一律在「原始高清大圖層級」完成銅色化，再送入 `core/tiling.py` 切塊**：
   - 整張 PCB 原圖必定同時包含銅線前景與底材背景，Otsu 門檻高度穩定。
   - 若在單一 640×640 切片上各自計算 Otsu，純背景切片或大面積鋪銅切片會導致門檻嚴重飄移。
2. **訓練、驗證、測試與 Zero-shot 純推論全部共用本檔**：
   - 實驗 1（`PCB_外部5類_純推論驗證.ipynb` 的「有銅色化」組）
   - 實驗 2（`PCB_完整6類_微調_銅色化前處理.ipynb` 的離線切片準備與線上原圖評測）
   全部呼叫同一份 `recolor_copper` / `recolor_copper_pil`，確保零前處理飄移。
3. **純像素色調轉換（零幾何改動）**：
   - 嚴格不縮放、不裁切、不旋轉、不收緊框，輸出解析度與輸入原圖完全相同。

【演算法流程】
1. `board_signal(rgb)`：每隔 4 像素取樣偵測是否有明顯主色漆（單一通道 > 1.5x 其餘兩通道
   且佔比 > 20%）；有則取該主色通道作為訊號，否則轉 BT.601 灰階（不寫死綠板假設）。
2. `otsu(v)`：64-bin 直方圖計算 Otsu 最佳門檻與類間變異解釋比例 `explained`。
3. `copper_levels(v, painted)`：若為無漆灰階板且 `explained < 0.85`，先剔除過亮焊盤
   （`v < th`）再做一次 Otsu，取低於／高於門檻兩群的中位數作為底材代表亮度 `lo` 與銅線代表亮度 `hi`。
4. `recolor_copper(rgb, copper_is_bright=True)`：若樣本動態範圍 `< 15` 則直接回傳原圖防誤傷；
   否則線性正規化 `t = clip((signal - lo) / max(hi - lo, 1.0), 0.0, 1.15)`（保留至 `1.15`
   的亮部細節層次），映射到 `SUBSTRATE_RGB -> COPPER_RGB`。

【相依關係】
- 上游依賴：`numpy`、選用 `PIL.Image`（完全免 PyTorch、免 OpenCV）。
- 下游被誰呼叫：
  * `scripts/prepare_dataset_6cls.py`（產出實驗 2 完整 6 類之銅色化切片訓練／驗證集）
  * `scripts/prepare_dataset_5cls.py`（早期外部 5 類銅色化切片與視覺對照預覽圖）
  * `core/evaluator.py`（支援於原圖層級選擇性掛載 `image_preprocess_fn=recolor_copper_pil`）
  * `notebooks/PCB_外部5類_純推論驗證.ipynb` 與 `notebooks/PCB_完整6類_微調_銅色化前處理.ipynb`
======================================================================
"""

from __future__ import annotations

from typing import Any

import numpy as np

# 目標色調常數（對應 DsPCBSD+ 裸銅 PCB 外觀：底材深灰 -> 銅線銅色）
SUBSTRATE_RGB: np.ndarray = np.array([32, 28, 26], dtype=np.float32)
COPPER_RGB: np.ndarray = np.array([196, 134, 100], dtype=np.float32)

# 演算法控制常數（鎖定，嚴禁實驗中途更動）
SAMPLE_STRIDE: int = 4
DOMINANT_RATIO: float = 1.5
DOMINANT_FRACTION_THRESH: float = 0.20
OTSU_BINS: int = 64
GRAY_EXPLAINED_THRESH: float = 0.85
MIN_DYNAMIC_RANGE: float = 15.0
MAX_TONE_T: float = 1.15


def board_signal(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """取最能分辨銅線與底材的單一通道：有明顯主色（綠／藍／紅漆）就用主色通道，否則用灰階。

    參數：
        rgb: `(H, W, 3)` uint8 或浮點 RGB 影像陣列。
    回傳：
        `(signal, sample, painted)`：
        - `signal`: `(H, W)` float32 全圖訊號強度圖。
        - `sample`: 1D float32 供 Otsu 統計之抽樣像素值。
        - `painted`: bool，是否偵測到明顯主色防焊漆。
    """
    a = rgb[::SAMPLE_STRIDE, ::SAMPLE_STRIDE].reshape(-1, 3).astype(np.float32)
    dominant = [
        (a[:, c] > DOMINANT_RATIO * a[:, (c + 1) % 3])
        & (a[:, c] > DOMINANT_RATIO * a[:, (c + 2) % 3])
        for c in range(3)
    ]
    c = int(np.argmax([m.mean() for m in dominant]))
    if dominant[c].mean() > DOMINANT_FRACTION_THRESH:
        return rgb[..., c].astype(np.float32), a[dominant[c], c], True
    gray = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return gray, gray[::SAMPLE_STRIDE, ::SAMPLE_STRIDE].ravel(), False


def otsu(v: np.ndarray) -> tuple[float, float]:
    """以 64-bin 直方圖計算 Otsu 最佳門檻與類間變異解釋比例 `explained`。"""
    hist, edges = np.histogram(v, OTSU_BINS)
    w = np.cumsum(hist).astype(float)
    mu = np.cumsum(hist * (edges[:-1] + edges[1:]) / 2.0)
    between = (
        (mu[-1] * w[:-1] / w[-1] - mu[:-1]) ** 2
        / np.maximum(w[:-1] * (w[-1] - w[:-1]), 1.0)
        * w[-1]
    )
    k = int(np.argmax(between))
    th = float(edges[k + 1])
    explained = float(between[k] / max(float(np.var(v)) * len(v), 1e-6))
    return th, explained


def copper_levels(v: np.ndarray, painted: bool) -> tuple[float, float]:
    """估算底材代表亮度 `lo` 與銅線代表亮度 `hi`。

    灰階無漆板若初次二分變異解釋比例 `< 0.85`，代表過亮焊盤自成一群，
    先剔除過亮焊盤（`v < th`）後再執行一次 Otsu 以精準鎖定銅線與底材中位數。
    """
    th, explained = otsu(v)
    if not painted and explained < GRAY_EXPLAINED_THRESH:
        sub = v[v < th]
        if sub.size > 0:
            v = sub
            th, _ = otsu(v)
    low_group = v[v < th]
    high_group = v[v >= th]
    lo = float(np.median(low_group)) if low_group.size > 0 else float(np.min(v))
    hi = float(np.median(high_group)) if high_group.size > 0 else float(np.max(v))
    return lo, hi


def recolor_copper(rgb: np.ndarray, copper_is_bright: bool = True) -> np.ndarray:
    """底材變深灰 `[32,28,26]`、銅線變銅色 `[196,134,100]`，接近 DsPCBSD+ 外觀（僅改色調、不動幾何）。

    參數：
        rgb: `(H, W, 3)` RGB 陣列（uint8）。
        copper_is_bright: 銅線在訊號通道中是否比底材亮（預設 True；若反向則反相處理）。
    回傳：
        與輸入同形狀 `(H, W, 3)` 之 uint8 RGB 陣列。
    """
    signal, sample, painted = board_signal(rgb)
    if not copper_is_bright:
        signal = 255.0 - signal
        sample = 255.0 - sample
    if float(sample.max() - sample.min()) < MIN_DYNAMIC_RANGE:
        return rgb.copy()
    lo, hi = copper_levels(sample, painted)
    t = np.clip((signal[..., None] - lo) / max(hi - lo, 1.0), 0.0, MAX_TONE_T)
    return (SUBSTRATE_RGB * (1.0 - t) + COPPER_RGB * t).clip(0, 255).astype(np.uint8)


def recolor_copper_pil(pil_image: Any, copper_is_bright: bool = True) -> Any:
    """對 RGB `PIL.Image` 執行整張原圖 Otsu 銅色化並回傳同尺寸 RGB `PIL.Image`。"""
    from PIL import Image

    rgb = np.asarray(pil_image.convert("RGB"), dtype=np.uint8)
    out = recolor_copper(rgb, copper_is_bright=copper_is_bright)
    return Image.fromarray(out, mode="RGB")
