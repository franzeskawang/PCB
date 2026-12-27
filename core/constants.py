"""PCB 高清大圖瑕疵偵測系統 — 全專案跨實驗共用不變常數與瑕疵總字典（`core/constants.py`）。

======================================================================
【檔案職責（嚴格模型無關、實驗無關）】
本檔案僅存放「跨所有實驗與模型皆不變」的基礎常數：
1. PKU-Market-PCB 原始乾淨資料源之不可變事實（693 張原圖、禁用目錄 `rotation`/`pcb_used`）
   與全實驗統一之 6 / 2 / 2 未見母板 Group Split 編號清單。
2. 去重複之全專案 PCB 瑕疵總字典 `DEFECT_CATALOG`（每個瑕疵代碼僅定義一次中英文名、
   VOC XML 標籤與色盲友善配色），並提供 `build_class_schema(codes)` 工廠函式與
   `DEFECT_COLOR_MAP` 供各模型、繪圖與打包工具自行組裝所需類別表與配色。
3. 高清大圖統一切片與跨區塊合併預設參數（供 `core/tiling.py` 與離線切分腳本共用）。
4. 全專案鎖定框架套件版本（`rfdetr`、`supervision`）。

【架構邊界】
- 任何特定模型或特定實驗的專屬常數（例如 BoardEye SHA-256、9 類／5 類／6 類／10 類
  順序表、Warm-start 權重搬移表、形態學層參數、Partial-Label 遮罩 ID）皆獨立存放於
  各自的 `models/<模型名>/constants.py`，**嚴禁**堆入本檔。
======================================================================
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

# ======================================================================
# 1. PKU-Market-PCB 原始資料源不可變事實與共用 6/2/2 母板 Group Split
# ======================================================================
PKU_KAGGLE_DATASET_SLUG: Final[str] = "akhatova/pcb-defects"
PKU_EXPECTED_RAW_IMAGE_COUNT: Final[int] = 693
EXCLUDED_DIR_NAMES: Final[tuple[str, ...]] = ("rotation", "pcb_used")

DEFAULT_SPLIT_SEED: Final[int] = 42
SPLIT_6_2_2_TRAIN_BOARD_IDS: Final[tuple[str, ...]] = ("01", "04", "05", "06", "09", "10")
SPLIT_6_2_2_VAL_BOARD_IDS: Final[tuple[str, ...]] = ("08", "11")
SPLIT_6_2_2_TEST_BOARD_IDS: Final[tuple[str, ...]] = ("07", "12")

# ======================================================================
# 2. 去重複之全專案 PCB 瑕疵總字典（每個瑕疵代碼僅定義一次）
# ======================================================================
DEFECT_CATALOG: Final[dict[str, dict[str, object]]] = {
    "MH": {
        "code": "MH",
        "xml_name": "missing_hole",
        "en": "Missing Hole",
        "zh": "缺孔",
        "color_rgb": [0, 114, 178],
        "color_hex": "#0072B2",
    },
    "MB": {
        "code": "MB",
        "xml_name": "mouse_bite",
        "en": "Mouse Bite",
        "zh": "鼠咬缺口",
        "color_rgb": [0, 158, 115],
        "color_hex": "#009E73",
    },
    "OC": {
        "code": "OC",
        "xml_name": "open_circuit",
        "en": "Open Circuit",
        "zh": "斷路",
        "color_rgb": [230, 159, 0],
        "color_hex": "#E69F00",
    },
    "OP": {
        "code": "OP",
        "xml_name": "open_circuit",
        "en": "Open Circuit",
        "zh": "斷路",
        "color_rgb": [240, 228, 66],
        "color_hex": "#F0E442",
    },
    "SH": {
        "code": "SH",
        "xml_name": "short",
        "en": "Short Circuit",
        "zh": "短路",
        "color_rgb": [213, 94, 0],
        "color_hex": "#D55E00",
    },
    "SP": {
        "code": "SP",
        "xml_name": "spur",
        "en": "Spur",
        "zh": "毛刺",
        "color_rgb": [204, 121, 167],
        "color_hex": "#CC79A7",
    },
    "SC": {
        "code": "SC",
        "xml_name": "spurious_copper",
        "en": "Spurious Copper",
        "zh": "多餘銅箔",
        "color_rgb": [86, 180, 233],
        "color_hex": "#56B4E9",
    },
    "HB": {
        "code": "HB",
        "xml_name": "hole_breakout",
        "en": "Hole Breakout",
        "zh": "孔破",
        "color_rgb": [148, 103, 189],
        "color_hex": "#9467BD",
    },
    "CS": {
        "code": "CS",
        "xml_name": "conductor_scratch",
        "en": "Conductor Scratch",
        "zh": "導線刮痕",
        "color_rgb": [140, 86, 75],
        "color_hex": "#8C564B",
    },
    "CFO": {
        "code": "CFO",
        "xml_name": "conductor_foreign_object",
        "en": "Conductor Foreign Object",
        "zh": "導線異物",
        "color_rgb": [227, 119, 194],
        "color_hex": "#E377C2",
    },
    "BMFO": {
        "code": "BMFO",
        "xml_name": "base_material_foreign_object",
        "en": "Base Material Foreign Object",
        "zh": "基材異物",
        "color_rgb": [127, 127, 127],
        "color_hex": "#7F7F7F",
    },
}


def build_class_schema(codes: Sequence[str]) -> tuple[dict[str, object], ...]:
    """依呼叫端指定之類別代碼順序，從 DEFECT_CATALOG 零重複建構 0-based 標準類別表。"""
    schema: list[dict[str, object]] = []
    for idx, code in enumerate(codes):
        if code not in DEFECT_CATALOG:
            raise KeyError(f"DEFECT_CATALOG 未定義瑕疵代碼：{code!r}")
        entry = dict(DEFECT_CATALOG[code])
        entry["id"] = idx
        entry["color_rgb"] = list(entry["color_rgb"])  # type: ignore[arg-type]
        schema.append(entry)
    return tuple(schema)


DEFECT_COLOR_MAP: Final[dict[str, tuple[int, int, int]]] = {
    code: tuple(int(v) for v in info["color_rgb"])  # type: ignore[union-attr]
    for code, info in DEFECT_CATALOG.items()
}

# ======================================================================
# 3. 高清大圖統一切片與跨區塊合併預設參數
# ======================================================================
DEFAULT_TILE_SIZE: Final[int] = 640
DEFAULT_TILE_OVERLAP: Final[float] = 0.25
DEFAULT_MIN_BOX_AREA: Final[float] = 16.0
DEFAULT_MIN_VISIBILITY: Final[float] = 0.35
DEFAULT_BG_TILE_RATIO: Final[float] = 0.15

DEFAULT_MERGE_STRATEGY: Final[str] = "ios_nms"
DEFAULT_MERGE_IOU_THRESH: Final[float] = 0.50
DEFAULT_MERGE_IOS_THRESH: Final[float] = 0.70

# ======================================================================
# 4. 全專案鎖定框架套件版本
# ======================================================================
LOCKED_RFDETR_VERSION: Final[str] = "1.8.3"
LOCKED_SUPERVISION_VERSION: Final[str] = "0.29.1"
