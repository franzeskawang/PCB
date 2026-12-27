"""實驗 1（既有 9 類模型於外部 5 類 Zero-shot 純推論）專屬常數表。

本檔收納原本混放於 `core/constants.py` 的 BoardEye 9 類權重與外部 5 類（DsPCBSD+ ∩ PKU）
定義，確保 `core/` 完全不耦合任何特定模型或類別表。
"""

from __future__ import annotations

from typing import Final

from core.constants import build_class_schema

# BoardEye 官方 9 類對照組預訓練權重（HuggingFace）與 SHA-256 校驗
BOARDEYE_HF_REPO_ID: Final[str] = "LawrenceBai/boardeye"
BOARDEYE_WEIGHTS_FILENAME: Final[str] = "checkpoint_best_ema.pth"
BOARDEYE_EXPECTED_SHA256: Final[str] = (
    "481c2ec0add64510a4e84b0f02efaf4273b00efcb8aa531ecaaa9f61094385b5"
)
BOARDEYE_SOURCE_NUM_CLASSES: Final[int] = 9

# 原始 DsPCBSD+ 9 類順序（0-based）
DSPCBSD_9_CLASS_CODES: Final[tuple[str, ...]] = (
    "SH",
    "SP",
    "SC",
    "OP",
    "MB",
    "HB",
    "CS",
    "CFO",
    "BMFO",
)

# 外部 5 類（與 DsPCBSD+ 前 5 類 0..4 精準 1:1 對應，排除 missing_hole）
PKU5_CLASSES: Final[tuple[dict[str, object], ...]] = build_class_schema(
    ("SH", "SP", "SC", "OP", "MB")
)
PKU5_CLASS_CODES: Final[list[str]] = [str(c["code"]) for c in PKU5_CLASSES]
PKU5_XML_NAME_TO_ID: Final[dict[str, int]] = {str(c["xml_name"]): int(c["id"]) for c in PKU5_CLASSES}
PKU5_NUM_CLASSES: Final[int] = len(PKU5_CLASSES)
PKU5_EXCLUDED_XML_NAMES: Final[tuple[str, ...]] = ("missing_hole",)
PKU5_EXPECTED_RAW_IMAGE_COUNT: Final[int] = 578  # 693 - 115 (missing_hole)
