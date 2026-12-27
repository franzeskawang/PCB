"""外部 5 類微調模組（本機歷史留存版）專屬常數表。"""

from __future__ import annotations

from typing import Final

from core.constants import build_class_schema

PKU5_CLASSES: Final[tuple[dict[str, object], ...]] = build_class_schema(
    ("SH", "SP", "SC", "OP", "MB")
)
PKU5_CLASS_CODES: Final[list[str]] = [str(c["code"]) for c in PKU5_CLASSES]
PKU5_XML_NAME_TO_ID: Final[dict[str, int]] = {str(c["xml_name"]): int(c["id"]) for c in PKU5_CLASSES}
PKU5_NUM_CLASSES: Final[int] = len(PKU5_CLASSES)
PKU5_EXCLUDED_XML_NAMES: Final[tuple[str, ...]] = ("missing_hole",)
PKU5_EXPECTED_RAW_IMAGE_COUNT: Final[int] = 578

MORPH_HIDDEN_CHANNELS: Final[int] = 16
MORPH_ORIG_REF_SIZE: Final[int] = 226
MORPH_ORIG_RADIUS: Final[int] = 1
