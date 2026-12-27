"""完整 6 類微調消融（RF-DETR-Large + Morph 5ch + Backbone LoRA）專屬常數表。

本檔收納 6 類類別定義、9→6 部分 Warm-start 分類頭對應表與形態學融合層預設參數，
確保 `core/` 維持完全模型無關、類別數無關。
"""

from __future__ import annotations

from typing import Final

from core.constants import build_class_schema

# PKU-Market-PCB 完整 6 類定義（嚴格固定順序，0-based）
PKU6_CLASSES: Final[tuple[dict[str, object], ...]] = build_class_schema(
    ("MH", "MB", "OC", "SH", "SP", "SC")
)
PKU6_CLASS_CODES: Final[list[str]] = [str(c["code"]) for c in PKU6_CLASSES]
PKU6_XML_NAME_TO_ID: Final[dict[str, int]] = {str(c["xml_name"]): int(c["id"]) for c in PKU6_CLASSES}
PKU6_NUM_CLASSES: Final[int] = len(PKU6_CLASSES)

# 目標 PKU 6 類 (0:MH, 1:MB, 2:OC, 3:SH, 4:SP, 5:SC) <- 來源 DsPCBSD+ 9 類 (0:SH, 1:SP, 2:SC, 3:OP, 4:MB)
# 新增類別 0:MH 不在映射表內，保留 RF-DETR 預設初始化
PKU6_WARM_START_DST_TO_SRC_9CLS: Final[dict[int, int]] = {
    1: 4,  # MB <- MB
    2: 3,  # OC <- OP
    3: 0,  # SH <- SH
    4: 1,  # SP <- SP
    5: 2,  # SC <- SC
}

# 灰階膨脹／侵蝕 5ch 殘差融合層預設參數（沿用 DsPCBSD+ 預訓練基準尺度）
MORPH_HIDDEN_CHANNELS: Final[int] = 16
MORPH_ORIG_REF_SIZE: Final[int] = 226
MORPH_ORIG_RADIUS: Final[int] = 1
