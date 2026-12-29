"""統一 10 類純 RGB ＋ 訓練期強色彩域隨機化（RF-DETR-Large + Morph 5ch + Backbone LoRA）專屬常數表。

本檔為實驗 5（`models/rfdetr_10cls_replay_rgb_coloraug/`）獨立持有之常數表：
- 與實驗 4（`models/rfdetr_10cls_replay/`）維持 100% 相同的 10 類順序、9→10 無損 Warm-start、
  Partial-Label 來源域遮罩、1:1 DsPCBSD+ 經驗回放配額與雙考場投影映射；
- 唯一控制變因改為：
  1. PKU 訓練切片與考場 A／Demo 評測皆維持 **純原始 RGB**（不做 Otsu 銅色化，保留 3 通道細微色差與刮痕紋理）；
  2. 訓練期啟用 **強色彩域隨機化（Strong Color Domain Randomization）**：
     `HueSaturationValue(±180°, sat±40, val±15, p=0.6)` ＋ `ChannelShuffle(p=0.3)` ＋ `ToGray(p=0.1)`，
     並顯式保留 `HorizontalFlip(p=0.5)` 與鎖定 `augmentation_backend="cpu"`（走完整 Albumentations 管線）。
"""

from __future__ import annotations

from typing import Any, Final

from core.constants import build_class_schema

# ======================================================================
# 1. 統一 10 類定義（0-based：完整保留原 DsPCBSD+ 9 類順序 0..8，末位新增 9:MH）
# ======================================================================
UNIFIED_10_CLASS_CODES: Final[tuple[str, ...]] = (
    "SH",    # 0: 短路（雙資料集共有）
    "SP",    # 1: 毛刺（雙資料集共有）
    "SC",    # 2: 餘銅（雙資料集共有）
    "OP",    # 3: 斷路（雙資料集共有，涵蓋 PKU open_circuit / OC）
    "MB",    # 4: 鼠咬（雙資料集共有）
    "HB",    # 5: 孔破（DsPCBSD+ 獨有）
    "CS",    # 6: 導線刮痕（DsPCBSD+ 獨有）
    "CFO",   # 7: 導線異物（DsPCBSD+ 獨有）
    "BMFO",  # 8: 基材異物（DsPCBSD+ 獨有）
    "MH",    # 9: 缺孔（PKU 獨有）
)
UNIFIED_10_CLASSES: Final[tuple[dict[str, object], ...]] = build_class_schema(UNIFIED_10_CLASS_CODES)
UNIFIED_10_NUM_CLASSES: Final[int] = len(UNIFIED_10_CLASS_CODES)

# PKU VOC XML 類別名 -> 統一 10 類 0-based ID
PKU_XML_NAME_TO_UNIFIED_10_ID: Final[dict[str, int]] = {
    "short": 0,
    "spur": 1,
    "spurious_copper": 2,
    "open_circuit": 3,
    "mouse_bite": 4,
    "missing_hole": 9,
}

# ======================================================================
# 2. 雙考場對齊類別定義與 10 類投影映射
# ======================================================================
# 考場 A（PKU 6 類高清大圖）：沿用實驗 2/3/4 完全相同的 6 類代碼順序，方便跨實驗同欄對照
EXAM_A_PKU6_CLASS_CODES: Final[tuple[str, ...]] = ("MH", "MB", "OC", "SH", "SP", "SC")
EXAM_A_PKU6_CLASSES: Final[tuple[dict[str, object], ...]] = build_class_schema(EXAM_A_PKU6_CLASS_CODES)
EXAM_A_PKU6_XML_NAME_TO_ID: Final[dict[str, int]] = {
    str(c["xml_name"]): int(c["id"]) for c in EXAM_A_PKU6_CLASSES
}
# 統一 10 類 ID -> 考場 A PKU 6 類 ID（外部 4 類 {5,6,7,8} 不在表內，不混入 6 類誤報扣分）
UNIFIED_10_TO_EXAM_A_PKU6_MAP: Final[dict[int, int]] = {
    9: 0,  # MH -> MH
    4: 1,  # MB -> MB
    3: 2,  # OP -> OC
    0: 3,  # SH -> SH
    1: 4,  # SP -> SP
    2: 5,  # SC -> SC
}

# 考場 B（DsPCBSD+ 9 類防遺忘考場）：完整對應統一表 0..8
DSPCBSD_9_CLASS_CODES: Final[tuple[str, ...]] = UNIFIED_10_CLASS_CODES[:9]
DSPCBSD_9_CLASSES: Final[tuple[dict[str, object], ...]] = build_class_schema(DSPCBSD_9_CLASS_CODES)
DSPCBSD_9_NUM_CLASSES: Final[int] = len(DSPCBSD_9_CLASS_CODES)
UNIFIED_10_TO_EXAM_B_DSPCBSD9_MAP: Final[dict[int, int]] = {i: i for i in range(DSPCBSD_9_NUM_CLASSES)}

DSPCBSD_UNIQUE_4_CLASS_IDS: Final[tuple[int, ...]] = (5, 6, 7, 8)
DSPCBSD_UNIQUE_4_CLASS_CODES: Final[tuple[str, ...]] = ("HB", "CS", "CFO", "BMFO")
PKU_UNIQUE_1_CLASS_IDS: Final[tuple[int, ...]] = (9,)

# ======================================================================
# 3. 來源域標記（Domain Tag）與部分標註遮罩規則（Partial-Label Loss Masking）
# ======================================================================
DOMAIN_PKU: Final[str] = "pku"
DOMAIN_DSPCBSD: Final[str] = "dspcbsd"
VALID_DOMAINS: Final[tuple[str, ...]] = (DOMAIN_PKU, DOMAIN_DSPCBSD)

# 各來源域「未標註類別（0-based）」清單：僅對這些類別之背景負樣本位置將分類損失權重歸零
PARTIAL_LABEL_UNLABELED_IDS: Final[dict[str, tuple[int, ...]]] = {
    DOMAIN_PKU: (5, 6, 7, 8),      # PKU 未標註 HB / CS / CFO / BMFO
    DOMAIN_DSPCBSD: (9,),          # DsPCBSD+ 未標註 MH
}

# 各來源域合法存在之 GT 類別集合（供 Preflight 檢查資料純淨度）
DOMAIN_ALLOWED_GT_IDS: Final[dict[str, frozenset[int]]] = {
    DOMAIN_PKU: frozenset({0, 1, 2, 3, 4, 9}),
    DOMAIN_DSPCBSD: frozenset({0, 1, 2, 3, 4, 5, 6, 7, 8}),
}

# ======================================================================
# 4. DsPCBSD+ 來源事實、1:1 經驗回放配額與零衝突 image_id 區間
# ======================================================================
DSPCBSD_KAGGLE_DATASET_SLUG: Final[str] = "enisteper1/dataset-of-pcb-surface-defects-dspcbsd"
DSPCBSD_EXPECTED_TRAIN_COUNT: Final[int] = 8208
DSPCBSD_EXPECTED_VAL_COUNT: Final[int] = 2051

REPLAY_DSPCBSD_TRAIN_TARGET: Final[int] = 3400
REPLAY_DSPCBSD_VAL_TARGET: Final[int] = 600

# train 與 valid 採用全域零重疊 image_id 區間，徹底杜絕 PartialLabelSetCriterion 域查表衝突
TRAIN_IMAGE_ID_START: Final[int] = 1
VALID_IMAGE_ID_START: Final[int] = 1_000_001

# ======================================================================
# 5. 純 RGB 前處理標記與訓練期強色彩域隨機化（Strong Color Domain Randomization）
# ======================================================================
PKU_MANIFEST_PREPROCESS_TAG: Final[str] = "raw_rgb"
EXPERIMENT_PREPROCESS_NAME: Final[str] = "pku_rawrgb__dspcbsd_raw__strong_coloraug"
REQUIRED_MANIFEST_FILENAME: Final[str] = "split_manifest_10cls_replay_rawrgb.json"

# 必須鎖定 augmentation_backend="cpu" 以走完整 Albumentations 管線
# （rfdetr==1.8.3 之 Kornia GPU backend 不支援 HueSaturationValue / ChannelShuffle / ToGray）
AUGMENTATION_BACKEND: Final[str] = "cpu"

# 鎖定訓練期強色彩域隨機化配置（僅作用於 train；val / test 維持純原始 RGB）：
# - HorizontalFlip(p=0.5)：保留 RF-DETR 預設水平翻轉幾何增強
# - HueSaturationValue(hue=±180, sat=±40, val=±15, p=0.6)：全色相旋轉打破綠板 vs 裸銅捷徑，
#   同時完整保留 3 通道相對色差與微弱刮痕（CS）紋理，不壓扁為單通道灰階
# - ChannelShuffle(p=0.3)：RGB 通道隨機置換，保留 3ch 相對對比度（焊盤 vs 阻焊、異物 vs 銅箔）
# - ToGray(p=0.1)：低機率灰階化作為色盲正則化，迫使模型無法依賴絕對色相辨識瑕疵
STRONG_COLOR_AUG_CONFIG: Final[dict[str, dict[str, Any]]] = {
    "HorizontalFlip": {"p": 0.5},
    "HueSaturationValue": {
        "hue_shift_limit": 180,
        "sat_shift_limit": 40,
        "val_shift_limit": 15,
        "p": 0.6,
    },
    "ChannelShuffle": {"p": 0.3},
    "ToGray": {"p": 0.1},
}

# ======================================================================
# 6. 形態學融合層與有效批次大小鎖定常數
# ======================================================================
MORPH_HIDDEN_CHANNELS: Final[int] = 16
MORPH_ORIG_REF_SIZE: Final[int] = 226
MORPH_ORIG_RADIUS: Final[int] = 1

TARGET_EFFECTIVE_BATCH_SIZE: Final[int] = 16
