"""實驗 1 專用：既有 DsPCBSD+ 9 類模型外部 5 類 Zero-shot 純推論封裝（嚴禁訓練）。"""

from models.rfdetr_9cls_zeroshot.model import (
    RFDETR9ClsZeroShotDetector,
    load_9cls_baseline_detector,
    load_9cls_morph_exp_detector,
)

__all__ = [
    "RFDETR9ClsZeroShotDetector",
    "load_9cls_baseline_detector",
    "load_9cls_morph_exp_detector",
]
