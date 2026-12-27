"""[本機留存備查] 早期 PKU 外部 5 類微調模型（RF-DETR-Large + 膨脹／侵蝕 5ch + Backbone LoRA；現行實驗 2 & 3 已升級為完整 6 類微調）。"""

from models.rfdetr_5cls_finetune.model import (
    MorphFeatureFusionAdapter,
    RFDETR5ClsMorphDetector,
    attach_morph_fusion_adapter,
    build_warm_start_9_to_5_payload,
    compute_adaptive_morph_kernel,
    load_5cls_morph_detector,
    warm_start_9_to_5_state_dict,
)

__all__ = [
    "MorphFeatureFusionAdapter",
    "RFDETR5ClsMorphDetector",
    "attach_morph_fusion_adapter",
    "build_warm_start_9_to_5_payload",
    "compute_adaptive_morph_kernel",
    "load_5cls_morph_detector",
    "warm_start_9_to_5_state_dict",
]
