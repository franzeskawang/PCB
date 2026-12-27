"""完整 6 類微調消融底座：PKU-Market-PCB 6 類（RF-DETR-Large + 膨脹／侵蝕 5ch + Backbone LoRA）。"""

from models.rfdetr_6cls_finetune.model import (
    MorphFeatureFusionAdapter,
    RFDETR6ClsMorphDetector,
    attach_morph_fusion_adapter,
    build_warm_start_9_to_6_payload,
    compute_adaptive_morph_kernel,
    load_6cls_morph_detector,
)

__all__ = [
    "MorphFeatureFusionAdapter",
    "RFDETR6ClsMorphDetector",
    "attach_morph_fusion_adapter",
    "build_warm_start_9_to_6_payload",
    "compute_adaptive_morph_kernel",
    "load_6cls_morph_detector",
]
