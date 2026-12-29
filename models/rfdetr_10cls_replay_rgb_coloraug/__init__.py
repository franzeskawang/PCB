"""統一 10 類純 RGB ＋ 訓練期強色彩域隨機化獨立模型模組（實驗 5）。

採延遲匯出（PEP 562 `__getattr__`），確保本機資料準備腳本僅匯入 `constants` 或 `preflight` 時
完全免載入 PyTorch / RF-DETR，同時保留頂層便捷匯入介面。
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "MorphFeatureFusionAdapter": ("models.rfdetr_10cls_replay_rgb_coloraug.model", "MorphFeatureFusionAdapter"),
    "RFDETR10ClsEvalView": ("models.rfdetr_10cls_replay_rgb_coloraug.model", "RFDETR10ClsEvalView"),
    "RFDETR10ClsRGBColorAugDetector": (
        "models.rfdetr_10cls_replay_rgb_coloraug.model",
        "RFDETR10ClsRGBColorAugDetector",
    ),
    "attach_morph_fusion_adapter": ("models.rfdetr_10cls_replay_rgb_coloraug.model", "attach_morph_fusion_adapter"),
    "build_warm_start_9_to_10_payload": (
        "models.rfdetr_10cls_replay_rgb_coloraug.model",
        "build_warm_start_9_to_10_payload",
    ),
    "compute_adaptive_morph_kernel": (
        "models.rfdetr_10cls_replay_rgb_coloraug.model",
        "compute_adaptive_morph_kernel",
    ),
    "load_10cls_rgb_coloraug_detector": (
        "models.rfdetr_10cls_replay_rgb_coloraug.model",
        "load_10cls_rgb_coloraug_detector",
    ),
    "PartialLabelSetCriterion": ("models.rfdetr_10cls_replay_rgb_coloraug.loss", "PartialLabelSetCriterion"),
    "build_image_domain_map": ("models.rfdetr_10cls_replay_rgb_coloraug.loss", "build_image_domain_map"),
    "install_partial_label_criterion": (
        "models.rfdetr_10cls_replay_rgb_coloraug.loss",
        "install_partial_label_criterion",
    ),
    "Replay10ClsRawRGBPreflightConfig": (
        "models.rfdetr_10cls_replay_rgb_coloraug.preflight",
        "Replay10ClsRawRGBPreflightConfig",
    ),
    "check_10cls_rawrgb_dataset_integrity": (
        "models.rfdetr_10cls_replay_rgb_coloraug.preflight",
        "check_10cls_rawrgb_dataset_integrity",
    ),
    "run_10cls_rawrgb_preflight": (
        "models.rfdetr_10cls_replay_rgb_coloraug.preflight",
        "run_10cls_rawrgb_preflight",
    ),
    "Replay10ClsRGBColorAugTrainConfig": (
        "models.rfdetr_10cls_replay_rgb_coloraug.train",
        "Replay10ClsRGBColorAugTrainConfig",
    ),
    "resolve_hardware_training_plan": (
        "models.rfdetr_10cls_replay_rgb_coloraug.train",
        "resolve_hardware_training_plan",
    ),
    "verify_strong_color_aug_pipeline": (
        "models.rfdetr_10cls_replay_rgb_coloraug.train",
        "verify_strong_color_aug_pipeline",
    ),
    "run_10cls_rgb_coloraug_training": (
        "models.rfdetr_10cls_replay_rgb_coloraug.train",
        "run_10cls_rgb_coloraug_training",
    ),
    "render_10cls_demo_image": ("models.rfdetr_10cls_replay_rgb_coloraug.eval_and_demo", "render_10cls_demo_image"),
    "run_10cls_demo_and_external4_analysis": (
        "models.rfdetr_10cls_replay_rgb_coloraug.eval_and_demo",
        "run_10cls_demo_and_external4_analysis",
    ),
    "run_10cls_dual_exam_and_demo": (
        "models.rfdetr_10cls_replay_rgb_coloraug.eval_and_demo",
        "run_10cls_dual_exam_and_demo",
    ),
    "run_exam_a_pku_6cls_rawrgb": (
        "models.rfdetr_10cls_replay_rgb_coloraug.eval_and_demo",
        "run_exam_a_pku_6cls_rawrgb",
    ),
    "run_exam_b_dspcbsd_9cls": (
        "models.rfdetr_10cls_replay_rgb_coloraug.eval_and_demo",
        "run_exam_b_dspcbsd_9cls",
    ),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        mod = import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
