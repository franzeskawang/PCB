"""統一 10 類 PCB 瑕疵回放微調獨立模型模組（RF-DETR-Large + Morph 5ch + Backbone LoRA + Partial-Label Masking）。

採延遲匯出（PEP 562 `__getattr__`），確保本機資料準備腳本僅匯入 `constants` 或 `preflight` 時
完全免載入 PyTorch / RF-DETR，同時保留頂層便捷匯入介面。
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "MorphFeatureFusionAdapter": ("models.rfdetr_10cls_replay_copper.model", "MorphFeatureFusionAdapter"),
    "RFDETR10ClsEvalView": ("models.rfdetr_10cls_replay_copper.model", "RFDETR10ClsEvalView"),
    "RFDETR10ClsMorphDetector": ("models.rfdetr_10cls_replay_copper.model", "RFDETR10ClsMorphDetector"),
    "attach_morph_fusion_adapter": ("models.rfdetr_10cls_replay_copper.model", "attach_morph_fusion_adapter"),
    "build_warm_start_9_to_10_payload": ("models.rfdetr_10cls_replay_copper.model", "build_warm_start_9_to_10_payload"),
    "compute_adaptive_morph_kernel": ("models.rfdetr_10cls_replay_copper.model", "compute_adaptive_morph_kernel"),
    "load_10cls_morph_detector": ("models.rfdetr_10cls_replay_copper.model", "load_10cls_morph_detector"),
    "PartialLabelSetCriterion": ("models.rfdetr_10cls_replay_copper.loss", "PartialLabelSetCriterion"),
    "build_image_domain_map": ("models.rfdetr_10cls_replay_copper.loss", "build_image_domain_map"),
    "install_partial_label_criterion": ("models.rfdetr_10cls_replay_copper.loss", "install_partial_label_criterion"),
    "Replay10ClsPreflightConfig": ("models.rfdetr_10cls_replay_copper.preflight", "Replay10ClsPreflightConfig"),
    "check_10cls_replay_dataset_integrity": ("models.rfdetr_10cls_replay_copper.preflight", "check_10cls_replay_dataset_integrity"),
    "run_10cls_replay_preflight": ("models.rfdetr_10cls_replay_copper.preflight", "run_10cls_replay_preflight"),
    "Replay10ClsTrainConfig": ("models.rfdetr_10cls_replay_copper.train", "Replay10ClsTrainConfig"),
    "resolve_hardware_training_plan": ("models.rfdetr_10cls_replay_copper.train", "resolve_hardware_training_plan"),
    "run_10cls_replay_training": ("models.rfdetr_10cls_replay_copper.train", "run_10cls_replay_training"),
    "render_10cls_demo_image": ("models.rfdetr_10cls_replay_copper.eval_and_demo", "render_10cls_demo_image"),
    "run_10cls_demo_and_external4_analysis": ("models.rfdetr_10cls_replay_copper.eval_and_demo", "run_10cls_demo_and_external4_analysis"),
    "run_10cls_dual_exam_and_demo": ("models.rfdetr_10cls_replay_copper.eval_and_demo", "run_10cls_dual_exam_and_demo"),
    "run_exam_a_pku_6cls": ("models.rfdetr_10cls_replay_copper.eval_and_demo", "run_exam_a_pku_6cls"),
    "run_exam_b_dspcbsd_9cls": ("models.rfdetr_10cls_replay_copper.eval_and_demo", "run_exam_b_dspcbsd_9cls"),
}

__all__ = sorted(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        mod = import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
