"""統一 10 類純 RGB ＋ 訓練期強色彩域隨機化鎖定版訓練引擎（實驗 5）。

======================================================================
【檔案職責（對照實驗 4，僅更動「純 RGB ＋ 強色彩域隨機化」兩項受控變因）】
1. **與實驗 4 100% 鎖定一致之控制變因**：
   - RF-DETR-Large + `MorphFeatureFusionAdapter`（5ch）+ DINOv2 Backbone DoRA/LoRA；
   - 9→10 無損 Warm-start（自 `pcb_morph_lora_best_merged.pth` 無損承接 `0..8`、背景槽與 `morph_adapter`）；
   - `PartialLabelSetCriterion` 部分標註遮罩損失（`pku` 遮 `{5..8}`、`dspcbsd` 遮 `{9}`）；
   - 1:1 DsPCBSD+ 經驗回放、`640→704`、`epochs=25`、`batch_size=2`、`effective_batch_size=16`、
     `lr=5e-5`、`lr_encoder=1e-4`、`warmup_epochs=1.0`、`weight_decay=1e-4`、`seed=42`、EMA 與 Early Stopping。
2. **本實驗唯二受控改進**：
   - 雙域皆維持 **純原始 RGB**（PKU 不做 Otsu 銅色化，完整保留焊盤／阻焊 3 通道色差與刮痕紋理）；
   - 訓練期鎖定啟用 **強色彩域隨機化（`STRONG_COLOR_AUG_CONFIG` + `augmentation_backend="cpu"`）**：
     `HorizontalFlip(p=0.5)` + `HueSaturationValue(±180°, sat±40, val±15, p=0.6)` +
     `ChannelShuffle(p=0.3)` + `ToGray(p=0.1)`；開訓前自動執行 `verify_strong_color_aug_pipeline()`，
     Fail-Fast 確保全部 4 個 Albumentations 增強器皆真實建構且無任何一個被靜默略過。
3. **純依賴注入接線環境白名單層**：
   - 支援 `extra_callbacks` 與 `resume_ckpt_path`（供 `runtime/ddp_runner.py` 與 `runtime/checkpoint_sync.py` 注入
     Colab / Kaggle / 本機每 Epoch 原子備份與斷線自動續訓），本模組本身不反向匯入 `runtime/`。
======================================================================
"""

from __future__ import annotations

import copy
import gc
import json
import os
import shutil
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from core.constants import DEFAULT_SPLIT_SEED
from core.plot_utils import configure_cjk_font
from core.tiling import TileConfig
from models.rfdetr_10cls_replay_rgb_coloraug.constants import (
    AUGMENTATION_BACKEND,
    EXPERIMENT_PREPROCESS_NAME,
    MORPH_HIDDEN_CHANNELS,
    MORPH_ORIG_RADIUS,
    MORPH_ORIG_REF_SIZE,
    PARTIAL_LABEL_UNLABELED_IDS,
    STRONG_COLOR_AUG_CONFIG,
    TARGET_EFFECTIVE_BATCH_SIZE,
    UNIFIED_10_CLASS_CODES,
    UNIFIED_10_NUM_CLASSES,
)
from models.rfdetr_10cls_replay_rgb_coloraug.loss import install_partial_label_criterion
from models.rfdetr_10cls_replay_rgb_coloraug.model import (
    attach_morph_fusion_adapter,
    build_warm_start_9_to_10_payload,
    is_lora_state_dict,
    load_10cls_rgb_coloraug_detector,
)
from models.rfdetr_10cls_replay_rgb_coloraug.preflight import (
    Replay10ClsRawRGBPreflightConfig,
    run_10cls_rawrgb_preflight,
)


def resolve_hardware_training_plan(
    *,
    batch_size: int,
    devices: int,
    strategy: str = "auto",
    available_gpus: int | None = None,
    target_effective_batch_size: int = TARGET_EFFECTIVE_BATCH_SIZE,
) -> dict[str, Any]:
    """鎖定有效批次大小數學不變量（`batch_size × grad_accum × devices == 16`）。"""
    dev_cnt = int(devices)
    if dev_cnt < 1:
        raise ValueError(f"[FAIL-FAST] devices 必須 >= 1，實得 {devices}（嚴禁無 GPU 退回 CPU）。")
    if available_gpus is not None and dev_cnt > int(available_gpus):
        raise RuntimeError(
            f"[FAIL-FAST] 環境層指定 devices={dev_cnt}，但此機器僅偵測到 {available_gpus} 張 CUDA GPU！"
            "請於步驟 1 調降 NUM_DEVICES_OVERRIDE（例如改為 1）後重跑。"
        )

    denom = int(batch_size) * dev_cnt
    if denom <= 0 or int(target_effective_batch_size) % denom != 0:
        raise ValueError(
            f"[FAIL-FAST] 無法維持鎖定有效批次大小 {target_effective_batch_size}："
            f"batch_size={batch_size} × devices={dev_cnt} = {denom} 無法整除 {target_effective_batch_size}！"
        )
    grad_accum = int(target_effective_batch_size) // denom
    strat = str(strategy or "auto").strip() or "auto"

    trainer_kwargs: dict[str, Any] = {"accelerator": "gpu", "devices": dev_cnt}
    if dev_cnt > 1 or strat != "auto":
        trainer_kwargs["strategy"] = strat

    return {
        "devices": dev_cnt,
        "strategy": strat,
        "batch_size": int(batch_size),
        "grad_accum_steps": grad_accum,
        "effective_batch_size": denom * grad_accum,
        "trainer_kwargs": trainer_kwargs,
    }


def verify_strong_color_aug_pipeline(
    aug_config: Mapping[str, Mapping[str, Any]] = STRONG_COLOR_AUG_CONFIG,
) -> list[str]:
    """Fail-Fast 驗證強色彩域隨機化管線：防止 AlbumentationsWrapper.from_config 靜默略過任何增強器。

    `rfdetr==1.8.3` 之 `AlbumentationsWrapper.from_config()` 在遇參數不相容時只會記錄 warning 並跳過，
    因此開訓前強制驗證全部宣告之增強器都已真實建構，且能在合成 3ch RGB 影像與框上無錯前向通過。
    """
    import torch
    from PIL import Image
    from rfdetr.datasets.transforms import AlbumentationsWrapper

    expected_names = list(aug_config.keys())
    cfg_copy = copy.deepcopy({k: dict(v) for k, v in aug_config.items()})
    wrappers = AlbumentationsWrapper.from_config(cfg_copy)

    actual_names: list[str] = []
    for w in wrappers:
        inner = w.transform.transforms[0] if hasattr(w.transform, "transforms") and w.transform.transforms else None
        actual_names.append(type(inner).__name__ if inner is not None else type(w).__name__)

    if actual_names != expected_names:
        raise RuntimeError(
            f"[FAIL-FAST] 強色彩域隨機化管線建構不完整（可能有增強器被 Albumentations 靜默略過）！\n"
            f"  預期：{expected_names}\n"
            f"  實得：{actual_names}"
        )

    # 執行一次合成 3ch RGB 影像＋邊界框前向測試，驗證輸出維持 3 通道 RGB 且幾何合法
    img = Image.new("RGB", (64, 64), (24, 130, 52))
    tgt: dict[str, Any] = {
        "boxes": torch.tensor([[12.0, 14.0, 44.0, 48.0]], dtype=torch.float32),
        "labels": torch.tensor([0], dtype=torch.int64),
    }
    for w in wrappers:
        img, tgt = w(img, tgt)
        assert img.mode == "RGB" and img.size == (64, 64), f"增強後影像格式異常：{img.mode}, {img.size}"
        assert tgt is not None and tgt["boxes"].shape == (1, 4), f"增強後框形狀異常：{tgt}"

    print(f"[OK] 強色彩域隨機化管線驗證通過（backend={AUGMENTATION_BACKEND} | transforms={actual_names}）")
    return actual_names


@dataclass(frozen=True)
class Replay10ClsRGBColorAugTrainConfig:
    """統一 10 類純 RGB ＋ 強色彩域隨機化鎖定訓練設定（控制變因完全對齊實驗 4）。"""

    experiment_name: str
    pretrain_weights_path: Path   # 既有 9 類實驗組最佳合併權重 pcb_morph_lora_best_merged.pth
    data_root_dir: Path           # 含純 RGB train_mixed_coco/、pku_full_val/、pku_full_test/、dspcbsd_full_val/
    split_manifest_path: Path     # split_manifest_10cls_replay_rawrgb.json
    work_dir: Path
    output_save_dir: Path | None = None

    # 鎖定超參數（與實驗 4 完全一致，嚴禁實驗中途變動）
    train_resolution: int = 640
    eval_resolution: int = 704
    epochs: int = 25
    batch_size: int = 2
    lr: float = 5e-5
    lr_encoder: float = 1e-4
    warmup_epochs: float = 1.0
    weight_decay: float = 1e-4
    checkpoint_interval: int = 5
    seed: int = DEFAULT_SPLIT_SEED
    multi_scale: bool = True
    expanded_scales: bool = True
    use_ema: bool = True
    early_stopping: bool = True
    early_stop_patience: int = 5
    early_stop_min_delta: float = 0.001
    early_stop_use_ema: bool = True

    # 純硬體資源與環境層運維插槽（由環境白名單層 runtime/ddp_runner.py 與 Notebook 步驟 1 注入）
    num_workers: int = 2
    devices: int = 1
    strategy: str = "auto"
    extra_callbacks: tuple[Any, ...] = ()
    resume_ckpt_path: Path | None = None

    tile_config: TileConfig = field(default_factory=TileConfig)


def _summarize_and_assert_trainable_params(model: Any) -> dict[str, tuple[int, int]]:
    """統計並斷言 DINOv2 主幹凍結、LoRA 與 morph_adapter 可訓練。"""
    groups = {
        "morph_adapter": [0, 0],
        "backbone_lora": [0, 0],
        "backbone_base": [0, 0],
        "projector_decoder_head": [0, 0],
    }
    for name, p in model.named_parameters():
        n = p.numel()
        if "morph_adapter" in name:
            g = "morph_adapter"
        elif "backbone.0.encoder" in name:
            g = "backbone_lora" if ("lora_" in name or "lora_magnitude" in name) else "backbone_base"
        else:
            g = "projector_decoder_head"
        groups[g][0] += n
        if p.requires_grad:
            groups[g][1] += n

    total = sum(v[0] for v in groups.values())
    trainable = sum(v[1] for v in groups.values())
    print("=== 模型參數統計（確認 DINOv2 主幹凍結、LoRA 與膨脹／侵蝕融合層可訓練）===")
    for k, (tot, tr) in groups.items():
        pct = (100.0 * tr / tot) if tot > 0 else 0.0
        print(f"  {k:<24} 總參數={tot:>11,} | 可訓練={tr:>11,} ({pct:6.2f}%)")
    print(f"  {'合計':<24} 總參數={total:>11,} | 可訓練={trainable:>11,} ({100.0 * trainable / total:6.2f}%)")

    assert groups["morph_adapter"][1] > 0, "morph_adapter 必須為可訓練！"
    assert groups["backbone_lora"][1] > 0, "backbone LoRA 參數必須存在且可訓練！"
    assert groups["backbone_base"][0] > 0 and groups["backbone_base"][1] == 0, "DINOv2 主幹原權重應為凍結！"
    return {k: (v[0], v[1]) for k, v in groups.items()}


def _plot_training_curves(
    metrics_csv: Path,
    out_png: Path,
    exp_name: str,
    ran_epochs: int,
    early_stopped: bool,
    elapsed_min: float,
) -> Path | None:
    """繪製繁體中文訓練損失與雙域驗證集 Early Stopping mAP 曲線。"""
    if not metrics_csv.is_file():
        print(f"[WARN] 找不到 {metrics_csv}，略過繪製訓練曲線。")
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    configure_cjk_font()
    df = pd.read_csv(metrics_csv)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7))

    if "train/loss_epoch" in df.columns:
        tr = df[["epoch", "train/loss_epoch"]].dropna().groupby("epoch").last().reset_index()
        axes[0].plot(tr["epoch"], tr["train/loss_epoch"], marker="o", linewidth=2, color="#1565C0", label="train/loss")
    elif "train/loss" in df.columns:
        tr = df[["epoch", "train/loss"]].dropna().groupby("epoch").mean().reset_index()
        axes[0].plot(tr["epoch"], tr["train/loss"], marker="o", linewidth=2, color="#1565C0", label="train/loss")
    axes[0].set_title("統一 10 類（純 RGB＋強色彩隨機化）訓練損失", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    best_ep, best_val = None, -1.0
    for col, lbl, color in [
        ("val/mAP_50_95", "雙域驗證集 mAP@50:95 (Live)", "#2E7D32"),
        ("val/ema_mAP_50_95", "雙域驗證集 mAP@50:95 (EMA)", "#D84315"),
    ]:
        if col in df.columns:
            sub = df[["epoch", col]].dropna().groupby("epoch").last().reset_index()
            if len(sub) > 0:
                axes[1].plot(sub["epoch"], sub[col], marker="o", linewidth=2, color=color, label=lbl)
                idx = sub[col].idxmax()
                if col == "val/ema_mAP_50_95" or best_ep is None:
                    best_ep = int(sub.loc[idx, "epoch"])
                    best_val = float(sub.loc[idx, col])
    if best_ep is not None:
        axes[1].axvline(
            best_ep, color="#6A1B9A", linestyle="--", linewidth=1.4, label=f"Best Epoch={best_ep} ({best_val:.4f})"
        )
    axes[1].set_title("Early Stopping 監控：雙域純 RGB 驗證集 mAP@50:95", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("mAP@50:95")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    status_txt = "觸發 Early Stop" if early_stopped else "跑滿設定 Epochs"
    fig.suptitle(
        f"[{exp_name}] 統一 10 類純 RGB＋強色彩隨機化訓練曲線（{status_txt}：Epoch {ran_epochs}，耗時 {elapsed_min:.1f} 分鐘）",
        fontsize=12.0,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] 訓練曲線已儲存：{out_png}")
    return out_png


def run_10cls_rgb_coloraug_training(cfg: Replay10ClsRGBColorAugTrainConfig) -> dict[str, Any]:
    """執行統一 10 類純 RGB ＋ 強色彩域隨機化訓練全流程。"""
    import torch
    from peft import PeftModel
    from pytorch_lightning import seed_everything
    from rfdetr import RFDETRLarge
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer

    # 1. 執行完整 Fail-Fast 急煞檢查（含防誤餵銅色化資料包驗證與 albumentations 套件確認）
    run_10cls_rawrgb_preflight(
        Replay10ClsRawRGBPreflightConfig(
            data_root_dir=cfg.data_root_dir,
            split_manifest_path=cfg.split_manifest_path,
            pretrain_weights_path=cfg.pretrain_weights_path,
            output_save_dir=cfg.output_save_dir,
            require_cuda=True,
            require_output_writable=cfg.output_save_dir is not None,
            require_training_packages=True,
        )
    )

    # 2. 驗證強色彩域隨機化 Albumentations 管線 100% 生效（零靜默略過）
    active_aug_names = verify_strong_color_aug_pipeline(STRONG_COLOR_AUG_CONFIG)

    # 3. 驗證外層傳入之卡數合法性並鎖定有效批次大小 = 16 數學等價
    hw_plan = resolve_hardware_training_plan(
        batch_size=cfg.batch_size,
        devices=cfg.devices,
        strategy=cfg.strategy,
        available_gpus=torch.cuda.device_count(),
    )
    print(
        f"[OK] 有效批次數學鎖定：devices={hw_plan['devices']} | strategy={hw_plan['strategy']} | "
        f"batch_size={cfg.batch_size} × grad_accum={hw_plan['grad_accum_steps']} "
        f"× devices={hw_plan['devices']} = effective_batch {hw_plan['effective_batch_size']} | num_workers={cfg.num_workers}"
    )

    mixed_coco_dir = cfg.data_root_dir / "train_mixed_coco"
    run_output_dir = cfg.work_dir / "runs" / cfg.experiment_name
    saved_models_dir = cfg.work_dir / "saved_models" / cfg.experiment_name
    run_output_dir.mkdir(parents=True, exist_ok=True)
    saved_models_dir.mkdir(parents=True, exist_ok=True)

    # 4. 讀取既有 9 類實驗組最佳合併權重並執行 9→10 無損 Warm-start
    src_ckpt = torch.load(str(cfg.pretrain_weights_path), map_location="cpu", weights_only=False)
    src_sd = src_ckpt["model"] if isinstance(src_ckpt, dict) and "model" in src_ckpt else src_ckpt
    if is_lora_state_dict(src_sd):
        raise RuntimeError(
            f"[FAIL-FAST] 起始權重 {cfg.pretrain_weights_path.name} 為未合併之 Raw LoRA 版！請改用合併版權重。"
        )
    morph_cfg = (src_ckpt.get("morph_config") if isinstance(src_ckpt, dict) else None) or {
        "hidden_channels": MORPH_HIDDEN_CHANNELS,
        "orig_ref_size": MORPH_ORIG_REF_SIZE,
        "orig_morph_radius": MORPH_ORIG_RADIUS,
    }

    seed_everything(cfg.seed, workers=True)

    ref_builder = RFDETRLarge(
        pretrain_weights=None,
        num_classes=UNIFIED_10_NUM_CLASSES,
        resolution=cfg.train_resolution,
        backbone_lora=False,
    )
    base_10cls_sd, morph_sd, warm_report = build_warm_start_9_to_10_payload(
        src_sd,
        ref_builder.model.model,
        require_morph_adapter=True,
    )
    del ref_builder

    warm_start_ckpt_path = run_output_dir / f"_warm_start_10cls_base_pid{os.getpid()}.pth"
    torch.save(
        {
            "model": base_10cls_sd,
            "class_names": list(UNIFIED_10_CLASS_CODES),
            "resolution": cfg.train_resolution,
        },
        str(warm_start_ckpt_path),
    )
    print(f"[OK] 9類→10類無損 Warm-start 起始權重已備妥：{warm_report}")

    # 5. 建置 RF-DETR-Large + Backbone DoRA/LoRA + 5ch Morph Adapter + Strong Color Domain Randomization + Partial-Label
    rfdetr_builder = RFDETRLarge(
        pretrain_weights=str(warm_start_ckpt_path),
        num_classes=UNIFIED_10_NUM_CLASSES,
        resolution=cfg.train_resolution,
        backbone_lora=True,
    )
    model_config = rfdetr_builder.model_config
    model_config.model_name = "RFDETRLarge"

    aug_cfg_plain = copy.deepcopy({k: dict(v) for k, v in STRONG_COLOR_AUG_CONFIG.items()})

    train_config = rfdetr_builder.get_train_config(
        dataset_file="roboflow",
        dataset_dir=str(mixed_coco_dir),
        output_dir=str(run_output_dir),
        class_names=list(UNIFIED_10_CLASS_CODES),
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        grad_accum_steps=hw_plan["grad_accum_steps"],
        lr=cfg.lr,
        lr_encoder=cfg.lr_encoder,
        warmup_epochs=cfg.warmup_epochs,
        weight_decay=cfg.weight_decay,
        use_ema=cfg.use_ema,
        checkpoint_interval=cfg.checkpoint_interval,
        eval_interval=1,
        early_stopping=cfg.early_stopping,
        early_stopping_patience=cfg.early_stop_patience,
        early_stopping_min_delta=cfg.early_stop_min_delta,
        early_stopping_use_ema=cfg.early_stop_use_ema,
        progress_bar="tqdm",
        tensorboard=False,
        run_test=False,
        num_workers=cfg.num_workers,
        multi_scale=cfg.multi_scale,
        expanded_scales=cfg.expanded_scales,
        square_resize_div_64=True,
        log_per_class_metrics=True,
        aug_config=aug_cfg_plain,
        augmentation_backend=AUGMENTATION_BACKEND,
        notes={
            "experiment_name": cfg.experiment_name,
            "preprocess_name": EXPERIMENT_PREPROCESS_NAME,
            "aug_config": aug_cfg_plain,
            "augmentation_backend": AUGMENTATION_BACKEND,
            "partial_label_mask": {k: list(v) for k, v in PARTIAL_LABEL_UNLABELED_IDS.items()},
            "morph_config": morph_cfg,
            "tile_config": cfg.tile_config.to_dict(),
        },
    )

    module = RFDETRModelModule(model_config, train_config)
    adapter = attach_morph_fusion_adapter(
        module.model,
        hidden_channels=morph_cfg["hidden_channels"],
        orig_ref_size=morph_cfg["orig_ref_size"],
        orig_morph_radius=morph_cfg["orig_morph_radius"],
    )
    adapter.load_state_dict(morph_sd, strict=True)
    print("[OK] 已從 9 類實驗組權重 100% 無損承接 MorphFeatureFusionAdapter（strict=True）！")

    crit = install_partial_label_criterion(
        module,
        train_coco_json=mixed_coco_dir / "train" / "_annotations.coco.json",
        valid_coco_json=mixed_coco_dir / "valid" / "_annotations.coco.json",
    )
    print(
        f"[OK] 已啟用 PartialLabelSetCriterion（ia_bce_loss={crit.ia_bce_loss} | "
        f"mapped_images={len(crit._image_id_to_domain)} | unlabeled_masks={PARTIAL_LABEL_UNLABELED_IDS}）"
    )
    _summarize_and_assert_trainable_params(module.model)

    # 6. 啟動訓練（支援單卡與雙卡 DDP 自動加速，以及由環境層注入之 extra_callbacks / resume_ckpt_path）
    datamodule = RFDETRDataModule(model_config, train_config)
    trainer = build_trainer(train_config, model_config, **hw_plan["trainer_kwargs"])
    if cfg.extra_callbacks:
        trainer.callbacks.extend(cfg.extra_callbacks)

    resume_ckpt_arg: str | None = None
    if cfg.resume_ckpt_path is not None:
        rp = Path(cfg.resume_ckpt_path)
        if not rp.is_file() or rp.stat().st_size == 0:
            raise FileNotFoundError(f"[FAIL-FAST] 指定的續訓 checkpoint 不存在或為空：{rp}")
        resume_ckpt_arg = str(rp)
        print(f"[RESUME] 將從中繼 checkpoint 接續訓練：{resume_ckpt_arg}")

    print(
        f"\n開始統一 10 類（純 RGB＋強色彩域隨機化）回放微調訓練 [{cfg.experiment_name}]（max_epochs={cfg.epochs}, "
        f"devices={hw_plan['devices']}, strategy={hw_plan['strategy']}, eff_batch={hw_plan['effective_batch_size']}, "
        f"aug={active_aug_names}, resume={resume_ckpt_arg is not None}）..."
    )
    t0 = time.time()
    trainer.fit(module, datamodule, ckpt_path=resume_ckpt_arg)
    elapsed_min = round((time.time() - t0) / 60.0, 2)
    ran_epochs = int(trainer.current_epoch)
    early_stopped = bool(trainer.should_stop) and (ran_epochs < cfg.epochs)
    is_global_zero = bool(getattr(trainer, "is_global_zero", True))
    print(
        f"\n[OK] 訓練結束！耗時 {elapsed_min:.1f} 分鐘 | 實際 Epochs: {ran_epochs}/{cfg.epochs} | "
        f"觸發 Early Stop: {early_stopped}"
    )

    del trainer, module, datamodule
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not is_global_zero:
        return {"skipped_non_zero_rank": True}

    # 7. 繪製訓練曲線
    metrics_csv = run_output_dir / "metrics.csv"
    if not metrics_csv.is_file():
        found_csvs = sorted(run_output_dir.rglob("metrics.csv"))
        metrics_csv = found_csvs[-1] if found_csvs else metrics_csv
    curve_png = _plot_training_curves(
        metrics_csv,
        saved_models_dir / "training_curves.png",
        cfg.experiment_name,
        ran_epochs,
        early_stopped,
        elapsed_min,
    )

    # 8. 匯出 Raw LoRA 與 Merged 合併版 10 類最佳權重 + model_metadata.json
    best_candidates = [
        run_output_dir / "checkpoint_best_total.pth",
        run_output_dir / "checkpoint_best_ema.pth",
        run_output_dir / "checkpoint_best_regular.pth",
    ]
    src_best_path = next((p for p in best_candidates if p.is_file()), None)
    if src_best_path is None:
        raise FileNotFoundError(f"[FAIL-FAST] 在 {run_output_dir} 找不到任何最佳權重 checkpoint！")

    raw_ckpt = torch.load(str(src_best_path), map_location="cpu", weights_only=False)
    raw_sd = raw_ckpt["model"]
    best_epoch = int(raw_ckpt.get("epoch", -1))

    metrics_summary = {
        "ran_epochs": ran_epochs,
        "max_epochs": cfg.epochs,
        "early_stopped": early_stopped,
        "train_elapsed_min": elapsed_min,
        "best_epoch": best_epoch,
        "source_checkpoint": src_best_path.name,
        "resumed_from_ckpt": Path(resume_ckpt_arg).name if resume_ckpt_arg else None,
    }

    raw_out = saved_models_dir / f"{cfg.experiment_name}_best_raw.pth"
    common_meta = {
        "args": raw_ckpt.get("args"),
        "model_config": raw_ckpt.get("model_config"),
        "model_name": "RFDETRLarge",
        "experiment_name": cfg.experiment_name,
        "preprocess_name": EXPERIMENT_PREPROCESS_NAME,
        "aug_config": aug_cfg_plain,
        "augmentation_backend": AUGMENTATION_BACKEND,
        "class_names": list(UNIFIED_10_CLASS_CODES),
        "resolution": cfg.train_resolution,
        "train_resolution": cfg.train_resolution,
        "eval_resolution": cfg.eval_resolution,
        "use_morph_adapter": True,
        "use_backbone_lora": True,
        "morph_config": morph_cfg,
        "tile_config": cfg.tile_config.to_dict(),
        "partial_label_unlabeled_ids": {k: list(v) for k, v in PARTIAL_LABEL_UNLABELED_IDS.items()},
        "epoch": best_epoch,
        "metrics_summary": metrics_summary,
    }
    torch.save({**common_meta, "model": raw_sd, "is_lora": True}, str(raw_out))

    tmp_det, _ = load_10cls_rgb_coloraug_detector(raw_out, device="cpu", eval_resolution=cfg.eval_resolution)
    enc = tmp_det._detr.model.model.backbone[0].encoder
    if isinstance(enc, PeftModel):
        tmp_det._detr.model.model.backbone[0].encoder = enc.merge_and_unload()
    merged_sd = tmp_det._detr.model.model.state_dict()
    del tmp_det
    gc.collect()

    merged_out = saved_models_dir / f"{cfg.experiment_name}_best_merged.pth"
    torch.save({**common_meta, "model": merged_sd, "is_lora": False}, str(merged_out))

    _verify_det, _ = load_10cls_rgb_coloraug_detector(merged_out, device="cuda", eval_resolution=cfg.eval_resolution)
    del _verify_det
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[OK] Raw 與 Merged 統一 10 類（純 RGB＋強色彩隨機化）權重匯出且 strict=True 回讀驗證通過：{merged_out.name}")

    metadata_out = saved_models_dir / "model_metadata.json"
    metadata = {
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "experiment_name": cfg.experiment_name,
        "preprocess_name": EXPERIMENT_PREPROCESS_NAME,
        "aug_config": aug_cfg_plain,
        "augmentation_backend": AUGMENTATION_BACKEND,
        "base_weights_used": cfg.pretrain_weights_path.name,
        "warm_start_report": warm_report,
        "partial_label_unlabeled_ids": {k: list(v) for k, v in PARTIAL_LABEL_UNLABELED_IDS.items()},
        "architecture": (
            "RFDETRLarge + MorphFeatureFusionAdapter (5ch) + Backbone DoRA/LoRA "
            "(10-class replay, pure RGB + strong color domain randomization)"
        ),
        "class_names": list(UNIFIED_10_CLASS_CODES),
        "num_classes": UNIFIED_10_NUM_CLASSES,
        "train_resolution": cfg.train_resolution,
        "eval_resolution": cfg.eval_resolution,
        "morph_config": morph_cfg,
        "tile_config": cfg.tile_config.to_dict(),
        "hyperparams": {
            "epochs": cfg.epochs,
            "batch_size": cfg.batch_size,
            "grad_accum_steps": hw_plan["grad_accum_steps"],
            "devices": hw_plan["devices"],
            "strategy": hw_plan["strategy"],
            "num_workers": cfg.num_workers,
            "effective_batch_size": hw_plan["effective_batch_size"],
            "lr": cfg.lr,
            "lr_encoder": cfg.lr_encoder,
            "warmup_epochs": cfg.warmup_epochs,
            "weight_decay": cfg.weight_decay,
            "multi_scale": cfg.multi_scale,
            "expanded_scales": cfg.expanded_scales,
            "early_stopping_patience": cfg.early_stop_patience,
            "early_stopping_min_delta": cfg.early_stop_min_delta,
            "seed": cfg.seed,
            "augmentation_backend": AUGMENTATION_BACKEND,
            "aug_config": aug_cfg_plain,
        },
        "metrics_summary": metrics_summary,
        "files": {"raw_lora": raw_out.name, "merged": merged_out.name},
    }
    metadata_out.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    # 9. 防斷線即時備份至持久輸出目錄
    if cfg.output_save_dir is not None:
        cfg.output_save_dir.mkdir(parents=True, exist_ok=True)
        to_backup = [raw_out, merged_out, metadata_out]
        if curve_png is not None and curve_png.is_file():
            to_backup.append(curve_png)
        if metrics_csv.is_file():
            to_backup.append(metrics_csv)
        for fp in to_backup:
            dst = cfg.output_save_dir / fp.name
            shutil.copy2(str(fp), str(dst))
            print(f"[BACKUP] 已安全備份至輸出目錄：{dst}")

    return {
        "raw_weights": raw_out,
        "merged_weights": merged_out,
        "metadata_path": metadata_out,
        "metrics_summary": metrics_summary,
        "hardware_plan": hw_plan,
    }


def _run_hardware_plan_self_test() -> None:
    """離線單元測試：驗證有效批次=16 數學等價反算、非法卡數 Fail-Fast 與強色彩設定結構。"""
    p1 = resolve_hardware_training_plan(batch_size=2, devices=1, strategy="auto", available_gpus=1)
    assert p1["devices"] == 1 and p1["grad_accum_steps"] == 8 and p1["effective_batch_size"] == 16 and p1["strategy"] == "auto"

    p2 = resolve_hardware_training_plan(batch_size=2, devices=2, strategy="ddp", available_gpus=2)
    assert p2["devices"] == 2 and p2["grad_accum_steps"] == 4 and p2["effective_batch_size"] == 16 and p2["strategy"] == "ddp"

    for bad_kwargs in (
        {"batch_size": 2, "devices": 2, "available_gpus": 1},
        {"batch_size": 2, "devices": 3, "available_gpus": 3},
        {"batch_size": 2, "devices": 0, "available_gpus": 1},
    ):
        try:
            resolve_hardware_training_plan(**bad_kwargs)
            raise AssertionError(f"預期應報錯卻通過：{bad_kwargs}")
        except (ValueError, RuntimeError):
            pass

    assert AUGMENTATION_BACKEND == "cpu"
    assert list(STRONG_COLOR_AUG_CONFIG.keys()) == [
        "HorizontalFlip",
        "HueSaturationValue",
        "ChannelShuffle",
        "ToGray",
    ]
    print("[OK] models/rfdetr_10cls_replay_rgb_coloraug/train.py 有效批次=16 鎖定與增強設定自檢通過！")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    _run_hardware_plan_self_test()
