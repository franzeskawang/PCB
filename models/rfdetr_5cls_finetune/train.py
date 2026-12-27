"""[本機留存備查] 早期外部 5 類微調消融（銅色化 vs 純原圖）訓練引擎（`models/rfdetr_5cls_finetune/train.py`）。

======================================================================
【檔案職責（歷史留存版；現行實驗 2 & 3 已升級為 `models/rfdetr_6cls_finetune/train.py`）】
本模組確保早期外部 5 類微調消融組 A（銅色化）與消融組 B（純原圖）的訓練細節 **100% 一字不差鎖定**：
1. 相同底座架構：RF-DETR-Large + `MorphFeatureFusionAdapter`（5ch）+ Backbone DoRA/LoRA。
2. 相同起始權重與 Warm-start 切片：從同一份 9 類起始權重（既有 9 類實驗組 `pcb_morph_lora_best_merged.pth`
   或官方 9 類 BoardEye）精準承接前 5 類分類頭 `[:5]`（外加末位背景槽）與已學得之 `morph_adapter` 權重。
3. 相同訓練超參數、相同隨機種子（`seed=42`）、相同 EMA 與 Early Stopping（監控 `val/ema_mAP_50_95`）。
4. 只產出最必要訓練紀錄（`metrics.csv`、繁體中文 `training_curves.png`、Raw LoRA 版權重、
   Merged 合併版權重、`model_metadata.json`），訓練完成立刻執行 Raw vs Merged 回讀一致性驗證，
   並全數即時備份至跨平台輸出目錄（Colab Drive / Kaggle `/kaggle/working/outputs/` / 本機）防斷線蒸發。

【相依關係】
- 上游依賴：`core/constants.py`、`core/tiling.py`、`core/preflight.py`、`core/plot_utils.py`、
  `models/rfdetr_5cls_finetune/constants.py`、`models/rfdetr_5cls_finetune/model.py`、`rfdetr[train,lora]==1.8.3`、`peft`、`pytorch_lightning`。
- 下游被誰呼叫：
  * `notebooks/PCB_外部5類_微調_銅色化前處理.ipynb`（留存備查，傳入 `tiles_coco_copper`）
  * `notebooks/PCB_外部5類_微調_無前處理原圖.ipynb`（留存備查，傳入 `tiles_coco_raw`）

【本機禁令】
- 嚴禁於組長本機執行本模組之訓練函式；本機僅允許 `py_compile` 靜態語法檢查。
======================================================================
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from core.constants import (
    DEFAULT_SPLIT_SEED,
    EXCLUDED_DIR_NAMES,
    LOCKED_RFDETR_VERSION,
    LOCKED_SUPERVISION_VERSION,
    SPLIT_6_2_2_TEST_BOARD_IDS,
    SPLIT_6_2_2_TRAIN_BOARD_IDS,
    SPLIT_6_2_2_VAL_BOARD_IDS,
)
from core.plot_utils import configure_cjk_font
from core.preflight import DatasetCheckSpec, PreflightConfig, run_preflight_checks
from core.tiling import TileConfig
from models.rfdetr_5cls_finetune.constants import (
    PKU5_CLASS_CODES,
    PKU5_EXCLUDED_XML_NAMES,
    PKU5_EXPECTED_RAW_IMAGE_COUNT,
    PKU5_NUM_CLASSES,
)
from models.rfdetr_5cls_finetune.model import (
    attach_morph_fusion_adapter,
    build_warm_start_9_to_5_payload,
    is_lora_state_dict,
    load_5cls_morph_detector,
)


TARGET_EFFECTIVE_BATCH_SIZE = 16


def resolve_hardware_training_plan(
    *,
    batch_size: int,
    devices: int,
    strategy: str = "auto",
    available_gpus: int | None = None,
    target_effective_batch_size: int = TARGET_EFFECTIVE_BATCH_SIZE,
) -> dict[str, Any]:
    """鎖定有效批次大小數學不變量（`batch_size × grad_accum × devices == 16`）。

    核心模型層不做硬體自動偵測與卡數決策：`devices` 與 `strategy` 均由環境白名單層
    （Notebook 步驟 1 ＋ `runtime/ddp_runner.py`）傳入；此處只驗證合法性並反算
    `grad_accum_steps`，確保單卡與多卡的數學梯度 100% 等價。
    """
    dev_cnt = int(devices)
    if dev_cnt < 1:
        raise ValueError(f"[FAIL-FAST] devices 必須 >= 1，實得 {devices}（嚴禁無 GPU 退回 CPU）。")
    if available_gpus is not None and dev_cnt > int(available_gpus):
        raise RuntimeError(
            f"[FAIL-FAST] 步驟 1 指定 NUM_DEVICES={dev_cnt}，但此機器僅偵測到 {available_gpus} 張 CUDA GPU！"
            "請於步驟 1 調降 NUM_DEVICES（例如改回 1）後重跑。"
        )
    denom = int(batch_size) * dev_cnt
    if denom <= 0 or int(target_effective_batch_size) % denom != 0:
        raise ValueError(
            f"[FAIL-FAST] 無法維持鎖定有效批次大小 {target_effective_batch_size}："
            f"batch_size={batch_size} × devices={dev_cnt} = {denom} 無法整除 {target_effective_batch_size}！"
        )
    grad_accum = int(target_effective_batch_size) // denom
    strat = str(strategy or "auto")
    trainer_kwargs: dict[str, Any] = {"accelerator": "gpu", "devices": dev_cnt}
    if dev_cnt > 1 or strat != "auto":
        trainer_kwargs["strategy"] = strat
    return {
        "devices": dev_cnt,
        "strategy": strat,
        "grad_accum_steps": grad_accum,
        "effective_batch_size": denom * grad_accum,
        "trainer_kwargs": trainer_kwargs,
    }


@dataclass(frozen=True)
class Finetune5ClsConfig:
    """外部 5 類微調訓練鎖定設定（早期 5 類消融組 A 與 B 除路徑、名稱、preprocess_name 與純硬體資源外其餘全鎖定）。"""

    experiment_name: str
    preprocess_name: str          # "otsu_copper" 或 "raw_rgb"
    pretrain_weights_path: Path   # 9 類起始權重路徑（建議使用既有 9 類實驗組 merged 權重，兩組務必同一份）
    tiles_coco_dir: Path          # tiles_coco_copper 或 tiles_coco_raw
    full_val_dir: Path
    full_test_dir: Path
    split_manifest_path: Path
    work_dir: Path
    output_save_dir: Path | None = None

    # 鎖定超參數（外部 5 類消融組 A & B 嚴格控制變因一致，禁止修改）
    train_resolution: int = 640
    eval_resolution: int = 704    # 與既有實驗組／對照組同口徑（載入 640 骨架後 DINOv2 bicubic 至 704）
    epochs: int = 25
    batch_size: int = 2
    grad_accum_steps: int = 8     # 單卡預設 8；實際訓練時依 devices 鎖定有效 batch = 16
    lr: float = 5e-5
    lr_encoder: float = 1e-4
    warmup_epochs: float = 1.0
    weight_decay: float = 1e-4
    checkpoint_interval: int = 5
    # 純硬體資源與環境層運維插槽（由 Notebook 環境層注入，不影響實驗數學變因，本模組不匯入 runtime/）
    num_workers: int = 2
    devices: int = 1
    strategy: str = "auto"
    extra_callbacks: tuple[Any, ...] = ()
    resume_ckpt_path: Path | None = None
    seed: int = DEFAULT_SPLIT_SEED
    multi_scale: bool = True
    expanded_scales: bool = True
    use_ema: bool = True
    early_stopping: bool = True
    early_stop_patience: int = 5
    early_stop_min_delta: float = 0.001
    early_stop_use_ema: bool = True
    tile_config: TileConfig = field(default_factory=TileConfig)


def _summarize_and_assert_trainable_params(model: Any) -> dict[str, tuple[int, int]]:
    """統計並斷言各模組凍結與可訓練狀態（確認 DINOv2 主幹凍結、LoRA 與 morph_adapter 可訓練）。"""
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
    print("=== 模型參數統計（確認 LoRA 主幹凍結與膨脹／侵蝕融合層狀態）===")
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
    """繪製最必要之訓練損失與 Early Stopping 驗證 mAP 曲線（支援繁體中文）。"""
    if not metrics_csv.is_file():
        print(f"[WARN] 找不到 {metrics_csv}，略過繪製訓練曲線。")
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    configure_cjk_font()
    df = pd.read_csv(metrics_csv)
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))

    if "train/loss_epoch" in df.columns:
        tr = df[["epoch", "train/loss_epoch"]].dropna().groupby("epoch").last().reset_index()
        axes[0].plot(tr["epoch"], tr["train/loss_epoch"], marker="o", linewidth=2, color="#1565C0", label="train/loss")
    elif "train/loss" in df.columns:
        tr = df[["epoch", "train/loss"]].dropna().groupby("epoch").mean().reset_index()
        axes[0].plot(tr["epoch"], tr["train/loss"], marker="o", linewidth=2, color="#1565C0", label="train/loss")
    axes[0].set_title("訓練損失（Train Loss）", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    best_ep, best_val = None, -1.0
    for col, lbl, color in [
        ("val/mAP_50_95", "驗證切片 mAP@50:95 (Live)", "#2E7D32"),
        ("val/ema_mAP_50_95", "驗證切片 mAP@50:95 (EMA)", "#D84315"),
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
        axes[1].axvline(best_ep, color="#6A1B9A", linestyle="--", linewidth=1.4, label=f"Best Epoch={best_ep} ({best_val:.4f})")
    axes[1].set_title("Early Stopping 監控：驗證切片 mAP@50:95", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("mAP@50:95")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    status_txt = "觸發 Early Stop" if early_stopped else "跑滿設定 Epochs"
    fig.suptitle(
        f"[{exp_name}] 微調訓練曲線（{status_txt}：Epoch {ran_epochs}，耗時 {elapsed_min:.1f} 分鐘）",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[OK] 訓練曲線已儲存：{out_png}")
    return out_png


def run_5cls_finetune_training(cfg: Finetune5ClsConfig) -> dict[str, Any]:
    """執行外部 5 類微調訓練全流程（Preflight → 9→5 Warm-start → 訓練 → Raw/Merged 匯出與跨平台備份）。"""
    import torch
    from peft import PeftModel
    from pytorch_lightning import seed_everything
    from rfdetr import RFDETRLarge
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer

    # 1. 強制 Fail-Fast 檢查（禁止跳過 GPU、套件、防洩漏、起始權重與輸出目錄寫入檢查）
    run_preflight_checks(
        PreflightConfig(
            dataset=DatasetCheckSpec(
                split_manifest_path=cfg.split_manifest_path,
                expected_classes=tuple(PKU5_CLASS_CODES),
                tiles_coco_dir=cfg.tiles_coco_dir,
                full_eval_dirs={"val": cfg.full_val_dir, "test": cfg.full_test_dir},
                expected_split_boards={
                    "train": SPLIT_6_2_2_TRAIN_BOARD_IDS,
                    "val": SPLIT_6_2_2_VAL_BOARD_IDS,
                    "test": SPLIT_6_2_2_TEST_BOARD_IDS,
                },
                expected_total_raw_images=PKU5_EXPECTED_RAW_IMAGE_COUNT,
                banned_names=EXCLUDED_DIR_NAMES + PKU5_EXCLUDED_XML_NAMES,
                label="pku_5cls_6_2_2",
            ),
            output_save_dir=cfg.output_save_dir,
            required_files=(cfg.pretrain_weights_path,),
            require_cuda=True,
            require_output_writable=cfg.output_save_dir is not None,
            required_packages={
                "rfdetr": LOCKED_RFDETR_VERSION,
                "supervision": LOCKED_SUPERVISION_VERSION,
                "peft": None,
                "pytorch-lightning": None,
                "pycocotools": None,
            },
        )
    )

    hw_plan = resolve_hardware_training_plan(
        batch_size=cfg.batch_size,
        devices=cfg.devices,
        strategy=cfg.strategy,
        available_gpus=torch.cuda.device_count(),
    )
    print(
        f"[OK] 硬體訓練配置鎖定：devices={hw_plan['devices']} | strategy={hw_plan['strategy']} | "
        f"batch_size={cfg.batch_size} × grad_accum={hw_plan['grad_accum_steps']} × devices={hw_plan['devices']} "
        f"= effective_batch {hw_plan['effective_batch_size']} | num_workers={cfg.num_workers}"
    )

    # 2. 準備工作目錄並讀取 9 類起始權重（若是 Raw LoRA 權重會先報錯提醒使用 Merged 版以確保安全遷移）
    run_output_dir = cfg.work_dir / "runs" / cfg.experiment_name
    saved_models_dir = cfg.work_dir / "saved_models" / cfg.experiment_name
    run_output_dir.mkdir(parents=True, exist_ok=True)
    saved_models_dir.mkdir(parents=True, exist_ok=True)

    src_ckpt = torch.load(str(cfg.pretrain_weights_path), map_location="cpu", weights_only=False)
    src_sd = src_ckpt["model"] if isinstance(src_ckpt, dict) and "model" in src_ckpt else src_ckpt
    if is_lora_state_dict(src_sd):
        raise RuntimeError(
            f"[FAIL-FAST] 起始權重 {cfg.pretrain_weights_path.name} 為未合併之 Raw LoRA 版！\n"
            "請改用合併版權重（如 pcb_morph_lora_best_merged.pth 或官方 checkpoint_best_ema.pth）再套用新一輪 LoRA 微調。"
        )
    # 沿用起始權重內的 morph_config（若起始權重為 9 類實驗組則自動承接相同 ref_size/radius；否則使用預設）
    morph_cfg = (src_ckpt.get("morph_config") if isinstance(src_ckpt, dict) else None) or {
        "hidden_channels": 16,
        "orig_ref_size": 226,
        "orig_morph_radius": 1,
    }

    seed_everything(cfg.seed, workers=True)

    # 3. 產生 5 類 Warm-start 起始權重檔，讓 rfdetr==1.8.3 走原生官方路徑載入並套用 backbone_lora=True
    #    （100% 沿用 legacy/PCB_實驗組_膨脹侵蝕.ipynb 已驗證通過之 RFDETRModelModule 建置流程）
    ref_builder = RFDETRLarge(
        pretrain_weights=None,
        num_classes=PKU5_NUM_CLASSES,
        resolution=cfg.train_resolution,
        backbone_lora=False,
    )
    base_5cls_sd, morph_sd, warm_report = build_warm_start_9_to_5_payload(
        src_sd, ref_builder.model.model, num_keep_classes=PKU5_NUM_CLASSES
    )
    del ref_builder

    warm_start_ckpt_path = run_output_dir / f"_warm_start_5cls_base_pid{os.getpid()}.pth"
    torch.save(
        {
            "model": base_5cls_sd,
            "class_names": list(PKU5_CLASS_CODES),
            "resolution": cfg.train_resolution,
        },
        str(warm_start_ckpt_path),
    )
    print(f"[OK] 9類→5類 Warm-start 起始權重已備妥：{warm_report}")

    rfdetr_builder = RFDETRLarge(
        pretrain_weights=str(warm_start_ckpt_path),
        num_classes=PKU5_NUM_CLASSES,
        resolution=cfg.train_resolution,
        backbone_lora=True,
    )
    model_config = rfdetr_builder.model_config
    model_config.model_name = "RFDETRLarge"

    train_config = rfdetr_builder.get_train_config(
        dataset_file="roboflow",
        dataset_dir=str(cfg.tiles_coco_dir),
        output_dir=str(run_output_dir),
        class_names=PKU5_CLASS_CODES,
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
        notes={
            "experiment_name": cfg.experiment_name,
            "preprocess_name": cfg.preprocess_name,
            "morph_config": morph_cfg,
            "tile_config": cfg.tile_config.to_dict(),
        },
    )

    # RFDETRModelModule 內部依序完成：build 5 類骨架 -> load warm_start_5cls_base.pth -> apply_lora()
    module = RFDETRModelModule(model_config, train_config)
    adapter = attach_morph_fusion_adapter(
        module.model,
        hidden_channels=morph_cfg["hidden_channels"],
        orig_ref_size=morph_cfg["orig_ref_size"],
        orig_morph_radius=morph_cfg["orig_morph_radius"],
    )
    if morph_sd:
        adapter.load_state_dict(morph_sd, strict=True)
        print("[OK] 已從 9 類實驗組權重完整承接 MorphFeatureFusionAdapter 權重（strict=True）！")
    else:
        print("[OK] 起始權重為純 3ch BoardEye，MorphFeatureFusionAdapter 維持 Zero-Init 啟動！")
    _summarize_and_assert_trainable_params(module.model)

    # 4. 啟動訓練（含 tqdm、EMA、Early Stopping 與由環境層注入之 extra_callbacks / resume_ckpt_path）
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
        f"\n開始外部 5 類微調訓練 [{cfg.experiment_name}]（preprocess={cfg.preprocess_name}, "
        f"max_epochs={cfg.epochs}, devices={hw_plan['devices']}, eff_batch={hw_plan['effective_batch_size']}, "
        f"resume={resume_ckpt_arg is not None}）..."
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

    # 5. 找出 metrics.csv 並繪製必要訓練曲線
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

    # 6. 匯出 Raw LoRA 與 Merged 合併最佳權重＋model_metadata.json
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
    }

    raw_out = saved_models_dir / f"{cfg.experiment_name}_best_raw.pth"
    common_meta = {
        "args": raw_ckpt.get("args"),
        "model_config": raw_ckpt.get("model_config"),
        "model_name": "RFDETRLarge",
        "experiment_name": cfg.experiment_name,
        "preprocess_name": cfg.preprocess_name,
        "class_names": list(PKU5_CLASS_CODES),
        "resolution": cfg.train_resolution,
        "train_resolution": cfg.train_resolution,
        "eval_resolution": cfg.eval_resolution,
        "use_morph_adapter": True,
        "use_backbone_lora": True,
        "morph_config": morph_cfg,
        "tile_config": cfg.tile_config.to_dict(),
        "epoch": best_epoch,
        "metrics_summary": metrics_summary,
    }
    torch.save({**common_meta, "model": raw_sd, "is_lora": True}, str(raw_out))

    # 透過 load_5cls_morph_detector 合併 LoRA 匯出 Merged 推論權重
    tmp_det, _ = load_5cls_morph_detector(raw_out, device="cpu", eval_resolution=cfg.eval_resolution)
    enc = tmp_det._detr.model.model.backbone[0].encoder
    if isinstance(enc, PeftModel):
        tmp_det._detr.model.model.backbone[0].encoder = enc.merge_and_unload()
    merged_sd = tmp_det._detr.model.model.state_dict()
    del tmp_det

    merged_out = saved_models_dir / f"{cfg.experiment_name}_best_merged.pth"
    torch.save({**common_meta, "model": merged_sd, "is_lora": False}, str(merged_out))

    # 驗證 Merged 權重可 strict=True 離線回讀
    _verify_det, _ = load_5cls_morph_detector(merged_out, device="cuda", eval_resolution=cfg.eval_resolution)
    del _verify_det
    print(f"[OK] Raw 與 Merged 權重匯出且 strict=True 回讀驗證通過：{merged_out.name}")

    metadata_out = saved_models_dir / "model_metadata.json"
    metadata = {
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "experiment_name": cfg.experiment_name,
        "preprocess_name": cfg.preprocess_name,
        "base_weights_used": cfg.pretrain_weights_path.name,
        "warm_start_report": warm_report,
        "architecture": "RFDETRLarge + MorphFeatureFusionAdapter (5ch) + Backbone DoRA/LoRA",
        "class_names": list(PKU5_CLASS_CODES),
        "num_classes": PKU5_NUM_CLASSES,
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
        },
        "metrics_summary": metrics_summary,
        "files": {"raw_lora": raw_out.name, "merged": merged_out.name},
    }
    metadata_out.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    # 7. 防斷線即時備份至輸出目錄（Colab Drive / Kaggle /kaggle/working/outputs / 本機）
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
    }
