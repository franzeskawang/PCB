"""跨平台環境層運維工具套件（`runtime/`，屬於環境白名單，模型無關、類別數無關）。

提供：
- `runtime/checkpoint_sync.py`：三平台（Colab / Kaggle / 本機）通用每 Epoch 原子備份（Best & Last）與斷線自動續訓。
- `runtime/ddp_runner.py`：自動偵測單／雙卡並於雙卡環境以正規 `torchrun` 獨立行程啟動原生 DDP（避開 Jupyter `spawn` 死鎖）。
"""

from runtime.checkpoint_sync import (
    CheckpointSyncConfig,
    PeriodicCheckpointSyncCallback,
    build_checkpoint_sync_bundle,
    prepare_resume_state,
)
from runtime.ddp_runner import inspect_cuda_hardware, resolve_auto_gpu_devices, run_training_with_auto_gpu

__all__ = [
    "CheckpointSyncConfig",
    "PeriodicCheckpointSyncCallback",
    "build_checkpoint_sync_bundle",
    "inspect_cuda_hardware",
    "prepare_resume_state",
    "resolve_auto_gpu_devices",
    "run_training_with_auto_gpu",
]
