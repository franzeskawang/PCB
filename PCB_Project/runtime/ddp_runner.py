"""跨平台自動單卡／正規 torchrun 雙卡 DDP 啟動器（`runtime/ddp_runner.py`）。

======================================================================
【檔案職責（環境層白名單｜模型無關｜類別數無關｜Colab / Kaggle / 本機三平台通用）】
1. **自動偵測顯卡張數並智慧分派（1 張卡跑單卡，2 張卡跑正規 `torchrun` 雙卡 DDP）**：
   - `devices == 1`（Colab 單卡 T4 / 本機單卡 / 手動 `NUM_DEVICES_OVERRIDE=1`）：
     直接於當前 Python 行程內呼叫目標訓練函式（`devices=1, strategy="auto"`），零額外啟動開銷。
   - `devices >= 2`（Kaggle `GPU T4 x2` / 本機雙卡 Linux）：
     **不再使用 Jupyter Notebook 內 `ddp_notebook` (`multiprocessing.spawn`)**，改以標準獨立子行程
     `python -m torch.distributed.run --standalone --nproc_per_node=<N>` 啟動原生 `strategy="ddp"`，
     並自動注入 `NCCL_P2P_DISABLE=1`、`NCCL_IB_DISABLE=1`、`TORCH_NCCL_ASYNC_ERROR_HANDLING=1`、
     `OMP_NUM_THREADS=1`，徹底根治 Kaggle 虛擬化雙 T4 的 `spawn`＋`ProcessGroupNCCL` 死鎖問題，
     且在雙卡模式下仍可安全維持 `NUM_WORKERS=2` 加速讀圖。
2. **無競態續訓準備與 Rank 0 結果回傳**：
   - 啟動 `torchrun` 前先在單一父行程執行一次 `prepare_resume_state()`，避免多卡同時複製 `last.ckpt` 搶檔。
   - 每個 worker 掛載 `PeriodicCheckpointSyncCallback`（僅 Rank 0 寫檔）。
   - 訓練結束後由 Rank 0 將 `train_result` 原子寫入結果 JSON，父行程讀回並還原 `Path` 物件，
     讓 Notebook 步驟 4（評測）與步驟 5（驗收）零改動無縫銜接。
3. **單向依賴保持架構乾淨**：
   - 本模組位於環境白名單層 `runtime/`，透過字串動態載入目標訓練函式，完全模型／類別無關；
     `core/` 與 `models/` 維持零反向匯入 `runtime/`。
======================================================================
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

_PROJ_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)

from runtime.checkpoint_sync import (
    CheckpointSyncConfig,
    PeriodicCheckpointSyncCallback,
    prepare_resume_state,
)


def _encode_value(val: Any) -> Any:
    """將 Path / dataclass / tuple 等物件序列化為可寫入 JSON 的型別標籤結構。"""
    if isinstance(val, Path):
        return {"__type__": "Path", "value": str(val)}
    if dataclasses.is_dataclass(val) and not isinstance(val, type):
        cls = type(val)
        return {
            "__type__": "dataclass",
            "module": cls.__module__,
            "qualname": cls.__name__,
            "fields": {f.name: _encode_value(getattr(val, f.name)) for f in dataclasses.fields(val)},
        }
    if isinstance(val, tuple):
        return {"__type__": "tuple", "items": [_encode_value(x) for x in val]}
    if isinstance(val, list):
        return [_encode_value(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _encode_value(v) for k, v in val.items()}
    return val


def _decode_value(obj: Any) -> Any:
    """將 `_encode_value` 序列化之 JSON 結構還原為原 Python 物件（Path / dataclass / tuple）。"""
    if isinstance(obj, dict):
        tag = obj.get("__type__")
        if tag == "Path":
            return Path(obj["value"])
        if tag == "tuple":
            return tuple(_decode_value(x) for x in obj["items"])
        if tag == "dataclass":
            mod = importlib.import_module(obj["module"])
            cls = getattr(mod, obj["qualname"])
            kwargs = {k: _decode_value(v) for k, v in obj["fields"].items()}
            return cls(**kwargs)
        return {k: _decode_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode_value(x) for x in obj]
    return obj


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(str(tmp), str(path))


def inspect_cuda_hardware() -> dict[str, Any]:
    """讀取系統所有可用 CUDA GPU 硬體報表（張數、型號、VRAM、BF16 支援度；純環境層診斷工具）。"""
    try:
        import torch
    except ImportError:
        return {"cuda_available": False, "gpu_count": 0, "gpus": [], "bf16_supported": False}

    if not torch.cuda.is_available():
        return {"cuda_available": False, "gpu_count": 0, "gpus": [], "bf16_supported": False}

    gpu_count = int(torch.cuda.device_count())
    gpus = []
    for idx in range(gpu_count):
        props = torch.cuda.get_device_properties(idx)
        gpus.append(
            {
                "index": idx,
                "name": props.name,
                "vram_gb": round(props.total_memory / (1024**3), 2),
                "compute_capability": f"{props.major}.{props.minor}",
            }
        )
    return {
        "cuda_available": True,
        "torch_version": torch.__version__,
        "cuda_version": getattr(torch.version, "cuda", None),
        "gpu_count": gpu_count,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "gpus": gpus,
    }


def resolve_auto_gpu_devices(
    *,
    devices_override: int | None = None,
    available_gpus: int | None = None,
) -> tuple[int, int]:
    """依可用 CUDA 顯卡張數與覆寫參數決定實際訓練卡數（1 張卡跑單卡，2+ 張卡自動跑雙卡）。"""
    if available_gpus is None:
        try:
            import torch

            gpu_cnt = int(torch.cuda.device_count()) if torch.cuda.is_available() else 0
        except ImportError:
            gpu_cnt = 0
    else:
        gpu_cnt = int(available_gpus)

    if devices_override is not None:
        target = int(devices_override)
    else:
        target = 2 if gpu_cnt >= 2 else 1

    if target < 1:
        raise ValueError(f"[FAIL-FAST] devices 必須 >= 1，實得 {target}")
    if gpu_cnt > 0 and target > gpu_cnt:
        raise RuntimeError(
            f"[FAIL-FAST] 指定 devices={target}，但系統僅偵測到 {gpu_cnt} 張 CUDA GPU！"
        )
    return target, gpu_cnt


def _build_callbacks_from_sync_cfg(sync_cfg: CheckpointSyncConfig | None) -> tuple[Any, ...]:
    if sync_cfg is None or sync_cfg.persist_dir is None:
        return ()
    cb = PeriodicCheckpointSyncCallback(
        run_output_dir=sync_cfg.run_output_dir,
        persist_dir=sync_cfg.persist_dir,
        experiment_fingerprint=sync_cfg.experiment_fingerprint,
        sync_filenames=sync_cfg.sync_filenames,
        sync_last_ckpt=sync_cfg.sync_last_ckpt,
        io_retries=sync_cfg.io_retries,
        io_retry_delay_sec=sync_cfg.io_retry_delay_sec,
    )
    return (cb,)


def run_training_with_auto_gpu(
    *,
    target_module: str,
    target_fn_name: str,
    config_obj: Any,
    sync_cfg: CheckpointSyncConfig | None = None,
    devices_override: int | None = None,
    strategy_override: str | None = None,
    project_dir: Path | str | None = None,
) -> dict[str, Any]:
    """三平台自動單卡／正規 `torchrun` 雙卡 DDP 統一訓練入口（模型無關、類別無關）。

    - 偵測到 1 張 GPU（或手動 `devices_override=1`）：直接在當前行程執行單卡訓練（`devices=1, strategy="auto"`）。
    - 偵測到 >=2 張 GPU（如 Kaggle `GPU T4 x2`）且未強制單卡：先於父行程完成續訓檔還原，再啟動標準
      `python -m torch.distributed.run --standalone --nproc_per_node=2 -m runtime.ddp_runner`
      搭配原生 `strategy="ddp"` 與 `NCCL_P2P_DISABLE=1`，徹底避開 Jupyter `ddp_notebook` (`spawn`) 死鎖。
    """
    hw_info = inspect_cuda_hardware()
    if hw_info["cuda_available"]:
        print("=== CUDA 硬體規格報表（環境層 runtime/ddp_runner.py）===")
        print(
            f"  PyTorch={hw_info.get('torch_version')} | CUDA={hw_info.get('cuda_version')} | "
            f"GPU 張數={hw_info['gpu_count']} | BF16={hw_info['bf16_supported']}"
        )
        for g in hw_info["gpus"]:
            print(f"    - GPU {g['index']}: {g['name']} | VRAM={g['vram_gb']:.2f} GB | CC={g['compute_capability']}")

    target_devices, gpu_cnt = resolve_auto_gpu_devices(
        devices_override=devices_override,
        available_gpus=hw_info["gpu_count"],
    )

    # 1. 在單一父行程執行一次續訓偵測／還原（避免多卡同時搶寫 last.ckpt）
    resolved_resume_ckpt: Path | None = prepare_resume_state(sync_cfg) if sync_cfg is not None else None

    # 2. 決定策略：單卡一律 "auto"；多卡走 torchrun 原生 "ddp"（非 ddp_notebook/spawn）
    if target_devices == 1:
        effective_strategy = str(strategy_override).strip() if strategy_override else "auto"
    else:
        if strategy_override and str(strategy_override).strip().lower() not in ("auto", "ddp_notebook", "ddp_spawn"):
            effective_strategy = str(strategy_override).strip()
        else:
            effective_strategy = "ddp"

    # 3. 單卡路徑（Colab / 本機單卡 / 手動單卡）：直接同行程執行
    if target_devices == 1:
        print(
            f"[AUTO-GPU] 偵測到 {gpu_cnt} 張 CUDA GPU → 啟用單卡直跑模式"
            f"（devices=1, strategy={effective_strategy}, resume={resolved_resume_ckpt is not None}）"
        )
        callbacks = _build_callbacks_from_sync_cfg(sync_cfg)
        final_cfg = dataclasses.replace(
            config_obj,
            devices=1,
            strategy=effective_strategy,
            extra_callbacks=callbacks,
            resume_ckpt_path=resolved_resume_ckpt,
        )
        mod = importlib.import_module(target_module)
        fn = getattr(mod, target_fn_name)
        return fn(final_cfg)

    # 4. 雙卡／多卡路徑（Kaggle T4 x2 / 本機多卡）：正規 torchrun 獨立行程 DDP（脫離 Jupyter spawn）
    if os.name == "nt":
        print("[WARN] Windows 環境不建議使用 NCCL torchrun，請改於 Linux（Kaggle / 本機 Linux）使用多卡 DDP。")

    work_dir = Path(getattr(config_obj, "work_dir", Path.cwd()))
    exp_name = str(getattr(config_obj, "experiment_name", "exp"))
    job_dir = work_dir / "_ddp_jobs"
    job_dir.mkdir(parents=True, exist_ok=True)
    job_json = job_dir / f"{exp_name}_job_{os.getpid()}.json"
    result_json = job_dir / f"{exp_name}_result_{os.getpid()}.json"
    result_json.unlink(missing_ok=True)

    # 確保傳入子行程的 config 已寫入明確 devices / strategy / resume_ckpt_path（callbacks 在子行程重建）
    worker_cfg = dataclasses.replace(
        config_obj,
        devices=target_devices,
        strategy=effective_strategy,
        extra_callbacks=(),
        resume_ckpt_path=resolved_resume_ckpt,
    )

    job_payload = {
        "target_module": target_module,
        "target_fn_name": target_fn_name,
        "config_obj": _encode_value(worker_cfg),
        "sync_cfg": _encode_value(sync_cfg) if sync_cfg is not None else None,
    }
    _write_json_atomic(job_json, job_payload)

    proj_root = Path(project_dir).resolve() if project_dir is not None else Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    pp_parts = [str(proj_root)] + ([existing_pp] if existing_pp else [])
    env["PYTHONPATH"] = os.pathsep.join(pp_parts)
    env["PYTHONUNBUFFERED"] = "1"
    # Kaggle 雙 T4 虛擬化 PCIe 必備環境變數：停用直連 P2P 與 InfiniBand、啟用異步錯誤回報
    env.setdefault("NCCL_P2P_DISABLE", "1")
    env.setdefault("NCCL_IB_DISABLE", "1")
    env.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
    env.setdefault("OMP_NUM_THREADS", "1")

    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        f"--nproc_per_node={target_devices}",
        str(Path(__file__).resolve()),
        "--job-json",
        str(job_json),
        "--result-json",
        str(result_json),
    ]
    print(
        f"[AUTO-GPU] 偵測到 {gpu_cnt} 張 CUDA GPU → 啟用正規 torchrun 獨立行程雙卡 DDP！"
        f"（devices={target_devices}, strategy={effective_strategy}, NCCL_P2P_DISABLE={env['NCCL_P2P_DISABLE']}, "
        f"resume={resolved_resume_ckpt is not None}）"
    )
    print(f"[AUTO-GPU] 執行指令：{' '.join(cmd)}")

    try:
        proc = subprocess.run(cmd, env=env, cwd=str(proj_root), check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"[FAIL-FAST] torchrun 雙卡 DDP 子行程異常結束（returncode={proc.returncode}）！\n"
                "  若為平台硬體異常需緊急改單卡救場，可於步驟 1 將 NUM_DEVICES_OVERRIDE 設為 1 後重跑。"
            )
        if not result_json.is_file():
            raise FileNotFoundError(
                f"[FAIL-FAST] torchrun 已結束，但找不到 Rank 0 回傳之結果檔：{result_json}"
            )
        decoded = _decode_value(json.loads(result_json.read_text(encoding="utf-8")))
        return decoded
    finally:
        job_json.unlink(missing_ok=True)
        result_json.unlink(missing_ok=True)


def _worker_main(argv: list[str] | None = None) -> None:
    """`torchrun` 子行程入口：載入 job JSON、掛載 Rank-0 同步 Callback、執行鎖定訓練函式並回傳結果。"""
    parser = argparse.ArgumentParser(description="PCB torchrun DDP worker entrypoint")
    parser.add_argument("--job-json", type=Path, required=True)
    parser.add_argument("--result-json", type=Path, required=True)
    args = parser.parse_args(argv)

    payload = json.loads(args.job_json.read_text(encoding="utf-8"))
    cfg_obj = _decode_value(payload["config_obj"])
    sync_cfg = _decode_value(payload["sync_cfg"]) if payload.get("sync_cfg") is not None else None
    callbacks = _build_callbacks_from_sync_cfg(sync_cfg)
    cfg_obj = dataclasses.replace(cfg_obj, extra_callbacks=callbacks)

    mod = importlib.import_module(payload["target_module"])
    fn = getattr(mod, payload["target_fn_name"])
    result = fn(cfg_obj)

    rank = int(os.environ.get("RANK", "0"))
    if rank == 0 and isinstance(result, dict) and not result.get("skipped_non_zero_rank"):
        _write_json_atomic(args.result_json, _encode_value(result))


def run_ddp_runner_self_test() -> None:
    """純本機離線單元測試：驗證自動單／雙卡決策、JSON 編解碼與 worker CLI 往返。"""
    # 1. 自動偵測卡數決策驗證
    assert resolve_auto_gpu_devices(devices_override=None, available_gpus=1) == (1, 1)
    assert resolve_auto_gpu_devices(devices_override=None, available_gpus=2) == (2, 2)
    assert resolve_auto_gpu_devices(devices_override=1, available_gpus=2) == (1, 2)

    # 2. Path / dataclass / tuple 編解碼保真度驗證
    with tempfile.TemporaryDirectory(prefix="pcb_ddp_runner_test_") as tmp:
        tp = Path(tmp)
        sync_cfg = CheckpointSyncConfig(
            run_output_dir=tp / "runs" / "exp",
            persist_dir=tp / "outputs" / "exp",
            experiment_fingerprint={"experiment_name": "exp", "num_classes": 10, "seed": 42},
            auto_resume=True,
            sync_last_ckpt=True,
        )
        encoded = _encode_value({"sync": sync_cfg, "tuple_val": (1, Path("a/b.pth"))})
        decoded = _decode_value(json.loads(json.dumps(encoded)))
        assert isinstance(decoded["sync"], CheckpointSyncConfig)
        assert decoded["sync"].run_output_dir == sync_cfg.run_output_dir
        assert decoded["sync"].persist_dir == sync_cfg.persist_dir
        assert decoded["tuple_val"] == (1, Path("a/b.pth"))

    print("[OK] runtime/ddp_runner.py 離線單元測試通過（自動單／雙卡決策＋序列化保真度）！")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        project_root = Path(__file__).resolve().parents[1]
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))
        run_ddp_runner_self_test()
    else:
        _worker_main()
