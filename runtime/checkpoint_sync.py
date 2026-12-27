"""跨平台每 Epoch 原子備份（Best & Last）與斷線自動續訓模組（`runtime/checkpoint_sync.py`）。

======================================================================
【檔案職責（環境層白名單｜模型無關｜類別數無關｜Colab / Kaggle / 本機三平台通用）】
1. **每 Epoch / 驗證結束即時原子同步（`PeriodicCheckpointSyncCallback`）**：
   - 定義於模組頂層，確保多進程 DDP 可 100% 安全序列化。
   - 嚴格限制僅於 `trainer.is_global_zero`（Rank 0）執行寫入，杜絕多卡同時寫檔競爭。
   - 僅在檔案 `(mtime_ns, size)` 確實更新時才複製，採用「先寫 `.tmp` 暫存檔再 `os.replace()`」原子置換，
     搭配短暫重試機制（容忍 Google Drive FUSE 偶發 I/O 逾時），確保即使寫入瞬間斷線也不毀損上一版好檔。
2. **斷線自動偵測還原與續訓（`prepare_resume_state`）**：
   - 三平台零分歧純 `Path` 邏輯：
     * Google Colab：`persist_dir` 位於 Google Drive → 重連後 `/content/` 被清空時，自動從 Drive 還原續訓。
     * Kaggle Notebook：`persist_dir` 位於 `/kaggle/working/outputs/<exp>/` → 每 Epoch 同步進 Output，
       亦可透過 `resume_ckpt_override` 指向掛載的上一版 `/kaggle/input/.../last.ckpt` 接續訓練。
     * 本機（Local GPU）：`persist_dir` 位於 `<PCB_Project>/outputs/<exp>/` → 重開機重跑自動接續。
   - 內建 `resume_guard.json` 實驗指紋比對（由呼叫端宣告，如 `experiment_name`、`num_classes`、`seed`），
     防止不同實驗或類別數誤接續；還原時一併把持久區的 `checkpoint_best_*.pth` 與 `metrics.csv` 還原回
     高速暫存目錄，確保續訓結束後先前達成的 Best 權重與完整曲線絕不遺失。
3. **單行工廠入口（`build_checkpoint_sync_bundle`）**：
   - 供各實驗 `.ipynb` 透過依賴注入傳入 `TrainConfig(extra_callbacks=..., resume_ckpt_path=...)`，
     讓 `models/*/train.py` 與 `core/` 完全無須 `import runtime`。
======================================================================
"""

from __future__ import annotations

import json
import os
import pickle
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

try:
    from pytorch_lightning import Callback as _BaseCallback
except ImportError:  # pragma: no cover - 僅在未安裝 pytorch_lightning 的本機離線測試環境退回
    class _BaseCallback:  # type: ignore[no-redef]
        pass


CHECKPOINT_SUBDIR_NAME = "_checkpoints"
RESUME_GUARD_FILENAME = "resume_guard.json"
DEFAULT_SYNC_FILENAMES: tuple[str, ...] = (
    "last.ckpt",
    "checkpoint_best_ema.pth",
    "checkpoint_best_regular.pth",
    "checkpoint_best_total.pth",
    "metrics.csv",
)


@dataclass(frozen=True)
class CheckpointSyncConfig:
    """跨平台每 Epoch 持久化同步與自動續訓設定（完全模型／類別無關）。"""

    run_output_dir: Path
    persist_dir: Path | None
    experiment_fingerprint: dict[str, Any] = field(default_factory=dict)
    auto_resume: bool = True
    sync_last_ckpt: bool = True
    resume_ckpt_override: Path | None = None
    sync_filenames: tuple[str, ...] = DEFAULT_SYNC_FILENAMES
    io_retries: int = 3
    io_retry_delay_sec: float = 1.5

    @property
    def persist_ckpt_dir(self) -> Path | None:
        if self.persist_dir is None:
            return None
        return Path(self.persist_dir) / CHECKPOINT_SUBDIR_NAME

    def effective_sync_filenames(self) -> tuple[str, ...]:
        if self.sync_last_ckpt:
            return tuple(self.sync_filenames)
        return tuple(name for name in self.sync_filenames if name != "last.ckpt")


def _atomic_copy_file(
    src: Path,
    dst: Path,
    *,
    retries: int = 3,
    retry_delay_sec: float = 1.5,
) -> None:
    """以 `.tmp -> os.replace()` 原子複製檔案並附帶短暫重試（防斷線毀檔與 Drive 偶發逾時）。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    last_exc: Exception | None = None
    attempts = max(1, int(retries))

    for attempt in range(1, attempts + 1):
        try:
            shutil.copy2(str(src), str(tmp_path))
            os.replace(str(tmp_path), str(dst))
            return
        except Exception as exc:
            last_exc = exc
            tmp_path.unlink(missing_ok=True)
            if attempt < attempts:
                time.sleep(float(retry_delay_sec) * attempt)

    raise RuntimeError(f"原子同步檔案失敗（{src} -> {dst}，重試 {attempts} 次）：{last_exc}") from last_exc


def _write_json_atomic(path: Path, payload: dict[str, Any], *, retries: int = 3, retry_delay_sec: float = 1.5) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp.{os.getpid()}"
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    last_exc: Exception | None = None
    for attempt in range(1, max(1, int(retries)) + 1):
        try:
            tmp_path.write_text(text, encoding="utf-8")
            os.replace(str(tmp_path), str(path))
            return
        except Exception as exc:
            last_exc = exc
            tmp_path.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(float(retry_delay_sec) * attempt)
    raise RuntimeError(f"寫入設定檔失敗（{path}）：{last_exc}") from last_exc


def _is_non_empty_file(path: Path | None) -> bool:
    return path is not None and path.is_file() and path.stat().st_size > 0


def _assert_fingerprint_compatible(guard_path: Path, expected: dict[str, Any]) -> None:
    """比對持久區 `resume_guard.json` 之實驗指紋，防止不同實驗／類別數誤接續。"""
    if not expected or not guard_path.is_file():
        return
    saved_doc = json.loads(guard_path.read_text(encoding="utf-8"))
    saved_fp = saved_doc.get("fingerprint", {})
    mismatches = []
    for k, exp_v in expected.items():
        if k in saved_fp and saved_fp[k] != exp_v:
            mismatches.append(f"{k}: saved={saved_fp[k]!r} vs current={exp_v!r}")
    if mismatches:
        raise RuntimeError(
            "[FAIL-FAST] 持久目錄內的既有續訓 checkpoint 與目前實驗設定不符，禁止誤接續！\n"
            "  不符欄位：" + "; ".join(mismatches) + "\n"
            f"  若要重新開始，請先清空或更換 {guard_path.parent}，或於步驟 1 將 AUTO_RESUME 設為 False。"
        )


def _write_resume_guard(persist_ckpt_dir: Path, fingerprint: dict[str, Any], *, retries: int = 3, retry_delay_sec: float = 1.5) -> None:
    if not fingerprint:
        return
    guard_path = persist_ckpt_dir / RESUME_GUARD_FILENAME
    payload = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "fingerprint": dict(fingerprint),
    }
    _write_json_atomic(guard_path, payload, retries=retries, retry_delay_sec=retry_delay_sec)


def prepare_resume_state(cfg: CheckpointSyncConfig) -> Path | None:
    """訓練啟動前檢查並還原可續訓狀態（支援手動覆寫與三平台自動偵測）。

    回傳：
        - 若找到合法可續訓之 `last.ckpt`，還原回 `cfg.run_output_dir` 後回傳其本地高速路徑。
        - 否則回傳 `None`（從頭啟動訓練）。
    """
    run_dir = Path(cfg.run_output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    persist_ckpt_dir = cfg.persist_ckpt_dir

    # 1. 手動指定外部續訓檔（例如從 Kaggle 上一版 Output 掛載的 /kaggle/input/.../last.ckpt）
    if cfg.resume_ckpt_override is not None:
        override_path = Path(cfg.resume_ckpt_override)
        if not _is_non_empty_file(override_path):
            raise FileNotFoundError(
                f"[FAIL-FAST] 步驟 1 指定之 RESUME_CKPT_OVERRIDE 不存在或為空：{override_path}"
            )
        local_last = run_dir / "last.ckpt"
        if override_path.resolve() != local_last.resolve():
            _atomic_copy_file(override_path, local_last, retries=cfg.io_retries, retry_delay_sec=cfg.io_retry_delay_sec)
        # 若同目錄也有既有的 best 權重或 metrics.csv，順手一併還原避免遺失先前的最佳點
        for aux_name in ("checkpoint_best_ema.pth", "checkpoint_best_regular.pth", "checkpoint_best_total.pth", "metrics.csv"):
            src_aux = override_path.parent / aux_name
            dst_aux = run_dir / aux_name
            if _is_non_empty_file(src_aux) and not _is_non_empty_file(dst_aux):
                _atomic_copy_file(src_aux, dst_aux, retries=cfg.io_retries, retry_delay_sec=cfg.io_retry_delay_sec)
        print(f"[RESUME] 已載入手動指定續訓檔：{override_path} -> {local_last}")
        return local_last

    if not cfg.auto_resume:
        print("[RESUME] AUTO_RESUME=False，本次將由起始權重重新訓練（不自動續訓）。")
        return None

    local_last = run_dir / "last.ckpt"
    persist_last = (persist_ckpt_dir / "last.ckpt") if persist_ckpt_dir is not None else None

    if persist_ckpt_dir is not None and _is_non_empty_file(persist_last):
        _assert_fingerprint_compatible(persist_ckpt_dir / RESUME_GUARD_FILENAME, cfg.experiment_fingerprint)

    has_local = _is_non_empty_file(local_last)
    has_persist = _is_non_empty_file(persist_last)

    if not has_local and not has_persist:
        print("[RESUME] 未偵測到既有 last.ckpt，將從頭開始訓練。")
        return None

    # 若持久區有檔且（本地沒有檔，或持久區比本地新），從持久區完整還原至高速暫存區
    use_persist = has_persist and (
        not has_local or persist_last.stat().st_mtime_ns >= local_last.stat().st_mtime_ns  # type: ignore[union-attr]
    )
    if use_persist and persist_ckpt_dir is not None:
        restored_names: list[str] = []
        for fname in cfg.sync_filenames:
            src = persist_ckpt_dir / fname
            dst = run_dir / fname
            if _is_non_empty_file(src):
                if (not _is_non_empty_file(dst)) or (src.stat().st_mtime_ns >= dst.stat().st_mtime_ns):
                    _atomic_copy_file(src, dst, retries=cfg.io_retries, retry_delay_sec=cfg.io_retry_delay_sec)
                    restored_names.append(fname)
        print(
            f"[RESUME] 已從持久目錄自動還原續訓檔案（{restored_names}）：{persist_ckpt_dir} -> {run_dir}"
        )
        return local_last

    print(f"[RESUME] 偵測到本機暫存區已有最新 last.ckpt，將直接接續訓練：{local_last}")
    return local_last


class PeriodicCheckpointSyncCallback(_BaseCallback):
    """每 Epoch / 驗證結束即時將更新之 Best & Last 與 `metrics.csv` 原子備份至持久目錄。

    - 頂層類別，完整支援多進程 DDP（含 `torchrun`）安全序列化。
    - 嚴格限制僅於 `trainer.is_global_zero` 執行，避免雙卡同時寫檔衝突。
    """

    def __init__(
        self,
        run_output_dir: Path | str,
        persist_dir: Path | str,
        *,
        experiment_fingerprint: dict[str, Any] | None = None,
        sync_filenames: tuple[str, ...] = DEFAULT_SYNC_FILENAMES,
        sync_last_ckpt: bool = True,
        io_retries: int = 3,
        io_retry_delay_sec: float = 1.5,
    ) -> None:
        super().__init__()
        self._run_output_dir = Path(run_output_dir)
        self._persist_ckpt_dir = Path(persist_dir) / CHECKPOINT_SUBDIR_NAME
        self._fingerprint = dict(experiment_fingerprint or {})
        self._sync_filenames = (
            tuple(sync_filenames)
            if sync_last_ckpt
            else tuple(name for name in sync_filenames if name != "last.ckpt")
        )
        self._io_retries = int(io_retries)
        self._io_retry_delay_sec = float(io_retry_delay_sec)
        self._last_synced_sig: dict[str, tuple[int, int]] = {}

    @staticmethod
    def _is_rank_zero(trainer: Any) -> bool:
        return bool(getattr(trainer, "is_global_zero", True))

    def _sync_updated_files(self, trainer: Any, reason: str) -> list[str]:
        if not self._is_rank_zero(trainer):
            return []
        self._persist_ckpt_dir.mkdir(parents=True, exist_ok=True)
        synced: list[str] = []
        for fname in self._sync_filenames:
            src = self._run_output_dir / fname
            if not _is_non_empty_file(src):
                continue
            st = src.stat()
            sig = (int(st.st_mtime_ns), int(st.st_size))
            if self._last_synced_sig.get(fname) == sig:
                continue
            dst = self._persist_ckpt_dir / fname
            _atomic_copy_file(
                src,
                dst,
                retries=self._io_retries,
                retry_delay_sec=self._io_retry_delay_sec,
            )
            self._last_synced_sig[fname] = sig
            synced.append(f"{fname} ({st.st_size / (1024**2):.1f} MB)")
        if synced:
            ep = getattr(trainer, "current_epoch", "?")
            print(f"[SYNC][Epoch {ep} | {reason}] 已原子備份至 {self._persist_ckpt_dir}：{', '.join(synced)}")
        return synced

    def on_fit_start(self, trainer: Any, pl_module: Any) -> None:
        _ = pl_module
        if not self._is_rank_zero(trainer):
            return
        self._persist_ckpt_dir.mkdir(parents=True, exist_ok=True)
        _write_resume_guard(
            self._persist_ckpt_dir,
            self._fingerprint,
            retries=self._io_retries,
            retry_delay_sec=self._io_retry_delay_sec,
        )

    def on_validation_end(self, trainer: Any, pl_module: Any) -> None:
        _ = pl_module
        if getattr(trainer, "sanity_checking", False):
            return
        self._sync_updated_files(trainer, reason="val_end")

    def on_train_epoch_end(self, trainer: Any, pl_module: Any) -> None:
        _ = pl_module
        self._sync_updated_files(trainer, reason="epoch_end")

    def on_train_end(self, trainer: Any, pl_module: Any) -> None:
        _ = pl_module
        self._sync_updated_files(trainer, reason="train_end")


def build_checkpoint_sync_bundle(
    cfg: CheckpointSyncConfig,
) -> tuple[Path | None, tuple[PeriodicCheckpointSyncCallback, ...]]:
    """單行環境層工廠：自動還原續訓檔並回傳 `(resume_ckpt_path, extra_callbacks)` 供注入 `TrainConfig`。"""
    resume_ckpt = prepare_resume_state(cfg)
    if cfg.persist_dir is None:
        return resume_ckpt, ()
    cb = PeriodicCheckpointSyncCallback(
        run_output_dir=cfg.run_output_dir,
        persist_dir=cfg.persist_dir,
        experiment_fingerprint=cfg.experiment_fingerprint,
        sync_filenames=cfg.sync_filenames,
        sync_last_ckpt=cfg.sync_last_ckpt,
        io_retries=cfg.io_retries,
        io_retry_delay_sec=cfg.io_retry_delay_sec,
    )
    return resume_ckpt, (cb,)


def run_checkpoint_sync_self_test() -> None:
    """純本機離線單元測試：驗證原子同步、模擬斷線清空還原續訓、指紋防呆、Rank 過濾與 DDP Pickle。"""

    class _FakeTrainer:
        def __init__(self, epoch: int = 0, is_global_zero: bool = True) -> None:
            self.current_epoch = epoch
            self.is_global_zero = is_global_zero
            self.sanity_checking = False

    with tempfile.TemporaryDirectory(prefix="pcb_ckpt_sync_test_") as tmp:
        tp = Path(tmp)
        run_dir = tp / "local_tmp" / "runs" / "exp_demo"
        persist_dir = tp / "drive_outputs" / "exp_demo"
        fp = {"experiment_name": "exp_demo", "num_classes": 10, "seed": 42}

        cfg = CheckpointSyncConfig(
            run_output_dir=run_dir,
            persist_dir=persist_dir,
            experiment_fingerprint=fp,
            auto_resume=True,
            sync_last_ckpt=True,
        )
        # 1. 初次啟動：無舊檔
        resume_ckpt, cbs = build_checkpoint_sync_bundle(cfg)
        assert resume_ckpt is None and len(cbs) == 1
        cb = cbs[0]

        # 2. 驗證 DDP spawn pickle 序列化
        cb = pickle.loads(pickle.dumps(cb))

        # 3. 驗證非 Rank 0 不寫檔
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "last.ckpt").write_bytes(b"fake_ckpt_epoch_1")
        (run_dir / "checkpoint_best_ema.pth").write_bytes(b"fake_best_ema_1")
        (run_dir / "metrics.csv").write_text("epoch,val/ema_mAP_50_95\n0,0.42\n", encoding="utf-8")
        cb.on_fit_start(_FakeTrainer(0, is_global_zero=False), None)
        cb.on_train_epoch_end(_FakeTrainer(0, is_global_zero=False), None)
        assert not (persist_dir / CHECKPOINT_SUBDIR_NAME / "last.ckpt").exists()

        # 4. Rank 0 同步成功且無殘留 .tmp
        cb.on_fit_start(_FakeTrainer(0, is_global_zero=True), None)
        cb.on_validation_end(_FakeTrainer(0, is_global_zero=True), None)
        cb.on_train_epoch_end(_FakeTrainer(0, is_global_zero=True), None)
        p_ckpt_dir = persist_dir / CHECKPOINT_SUBDIR_NAME
        assert (p_ckpt_dir / "last.ckpt").read_bytes() == b"fake_ckpt_epoch_1"
        assert (p_ckpt_dir / "checkpoint_best_ema.pth").read_bytes() == b"fake_best_ema_1"
        assert (p_ckpt_dir / "metrics.csv").is_file()
        assert (p_ckpt_dir / RESUME_GUARD_FILENAME).is_file()
        assert not list(p_ckpt_dir.glob("*.tmp.*"))

        # 5. 模擬 Colab 斷線重置：把本地暫存 run_dir 徹底刪除後重啟！
        shutil.rmtree(run_dir)
        assert not run_dir.exists()
        resume_after_crash, _ = build_checkpoint_sync_bundle(cfg)
        assert resume_after_crash == run_dir / "last.ckpt"
        assert (run_dir / "last.ckpt").read_bytes() == b"fake_ckpt_epoch_1"
        assert (run_dir / "checkpoint_best_ema.pth").read_bytes() == b"fake_best_ema_1"
        assert (run_dir / "metrics.csv").is_file()

        # 6. 指紋不符防誤續訓 Fail-Fast 驗證（拿 10 類的舊檔嘗試續訓 6 類必須急煞）
        bad_cfg = CheckpointSyncConfig(
            run_output_dir=run_dir,
            persist_dir=persist_dir,
            experiment_fingerprint={"experiment_name": "exp_demo", "num_classes": 6, "seed": 42},
            auto_resume=True,
        )
        try:
            prepare_resume_state(bad_cfg)
            raise AssertionError("指紋不符應觸發 RuntimeError Fail-Fast！")
        except RuntimeError:
            pass

        # 7. sync_last_ckpt=False 僅同步 best 與 metrics.csv，略過 last.ckpt
        persist_dir_2 = tp / "drive_outputs_nolast" / "exp_demo"
        cb2 = PeriodicCheckpointSyncCallback(run_dir, persist_dir_2, sync_last_ckpt=False)
        cb2.on_train_epoch_end(_FakeTrainer(1, is_global_zero=True), None)
        assert not (persist_dir_2 / CHECKPOINT_SUBDIR_NAME / "last.ckpt").exists()
        assert (persist_dir_2 / CHECKPOINT_SUBDIR_NAME / "checkpoint_best_ema.pth").is_file()

        # 8. 手動指定外部 resume_ckpt_override（模擬 Kaggle 掛載上一版 Output）
        ext_ckpt = tp / "kaggle_prev_output" / "last.ckpt"
        ext_ckpt.parent.mkdir(parents=True)
        ext_ckpt.write_bytes(b"external_kaggle_last_ckpt")
        shutil.rmtree(run_dir)
        override_cfg = CheckpointSyncConfig(
            run_output_dir=run_dir,
            persist_dir=None,
            resume_ckpt_override=ext_ckpt,
        )
        resumed_ext = prepare_resume_state(override_cfg)
        assert resumed_ext == run_dir / "last.ckpt"
        assert resumed_ext.read_bytes() == b"external_kaggle_last_ckpt"

    print("[OK] runtime/checkpoint_sync.py 全項離線測試通過（原子備份／斷線還原／指紋急煞／DDP Pickle／覆寫）！")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    run_checkpoint_sync_self_test()
