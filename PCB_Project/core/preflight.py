"""完全模型無關、類別數無關之通用 Fail-Fast 強制急煞驗證模組（`core/preflight.py`）。

======================================================================
【檔案職責（控制反轉 Inversion of Control：只執行規則，不持有任何實驗規格）】
本模組**不匯入 `core/constants.py`，亦不知曉 5 類、6 類、9 類或 10 類等任何實驗細節**。
於訓練或評測啟動前提供 4 個可獨立呼叫的純通用急煞積木，以及 1 套參數化資料集規格驗證入口；
有任何異常一律直接 `raise RuntimeError / FileNotFoundError` 立即中斷（嚴禁靜默退回 CPU、
嚴禁略過資料洩漏檢查、嚴禁缺權重硬跑、嚴禁輸出目錄不可寫時硬訓）：

1. `check_cuda_gpu(require_cuda)`：偵測執行平台並強制確認 CUDA GPU 可用。
2. `check_packages(required_packages)`：驗證呼叫端指定之鎖定套件版本。
3. `check_required_files(paths)`：驗證必要外部檔案（如預訓練權重）存在且非空。
4. `check_output_writable(output_save_dir, require_output_writable)`：
   路徑位於 `/content/drive` 時強制檢查 Colab Google Drive 掛載；其餘平台直接執行寫入探針。
5. `check_dataset_integrity(spec: DatasetCheckSpec)`：
   完全依據呼叫端傳入之 `DatasetCheckSpec` 核對任意 N 類、任意多向切分之 manifest、
   跨 split 母板零洩漏、禁用檔名、`full_eval_dirs` 與選填 `tiles_coco_dir`。
6. `run_preflight_checks(cfg: PreflightConfig)`：全專案唯一統一急煞入口。

【未來新模型擴充原則（無須再修改本檔）】
- 標準 manifest 資料集 → 於新模型內組裝 `DatasetCheckSpec` 呼叫 `run_preflight_checks()`。
- 特殊多域混合資料集 → 直接呼叫 4 個通用積木，並於新模型資料夾內自行驗證專屬格式。
======================================================================
"""

from __future__ import annotations

import argparse
import importlib.metadata as importlib_metadata
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass(frozen=True)
class DatasetCheckSpec:
    """呼叫端自行宣告之資料集驗證規格（core/preflight.py 本身不知曉任何類別數或實驗）。"""

    split_manifest_path: Path
    expected_classes: tuple[str, ...]
    tiles_coco_dir: Path | None = None
    full_eval_dirs: dict[str, Path] = field(default_factory=dict)
    expected_split_boards: dict[str, tuple[str, ...]] = field(default_factory=dict)
    expected_total_raw_images: int | None = None
    banned_names: tuple[str, ...] = ("rotation", "pcb_used")
    check_board_disjoint: bool = True
    label: str = "dataset"


@dataclass(frozen=True)
class PreflightConfig:
    """全專案唯一 Fail-Fast 急煞檢查設定（完全模型無關、類別數無關）。"""

    dataset: DatasetCheckSpec | None = None
    output_save_dir: Path | None = None
    required_files: tuple[Path, ...] = ()
    require_cuda: bool = True
    require_output_writable: bool = True
    required_packages: dict[str, str | None] = field(
        default_factory=lambda: {"Pillow": None, "numpy": None}
    )


def _check_no_banned_names(
    paths: list[Path],
    scope_label: str,
    banned_names: tuple[str, ...] = (),
) -> None:
    """掃描路徑清單，確保絕不包含呼叫端指定之禁用目錄或檔名片段。"""
    if not banned_names:
        return
    lowered_banned = tuple(str(b).lower() for b in banned_names)
    for p in paths:
        low_full = p.as_posix().lower()
        low_name = p.name.lower()
        for banned in lowered_banned:
            if banned in low_name or f"/{banned}/" in low_full:
                raise RuntimeError(
                    f"[FAIL-FAST] 資料防洩漏檢查失敗（{scope_label}）：偵測到禁用項目 {p}"
                )


def _detect_runtime_env() -> str:
    """自動判斷目前執行平台（kaggle / colab / local），供錯誤提示訊息精準指引操作。

    註：不可用 Path('/kaggle/input').is_dir() 判斷 Kaggle，因新版 Google Colab 預設也會建立 /kaggle/input。
    """
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or os.environ.get("KAGGLE_URL_BASE"):
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU") or "google.colab" in sys.modules:
        return "colab"
    try:
        import google.colab  # noqa: F401
        return "colab"
    except ImportError:
        return "local"


def check_cuda_gpu(require_cuda: bool = True) -> dict[str, Any]:
    """檢查 CUDA GPU 是否啟用；若 `require_cuda=True` 且無 GPU，立即 raise RuntimeError。"""
    try:
        import torch
    except ImportError as exc:
        if require_cuda:
            raise RuntimeError(
                "[FAIL-FAST] 找不到 PyTorch，無法驗證 CUDA GPU！請先安裝含 CUDA 的 PyTorch 環境。"
            ) from exc
        return {"cuda_available": False, "skipped": True, "reason": "torch_not_installed"}

    cuda_ok = bool(torch.cuda.is_available())
    if not cuda_ok:
        if require_cuda:
            env = _detect_runtime_env()
            if env == "kaggle":
                hint = "請在 Kaggle Notebook 右側欄「Session options → Accelerator」選擇 GPU（建議 GPU P100 或 GPU T4 x2）後重新執行。"
            elif env == "colab":
                hint = "請在 Google Colab 點選「執行階段 → 變更執行階段類型 → 硬體加速器：GPU」後重新執行。"
            else:
                hint = "請確認本機具備 NVIDIA GPU，且已安裝對應的 CUDA 驅動與 CUDA 版 PyTorch 後重新執行。"
            raise RuntimeError(
                f"[FAIL-FAST] 偵測不到可用 CUDA GPU（目前平台：{env}）！嚴禁靜默退回 CPU 執行。\n{hint}"
            )
        return {"cuda_available": False, "torch_version": torch.__version__}

    props = torch.cuda.get_device_properties(0)
    return {
        "cuda_available": True,
        "torch_version": torch.__version__,
        "cuda_version": getattr(torch.version, "cuda", None),
        "gpu_count": int(torch.cuda.device_count()),
        "gpu_name": props.name,
        "vram_gb": round(props.total_memory / (1024**3), 2),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
    }


def check_packages(required_packages: dict[str, str | None] | None = None) -> dict[str, str]:
    """驗證指定套件皆已安裝且（若有指定版本）版本精確相符。"""
    specs = required_packages if required_packages is not None else {"Pillow": None, "numpy": None}
    installed: dict[str, str] = {}
    errors: list[str] = []

    for pkg_name, expected_ver in specs.items():
        try:
            actual_ver = importlib_metadata.version(pkg_name)
        except importlib_metadata.PackageNotFoundError:
            errors.append(f"缺少必備套件：{pkg_name}" + (f"=={expected_ver}" if expected_ver else ""))
            continue
        installed[pkg_name] = actual_ver
        if expected_ver is not None and actual_ver != expected_ver:
            errors.append(f"套件版本不符：{pkg_name} 預期 =={expected_ver}，實得 {actual_ver}")

    if errors:
        raise RuntimeError("[FAIL-FAST] 套件依賴驗證失敗：\n  - " + "\n  - ".join(errors))
    return installed


def check_required_files(paths: Sequence[Path]) -> list[str]:
    """強制確認必要外部檔案（例如預訓練權重）存在且非空，杜絕缺檔靜默重訓。"""
    checked: list[str] = []
    for p in paths:
        fp = Path(p)
        if not fp.is_file() or fp.stat().st_size == 0:
            raise FileNotFoundError(
                f"[FAIL-FAST] 找不到必要檔案（或檔案為空）：{fp}\n"
                "依 AI_DEBUG_RULES.md 嚴禁缺檔時改成從頭訓練或跳過，請確認專案目錄（Colab Drive / Kaggle Input Dataset / 本機）的檔案路徑正確且已上傳完成。"
            )
        checked.append(f"{fp.name} ({fp.stat().st_size / (1024**2):.2f} MB)")
    return checked


def check_output_writable(
    output_save_dir: Path | None,
    require_output_writable: bool = True,
) -> dict[str, Any]:
    """檢查結果輸出目錄是否已掛載且具備實際寫入權限（寫入探針檔後立即清除）。"""
    if output_save_dir is None:
        if require_output_writable:
            raise RuntimeError(
                "[FAIL-FAST] require_output_writable=True 但未指定 output_save_dir！"
                "請設定可寫入的結果輸出目錄（Colab Drive / Kaggle /kaggle/working/outputs / 本機 outputs）。"
            )
        return {"output_checked": False, "writable": False}

    out_str = output_save_dir.as_posix()
    if require_output_writable and out_str.startswith("/content/drive"):
        my_drive = Path("/content/drive/MyDrive")
        if not my_drive.is_dir():
            raise RuntimeError(
                "[FAIL-FAST] 偵測到 Google Drive 尚未掛載於 /content/drive/MyDrive！"
                "請先執行 drive.mount('/content/drive')，避免訓練完權重蒸發。"
            )

    try:
        output_save_dir.mkdir(parents=True, exist_ok=True)
        probe = output_save_dir / f".preflight_write_probe_{os.getpid()}.tmp"
        probe.write_text("ok", encoding="utf-8")
        content = probe.read_text(encoding="utf-8")
        probe.unlink(missing_ok=True)
        if content != "ok":
            raise IOError("探針檔讀回內容不一致")
    except Exception as exc:
        raise RuntimeError(f"[FAIL-FAST] 輸出目錄無法寫入：{output_save_dir}（原因：{exc}）") from exc

    return {"output_checked": True, "output_save_dir": str(output_save_dir), "writable": True}


def _validate_coco_categories(
    categories: list[dict[str, Any]],
    expected_classes: Sequence[str],
    src_label: str,
) -> None:
    expected = [{"id": i + 1, "name": name} for i, name in enumerate(expected_classes)]
    actual = [{"id": int(c["id"]), "name": str(c["name"])} for c in categories]
    if actual != expected:
        raise RuntimeError(f"[FAIL-FAST] {src_label} 類別表不一致！預期 {expected}，實得 {actual}")


def _check_full_eval_dir(
    eval_dir: Path,
    expected_items: list[dict[str, Any]],
    expected_boxes: int | None,
    expected_classes: Sequence[str],
    banned_names: tuple[str, ...],
    label: str,
) -> dict[str, int]:
    """驗證原圖評測目錄（如 full_val / full_test）內影像、XML、COCO JSON 與 manifest 一致。"""
    img_dir = eval_dir / "images"
    lbl_dir = eval_dir / "labels"
    coco_path = eval_dir / "_annotations.coco.json"
    yaml_path = eval_dir / "data.yaml"
    info_path = eval_dir / "dataset_info.json"

    for req in (img_dir, lbl_dir, coco_path, yaml_path, info_path):
        if not req.exists():
            raise FileNotFoundError(f"[FAIL-FAST] {label} 缺少必要項目：{req}")

    imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    lbls = sorted(p for p in lbl_dir.iterdir() if p.is_file() and p.suffix.lower() == ".xml")
    _check_no_banned_names(imgs + lbls, label, banned_names=banned_names)

    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    _validate_coco_categories(coco.get("categories", []), expected_classes, f"{label}/_annotations.coco.json")

    expected_names = {item["image_name"] for item in expected_items}
    actual_names = {p.name for p in imgs}
    if actual_names != expected_names:
        raise RuntimeError(
            f"[FAIL-FAST] {label}/images 檔名清單與 manifest 不符（預期 {len(expected_names)} 張，實得 {len(actual_names)} 張）！"
        )
    if len(lbls) != len(expected_names):
        raise RuntimeError(f"[FAIL-FAST] {label}/labels XML 數量不符：預期 {len(expected_names)}，實得 {len(lbls)}")
    if len(coco.get("images", [])) != len(expected_names):
        raise RuntimeError(
            f"[FAIL-FAST] {label}/_annotations.coco.json 影像數不符！預期 {len(expected_names)}，實得 {len(coco.get('images', []))}"
        )
    if expected_boxes is not None and len(coco.get("annotations", [])) != expected_boxes:
        raise RuntimeError(
            f"[FAIL-FAST] {label}/_annotations.coco.json 標註框數不符！預期 {expected_boxes}，實得 {len(coco.get('annotations', []))}"
        )
    return {"num_images": len(imgs), "num_boxes": len(coco["annotations"])}


def _check_tiles_coco_dir(
    tiles_coco_dir: Path,
    tile_stats_manifest: dict[str, Any],
    expected_classes: Sequence[str],
    expected_train_boards: set[str],
    expected_val_boards: set[str],
    banned_names: tuple[str, ...],
    check_board_disjoint: bool,
) -> dict[str, int]:
    """驗證 tiles_coco/{train,valid} 切片張數、框數、類別與原圖／母板零洩漏。"""
    split_sources: dict[str, set[str]] = {}
    split_boards: dict[str, set[str]] = {}
    out_counts: dict[str, int] = {}

    for split_name, expected_boards in (("train", expected_train_boards), ("valid", expected_val_boards)):
        split_dir = tiles_coco_dir / split_name
        ann_path = split_dir / "_annotations.coco.json"
        img_dir = split_dir / "images"
        if not ann_path.is_file() or not img_dir.is_dir():
            raise FileNotFoundError(f"[FAIL-FAST] 缺少切片目錄或標註：{ann_path} / {img_dir}")

        disk_imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        _check_no_banned_names(disk_imgs, f"{tiles_coco_dir.name}/{split_name}", banned_names=banned_names)

        coco = json.loads(ann_path.read_text(encoding="utf-8"))
        _validate_coco_categories(coco.get("categories", []), expected_classes, f"{tiles_coco_dir.name}/{split_name}")

        json_imgs = coco.get("images", [])
        json_anns = coco.get("annotations", [])
        if len(json_imgs) == 0 or len(disk_imgs) != len(json_imgs):
            raise RuntimeError(
                f"[FAIL-FAST] {tiles_coco_dir.name}/{split_name} 磁碟影像數（{len(disk_imgs)}）與 JSON（{len(json_imgs)}）不符！"
            )

        exp_tiles = tile_stats_manifest.get(split_name, {}).get("total_tiles")
        exp_boxes = tile_stats_manifest.get(split_name, {}).get("total_tile_boxes")
        if exp_tiles is not None and len(json_imgs) != int(exp_tiles):
            raise RuntimeError(
                f"[FAIL-FAST] {tiles_coco_dir.name}/{split_name} 切片數不符：預期 {exp_tiles}，實得 {len(json_imgs)}"
            )
        if exp_boxes is not None and len(json_anns) != int(exp_boxes):
            raise RuntimeError(
                f"[FAIL-FAST] {tiles_coco_dir.name}/{split_name} 切片框數不符：預期 {exp_boxes}，實得 {len(json_anns)}"
            )

        disk_names = {p.name for p in disk_imgs}
        src_imgs: set[str] = set()
        src_boards: set[str] = set()
        for im_rec in json_imgs:
            fname = Path(im_rec["file_name"]).name
            if fname not in disk_names:
                raise FileNotFoundError(f"[FAIL-FAST] 切片影像缺失：{fname}")
            src_name = im_rec.get("source_image") or (fname.split("__")[0] + ".jpg")
            src_imgs.add(src_name)
            src_boards.add(Path(src_name).stem.split("_")[0])

        if expected_boards and not src_boards.issubset(expected_boards):
            raise RuntimeError(
                f"[FAIL-FAST] {tiles_coco_dir.name}/{split_name} 出現非法母板！實得={sorted(src_boards)}，預期⊂{sorted(expected_boards)}"
            )

        split_sources[split_name] = src_imgs
        split_boards[split_name] = src_boards
        out_counts[f"{split_name}_tiles"] = len(json_imgs)
        out_counts[f"{split_name}_tile_boxes"] = len(json_anns)

    if split_sources["train"] & split_sources["valid"]:
        raise RuntimeError("[FAIL-FAST] 切片層級原圖洩漏：train 與 valid 共用原圖！")
    if check_board_disjoint and (split_boards["train"] & split_boards["valid"]):
        raise RuntimeError(
            f"[FAIL-FAST] 切片層級母板洩漏：train 與 valid 共用母板 {sorted(split_boards['train'] & split_boards['valid'])}"
        )
    return out_counts


def check_dataset_integrity(spec: DatasetCheckSpec) -> dict[str, Any]:
    """完全依據呼叫端傳入之 `DatasetCheckSpec` 驗證任意 N 類、任意多向切分資料集完整性與防洩漏。"""
    if not spec.split_manifest_path.is_file():
        raise FileNotFoundError(f"[FAIL-FAST] 找不到 {spec.label} 切分清單：{spec.split_manifest_path}")

    manifest = json.loads(spec.split_manifest_path.read_text(encoding="utf-8"))
    expected_classes_list = list(spec.expected_classes)
    manifest_classes = list(manifest.get("classes", []))
    if manifest_classes != expected_classes_list:
        raise RuntimeError(
            f"[FAIL-FAST] {spec.label} 類別表不符！預期 {expected_classes_list}，實得 {manifest_classes}"
        )

    splits: dict[str, list[dict[str, Any]]] = manifest.get("splits", {})
    if not splits:
        raise RuntimeError(f"[FAIL-FAST] {spec.label} manifest 缺少 splits 欄位或內容為空！")

    total_raw = sum(len(items) for items in splits.values())
    if spec.expected_total_raw_images is not None and total_raw != int(spec.expected_total_raw_images):
        raise RuntimeError(
            f"[FAIL-FAST] {spec.label} 原圖總數異常！預期 {spec.expected_total_raw_images}，實得 {total_raw}"
        )

    # 逐 split 收集原圖清單與母板清單，驗證原圖零重疊、母板零重疊與預期母板分配
    split_names = list(splits.keys())
    split_images: dict[str, set[str]] = {}
    split_boards: dict[str, set[str]] = {}

    for sname, items in splits.items():
        img_set = {str(x["image_name"]) for x in items if "image_name" in x}
        board_set = {str(x["board_id"]) for x in items if x.get("board_id") is not None}
        split_images[sname] = img_set
        split_boards[sname] = board_set

        if sname in spec.expected_split_boards:
            exp_b = set(spec.expected_split_boards[sname])
            if board_set != exp_b:
                raise RuntimeError(
                    f"[FAIL-FAST] {spec.label} split={sname} 母板分配不符！預期 {sorted(exp_b)}，實得 {sorted(board_set)}"
                )

    for missing_split in set(spec.expected_split_boards.keys()) - set(splits.keys()):
        raise RuntimeError(f"[FAIL-FAST] {spec.label} manifest 缺少預期 split：{missing_split}")

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            img_overlap = split_images[s1] & split_images[s2]
            if img_overlap:
                raise RuntimeError(
                    f"[FAIL-FAST] {spec.label} 原圖洩漏：{s1} 與 {s2} 共用 {len(img_overlap)} 張原圖！"
                )
            if spec.check_board_disjoint and split_boards[s1] and split_boards[s2]:
                board_overlap = split_boards[s1] & split_boards[s2]
                if board_overlap:
                    raise RuntimeError(
                        f"[FAIL-FAST] {spec.label} 母板切分洩漏：{s1} 與 {s2} 共用母板 {sorted(board_overlap)}！"
                    )

    report: dict[str, Any] = {
        "label": spec.label,
        "split_policy": manifest.get("split_policy"),
        "classes": manifest_classes,
        "total_raw_images": total_raw,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "split_boards": {k: sorted(v) for k, v in split_boards.items() if v},
    }

    if spec.tiles_coco_dir is not None:
        tile_counts = _check_tiles_coco_dir(
            tiles_coco_dir=spec.tiles_coco_dir,
            tile_stats_manifest=manifest.get("tile_stats", {}),
            expected_classes=expected_classes_list,
            expected_train_boards=split_boards.get("train", set()),
            expected_val_boards=split_boards.get("val", split_boards.get("valid", set())),
            banned_names=spec.banned_names,
            check_board_disjoint=spec.check_board_disjoint,
        )
        report.update(tile_counts)

    summary_map = manifest.get("summary", {})
    eval_stats: dict[str, dict[str, int]] = {}
    for split_key, eval_dir in spec.full_eval_dirs.items():
        if split_key not in splits:
            raise RuntimeError(f"[FAIL-FAST] {spec.label} manifest 中不存在評測 split：{split_key}")
        raw_boxes = summary_map.get(split_key, {}).get("num_boxes")
        exp_boxes = int(raw_boxes) if raw_boxes is not None else None
        stat = _check_full_eval_dir(
            eval_dir=eval_dir,
            expected_items=splits[split_key],
            expected_boxes=exp_boxes,
            expected_classes=expected_classes_list,
            banned_names=spec.banned_names,
            label=f"full_{split_key}",
        )
        eval_stats[split_key] = stat
        report[f"full_{split_key}_images"] = stat["num_images"]
        report[f"full_{split_key}_boxes"] = stat["num_boxes"]

    if eval_stats:
        report["full_eval_stats"] = eval_stats
    return report


def run_preflight_checks(cfg: PreflightConfig) -> dict[str, Any]:
    """全專案唯一 Fail-Fast 急煞入口（完全模型無關、類別數無關）；任一異常一律立即中斷。"""
    tag = cfg.dataset.label if cfg.dataset is not None else "generic"
    print(f"=== [Preflight:{tag}] 開始執行 Fail-Fast 環境、權重與資料防洩漏驗證 ===")

    gpu_info = check_cuda_gpu(require_cuda=cfg.require_cuda)
    print(f"  [1/5] GPU 檢查通過      : {gpu_info}")

    pkg_info = check_packages(cfg.required_packages)
    print(f"  [2/5] 套件依賴檢查通過  : {pkg_info}")

    file_info = check_required_files(cfg.required_files)
    print(f"  [3/5] 關鍵檔案檢查通過  : {file_info if file_info else '無額外外部檔'}")

    ds_info: dict[str, Any] | None = None
    if cfg.dataset is not None:
        ds_info = check_dataset_integrity(cfg.dataset)
        print(
            f"  [4/5] 資料防洩漏通過    : classes={len(ds_info['classes'])}類 | "
            f"splits={ds_info['split_counts']} | boards={ds_info['split_boards']}"
        )
    else:
        print("  [4/5] 資料檢查略過      : 未傳入 DatasetCheckSpec（僅執行 4 大通用急煞積木）")

    output_info = check_output_writable(
        cfg.output_save_dir,
        require_output_writable=cfg.require_output_writable,
    )
    print(f"  [5/5] 輸出目錄檢查通過  : {output_info}")
    print(f"=== [Preflight:{tag}] 全部檢查通過！ ===")

    return {
        "gpu": gpu_info,
        "packages": pkg_info,
        "required_files": file_info,
        "dataset": ds_info,
        "output": output_info,
    }


def _parse_eval_dir_arg(raw: str) -> tuple[str, Path]:
    if "=" not in raw:
        raise argparse.ArgumentTypeError(f"--eval-dir 格式須為 split=path，實得：{raw!r}")
    split_key, path_str = raw.split("=", 1)
    split_key = split_key.strip()
    if not split_key or not path_str.strip():
        raise argparse.ArgumentTypeError(f"--eval-dir 格式須為 split=path，實得：{raw!r}")
    return split_key, Path(path_str.strip())


def _main() -> None:
    parser = argparse.ArgumentParser(description="執行模型／類別無關之通用 Fail-Fast 急煞驗證")
    parser.add_argument("--manifest", type=Path, default=None, help="切分清單 JSON 路徑（省略則僅跑 4 大通用急煞積木）")
    parser.add_argument("--tiles-dir", type=Path, default=None, help="選填：切片 COCO 目錄（含 train/ 與 valid/）")
    parser.add_argument(
        "--eval-dir",
        action="append",
        default=[],
        help="選填：原圖評測目錄，格式為 split=path（可重複指定，如 --eval-dir val=... --eval-dir test=...）",
    )
    parser.add_argument(
        "--expected-classes",
        type=str,
        default=None,
        help="選填：以逗號分隔之預期類別清單（省略時自動以 manifest 內 classes 核對各目錄一致性）",
    )
    parser.add_argument(
        "--banned-name",
        action="append",
        default=None,
        help="選填：額外禁用檔名／目錄片段（預設已含 rotation, pcb_used）",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="選填：輸出寫入檢查目錄")
    parser.add_argument("--no-cuda", action="store_true", help="本機無 GPU 離線自檢時關閉 CUDA 急煞")
    parser.add_argument("--no-output-check", action="store_true", help="關閉輸出目錄可寫檢查")
    args = parser.parse_args()

    dataset_spec: DatasetCheckSpec | None = None
    if args.manifest is not None:
        if args.expected_classes:
            exp_classes = tuple(c.strip() for c in args.expected_classes.split(",") if c.strip())
        else:
            if not args.manifest.is_file():
                raise FileNotFoundError(f"[FAIL-FAST] 找不到切分清單：{args.manifest}")
            manifest_preview = json.loads(args.manifest.read_text(encoding="utf-8"))
            exp_classes = tuple(str(c) for c in manifest_preview.get("classes", []))

        eval_dirs = dict(_parse_eval_dir_arg(item) for item in args.eval_dir)
        banned = ("rotation", "pcb_used") + tuple(args.banned_name or ())
        dataset_spec = DatasetCheckSpec(
            split_manifest_path=args.manifest,
            expected_classes=exp_classes,
            tiles_coco_dir=args.tiles_dir,
            full_eval_dirs=eval_dirs,
            banned_names=banned,
            label=args.manifest.stem,
        )

    run_preflight_checks(
        PreflightConfig(
            dataset=dataset_spec,
            output_save_dir=args.output_dir,
            require_cuda=not args.no_cuda,
            require_output_writable=not args.no_output_check,
        )
    )


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    _main()
