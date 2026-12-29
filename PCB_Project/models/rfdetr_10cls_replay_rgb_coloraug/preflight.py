"""統一 10 類純 RGB ＋ 強色彩域隨機化專屬 Fail-Fast 急煞驗證器（實驗 5）。

======================================================================
【檔案職責（零修改 `core/preflight.py`，完全遵守控制反轉擴充原則）】
1. 直接複用 `core/preflight.py` 之通用急煞積木（`run_preflight_checks(PreflightConfig(dataset=None, ...))`）：
   - CUDA GPU 存在性（禁退 CPU）
   - 鎖定套件版本（`rfdetr==1.8.3`, `supervision==0.29.1`, `albumentations`, `peft`, `pytorch-lightning`, `pycocotools`）
   - 9 類起始權重檔存在且非空
   - 輸出目錄可寫入（含 Colab Drive 掛載檢查）
2. 執行純 RGB 多域資料集防呆與零洩漏斷言（`check_10cls_rawrgb_dataset_integrity`）：
   - **嚴格檢查 `manifest["pku_preprocess"] == "raw_rgb"`**：
     若誤傳實驗 4（Otsu 銅色化）之 `split_manifest_10cls_replay.json` 或銅色資料包，立即 Fail-Fast 急煞！
   - 核對統一 10 類順序、PKU 6/2/2 母板零洩漏、零 `rotation`/`pcb_used`、`train_mixed_coco` 雙域張數與框數、
     `train/valid` `image_id` 全域零交集、以及考場 A（PKU 6 類）與考場 B（DsPCBSD+ 9 類 2,051 張）。
======================================================================
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.constants import (
    EXCLUDED_DIR_NAMES,
    LOCKED_RFDETR_VERSION,
    LOCKED_SUPERVISION_VERSION,
    PKU_EXPECTED_RAW_IMAGE_COUNT,
    SPLIT_6_2_2_TEST_BOARD_IDS,
    SPLIT_6_2_2_TRAIN_BOARD_IDS,
    SPLIT_6_2_2_VAL_BOARD_IDS,
)
from core.preflight import PreflightConfig, run_preflight_checks
from models.rfdetr_10cls_replay_rgb_coloraug.constants import (
    DOMAIN_ALLOWED_GT_IDS,
    DOMAIN_DSPCBSD,
    DOMAIN_PKU,
    DSPCBSD_9_CLASS_CODES,
    DSPCBSD_EXPECTED_VAL_COUNT,
    EXAM_A_PKU6_CLASS_CODES,
    PKU_MANIFEST_PREPROCESS_TAG,
    UNIFIED_10_CLASS_CODES,
    VALID_DOMAINS,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass(frozen=True)
class Replay10ClsRawRGBPreflightConfig:
    """統一 10 類純 RGB ＋ 強色彩域隨機化執行前急煞檢查設定。"""

    data_root_dir: Path
    split_manifest_path: Path
    pretrain_weights_path: Path
    output_save_dir: Path | None = None
    require_cuda: bool = True
    require_output_writable: bool = True
    require_training_packages: bool = True


def _assert_no_banned_names(paths: list[Path], scope_label: str) -> None:
    lowered = tuple(b.lower() for b in EXCLUDED_DIR_NAMES)
    for p in paths:
        low_full = p.as_posix().lower()
        low_name = p.name.lower()
        for b in lowered:
            if b in low_name or f"/{b}/" in low_full:
                raise RuntimeError(f"[FAIL-FAST] 資料防洩漏失敗（{scope_label}）：偵測到禁用項目 {p}")


def _assert_coco_categories(categories: list[dict[str, Any]], expected: tuple[str, ...], label: str) -> None:
    exp = [{"id": i + 1, "name": c} for i, c in enumerate(expected)]
    act = [{"id": int(c["id"]), "name": str(c["name"])} for c in categories]
    if act != exp:
        raise RuntimeError(f"[FAIL-FAST] {label} COCO 類別表不一致！預期 {exp}，實得 {act}")


def _check_pku_full_eval_dir(
    eval_dir: Path,
    expected_items: list[dict[str, Any]],
    expected_boxes: int | None,
    label: str,
) -> dict[str, int]:
    img_dir = eval_dir / "images"
    lbl_dir = eval_dir / "labels"
    coco_path = eval_dir / "_annotations.coco.json"
    yaml_path = eval_dir / "data.yaml"
    info_path = eval_dir / "dataset_info.json"
    for req in (img_dir, lbl_dir, coco_path, yaml_path, info_path):
        if not req.exists():
            raise FileNotFoundError(f"[FAIL-FAST] 考場 A {label} 缺少必要項目：{req}")

    imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    lbls = sorted(p for p in lbl_dir.iterdir() if p.is_file() and p.suffix.lower() == ".xml")
    _assert_no_banned_names(imgs + lbls, label)

    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    _assert_coco_categories(coco.get("categories", []), EXAM_A_PKU6_CLASS_CODES, f"{label}/_annotations.coco.json")

    expected_names = {str(x["image_name"]) for x in expected_items}
    actual_names = {p.name for p in imgs}
    if actual_names != expected_names:
        raise RuntimeError(
            f"[FAIL-FAST] {label}/images 清單與 manifest 不符（預期 {len(expected_names)}，實得 {len(actual_names)}）！"
        )
    if len(lbls) != len(expected_names):
        raise RuntimeError(f"[FAIL-FAST] {label}/labels XML 數量不符：預期 {len(expected_names)}，實得 {len(lbls)}")
    if len(coco.get("images", [])) != len(expected_names):
        raise RuntimeError(
            f"[FAIL-FAST] {label}/_annotations.coco.json 影像數不符：預期 {len(expected_names)}，實得 {len(coco.get('images', []))}"
        )
    if expected_boxes is not None and len(coco.get("annotations", [])) != int(expected_boxes):
        raise RuntimeError(
            f"[FAIL-FAST] {label}/_annotations.coco.json 框數不符：預期 {expected_boxes}，實得 {len(coco.get('annotations', []))}"
        )
    return {"num_images": len(imgs), "num_boxes": len(coco["annotations"])}


def _check_dspcbsd_full_val_dir(
    eval_dir: Path,
    expected_images: int,
    expected_boxes: int | None,
) -> dict[str, int]:
    img_dir = eval_dir / "images"
    lbl_dir = eval_dir / "labels"
    coco_path = eval_dir / "_annotations.coco.json"
    yaml_path = eval_dir / "data.yaml"
    info_path = eval_dir / "dataset_info.json"
    for req in (img_dir, lbl_dir, coco_path, yaml_path, info_path):
        if not req.exists():
            raise FileNotFoundError(f"[FAIL-FAST] 考場 B dspcbsd_full_val 缺少必要項目：{req}")

    imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    coco = json.loads(coco_path.read_text(encoding="utf-8"))
    _assert_coco_categories(coco.get("categories", []), DSPCBSD_9_CLASS_CODES, "dspcbsd_full_val/_annotations.coco.json")

    if len(imgs) != expected_images or len(coco.get("images", [])) != expected_images:
        raise RuntimeError(
            f"[FAIL-FAST] 考場 B dspcbsd_full_val 影像數不符！預期 {expected_images}，"
            f"磁碟 {len(imgs)}、JSON {len(coco.get('images', []))}"
        )
    disk_names = {p.name for p in imgs}
    for im in coco["images"]:
        if Path(im["file_name"]).name not in disk_names:
            raise FileNotFoundError(f"[FAIL-FAST] dspcbsd_full_val 缺圖：{im['file_name']}")
    if expected_boxes is not None and len(coco.get("annotations", [])) != int(expected_boxes):
        raise RuntimeError(
            f"[FAIL-FAST] dspcbsd_full_val 框數不符：預期 {expected_boxes}，實得 {len(coco.get('annotations', []))}"
        )
    return {"num_images": len(imgs), "num_boxes": len(coco["annotations"])}


def check_10cls_rawrgb_dataset_integrity(
    data_root_dir: Path,
    split_manifest_path: Path,
) -> dict[str, Any]:
    """完整驗證純 RGB 統一 10 類多域混合資料集與雙考場零洩漏，並防誤餵銅色化資料包。"""
    if not split_manifest_path.is_file():
        raise FileNotFoundError(f"[FAIL-FAST] 找不到純 RGB 10 類切分清單：{split_manifest_path}")

    manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    if tuple(manifest.get("classes", [])) != UNIFIED_10_CLASS_CODES:
        raise RuntimeError(
            f"[FAIL-FAST] manifest 類別表不符！預期 {list(UNIFIED_10_CLASS_CODES)}，實得 {manifest.get('classes')}"
        )

    # 關鍵防呆：嚴禁誤把實驗 4（Otsu 銅色化）資料集餵進本純 RGB 實驗！
    pku_prep = manifest.get("pku_preprocess")
    if pku_prep != PKU_MANIFEST_PREPROCESS_TAG:
        raise RuntimeError(
            f"[FAIL-FAST] 資料集前處理不符！本實驗要求純原始 RGB（pku_preprocess={PKU_MANIFEST_PREPROCESS_TAG!r}），"
            f"但 {split_manifest_path.name} 中實得 {pku_prep!r}！"
            "請確認使用的是 pcb_10cls_replay_rawrgb_dataset.zip，而非實驗 4 的 Otsu 銅色化資料包。"
        )

    # 1. PKU 6/2/2 母板切分零洩漏核對
    pku_splits = manifest.get("pku_splits", {})
    exp_pku_boards = {
        "train": set(SPLIT_6_2_2_TRAIN_BOARD_IDS),
        "val": set(SPLIT_6_2_2_VAL_BOARD_IDS),
        "test": set(SPLIT_6_2_2_TEST_BOARD_IDS),
    }
    pku_imgs_by_split: dict[str, set[str]] = {}
    pku_boards_by_split: dict[str, set[str]] = {}
    for sname, exp_b in exp_pku_boards.items():
        items = pku_splits.get(sname)
        if not items:
            raise RuntimeError(f"[FAIL-FAST] manifest 缺少 pku_splits.{sname}！")
        imgs = {str(x["image_name"]) for x in items}
        boards = {str(x["board_id"]) for x in items}
        if boards != exp_b:
            raise RuntimeError(f"[FAIL-FAST] PKU {sname} 母板不符！預期 {sorted(exp_b)}，實得 {sorted(boards)}")
        pku_imgs_by_split[sname] = imgs
        pku_boards_by_split[sname] = boards

    total_pku = sum(len(v) for v in pku_imgs_by_split.values())
    if total_pku != PKU_EXPECTED_RAW_IMAGE_COUNT:
        raise RuntimeError(f"[FAIL-FAST] PKU 原圖總數異常：預期 {PKU_EXPECTED_RAW_IMAGE_COUNT}，實得 {total_pku}")

    for s1, s2 in (("train", "val"), ("train", "test"), ("val", "test")):
        if pku_imgs_by_split[s1] & pku_imgs_by_split[s2]:
            raise RuntimeError(f"[FAIL-FAST] PKU 原圖洩漏：{s1} 與 {s2} 共用原圖！")
        if pku_boards_by_split[s1] & pku_boards_by_split[s2]:
            raise RuntimeError(f"[FAIL-FAST] PKU 母板洩漏：{s1} 與 {s2} 共用母板！")

    # 2. 混合訓練／驗證 COCO（train_mixed_coco/{train,valid}）驗證
    mixed_root = data_root_dir / "train_mixed_coco"
    mixed_stats_manifest = manifest.get("mixed_coco_stats", {})
    seen_image_ids: dict[str, set[int]] = {}
    pku_tile_boards: dict[str, set[str]] = {}
    mixed_report: dict[str, Any] = {}

    for split_name, expected_pku_boards in (("train", exp_pku_boards["train"]), ("valid", exp_pku_boards["val"])):
        split_dir = mixed_root / split_name
        ann_path = split_dir / "_annotations.coco.json"
        img_dir = split_dir / "images"
        if not ann_path.is_file() or not img_dir.is_dir():
            raise FileNotFoundError(f"[FAIL-FAST] 缺少混合訓練目錄或標註：{ann_path} / {img_dir}")

        disk_imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        _assert_no_banned_names(disk_imgs, f"train_mixed_coco/{split_name}")
        disk_names = {p.name for p in disk_imgs}

        coco = json.loads(ann_path.read_text(encoding="utf-8"))
        _assert_coco_categories(coco.get("categories", []), UNIFIED_10_CLASS_CODES, f"train_mixed_coco/{split_name}")

        json_imgs = coco.get("images", [])
        json_anns = coco.get("annotations", [])
        if len(json_imgs) == 0 or len(disk_imgs) != len(json_imgs):
            raise RuntimeError(
                f"[FAIL-FAST] train_mixed_coco/{split_name} 磁碟圖數（{len(disk_imgs)}）與 JSON（{len(json_imgs)}）不符！"
            )

        id_to_domain: dict[int, str] = {}
        domain_counts: Counter[str] = Counter()
        pku_boards_here: set[str] = set()
        for im in json_imgs:
            iid = int(im["id"])
            if iid in id_to_domain:
                raise RuntimeError(f"[FAIL-FAST] train_mixed_coco/{split_name} 出現重複 image_id={iid}！")
            dom = im.get("domain")
            if dom not in VALID_DOMAINS:
                raise RuntimeError(
                    f"[FAIL-FAST] train_mixed_coco/{split_name} image_id={iid} 缺少合法 domain：{dom!r}"
                )
            fname = Path(im["file_name"]).name
            if fname not in disk_names:
                raise FileNotFoundError(f"[FAIL-FAST] train_mixed_coco/{split_name} 缺影像檔：{fname}")
            id_to_domain[iid] = str(dom)
            domain_counts[str(dom)] += 1
            if dom == DOMAIN_PKU:
                bid = str(im.get("board_id") or "")
                if not bid:
                    src_img = str(im.get("source_image") or "")
                    bid = Path(src_img).stem.split("_")[0] if src_img else ""
                if bid not in expected_pku_boards:
                    raise RuntimeError(
                        f"[FAIL-FAST] train_mixed_coco/{split_name} 出現非法 PKU 母板 {bid!r}（預期⊂{sorted(expected_pku_boards)}）！"
                    )
                pku_boards_here.add(bid)

        if domain_counts[DOMAIN_PKU] == 0 or domain_counts[DOMAIN_DSPCBSD] == 0:
            raise RuntimeError(
                f"[FAIL-FAST] train_mixed_coco/{split_name} 缺少任一來源域：{dict(domain_counts)}"
            )

        for ann in json_anns:
            iid = int(ann["image_id"])
            if iid not in id_to_domain:
                raise RuntimeError(f"[FAIL-FAST] train_mixed_coco/{split_name} 標註指向未知 image_id={iid}！")
            cid0 = int(ann["category_id"]) - 1
            dom = id_to_domain[iid]
            if cid0 not in DOMAIN_ALLOWED_GT_IDS[dom]:
                raise RuntimeError(
                    f"[FAIL-FAST] train_mixed_coco/{split_name} 偵測到跨域非法標註："
                    f"domain={dom}, image_id={iid}, class_id={cid0}！"
                )

        exp_stat = mixed_stats_manifest.get(split_name, {})
        if "total_images" in exp_stat and len(json_imgs) != int(exp_stat["total_images"]):
            raise RuntimeError(
                f"[FAIL-FAST] train_mixed_coco/{split_name} 總圖數不符：預期 {exp_stat['total_images']}，實得 {len(json_imgs)}"
            )
        if "total_boxes" in exp_stat and len(json_anns) != int(exp_stat["total_boxes"]):
            raise RuntimeError(
                f"[FAIL-FAST] train_mixed_coco/{split_name} 總框數不符：預期 {exp_stat['total_boxes']}，實得 {len(json_anns)}"
            )

        seen_image_ids[split_name] = set(id_to_domain.keys())
        pku_tile_boards[split_name] = pku_boards_here
        mixed_report[split_name] = {
            "total_images": len(json_imgs),
            "total_boxes": len(json_anns),
            "domain_counts": dict(domain_counts),
            "pku_boards": sorted(pku_boards_here),
        }

    if seen_image_ids["train"] & seen_image_ids["valid"]:
        raise RuntimeError(
            "[FAIL-FAST] train_mixed_coco 的 train 與 valid 出現 image_id 重疊！會導致 PartialLabelSetCriterion 域查表衝突。"
        )
    if pku_tile_boards["train"] & pku_tile_boards["valid"]:
        raise RuntimeError(
            f"[FAIL-FAST] 混合切片層級 PKU 母板洩漏：{sorted(pku_tile_boards['train'] & pku_tile_boards['valid'])}"
        )

    # 3. 考場 A（PKU 6 類 full_val & full_test，純 RGB）驗證
    pku_summary = manifest.get("pku_summary", {})
    exam_a_val = _check_pku_full_eval_dir(
        data_root_dir / "pku_full_val",
        pku_splits["val"],
        pku_summary.get("val", {}).get("num_boxes"),
        "pku_full_val",
    )
    exam_a_test = _check_pku_full_eval_dir(
        data_root_dir / "pku_full_test",
        pku_splits["test"],
        pku_summary.get("test", {}).get("num_boxes"),
        "pku_full_test",
    )

    # 4. 考場 B（DsPCBSD+ 9 類完整 val 2,051 張）驗證
    ds_val_summary = manifest.get("dspcbsd_full_val_summary", {})
    exp_ds_val_imgs = int(ds_val_summary.get("num_images", DSPCBSD_EXPECTED_VAL_COUNT))
    exam_b_val = _check_dspcbsd_full_val_dir(
        data_root_dir / "dspcbsd_full_val",
        expected_images=exp_ds_val_imgs,
        expected_boxes=ds_val_summary.get("num_boxes"),
    )

    return {
        "pku_preprocess": pku_prep,
        "classes": list(UNIFIED_10_CLASS_CODES),
        "mixed_coco": mixed_report,
        "exam_a_pku_val": exam_a_val,
        "exam_a_pku_test": exam_a_test,
        "exam_b_dspcbsd_val": exam_b_val,
    }


def run_10cls_rawrgb_preflight(cfg: Replay10ClsRawRGBPreflightConfig) -> dict[str, Any]:
    """統一 10 類純 RGB ＋ 強色彩域隨機化執行前總急煞入口。"""
    req_pkgs: dict[str, str | None] = (
        {
            "rfdetr": LOCKED_RFDETR_VERSION,
            "supervision": LOCKED_SUPERVISION_VERSION,
            "albumentations": None,
            "peft": None,
            "pytorch-lightning": None,
            "pycocotools": None,
            "Pillow": None,
            "numpy": None,
        }
        if cfg.require_training_packages
        else {"Pillow": None, "numpy": None}
    )

    core_report = run_preflight_checks(
        PreflightConfig(
            dataset=None,
            output_save_dir=cfg.output_save_dir,
            required_files=(cfg.pretrain_weights_path,),
            require_cuda=cfg.require_cuda,
            require_output_writable=cfg.require_output_writable,
            required_packages=req_pkgs,
        )
    )

    print("=== [Preflight:pcb_10cls_replay_rgb_coloraug] 執行純 RGB 多域防洩漏與雙考場完整性驗證 ===")
    ds_report = check_10cls_rawrgb_dataset_integrity(cfg.data_root_dir, cfg.split_manifest_path)
    tr_m = ds_report["mixed_coco"]["train"]
    va_m = ds_report["mixed_coco"]["valid"]
    print(f"  [OK] PKU 前處理鎖定         : {ds_report['pku_preprocess']}（純原始 RGB，非銅色化）")
    print(
        f"  [OK] train_mixed_coco/train : {tr_m['total_images']} 張 ({tr_m['domain_counts']}, {tr_m['total_boxes']} 框)"
    )
    print(
        f"  [OK] train_mixed_coco/valid : {va_m['total_images']} 張 ({va_m['domain_counts']}, {va_m['total_boxes']} 框)"
    )
    print(
        f"  [OK] 考場 A PKU full_val    : {ds_report['exam_a_pku_val']['num_images']} 張 / "
        f"full_test: {ds_report['exam_a_pku_test']['num_images']} 張（母板零洩漏）"
    )
    print(
        f"  [OK] 考場 B DsPCBSD+ val    : {ds_report['exam_b_dspcbsd_val']['num_images']} 張 "
        f"({ds_report['exam_b_dspcbsd_val']['num_boxes']} 框)"
    )
    print("=== [Preflight:pcb_10cls_replay_rgb_coloraug] 全部純 RGB 10 類多域驗證通過！ ===")
    return {"core": core_report, "dataset_10cls": ds_report}
