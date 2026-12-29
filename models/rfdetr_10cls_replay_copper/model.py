"""統一 10 類回放微調獨立底座模型定義：RF-DETR-Large + 膨脹／侵蝕 5ch + 9→10 無損 Warm-start。

======================================================================
【檔案職責（完全獨立於既有模型目錄、零消融開關、多進程 DDP 安全）】
1. **灰階膨脹／侵蝕 5ch 殘差融合層（`MorphFeatureFusionAdapter`）**：
   - BT.601 灰階 → `F.pad(replicate)` + `F.max_pool2d` 計算動態自適應膨脹／侵蝕 →
     5ch Conv + GroupNorm + SiLU + Zero-Init 1×1 Conv 殘差融合。
   - 頂層 pre-hook `_morph_backbone_pre_hook` 以掃描 `_forward_pre_hooks` 冪等掛載
     （不殘留 `RemovableHandle` 屬性，確保多進程 DDP 與 `deepcopy` 100% 安全可序列化）。
2. **9 類 → 10 類無損 Warm-start（`build_warm_start_9_to_10_payload`）**：
   - 保留原 DsPCBSD+ 9 類順序 `0..8`（`SH, SP, SC, OP, MB, HB, CS, CFO, BMFO`）100% 無損搬移，
     末位背景槽 `dst[10] <- src[9]` 100% 無損搬移，新增之第 10 類 `9:MH` 保留 RF-DETR 預設初始化。
   - 強制承接原 9 類實驗組已學得之 `backbone.0.morph_adapter.*`（缺漏或誤傳 Raw LoRA 立即 Fail-Fast）。
3. **原生 10 類推論器（`RFDETR10ClsMorphDetector`）與零顯存雙考場視圖（`RFDETR10ClsEvalView`）**：
   - 原生 `RFDETR10ClsMorphDetector` 繼承 `models.base.BaseTileDetector`，輸出完整 10 類。
   - `RFDETR10ClsEvalView` 共享同一份 GPU 模型權重（零額外顯存），將 10 類輸出投影至：
     * 考場 A（PKU 6 類 `MH, MB, OC, SH, SP, SC`），並獨立記錄範圍外 4 類（`HB/CS/CFO/BMFO`）統計；
     * 考場 B（DsPCBSD+ 9 類 `SH..BMFO`），並獨立記錄範圍外 `MH` 統計；
     直接無縫呼叫原版 `core/evaluator.py`（`core/` 0 行改動）。
======================================================================
"""

from __future__ import annotations

import pickle
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from models.base import BaseTileDetector, TileDetection
from models.rfdetr_10cls_replay_copper.constants import (
    DSPCBSD_9_CLASS_CODES,
    DSPCBSD_9_NUM_CLASSES,
    EXAM_A_PKU6_CLASS_CODES,
    MORPH_HIDDEN_CHANNELS,
    MORPH_ORIG_RADIUS,
    MORPH_ORIG_REF_SIZE,
    UNIFIED_10_CLASS_CODES,
    UNIFIED_10_NUM_CLASSES,
    UNIFIED_10_TO_EXAM_A_PKU6_MAP,
    UNIFIED_10_TO_EXAM_B_DSPCBSD9_MAP,
)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


def compute_adaptive_morph_kernel(
    height: int,
    width: int,
    orig_ref_size: int = MORPH_ORIG_REF_SIZE,
    orig_morph_radius: int = MORPH_ORIG_RADIUS,
) -> tuple[int, int]:
    """依輸入解析度動態縮放形態學半徑與奇數 kernel size。"""
    min_dim = min(int(height), int(width))
    radius = max(1, int(round(min_dim * orig_morph_radius / float(orig_ref_size))))
    return 2 * radius + 1, radius


if nn is not None:

    class MorphFeatureFusionAdapter(nn.Module):
        """Zero-Init 灰階膨脹（Dilation）＋侵蝕（Erosion）殘差特徵融合層。"""

        IMAGENET_MEAN = (0.485, 0.456, 0.406)
        IMAGENET_STD = (0.229, 0.224, 0.225)

        def __init__(
            self,
            hidden_channels: int = MORPH_HIDDEN_CHANNELS,
            orig_ref_size: int = MORPH_ORIG_REF_SIZE,
            orig_morph_radius: int = MORPH_ORIG_RADIUS,
        ) -> None:
            super().__init__()
            self.hidden_channels = int(hidden_channels)
            self.orig_ref_size = int(orig_ref_size)
            self.orig_morph_radius = int(orig_morph_radius)

            self.register_buffer(
                "img_mean",
                torch.tensor(self.IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
                persistent=False,
            )
            self.register_buffer(
                "img_std",
                torch.tensor(self.IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
                persistent=False,
            )
            self.register_buffer(
                "luma_weight",
                torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1),
                persistent=False,
            )

            num_groups = 4 if self.hidden_channels % 4 == 0 else 1
            self.fuse = nn.Sequential(
                nn.Conv2d(5, self.hidden_channels, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(num_groups, self.hidden_channels),
                nn.SiLU(inplace=True),
                nn.Conv2d(self.hidden_channels, 3, kernel_size=1, padding=0, bias=True),
            )
            nn.init.zeros_(self.fuse[-1].weight)
            nn.init.zeros_(self.fuse[-1].bias)

        def get_morph_config(self) -> dict[str, int]:
            return {
                "hidden_channels": self.hidden_channels,
                "orig_ref_size": self.orig_ref_size,
                "orig_morph_radius": self.orig_morph_radius,
            }

        def compute_morph_maps(
            self, x_norm: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
            dtype = x_norm.dtype
            mean = self.img_mean.to(device=x_norm.device, dtype=dtype)
            std = self.img_std.to(device=x_norm.device, dtype=dtype)
            luma = self.luma_weight.to(device=x_norm.device, dtype=dtype)

            rgb01 = (x_norm * std + mean).clamp(0.0, 1.0)
            gray = (rgb01 * luma).sum(dim=1, keepdim=True)

            _, _, h, w = gray.shape
            k, r = compute_adaptive_morph_kernel(h, w, self.orig_ref_size, self.orig_morph_radius)

            gray_pad = F.pad(gray, (r, r, r, r), mode="replicate")
            dilation = F.max_pool2d(gray_pad, kernel_size=k, stride=1)

            neg_pad = F.pad(-gray, (r, r, r, r), mode="replicate")
            erosion = -F.max_pool2d(neg_pad, kernel_size=k, stride=1)
            return gray, dilation, erosion, k

        def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
            _, dilation, erosion, _ = self.compute_morph_maps(x_norm)
            dil_scaled = (dilation - 0.5) / 0.25
            ero_scaled = (erosion - 0.5) / 0.25
            feat_5ch = torch.cat([x_norm, dil_scaled, ero_scaled], dim=1)
            return x_norm + self.fuse(feat_5ch)


def _morph_backbone_pre_hook(module: Any, inputs: tuple[Any, ...]) -> tuple[Any, ...] | None:
    """頂層 pre-hook：相容 NestedTensor、raw Tensor、EMA deepcopy 與多進程 DDP。"""
    adapter = getattr(module, "morph_adapter", None)
    if adapter is None or not inputs:
        return None
    inp = inputs[0]
    if hasattr(inp, "tensors") and hasattr(inp, "mask"):
        return (type(inp)(adapter(inp.tensors), inp.mask),) + inputs[1:]
    if torch is not None and isinstance(inp, torch.Tensor):
        return (adapter(inp),) + inputs[1:]
    return None


def attach_morph_fusion_adapter(
    nn_model: Any,
    hidden_channels: int = MORPH_HIDDEN_CHANNELS,
    orig_ref_size: int = MORPH_ORIG_REF_SIZE,
    orig_morph_radius: int = MORPH_ORIG_RADIUS,
) -> Any:
    """將 MorphFeatureFusionAdapter 冪等掛載於 `nn_model.backbone[0].morph_adapter`（多進程 DDP 安全）。"""
    if nn is None:
        raise RuntimeError("需要安裝 PyTorch 才能掛載 MorphFeatureFusionAdapter。")
    backbone_mod = nn_model.backbone[0]

    # 冪等清除既有 _morph_backbone_pre_hook（不把 RemovableHandle 存成模組屬性，保持乾淨可 pickle）
    pre_hooks = getattr(backbone_mod, "_forward_pre_hooks", None)
    if isinstance(pre_hooks, dict):
        stale_keys = [k for k, fn in list(pre_hooks.items()) if fn is _morph_backbone_pre_hook]
        for k in stale_keys:
            pre_hooks.pop(k, None)

    adapter = MorphFeatureFusionAdapter(
        hidden_channels=hidden_channels,
        orig_ref_size=orig_ref_size,
        orig_morph_radius=orig_morph_radius,
    )
    backbone_mod.morph_adapter = adapter
    backbone_mod.register_forward_pre_hook(_morph_backbone_pre_hook)
    return adapter


def is_lora_state_dict(state_dict: dict[str, Any]) -> bool:
    """檢查 state_dict 是否包含未合併之 PEFT LoRA 鍵值。"""
    return any("base_model.model" in k or "lora_A" in k or "lora_B" in k for k in state_dict.keys())


def build_warm_start_9_to_10_payload(
    src_sd: dict[str, Any],
    ref_10cls_model: Any,
    *,
    num_src_classes: int = DSPCBSD_9_NUM_CLASSES,
    num_dst_classes: int = UNIFIED_10_NUM_CLASSES,
    require_morph_adapter: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """將 DsPCBSD+ 9 類實驗組最佳合併權重 100% 無損承接至統一 10 類模型。

    無損承接規則：
    - `0..8`（`SH, SP, SC, OP, MB, HB, CS, CFO, BMFO`）：`new_t[:9] = src_t[:9]`（100% 無損搬移）。
    - 新增第 10 類 `9:MH`：保留 RF-DETR 預設初始化（不覆寫）。
    - 末位背景／無物件槽（`dst_dim == 11` 且 `src_dim == 10`）：`new_t[10] = src_t[9]`（100% 無損搬移）。
    - `backbone.0.morph_adapter.*`：完整抽出至 `morph_sd`，供 `attach_morph_fusion_adapter()` 後 `strict=True` 載入。
    """
    if torch is None:
        raise RuntimeError("需要安裝 PyTorch 才能執行 9->10 無損 Warm-start 權重承接。")
    if is_lora_state_dict(src_sd):
        raise RuntimeError(
            "[FAIL-FAST] 來源 9 類權重為未合併之 Raw LoRA 版！請改用合併版權重（pcb_morph_lora_best_merged.pth）。"
        )

    morph_prefix = "backbone.0.morph_adapter."
    morph_sd = {
        k[len(morph_prefix):]: v.detach().cpu().clone()
        for k, v in src_sd.items()
        if k.startswith(morph_prefix)
    }
    if require_morph_adapter and not morph_sd:
        raise RuntimeError(
            "[FAIL-FAST] 來源 9 類權重缺少 backbone.0.morph_adapter.* 鍵！"
            "本實驗指定以既有 9 類實驗組合併權重（pcb_morph_lora_best_merged.pth）作為起點，嚴禁誤換純 3ch 對照組權重。"
        )

    dst_sd = ref_10cls_model.state_dict()
    base_10cls_sd: dict[str, Any] = {}
    exact_loaded = 0
    expanded_head_keys: list[str] = []
    missing_unexpected: list[str] = []

    for k, dst_t in dst_sd.items():
        if k not in src_sd:
            missing_unexpected.append(k)
            continue
        src_t = src_sd[k]
        if src_t.shape == dst_t.shape:
            base_10cls_sd[k] = src_t.detach().cpu().to(dtype=dst_t.dtype).clone()
            exact_loaded += 1
        elif "class_embed" in k and src_t.ndim == dst_t.ndim and src_t.shape[1:] == dst_t.shape[1:]:
            s0, d0 = int(src_t.shape[0]), int(dst_t.shape[0])
            valid_with_bg = (s0 == num_src_classes + 1) and (d0 == num_dst_classes + 1)
            valid_no_bg = (s0 == num_src_classes) and (d0 == num_dst_classes)
            if not (valid_with_bg or valid_no_bg):
                raise RuntimeError(
                    f"[FAIL-FAST] 9->10 分類頭 {k} 維度異常：src={tuple(src_t.shape)} vs dst={tuple(dst_t.shape)} "
                    f"（預期 {num_src_classes}(+1) -> {num_dst_classes}(+1)）"
                )

            # 1. 先複製目標張量（新增類 9:MH 維持 RF-DETR 預設初始化）
            new_t = dst_t.detach().cpu().clone()
            src_cpu = src_t.detach().cpu().to(dtype=dst_t.dtype)

            # 2. 原 9 類 0..8 100% 無損搬移
            new_t[:num_src_classes] = src_cpu[:num_src_classes]

            # 3. 末位背景槽 dst[10] <- src[9] 無損搬移
            if valid_with_bg:
                new_t[-1] = src_cpu[-1]

            base_10cls_sd[k] = new_t
            expanded_head_keys.append(
                f"{k}: {tuple(src_t.shape)} -> {tuple(new_t.shape)} "
                f"(0..8 lossless + {'bg[10]<-src[9]' if valid_with_bg else 'no-bg'}, 9:MH=default_init)"
            )
        else:
            raise RuntimeError(
                f"[FAIL-FAST] 非分類頭張量形狀不匹配：{k}（src={tuple(src_t.shape)} vs dst={tuple(dst_t.shape)}）"
            )

    if missing_unexpected:
        raise RuntimeError(
            f"[FAIL-FAST] 載入 9 類起始權重時發現缺失鍵（共 {len(missing_unexpected)} 個）：{missing_unexpected[:5]}"
        )
    if not expanded_head_keys:
        raise RuntimeError("[FAIL-FAST] 未偵測到任何 9->10 分類頭張量，請確認目標模型是否為 10 類！")

    report = {
        "exact_loaded_base_keys": exact_loaded,
        "lossless_9_to_10_head_keys": expanded_head_keys,
        "inherited_classes": [f"{i}:{UNIFIED_10_CLASS_CODES[i]}" for i in range(num_src_classes)],
        "default_init_new_classes": [f"{i}:{UNIFIED_10_CLASS_CODES[i]}" for i in range(num_src_classes, num_dst_classes)],
        "inherited_morph_adapter_keys": len(morph_sd),
        "morph_adapter_init_mode": "inherited_from_9cls_exp" if morph_sd else "zero_init_fresh",
    }
    return base_10cls_sd, morph_sd, report


class RFDETR10ClsMorphDetector(BaseTileDetector):
    """統一 10 類微調模型（膨脹／侵蝕 5ch）原生推論封裝，直接相容 `core/evaluator.py` 與 10 類 Demo。"""

    def __init__(
        self,
        detr_model: Any,
        *,
        name: str,
        eval_res: int,
        weights_path: Path,
        morph_config: dict[str, Any],
    ) -> None:
        self._detr = detr_model
        self._name = name
        self._eval_res = int(eval_res)
        self._weights_path = Path(weights_path)
        self._morph_config = dict(morph_config)

    @property
    def model_name(self) -> str:
        return self._name

    @property
    def class_names(self) -> list[str]:
        return list(UNIFIED_10_CLASS_CODES)

    @property
    def eval_resolution(self) -> int:
        return self._eval_res

    def get_model_info(self) -> dict[str, Any]:
        return {
            "model_name": self._name,
            "architecture": "RFDETRLarge + MorphFeatureFusionAdapter (5ch) + LoRA (merged, 10-class replay)",
            "weights_file": self._weights_path.name,
            "morph_config": self._morph_config,
            "class_names": list(UNIFIED_10_CLASS_CODES),
            "num_classes": UNIFIED_10_NUM_CLASSES,
            "eval_resolution": self._eval_res,
        }

    def predict_tiles(
        self,
        tile_images: Sequence[Any],
        conf: float = 0.001,
        batch_size: int = 8,
    ) -> list[list[TileDetection]]:
        all_results: list[list[TileDetection]] = []
        bs = max(1, int(batch_size))
        for start in range(0, len(tile_images), bs):
            batch_imgs = list(tile_images[start : start + bs])
            preds = self._detr.predict(
                batch_imgs,
                threshold=float(conf),
                shape=(self._eval_res, self._eval_res),
                include_source_image=False,
            )
            if not isinstance(preds, list):
                preds = [preds]
            for det in preds:
                tile_dets: list[TileDetection] = []
                xyxy = det.xyxy
                scores = det.confidence
                cls_ids = det.class_id
                for j in range(len(xyxy)):
                    cid = int(cls_ids[j])
                    if not (0 <= cid < UNIFIED_10_NUM_CLASSES):
                        continue
                    x1, y1, x2, y2 = (float(v) for v in xyxy[j])
                    tile_dets.append(
                        {
                            "class_id": cid,
                            "class_name": UNIFIED_10_CLASS_CODES[cid],
                            "score": float(scores[j]),
                            "bbox_xyxy": [x1, y1, x2, y2],
                        }
                    )
                all_results.append(tile_dets)
        return all_results


class RFDETR10ClsEvalView(BaseTileDetector):
    """零額外顯存之類別投影視圖：讓單一 10 類模型無修改對接 `core/evaluator.py` 雙考場。

    - 考場 A（PKU 6 類）：投影至 `["MH", "MB", "OC", "SH", "SP", "SC"]`，
      將外部 4 類（`HB, CS, CFO, BMFO`）過濾統計獨立存於 `get_extra_eval_stats()`。
    - 考場 B（DsPCBSD+ 9 類）：投影至 `["SH", "SP", "SC", "OP", "MB", "HB", "CS", "CFO", "BMFO"]`，
      將外部 1 類（`MH`）過濾統計獨立存於 `get_extra_eval_stats()`。
    """

    def __init__(
        self,
        base_detector: BaseTileDetector,
        *,
        target_class_names: Sequence[str],
        src_to_dst_id_map: Mapping[int, int],
        view_label: str,
    ) -> None:
        self._base = base_detector
        self._target_class_names = [str(c) for c in target_class_names]
        self._src_to_dst = {int(k): int(v) for k, v in src_to_dst_id_map.items()}
        self._view_label = str(view_label)
        self._base_class_names = list(base_detector.class_names)
        self._filtered_counts: Counter[str] = Counter()
        self._filtered_max_score: dict[str, float] = {}

    @classmethod
    def for_exam_a_pku_6cls(cls, base_detector: BaseTileDetector) -> "RFDETR10ClsEvalView":
        """建立考場 A（PKU 6 類 `MH, MB, OC, SH, SP, SC`）投影視圖。"""
        return cls(
            base_detector,
            target_class_names=EXAM_A_PKU6_CLASS_CODES,
            src_to_dst_id_map=UNIFIED_10_TO_EXAM_A_PKU6_MAP,
            view_label="exam_a_pku_6cls",
        )

    @classmethod
    def for_exam_b_dspcbsd_9cls(cls, base_detector: BaseTileDetector) -> "RFDETR10ClsEvalView":
        """建立考場 B（DsPCBSD+ 9 類 `SH..BMFO`）防遺忘投影視圖。"""
        return cls(
            base_detector,
            target_class_names=DSPCBSD_9_CLASS_CODES,
            src_to_dst_id_map=UNIFIED_10_TO_EXAM_B_DSPCBSD9_MAP,
            view_label="exam_b_dspcbsd_9cls",
        )

    @property
    def model_name(self) -> str:
        return f"{self._base.model_name}__{self._view_label}"

    @property
    def class_names(self) -> list[str]:
        return list(self._target_class_names)

    @property
    def eval_resolution(self) -> int:
        return int(self._base.eval_resolution)

    def reset_stats(self) -> None:
        self._filtered_counts.clear()
        self._filtered_max_score.clear()

    def get_extra_eval_stats(self) -> dict[str, Any]:
        return {
            "eval_view": self._view_label,
            "projected_class_names": list(self._target_class_names),
            "out_of_scope_tile_filtered_counts": dict(self._filtered_counts),
            "out_of_scope_tile_filtered_total": int(sum(self._filtered_counts.values())),
            "out_of_scope_tile_max_scores": {k: round(v, 5) for k, v in sorted(self._filtered_max_score.items())},
        }

    def get_model_info(self) -> dict[str, Any]:
        info = dict(self._base.get_model_info())
        info["eval_view"] = self._view_label
        info["projected_class_names"] = list(self._target_class_names)
        info["projected_num_classes"] = len(self._target_class_names)
        return info

    def predict_tiles(
        self,
        tile_images: Sequence[Any],
        conf: float = 0.001,
        batch_size: int = 8,
    ) -> list[list[TileDetection]]:
        raw_per_tile = self._base.predict_tiles(tile_images, conf=conf, batch_size=batch_size)
        projected_all: list[list[TileDetection]] = []
        for dets in raw_per_tile:
            kept: list[TileDetection] = []
            for d in dets:
                src_cid = int(d["class_id"])
                sc = float(d["score"])
                if src_cid in self._src_to_dst:
                    dst_cid = self._src_to_dst[src_cid]
                    kept.append(
                        {
                            "class_id": dst_cid,
                            "class_name": self._target_class_names[dst_cid],
                            "score": sc,
                            "bbox_xyxy": list(d["bbox_xyxy"]),
                        }
                    )
                else:
                    src_name = (
                        self._base_class_names[src_cid]
                        if 0 <= src_cid < len(self._base_class_names)
                        else f"cls_{src_cid}"
                    )
                    self._filtered_counts[src_name] += 1
                    prev = self._filtered_max_score.get(src_name, -1.0)
                    if sc > prev:
                        self._filtered_max_score[src_name] = sc
            projected_all.append(kept)
        return projected_all


def load_10cls_morph_detector(
    checkpoint_path: str | Path,
    *,
    device: str | None = None,
    eval_resolution: int | None = None,
    model_name: str | None = None,
) -> tuple[RFDETR10ClsMorphDetector, dict[str, Any]]:
    """完全離線載入統一 10 類微調權重（自動識別 Raw LoRA / Merged，`strict=True`）。"""
    if torch is None:
        raise RuntimeError("需要安裝 PyTorch 與 rfdetr==1.8.3 才能載入模型。")
    from rfdetr import RFDETRLarge

    wp = Path(checkpoint_path)
    if not wp.is_file():
        raise FileNotFoundError(f"[FAIL-FAST] 找不到 10 類回放微調權重：{wp}")

    ckpt = torch.load(str(wp), map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    cls_names = (
        list(ckpt.get("class_names", UNIFIED_10_CLASS_CODES))
        if isinstance(ckpt, dict)
        else list(UNIFIED_10_CLASS_CODES)
    )
    if cls_names != list(UNIFIED_10_CLASS_CODES):
        raise RuntimeError(f"[FAIL-FAST] 權重類別表不符！預期 {list(UNIFIED_10_CLASS_CODES)}，實得 {cls_names}")

    train_res = int(ckpt.get("train_resolution", ckpt.get("resolution", 640))) if isinstance(ckpt, dict) else 640
    eff_eval_res = int(
        eval_resolution
        if eval_resolution is not None
        else (ckpt.get("eval_resolution", 704) if isinstance(ckpt, dict) else 704)
    )
    is_lora = bool((ckpt.get("is_lora") if isinstance(ckpt, dict) else False) or is_lora_state_dict(sd))
    morph_cfg = (ckpt.get("morph_config") if isinstance(ckpt, dict) else None) or {
        "hidden_channels": MORPH_HIDDEN_CHANNELS,
        "orig_ref_size": MORPH_ORIG_REF_SIZE,
        "orig_morph_radius": MORPH_ORIG_RADIUS,
    }

    detr = RFDETRLarge(
        pretrain_weights=None,
        num_classes=UNIFIED_10_NUM_CLASSES,
        resolution=train_res,
        backbone_lora=is_lora,
    )
    attach_morph_fusion_adapter(
        detr.model.model,
        hidden_channels=morph_cfg["hidden_channels"],
        orig_ref_size=morph_cfg["orig_ref_size"],
        orig_morph_radius=morph_cfg["orig_morph_radius"],
    )
    detr.model.model.load_state_dict(sd, strict=True)
    detr.model.class_names = list(UNIFIED_10_CLASS_CODES)
    detr.model.resolution = eff_eval_res

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    detr.model.device = torch.device(dev)
    detr.model.model.to(dev).eval()

    det_name = model_name or (
        str(ckpt.get("experiment_name")) if isinstance(ckpt, dict) and ckpt.get("experiment_name") else wp.stem
    )
    detector = RFDETR10ClsMorphDetector(
        detr,
        name=det_name,
        eval_res=eff_eval_res,
        weights_path=wp,
        morph_config=morph_cfg,
    )
    return detector, ckpt if isinstance(ckpt, dict) else {}


def run_warm_start_9_to_10_self_test() -> None:
    """合成張量單元測試：驗證 9→10 無損搬移、MH 保留預設初始化、morph_adapter 抽出與 DDP pickle 安全。"""
    if torch is None or nn is None:
        raise RuntimeError("需要安裝 PyTorch 才能執行 9→10 Warm-start 自檢。")

    class _DummyBackbone0(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv2d(3, 4, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.conv(x)

    class _DummyModel(nn.Module):
        def __init__(self, n_cls_out: int) -> None:
            super().__init__()
            self.backbone = nn.ModuleList([_DummyBackbone0()])
            self.class_embed = nn.Linear(8, n_cls_out)
            self.enc_out_class_embed = nn.Linear(8, n_cls_out)

    torch.manual_seed(0)
    src_m = _DummyModel(10)  # 9 classes + 1 bg
    attach_morph_fusion_adapter(src_m)
    with torch.no_grad():
        src_m.backbone[0].morph_adapter.fuse[-1].weight.fill_(0.123)
    src_sd = src_m.state_dict()

    torch.manual_seed(99)
    dst_m = _DummyModel(11)  # 10 classes + 1 bg
    orig_mh_w = dst_m.class_embed.weight[9].detach().clone()
    orig_mh_b = dst_m.class_embed.bias[9].detach().clone()

    base_sd, morph_sd, report = build_warm_start_9_to_10_payload(src_sd, dst_m)
    assert torch.equal(base_sd["class_embed.weight"][:9], src_sd["class_embed.weight"][:9])
    assert torch.equal(base_sd["class_embed.bias"][:9], src_sd["class_embed.bias"][:9])
    assert torch.equal(base_sd["class_embed.weight"][10], src_sd["class_embed.weight"][9])
    assert torch.equal(base_sd["class_embed.bias"][10], src_sd["class_embed.bias"][9])
    assert torch.equal(base_sd["class_embed.weight"][9], orig_mh_w)
    assert torch.equal(base_sd["class_embed.bias"][9], orig_mh_b)
    assert len(morph_sd) > 0 and torch.allclose(morph_sd["fuse.3.weight"], torch.full_like(morph_sd["fuse.3.weight"], 0.123))
    assert report["default_init_new_classes"] == ["9:MH"]

    # 測試 DDP spawn pickle 序列化與冪等掛載（使用頂層 PyTorch 模組確保真實測到 adapter 與 pre-hook）
    adapter = attach_morph_fusion_adapter(dst_m)
    adapter.load_state_dict(morph_sd, strict=True)
    attach_morph_fusion_adapter(dst_m)  # 第二次掛載必須冪等不疊加 hook
    assert len(dst_m.backbone[0]._forward_pre_hooks) == 1

    top_mod = nn.Module()
    top_mod.backbone = nn.ModuleList([nn.Conv2d(3, 4, kernel_size=1)])
    top_adapter = attach_morph_fusion_adapter(top_mod)
    top_adapter.load_state_dict(morph_sd, strict=True)
    attach_morph_fusion_adapter(top_mod)
    assert len(top_mod.backbone[0]._forward_pre_hooks) == 1
    restored = pickle.loads(pickle.dumps(top_mod))
    assert len(restored.backbone[0]._forward_pre_hooks) == 1
    out = restored.backbone[0](torch.randn(1, 3, 32, 32))
    assert out.shape == (1, 4, 32, 32)
    print("[OK] models/rfdetr_10cls_replay_copper/model.py 9→10 無損 Warm-start 與 DDP Pickle 自檢通過！")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    run_warm_start_9_to_10_self_test()
