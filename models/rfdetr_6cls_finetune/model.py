"""完整 6 類微調獨立底座模型定義：RF-DETR-Large + 膨脹／侵蝕 5ch 殘差融合 + Backbone LoRA。

======================================================================
【檔案職責（零消融開關、架構完全鎖死）】
本模組定義完整 6 類微調消融組 A（Otsu 銅色化）與消融組 B（純原始 RGB）共同使用之唯一底座模型，
確保兩組實驗的模型架構、形態學特徵與 9→6 類部分 Warm-start 分類頭初始化 100% 一致：

1. **灰階膨脹／侵蝕 5ch 殘差融合層（`MorphFeatureFusionAdapter`）**：
   - 完整保留既有乾淨實作（BT.601 灰階 → `F.pad(replicate)` + `F.max_pool2d` 計算精確膨脹／侵蝕
     → 5ch Conv+GroupNorm+SiLU+Zero-Init 1×1 Conv 殘差相加）。
   - 透過模組頂層 pre-hook `_morph_backbone_pre_hook` 掛載於 `backbone[0].morph_adapter`，
     完整相容 `NestedTensor` 與 EMA `deepcopy`。
2. **9 類 → 6 類分類頭部分 Warm-start 精準對應（`build_warm_start_9_to_6_payload`）**：
   - PKU 完整 6 類順序（0-based）：`0:MH, 1:MB, 2:OC, 3:SH, 4:SP, 5:SC`。
   - 來源 DsPCBSD+ 9 類順序（0-based）：`0:SH, 1:SP, 2:SC, 3:OP, 4:MB, 5:HB, 6:CS, 7:CFO, 8:BMFO`。
   - 對所有分類頭層（`class_embed` 與 encoder/aux `class_embed`）：
     * **新增類別 `dst 0 (MH / missing_hole)`**：保留 RF-DETR 預設初始化（不覆寫）。
     * **5 個共同類別精準搬移**：
       `dst 1 (MB) <- src 4 (MB)`、`dst 2 (OC) <- src 3 (OP)`、
       `dst 3 (SH) <- src 0 (SH)`、`dst 4 (SP) <- src 1 (SP)`、`dst 5 (SC) <- src 2 (SC)`。
     * **末位背景／無物件槽（當輸出維度為 `7 = 6+1` 且來源為 `10 = 9+1`）**：
       `dst 6 <- src 9`（`dst[-1] <- src[-1]`）。
   - 同步承接已學得之 `morph_adapter.*` 權重（若起始權重為純 3ch BoardEye 則維持 Zero-Init）。
3. **推論封裝（`RFDETR6ClsMorphDetector`）與離線載入器（`load_6cls_morph_detector`）**：
   - 繼承 `models.base.BaseTileDetector`，直接相容 `core/evaluator.py` 與未來交付打包。
   - 載入權重一律 `pretrain_weights=None` + `strict=True`，完全離線。

【相依關係】
- 上游依賴：`models/rfdetr_6cls_finetune/constants.py`、`models/base.py`、`torch`、`rfdetr==1.8.3`。
- 下游被誰呼叫：`models/rfdetr_6cls_finetune/train.py`、完整 6 類微調代跑 `.ipynb`。
======================================================================
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from models.rfdetr_6cls_finetune.constants import (
    MORPH_HIDDEN_CHANNELS,
    PKU6_CLASS_CODES,
    PKU6_NUM_CLASSES,
    PKU6_WARM_START_DST_TO_SRC_9CLS,
)
from models.base import BaseTileDetector, TileDetection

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
    orig_ref_size: int = 226,
    orig_morph_radius: int = 1,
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
            orig_ref_size: int = 226,
            orig_morph_radius: int = 1,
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
    """頂層 pre-hook：相容 NestedTensor、raw Tensor 與 RFDETREMACallback deepcopy。"""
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
    orig_ref_size: int = 226,
    orig_morph_radius: int = 1,
) -> Any:
    """將 MorphFeatureFusionAdapter 掛載於 `nn_model.backbone[0].morph_adapter`。"""
    if nn is None:
        raise RuntimeError("需要安裝 PyTorch 才能掛載 MorphFeatureFusionAdapter。")
    backbone_mod = nn_model.backbone[0]
    old_handle = getattr(backbone_mod, "_morph_hook_handle", None)
    if old_handle is not None:
        old_handle.remove()
    adapter = MorphFeatureFusionAdapter(
        hidden_channels=hidden_channels,
        orig_ref_size=orig_ref_size,
        orig_morph_radius=orig_morph_radius,
    )
    backbone_mod.morph_adapter = adapter
    backbone_mod._morph_hook_handle = backbone_mod.register_forward_pre_hook(_morph_backbone_pre_hook)
    return adapter


def is_lora_state_dict(state_dict: dict[str, Any]) -> bool:
    """檢查 state_dict 是否包含未合併之 PEFT LoRA 鍵值。"""
    return any("base_model.model" in k or "lora_A" in k or "lora_B" in k for k in state_dict.keys())


def build_warm_start_9_to_6_payload(
    src_sd: dict[str, Any],
    ref_6cls_model: Any,
    *,
    dst_to_src_map: dict[int, int] = PKU6_WARM_START_DST_TO_SRC_9CLS,
    num_dst_classes: int = PKU6_NUM_CLASSES,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """將 DsPCBSD+ 9 類預訓練權重部分 Warm-start 至 PKU 完整 6 類模型。

    精準對應規則：
    - 目標 6 類（0-based）：`0:MH (新增保留預設初始化), 1:MB, 2:OC, 3:SH, 4:SP, 5:SC`。
    - 來源 9 類（0-based）：`0:SH, 1:SP, 2:SC, 3:OP, 4:MB, 5:HB, 6:CS, 7:CFO, 8:BMFO`。
    - 針對每個 `class_embed` 張量：
      * 先複製 `dst_t`（保留 `dst 0: MH` 之 RF-DETR 原生預設初始化）。
      * 依 `dst_to_src_map` 精準填入 5 個共同類別（`1<-4, 2<-3, 3<-0, 4<-1, 5<-2`）。
      * 若輸出維度含末位背景／無物件槽（`dst_dim == 7` 且 `src_dim == 10`），同步承接 `new_t[6] = src_t[9]`。
    - 同步抽出 `backbone.0.morph_adapter.*` 供 `attach_morph_fusion_adapter()` 後 `strict=True` 載入。
    """
    if torch is None:
        raise RuntimeError("需要安裝 PyTorch 才能執行 9->6 部分 Warm-start 權重對應。")

    dst_sd = ref_6cls_model.state_dict()
    base_6cls_sd: dict[str, Any] = {}
    exact_loaded = 0
    partial_warm_keys: list[str] = []
    missing_unexpected: list[str] = []

    for k, dst_t in dst_sd.items():
        if k not in src_sd:
            missing_unexpected.append(k)
            continue
        src_t = src_sd[k]
        if src_t.shape == dst_t.shape:
            base_6cls_sd[k] = src_t.detach().cpu().to(dtype=dst_t.dtype).clone()
            exact_loaded += 1
        elif "class_embed" in k and src_t.ndim == dst_t.ndim and src_t.shape[1:] == dst_t.shape[1:]:
            s0, d0 = int(src_t.shape[0]), int(dst_t.shape[0])
            if d0 not in (num_dst_classes, num_dst_classes + 1):
                raise RuntimeError(
                    f"[FAIL-FAST] 目標 6 類分類頭 {k} 維度異常：dst={tuple(dst_t.shape)}"
                )
            max_src_needed = max(dst_to_src_map.values())
            if s0 <= max_src_needed:
                raise RuntimeError(
                    f"[FAIL-FAST] 來源 9 類分類頭 {k} 維度不足：src={tuple(src_t.shape)}"
                )

            # 1. 保留所有目標列之 RF-DETR 預設初始化（新增類 dst 0: MH 維持原生初始化）
            new_t = dst_t.detach().cpu().clone()
            src_cpu = src_t.detach().cpu().to(dtype=dst_t.dtype)

            # 2. 精準承接 5 個共同類別權重（MB, OC<-OP, SH, SP, SC）
            for dst_idx, src_idx in dst_to_src_map.items():
                new_t[dst_idx] = src_cpu[src_idx]

            # 3. 若具備末位背景／無物件槽（7 = 6+1 對應 10 = 9+1），一併承接
            has_bg_slot = (d0 == num_dst_classes + 1) and (s0 >= num_dst_classes + 1)
            if has_bg_slot:
                new_t[-1] = src_cpu[-1]

            base_6cls_sd[k] = new_t
            partial_warm_keys.append(
                f"{k}: {tuple(src_t.shape)} -> {tuple(new_t.shape)} (5 shared + {'bg' if has_bg_slot else 'no-bg'}, MH=default_init)"
            )
        else:
            raise RuntimeError(
                f"[FAIL-FAST] 非分類頭張量形狀不匹配：{k}（src={tuple(src_t.shape)} vs dst={tuple(dst_t.shape)}）"
            )

    if missing_unexpected:
        raise RuntimeError(
            f"[FAIL-FAST] 載入起始權重時發現缺失鍵（共 {len(missing_unexpected)} 個）：{missing_unexpected[:5]}"
        )

    morph_prefix = "backbone.0.morph_adapter."
    morph_sd = {
        k[len(morph_prefix):]: v.detach().cpu().clone()
        for k, v in src_sd.items()
        if k.startswith(morph_prefix)
    }
    report = {
        "exact_loaded_base_keys": exact_loaded,
        "partial_warm_start_head_keys": partial_warm_keys,
        "dst_to_src_class_mapping": {f"{d}:{PKU6_CLASS_CODES[d]}": s for d, s in sorted(dst_to_src_map.items())},
        "default_init_new_classes": [f"{i}:{PKU6_CLASS_CODES[i]}" for i in range(num_dst_classes) if i not in dst_to_src_map],
        "inherited_morph_adapter_keys": len(morph_sd),
        "morph_adapter_init_mode": "inherited_from_9cls_exp" if morph_sd else "zero_init_fresh",
    }
    return base_6cls_sd, morph_sd, report


class RFDETR6ClsMorphDetector(BaseTileDetector):
    """PKU 完整 6 類微調模型（膨脹／侵蝕 5ch）推論封裝，直接相容 `core/evaluator.py`。"""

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
        return list(PKU6_CLASS_CODES)

    @property
    def eval_resolution(self) -> int:
        return self._eval_res

    def get_model_info(self) -> dict[str, Any]:
        return {
            "model_name": self._name,
            "architecture": "RFDETRLarge + MorphFeatureFusionAdapter (5ch) + LoRA (merged)",
            "weights_file": self._weights_path.name,
            "morph_config": self._morph_config,
            "class_names": list(PKU6_CLASS_CODES),
            "num_classes": PKU6_NUM_CLASSES,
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
                    if not (0 <= cid < PKU6_NUM_CLASSES):
                        continue
                    x1, y1, x2, y2 = (float(v) for v in xyxy[j])
                    tile_dets.append(
                        {
                            "class_id": cid,
                            "class_name": PKU6_CLASS_CODES[cid],
                            "score": float(scores[j]),
                            "bbox_xyxy": [x1, y1, x2, y2],
                        }
                    )
                all_results.append(tile_dets)
        return all_results


def load_6cls_morph_detector(
    checkpoint_path: str | Path,
    *,
    device: str | None = None,
    eval_resolution: int | None = None,
    model_name: str | None = None,
) -> tuple[RFDETR6ClsMorphDetector, dict[str, Any]]:
    """完全離線載入完整 6 類微調權重（自動識別 Raw LoRA / Merged，`strict=True`）。"""
    if torch is None:
        raise RuntimeError("需要安裝 PyTorch 與 rfdetr==1.8.3 才能載入模型。")
    from rfdetr import RFDETRLarge

    wp = Path(checkpoint_path)
    if not wp.is_file():
        raise FileNotFoundError(f"[FAIL-FAST] 找不到 6 類微調權重：{wp}")

    ckpt = torch.load(str(wp), map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    cls_names = list(ckpt.get("class_names", PKU6_CLASS_CODES)) if isinstance(ckpt, dict) else list(PKU6_CLASS_CODES)
    if cls_names != PKU6_CLASS_CODES:
        raise RuntimeError(f"[FAIL-FAST] 權重類別表不符！預期 {PKU6_CLASS_CODES}，實得 {cls_names}")

    train_res = int(ckpt.get("train_resolution", ckpt.get("resolution", 640))) if isinstance(ckpt, dict) else 640
    eff_eval_res = int(
        eval_resolution if eval_resolution is not None else (ckpt.get("eval_resolution", 704) if isinstance(ckpt, dict) else 704)
    )
    is_lora = bool((ckpt.get("is_lora") if isinstance(ckpt, dict) else False) or is_lora_state_dict(sd))
    morph_cfg = (ckpt.get("morph_config") if isinstance(ckpt, dict) else None) or {
        "hidden_channels": MORPH_HIDDEN_CHANNELS,
        "orig_ref_size": 226,
        "orig_morph_radius": 1,
    }

    detr = RFDETRLarge(
        pretrain_weights=None,
        num_classes=PKU6_NUM_CLASSES,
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
    detr.model.class_names = list(PKU6_CLASS_CODES)
    detr.model.resolution = eff_eval_res

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    detr.model.device = torch.device(dev)
    detr.model.model.to(dev).eval()

    det_name = model_name or (str(ckpt.get("experiment_name")) if isinstance(ckpt, dict) and ckpt.get("experiment_name") else wp.stem)
    detector = RFDETR6ClsMorphDetector(
        detr,
        name=det_name,
        eval_res=eff_eval_res,
        weights_path=wp,
        morph_config=morph_cfg,
    )
    return detector, ckpt if isinstance(ckpt, dict) else {}
