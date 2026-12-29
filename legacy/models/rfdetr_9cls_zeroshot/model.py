"""實驗 1（Zero-shot 純推論驗證）專用：既有 9 類對照組與實驗組模型離線載入器。

======================================================================
【檔案職責】
本模組專供 `notebooks/PCB_外部5類_純推論驗證.ipynb` 使用（**嚴格純推論，不含任何訓練程式**）：
1. 忠實還原既有兩套在 DsPCBSD+ 9 類訓練好的模型，並封裝成符合 `models.base.BaseTileDetector`
   介面的統一推論器 `RFDETR9ClsZeroShotDetector`：
   - **既有 9 類對照組（`load_9cls_baseline_detector`）**：
     載入 BoardEye 官方 `checkpoint_best_ema.pth`（純 3ch RGB RF-DETR-Large，無形態學層，
     `train_res=640` 嚴格載入，推論支援 `704×704` 或 `640×640`）。
   - **既有 9 類實驗組（`load_9cls_morph_exp_detector`）**：
     載入既有的 `pcb_morph_lora_best_merged.pth`（或 `*_raw.pth`），忠實掛載原版
     `MorphFeatureFusionAdapter`（自動讀取 checkpoint 內的 `morph_config`，預設 `orig_ref_size=226,
     orig_morph_radius=1, hidden_channels=16`，與 DsPCBSD+ 訓練時 100% 數值對齊）。
2. **外部 5 類預測過濾與統計口徑**：
   - DsPCBSD+ 9 類順序為 `["SH", "SP", "SC", "OP", "MB", "HB", "CS", "CFO", "BMFO"]`，
     前 5 類 (`0..4`) 與外部 5 類 `PKU5_CLASS_CODES` 精準 1:1 對應。
   - `predict_tiles()` 僅保留 `class_id ∈ {0, 1, 2, 3, 4}` 回傳給 `core/evaluator.py` 計算
     5 類指標；同時將被過濾掉的 4 類範圍外預測（`HB/CS/CFO/BMFO`）累計於
     `get_extra_eval_stats()` 寫入 `eval_results.json` 備查。

【相依關係】
- 上游依賴：`models/rfdetr_9cls_zeroshot/constants.py`、`models/base.py`、`torch`、`rfdetr==1.8.3`。
- 下游被誰呼叫：`notebooks/PCB_外部5類_純推論驗證.ipynb`。
======================================================================
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from models.rfdetr_9cls_zeroshot.constants import DSPCBSD_9_CLASS_CODES, PKU5_CLASS_CODES
from models.base import BaseTileDetector, TileDetection

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - 僅在未安裝 torch 之本機靜態檢查環境觸發
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


if nn is not None:

    class _Legacy9ClsMorphAdapter(nn.Module):
        """忠實還原既有 DsPCBSD+ 9 類實驗組之灰階膨脹／侵蝕融合層（禁止改動數值邏輯）。"""

        IMAGENET_MEAN = (0.485, 0.456, 0.406)
        IMAGENET_STD = (0.229, 0.224, 0.225)

        def __init__(self, hidden_channels: int = 16, orig_ref_size: int = 226, orig_morph_radius: int = 1) -> None:
            super().__init__()
            self.hidden_channels = int(hidden_channels)
            self.orig_ref_size = int(orig_ref_size)
            self.orig_morph_radius = int(orig_morph_radius)
            self.register_buffer("img_mean", torch.tensor(self.IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("img_std", torch.tensor(self.IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("luma_weight", torch.tensor((0.299, 0.587, 0.114)).view(1, 3, 1, 1), persistent=False)
            ng = 4 if self.hidden_channels % 4 == 0 else 1
            self.fuse = nn.Sequential(
                nn.Conv2d(5, self.hidden_channels, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(ng, self.hidden_channels),
                nn.SiLU(inplace=True),
                nn.Conv2d(self.hidden_channels, 3, kernel_size=1, padding=0, bias=True),
            )

        def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
            dt, dev = x_norm.dtype, x_norm.device
            rgb01 = (x_norm * self.img_std.to(dev, dt) + self.img_mean.to(dev, dt)).clamp(0.0, 1.0)
            gray = (rgb01 * self.luma_weight.to(dev, dt)).sum(dim=1, keepdim=True)
            _, _, h, w = gray.shape
            r = max(1, int(round(min(h, w) * self.orig_morph_radius / float(self.orig_ref_size))))
            k = 2 * r + 1
            dil = F.max_pool2d(F.pad(gray, (r, r, r, r), mode="replicate"), kernel_size=k, stride=1)
            ero = -F.max_pool2d(F.pad(-gray, (r, r, r, r), mode="replicate"), kernel_size=k, stride=1)
            feat = torch.cat([x_norm, (dil - 0.5) / 0.25, (ero - 0.5) / 0.25], dim=1)
            return x_norm + self.fuse(feat)


def _legacy_morph_pre_hook(module: Any, inputs: tuple[Any, ...]) -> tuple[Any, ...] | None:
    adapter = getattr(module, "morph_adapter", None)
    if adapter is None or not inputs:
        return None
    inp = inputs[0]
    if hasattr(inp, "tensors") and hasattr(inp, "mask"):
        return (type(inp)(adapter(inp.tensors), inp.mask),) + inputs[1:]
    if torch is not None and isinstance(inp, torch.Tensor):
        return (adapter(inp),) + inputs[1:]
    return None


class RFDETR9ClsZeroShotDetector(BaseTileDetector):
    """將既有 DsPCBSD+ 9 類 RF-DETR-Large 模型包裝為外部 5 類 Zero-shot 切片偵測器。"""

    def __init__(
        self,
        detr_model: Any,
        *,
        name: str,
        eval_res: int,
        weights_path: Path,
        has_morph_adapter: bool,
        morph_config: dict[str, Any] | None = None,
    ) -> None:
        self._detr = detr_model
        self._name = name
        self._eval_res = int(eval_res)
        self._weights_path = Path(weights_path)
        self._has_morph = bool(has_morph_adapter)
        self._morph_config = morph_config
        self._out_of_scope_counts: Counter[str] = Counter()

    @property
    def model_name(self) -> str:
        return self._name

    @property
    def class_names(self) -> list[str]:
        return list(PKU5_CLASS_CODES)

    @property
    def eval_resolution(self) -> int:
        return self._eval_res

    def reset_stats(self) -> None:
        self._out_of_scope_counts.clear()

    def get_extra_eval_stats(self) -> dict[str, Any]:
        return {
            "out_of_scope_4cls_filtered_counts": dict(self._out_of_scope_counts),
            "out_of_scope_4cls_total_filtered": int(sum(self._out_of_scope_counts.values())),
        }

    def get_model_info(self) -> dict[str, Any]:
        return {
            "model_name": self._name,
            "source_architecture": "RFDETRLarge (DsPCBSD+ 9-class Zero-Shot -> 5-class filtered)",
            "weights_file": self._weights_path.name,
            "has_morph_adapter": self._has_morph,
            "morph_config": self._morph_config,
            "class_names": list(PKU5_CLASS_CODES),
            "num_classes": len(PKU5_CLASS_CODES),
            "eval_resolution": self._eval_res,
        }

    def predict_tiles(
        self,
        tile_images: Sequence[Any],
        conf: float = 0.001,
        batch_size: int = 8,
    ) -> list[list[TileDetection]]:
        """批次推論切片，僅保留前 5 類 (`0..4`) 預測框，其餘 4 類計入範圍外過濾統計。"""
        all_results: list[list[TileDetection]] = []
        n_tiles = len(tile_images)
        bs = max(1, int(batch_size))

        for start in range(0, n_tiles, bs):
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
                    sc = float(scores[j])
                    if 0 <= cid < len(PKU5_CLASS_CODES):
                        x1, y1, x2, y2 = (float(v) for v in xyxy[j])
                        tile_dets.append(
                            {
                                "class_id": cid,
                                "class_name": PKU5_CLASS_CODES[cid],
                                "score": sc,
                                "bbox_xyxy": [x1, y1, x2, y2],
                            }
                        )
                    elif len(PKU5_CLASS_CODES) <= cid < len(DSPCBSD_9_CLASS_CODES):
                        self._out_of_scope_counts[DSPCBSD_9_CLASS_CODES[cid]] += 1
                all_results.append(tile_dets)

        return all_results


def _build_and_load_9cls_rfdetr(
    weights_path: str | Path,
    *,
    expect_morph: bool,
    device: str | None = None,
    eval_resolution: int = 704,
) -> tuple[Any, dict[str, Any] | None]:
    """內部離線嚴格載入 9 類 RF-DETR-Large 權重（pretrain_weights=None, strict=True）。"""
    if torch is None:
        raise RuntimeError("需要安裝 PyTorch 與 rfdetr==1.8.3 才能載入模型。")
    from rfdetr import RFDETRLarge

    wp = Path(weights_path)
    if not wp.is_file():
        raise FileNotFoundError(f"[FAIL-FAST] 找不到 9 類權重檔：{wp}")

    ckpt = torch.load(str(wp), map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    train_res = int(ckpt.get("train_resolution", ckpt.get("resolution", 640))) if isinstance(ckpt, dict) else 640
    is_lora = bool(
        (ckpt.get("is_lora") if isinstance(ckpt, dict) else False)
        or any("base_model.model" in k or "lora_A" in k for k in sd.keys())
    )
    has_morph_keys = any("morph_adapter" in k for k in sd.keys())

    if expect_morph and not has_morph_keys:
        raise RuntimeError(
            f"[FAIL-FAST] 預期載入含膨脹／侵蝕融合層之 9 類實驗組權重，但 {wp.name} 內找不到 morph_adapter key！"
        )
    if (not expect_morph) and has_morph_keys:
        raise RuntimeError(
            f"[FAIL-FAST] 預期載入純 3ch 9 類對照組權重，但 {wp.name} 內含 morph_adapter key！"
        )

    detr = RFDETRLarge(
        pretrain_weights=None,
        num_classes=len(DSPCBSD_9_CLASS_CODES),
        resolution=train_res,
        backbone_lora=is_lora,
    )

    morph_cfg = None
    if expect_morph:
        morph_cfg = (ckpt.get("morph_config") if isinstance(ckpt, dict) else None) or {
            "hidden_channels": 16,
            "orig_ref_size": 226,
            "orig_morph_radius": 1,
        }
        bb = detr.model.model.backbone[0]
        old_h = getattr(bb, "_morph_hook_handle", None)
        if old_h is not None:
            old_h.remove()
        bb.morph_adapter = _Legacy9ClsMorphAdapter(**morph_cfg)
        bb._morph_hook_handle = bb.register_forward_pre_hook(_legacy_morph_pre_hook)

    detr.model.model.load_state_dict(sd, strict=True)
    detr.model.class_names = list(DSPCBSD_9_CLASS_CODES)
    detr.model.resolution = int(eval_resolution)

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    detr.model.device = torch.device(dev)
    detr.model.model.to(dev).eval()
    return detr, morph_cfg


def load_9cls_baseline_detector(
    weights_path: str | Path,
    *,
    device: str | None = None,
    eval_resolution: int = 704,
) -> RFDETR9ClsZeroShotDetector:
    """載入既有 DsPCBSD+ 9 類對照組權重（純 RGB BoardEye `checkpoint_best_ema.pth`）。"""
    detr, _ = _build_and_load_9cls_rfdetr(
        weights_path, expect_morph=False, device=device, eval_resolution=eval_resolution
    )
    return RFDETR9ClsZeroShotDetector(
        detr,
        name="ds9cls_baseline_rgb",
        eval_res=eval_resolution,
        weights_path=Path(weights_path),
        has_morph_adapter=False,
    )


def load_9cls_morph_exp_detector(
    weights_path: str | Path,
    *,
    device: str | None = None,
    eval_resolution: int = 704,
) -> RFDETR9ClsZeroShotDetector:
    """載入既有 DsPCBSD+ 9 類實驗組權重（膨脹／侵蝕 5ch + LoRA `pcb_morph_lora_best_merged.pth`）。"""
    detr, morph_cfg = _build_and_load_9cls_rfdetr(
        weights_path, expect_morph=True, device=device, eval_resolution=eval_resolution
    )
    return RFDETR9ClsZeroShotDetector(
        detr,
        name="ds9cls_exp_morph_lora",
        eval_res=eval_resolution,
        weights_path=Path(weights_path),
        has_morph_adapter=True,
        morph_config=morph_cfg,
    )
