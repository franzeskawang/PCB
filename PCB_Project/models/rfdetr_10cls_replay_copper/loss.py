"""統一 10 類部分標註遮罩損失（`models/rfdetr_10cls_replay_copper/loss.py`）。

======================================================================
【檔案職責】
針對 PKU（僅標 6 類 `{0,1,2,3,4,9}`）與 DsPCBSD+（僅標 9 類 `{0..8}`）混合訓練的
「部分標註（Partially Labeled）」場景，覆寫 `rfdetr==1.8.3` 之 `SetCriterion.loss_labels()`：

1. **完整覆蓋 `rfdetr==1.8.3` 全部 4 條分類損失分支**（包含 `RFDETRLarge` 預設啟用之
   `ia_bce_loss=True`，以及 `use_position_supervised_loss`、`use_varifocal_loss` 與
   基礎 `sigmoid_focal_loss`）。
2. **精準遮罩規則**：
   - `domain == "pku"`：將未標註類別 `{5:HB, 6:CS, 7:CFO, 8:BMFO}` 的背景負樣本位置損失權重設為 `0.0`。
   - `domain == "dspcbsd"`：將未標註類別 `{9:MH}` 的背景負樣本位置損失權重設為 `0.0`。
   - 強制保護所有匹配正樣本位置（`eff_mask[pos_ind] = 1.0`），並 100% 維持 `loss_boxes`
     （L1 + GIoU）、`loss_cardinality` 與匈牙利匹配原版數學不變。
   - 透過覆寫 `SetCriterion.loss_labels`，父類 `SetCriterion.forward` 自動同步套用至
     最後一層 Decoder、全部 `aux_outputs` 與 two-stage `enc_outputs`。
3. **多進程 DDP 與 EMA 安全設計**：
   - 本類別位於模組頂層且以純 Python `dict[int, str]` 儲存 `image_id -> domain`（絕不註冊
     `persistent=True` 整數 Buffer），100% 相容 `RFDETREMACallback` 的 `AveragedModel(use_buffers=True)`
     以及多進程 DDP 序列化。
======================================================================
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from models.rfdetr_10cls_replay_copper.constants import (
    DOMAIN_DSPCBSD,
    DOMAIN_PKU,
    PARTIAL_LABEL_UNLABELED_IDS,
    VALID_DOMAINS,
)

try:
    import torch
    import torch.nn.functional as F
    from rfdetr.models.criterion import SetCriterion
    from rfdetr.models.math import accuracy
    from rfdetr.utilities import box_ops
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    SetCriterion = object  # type: ignore[assignment,misc]
    accuracy = None  # type: ignore[assignment]
    box_ops = None  # type: ignore[assignment]


def build_image_domain_map(coco_json_paths: Sequence[str | Path]) -> dict[int, str]:
    """從混合資料集之 COCO JSON 讀取全域 `image_id -> domain` 對照表（Fail-Fast 檢查缺漏與 ID 衝突）。"""
    domain_map: dict[int, str] = {}
    for raw_path in coco_json_paths:
        p = Path(raw_path)
        if not p.is_file():
            raise FileNotFoundError(f"[FAIL-FAST] 找不到混合 COCO 標註檔，無法建立 domain 對照表：{p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        for im in data.get("images", []):
            img_id = int(im["id"])
            domain = im.get("domain")
            if domain not in VALID_DOMAINS:
                raise RuntimeError(
                    f"[FAIL-FAST] {p} 中 image_id={img_id}（{im.get('file_name')}）缺少合法 domain 欄位！"
                    f"預期 ∈ {VALID_DOMAINS}，實得 {domain!r}"
                )
            if img_id in domain_map and domain_map[img_id] != domain:
                raise RuntimeError(
                    f"[FAIL-FAST] 跨 split 偵測到 image_id={img_id} 衝突（{domain_map[img_id]} vs {domain}）！"
                )
            domain_map[img_id] = str(domain)
    if not domain_map:
        raise RuntimeError("[FAIL-FAST] image_domain_map 為空，無法啟用 PartialLabelSetCriterion！")
    return domain_map


class PartialLabelSetCriterion(SetCriterion):  # type: ignore[misc]
    """依每張圖來源域 `domain` 對未標註類別背景查詢套用零權重遮罩的 RF-DETR 損失模組。"""

    def __init__(
        self,
        num_classes: int,
        matcher: Any,
        weight_dict: dict[str, float],
        focal_alpha: float,
        losses: list[str],
        *,
        image_id_to_domain: Mapping[int, str],
        domain_unlabeled_ids: Mapping[str, Sequence[int]] = PARTIAL_LABEL_UNLABELED_IDS,
        group_detr: int = 1,
        sum_group_losses: bool = False,
        use_varifocal_loss: bool = False,
        use_position_supervised_loss: bool = False,
        ia_bce_loss: bool = False,
        mask_point_sample_ratio: int = 16,
        num_keypoints_per_class: list[int] | None = None,
    ) -> None:
        super().__init__(
            num_classes=num_classes,
            matcher=matcher,
            weight_dict=weight_dict,
            focal_alpha=focal_alpha,
            losses=losses,
            group_detr=group_detr,
            sum_group_losses=sum_group_losses,
            use_varifocal_loss=use_varifocal_loss,
            use_position_supervised_loss=use_position_supervised_loss,
            ia_bce_loss=ia_bce_loss,
            mask_point_sample_ratio=mask_point_sample_ratio,
            num_keypoints_per_class=num_keypoints_per_class,
        )
        # 以純 Python dict 保存，絕不註冊 persistent=True buffer（免疫 EMA AveragedModel 平均，且可直接 pickle）
        self._image_id_to_domain: dict[int, str] = {int(k): str(v) for k, v in image_id_to_domain.items()}
        self._domain_unlabeled_ids: dict[str, tuple[int, ...]] = {
            str(k): tuple(int(c) for c in v) for k, v in domain_unlabeled_ids.items()
        }

    def _build_class_loss_mask(
        self,
        src_logits: Any,
        targets: list[dict[str, Any]],
        pos_ind: list[Any],
    ) -> Any:
        """建立形狀 `[B, Q, C]` 之分類損失遮罩：未標註類別背景位置為 0.0，其餘與所有正樣本位置為 1.0。"""
        bsz, _, num_logits_cls = src_logits.shape
        if len(targets) != bsz:
            raise RuntimeError(
                f"[FAIL-FAST] targets 長度（{len(targets)}）與 pred_logits batch 大小（{bsz}）不符！"
            )

        neg_mask = torch.ones(
            (bsz, 1, num_logits_cls),
            dtype=src_logits.dtype,
            device=src_logits.device,
        )
        for b_idx, tgt in enumerate(targets):
            if "domain" in tgt and isinstance(tgt["domain"], str):
                domain = tgt["domain"]
            else:
                img_id_val = tgt.get("image_id")
                if img_id_val is None:
                    raise KeyError("[FAIL-FAST] target 缺少 image_id，無法套用 Partial-Label 遮罩！")
                img_id = int(img_id_val.item()) if torch.is_tensor(img_id_val) else int(img_id_val)
                if img_id not in self._image_id_to_domain:
                    raise KeyError(
                        f"[FAIL-FAST] PartialLabelSetCriterion 查無 image_id={img_id} 之來源域 domain！"
                    )
                domain = self._image_id_to_domain[img_id]

            if domain not in VALID_DOMAINS:
                raise RuntimeError(f"[FAIL-FAST] 非法來源域 domain={domain!r}（預期 ∈ {VALID_DOMAINS}）！")

            for cid in self._domain_unlabeled_ids.get(domain, ()):
                if 0 <= cid < num_logits_cls:
                    neg_mask[b_idx, 0, cid] = 0.0

        eff_mask = neg_mask.expand_as(src_logits).clone()
        # 雙重保險：強制所有成功配對到 GT 的正樣本位置權重必為 1.0
        if pos_ind[0].numel() > 0:
            eff_mask[tuple(pos_ind)] = 1.0
        return eff_mask

    def loss_labels(
        self,
        outputs: dict[str, Any],
        targets: list[dict[str, Any]],
        indices: list[tuple[Any, Any]],
        num_boxes: Any,
        log: bool = True,
    ) -> dict[str, Any]:
        """具來源域部分標註遮罩之分類損失（涵蓋 ia_bce / position_supervised / varifocal / sigmoid_focal）。"""
        assert "pred_logits" in outputs
        src_logits = outputs["pred_logits"]

        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        pos_ind = [idx[0], idx[1], target_classes_o]
        eff_mask = self._build_class_loss_mask(src_logits, targets, pos_ind)

        if self.ia_bce_loss:
            alpha = self.focal_alpha
            gamma = 2
            src_boxes = outputs["pred_boxes"][idx]
            target_boxes = torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0)

            iou_targets = torch.diag(
                box_ops.box_iou(
                    box_ops.box_cxcywh_to_xyxy(src_boxes.detach()),
                    box_ops.box_cxcywh_to_xyxy(target_boxes),
                )[0]
            )
            pos_ious = iou_targets.clone().detach()
            prob = src_logits.sigmoid()
            pos_weights = torch.zeros_like(src_logits)
            neg_weights = prob**gamma

            t = prob[tuple(pos_ind)].pow(alpha) * pos_ious.pow(1 - alpha)
            t = torch.clamp(t, 0.01).detach()

            pos_weights[tuple(pos_ind)] = t.to(pos_weights.dtype)
            neg_weights[tuple(pos_ind)] = 1 - t.to(neg_weights.dtype)

            loss_elem = neg_weights * src_logits - F.logsigmoid(src_logits) * (pos_weights + neg_weights)
            loss_ce = (loss_elem * eff_mask).sum() / num_boxes

        elif self.use_position_supervised_loss:
            src_boxes = outputs["pred_boxes"][idx]
            target_boxes = torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0)

            iou_targets = torch.diag(
                box_ops.box_iou(
                    box_ops.box_cxcywh_to_xyxy(src_boxes.detach()),
                    box_ops.box_cxcywh_to_xyxy(target_boxes),
                )[0]
            )
            pos_ious = iou_targets.clone().detach()
            cls_iou_func_targets = torch.zeros(
                (src_logits.shape[0], src_logits.shape[1], self.num_classes),
                dtype=src_logits.dtype,
                device=src_logits.device,
            )
            cls_iou_func_targets[tuple(pos_ind)] = pos_ious.to(cls_iou_func_targets.dtype)
            norm_targets = cls_iou_func_targets / (
                cls_iou_func_targets.view(cls_iou_func_targets.shape[0], -1, 1).amax(1, True) + 1e-8
            )
            prob = src_logits.sigmoid()
            ce_loss = F.binary_cross_entropy_with_logits(src_logits, norm_targets, reduction="none")
            loss_elem = ce_loss * (torch.abs(norm_targets - prob) ** 2)
            if self.focal_alpha >= 0:
                alpha_t = self.focal_alpha * (norm_targets > 0.0).float() + (1 - self.focal_alpha) * (
                    norm_targets <= 0.0
                ).float()
                loss_elem = alpha_t * loss_elem
            loss_ce = ((loss_elem * eff_mask).mean(1).sum() / num_boxes) * src_logits.shape[1]

        elif self.use_varifocal_loss:
            src_boxes = outputs["pred_boxes"][idx]
            target_boxes = torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0)

            iou_targets = torch.diag(
                box_ops.box_iou(
                    box_ops.box_cxcywh_to_xyxy(src_boxes.detach()),
                    box_ops.box_cxcywh_to_xyxy(target_boxes),
                )[0]
            )
            pos_ious = iou_targets.clone().detach()
            cls_iou_targets = torch.zeros(
                (src_logits.shape[0], src_logits.shape[1], self.num_classes),
                dtype=src_logits.dtype,
                device=src_logits.device,
            )
            cls_iou_targets[tuple(pos_ind)] = pos_ious.to(cls_iou_targets.dtype)
            prob = src_logits.sigmoid()
            focal_weight = (
                cls_iou_targets * (cls_iou_targets > 0.0).float()
                + (1 - self.focal_alpha) * (prob - cls_iou_targets).abs().pow(2) * (cls_iou_targets <= 0.0).float()
            )
            ce_loss = F.binary_cross_entropy_with_logits(src_logits, cls_iou_targets, reduction="none")
            loss_elem = ce_loss * focal_weight
            loss_ce = ((loss_elem * eff_mask).mean(1).sum() / num_boxes) * src_logits.shape[1]

        else:
            target_classes = torch.full(
                src_logits.shape[:2],
                self.num_classes,
                dtype=torch.int64,
                device=src_logits.device,
            )
            target_classes[idx] = target_classes_o

            target_classes_onehot = torch.zeros(
                [src_logits.shape[0], src_logits.shape[1], src_logits.shape[2] + 1],
                dtype=src_logits.dtype,
                layout=src_logits.layout,
                device=src_logits.device,
            )
            target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)
            target_classes_onehot = target_classes_onehot[:, :, :-1]

            prob = src_logits.sigmoid()
            ce_loss = F.binary_cross_entropy_with_logits(src_logits, target_classes_onehot, reduction="none")
            p_t = prob * target_classes_onehot + (1 - prob) * (1 - target_classes_onehot)
            loss_elem = ce_loss * ((1 - p_t) ** 2)
            if self.focal_alpha >= 0:
                alpha_t = self.focal_alpha * target_classes_onehot + (1 - self.focal_alpha) * (
                    1 - target_classes_onehot
                )
                loss_elem = alpha_t * loss_elem
            loss_ce = ((loss_elem * eff_mask).mean(1).sum() / num_boxes) * src_logits.shape[1]

        losses = {"loss_ce": loss_ce}
        if log:
            losses["class_error"] = 100 - accuracy(src_logits[idx], target_classes_o)[0]
        return losses


def install_partial_label_criterion(
    module: Any,
    *,
    train_coco_json: str | Path,
    valid_coco_json: str | Path | None = None,
    domain_unlabeled_ids: Mapping[str, Sequence[int]] = PARTIAL_LABEL_UNLABELED_IDS,
) -> PartialLabelSetCriterion:
    """將 `RFDETRModelModule.criterion` 無縫替換為 `PartialLabelSetCriterion`（保留原版全部參數）。"""
    json_paths = [Path(train_coco_json)]
    if valid_coco_json is not None and Path(valid_coco_json).is_file():
        json_paths.append(Path(valid_coco_json))
    image_id_to_domain = build_image_domain_map(json_paths)

    old = module.criterion
    new_criterion = PartialLabelSetCriterion(
        num_classes=old.num_classes,
        matcher=old.matcher,
        weight_dict=dict(old.weight_dict),
        focal_alpha=old.focal_alpha,
        losses=list(old.losses),
        image_id_to_domain=image_id_to_domain,
        domain_unlabeled_ids=domain_unlabeled_ids,
        group_detr=old.group_detr,
        sum_group_losses=old.sum_group_losses,
        use_varifocal_loss=old.use_varifocal_loss,
        use_position_supervised_loss=old.use_position_supervised_loss,
        ia_bce_loss=old.ia_bce_loss,
        mask_point_sample_ratio=old.mask_point_sample_ratio,
        num_keypoints_per_class=list(old.num_keypoints_per_class),
    )
    module.criterion = new_criterion
    return new_criterion


def run_partial_label_loss_self_test() -> None:
    """合成張量精確梯度歸零自檢（同時驗證 ia_bce_loss=True 與 False、EMA buffer 安全性與 Fail-Fast）。"""
    if torch is None:
        raise RuntimeError("需要安裝 PyTorch 與 rfdetr==1.8.3 才能執行 Partial-Label 損失自檢。")

    class _DummyMatcher:
        def __call__(self, outputs, targets, group_detr=1):
            _ = outputs, group_detr
            return [
                (torch.arange(len(t["labels"]), dtype=torch.int64), torch.arange(len(t["labels"]), dtype=torch.int64))
                for t in targets
            ]

    domain_map = {101: DOMAIN_PKU, 202: DOMAIN_DSPCBSD}
    num_logits_cls = 11  # 10 classes + 1 bg slot

    for use_ia_bce in (True, False):
        torch.manual_seed(42)
        crit = PartialLabelSetCriterion(
            num_classes=num_logits_cls,
            matcher=_DummyMatcher(),
            weight_dict={"loss_ce": 1.0, "loss_bbox": 5.0, "loss_giou": 2.0},
            focal_alpha=0.25,
            losses=["labels", "boxes"],
            image_id_to_domain=domain_map,
            ia_bce_loss=use_ia_bce,
        )
        # 斷言沒有 persistent buffer（免疫 EMA AveragedModel）
        assert list(crit.named_buffers()) == [], "PartialLabelSetCriterion 不得註冊任何 buffer！"

        # Batch: image 0 = PKU (GT: 0:SH, 9:MH), image 1 = DsPCBSD+ (GT: 5:HB, 8:BMFO)
        pred_logits = torch.randn(2, 12, num_logits_cls, requires_grad=True)
        pred_boxes = torch.rand(2, 12, 4).clamp(0.1, 0.9)
        outputs = {"pred_logits": pred_logits, "pred_boxes": pred_boxes}
        targets = [
            {
                "image_id": torch.tensor([101]),
                "labels": torch.tensor([0, 9], dtype=torch.int64),
                "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.3, 0.3, 0.1, 0.1]], dtype=torch.float32),
            },
            {
                "image_id": torch.tensor([202]),
                "labels": torch.tensor([5, 8], dtype=torch.int64),
                "boxes": torch.tensor([[0.4, 0.4, 0.2, 0.2], [0.7, 0.7, 0.15, 0.15]], dtype=torch.float32),
            },
        ]

        losses = crit(outputs, targets)
        losses["loss_ce"].backward()
        grad = pred_logits.grad
        assert grad is not None

        # 1. PKU 圖：未標註類別 {5,6,7,8} 梯度必須精準歸零，有標註類別 {0,1,2,3,4,9} 非零
        pku_unlabeled_grad = grad[0, :, [5, 6, 7, 8]].abs().max().item()
        pku_labeled_grad = grad[0, :, [0, 1, 2, 3, 4, 9]].abs().min().item()
        assert pku_unlabeled_grad == 0.0, f"PKU 未標註類梯度未歸零：{pku_unlabeled_grad}"
        assert pku_labeled_grad > 0.0, "PKU 有標註類梯度不應為零！"

        # 2. DsPCBSD+ 圖：未標註類別 {9} 梯度必須精準歸零，有標註類別 {0..8} 非零
        ds_unlabeled_grad = grad[1, :, [9]].abs().max().item()
        ds_labeled_grad = grad[1, :, list(range(9))].abs().min().item()
        assert ds_unlabeled_grad == 0.0, f"DsPCBSD+ 未標註類 MH 梯度未歸零：{ds_unlabeled_grad}"
        assert ds_labeled_grad > 0.0, "DsPCBSD+ 有標註類梯度不應為零！"

        # 3. 驗證正樣本梯度與原版 SetCriterion 誤差 < 1e-6
        ref_crit = SetCriterion(
            num_classes=num_logits_cls,
            matcher=_DummyMatcher(),
            weight_dict={"loss_ce": 1.0, "loss_bbox": 5.0, "loss_giou": 2.0},
            focal_alpha=0.25,
            losses=["labels", "boxes"],
            ia_bce_loss=use_ia_bce,
        )
        ref_logits = pred_logits.detach().clone().requires_grad_(True)
        ref_losses = ref_crit({"pred_logits": ref_logits, "pred_boxes": pred_boxes}, targets)
        ref_losses["loss_ce"].backward()
        pos_diff = max(
            (grad[0, 0, 0] - ref_logits.grad[0, 0, 0]).abs().item(),
            (grad[0, 1, 9] - ref_logits.grad[0, 1, 9]).abs().item(),
            (grad[1, 0, 5] - ref_logits.grad[1, 0, 5]).abs().item(),
            (grad[1, 1, 8] - ref_logits.grad[1, 1, 8]).abs().item(),
        )
        assert pos_diff < 1e-6, f"正樣本梯度與原版 SetCriterion 出現偏差：{pos_diff}"

        # 4. 驗證未知 image_id 會 Fail-Fast
        bad_targets = [
            {"image_id": torch.tensor([999999]), "labels": torch.tensor([0]), "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]])},
            targets[1],
        ]
        try:
            crit({"pred_logits": pred_logits.detach(), "pred_boxes": pred_boxes}, bad_targets)
            raise AssertionError("未知 image_id 應觸發 KeyError Fail-Fast！")
        except KeyError:
            pass

    print("[OK] models/rfdetr_10cls_replay_copper/loss.py Partial-Label 精確梯度歸零自檢通過（ia_bce=True & False）！")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    run_partial_label_loss_self_test()
