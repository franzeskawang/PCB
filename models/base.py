"""模型無關推論介面契約（`models/base.py`）。

======================================================================
【檔案職責】
本檔只規定極簡共同介面 `BaseTileDetector`，作為「模型無關核心管線（`core/`）」與
「各獨立模型實作（`models/<模型名>/model.py`）」之間唯一的橋樑：

- 不綁定 PyTorch / RF-DETR / YOLO / RT-DETR 或任何輸入通道數（3ch / 5ch / 7ch 皆由各模型內部自管）。
- 只要任何新模型繼承 `BaseTileDetector` 並實作 `predict_tiles()` 回傳標準切片局部框格式，
  就能直接呼叫 `core/evaluator.py` 跑完整原圖層級評測（切片推論 → 座標還原合併 →
  COCO mAP / 兩階段配對 F1 Sweep / 混淆矩陣），確保所有模型 100% 公平同口徑比較。

【標準切片局部框回傳格式（`TileDetection`）】
`predict_tiles(tile_images, conf=0.001, batch_size=8)` 必須回傳與 `tile_images` 等長的
`list[list[TileDetection]]`，其中每筆偵測框為 dict，至少包含以下 3 個鍵：
  - `"class_id"`  : `int`，0-based 類別索引（對應 `self.class_names`）
  - `"score"`     : `float`，未四捨五入的原始浮點信心度（須 `>= conf`）
  - `"bbox_xyxy"` : `[x1, y1, x2, y2]`，**切片局部像素座標**（float，相對於該切片左上角）

【相依關係】
- 上游依賴：僅 Python 標準庫（完全免 PyTorch）。
- 下游被誰呼叫：
  * `core/evaluator.py`（透過 `BaseTileDetector` 執行原圖層級評測）
  * 所有具體模型 `models/<模型名>/model.py`（繼承 `BaseTileDetector` 實作各自推論邏輯）
======================================================================
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, TypedDict


class TileDetection(TypedDict, total=False):
    """單一切片內單一偵測框的標準介面格式（局部像素座標）。"""

    class_id: int
    score: float
    bbox_xyxy: list[float]
    class_name: str


class BaseTileDetector(ABC):
    """所有獨立模型推論封裝皆須實作的極簡抽象基底類別。

    子類（`models/<模型名>/model.py`）各自管理：
    - 專屬網路架構與額外特徵計算（例如 3ch RGB、5ch 膨脹／侵蝕融合等）
    - 專屬權重離線載入（`strict=True`）與前處理正規化
    - 推論精度與裝置管理
    """

    @property
    @abstractmethod
    def model_name(self) -> str:
        """模型識別名稱（將寫入評測報表與 `eval_results.json`）。"""

    @property
    @abstractmethod
    def class_names(self) -> list[str]:
        """0-based 順序之類別代碼清單（由各模型於自身 `constants.py` 定義，如 5 類／6 類／10 類等）。"""

    @property
    @abstractmethod
    def eval_resolution(self) -> int:
        """單一切片送入模型推論時的輸入解析度（例如 640 或 704）。"""

    @abstractmethod
    def predict_tiles(
        self,
        tile_images: Sequence[Any],
        conf: float = 0.001,
        batch_size: int = 8,
    ) -> list[list[TileDetection]]:
        """對一批 RGB `PIL.Image` 切片執行批次推論，回傳各切片之局部像素座標偵測框。

        注意：
        - 必須明確套用 `conf` 過濾（包含 `conf=0.0` 或 `0.001` 時不可誤用 `conf or default`）。
        - 必須保留原始浮點精度（不可於此層四捨五入），以利精確計算 COCO mAP 與 F1 Sweep。
        - 回傳清單長度必須與 `len(tile_images)` 完全一致（無偵測框之切片回傳 `[]`）。
        """

    def get_model_info(self) -> dict[str, Any]:
        """回傳模型中繼資訊摘要（子類可覆寫補充權重路徑、額外特徵說明等）。"""
        return {
            "model_name": self.model_name,
            "class_names": list(self.class_names),
            "num_classes": len(self.class_names),
            "eval_resolution": int(self.eval_resolution),
        }


def validate_tile_predictions(
    per_tile_preds: Sequence[Sequence[dict[str, Any]]],
    expected_num_tiles: int,
    num_classes: int,
) -> None:
    """Fail-Fast 檢查模型 `predict_tiles()` 回傳格式是否符合介面契約。"""
    if len(per_tile_preds) != expected_num_tiles:
        raise RuntimeError(
            f"模型 predict_tiles() 回傳長度錯誤：預期 {expected_num_tiles} 塊切片，實得 {len(per_tile_preds)}。"
        )
    for ti, dets in enumerate(per_tile_preds):
        for di, det in enumerate(dets):
            if "class_id" not in det or "score" not in det or "bbox_xyxy" not in det:
                raise RuntimeError(
                    f"第 {ti} 塊切片第 {di} 筆預測缺少必備欄位（須含 class_id, score, bbox_xyxy）：{det}"
                )
            cid = int(det["class_id"])
            if not (0 <= cid < num_classes):
                raise RuntimeError(
                    f"第 {ti} 塊切片第 {di} 筆預測 class_id={cid} 超出合法範圍 [0, {num_classes - 1}]！"
                )
            box = det["bbox_xyxy"]
            if len(box) != 4:
                raise RuntimeError(
                    f"第 {ti} 塊切片第 {di} 筆預測 bbox_xyxy 長度必須為 4，實得：{box}"
                )
