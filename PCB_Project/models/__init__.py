"""PCB 瑕疵偵測模型家族獨立目錄套件（`models/`）。

【架構設計原則】
- 每個具體模型各自獨立建置於 `models/<模型名稱>/`（例如 `models/rfdetr_9cls_zeroshot/`、`models/rfdetr_6cls_finetune/`），
  各自維護自己的 `constants.py`（專屬常數與類別表）、`model.py`（架構與離線載入）與選用 `train.py`（專屬訓練與權重匯出），**完全零消融開關**。
- 所有模型只須實作 `models/base.py` 規定的極簡共同介面 `BaseTileDetector`，即可無縫接入
  `core/evaluator.py` 執行原圖層級評測，以及未來打包至 `pcb_bundle/`。
"""

from models.base import BaseTileDetector, TileDetection, validate_tile_predictions

__all__ = ["BaseTileDetector", "TileDetection", "validate_tile_predictions"]
