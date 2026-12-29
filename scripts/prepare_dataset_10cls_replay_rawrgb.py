"""統一 10 類純 RGB 回放資料集準備與打包腳本（實驗 5，免 GPU／禁訓練）。

與實驗 4 共用 `prepare_dataset_10cls_replay_copper.py` 的切分、抽樣、切片與自檢流程，
唯一差異為 PKU 切片維持原始 RGB（不做 Otsu 銅色化）。

用法：
    python scripts/prepare_dataset_10cls_replay_rawrgb.py --pack-zip PCB_Project/data/pcb_10cls_replay_rawrgb_dataset.zip
"""

from prepare_dataset_10cls_replay_copper import main

if __name__ == "__main__":
    main(raw_rgb=True)
