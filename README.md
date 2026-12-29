# PCB 高清大圖瑕疵偵測系統（PKU-Market-PCB）

本專案採用 **「模型無關鎖定核心 `core/`」、「各模型獨立目錄 `models/<模型名>/`」與「環境白名單運維層 `runtime/`」三層物理分離**，且本機工作區（`PCB/`）與交付代跑包（`PCB_Project/`）維持**單一根目錄集中管理**（所有程式碼、資料、起始權重、實驗輸出皆集中管理，支援 **Google Colab / Kaggle Notebook / 本機 GPU** 三平台自動偵測執行、每 Epoch 原子備份 Best & Last 與斷線自動續訓）。

---

## 一、本機工作區結構（`PCB/`）

```text
PCB/
├── BUNDLE_SPEC.md                       # [唯讀] 實驗完成後打包交付推論包用之標準規格書（不放入代跑包）
├── AI_DEBUG_RULES.md                    # 給隊友 AI 看的協作除錯規範（環境白名單＋鎖定紅線＋結構化回報）
├── EXPERIMENT_10CLS_BLUEPRINT.md        # 統一 10 類回放微調實驗設計規格書（不放入代跑包）
├── CONSTRUCTION_BLUEPRINT_10CLS.md      # 統一 10 類回放微調逐檔施工藍圖（不放入代跑包）
├── EXPERIMENT_COMPARISON.md             # 7 份現行 Notebook 的實驗對照與完成狀態總表
├── README.md                            # 專案架構、三平台路徑與存檔說明
│
├── core/                                # [鎖定區] 完全模型／類別無關之共用基礎建設
│   ├── constants.py                     #   跨實驗不變常數（PKU 源頭規則、共用 6/2/2 母板編號、去重複瑕疵總字典、切片預設與鎖定版本）
│   ├── tiling.py                        #   統一高清大圖切片與跨區塊座標還原合併（離線＋線上共用）
│   ├── copperize.py                     #   純 NumPy 全圖 Otsu 銅色化前處理（僅改色調、不動幾何）
│   ├── copperize_padkeep.py             #   保留焊盤色的銅色化前處理（裸焊盤改塗銀白，僅支援綠漆板）
│   ├── plot_utils.py                    #   跨平台繁體中文字型設定（Colab / Kaggle / Windows / macOS）
│   ├── preflight.py                     #   完全模型／類別無關之通用 Fail-Fast 急煞驗證（GPU、套件、權重、輸出可寫與呼叫端宣告之資料規格）
│   └── evaluator.py                     #   原圖層級評測（COCO mAP / 兩階段 F1 Sweep / 混淆矩陣，與模型及類別表完全解耦）
│
├── models/                              # [各模型獨立目錄] 零消融開關、各自持有專屬 constants.py 與權重
│   ├── base.py                          #   極簡模型無關介面 BaseTileDetector
│   ├── rfdetr_6cls_finetune/            #   實驗 2 & 3：完整 6 類微調（含專屬 constants.py、膨脹／侵蝕 5ch + LoRA + 9→6 Warm-start；保留焊盤色版共用）
│   ├── rfdetr_10cls_replay_copper/      #   實驗 4：統一 10 類經驗回放微調（含專屬 constants.py、9→10 無損 Warm-start、Partial-Label 遮罩損失、雙考場＋Demo）
│   ├── rfdetr_10cls_replay_copper_padkeep/  # 實驗 4 保留焊盤色版：只改 PKU 前處理（data.py 合成資料），常數、損失、模型與驗證沿用 rfdetr_10cls_replay_copper
│   └── rfdetr_10cls_replay_rgb_coloraug/    # 實驗 5：統一 10 類純 RGB＋訓練期強色彩域隨機化（獨立模組，含專屬 constants.py）
│
├── runtime/                             # [環境白名單區] 平台運維工具（模型／類別無關，隊友 AI 可自由除錯調整，透過依賴注入接進 train.py）
│   ├── checkpoint_sync.py               #   三平台通用每 Epoch 原子備份（Best & Last & metrics.csv）與斷線自動續訓
│   └── ddp_runner.py                    #   自動偵測 1 張卡單卡直跑／2 張卡正規 torchrun 獨立行程原生 DDP（避開 Jupyter spawn 死鎖）
│
├── scripts/                             # [組長本機專用] 純檔案整理與資料準備（免 GPU、禁訓練）
│   ├── download_pku_pcb.py              #   下載並清洗 Kaggle PKU 693 張原圖與 XML
│   ├── download_dspcbsd.py              #   下載並清洗 Kaggle DsPCBSD+（8,208 train + 2,051 val）
│   ├── prepare_dataset.py               #   [歷史留存] 早期 6 類 8/2 母板 Group Split 資料準備
│   ├── prepare_dataset_6cls.py          #   完整 6 類 6/2/2 母板雙版本（原圖＋銅色化）資料準備與打包
│   ├── prepare_dataset_10cls_replay_copper.py  # 統一 10 類（PKU 銅色化切片＋DsPCBSD+ 1:1 均衡回放＋雙考場）資料準備與打包
│   └── prepare_dataset_10cls_replay_rawrgb.py  # 統一 10 類純 RGB 版（實驗 5；共用銅色化版流程，PKU 切片不銅色化）
│
├── notebooks/                           # 跨平台（Colab / Kaggle / 本機）實驗 `.ipynb` 同步副本（與 PCB_Project/ 內同名檔一致）
│   ├── PCB_6cls_copper.ipynb                  # 實驗 2：完整 6 類微調（消融組 A：Otsu 銅色化）
│   ├── PCB_6cls_rgb.ipynb                     # 實驗 3：完整 6 類微調（消融組 B：純原始 RGB）
│   ├── PCB_6cls_copper_padkeep.ipynb          # 完整 6 類微調（消融組 C：銅色化＋保留焊盤色）
│   ├── PCB_10cls_copper.ipynb                 # 實驗 4：統一 10 類回放微調（Otsu 銅色化）
│   ├── PCB_10cls_copper_padkeep.ipynb         # 實驗 4 保留焊盤色版
│   ├── PCB_10cls_rgb_coloraug.ipynb           # 實驗 5：統一 10 類純 RGB＋強色彩域隨機化
│   └── PCB_10cls_merge_ablation_copper.ipynb  # 切塊合併策略對照：IoS-NMS vs. WBF（用實驗 4 權重，免重訓）
│
├── PCB_Project/                         # [直接交給組員的完整代跑包] 自包含單一根目錄（實驗輸出統一存於其 outputs/）
├── data/                                # 本機資料區
│   ├── raw_pku_pcb/                     #   PKU 693 張原圖與 XML
│   ├── raw_dspcbsd/                     #   DsPCBSD+ 原圖與 YOLO 標註
│   ├── splits/                          #   5 類／6 類／10 類切分清單（split_manifest_*.json）
│   ├── prepared_pku_6cls/               #   完整 6 類雙版本切片（原圖＋銅色化）與 full_val / full_test
│   └── prepared_10cls_replay_copper/    #   統一 10 類混合訓練切片與雙考場評測集
├── weights/                             # 本機起始預訓練權重區（pcb_morph_lora_best_merged.pth）
└── legacy/                              # [留存備查] 已封存之舊實驗與專屬資產（僅實驗 1 的 Notebook 與模型模組另放一份於交付包）
    ├── PCB_5cls_zeroshot.ipynb                # 實驗 1（已完成）：外部 5 類 Zero-shot 純推論驗證
    ├── PCB_5cls_finetune_copper.ipynb         # 早期外部 5 類微調（銅色化）
    ├── PCB_5cls_finetune_rgb.ipynb            # 早期外部 5 類微調（原圖）
    ├── PCB_legacy_control_group.ipynb         # 舊版 DsPCBSD+ 對照組（BoardEye 基準）
    ├── PCB_legacy_experimental_group.ipynb    # 舊版 DsPCBSD+ 實驗組（膨脹／侵蝕融合＋LoRA）
    ├── models/                          #   rfdetr_9cls_zeroshot/（實驗 1）、rfdetr_5cls_finetune/（早期 5 類微調）
    ├── scripts/                         #   prepare_dataset_5cls.py
    ├── data/                            #   pku_5cls_6_2_2_dataset.zip、prepared_pku_5cls/
    └── weights/                         #   checkpoint_best_ema.pth（既有 9 類對照組權重）
```

---

## 二、組員代跑包結構（單一根目錄 `PCB_Project/`，自動偵測三平台）

所有執行實驗所需的程式碼、資料包、起始權重與 `.ipynb` **統一收進單一 `PCB_Project/` 資料夾**；步驟 1 預設 `PROJECT_DIR_HINT = None`，自動偵測執行環境（**Colab / Kaggle / 本機**）、定位 `PCB_Project/` 並自動掃描 `data/` 內解壓資料夾或任意 `.zip`：

```text
PCB_Project/                                  ← 唯一根目錄（自動定位，免寫死路徑）
├── README.md                                 ← 給協作 AI 快速理解架構與檔案對應的專案導覽
├── AI_DEBUG_RULES.md                         ← 給隊友 AI 讀的協作除錯規範
├── PCB_5cls_zeroshot.ipynb                   ← 實驗 1（已完成）：9 類 Zero-shot 純推論基準
├── PCB_6cls_copper.ipynb                     ← 實驗 2：完整 6 類微調（消融組 A：Otsu 銅色化）
├── PCB_6cls_rgb.ipynb                        ← 實驗 3：完整 6 類微調（消融組 B：純原始 RGB）
├── PCB_6cls_copper_padkeep.ipynb             ← 完整 6 類微調（消融組 C：銅色化＋保留焊盤色）
├── PCB_10cls_copper.ipynb                    ← 實驗 4：統一 10 類經驗回放微調（9→10 無損承接＋Otsu 銅色化＋部分標註遮罩＋雙考場＆Demo）
├── PCB_10cls_copper_padkeep.ipynb            ← 實驗 4 保留焊盤色版（需同時備妥 6 類與 10 類銅色化資料包）
├── PCB_10cls_rgb_coloraug.ipynb              ← 實驗 5：統一 10 類純 RGB＋訓練期強色彩域隨機化
├── PCB_10cls_merge_ablation_copper.ipynb     ← 切塊合併策略對照：IoS-NMS vs. WBF（用實驗 4 權重，免重訓）
├── core/                                     ← 同步自 PCB/core/（鎖定區，100% 模型無關）
├── models/                                   ← 同步自 PCB/models/（鎖定區：base + rfdetr_9cls_zeroshot〔實驗 1，本機原始檔在 PCB/legacy/models/〕 + rfdetr_6cls_finetune + rfdetr_10cls_replay_copper + rfdetr_10cls_replay_copper_padkeep + rfdetr_10cls_replay_rgb_coloraug）
├── runtime/                                  ← 同步自 PCB/runtime/（環境白名單區：每 Epoch 原子備份 Best & Last ＋ 斷線自動續訓）
├── data/
│   ├── pku_6cls_6_2_2_dataset.zip            ← 完整 6 類 6/2/2 切分資料集（6 類 Notebook 依 manifest 精準配對；10 類保留焊盤色版亦需要）
│   ├── pcb_10cls_replay_copper_dataset.zip   ← 統一 10 類經驗回放資料集・銅色化版（實驗 4、保留焊盤色版與合併策略對照）
│   └── pcb_10cls_replay_rawrgb_dataset.zip   ← 統一 10 類經驗回放資料集・純 RGB 版（實驗 5）
├── weights/                                  ← 起始 9 類權重集中放這裡
│   └── pcb_morph_lora_best_merged.pth        ←   既有 9 類實驗組權重（所有微調實驗共用）
└── outputs/                                  ← Colab 與本機的訓練權重與評測結果存於此
    ├── exp1_zeroshot/                        ←   實驗 1 已完成輸出（保留無損）
    ├── pku6_rfdetrl_morph_lora_copper/       ←   實驗 2 輸出
    ├── pku6_rfdetrl_morph_lora_rawrgb/       ←   實驗 3 輸出
    └── pcb10_rfdetrl_morph_lora_replay_copper/  ← 實驗 4 輸出（雙考場＋Demo；合併策略對照在 merge_ablation_iosnms_vs_wbf/）
```

---

## 三、三平台執行方式與輸出存檔位置

| 執行平台 | 上傳／掛載方式 | 暫存目錄（`LOCAL_WORK_DIR`） | 權重與實驗數據存檔位置（`OUTPUT_SAVE_DIR`） |
| :--- | :--- | :--- | :--- |
| **Google Colab** | 將 `PCB_Project/` 上傳至 Google Drive 任意位置，切換 GPU 執行階段後全部執行 | `/content/pcb_work` | `<你的 PCB_Project 位置>/outputs/<實驗名稱>/`（同步永久存於 Google Drive） |
| **Kaggle Notebook** | 將 `PCB_Project/` 掛載為 Input Dataset，開啟 **`Accelerator: GPU T4 x2`**（自動由 `runtime/ddp_runner.py` 以正規 `torchrun` 啟動雙卡原生 DDP，**嚴禁選 TPU**）與 `Internet: On` | `/tmp/pcb_work` | `/kaggle/working/outputs/<實驗名稱>/`（`/kaggle/input` 為唯讀；建議用 **Save Version → Save & Run All** 永久保存 Output） |
| **本機（Local GPU）** | 直接於 `PCB_Project/` 目錄開啟 `.ipynb` 依序執行 | `<PCB_Project>/_local_work` | `<PCB_Project>/outputs/<實驗名稱>/` |

---

## 四、權重與資料集下載（HuggingFace）

權重與資料集太大，**不在 GitHub 上**（已由 `.gitignore` 排除），統一放在 HuggingFace：

* 模型庫：<https://huggingface.co/Pao-Shiou/PCB>
* 資料集庫：<https://huggingface.co/datasets/Pao-Shiou/PCB>

| 檔案 | 所在庫 | 放到哪裡 | 用途 |
| :--- | :--- | :--- | :--- |
| `pku_6cls_6_2_2_dataset.zip` | 資料集 | `PCB_Project/data/` | 6 類三組實驗；10 類保留焊盤色版也需要 |
| `pcb_10cls_replay_copper_dataset.zip` | 資料集 | `PCB_Project/data/` | 實驗 4、保留焊盤色版、合併策略對照 |
| `pcb_10cls_replay_rawrgb_dataset.zip` | 資料集 | `PCB_Project/data/` | 實驗 5 |
| `pcb_morph_lora_best_merged.pth` | 模型 | `PCB_Project/weights/` | **所有微調實驗的起始權重** |
| `checkpoint_best_ema.pth` | 模型 | `PCB_Project/weights/` | 僅實驗 1 對照組 |
| `outputs/<實驗名稱>/…` | 模型 | `PCB_Project/outputs/<實驗名稱>/` | 實驗 2、3、4 訓練完成的權重（`*_best_merged.pth` 供推論、`*_best_raw.pth`），以及實驗 4 的續訓檢查點 `_checkpoints/` |

在 `PCB_Project/` 的上一層執行（zip 不必手動解壓，Notebook 步驟 1 會自動處理）：

```bash
pip install -U huggingface_hub
hf download Pao-Shiou/PCB pku_6cls_6_2_2_dataset.zip pcb_10cls_replay_copper_dataset.zip pcb_10cls_replay_rawrgb_dataset.zip --repo-type dataset --local-dir PCB_Project/data
hf download Pao-Shiou/PCB pcb_morph_lora_best_merged.pth checkpoint_best_ema.pth --local-dir PCB_Project/weights
hf download Pao-Shiou/PCB --include "outputs/*" --local-dir PCB_Project
```

> 資料集庫中的 `pcb_10cls_replay_dataset.zip` 是銅色化版的舊檔名，請改用 `pcb_10cls_replay_copper_dataset.zip`。實驗 1 重跑所需的外部 5 類資料包未上傳，請用下方指令自行切出。

### 重新產生外部 5 類資料包（僅重跑實驗 1 需要，免 GPU）

在 repo 根目錄 `PCB/` 執行（需要整個 repo，不能只有 `PCB_Project/`）：

```bash
pip install pillow numpy matplotlib
python scripts/download_pku_pcb.py                          # 下載 PKU 原圖至 data/raw_pku_pcb/（已有可略過）
python legacy/scripts/prepare_dataset_5cls.py --pack-zip    # 切片並打包成 data/pku_5cls_6_2_2_dataset.zip
```

完成後把 `data/pku_5cls_6_2_2_dataset.zip` 放到 `PCB_Project/data/`。切分母板與隨機種子（`seed=42`）皆固定，重切後的切分、檔名與標註與原資料包相同。

### 重新產生其他資料包（HuggingFace 無法使用時的備援，免 GPU）

同樣在 repo 根目錄 `PCB/` 執行：

```bash
pip install pillow numpy matplotlib
python scripts/download_pku_pcb.py      # PKU 原圖
python scripts/download_dspcbsd.py      # DsPCBSD+ 原圖（兩個 10 類資料包需要）
python scripts/prepare_dataset_6cls.py --pack-zip PCB_Project/data/pku_6cls_6_2_2_dataset.zip
python scripts/prepare_dataset_10cls_replay_copper.py --pack-zip PCB_Project/data/pcb_10cls_replay_copper_dataset.zip
python scripts/prepare_dataset_10cls_replay_rawrgb.py --pack-zip PCB_Project/data/pcb_10cls_replay_rawrgb_dataset.zip
```

### 各實驗完成狀態

| 實驗 | Notebook | 狀態 |
| :--- | :--- | :--- |
| 實驗 1：外部 5 類 Zero-shot | `PCB_5cls_zeroshot.ipynb` | 已完成（結果在 `outputs/exp1_zeroshot/`） |
| 實驗 2：6 類銅色化 | `PCB_6cls_copper.ipynb` | 已完成 |
| 實驗 3：6 類原圖 | `PCB_6cls_rgb.ipynb` | 已完成 |
| 6 類保留焊盤色 | `PCB_6cls_copper_padkeep.ipynb` | 尚無結果 |
| 實驗 4：10 類銅色化回放 | `PCB_10cls_copper.ipynb` | 已完成 |
| 10 類保留焊盤色 | `PCB_10cls_copper_padkeep.ipynb` | 尚無結果 |
| 實驗 5：10 類純 RGB＋色彩隨機化 | `PCB_10cls_rgb_coloraug.ipynb` | 未完成（尚無最終權重與評測結果） |
| 合併策略對照：IoS-NMS vs. WBF | `PCB_10cls_merge_ablation_copper.ipynb` | 已完成 |
