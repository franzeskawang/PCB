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
├── README.md                            # 專案架構、三平台路徑與存檔說明
│
├── core/                                # [鎖定區] 完全模型／類別無關之共用基礎建設
│   ├── constants.py                     #   跨實驗不變常數（PKU 源頭規則、共用 6/2/2 母板編號、去重複瑕疵總字典、切片預設與鎖定版本）
│   ├── tiling.py                        #   統一高清大圖切片與跨區塊座標還原合併（離線＋線上共用）
│   ├── copperize.py                     #   純 NumPy 全圖 Otsu 銅色化前處理（僅改色調、不動幾何）
│   ├── plot_utils.py                    #   跨平台繁體中文字型設定（Colab / Kaggle / Windows / macOS）
│   ├── preflight.py                     #   完全模型／類別無關之通用 Fail-Fast 急煞驗證（GPU、套件、權重、輸出可寫與呼叫端宣告之資料規格）
│   └── evaluator.py                     #   原圖層級評測（COCO mAP / 兩階段 F1 Sweep / 混淆矩陣，與模型及類別表完全解耦）
│
├── models/                              # [各模型獨立目錄] 零消融開關、各自持有專屬 constants.py 與權重
│   ├── base.py                          #   極簡模型無關介面 BaseTileDetector
│   ├── rfdetr_9cls_zeroshot/            #   實驗 1：既有 DsPCBSD+ 9 類純推論載入器（含專屬 constants.py）
│   ├── rfdetr_6cls_finetune/            #   實驗 2 & 3：完整 6 類微調（含專屬 constants.py、膨脹／侵蝕 5ch + LoRA + 9→6 Warm-start）
│   ├── rfdetr_10cls_replay/             #   實驗 4：統一 10 類經驗回放微調（含專屬 constants.py、9→10 無損 Warm-start、Partial-Label 遮罩損失、雙考場＋Demo）
│   └── rfdetr_5cls_finetune/            #   [留存備查] 早期外部 5 類微調模組（含專屬 constants.py，不放入交付包）
│
├── runtime/                             # [環境白名單區] 平台運維工具（模型／類別無關，隊友 AI 可自由除錯調整，透過依賴注入接進 train.py）
│   ├── checkpoint_sync.py               #   三平台通用每 Epoch 原子備份（Best & Last & metrics.csv）與斷線自動續訓
│   └── ddp_runner.py                    #   自動偵測 1 張卡單卡直跑／2 張卡正規 torchrun 獨立行程原生 DDP（避開 Jupyter spawn 死鎖）
│
├── scripts/                             # [組長本機專用] 純檔案整理與資料準備（免 GPU、禁訓練）
│   ├── download_pku_pcb.py              #   下載並清洗 Kaggle PKU 693 張原圖與 XML
│   ├── download_dspcbsd.py              #   下載並清洗 Kaggle DsPCBSD+（8,208 train + 2,051 val）
│   ├── prepare_dataset.py               #   [歷史留存] 早期 6 類 8/2 母板 Group Split 資料準備
│   ├── prepare_dataset_5cls.py          #   外部 5 類 6/2/2 母板雙版本資料準備（實驗 1 評測集與早期 5 類微調用）
│   ├── prepare_dataset_6cls.py          #   完整 6 類 6/2/2 母板雙版本（原圖＋銅色化）資料準備與打包
│   └── prepare_dataset_10cls_replay.py  #   統一 10 類（PKU 銅色化切片＋DsPCBSD+ 1:1 均衡回放＋雙考場）資料準備與打包
│
├── notebooks/                           # 跨平台（Colab / Kaggle / 本機）實驗 `.ipynb` 同步副本
│   ├── PCB_外部5類_純推論驗證.ipynb
│   ├── PCB_完整6類_微調_銅色化前處理.ipynb
│   ├── PCB_完整6類_微調_無前處理原圖.ipynb
│   ├── PCB_統一10類_回放微調.ipynb
│   ├── PCB_外部5類_微調_銅色化前處理.ipynb  # [留存備查] 早期外部 5 類微調（不放入交付包）
│   └── PCB_外部5類_微調_無前處理原圖.ipynb  # [留存備查] 早期外部 5 類微調（不放入交付包）
│
├── PCB_Project/                         # [直接交給組員的完整代跑包] 自包含單一根目錄
├── data/                                # 本機資料區（raw_pku_pcb / splits / prepared_pku_pcb / prepared_pku_5cls / prepared_pku_6cls）
├── weights/                             # 本機起始預訓練權重區
├── outputs/                             # 本機實驗結果回收區
└── legacy/                              # 既有的舊版 DsPCBSD+ 筆記本封存（原封保留）
```

---

## 二、組員代跑包結構（單一根目錄 `PCB_Project/`，自動偵測三平台）

所有執行實驗所需的程式碼、資料包、起始權重與 `.ipynb` **統一收進單一 `PCB_Project/` 資料夾**；步驟 1 預設 `PROJECT_DIR_HINT = None`，自動偵測執行環境（**Colab / Kaggle / 本機**）、定位 `PCB_Project/` 並自動掃描 `data/` 內解壓資料夾或任意 `.zip`：

```text
PCB_Project/                                  ← 唯一根目錄（自動定位，免寫死路徑）
├── README.md                                 ← 給協作 AI 快速理解架構與檔案對應的專案導覽
├── AI_DEBUG_RULES.md                         ← 給隊友 AI 讀的協作除錯規範
├── PCB_外部5類_純推論驗證.ipynb                ← 實驗 1（已完成）：9 類 Zero-shot 純推論基準
├── PCB_完整6類_微調_銅色化前處理.ipynb          ← 實驗 2：完整 6 類微調（消融組 A：Otsu 銅色化）
├── PCB_完整6類_微調_無前處理原圖.ipynb          ← 實驗 3：完整 6 類微調（消融組 B：純原始 RGB）
├── PCB_統一10類_回放微調.ipynb                 ← 實驗 4：統一 10 類經驗回放微調（9→10 無損承接＋Otsu 銅色化＋部分標註遮罩＋雙考場＆Demo）
├── core/                                     ← 同步自 PCB/core/（鎖定區，100% 模型無關）
├── models/                                   ← 同步自 PCB/models/（鎖定區：base + rfdetr_9cls_zeroshot + rfdetr_6cls_finetune + rfdetr_10cls_replay）
├── runtime/                                  ← 同步自 PCB/runtime/（環境白名單區：每 Epoch 原子備份 Best & Last ＋ 斷線自動續訓）
├── data/
│   ├── pku_6cls_6_2_2_dataset.zip            ← 完整 6 類 6/2/2 切分資料集（實驗 2/3 依 manifest 精準配對）
│   └── pcb_10cls_replay_dataset.zip          ← 統一 10 類經驗回放資料集（實驗 4 依 manifest 精準配對）
├── weights/                                  ← 起始 9 類權重集中放這裡
│   ├── pcb_morph_lora_best_merged.pth        ←   既有 9 類實驗組權重（實驗 1/2/3/4 共用）
│   └── checkpoint_best_ema.pth               ←   既有 9 類對照組權重（實驗 1 保留存查）
└── outputs/                                  ← Colab 與本機的訓練權重與評測結果存於此
    ├── exp1_zeroshot/                        ←   實驗 1 已完成輸出（保留無損）
    ├── pku6_rfdetrl_morph_lora_copper/
    ├── pku6_rfdetrl_morph_lora_rawrgb/
    └── pcb10_rfdetrl_morph_lora_replay/      ←   實驗 4（統一 10 類回放微調＋雙考場＋Demo）輸出目錄
```

---

## 三、三平台執行方式與輸出存檔位置

| 執行平台 | 上傳／掛載方式 | 暫存目錄（`LOCAL_WORK_DIR`） | 權重與實驗數據存檔位置（`OUTPUT_SAVE_DIR`） |
| :--- | :--- | :--- | :--- |
| **Google Colab** | 將 `PCB_Project/` 上傳至 Google Drive 任意位置，切換 GPU 執行階段後全部執行 | `/content/pcb_work` | `<你的 PCB_Project 位置>/outputs/<實驗名稱>/`（同步永久存於 Google Drive） |
| **Kaggle Notebook** | 將 `PCB_Project/` 掛載為 Input Dataset，開啟 **`Accelerator: GPU T4 x2`**（自動由 `runtime/ddp_runner.py` 以正規 `torchrun` 啟動雙卡原生 DDP，**嚴禁選 TPU**）與 `Internet: On` | `/tmp/pcb_work` | `/kaggle/working/outputs/<實驗名稱>/`（`/kaggle/input` 為唯讀；建議用 **Save Version → Save & Run All** 永久保存 Output） |
| **本機（Local GPU）** | 直接於 `PCB_Project/` 目錄開啟 `.ipynb` 依序執行 | `<PCB_Project>/_local_work` | `<PCB_Project>/outputs/<實驗名稱>/` |
