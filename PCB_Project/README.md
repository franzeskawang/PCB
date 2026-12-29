# PCB_Project 專案導覽（供協作 AI 快速理解架構與檔案對應）

> **致協作 AI 助手（閱讀前請先注意）**：
> 1. **本檔僅供你快速理解 `PCB_Project/` 的實驗設計、模組職責與資料／權重對應關係**，請勿將本檔當作重構或修改核心程式碼的依據；`core/`、`models/` 與所有實驗變因均已鎖定，**嚴禁任意修改**。
> 2. **在進行任何除錯、路徑調整或環境修復之前，請務必先完整閱讀同目錄下的 [`AI_DEBUG_RULES.md`](./AI_DEBUG_RULES.md)**——所有允許修改的白名單、禁止觸碰的紅線與錯誤回報規範一律以該檔為準。

---

## 一、專案在做什麼（實驗 1 已完成 ＋ 完整 6 類微調控制變因消融）

本專案針對**高清大圖 PCB 瑕疵偵測（PKU-Market-PCB，693 張乾淨原圖）**進行跨資料集泛化基準與微調前處理消融實驗：

* **完整 6 類固定順序（0-based，供實驗 2 & 3 微調與最終 Demo 交付）**：
  `0: MH (missing_hole)`、`1: MB (mouse_bite)`、`2: OC (open_circuit)`、`3: SH (short)`、`4: SP (spur)`、`5: SC (spurious_copper)`  
  （嚴格排除旋轉擴增圖 `rotation/` 與無瑕疵母板 `PCB_USED/`）。
* **9 類 → 6 類部分 Warm-start 規則（實驗 2 & 3 共用）**：
  由 DsPCBSD+ 9 類實驗組權重（`pcb_morph_lora_best_merged.pth`）精準承接 5 個共同類別（`MB <- MB`、`OC <- OP`、`SH <- SH`、`SP <- SP`、`SC <- SC`）＋末位背景槽＋`morph_adapter`，新增的第 6 類 `MH (missing_hole)` 保留 RF-DETR 預設初始化一同微調。
* **`.ipynb` 實驗分工**（代跑包內 8 份）：

| Notebook 檔名 | 狀態與實驗目的 | 訓練資料 | 影像前處理（Otsu 銅色化） | 評測集 | 輸出目錄名 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `PCB_5cls_zeroshot.ipynb` | **實驗 1（已完成）**：既有 9 類對照組 vs. 實驗組於 5 類交集的 Zero-shot 外部基準 | **嚴格純推論（禁止訓練）** | 同時跑「無銅色化」與「有銅色化」4 組對照 | 外部 5 類 `full_test/`（100 張） | `outputs/exp1_zeroshot/`（已保存，請勿覆蓋） |
| `PCB_6cls_copper.ipynb` | **實驗 2**：PKU 完整 6 類微調（消融組 A：有前處理） | 完整 6 類 `tiles_coco_copper/`（6 塊母板） | **開啟**（整張原圖 Otsu 銅色化，僅改色調） | `full_val/`（120 張）鎖門檻 → `full_test/`（120 張） | `pku6_rfdetrl_morph_lora_copper` |
| `PCB_6cls_rgb.ipynb` | **實驗 3**：PKU 完整 6 類微調（消融組 B：無前處理） | 完整 6 類 `tiles_coco_raw/`（同 6 塊母板） | **關閉**（純原始 RGB） | `full_val/`（120 張）鎖門檻 → `full_test/`（120 張） | `pku6_rfdetrl_morph_lora_rawrgb` |
| `PCB_6cls_copper_padkeep.ipynb` | **完整 6 類微調（消融組 C：保留焊盤色）**：相較實驗 2，唯一變因是前處理 | 完整 6 類；由步驟 3 以 `tiles_coco_raw/`＋`tiles_coco_copper/` 自動合成（同 6 塊母板） | **開啟＋裸焊盤改塗銀白** | `full_val/`（120 張）鎖門檻 → `full_test/`（120 張） | `pku6_rfdetrl_morph_lora_copper_padkeep` |
| `PCB_10cls_copper.ipynb` | **實驗 4**：統一 10 類經驗回放微調（9→10 無損承接＋部分標註遮罩，**首選 Kaggle `GPU T4 x2`**） | `train_mixed_coco/`（PKU 銅色切片 3,395 ＋ DsPCBSD+ 原圖 3,400，1:1 回放） | **PKU 開啟 Otsu 銅色化；DsPCBSD+ 維持原圖** | 雙考場：考場 A `pku_full_val/test`（6 類）＋考場 B `dspcbsd_full_val`（2,051 張 9 類防遺忘）＋ 10 類 Demo | `pcb10_rfdetrl_morph_lora_replay_copper` |
| `PCB_10cls_copper_padkeep.ipynb` | **實驗 4 保留焊盤色版**：相較實驗 4，唯一變因是 PKU 圖的前處理 | 同實驗 4；PKU 切片由步驟 3 以 6 類包原圖切片＋10 類包銅色切片自動合成（**兩個資料包都要備妥**） | **PKU 開啟 Otsu 銅色化＋裸焊盤改塗銀白；DsPCBSD+ 維持原圖** | 同實驗 4（雙考場＋10 類 Demo） | `pcb10_rfdetrl_morph_lora_replay_copper_padkeep` |
| `PCB_10cls_rgb_coloraug.ipynb` | **實驗 5**：統一 10 類回放微調，改為純 RGB＋訓練期強色彩域隨機化（Hue±180°／ChannelShuffle／ToGray） | 純 RGB 版 `train_mixed_coco/`（`pcb_10cls_replay_rawrgb_dataset.zip`，1:1 回放） | **關閉**（PKU 與 DsPCBSD+ 皆維持純原始 RGB） | 同實驗 4（雙考場＋10 類 Demo） | `pcb10_rfdetrl_morph_lora_replay_rgb_coloraug` |
| `PCB_10cls_merge_ablation_copper.ipynb` | **切塊合併策略對照**：`IoS-NMS` vs. `WBF`，沿用實驗 4 的最佳合併權重 | **免重訓**（僅推論） | **開啟**（整張原圖 Otsu 銅色化） | 僅考場 A 驗證集 `pku_full_val/`（120 張），不使用 `pku_full_test/` | `pcb10_rfdetrl_morph_lora_replay_copper/merge_ablation_iosnms_vs_wbf` |

> **實驗控制變因設計**：實驗 2 與實驗 3 共用完全相同的底座架構（RF-DETR-Large + 5ch 灰階膨脹／侵蝕殘差融合 + Backbone LoRA）、相同起始權重與 9→6 部分 Warm-start、相同 6/2/2 母板切分、相同切片檔名與背景抽樣、相同超參數與隨機種子（`seed=42`）。**唯一自變數只有是否套用整張原圖層級的 Otsu 銅色化前處理。**  
> 且 `full_test/` 沿用完全相同的 2 塊未見母板（`07, 12`），日後仍可從 `predictions_sweep.json` 抽出共同 5 類與 `outputs/exp1_zeroshot/` 同口徑對照。

---

## 二、專案目錄與模組地圖

`PCB_Project/` 是可自包含運作的單一根目錄，採**「環境與運維白名單層（Notebook 步驟 1～2 ＋ `runtime/`）」與「鎖定核心與模型（`core/`、`models/`）」三層物理分離**：

```text
PCB_Project/
├── README.md                                 # 本檔：架構與檔案對應導覽（唯讀理解用）
├── AI_DEBUG_RULES.md                         # 除錯必讀規範：環境白名單、鎖定紅線、錯誤回報格式
│
├── PCB_5cls_zeroshot.ipynb                   # 實驗 1（已完成，保留存查）
├── PCB_6cls_copper.ipynb                     # 實驗 2 入口（完整 6 類，消融組 A：Otsu 銅色化，5 步驟）
├── PCB_6cls_rgb.ipynb                        # 實驗 3 入口（完整 6 類，消融組 B：純原始 RGB，5 步驟）
├── PCB_6cls_copper_padkeep.ipynb             # 完整 6 類，消融組 C：銅色化＋保留焊盤色
├── PCB_10cls_copper.ipynb                    # 實驗 4 入口（統一 10 類回放微調＋雙考場＋Demo，5 步驟）
├── PCB_10cls_copper_padkeep.ipynb            # 實驗 4 保留焊盤色版（需同時備妥 6 類與 10 類銅色化資料包）
├── PCB_10cls_rgb_coloraug.ipynb              # 實驗 5 入口（統一 10 類純 RGB＋訓練期強色彩域隨機化）
├── PCB_10cls_merge_ablation_copper.ipynb     # 切塊合併策略對照：IoS-NMS vs. WBF（用實驗 4 權重，免重訓）
│
├── core/                                     # [鎖定] 完全模型／類別無關共用管線
│   ├── constants.py                          #   跨實驗不變常數（PKU 源頭規則、共用 6/2/2 母板編號、去重複瑕疵總字典、切片預設與鎖定版本）
│   ├── tiling.py                             #   統一高清大圖切片（640x640, overlap=0.25）與跨區塊合併（ios_nms）
│   ├── copperize.py                          #   純 NumPy 整張原圖 Otsu 銅色化（僅改色調、不動幾何與框）
│   ├── copperize_padkeep.py                  #   保留焊盤色的銅色化前處理（裸焊盤改塗銀白，僅支援綠漆板）
│   ├── plot_utils.py                         #   跨平台繁體中文字型設定（Colab / Kaggle / Windows / macOS）
│   ├── preflight.py                          #   模型／類別無關之 Fail-Fast 急煞（GPU、套件、必要檔案、輸出可寫與依呼叫端規格驗證資料集防洩漏）
│   └── evaluator.py                          #   原圖層級評測（可選前處理 → 切片推論 → 合併 → COCO mAP / F1 Sweep / 混淆矩陣）
│
├── models/                                   # [鎖定] 各模型獨立實作（零消融開關、各自持有專屬 constants.py）
│   ├── base.py                               #   統一推論介面 BaseTileDetector
│   ├── rfdetr_9cls_zeroshot/                 #   實驗 1 專用：既有 9 類對照組與實驗組離線載入器
│   │   ├── constants.py                      #     BoardEye SHA-256、DsPCBSD+ 9 類與外部 5 類專屬常數
│   │   └── model.py
│   ├── rfdetr_6cls_finetune/                 #   實驗 2 & 3 專用：5ch 膨脹／侵蝕融合底座 + 9→6 部分 Warm-start + 鎖定訓練引擎
│   │   ├── constants.py                      #     PKU 完整 6 類、9→6 Warm-start 對應表與形態學層預設常數
│   │   ├── model.py
│   │   └── train.py
│   ├── rfdetr_10cls_replay_copper/           #   實驗 4 專用：統一 10 類（0..8 DsPCBSD+ + 9:MH）回放微調與雙考場／Demo 模組
│   │   ├── constants.py                      #     統一 10 類表、Partial-Label 域遮罩 ID、1:1 回放配額與雙考場映射
│   │   ├── loss.py                           #     PartialLabelSetCriterion（依 domain 遮罩未標註類別背景梯度）
│   │   ├── model.py                          #     5ch 膨脹／侵蝕融合 + 9→10 無損 Warm-start + 10 類推論器＆雙考場視圖
│   │   ├── preflight.py                      #     10 類多域防洩漏與雙考場完整性 Fail-Fast 驗證
│   │   ├── train.py                          #     單／雙卡 DDP 自動加速（有效 batch=16 鎖定）訓練引擎（支援 DI 續訓插槽）
│   │   └── eval_and_demo.py                  #     考場 A（PKU 6 類）＋考場 B（DsPCBSD+ 9 類防遺忘）＋10 類 Demo 展示
│   ├── rfdetr_10cls_replay_copper_padkeep/   #   實驗 4 保留焊盤色版：只改 PKU 前處理，常數、損失、模型與驗證沿用 rfdetr_10cls_replay_copper
│   │   ├── data.py                           #     由 6 類包原圖切片＋10 類包銅色切片合成保留焊盤色資料集
│   │   ├── train.py
│   │   └── eval_and_demo.py
│   └── rfdetr_10cls_replay_rgb_coloraug/     #   實驗 5 專用：純 RGB＋訓練期強色彩域隨機化（獨立模組）
│       ├── constants.py                      #     實驗 5 專屬常數（含強色彩域隨機化設定）
│       ├── loss.py
│       ├── model.py
│       ├── preflight.py
│       ├── train.py
│       └── eval_and_demo.py
│
├── runtime/                                  # [環境白名單] 平台運維工具（隊友 AI 可自由除錯修改，不影響實驗數學變因）
│   ├── checkpoint_sync.py                    #   三平台通用每 Epoch 原子備份（Best & Last & metrics.csv）與斷線自動續訓
│   └── ddp_runner.py                         #   自動偵測 1 張卡單卡直跑／2 張卡正規 torchrun 獨立行程原生 DDP（避開 Jupyter spawn 死鎖）
│
├── data/
│   ├── pku_6cls_6_2_2_dataset.zip            # 完整 6 類 6/2/2 雙版本資料集壓縮包（詳見第三節；實驗 1 已完成，重跑實驗 1 需另備外部 5 類資料包）
│   ├── pcb_10cls_replay_copper_dataset.zip   # 統一 10 類回放資料集・銅色化版（PKU 銅色切片＋DsPCBSD+ 原圖＋雙考場；實驗 4、保留焊盤色版與合併策略對照）
│   └── pcb_10cls_replay_rawrgb_dataset.zip   # 統一 10 類回放資料集・純 RGB 版（實驗 5）
│
├── weights/                                  # 起始 9 類預訓練權重（詳見第四節）
│   └── pcb_morph_lora_best_merged.pth
│
└── outputs/                                  # Colab 與本機的訓練權重與評測輸出（Kaggle 改寫入 /kaggle/working/outputs/）
    ├── exp1_zeroshot/                        #   實驗 1 已完成結果（4 組共 32 檔，請勿刪除）
    ├── pku6_rfdetrl_morph_lora_copper/       #   實驗 2 輸出目錄
    ├── pku6_rfdetrl_morph_lora_rawrgb/       #   實驗 3 輸出目錄
    └── pcb10_rfdetrl_morph_lora_replay_copper/  # 實驗 4 輸出目錄（10 類權重＋雙考場評測＋Demo 展示圖；合併策略對照在 merge_ablation_iosnms_vs_wbf/）
```

### 實驗 2、3、4 訓練 `.ipynb` 固定 5 步驟資料流
1. **步驟 1（環境白名單層）**：自動偵測執行平台（Colab / Kaggle / 本機）、定位 `PCB_Project/`、精準比對 manifest 解壓至高速暫存區、設定持久輸出目錄與防斷線同步／續訓開關（`AUTO_RESUME`、`SYNC_LAST_CKPT`、`RESUME_CKPT_OVERRIDE`）。
2. **步驟 2（環境白名單層）**：安裝鎖定版本套件（`rfdetr[train,lora]==1.8.3`、`supervision==0.29.1`）與繁體中文字型，保留平台原生 CUDA PyTorch。
3. **步驟 3（核心訓練 ＋ `runtime/` 自動單／雙卡與續訓注入）**：由環境層透過 `runtime/ddp_runner.py` 自動偵測 GPU 張數（1 張卡單卡直跑；2+ 張卡如 Kaggle `T4 x2` 以正規 `torchrun` 獨立行程啟動原生 `strategy="ddp"` 並設 `NCCL_P2P_DISABLE=1`），搭配 `runtime/checkpoint_sync.py` 以 `extra_callbacks` / `resume_ckpt_path` 注入鎖定訓練引擎 `train.py`（`core/` 與 `models/` 零反向依賴 `runtime/`）；訓練途中每 Epoch 即時將 `last.ckpt`、`checkpoint_best_*.pth` 與 `metrics.csv` 原子備份至 `OUTPUT_SAVE_DIR/_checkpoints/`，斷線重跑自動從上一 Epoch 接續。
4. **步驟 4（核心評測）**：呼叫 `core/evaluator.py`（實驗 4 呼叫 `models/rfdetr_10cls_replay_copper/eval_and_demo.py`）執行原圖層級評測與 Demo 展示。
5. **步驟 5（驗收）**：檢查並列出所有已存檔的權重與關鍵評測產出物。

---

## 三、完整 6 類資料集結構與嚴禁混用說明（`data/pku_6cls_6_2_2_dataset.zip`）

本資料包已於組長本機完成**「先原圖母板 Group Split、後離線切片」**，採 **6 / 2 / 2 未見母板三向切分**（`train_boards ∩ val_boards ∩ test_boards = ∅`，確保零背景洩漏）：

* `train`（6 塊母板：`01, 04, 05, 06, 09, 10`）：**453 張原圖**（1,749 框）→ **3,395 張 640×640 切片**（2,952 正樣本 + 443 背景，3,511 切片框）
* `val`（2 塊未見母板：`08, 11`）：**120 張原圖**（601 框，6 類各精準 20 張）→ **1,272 張 640×640 切片**（1,106 正樣本 + 166 背景，1,360 切片框）
* `test`（2 塊完全未見母板：`07, 12`）：**120 張原圖**（603 框，6 類各精準 20 張）

解壓 `pku_6cls_6_2_2_dataset.zip` 後（或被 Kaggle 自動解壓成目錄後），內部固定包含以下 **5 個項目**：

| 解壓後路徑 | 內容格式 | 給誰用（嚴格對應） |
| :--- | :--- | :--- |
| `tiles_coco_copper/{train,valid}/` | 整張原圖先經 Otsu 銅色化後裁切的 640×640 COCO 切片（3,395 / 1,272 張） | **僅限實驗 2**（銅色化微調訓練與訓練期 val EMA 監控） |
| `tiles_coco_raw/{train,valid}/` | 純原始 RGB 原圖裁切的 640×640 COCO 切片（3,395 / 1,272 張） | **僅限實驗 3**（無前處理原圖微調訓練與訓練期 val EMA 監控） |
| `full_val/` | 母板 `08, 11` 之 120 張**原始 RGB 高清原圖** + VOC XML + COCO GT + `data.yaml` | **實驗 2 & 3**：原圖層級驗證與 F1 Sweep，用來鎖定 `best_conf` |
| `full_test/` | 母板 `07, 12` 之 120 張**原始 RGB 高清原圖** + VOC XML + COCO GT + `data.yaml` | **實驗 2 & 3**：最終完全未見測試考場（嚴禁在此偷調門檻） |
| `split_manifest_6cls.json` | 不可變母板切分與切片統計清單 | **步驟 3 `preflight`**：呼叫 `core/preflight.py` 依模型宣告之 6 類規格核對張數與零母板洩漏 |

### ⚠️ 排查路徑時必須避開的 4 個資料集陷阱
1. **`tiles_coco_copper/` 與 `tiles_coco_raw/` 結構完全同構、嚴禁互指**：兩者的檔名、張數與 `_annotations.coco.json` 逐位元完全相同，差別只在影像像素色調。修正步驟 1 路徑時，切勿把實驗 2 指到 `tiles_coco_raw/` 或把實驗 3 指到 `tiles_coco_copper/`。
2. **`full_val/` 與 `full_test/` 嚴禁對調**：兩者皆為 120 張原圖且結構相同，但分屬不同未見母板（`08, 11` vs `07, 12`）。
3. **沒有 `full_val_copper/` 或 `full_test_copper/` 資料夾**：原圖評測資料夾一律存放原始 RGB 原圖；當實驗 2 需要銅色化評測時，由 `core/evaluator.py` 透過 `image_preprocess_fn=recolor_copper_pil` 在**整張高清原圖層級線上即時套用**後再切片推論，請勿誤判為缺檔。
4. **Kaggle 自動解壓與多壓縮包精準配對**：步驟 1 會先掃描 `data/` 內已解壓目錄，否則逐一檢查 `.zip` 內的 `REQUIRED_MANIFEST_NAME`（6 類對 `split_manifest_6cls.json`、10 類對 `split_manifest_10cls_replay.json`）精準選包解壓，**不需也不能重切或重建資料集**。
5. **實驗 4（統一 10 類回放包 `pcb_10cls_replay_copper_dataset.zip`）內部 5 大項目**：
   - `train_mixed_coco/{train,valid}/`：已預先做好 PKU 銅色化切片（`domain="pku"`）與 DsPCBSD+ 原圖（`domain="dspcbsd"`，**不銅色化**）的統一 10 類混合 COCO。
   - `pku_full_val/`（120 張原始 RGB）與 `pku_full_test/`（120 張原始 RGB）：考場 A，評測時線上套用 Otsu 銅色化＋切片合併。
   - `dspcbsd_full_val/`（2,051 張原始 RGB）：考場 B 防遺忘考場，評測時**不切片、不銅色化**直接整張推論。
   - `split_manifest_10cls_replay.json`：10 類多域防洩漏與回放抽樣清單。

---

## 四、起始預訓練權重對應（`weights/`）

| 檔案路徑 | 架構類型 | 用途 |
| :--- | :--- | :--- |
| `weights/pcb_morph_lora_best_merged.pth` | RF-DETR-Large + `MorphFeatureFusionAdapter`（5ch 灰階膨脹／侵蝕殘差融合）+ 已合併 LoRA（9 類） | **實驗 2、3、4 唯一指定起始權重**（實驗 2/3 執行 9→6 Warm-start；實驗 4 執行 9→10 無損 Warm-start + `morph_adapter` 承接）；亦為實驗 1 實驗組權重 |
| `checkpoint_best_ema.pth`（已移至本機工作區 `PCB/legacy/weights/`，不在代跑包內） | BoardEye 官方純 3ch RGB RF-DETR-Large（無形態學層，9 類） | 僅供實驗 1 對照組保留存查（**嚴禁**拿給實驗 2 & 3 當起始權重） |

---

## 五、三平台執行與輸出目錄對照

所有訓練 `.ipynb`（實驗 2、3、4）均支援 **Google Colab / Kaggle Notebook / 本機（Local GPU）** 自動偵測（步驟 1 預設 `PROJECT_DIR_HINT = None`），並於每個 Epoch 結束透過 `runtime/checkpoint_sync.py` 將 `last.ckpt`、`checkpoint_best_*.pth`、`metrics.csv` 原子備份至輸出目錄的 `_checkpoints/` 子資料夾，斷線重跑可自動續訓：

| 平台 | `PCB_Project/` 位置 | 暫存解壓目錄（`LOCAL_WORK_DIR`） | 實際輸出存檔目錄 |
| :--- | :--- | :--- | :--- |
| **Google Colab** | Google Drive 內自動搜尋定位 | `/content/pcb_work/prepared_pku_6cls` | `<PCB_Project>/outputs/<實驗名>/`（同步存於 Drive） |
| **Kaggle Notebook** | `/kaggle/input/...` 下自動搜尋定位（唯讀） | `/tmp/pcb_work/prepared_pku_6cls` | `/kaggle/working/outputs/<實驗名>/`（需用 Save Version 保留） |
| **本機（Local GPU）** | 當前或上層目錄自動定位 | `<PCB_Project>/_local_work/prepared_pku_6cls` | `<PCB_Project>/outputs/<實驗名>/` |

---

## 六、權重與資料集下載（HuggingFace）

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
