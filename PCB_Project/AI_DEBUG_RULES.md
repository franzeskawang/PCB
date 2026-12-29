# 【給 AI 助手的協作除錯規範】僅環境設定可修復，其餘程式碼與實驗設定全面鎖定

> **適用對象**：所有協助在 **Google Colab、Kaggle Notebook 或本機（Local GPU）** 執行本專案實驗 `.ipynb` 的 AI 助手（Claude、Codex、ChatGPT、Gemini 等）。  
> **核心精神**：本專案為控制變因對照實驗，採「**環境與運維層白名單（步驟 1～2 ＋ `runtime/`）**」與「**全面鎖定核心與模型（`core/`、`models/`、評測指標計算、實驗數學變因）**」三層物理分離設計。**環境層白名單內問題請放心排查與修復；其餘一切程式碼與實驗變因全面鎖定。**

---

## 一、歡迎且允許你自由除錯與修改的範圍（環境層白名單）

遇到以下環境相容、磁碟 I/O、斷線備份／續訓或前置設定問題時，**請直接協助修改對應 Notebook 的步驟 1～2 或 `runtime/` 內檔案**，無須顧慮：

1. **平台偵測、掛載、路徑與純硬體資源設定（步驟 1）**：
   * 修正 Colab / Kaggle / 本機環境偵測邏輯、Google Drive 掛載、Kaggle `/kaggle/input` 唯讀與 `/kaggle/working` 輸出路徑切換。
   * 修正 `PROJECT_DIR_HINT`、資料集壓縮檔／資料夾定位（步驟 1 預設自動掃描 `data/` 內解壓目錄或任意 `.zip`，相容 Kaggle 自動解壓）、高速暫存工作目錄（`LOCAL_WORK_DIR`）與輸出目錄（`OUTPUT_SAVE_DIR` / `OUTPUT_SAVE_ROOT`）。
   * 依硬體環境調整純硬體資源參數：`NUM_WORKERS`（DataLoader 讀取執行緒數，例如 Windows 本機設 `0`、Linux 設 `2`）、`NUM_DEVICES` / `NUM_DEVICES_OVERRIDE`（預設自動偵測：1 張 GPU 跑單卡、2 張以上 GPU 如 Kaggle `T4 x2` 自動由 `runtime/ddp_runner.py` 以正規 `torchrun` 啟動 2 卡原生 DDP；遇平台異常直接改 `1` 單卡救場）、`DISTRIBUTED_STRATEGY` / `DISTRIBUTED_STRATEGY_OVERRIDE`（單卡 `"auto"`；雙卡預設原生 `"ddp"`）。核心層 `train.py` 會自動反算 `grad_accum_steps` 以維持有效批次大小 `16` 不變。**嚴禁選用 Kaggle TPU**。
   * 調整防斷線同步與續訓開關：`AUTO_RESUME`（偵測到持久目錄已有相符 `last.ckpt` 自動接續上次 Epoch）、`SYNC_LAST_CKPT`（若雲端磁碟空間緊張可改 `False` 僅同步最佳權重與 `metrics.csv`）、`RESUME_CKPT_OVERRIDE`（手動指定外部 `last.ckpt` 路徑，例如 Kaggle 上一版 Output 掛載路徑）。
   * 協助排查 `PCB_Project/data/`、`PCB_Project/weights/` 檔案是否放錯位置或尚未上傳／掛載完成。
2. **平台運維與防斷線備份模組（`runtime/` 白名單區）**：
   * `runtime/ddp_runner.py` 專責自動偵測顯卡張數：1 張卡單卡直跑（`devices=1, strategy="auto"`），2 張卡（如 Kaggle `T4 x2`）以正規 `torchrun` 獨立行程啟動原生 `strategy="ddp"`（自動設定 `NCCL_P2P_DISABLE=1`，徹底避開 Jupyter `spawn` 死鎖）。
   * `runtime/checkpoint_sync.py` 專責三平台（Colab / Kaggle / 本機）通用之每 Epoch 原子備份（`Best & Last & metrics.csv`）與斷線自動續訓，透過依賴注入（`extra_callbacks`、`resume_ckpt_path`）接進 `train.py`，**完全不影響實驗數學變因**。
   * 若遇 Google Drive FUSE 寫入逾時、Kaggle 磁碟空間不足、重試次數調整、`torchrun` 環境變數或續訓還原邏輯異常，**可直接除錯與修改 `runtime/` 內程式碼**。
3. **套件相依、字型與執行環境安裝（步驟 2）**：
   * 排除 `pip` 相依衝突、網路逾時、快取問題，或系統繁體中文字型（如 Linux `fonts-noto-cjk`／Windows／macOS 字型）安裝設定。
   * **唯一版本要求**：請維持 `rfdetr==1.8.3`（微調本為 `rfdetr[train,lora]==1.8.3`）與 `supervision==0.29.1`，並保留平台原生的 CUDA PyTorch，避免重裝成 CPU 版或升級至破壞 API 的新版。
4. **GPU / CUDA 執行階段與裝置設定**：
   * 協助確認 GPU 加速是否啟用（例如 Colab「執行階段 → 變更執行階段類型 → GPU」、Kaggle 右側 `Accelerator: GPU` 與 `Internet: On`、本機 CUDA 驅動／PyTorch 環境對應）。
   * 若遇純平台層的環境變數、裝置指定（如多卡環境下指定單卡 `CUDA_VISIBLE_DEVICES=0`）或磁碟暫存空間配置問題，皆可自由調整。

---

## 二、全面鎖定禁止修改的範圍（除第一節環境白名單外皆不可動）

1. **請勿修改 `core/` 與 `models/` 資料夾內任何 `.py` 程式碼**：
   * 包含 `core/constants.py`（跨實驗共用不變常數與瑕疵總字典）、`core/tiling.py`、`core/copperize.py`、`core/copperize_padkeep.py`、`core/plot_utils.py`、`core/preflight.py`（完全模型／類別無關之通用急煞）、`core/evaluator.py`、`models/base.py`、`models/rfdetr_9cls_zeroshot/`（含專屬 `constants.py`）、`models/rfdetr_6cls_finetune/`（含專屬 `constants.py`）、`models/rfdetr_10cls_replay_copper/`（含專屬 `constants.py`、`loss.py`、`model.py`、`preflight.py`、`train.py`、`eval_and_demo.py`）、`models/rfdetr_10cls_replay_copper_padkeep/`（含 `data.py`、`train.py`、`eval_and_demo.py`）、`models/rfdetr_10cls_replay_rgb_coloraug/`（含專屬 `constants.py`、`loss.py`、`model.py`、`preflight.py`、`train.py`、`eval_and_demo.py`）。
   * 請勿於 `.ipynb` 中以 monkey-patch 覆寫核心函式或預設訓練超參數。
2. **請勿更動模型架構、特徵前處理與訓練超參數**：
   * 包含 Otsu 銅色化／銅色化＋保留焊盤色／純原始 RGB 前處理設定、實驗 5 之訓練期強色彩域隨機化設定、`MorphFeatureFusionAdapter`（灰階膨脹／侵蝕 5ch 殘差融合層）、完整 6 類微調之 **9→6 部分 Warm-start**、統一 10 類回放微調之 **9→10 無損 Warm-start**（`0..8` 與背景槽 `10←9` 無損承接、新增 `9:MH` 維持預設初始化）、**1:1 經驗回放抽樣**、**Partial-Label 部分標註遮罩損失**（`pku` 遮 `{5..8}`、`dspcbsd` 遮 `{9}`）、雙考場評測（PKU 6 類＋DsPCBSD+ 9 類防遺忘）、類別定義、LoRA 設定、輸入解析度、學習率、Epoch 數、有效批次大小鎖定（`effective_batch_size=16`）、Early Stopping 與隨機種子（`seed=42`）。
3. **請勿更動資料集切分與切片邏輯**：
   * 嚴格維持 **6 / 2 / 2 未見母板 Group Split**（`train = 01,04,05,06,09,10`、`val = 08,11`、`test = 07,12`，`train_boards ∩ val_boards ∩ test_boards = ∅`），嚴禁混入 `rotation/` 或 `PCB_USED/`，亦勿更改切片尺寸（`tile_size=640`）、重疊率（`overlap=0.25`）與合併策略（`ios_nms`；僅 `PCB_10cls_merge_ablation_copper.ipynb` 依實驗設計對照 `wbf`）。
   * 完整 6 類微調組（實驗 2 & 3 與保留焊盤色版）固定使用 693 張完整 6 類資料（含 `missing_hole`）；實驗 1（Zero-shot 純推論）固定維持外部 5 類口徑（結果已保存在 `outputs/exp1_zeroshot/`）；10 類回放組使用專屬 manifest 與雙考場評測。
4. **絕對禁止繞過急煞（Fail-Fast）與對照規則**：
   * **嚴禁註解、刪除或略過步驟 3 的 `preflight` 檢查**（`core/preflight.py` 的 `run_preflight_checks()`；類別數與資料規格由各模型／實驗自行傳入，`core/preflight.py` 維持完全模型無關）與權重 SHA-256 檢查。
   * **嚴禁無 GPU 時改跑 CPU**（若偵測不到 GPU，只能協助切換 GPU 執行階段或修復 CUDA 環境設定）。
   * **嚴禁缺起始權重檔時改成隨機初始化重訓或替換其他權重**（只能協助確認檔案位置並補齊）。
   * **嚴禁跳過 `full_val` F1 Sweep 或以寫死門檻取代最佳門檻**；**實驗 1（純推論驗證）嚴禁執行任何訓練或微調**。

---

## 三、各平台輸出存檔位置參考（協助除錯與回收檔案用）

* **Google Colab**：`<PCB_Project>/outputs/<實驗名稱>/`（同步存於 Google Drive）。
* **Kaggle Notebook**：`/kaggle/working/outputs/<實驗名稱>/`（因 `/kaggle/input` 為唯讀，輸出會自動寫入 `/kaggle/working/outputs/`；建議使用 **Save Version → Save & Run All** 保留完整 Output）。
* **本機（Local）**：`<PCB_Project>/outputs/<實驗名稱>/`。

---

## 四、超出環境層白名單（步驟 1～2 與 `runtime/`）的任何錯誤回報方式

只要錯誤**無法單靠第一節的環境層白名單**（步驟 1～2 路徑／掛載／套件／字型／GPU 與硬體資源設定，以及 `runtime/` 防斷線同步／續訓運維）解決——無論是 `core/`、`models/` 內部報錯、評測指標／實驗數據計算問題、張量維度不符、權重 key 不匹配、資料集防洩漏驗證失敗，或固定超參數下仍遇 CUDA OOM：

1. **請立刻停止修改任何程式碼與實驗參數**（切勿自行判斷「這不是核心邏輯」而擅改評測程式、前處理、縮解析度、破壞有效 batch=16 鎖定或跳過檢查）。
2. **請不要叫組員截圖**，請你直接產出一段**可直接複製給組長**的結構化錯誤報告，必須包含以下三項內容，並提示組員整段複製傳給**組長**：
   * **前情提要**：執行平台（Colab / Kaggle / 本機）、正在執行的 `.ipynb` 檔名與步驟編號、已確認過哪些環境設定。
   * **錯誤的程式碼位置指引**：精確的檔案路徑、函式名稱與行號。
   * **錯誤之處**：精確說明報錯原因與關鍵 Traceback 原文（勿省略關鍵錯誤行）。
