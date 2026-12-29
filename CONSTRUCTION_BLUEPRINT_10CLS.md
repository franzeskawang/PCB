# 統一 10 類 PCB 瑕疵回放微調 — 全專案逐檔施工藍圖（`CONSTRUCTION_BLUEPRINT_10CLS.md`）

> **對應實驗設計**：`EXPERIMENT_10CLS_BLUEPRINT.md`  
> **架構鐵律依據**：`README.md`、`AI_DEBUG_RULES.md`、`REFACTOR_PLAN.md`  
> **本檔定位**：僅存於組長本機根目錄 `PCB/` 供施工審核與追蹤，**不放入**交付給組員的 `PCB_Project/`。

---

## 一、最高架構原則：`core/` 零改動、零模型耦合、零消融開關

全面掃描現有 `PCB/` 與 `PCB_Project/` 全部程式碼後確認：經由前期解耦重構，整個 `core/` 已完全做到 **100% 模型無關、類別數無關、資料集格式無關**。因此本次 10 類經驗回放微調實驗**嚴格遵守以下架構邊界**：

1. **`core/` 全部 7 份檔案：0 行修改（位元組 100% 不動）**：
   - `core/constants.py`：`DEFECT_CATALOG` 早已內建全部 10 類瑕疵碼（`SH, SP, SC, OP, MB, HB, CS, CFO, BMFO, MH`）與 `OC`，且具備 `build_class_schema()`、`DEFECT_COLOR_MAP`、`SPLIT_6_2_2_*`、`DEFAULT_TILE_*` 與 `LOCKED_*`，**絕不**把 DsPCBSD+、10 類順序、Warm-start 對應表或 Partial-Label 遮罩 ID 塞進 `core/constants.py`。
   - `core/preflight.py`：依其擴充原則，10 類多域資料集直接呼叫其 4 大通用急煞積木（`run_preflight_checks(PreflightConfig(dataset=None, ...))`）＋ 獨立模型資料夾內的專屬多域資料檢核模組 `models/rfdetr_10cls_replay_copper/preflight.py`，**0 行修改 `core/preflight.py`**。
   - `core/evaluator.py` 與 `core/tiling.py`：`core/tiling.py` 已原生支援 `TileConfig(enabled=True)`（考場 A：PKU 640×640 切片與 IoS-NMS 合併）與 `TileConfig(enabled=False)`（考場 B：DsPCBSD+ 原圖直推不切片）；`core/evaluator.py` 已透過 `BaseTileDetector` 介面解耦，並內建 `reset_stats()` / `get_extra_eval_stats()` 掛鉤。透過在 `models/rfdetr_10cls_replay_copper/model.py` 提供零額外顯存之投影視圖 `RFDETR10ClsEvalView`，雙考場皆可直接呼叫原版 `run_full_image_evaluation()`，**0 行修改 `core/evaluator.py`**。
   - `core/copperize.py` 與 `core/plot_utils.py`：完全複用，**0 行修改**。
2. **既有模型目錄全部 0 行修改**：
   - `models/base.py`、`models/rfdetr_9cls_zeroshot/`、`models/rfdetr_6cls_finetune/`、`models/rfdetr_5cls_finetune/` 一律不動；本次完全獨立新建 **`models/rfdetr_10cls_replay_copper/`**，不加任何跨實驗消融開關、不反向 import 其他模型目錄。

---

## 二、掃描全專案與 `rfdetr==1.8.3` 實碼後提前攔截的 4 個關鍵坑點

在正式施工前，我們實際檢視了本機安裝之 `rfdetr==1.8.3` 原始碼（`criterion.py`、`config.py`、`weights.py`、`trainer.py`、`ema.py`、`coco.py`）與全專案現有程式碼，提前確認以下 4 個必須精準處理的底層細節：

1. **【關鍵發現 1】`rfdetr==1.8.3` 的 `RFDETRLarge` 預設啟用 `ia_bce_loss=True`（非 `else` 分支之基礎 `sigmoid_focal_loss`）**
   - 實測 `rfdetr/config.py` 第 127 行確認 `ModelConfig.ia_bce_loss: bool = True`，在 `SetCriterion.loss_labels()` 中走的是 fused logsigmoid 形式：`loss_ce = neg_weights * src_logits - F.logsigmoid(src_logits) * (pos_weights + neg_weights)`。
   - **施工對策**：`PartialLabelSetCriterion(SetCriterion)` 覆寫 `loss_labels()` 時，**同時完整覆蓋全部 4 條分支**（`ia_bce_loss`、`use_position_supervised_loss`、`use_varifocal_loss`、`sigmoid_focal_loss`）。針對每張圖的來源域建立 `[B, 1, C]` 遮罩張量 `neg_mask`（`pku` 遮 `{5,6,7,8}`、`dspcbsd` 遮 `{9}`），展開為 `eff_mask` 後**顯式強制 `eff_mask[tuple(pos_ind)] = 1.0`**，確保所有正樣本分類損失、`loss_boxes`（L1+GIoU）、`loss_cardinality` 與匈牙利匹配 100% 維持原版數學不變；且因覆寫的是 `SetCriterion.loss_labels`，父類 `SetCriterion.forward` 會自動對最後一層 Decoder、全部 `aux_outputs` 與 two-stage `enc_outputs` 一致套用遮罩！
2. **【關鍵發現 2】`RFDETREMACallback` 使用 `AveragedModel(pl_module, use_buffers=True)`**
   - 實測 `rfdetr/training/callbacks/ema.py` 發現 EMA 會平均 `pl_module` 底下所有 `persistent=True` 的 buffer（含 `criterion`）。
   - **施工對策**：`PartialLabelSetCriterion` 絕不把 `image_id -> domain` 註冊成 `nn.Buffer`，改以純 Python `dict[int, str]` 儲存（每次前向動態生成 `[B, 1, C]` 浮點遮罩張量，僅 22 個 float），既免疫 EMA buffer 平均、不汙染 checkpoint `state_dict`，又 100% 支援多進程 DDP 序列化。
   - 同時在資料準備階段強制讓 `train`（`image_id: 1 .. N_train`）與 `valid`（`image_id: 1_000_001 ..`）使用**全域零重疊 `image_id` 區間**，徹底杜絕 train/valid ID 碰撞。
3. **【關鍵發現 3】Kaggle `GPU T4 x2` 雙卡 DDP 改用正規 `torchrun` 獨立行程與 Rank-0 收尾保護**
   - 實測 Kaggle `T4 x2`（虛擬化 KVM PCIe 無 NVLink）環境確認：在 Jupyter/`papermill` 內直接跑 `rfdetr` 內建 `spawn` 策略容易與 `ipykernel` 管線及未停用之 PCIe P2P 發生 NCCL 死鎖。
   - **施工對策**：由環境白名單層 `runtime/ddp_runner.py` 自動偵測 GPU 張數——1 張卡直接單卡直跑（`devices=1, strategy="auto"`），2+ 張卡透過獨立子行程 `python -m torch.distributed.run --standalone --nproc_per_node=2` 啟動原生 `strategy="ddp"`（自動注入 `NCCL_P2P_DISABLE=1`、`NCCL_IB_DISABLE=1`、`TORCH_NCCL_ASYNC_ERROR_HANDLING=1`）；Warm-start 暫存檔帶 `pid` 避開雙行程寫檔競態；訓練結束後僅由 `is_global_zero` 執行曲線繪製、Raw/Merged 權重合併與備份，並在合併前先 `del trainer, module, datamodule; gc.collect(); torch.cuda.empty_cache()` 防 15-16 GB 顯卡收尾 OOM。
4. **【關鍵發現 4】`PCB_Project/data/` 多資料包 `.zip` 並存時的 `zip_files[0]` 碰撞隱患**
   - 掃描既有實驗 2/3 Notebook 步驟 1（如 `notebooks/PCB_完整6類_微調_銅色化前處理.ipynb`）發現其寫法為 `data_zip = zip_files[0]`。由於字母排序 `"pcb_10cls_replay_copper_dataset.zip" < "pku_6cls_6_2_2_dataset.zip"`，若兩份壓縮包同時置於 `PCB_Project/data/`，既有實驗 2/3 會誤解壓 10 類資料包而報錯！
   - **施工對策**：新 10 類 Notebook 步驟 1 改為掃描所有 `.zip` 並透過 `ZipFile.namelist()` 精準比對是否含 `REQUIRED_MANIFEST_NAME`（`split_manifest_10cls_replay_copper.json`）；並建議同步於既有實驗 1/2/3 Notebook 步驟 1（環境層白名單內）套用相同 5 行精準選包邏輯（見第五節待確認項目）。

---

## 三、全專案每一個檔案的施工清單（不動 / 新增 / 修改全覆蓋）

### A. 絕對鎖定零修改區（0 行改動，完整保留）

| 檔案／目錄 | 修改動作 | 理由與確認 |
| :--- | :---: | :--- |
| `core/__init__.py`、`core/constants.py`、`core/copperize.py`、`core/tiling.py`、`core/plot_utils.py`、`core/preflight.py`、`core/evaluator.py`（含 `PCB_Project/core/*`） | **0 行修改（不動）** | 維持 `core/` 100% 模型無關、類別數無關；所有 10 類專屬邏輯全數收進 `models/rfdetr_10cls_replay_copper/`。 |
| `models/__init__.py`、`models/base.py`（含 `PCB_Project/models/` 對應檔） | **0 行修改（不動）** | 既有 `BaseTileDetector` 介面已完全滿足 10 類推論與雙考場視圖需求。 |
| `models/rfdetr_9cls_zeroshot/*`、`models/rfdetr_6cls_finetune/*`、`models/rfdetr_5cls_finetune/*`（含 `PCB_Project/` 對應檔） | **0 行修改（不動）** | 各模型目錄徹底隔離、零消融開關、不影響已完成／進行中之實驗 1/2/3。 |
| `scripts/download_pku_pcb.py`、`scripts/prepare_dataset.py`、`scripts/prepare_dataset_5cls.py`、`scripts/prepare_dataset_6cls.py` | **0 行修改（不動）** | 既有 PKU 下載與 5/6 類準備腳本保持原封不動。 |
| `BUNDLE_SPEC.md`、`EXPERIMENT_10CLS_BLUEPRINT.md`、`REFACTOR_PLAN.md`、`legacy/`、`weights/`、`PCB_Project/weights/`、`PCB_Project/outputs/exp1_zeroshot/`、`data/raw_pku_pcb/`、`data/prepared_pku_*/`、`PCB_Project/data/pku_6cls_6_2_2_dataset.zip` | **0 行修改（不動）** | 規格書、歷史實驗成果、起始 9 類權重與既有資料集完全不覆蓋。 |

---

### B. 新增獨立模型模組：`models/rfdetr_10cls_replay_copper/`（共 7 份檔案，本機 `PCB/` ⇄ `PCB_Project/` 逐檔位元組 100% 同步）

| # | 檔案路徑（雙邊同步） | 職責與逐項實作內容 |
| :-: | :--- | :--- |
| 1 | **新增** `models/rfdetr_10cls_replay_copper/__init__.py`<br>⇄ `PCB_Project/models/rfdetr_10cls_replay_copper/__init__.py` | 匯出 10 類回放模組公開 API：`RFDETR10ClsMorphDetector`、`RFDETR10ClsEvalView`、`MorphFeatureFusionAdapter`、`attach_morph_fusion_adapter`、`build_warm_start_9_to_10_payload`、`load_10cls_morph_detector`、`PartialLabelSetCriterion`、`install_partial_label_criterion`、`Replay10ClsTrainConfig`、`run_10cls_replay_training`、`run_10cls_dual_exam_and_demo`。 |
| 2 | **新增** `models/rfdetr_10cls_replay_copper/constants.py`<br>⇄ `PCB_Project/models/rfdetr_10cls_replay_copper/constants.py` | 集中定義全部 10 類回放專屬常數（呼叫 `core.constants.build_class_schema` 生成，零重複定義色票與中英文名）：<br>• `UNIFIED_10_CLASS_CODES = ("SH", "SP", "SC", "OP", "MB", "HB", "CS", "CFO", "BMFO", "MH")`<br>• `UNIFIED_10_CLASSES`、`UNIFIED_10_NUM_CLASSES = 10`<br>• `DSPCBSD_9_CLASS_CODES = UNIFIED_10_CLASS_CODES[:9]`（考場 B 9 類）<br>• `DSPCBSD_UNIQUE_4_CLASS_IDS = (5, 6, 7, 8)` 與 `DSPCBSD_UNIQUE_4_CLASS_CODES = ("HB", "CS", "CFO", "BMFO")`<br>• `PKU_UNIQUE_1_CLASS_IDS = (9,)`（`MH`）<br>• `PKU_XML_NAME_TO_UNIFIED_10_ID = {"short": 0, "spur": 1, "spurious_copper": 2, "open_circuit": 3, "mouse_bite": 4, "missing_hole": 9}`<br>• 考場 A 6 類對齊表：`EXAM_A_PKU6_CLASS_CODES = ("MH", "MB", "OC", "SH", "SP", "SC")`、`UNIFIED_10_TO_EXAM_A_PKU6_MAP = {9: 0, 4: 1, 3: 2, 0: 3, 1: 4, 2: 5}`（可依組長決策鎖定）<br>• 來源域與遮罩表：`DOMAIN_PKU = "pku"`、`DOMAIN_DSPCBSD = "dspcbsd"`、`PARTIAL_LABEL_UNLABELED_IDS = {"pku": (5, 6, 7, 8), "dspcbsd": (9,)}`<br>• 經驗回放配額與來源檢核常數：`DSPCBSD_EXPECTED_TRAIN_COUNT = 8208`、`DSPCBSD_EXPECTED_VAL_COUNT = 2051`、`REPLAY_DSPCBSD_TRAIN_TARGET = 3400`、`REPLAY_DSPCBSD_VAL_TARGET = 600`<br>• 形態學與批次鎖定常數：`MORPH_HIDDEN_CHANNELS = 16`、`MORPH_ORIG_REF_SIZE = 226`、`MORPH_ORIG_RADIUS = 1`、`TARGET_EFFECTIVE_BATCH_SIZE = 16`、`TRAIN_IMAGE_ID_START = 1`、`VALID_IMAGE_ID_START = 1_000_001`。 |
| 3 | **新增** `models/rfdetr_10cls_replay_copper/loss.py`<br>⇄ `PCB_Project/models/rfdetr_10cls_replay_copper/loss.py` | 實作 **Partial-Label Loss Masking（部分標註遮罩損失）**：<br>• `build_image_domain_map(coco_json_paths: Sequence[Path]) -> dict[int, str]`：讀取 `train` 與 `valid` COCO JSON，斷言每張影像均含合法 `"domain" ∈ {"pku", "dspcbsd"}` 且 `image_id` 全域無衝突。<br>• `PartialLabelSetCriterion(SetCriterion)`（頂層類別，純 Python dict 存域對照表、不註冊 persistent buffer、100% 相容 EMA 與多進程 DDP）：<br>&nbsp;&nbsp;- `_build_class_mask(src_logits, targets, pos_ind)`：依每張圖的 `target["image_id"]` 查 `domain`（缺 ID 直接 Fail-Fast `KeyError`），將未標註類別背景位置設 `0.0`（`pku -> {5,6,7,8}`、`dspcbsd -> {9}`），並強制 `eff_mask[tuple(pos_ind)] = 1.0` 保護全部正樣本。<br>&nbsp;&nbsp;- 覆寫 `loss_labels()`：完整支援 `ia_bce_loss`（`RFDETRLarge` 預設）、`use_position_supervised_loss`、`use_varifocal_loss` 與 `sigmoid_focal_loss` 四條分支；自動透過父類 `forward()` 同步套用至主輸出、`aux_outputs` 與 `enc_outputs`；不動 `loss_boxes` / `loss_cardinality` / 匈牙利匹配。<br>• `install_partial_label_criterion(module, train_coco_json, valid_coco_json)`：完整複製原 `module.criterion` 參數並無縫替換。<br>• `run_partial_label_loss_self_test()`：離線合成張量梯度歸零自檢（同時測試 `ia_bce_loss=True` 與 `False`，驗證 `pku` 類 `5..8` 梯度精準為 `0.0`、`dspcbsd` 類 `9` 梯度精準為 `0.0`、有標註類別與正樣本梯度完全非零且與原版數學一致）。 |
| 4 | **新增** `models/rfdetr_10cls_replay_copper/model.py`<br>⇄ `PCB_Project/models/rfdetr_10cls_replay_copper/model.py` | 實作 **10 類底座、9→10 無損 Warm-start、原生 10 類推論器與雙考場投影視圖**：<br>• `compute_adaptive_morph_kernel()`、`MorphFeatureFusionAdapter`、頂層 `_morph_backbone_pre_hook`、`attach_morph_fusion_adapter()`（採 `_forward_pre_hooks` 冪等去重，免掛 `RemovableHandle` 屬性，確保多進程 DDP 安全可序列化）。<br>• `is_lora_state_dict(state_dict)`。<br>• `build_warm_start_9_to_10_payload(src_sd, ref_10cls_model)`：<br>&nbsp;&nbsp;- 嚴格斷言來源權重非 Raw LoRA，且必含 `backbone.0.morph_adapter.*`（嚴禁誤用無形態學層權重）。<br>&nbsp;&nbsp;- 對所有 `class_embed` 層（含 decoder / aux / `enc_out_class_embed`）：先複製 `dst_t`（保留 `9:MH` 之 RF-DETR 預設初始化），無損搬移 `new_t[:9] = src_cpu[:9]`（`0:SH .. 8:BMFO`），並於具備背景槽（`dst_dim == 11, src_dim == 10`）時無損搬移 `new_t[10] = src_cpu[9]`。<br>&nbsp;&nbsp;- 其餘全骨架張量精準形狀比對搬移＋抽出 `morph_sd`（`strict=True` 載入），回傳完整 `warm_report`。<br>• `RFDETR10ClsMorphDetector(BaseTileDetector)` + `load_10cls_morph_detector()`：原生輸出完整 10 類 (`0..9`)，完全離線 `pretrain_weights=None` + `strict=True`。<br>• `RFDETR10ClsEvalView(BaseTileDetector)`（零額外顯存投影視圖）：封裝同一個 `RFDETR10ClsMorphDetector`，透過 `src_to_dst_id_map` 輸出考場 A（PKU 6 類）或考場 B（DsPCBSD+ 9 類），並透過 `reset_stats()` / `get_extra_eval_stats()` 記錄範圍外類別過濾計數，直接無縫傳入原版 `core/evaluator.py`。<br>• `run_warm_start_9_to_10_self_test()`：離線合成張量單元測試（驗證 `0..8` 與背景槽 `10←9` 誤差 `0.0`、`9:MH` 保持預設初始化、`morph_sd` 完整抽出）。 |
| 5 | **新增** `models/rfdetr_10cls_replay_copper/preflight.py`<br>⇄ `PCB_Project/models/rfdetr_10cls_replay_copper/preflight.py` | 實作 **10 類多域回放專屬 Fail-Fast 驗證器**（**0 行修改 `core/preflight.py`**）：<br>• 呼叫 `core.preflight.run_preflight_checks(PreflightConfig(dataset=None, ...))` 執行 4 大通用急煞（GPU / 鎖定套件版本 / 9 類起始權重存在且非空 / 輸出目錄可寫）。<br>• `check_10cls_replay_dataset_integrity(...)`：<br>&nbsp;&nbsp;1. 核對 `split_manifest_10cls_replay_copper.json` 之 10 類順序與 PKU 6/2/2 母板分配（`train={01,04,05,06,09,10}`、`val={08,11}`、`test={07,12}`），斷言零母板重疊、零 `rotation`/`pcb_used`。<br>&nbsp;&nbsp;2. 驗證 `train_mixed_coco/{train,valid}/`：10 類 COCO categories `1..10`、每張圖必含合法 `"domain"`、train 與 valid 之 `image_id` 零交集、PKU/DsPCBSD+ 雙域張數與框數吻合 manifest、磁碟檔案 100% 存在、PKU 切片母板零洩漏、且 `pku` 圖絕無 `{5..8}` 標註、`dspcbsd` 圖絕無 `{9}` 標註。<br>&nbsp;&nbsp;3. 驗證考場 A（`pku_full_val/` 120 張與 `pku_full_test/` 120 張：影像／XML／COCO JSON／`data.yaml`／`dataset_info.json` 完整且母板正確）。<br>&nbsp;&nbsp;4. 驗證考場 B（`dspcbsd_full_val/` 完整 2,051 張：9 類 COCO categories `1..9`、磁碟影像與 JSON 吻合）。 |
| 6 | **新增** `models/rfdetr_10cls_replay_copper/train.py`<br>⇄ `PCB_Project/models/rfdetr_10cls_replay_copper/train.py` | 實作 **10 類回放微調鎖定訓練引擎**（**不做任何硬體自動偵測或卡數決策**；硬體報表 `inspect_cuda_hardware()` 與單／雙卡 `torchrun` 分派統一收歸環境白名單層 `runtime/ddp_runner.py`）：<br>• `resolve_hardware_training_plan(batch_size, devices, strategy, available_gpus)`：接收環境層傳入之 `devices: int` 與 `strategy: str`，僅驗證合法性並嚴格鎖定 `effective_batch_size = 16`（`batch_size=2` → 1 卡 `grad_accum=8`；2 卡 `grad_accum=4`），若 `devices > available_gpus` 或無法整除 `16` 立即 Fail-Fast。<br>• `Replay10ClsTrainConfig`：鎖定藍圖第六節全部超參數（`train_res=640`, `eval_res=704`, `epochs=25`, `batch_size=2`, `lr=5e-5`, `lr_encoder=1e-4`, `warmup_epochs=1.0`, `weight_decay=1e-4`, `seed=42`, `multi_scale=True`, `expanded_scales=True`, `use_ema=True`, `early_stopping=True`, `patience=5`, `min_delta=0.001`, `early_stop_use_ema=True`）。<br>• `run_10cls_replay_training(cfg)`：<br>&nbsp;&nbsp;1. 呼叫 `models.rfdetr_10cls_replay_copper.preflight` 執行完整急煞驗證。<br>&nbsp;&nbsp;2. 鎖定 `hw_plan`（有效批次 = 16）。<br>&nbsp;&nbsp;3. 載入 9 類起始權重 → `build_warm_start_9_to_10_payload()` → 存 `_warm_start_10cls_base_pid<pid>.pth`。<br>&nbsp;&nbsp;4. 建置 `RFDETRModelModule` → `attach_morph_fusion_adapter()` 並 `strict=True` 載入 `morph_sd` → `install_partial_label_criterion()` 掛載部分標註遮罩損失 → 斷言 DINOv2 主幹凍結、LoRA 與 `morph_adapter` 可訓練。<br>&nbsp;&nbsp;5. `build_trainer(train_config, model_config, **hw_plan["trainer_kwargs"])` + `trainer.fit(module, datamodule)`。<br>&nbsp;&nbsp;6. 訓練完畢**先釋放訓練物件與顯存**（`del trainer, module, datamodule; gc.collect(); torch.cuda.empty_cache()`），僅在 Rank 0 繪製繁體中文 `training_curves.png`、匯出 Raw LoRA 與 Merged 10 類權重（`strict=True` 回讀驗證）、寫入 `model_metadata.json`（含 `warm_start_report`、`partial_label_mask`）並即時備份至 `output_save_dir`。 |
| 7 | **新增** `models/rfdetr_10cls_replay_copper/eval_and_demo.py`<br>⇄ `PCB_Project/models/rfdetr_10cls_replay_copper/eval_and_demo.py` | 實作 **雙考場定量評測 ＋ 外部 4 類觸發觀察 ＋ 10 類高解析度 Demo 展示產出**：<br>• `run_exam_a_pku_6cls(...)`：以 `RFDETR10ClsEvalView`（6 類視圖）呼叫原版 `core.evaluator.run_full_image_evaluation()`：<br>&nbsp;&nbsp;- 先於 `pku_full_val`（120 張，整張原圖 `recolor_copper_pil` + 切片合併）做 F1 Sweep 鎖定 `best_conf_pku` → 存 `eval_pku_val/`。<br>&nbsp;&nbsp;- 再以 `fixed_conf=best_conf_pku` 評估 `pku_full_test`（120 張）→ 存 `eval_pku_test/`。<br>• `run_exam_b_dspcbsd_9cls(...)`：以 `RFDETR10ClsEvalView`（9 類視圖）呼叫原版 `core.evaluator.run_full_image_evaluation()`：<br>&nbsp;&nbsp;- 對全部 2,051 張 `dspcbsd_full_val` 以 **`TileConfig(enabled=False)` 不切片、`image_preprocess_fn=None` 不銅色化** 執行完整 9 類評測 → 存 `eval_dspcbsd_val/`。<br>&nbsp;&nbsp;- 自動彙整 `dspcbsd_anti_forgetting_summary.json`（獨立高亮 `HB, CS, CFO, BMFO` 4 個獨有類之 AP50 / AP50:95 / Precision / Recall / F1 供防遺忘對照）。<br>• `run_10cls_demo_and_external4_analysis(...)`：以原生 10 類 `RFDETR10ClsMorphDetector` 搭配 `recolor_copper_pil` + `core.tiling`（IoS-NMS 合併去重）對 `pku_full_test`（120 張）產出：<br>&nbsp;&nbsp;- `demo_outputs/pku_test_10cls_predictions_copper.json`（合併去重後之完整 10 類原圖預測）。<br>&nbsp;&nbsp;- `demo_outputs/external_4cls_triggers.json`（精確統計 `HB / CS / CFO / BMFO` 於 PKU 120 張測試圖上在 `best_conf_pku` 及 `0.10 / 0.25 / 0.50` 門檻下之觸發次數、觸發圖數、信心度分位數與逐圖清單，絕不混入考場 A 6 類誤報扣分）。<br>&nbsp;&nbsp;- `demo_outputs/gallery/*.png`（依 `core.constants.DEFECT_COLOR_MAP` 10 類獨立高辨識度配色＋類別代碼與信心度標籤＋繁體中文圖例，涵蓋 PKU 6 類代表性高清大圖）。<br>&nbsp;&nbsp;- `demo_outputs/external_4cls_cases/*.png`（獨立挑出在 PKU 測試圖上觸發 `HB / CS / CFO / BMFO` 案例之高清標註圖供人工檢閱與 Demo 簡報）。<br>• `run_10cls_dual_exam_and_demo(...)`：串接上述三階段並即時備份全部結果至 `output_save_dir`。 |

---

### C. 新增組長本機專用資料準備腳本：`scripts/`（共 2 份，僅本機，免 GPU／禁訓練，不放入 `PCB_Project/`）

| # | 檔案路徑（僅本機） | 職責與逐項實作內容 |
| :-: | :--- | :--- |
| 1 | **新增** `scripts/download_dspcbsd.py` | 仿 `scripts/download_pku_pcb.py` 設計之 DsPCBSD+ 下載與清洗盤點腳本：<br>• 支援三種輸入來源：`--kaggle-slug`（Kaggle 公開下載或 Kaggle CLI）、`--zip-path <archive.zip>`（本地壓縮檔）、`--yolo-dir <Data_YOLO>`（本地已解壓目錄）。<br>• 自動定位 `Data_YOLO/{images,labels}/{train,val}` 並清洗匯出至 `data/raw_dspcbsd/`。<br>• 嚴格斷言 `train == 8,208` 張、`val == 2,051` 張、所有 YOLO 標註類別 `∈ 0..8`、輸出 `data/raw_dspcbsd/dataset_audit.json`（解析度分佈、9 類影像數與框數、邊界框分位數）。 |
| 2 | **新增** `scripts/prepare_dataset_10cls_replay_copper.py` | 統一 10 類經驗回放資料集建置、防洩漏自檢與打包腳本：<br>• **步驟 1（PKU 693 張 6/2/2 母板切分＋整圖 Otsu 銅色化切片）**：讀取 `data/raw_pku_pcb/`，依 `core.constants.SPLIT_6_2_2_*` 分為 `train(453)` / `val(120)` / `test(120)`；以 `core.copperize.recolor_copper_pil` 整張原圖銅色化後送 `core.tiling`（`640×640, overlap=0.25, bg_tile_ratio=0.15, seed=42`）切出 3,395 train 切片與 1,272 val 切片，類別映射至統一 10 類（`1:SH, 2:SP, 3:SC, 4:OP, 5:MB, 10:MH`），檔名前綴 `pku__`，每張標記 `"domain": "pku"` 與 `"board_id"`。<br>• **步驟 2（DsPCBSD+ 1:1 類別均衡分層回放抽樣，原圖不銅色化）**：讀取 `data/raw_dspcbsd/`，以 `seed=42` 執行多標籤類別均衡分層抽樣（`train` 8,208 → 3,400 張；`val` 2,051 → 600 張），演算法依「最稀少類別優先填滿配額（特別保障 `HB, CS, CFO, BMFO` 4 個獨有類皆充分覆蓋）」抽樣並記錄抽樣前後逐類統計；維持原圖 RGB（絕不銅色化），檔名前綴 `dspcbsd__`，類別對應 `1..9`，每張標記 `"domain": "dspcbsd"`。<br>• **步驟 3（合併統一 10 類混合 COCO）**：輸出 `data/prepared_10cls_replay_copper/train_mixed_coco/{train,valid}/`（`train` ~6,795 張 `image_id` 自 `1` 起；`valid` 1,872 張 `image_id` 自 `1_000_001` 起，徹底零衝突）。<br>• **步驟 4（輸出雙考場評測集）**：<br>&nbsp;&nbsp;- 考場 A：`pku_full_val/`（120 張原始 RGB 原圖 + VOC XML + 6 類 COCO GT + `data.yaml` + `dataset_info.json`）與 `pku_full_test/`（120 張原始 RGB 原圖）。<br>&nbsp;&nbsp;- 考場 B：`dspcbsd_full_val/`（全部 2,051 張原始 RGB 原圖 + YOLO `.txt` + 9 類 COCO GT + `data.yaml` + `dataset_info.json`）。<br>• **步驟 5（Manifest 與打包）**：輸出 `split_manifest_10cls_replay_copper.json`（同步至 `data/splits/` 與 `data/prepared_10cls_replay_copper/`），內含完整零洩漏與抽樣統計；執行完自動呼叫 `models.rfdetr_10cls_replay_copper.preflight.check_10cls_replay_dataset_integrity()` 自檢；支援 `--pack-zip PCB_Project/data/pcb_10cls_replay_copper_dataset.zip` 一鍵打包。 |

---

### D. 新增跨平台實驗 Notebook（共 1 組，雙邊同步）

| # | 檔案路徑（雙邊同步） | 結構與逐格設計 |
| :-: | :--- | :--- |
| 1 | **新增** `PCB_Project/PCB_統一10類_回放微調.ipynb`<br>⇄ `notebooks/PCB_統一10類_回放微調.ipynb` | 嚴格沿用「環境層白名單（步驟 1～2）與鎖定核心（步驟 3～5）物理分離」5 步驟設計：<br>• **頂部 Markdown**：協作除錯規範指引（對齊 `AI_DEBUG_RULES.md`）、明確標示 **優先推薦 Kaggle `GPU T4 x2`（嚴禁選 TPU）**，亦支援 Colab `T4` / 本機 NVIDIA GPU。<br>• **步驟 1（環境層白名單）**：<br>&nbsp;&nbsp;- 精準區分 `kaggle` / `colab` / `local`（不以 `/kaggle/input` 誤判）。<br>&nbsp;&nbsp;- 偵測實際 CUDA GPU 張數與型號；**預設自動加速規則**（`NUM_DEVICES_OVERRIDE = None`）：`gpu_count >= 2` 自動由 `runtime/ddp_runner.py` 以正規 `torchrun` 啟動雙卡原生 `strategy="ddp"`（並自動設定 `NCCL_P2P_DISABLE=1`）；單卡自動直跑 `devices=1, strategy="auto"`；並提供 `NUM_DEVICES_OVERRIDE = 1` 手動降單卡救場。<br>&nbsp;&nbsp;- `NUM_WORKERS = 0 if os.name == "nt" else 2`。<br>&nbsp;&nbsp;- 自動定位 `PCB_Project/`，**精準比對 `ZipFile.namelist()` 含 `split_manifest_10cls_replay_copper.json`** 後才解壓至高速暫存區（Kaggle `/tmp/pcb_work`、Colab `/content/pcb_work`、本機 `_local_work`），並將持久輸出指向 `OUTPUT_SAVE_DIR`（`outputs/pcb10_rfdetrl_morph_lora_replay_copper`）。<br>• **步驟 2（環境層白名單）**：保留平台原生 CUDA PyTorch，安裝鎖定版本 `rfdetr[train,lora]==1.8.3`、`supervision==0.29.1`、`pycocotools>=2.0.7`、`peft`、`pandas>=2.2.0`、`pyyaml>=6.0`、`tqdm>=4.66.0`、`huggingface_hub`；Linux 環境自動裝 `fonts-noto-cjk` 並呼叫 `core.plot_utils.configure_cjk_font()`。<br>• **步驟 3（鎖定核心訓練）**：呼叫 `run_10cls_replay_training(Replay10ClsTrainConfig(...))`。<br>• **步驟 4（雙考場評測 ＋ Demo 視覺化展示）**：呼叫 `run_10cls_dual_exam_and_demo(...)`，一次完成考場 A（`pku_full_val` 鎖門檻 → `pku_full_test` 6 類評測）、考場 B（`dspcbsd_full_val` 2,051 張 9 類防遺忘評測）、外部 4 類觸發統計與高解析度 10 類 Demo 展示圖渲染。<br>• **步驟 5（最終產出驗收）**：Fail-Fast 檢查權重（Raw / Merged）、`model_metadata.json`、`metrics.csv`、`training_curves.png`、`eval_pku_val/`、`eval_pku_test/`、`eval_dspcbsd_val/`、`demo_outputs/`（含 `external_4cls_triggers.json` 與展示圖）皆已安全存檔並印出雙考場核心數據摘要。 |

---

### E. 現有文件與（選配）步驟 1 環境層防碰撞微調區

| # | 檔案路徑 | 確切修改點 |
| :-: | :--- | :--- |
| 1 | `README.md` | • 第一節目錄樹：補上 `models/rfdetr_10cls_replay_copper/`、`scripts/download_dspcbsd.py`、`scripts/prepare_dataset_10cls_replay_copper.py`、`notebooks/PCB_統一10類_回放微調.ipynb`。<br>• 第二節 `PCB_Project/` 目錄樹：補上 `PCB_統一10類_回放微調.ipynb`、`models/rfdetr_10cls_replay_copper/`、`data/pcb_10cls_replay_copper_dataset.zip` 與 `outputs/pcb10_rfdetrl_morph_lora_replay_copper/`。<br>• 第三節平台表格：補充 Kaggle 推薦 `GPU T4 x2`（雙卡 DDP 自動加速，嚴禁選 TPU）。 |
| 2 | `PCB_Project/README.md` | • 第一節實驗總表：新增「實驗 4：`PCB_統一10類_回放微調.ipynb`」（統一 10 類、9→10 無損 Warm-start、1:1 回放、Otsu 銅色化、部分標註遮罩、雙考場＋Demo）。<br>• 第二節目錄樹與流程：補上 `models/rfdetr_10cls_replay_copper/`、`data/pcb_10cls_replay_copper_dataset.zip` 與 `outputs/pcb10_rfdetrl_morph_lora_replay_copper/`。<br>• 第三節資料集與避坑：補上 10 類資料包 5 大子目錄說明（強調 `train_mixed_coco` 內 PKU 已銅色化、DsPCBSD+ 維持原圖；考場 A 線上銅色化＋切片、考場 B 不銅色化不切片）。 |
| 3 | `AI_DEBUG_RULES.md`<br>⇄ `PCB_Project/AI_DEBUG_RULES.md` | • 第一節環境白名單：補充 `NUM_DEVICES_OVERRIDE`（多卡預設自動啟用雙卡 DDP、單卡救場方式）與「嚴禁選 Kaggle TPU」。<br>• 第二節全面鎖定紅線：將 `models/rfdetr_10cls_replay_copper/`、9→10 無損 Warm-start、1:1 經驗回放抽樣、Partial-Label Loss Masking 與雙考場評測口徑納入鎖定清單。 |
| 4 | *(選配建議，僅改步驟 1 環境層)*<br>`PCB_Project/` 與 `notebooks/` 既有實驗 1/2/3 `.ipynb`（共 4 份） | 僅調整步驟 1 掃描 `data/*.zip` 的 5 行邏輯：由 `data_zip = zip_files[0]` 升級為檢查 `ZipFile(zp).namelist()` 是否含各自的 `REQUIRED_MANIFEST_NAME`，徹底避免 `PCB_Project/data/` 同時存放 `pku_6cls_6_2_2_dataset.zip` 與 `pcb_10cls_replay_copper_dataset.zip` 時發生字母序誤選。**步驟 3～5 與所有實驗設定完全不動。** |

---

## 四、施工後強制自動化驗收清單（全部於本機免 GPU / 合成張量驗證，10 項全過才結案）

使用本機 Python（`C:\Users\User\AppData\Local\Programs\Python\Python312\python.exe`）執行以下 **10 項自動化驗收**：

1. **`core/` 與既有模型 0 改動雜湊驗證**：核對 `core/*.py`、`models/base.py`、`models/rfdetr_6cls_finetune/*.py`、`models/rfdetr_9cls_zeroshot/*.py` 之 SHA-256 與施工前 100% 完全相同。
2. **全專案語法與 Notebook AST 驗證**：所有新增／修改 `.py` 通過 `py_compile`；所有 `.ipynb` 通過 `json.loads` 與每個 Code Cell `ast.parse`。
3. **Partial-Label Loss Masking 精確梯度歸零測試**：
   - 分別測試 `ia_bce_loss=True`（`RFDETRLarge` 預設）與 `ia_bce_loss=False`（標準 `sigmoid_focal_loss`）。
   - 驗證 `domain="pku"` 影像之未標註類 `{5,6,7,8}` 梯度最大值嚴格 `== 0.0`，有標註類 `{0,1,2,3,4,9}` 梯度非零。
   - 驗證 `domain="dspcbsd"` 影像之未標註類 `{9}` 梯度最大值嚴格 `== 0.0`，有標註類 `{0..8}` 梯度非零。
   - 驗證正樣本匹配位置梯度與原版 `SetCriterion` 誤差 `< 1e-6`，且缺失 `image_id` 時正確 Fail-Fast。
4. **9→10 無損 Warm-start 合成張量測試**：
   - 驗證 `0..8` 類別與末位背景槽（`dst[10] ← src[9]`）逐元素誤差 `== 0.0`。
   - 驗證新增類別 `9:MH` 保留 RF-DETR 預設初始化（未遭覆寫）。
   - 驗證 `morph_adapter` 權重 `strict=True` 完整抽出；缺少 `morph_adapter` 或傳入 Raw LoRA 時正確 Fail-Fast。
5. **多進程 DDP 序列化與 EMA Buffer 安全測試**：
   - 驗證掛載 `MorphFeatureFusionAdapter` 與 `PartialLabelSetCriterion` 後可通過 `pickle.dumps` / `pickle.loads`。
   - 驗證 `PartialLabelSetCriterion.named_buffers()` 不含任何整數 `persistent=True` buffer（完全相容 `AveragedModel(use_buffers=True)`）。
6. **硬體規劃與有效批次鎖定測試**：
   - 驗證單卡（`2×8×1=16`）、雙卡自動 DDP（`2×4×2=16`, `strategy="ddp"`）、雙卡手動覆寫降單卡（`override=1`）、指定卡數超過可用 GPU 數（Fail-Fast）、無法整除 `16`（Fail-Fast）全部正確。
7. **`RFDETR10ClsEvalView` 雙考場離線閉環煙霧測試**：
   - 以 Mock 10 類偵測器串接原版 `core/evaluator.py`：
     - 考場 A：驗證 10→6 類別投影、Otsu 銅色化、切片合併與固定門檻評測全通，且外部 4 類不計入 6 類誤報。
     - 考場 B：驗證 10→9 類別投影、`TileConfig(enabled=False)` 不切片、`image_preprocess_fn=None` 不銅色化全通。
8. **10 類 Demo 渲染與外部 4 類觸發統計離線測試**：
   - 驗證合成高清測試圖可正常產出 `pku_test_10cls_predictions_copper.json`、`external_4cls_triggers.json`、高解析度 10 類標註展示圖（含繁體中文圖例）與外部 4 類案例圖。
9. **多域資料準備與 Preflight 驗證**（待組長提供或下載 DsPCBSD+ 後執行）：
   - 執行 `scripts/download_dspcbsd.py` 與 `scripts/prepare_dataset_10cls_replay_copper.py` → 跑通 `models/rfdetr_10cls_replay_copper/preflight.py` 全部斷言（含負面測試：篡改 `domain` 或注入母板洩漏必須 Fail-Fast）。
10. **雙邊位元組 100% 同步與零快取檢查**：
    - `PCB/models/rfdetr_10cls_replay_copper/*.py` ⇄ `PCB_Project/models/rfdetr_10cls_replay_copper/*.py`
    - `PCB/notebooks/PCB_統一10類_回放微調.ipynb` ⇄ `PCB_Project/PCB_統一10類_回放微調.ipynb`
    - `PCB/AI_DEBUG_RULES.md` ⇄ `PCB_Project/AI_DEBUG_RULES.md`
    - `PCB_Project/` 內零 `__pycache__`。

---

## 五、已拍板之施工決策紀錄

1. **DsPCBSD+ 原始資料來源（已定案）**：
   - Kaggle Dataset Slug 鎖定為 **`enisteper1/dataset-of-pcb-surface-defects-dspcbsd`**（`https://www.kaggle.com/datasets/enisteper1/dataset-of-pcb-surface-defects-dspcbsd`）；`scripts/download_dspcbsd.py` 預設從此端點下載，同時保留 `--zip-path` 與 `--yolo-dir` 備援匯入模式。
2. **既有實驗 1/2/3 Notebook 步驟 1 精準挑 `.zip`（已定案）**：
   - 一併升級既有實驗 1/2/3 `.ipynb`（僅改步驟 1 環境層白名單）：掃描 `data/*.zip` 時檢查 `ZipFile(zp).namelist()` 是否包含各自的 `REQUIRED_MANIFEST_NAME`，徹底消除 `PCB_Project/data/` 多壓縮包並存之字母序碰撞風險。
3. **考場 A（PKU 6 類評測目錄）類別順序（已定案）**：
   - 考場 A 的 `pku_full_val/` 與 `pku_full_test/` 嚴格沿用與實驗 2/3 完全相同的 6 類代碼順序 `["MH", "MB", "OC", "SH", "SP", "SC"]`（由 `RFDETR10ClsEvalView` 自動執行 10→6 投影並將外部 4 類隔離記錄）；模型本體、權重與 10 類 Demo 展示嚴格採用統一 10 類順序 `["SH", "SP", "SC", "OP", "MB", "HB", "CS", "CFO", "BMFO", "MH"]`。
4. **跨平台每 Epoch 防斷線備份與自動續訓分層（增補定案）**：
   - 獨立建立環境白名單層 **`runtime/checkpoint_sync.py`**（同步至 `PCB_Project/runtime/`，列入 `AI_DEBUG_RULES.md` 第一節白名單，不汙染鎖定之 `core/`，亦能滿足 Kaggle 雙卡 `spawn` DDP 頂層類別 `pickle` 要求）。
   - 各模型 `train.py` 採依賴注入開出選填插槽 `extra_callbacks` 與 `resume_ckpt_path`（不反向 `import runtime`）；所有訓練 `.ipynb` 步驟 1 提供 `AUTO_RESUME`、`SYNC_LAST_CKPT`、`RESUME_CKPT_OVERRIDE` 三開關，Colab / Kaggle / 本機三平台通用。
