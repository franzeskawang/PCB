# Experiment Comparison

Status is based on files currently present in the workspace. The input/code column checks notebook dependencies, dataset archives and shared warm-start weights. A missing run-specific output is recorded as not run or not found; it is not downloaded from a source that does not publish that run's output.

| Task | Notebook | Variant | Code and input files | Run weights and results |
|---|---|---|---|---|
| PKU 6-class | `PCB_6cls_rgb.ipynb` | Raw RGB | Present: notebook, 6-class PKU ZIP, model code and shared warm-start weights | Present: trained weights, metrics, validation and test results |
| PKU 6-class | `PCB_6cls_copper.ipynb` | Otsu copper | Present: notebook, 6-class PKU ZIP, model code and shared warm-start weights | Present: trained weights, metrics, validation and test results |
| PKU 6-class | `PCB_6cls_copper_padkeep.ipynb` | Copper with pad color kept | Present: notebook, 6-class PKU ZIP, shared 6-class model and padkeep preprocessing | No run-specific trained weights or evaluation outputs found; treat as not run |
| Unified 10-class | `PCB_10cls_copper.ipynb` | Otsu copper plus replay finetuning | Present: notebook, 10-class replay ZIP, model code and shared warm-start weights | Present: trained weights, training metrics, PKU and DsPCBSD+ evaluation results |
| Unified 10-class | `PCB_10cls_rgb_coloraug.ipynb` | Raw RGB plus strong color-domain randomization | Present: notebook and dedicated 7-file model code; the raw-RGB replay ZIP is present locally | Drive has regular/EMA checkpoints, `last.ckpt` and metrics; final merged weights and evaluation outputs are absent (partial run) |
| Unified 10-class | `PCB_10cls_copper_padkeep.ipynb` | Copper with pad color kept | Present: notebook, 10-class replay ZIP, copper/padkeep model code and shared warm-start weights | No run-specific trained weights or evaluation outputs found; treat as not run |
| Unified 10-class | `PCB_10cls_merge_ablation_copper.ipynb` | IoS-NMS vs WBF | Present: notebook, evaluation code and shared 10-class copper weights | Present: both strategy evaluation outputs and comparison CSVs; no retraining required |

## Current gaps

- Both padkeep training notebooks have their required code and input files. Their missing run-specific weights and results match the current not-run state.
- Shared model weights, scripts and run outputs for 6-class RGB, 6-class copper, 10-class copper and the 10-class merge ablation are present. The RGB color-randomization variant has partial checkpoints and metrics, but no finalized evaluation package.
- Archived 5-class experiments and their dedicated assets are under `legacy/`; they are excluded from the active comparison. Only the Exp 1 zero-shot notebook and its model module are also included in the portable bundle.
