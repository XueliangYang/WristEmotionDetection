# WristEmotionDetection v7 v2 Package

This folder contains the v2 prediction and training assets used by the current
WristEmotionDetection v7 pipeline.

## What Is Included

- `scripts/process_participant_data_v7_v2.py`: preprocess participant folders.
- `scripts/process_and_predict_v7_v2.py`: run window-level and per-sample prediction.
- `scripts/post_label_process_v7_v2.py`: merge predictions back into withDatetime files.
- `scripts/merge_participant_data_v7_v2.py`: aggregate labeled participant outputs.
- `scripts/predict_Brooklyn.sbatch`: HPC end-to-end Brooklyn prediction job.
- `scripts/predict_Manhattan.sbatch`: HPC end-to-end Manhattan prediction job.
- `scripts/train_v7_v2.py`: 5-fold v2 training script.
- `scripts/train_v7_tuning_v2.py`: v2 Optuna tuning script.
- `models/wrist_model_v7_v2.py`: v2 model definition.
- `models/wrist_data_loader_v7_v2.py`: v2 WESAD data loader.
- `models/v7_cv/fold_*_best_state.pth`: 5-fold ensemble state dicts used for prediction.
- `models/scaler_v7_9a964bb8b5.pkl`: scaler used by the current prediction sbatch files.
- `docs/tuning_results_v7_v2_latest.json`: latest recorded v2 tuning summary.

## Current Prediction Path

The current deployment-style prediction jobs use the v2 ensemble:

```bash
python -u process_participant_data_v7_v2.py --participants_dir <ParticipantData>
python -u process_and_predict_v7_v2.py \
  --participants_dir <ParticipantData> \
  --scaler_path <scaler_v7_9a964bb8b5.pkl path> \
  --assign center
python -u post_label_process_v7_v2.py --participants_dir <ParticipantData>
python -u merge_participant_data_v7_v2.py --participants_dir <ParticipantData> --output <merged.csv>
```

The provided `predict_Brooklyn.sbatch` and `predict_Manhattan.sbatch` already
encode this sequence for the HPC environment. Update `PROJECT_DIR`,
`PARTICIPANTS_DIR`, and `MERGED_OUT` near the top of each sbatch file if the
project or data is placed somewhere else.

If `--model_paths` is not provided, `process_and_predict_v7_v2.py` automatically
uses `models/v7_cv/fold_1_best_state.pth` through `fold_5_best_state.pth`.

## Notes

- The v2 latest tuning record reports best mean macro-F1 around `0.62465`.
- The prediction pipeline uses the 5-fold ensemble under `models/v7_cv/`.
- `--assign center` produces sparse center-point labels; use `--assign vote` or
  `--assign full` if dense per-row labels are needed.
- The package intentionally excludes cache files, logs, and Optuna databases.
- Full training checkpoints are not included; the prediction-ready state dicts
  are included instead to keep the repository smaller.
