# Code

Training and evaluation code for the UCF101 RGB + pose project.

## Layout

```text
JointRGB-Pose/
├── config/          class list, config and official split lists
├── data/            UCF101 dataset helpers
├── models/          RGB encoder, pose encoder, BiLSTM and fusion models
├── preprocessing/   split creation, frame/pose extraction, feature cache
├── training/        trainer, evaluation, checkpointing, explainability, export
├── inference/       model loader, predictor and video helpers
├── utils/           config, metrics, plots, logging and video helpers
└── requirements.txt

final_pilot/
├── train_pilot.py
├── ucf101_official_eval.py
└── ucf101_official_benchmark.py
```

`yolov8n-pose.pt` is kept in `JointRGB-Pose/` so the pose preprocessing step can
run without an extra download.

## Environment

Python 3.11 is recommended. Install the training dependencies:

```powershell
python -m pip install -r 04_Code/JointRGB-Pose/requirements.txt
```

The original runs used a Tesla T4 on Google Colab. A CUDA GPU is strongly
recommended for training. CPU inference works, but full training is not practical
on CPU.

## Expected workspace

The pilot scripts were written for the original workspace layout:

```text
workspace/
├── data/
│   └── processed_32f_256/
│       ├── split_1/{train,validation,test}.csv
│       ├── split_2/{train,validation,test}.csv
│       └── split_3/{train,validation,test}.csv
├── config/
│   └── official_splits/
└── outputs/
    └── pilots/r2plus1d_18/
```

The official split lists are in
`04_Code/JointRGB-Pose/config/official_splits/`. The processed manifests are not
included because they depend on where the UCF101 videos are stored. Recreate
them with the scripts in `04_Code/JointRGB-Pose/preprocessing/`, or point the
commands below at your own manifests.

## Train the final RGB model

```powershell
python 04_Code/final_pilot/train_pilot.py `
  --train-manifest /path/to/processed_32f_256/split_1/train.csv `
  --val-manifest /path/to/processed_32f_256/split_1/validation.csv `
  --path-column source_path --label-column label `
  --video-root /path/to/UCF-101 `
  --output-dir /path/to/new_run/split_1 `
  --head-epochs 2 --upper-epochs 2
```

The final recipe uses 16-frame clips at 15 fps, 112 × 112 input, batch 8, SGD
momentum 0.9, a 1e-2 learning rate for the head and 1e-3 for the upper layers
and backbone, weight decay 1e-4 and AMP. The first two epochs train the head;
the last two also unfreeze `layer4`.

## Evaluate on the official test list

Run this on **Linux, WSL or Colab**. The script imports `fcntl`, which is not
available on native Windows.

```bash
python 04_Code/final_pilot/ucf101_official_eval.py \
  --split 1 \
  --project-root /path/to/workspace \
  --pilot-dir /path/to/workspace/outputs/pilots/r2plus1d_18
```

Results are written to:

```text
<pilot-dir>/official_test/split_N/
├── test_predictions.csv
├── test_metrics.json
└── eval.log
```

## Run the full benchmark

```bash
python 04_Code/final_pilot/ucf101_official_benchmark.py \
  --project-root /path/to/workspace \
  --pilot-dir /path/to/workspace/outputs/pilots/r2plus1d_18
```

This reuses split 1 if it is complete, gates splits 2 and 3 on the split-1 score,
and writes the overall metrics. Run it on Linux, WSL or Colab.

## Saved results

You do not need to retrain to inspect the project. The final predictions, logs
and metrics are in `03_Results/`. The report is in `01_Report/FINAL_REPORT.md`.
