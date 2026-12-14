# JointRGB-Pose UCF101

RGB and pose fusion for human action recognition on UCF101.

The final model is a Kinetics-400 pretrained R(2+1)D-18 RGB classifier. A
YOLOv8n-pose + BiLSTM model supplies a second opinion, and the two are combined
with a fixed 90/10 late-fusion rule that reranks only the five RGB candidates.

This repository contains the training/evaluation code, saved results, figures,
report, notebook and the upload-only FastAPI demo. It does **not** contain the
UCF101 videos, the presentation slides or the 2.3 GB checkpoint archive.

## Results

Three official UCF101 test splits (3,783 + 3,734 + 3,696 videos):

| Model | Mean top-1 | Mean top-5 |
|---|---:|---:|
| Original RGB (ResNet-18 + BiLSTM) | 55.20% | 77.83% |
| Pose only (YOLOv8n-pose + BiLSTM) | 44.17% | 74.88% |
| Concatenation fusion | 46.57% | 73.58% |
| Attention fusion | 38.10% | 68.55% |
| **Pretrained R(2+1)D-18 RGB** | **91.91%** | **99.09%** |
| **RGB + pose late fusion** | **92.04%** | **99.09%** |

The pose gain is **+0.13 percentage points**. It is small but statistically
detectable: on the same 11,213 test videos, fusion corrected 15 RGB errors and
introduced 1. An exact McNemar test gives **p = 0.00052**, and a split-stratified
paired bootstrap gives a 95% CI of **+0.062 to +0.197 pp**.

Top-5 does not change because the fusion rule only reranks the five RGB
candidates; it never adds a new class.

## How the model works

```mermaid
flowchart LR
    V["Input video"] --> R["RGB clips<br/>3 × 16 frames<br/>112 × 112"]
    V --> P["32 sampled frames"]

    R --> RGB["R(2+1)D-18<br/>Kinetics-400"]
    RGB --> RP["RGB probabilities<br/>101 classes"]

    P --> Y["YOLOv8n-pose<br/>17 keypoints"]
    Y --> PE["Pose encoder<br/>MLP + BiLSTM + attention"]
    PE --> PP["Pose probabilities<br/>101 classes"]

    RP --> F["Late fusion<br/>0.9 RGB + 0.1 pose<br/>rerank RGB top-5"]
    PP --> F
    F --> OUT["Top-5 prediction"]
```

The RGB and pose branches are trained independently. There is no shared feature
layer and no joint fusion network. For each RGB candidate `c`:

```text
score(c) = 0.9 × P_RGB(c) + 0.1 × P_pose(c)
```

If `c` is outside the pose model's top-5, its pose contribution is zero.

## Demo flow

```mermaid
flowchart TD
    A["Upload video or image"] --> B{"Media type"}
    B -->|Video| C["3 evenly spaced 16-frame clips"]
    B -->|Image| D["Repeat one still into 16 frames"]
    C --> E["RGB + pose inference"]
    D --> E
    E --> F["90/10 late fusion"]
    F --> G["Top-5 + annotated media"]
```

Video mode follows the benchmark recipe. Image mode is an **exploratory
single-frame check**, not the video benchmark.

## Repository layout

```text
.
├── 01_Report/              main written report
├── 02_Notebook/            cleaned final notebook
├── 03_Results/             saved metrics, predictions, logs and histories
├── 04_Code/                training, evaluation and model code
├── 05_Models/              checkpoint manifest and download notes
├── 06_Figures/             report figures, qualitative frames and screenshots
├── 07_WebDemo/             upload-only FastAPI website
├── .dockerignore
├── .gitignore
└── README.md
```

The checkpoint files are **not stored in Git**. All 15 are attached to the
[`v1.0-models` release](https://github.com/Sangamp57/jointrgb-pose-ucf101-har/releases/tag/v1.0-models).
Release assets use the pattern `<model>__split_N__best.pt`; restore them as
`05_Models/<model>/split_N/best.pt`. The pose JSON sidecar is in the same release.

## What you need

### For the website

- Python 3.11, or Docker
- The three checkpoint files listed below
- `07_WebDemo/yolov8n-pose.pt` (already included)

### For retraining

- UCF101 videos, placed outside this repository
- Processed train/validation/test manifests for each split
- A CUDA GPU; the original runs used a Tesla T4 on Colab
- The requirements in `04_Code/JointRGB-Pose/requirements.txt`

## Run the demo

### 1. Get the checkpoints

Download the required assets from the
[`v1.0-models` release](https://github.com/Sangamp57/jointrgb-pose-ucf101-har/releases/tag/v1.0-models)
and restore the double-underscore names as normal folder paths. You need these
three files for the demo:

```text
05_Models/final_r2plus1d_18/split_1/best.pt
05_Models/pose_baseline/split_1/best.pt
05_Models/pose_baseline/split_1/best.pt.json
```

The JSON sidecar is required by the pose loader. The full checkpoint set is
about 2.3 GB; the demo only needs the three files above.

### 2. Run with Docker

From the repository root:

```powershell
docker build -f 07_WebDemo/Dockerfile -t jointrgb-pose-demo .
docker run --rm -p 7860:7860 jointrgb-pose-demo
```

Open <http://localhost:7860>.

### 3. Run locally

```powershell
cd 07_WebDemo
python -m pip install -r requirements_web.txt
uvicorn app_web:app --host 0.0.0.0 --port 7860
```

When running from `07_WebDemo`, the app looks for the checkpoints in
`../05_Models`.

## Train and evaluate

The saved results are already in `03_Results/`. Retraining is optional.

The final pilot scripts expect the original workspace layout:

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

Train one split:

```powershell
python 04_Code/final_pilot/train_pilot.py `
  --train-manifest /path/to/processed_32f_256/split_1/train.csv `
  --val-manifest /path/to/processed_32f_256/split_1/validation.csv `
  --path-column source_path --label-column label `
  --video-root /path/to/UCF-101 `
  --output-dir /path/to/new_run/split_1 `
  --head-epochs 2 --upper-epochs 2
```

Evaluate the official test list:

```powershell
python 04_Code/final_pilot/ucf101_official_eval.py `
  --split 1 `
  --project-root /path/to/workspace `
  --pilot-dir /path/to/workspace/outputs/pilots/r2plus1d_18
```

**Platform note:** `ucf101_official_eval.py` and
`ucf101_official_benchmark.py` import `fcntl`, so they run on **Linux, WSL or
Colab**, not native Windows. The website and `train_pilot.py` do not have that
restriction.

Full training details and commands are in
[`04_Code/README.md`](04_Code/README.md).

## What is in `03_Results`

- `final_metrics/` — final model comparison, per-class metrics, confusion
  matrices and `fusion_significance.json`
- `outputs/full_benchmark/` — six-model comparison and RGB/pose predictions
- `outputs/pilots/r2plus1d_18/` — final four-epoch histories, logs and official
  test predictions
- `outputs/runs/` — original four models' 30-epoch histories, configs and summaries
- `outputs/evaluation/` — original model test predictions and metrics
- `outputs/explain/` — baseline attention-fusion Grad-CAM and t-SNE outputs

Some saved prediction CSVs keep the original Colab `/content/drive/...` paths as
provenance. They are not used by the demo.

## Figures and report

- Written report: [`01_Report/FINAL_REPORT.md`](01_Report/FINAL_REPORT.md)
- Figures: [`06_Figures/`](06_Figures/)
- Figure guide: [`06_Figures/README.md`](06_Figures/README.md)
- Notebook: [`02_Notebook/Test_deep_learning_FINAL.ipynb`](02_Notebook/Test_deep_learning_FINAL.ipynb)

## Notes and limitations

- Closed-set UCF101 only. The model always returns one of 101 classes.
- The pose gain is small; the 90/10 weight was fixed before evaluation and was not
  tuned.
- No independent leakage audit was performed. The saved protocol is documented,
  not audited.
- Only one final-model Grad-CAM and an 8-class t-SNE subset are available.
- External validation is limited. One external cricket clip failed:
  RGB top-1 FrisbeeCatch 71.5%, fusion 0.643, CricketShot fifth at 0.016. That is
  one failure case, not an external accuracy estimate.
- No per-epoch test curves exist; only final test metrics were saved.

## Credits

Built with PyTorch, torchvision, Ultralytics YOLOv8, FastAPI, OpenCV and
scikit-learn. UCF101, Kinetics-400 and the pretrained backbones are external
components with their own licenses.
