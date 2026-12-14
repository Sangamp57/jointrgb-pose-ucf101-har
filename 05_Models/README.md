# Models

Only the **best** checkpoints for the reported results are kept. `latest.pt`
files, duplicate copies and the original 8-part archive were removed after
extraction.

The `.pt` weight files are **not stored in Git** because the full set is about
2.3 GB. All 15 checkpoints are attached to the
[`v1.0-models` release](https://github.com/Sangamp57/jointrgb-pose-ucf101-har/releases/tag/v1.0-models).
This folder in Git contains the manifest, this README and the small JSON
sidecars.

## Inventory

| Folder | Splits | Checkpoint size | Role |
|---|---:|---:|---|
| `rgb_baseline/` | 1–3 | 169.0 MB each | Original ResNet-18 + BiLSTM RGB |
| `pose_baseline/` | 1–3 | 36.7 MB each | Original YOLOv8 pose + BiLSTM |
| `fusion_concat/` | 1–3 | 208.5 MB each | Original concatenation fusion |
| `fusion_attention/` | 1–3 | 241.6 MB each | Original attention fusion |
| `final_r2plus1d_18/` | 1–3 | 119.8 MB each | Final Kinetics-400 pretrained R(2+1)D-18 |

15 checkpoints, about **2.3 GB**. `manifest.json` records the source archive,
source entry, size and SHA-256 for every checkpoint. The pose split-1 sidecar
`pose_baseline/split_1/best.pt.json` is included because the pose loader needs it.

## Distribution

Release assets are named with double underscores, for example:

```text
final_r2plus1d_18__split_1__best.pt
pose_baseline__split_1__best.pt
pose_baseline__split_1__best.pt.json
```

Restore them as normal folder paths:

```text
05_Models/final_r2plus1d_18/split_1/best.pt
05_Models/pose_baseline/split_1/best.pt
05_Models/pose_baseline/split_1/best.pt.json
```

The website needs only:

```text
final_r2plus1d_18/split_1/best.pt
pose_baseline/split_1/best.pt
pose_baseline/split_1/best.pt.json
```

The other 13 checkpoints are for reproducing the original and fusion experiments;
they are not needed to run the final demo.

## Which checkpoint does what

- The **website** uses `final_r2plus1d_18/split_1/best.pt` and
  `pose_baseline/split_1/best.pt`.
- The **final headline** is the three-split mean: 91.91% RGB, 92.04% RGB + pose.
- The split-1 checkpoint itself scores 91.81% RGB and 91.86% with pose fusion.
- The **pose-only** model is 44.17% top-1. It is only the 10% fusion signal.

## Load the final RGB checkpoint

```python
import torch
from torchvision.models.video import r2plus1d_18

ckpt = torch.load(
    "05_Models/final_r2plus1d_18/split_1/best.pt",
    map_location="cpu",
    weights_only=False,
)
model = r2plus1d_18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 101)
model.load_state_dict(ckpt["model"])
model.eval()

print("epoch:", ckpt["epoch"])
print("validation top-1:", ckpt["val_top1"])
```

The checkpoint contains its training config and label index. Input preprocessing
is 16 frames at 15 fps, 112 × 112, with the Kinetics-400 normalization used by
`torchvision.models.video.R2Plus1D_18_Weights.KINETICS400_V1.transforms()`.

## Load the pose checkpoint

The website does this automatically through `07_WebDemo/inference/model_loader.py`
and `ActivityPredictor`. The pose checkpoint expects the sidecar JSON and the
UCF101 class order in `07_WebDemo/config/classes.json`.

## Why only best checkpoints?

The `latest.pt` files are resume points, not the selected models. The reported
metrics use the validation-selected `best.pt` for each split. Removing the
resume copies saved several gigabytes without losing any result.
