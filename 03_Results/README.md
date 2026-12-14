# Results

Everything here comes from the saved runs. No model was retrained for this
folder.

## Open first

| File | What it contains |
|---|---|
| `final_metrics/final_model_comparison.csv` | Final per-split and mean metrics for all six approaches |
| `final_metrics/fusion_significance.json` | Paired McNemar test and bootstrap CI for the pose gain |
| `outputs/full_benchmark/rgb_pose_predictions.csv` | Per-video RGB, pose and fusion predictions |
| `outputs/pilots/r2plus1d_18/split_*/summary.json` | Final four-epoch histories |
| `outputs/runs/*/split_*/training_history.csv` | Original 30-epoch histories |
| `outputs/explain/fusion_attention/split_1/` | Baseline Grad-CAM and t-SNE outputs |

## Final numbers

| Model | Mean top-1 | Mean top-5 |
|---|---:|---:|
| Original RGB | 55.20% | 77.83% |
| Pose only | 44.17% | 74.88% |
| Concatenation fusion | 46.57% | 73.58% |
| Attention fusion | 38.10% | 68.55% |
| Pretrained R(2+1)D-18 RGB | 91.91% | 99.09% |
| RGB + pose late fusion | 92.04% | 99.09% |

The three official test splits contain 3,783, 3,734 and 3,696 videos. The mean
gives each split equal weight.

The pose gain is +0.13 pp. The paired test gives an exact McNemar p of 0.00052
and a split-stratified 95% CI of +0.062 to +0.197 pp. The gain is statistically
detectable but practically very small.

## Folder map

```text
final_metrics/          final comparison, per-class metrics, confusion CSVs
outputs/full_benchmark/ six-model comparison + RGB/pose predictions
outputs/runs/           original four models, 30 epochs each
outputs/pilots/         final four-epoch runs and official test predictions
outputs/evaluation/     original model test predictions and metrics
outputs/explain/        baseline Grad-CAM and t-SNE
outputs/logs/           saved training and evaluation logs
outputs/preprocessing/  dataset preparation summary
```

Some prediction CSVs keep the original Colab `/content/drive/...` source paths.
They are retained as provenance and are not used by the website.

There are no per-epoch test curves. Test evaluation was run after training, so
only final test metrics exist.
