## Pretrained R(2+1)D-18 RGB benchmark

Official UCF101 test results. Each split used the checkpoint with the highest validation top-1 after four training epochs.

| Split | Test videos | Best epoch | Top-1 | Top-5 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 3,783 | 3 | 91.81% | 99.18% |
| 2 | 3,734 | 4 | 92.18% | 99.17% |
| 3 | 3,696 | 3 | 91.75% | 98.92% |
| Three-split mean | | | 91.91% | 99.09% |

On split 1, the original RGB baseline scored 57.86% top-1. The pretrained model gained 33.95 percentage points.

`03_Results/outputs/pilots/r2plus1d_18/official_test/`

- `overall_metrics.csv` and `overall_metrics.json` contain the official scores.
- Each `split_1`, `split_2`, and `split_3` subfolder contains `test_predictions.csv` and `test_metrics.json`.
- The checkpoint for each split is in the corresponding sibling training folder as `best.pt`.
