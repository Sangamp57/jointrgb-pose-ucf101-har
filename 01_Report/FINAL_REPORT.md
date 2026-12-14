## UCF101 action recognition with RGB and pose

### Abstract

This project tested whether body pose improves video action recognition on UCF101. A pretrained R(2+1)D-18 RGB model achieved **91.91% mean top-1 accuracy** across the three official test splits. Adding pose scores raised it to **92.04%**, a gain of **0.13 percentage points**. Both methods reached **99.09% mean top-5 accuracy**. The largest improvement came from switching to the pretrained RGB model.

### Methods

The original experiments used a ResNet-18 and bidirectional LSTM for RGB, a 17-joint YOLOv8 pose representation for pose-only classification, and two ways to combine the modalities: feature concatenation and attention. Their saved official test predictions provide the four original baselines.

For the pretrained R(2+1)D-18 experiment, each split used the same four-epoch training recipe. The checkpoint with the highest validation top-1 accuracy was selected before evaluation on its official test set. The selected checkpoints came from epochs 3, 4, and 3 for splits 1, 2, and 3, respectively.

The final RGB + pose experiment used fixed-weight late fusion of saved predictions. For each video, it reranked the five RGB candidates using 90% RGB probability and 10% pose probability. A class outside the pose model’s saved top five contributed zero pose score. The weight was fixed before computing fusion results. This comparison used the existing RGB and pose models without training a new joint model.

### Evaluation and results

The three official test splits contain 3,783, 3,734, and 3,696 videos across 101 classes. I matched predictions by video ID and verified that all models used the same test labels within each split. Top-1 measures whether the first prediction is correct. Top-5 measures whether the correct class appears among the first five. Each reported mean gives equal weight to the three splits.

| Model | Split 1 top-1 | Split 2 top-1 | Split 3 top-1 | Mean top-1 | Mean top-5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original RGB | 57.86% | 54.47% | 53.27% | 55.20% | 77.83% |
| Pose only | 43.11% | 45.31% | 44.07% | 44.17% | 74.88% |
| Original concatenation | 46.87% | 44.99% | 47.84% | 46.57% | 73.58% |
| Original attention | 35.74% | 38.30% | 40.26% | 38.10% | 68.55% |
| Pretrained RGB | 91.81% | 92.18% | 91.75% | 91.91% | 99.09% |
| **Pretrained RGB + pose** | **91.86%** | **92.37%** | **91.88%** | **92.04%** | **99.09%** |

### Figures

![Final system architecture](../06_Figures/01_system_architecture.png)

*Figure 1. Final system. The RGB branch uses 16-frame, 15 fps, 112 × 112 clips with a Kinetics-400 pretrained R(2+1)D-18. The pose branch uses YOLOv8n-pose and a BiLSTM pose classifier. The final rule reranks only the RGB top five with 0.9 × RGB probability + 0.1 × pose probability.*

![Accuracy comparison](../06_Figures/02_accuracy_comparison.png)

*Figure 2. Top-1 accuracy for all six approaches on the three official splits, with the three-split mean. The right panel zooms the small pretrained-RGB versus RGB + pose gain.*

![Final learning curves](../06_Figures/03_final_learning_curves.png)

*Figure 3. The four actual epochs of the final pretrained R(2+1)D-18 run. Stars mark the validation-selected best epoch: 3, 4 and 3 for splits 1, 2 and 3.*

![Training time](../06_Figures/05_training_time_comparison.png)

*Figure 4. Summed recorded run duration. The total is 55 h 13 min, including validation. Preprocessing and separate test evaluation are excluded. Late fusion adds no model training.*

![Final metrics](../06_Figures/06_final_metrics_comparison.png)

*Figure 5. Final mean metrics for pretrained RGB and RGB + pose. The right panel gives the exact percentage-point differences; the small gain is not exaggerated.*

![Pose fusion changes](../06_Figures/08_pose_fusion_changes.png)

*Figure 6. Corrected versus introduced errors from the saved late-fusion predictions. Split 1: 3 corrected, 1 introduced; split 2: 7/0; split 3: 5/0. The net is +14 across split evaluations, not necessarily 14 unique videos.*

![Correct Bowling case](../06_Figures/09a_correct_bowling.png)

*Figure 7a. Correct case: true Bowling, split 1. RGB 100.00%, pose 95.79%, fusion 0.996.*

![Incorrect Basketball case](../06_Figures/09b_incorrect_basketball.png)

*Figure 7b. Incorrect case: true Basketball, split 2. RGB predicts TennisSwing at 99.99%, pose predicts FieldHockeyPenalty at 65.98%, and fusion stays with TennisSwing at 0.900.*

![Pose fixes VolleyballSpiking](../06_Figures/09c_pose_fixes_volleyball.png)

*Figure 7c. Pose fixes RGB: true VolleyballSpiking, split 2. RGB predicts Basketball at 50.36%, pose predicts VolleyballSpiking at 62.75%, and fusion puts VolleyballSpiking first at 0.478.*

![Pose worsens BrushingTeeth](../06_Figures/09d_pose_worsens_brushing.png)

*Figure 7d. Pose worsens RGB: true BrushingTeeth, split 1. RGB predicts BrushingTeeth at 50.09%, pose predicts ShavingBeard at 48.12%, and fusion follows pose at 0.462.*

![Final explainability and upload demo](../06_Figures/10b_final_explainability_demo.png)

*Figure 8. Final RGB Grad-CAM on a real test clip, a real 8-class t-SNE subset, and a screenshot of the actual upload-only website.*

### Training environment and runtime

The saved notebook and logs show training on a **Tesla T4 GPU in Google Colab**.
The original four models used 30 epochs at 32 frames and 256 × 256 input, with
batch sizes 2 for RGB/fusion and 8 for pose. Their recorded totals are:

| Model | Recorded duration |
|---|---:|
| Original RGB | 3 h 20 min |
| Pose only | 21 h 58 min |
| Concatenation fusion | 13 h 25 min |
| Attention fusion | 15 h 29 min |
| Pretrained R(2+1)D-18 | 1 h 01 min |
| **Total** | **55 h 13 min** |

The final R(2+1)D-18 pilot used four epochs per split: two head-only epochs and
two epochs with `layer4` unfrozen, 16-frame clips at 15 fps, 112 × 112 input and
batch size 8. The recorded total was 1 h 01 min across the three splits.

### Discussion and conclusion

On split 1, the pretrained RGB model improved top-1 by **33.95 percentage points** over the original RGB baseline. The models differ in architecture and training recipe, so this experiment measures the combined improvement. It does not isolate the effect of pretraining.

Pose reranking improved top-1 on all three splits, with gains of 0.05, 0.19, and 0.14 percentage points computed before rounding the displayed scores. The average gain was small. Top-5 remained the same because reranking kept the original five RGB candidates. Because the predictions are paired on the same test videos, I also ran an exact McNemar test: fusion corrected 15 RGB errors and introduced 1, giving a two-sided p = 0.00052. A split-stratified paired bootstrap (10,000 resamples) gives a 95% CI of **+0.062 to +0.197 percentage points** for the mean top-1 gain. The effect is statistically detectable but practically very small; the 90/10 weight was fixed before evaluation and was not tuned.

### External validation

UCF101 sample uploads worked in the live demo. The only external clip available
was a 7.6 s cricket clip: RGB top-1 was FrisbeeCatch at 71.5%, late fusion kept
FrisbeeCatch at 0.643, and CricketShot was fifth at 0.016. This is one failure
case, not an external accuracy estimate. No additional external videos are
included in the package, so a larger external evaluation remains future work.

### Reproduction and artifacts

- `../03_Results/outputs/full_benchmark/` contains the six-model comparison and `rgb_pose_predictions.csv`.
- `../03_Results/outputs/evaluation/` contains the original model predictions.
- `../03_Results/outputs/pilots/r2plus1d_18/` contains the final four-epoch histories, logs and official test predictions.
- `../05_Models/` contains the best checkpoints for every model and split, provided separately because of their size.
- `../04_Code/` contains the training/evaluation code and the final pilot scripts.
- `../07_WebDemo/` contains the upload-only website. Docker and local run instructions are in the project `README.md`.

The old `RESULTS_GALLERY.pdf` and `RESULTS_GALLERY.html` were removed. This
report uses the final PNG figures in `../06_Figures/`.
