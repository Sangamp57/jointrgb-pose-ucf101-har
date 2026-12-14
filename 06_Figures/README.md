# Figures

All images used by the report and presentation are in this folder.

## Report figures

| Figure | File |
|---|---|
| Final system architecture | `01_system_architecture.png` |
| Accuracy comparison | `02_accuracy_comparison.png` |
| Final learning curves | `03_final_learning_curves.png` |
| Original learning curves | `04_original_learning_curves.png` |
| Training time | `05_training_time_comparison.png` |
| Final metrics | `06_final_metrics_comparison.png` |
| Confusion matrix | `07a_confusion_matrix.png` |
| Most frequent confusions | `07b_top_confusions.png` |
| Weakest classes | `07c_weakest_classes.png` |
| Pose fusion changes | `08_pose_fusion_changes.png` |
| Correct Bowling case | `09a_correct_bowling.png` |
| Incorrect Basketball case | `09b_incorrect_basketball.png` |
| Pose fixes VolleyballSpiking | `09c_pose_fixes_volleyball.png` |
| Pose worsens BrushingTeeth | `09d_pose_worsens_brushing.png` |
| Baseline explainability | `10a_existing_explainability.png` |
| Final explainability + demo | `10b_final_explainability_demo.png` |

## Deck/source images

- `architecture_3d_theme.png` — detailed reference architecture
- `confusion_heatmap_dark.png` — dark confusion matrix used in the deck
- `original_curves_macro_f1.png` — original 30-epoch curves for the deck
- `existing_gradcam_panel.png` — baseline Grad-CAM panel
- `tsne_fusion_attention.png` — baseline t-SNE
- `final_gradcam_overlay_full.png`, `final_tsne.png` — final-model explainability
- `external_cricket_result.jpg` — actual external cricket failure screenshot
- `demo_image_result.png`, `demo_upload_image_mode.png` — website screenshots
- `correct_bowling_*.png`, `incorrect_basketball_0061.png`,
  `incorrect_cricket_0048.png`, `pose_fix_volleyball_0126.png`,
  `pose_worse_brushing_0124.png` — real qualitative UCF101 frames

The confusion figures are split 1 only. The final t-SNE is an 8-class subset,
not the full 3,783-video split.
