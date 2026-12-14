import csv
from pathlib import Path

ROOT = Path("outputs")
LEGACY = ROOT / "evaluation"
RGB = ROOT / "pilots/r2plus1d_18/official_test"
OUT = ROOT / "full_benchmark"
MODELS = {
    "rgb_baseline": "Original RGB",
    "pose_baseline": "Pose-only",
    "fusion_concat": "Original concatenation",
    "fusion_attention": "Original attention",
    "pretrained_rgb": "Pretrained RGB",
    "pretrained_rgb_pose": "Pretrained RGB + pose",
}
POSE_WEIGHT = 0.10


def load_predictions(path, label):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    found = {row["video_id"]: row for row in rows}
    assert len(rows) == len(found), path
    return found, {key: row[label] for key, row in found.items()}


def scores(labels, rankings, predicted=None):
    count = len(labels)
    return tuple(
        sum((labels[key] == predicted[key]) if k == 1 and predicted is not None else (labels[key] in rankings[key][:k]) for key in labels) / count
        for k in (1, 5)
    )


def main():
    results = {model: [] for model in MODELS}
    predictions = []
    for split, count in enumerate((3783, 3734, 3696), 1):
        rgb_rows, label_indices = load_predictions(RGB / f"split_{split}/test_predictions.csv", "label")
        labels = {key: row["class_name"] for key, row in rgb_rows.items()}
        class_names = {label_indices[key]: name for key, name in labels.items()}
        assert len(class_names) == len(set(class_names.values())) == 101
        assert len(labels) == count
        rgb_ranks = {key: [class_names[idx] for idx in row["top5"].split()] for key, row in rgb_rows.items()}
        results["pretrained_rgb"].append(scores(labels, rgb_ranks))
        for model in list(MODELS)[:4]:
            rows, other_labels = load_predictions(LEGACY / model / f"split_{split}/predictions.csv", "true_class")
            assert other_labels == labels, (model, split)
            rankings = {key: row["top5_classes"].split("|") for key, row in rows.items()}
            results[model].append(scores(labels, rankings, {key: row["predicted_class"] for key, row in rows.items()}))
            if model == "pose_baseline":
                pose_rows = rows
                pose_ranks = rankings
        fused = {}
        for key, rgb_rank in rgb_ranks.items():
            rgb_prob = list(map(float, rgb_rows[key]["top5_prob"].split()))
            pose_prob = list(map(float, pose_rows[key]["top5_probabilities"].split("|")))
            assert len(rgb_prob) == len(pose_prob) == len(pose_ranks[key]) == len(set(rgb_rank)) == 5
            pose_scores = dict(zip(pose_ranks[key], pose_prob))
            combined = [
                ((1 - POSE_WEIGHT) * prob + POSE_WEIGHT * pose_scores.get(cls, 0), cls)
                for prob, cls in zip(rgb_prob, rgb_rank)
            ]
            fused[key] = [cls for _, cls in sorted(combined, key=lambda item: -item[0])]
            predictions.append([split, key, labels[key], rgb_rank[0], pose_rows[key]["predicted_class"], fused[key][0], "|".join(fused[key])])
        results["pretrained_rgb_pose"].append(scores(labels, fused))

    OUT.mkdir(exist_ok=True)
    with (OUT / "comparison.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "split", "top1", "top5"])
        for model, splits in results.items():
            for split, values in enumerate(splits, 1):
                writer.writerow([model, split, *values])
            writer.writerow([model, "mean", *(sum(values)/3 for values in zip(*splits))])
    with (OUT / "rgb_pose_predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "video_id", "label", "rgb_pred", "pose_pred", "fusion_pred", "fusion_top5"])
        writer.writerows(predictions)
    lines = [
        "## Full RGB and pose benchmark",
        "",
        "Official UCF101 test splits 1–3, covering 3,783, 3,734, and 3,696 videos. All six comparisons use the same video IDs and labels within each split.",
        "",
        "| Model | Split 1 top-1 | Split 2 top-1 | Split 3 top-1 | Mean top-1 | Mean top-5 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, splits in results.items():
        top1, top5 = zip(*splits)
        values = [*top1, sum(top1)/3, sum(top5)/3]
        lines.append("| " + " | ".join([MODELS[model], *(f"{v:.2%}" for v in values)]) + " |")
    gains = [(fusion[0] - rgb[0]) * 100 for rgb, fusion in zip(results["pretrained_rgb"],results["pretrained_rgb_pose"])]
    lines.extend([
        "",
        f"Adding pose changed mean top-1 by {sum(gains)/3:+.2f} percentage points. Split changes were " + ", ".join(f"{g:+.2f}" for g in gains) + " percentage points.",
        "",
        "The pretrained fusion reranks the RGB model’s five candidates with 90% RGB probability and 10% pose probability using the saved outputs. Pose classes outside its saved top five contribute zero. The weight was fixed before computing fusion scores. Reranking keeps the same five RGB candidates, so top-5 accuracy is identical.",
        "",
        "`03_Results/outputs/full_benchmark/` contains this report, `comparison.csv`, `rgb_pose_predictions.csv`, and the comparison script used to reproduce the numbers.",
        "",
    ])
    (OUT / "FULL_BENCHMARK.md").write_text("\n".join(lines))
    print("\n".join(lines[6:13]))


if __name__ == "__main__":
    main()

