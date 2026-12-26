import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

from ml.models.unified_resnet50 import UnifiedResNet50
from ml.datasets.unified_plant_dataset import (
    UnifiedPlantDataset,
    get_transforms,
)


ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT = (
    ROOT / "backups" / "training_backup"
    / "unified_resnet50_last.pth"
)

OUTPUT_DIR = ROOT / "results" / "test_evaluation_epoch12"

BATCH_SIZE = 32
NUM_WORKERS = 0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("PlantDiseaseAI - Unified ResNet50 Test Evaluation")
    print("=" * 65)

    print("Device:", DEVICE)
    print("Checkpoint:", CHECKPOINT)

    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    _, eval_transform = get_transforms()

    dataset = UnifiedPlantDataset(
        split="test",
        transform=eval_transform,
        return_metadata=True,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
    )

    num_classes = dataset.num_classes
    idx_to_class = dataset.idx_to_class
    class_names = [idx_to_class[i] for i in range(num_classes)]

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    if checkpoint["num_classes"] != num_classes:
        raise ValueError("Checkpoint and dataset class counts differ.")

    if checkpoint["class_to_idx"] != dataset.class_to_idx:
        raise ValueError("Checkpoint and dataset class mappings differ.")

    model = UnifiedResNet50(
        num_classes=num_classes,
        pretrained=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    criterion = nn.CrossEntropyLoss()

    all_labels = []
    all_predictions = []
    all_probabilities = []
    all_losses = []
    all_metadata = []

    start_time = time.time()

    print(f"\nTest images: {len(dataset)}")
    print(f"Classes: {num_classes}")
    print(f"Batch size: {BATCH_SIZE}")
    print("\nStarting inference...\n")

    with torch.inference_mode():

        for batch_index, (images, labels, metadata) in enumerate(loader):

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(images)
            loss = criterion(logits, labels)

            probabilities = torch.softmax(logits, dim=1)
            predictions = logits.argmax(dim=1)

            all_labels.extend(labels.cpu().numpy().tolist())
            all_predictions.extend(predictions.cpu().numpy().tolist())
            all_probabilities.extend(
                probabilities.cpu().numpy().tolist()
            )

            all_losses.append(
                (loss.item(), labels.size(0))
            )

            batch_size = labels.size(0)

            for i in range(batch_size):
                all_metadata.append({
                    "sha256": metadata["sha256"][i],
                    "canonical_class": metadata["canonical_class"][i],
                    "representative_dataset": metadata[
                        "representative_dataset"
                    ][i],
                    "representative_class_name": metadata[
                        "representative_class_name"
                    ][i],
                    "source_datasets": metadata["source_datasets"][i],
                })

            completed = min(
                (batch_index + 1) * BATCH_SIZE,
                len(dataset),
            )

            if batch_index == 0 or (batch_index + 1) % 20 == 0:
                print(
                    f"Processed {completed}/{len(dataset)} images"
                )

    elapsed = time.time() - start_time

    y_true = np.asarray(all_labels)
    y_pred = np.asarray(all_predictions)
    probabilities = np.asarray(all_probabilities)

    accuracy = accuracy_score(y_true, y_pred)

    macro_p, macro_r, macro_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )
    )

    weighted_p, weighted_r, weighted_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="weighted",
            zero_division=0,
        )
    )

    total_loss = sum(
        loss * count for loss, count in all_losses
    ) / len(dataset)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(
        OUTPUT_DIR / "classification_report.csv"
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
    )

    pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names,
    ).to_csv(OUTPUT_DIR / "confusion_matrix.csv")

    np.save(OUTPUT_DIR / "confusion_matrix.npy", cm)

    # Plot confusion matrix.
    fig, ax = plt.subplots(figsize=(24, 20))

    image = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title("PlantDiseaseAI - Test Confusion Matrix")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")

    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))

    ax.set_xticklabels(
        class_names, rotation=90, fontsize=6
    )
    ax.set_yticklabels(class_names, fontsize=6)

    fig.colorbar(image, ax=ax)
    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "confusion_matrix.png",
        dpi=250,
        bbox_inches="tight",
    )
    plt.close(fig)

    # Save image-level predictions.
    prediction_df = pd.DataFrame(all_metadata)

    prediction_df["true_label"] = y_true
    prediction_df["predicted_label"] = y_pred

    prediction_df["true_class"] = [
        idx_to_class[int(i)] for i in y_true
    ]

    prediction_df["predicted_class"] = [
        idx_to_class[int(i)] for i in y_pred
    ]

    prediction_df["confidence"] = probabilities.max(axis=1)
    prediction_df["correct"] = y_true == y_pred

    prediction_df.to_csv(
        OUTPUT_DIR / "predictions.csv",
        index=False,
    )

    prediction_df.loc[
        ~prediction_df["correct"]
    ].to_csv(
        OUTPUT_DIR / "misclassified_images.csv",
        index=False,
    )

    # Evaluate representative source dataset separately.
    source_results = []

    for source, group in prediction_df.groupby(
        "representative_dataset"
    ):

        source_accuracy = accuracy_score(
            group["true_label"],
            group["predicted_label"],
        )

        p, r, f1, _ = precision_recall_fscore_support(
            group["true_label"],
            group["predicted_label"],
            average="weighted",
            zero_division=0,
        )

        source_results.append({
            "source_dataset": source,
            "images": len(group),
            "accuracy": source_accuracy,
            "weighted_precision": p,
            "weighted_recall": r,
            "weighted_f1": f1,
        })

    source_df = pd.DataFrame(source_results)

    source_df.to_csv(
        OUTPUT_DIR / "source_wise_metrics.csv",
        index=False,
    )

    overall = {
        "checkpoint": str(CHECKPOINT),
        "checkpoint_epoch": checkpoint.get("global_epoch"),
        "checkpoint_best_validation_loss": checkpoint.get(
            "best_val_loss"
        ),
        "test_images": len(dataset),
        "num_classes": num_classes,
        "test_loss": total_loss,
        "accuracy": accuracy,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_precision": weighted_p,
        "weighted_recall": weighted_r,
        "weighted_f1": weighted_f1,
        "correct_predictions": int((y_true == y_pred).sum()),
        "incorrect_predictions": int((y_true != y_pred).sum()),
        "inference_seconds": elapsed,
        "device": str(DEVICE),
    }

    with open(
        OUTPUT_DIR / "overall_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(overall, file, indent=4)

    print("\n" + "=" * 65)
    print("TEST EVALUATION COMPLETE")
    print("=" * 65)

    for key, value in overall.items():
        print(f"{key}: {value}")

    print("\nSource-wise performance:")
    print(source_df.to_string(index=False))

    print("\nResults saved to:")
    print(OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()

