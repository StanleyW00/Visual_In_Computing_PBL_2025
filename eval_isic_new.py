#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm
import numpy as np
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD


class MAEClassifier(nn.Module):
    def __init__(self, backbone, num_classes: int):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Linear(backbone.num_features, num_classes)

    def forward(self, x):
        x = self.backbone(x)
        return self.classifier(x)


def create_model(model_name: str, num_classes: int, device):
    backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
    model = MAEClassifier(backbone, num_classes=num_classes).to(device)
    return model


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_transforms(img_size=224, eval_resize=256):
    val_tf = transforms.Compose(
        [
            transforms.Resize(eval_resize),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
        ]
    )
    return val_tf


def pil_loader(path):
    # Open path as file to avoid ResourceWarning
    with open(path, "rb") as f:
        img = Image.open(f)
        return img.convert("RGB")


def evaluate_model(model, test_loader, device, class_names, class_mapping=None):
    model.eval()
    all_preds = []
    all_probs = []
    all_labels = []
    all_confidences = []

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            confidences, preds = torch.max(probs, dim=1)

            all_probs.append(probs.cpu())
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
            all_confidences.append(confidences.cpu())

    # Convert to numpy arrays
    y_true = torch.cat(all_labels).numpy()
    y_pred = torch.cat(all_preds).numpy()
    y_probs = torch.cat(all_probs).numpy()
    confidences = torch.cat(all_confidences).numpy()

    # Map predictions if class mapping is provided
    if class_mapping:
        y_pred_mapped = np.array([class_mapping[p] for p in y_pred])
        print(f"Using class mapping: {class_mapping}")
    else:
        y_pred_mapped = y_pred

    # Calculate metrics
    accuracy = np.mean(y_pred_mapped == y_true)

    print(f"Overall Accuracy: {accuracy:.4f}")
    print("\n" + "=" * 50)
    print("CLASSIFICATION REPORT")
    print("=" * 50)
    print(
        classification_report(y_true, y_pred_mapped, target_names=class_names, digits=4)
    )

    # Calculate per-class accuracy
    print("\n" + "=" * 50)
    print("PER-CLASS ACCURACY")
    print("=" * 50)
    for i, class_name in enumerate(class_names):
        class_mask = y_true == i
        if np.sum(class_mask) > 0:
            class_acc = np.mean(y_pred_mapped[class_mask] == y_true[class_mask])
            support = np.sum(class_mask)
            print(f"{class_name}: {class_acc:.4f} ({support} samples)")
        else:
            print(f"{class_name}: No samples in test set")

    # Confusion Matrix
    print("\n" + "=" * 50)
    print("CONFUSION MATRIX")
    print("=" * 50)
    cm = confusion_matrix(y_true, y_pred_mapped)
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    print(cm_df)

    # Plot confusion matrix
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title(
        "Confusion Matrix - Vascular Lesion Excluded During Training", fontsize=14
    )
    plt.ylabel("True Label", fontsize=12)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig("confusion_matrix_vascular_excluded.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Confusion matrix saved as 'confusion_matrix_vascular_excluded.png'")

    # AUC scores
    try:
        print("\n" + "=" * 50)
        print("AUC SCORES")
        print("=" * 50)

        # Macro AUC
        macro_auc = roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro")
        print(f"Macro AUC: {macro_auc:.4f}")

        # Weighted AUC
        weighted_auc = roc_auc_score(
            y_true, y_probs, multi_class="ovr", average="weighted"
        )
        print(f"Weighted AUC: {weighted_auc:.4f}")

        # Per-class AUC
        print("\nPer-class AUC:")
        for i, class_name in enumerate(class_names):
            if len(np.unique(y_true)) > 1 and np.sum(y_true == i) > 0:
                try:
                    class_auc = roc_auc_score((y_true == i).astype(int), y_probs[:, i])
                    print(f"{class_name}: {class_auc:.4f}")
                except:
                    print(f"{class_name}: AUC calculation failed")
    except Exception as e:
        print(f"AUC calculation failed: {e}")

    # Confidence analysis
    print("\n" + "=" * 50)
    print("CONFIDENCE ANALYSIS")
    print("=" * 50)
    print(f"Average confidence: {np.mean(confidences):.4f}")
    print(f"Confidence std: {np.std(confidences):.4f}")

    # Confidence by correctness
    correct_mask = y_pred_mapped == y_true
    if np.any(correct_mask):
        print(
            f"Correct predictions confidence: {np.mean(confidences[correct_mask]):.4f}"
        )
    if np.any(~correct_mask):
        print(
            f"Incorrect predictions confidence: {np.mean(confidences[~correct_mask]):.4f}"
        )

    # Special analysis for the excluded class
    if class_mapping and "vascular lesion" in class_names:
        vascular_idx = class_names.index("vascular lesion")
        vascular_mask = y_true == vascular_idx
        if np.any(vascular_mask):
            vascular_acc = np.mean(
                y_pred_mapped[vascular_mask] == y_true[vascular_mask]
            )
            vascular_conf = np.mean(confidences[vascular_mask])
            print(f"\nVascular lesion (excluded class) accuracy: {vascular_acc:.4f}")
            print(f"Vascular lesion average confidence: {vascular_conf:.4f}")

    return {
        "accuracy": accuracy,
        "macro_auc": macro_auc if "macro_auc" in locals() else None,
        "y_true": y_true,
        "y_pred": y_pred_mapped,
        "y_probs": y_probs,
        "confidences": confidences,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate trained model with excluded vascular lesion"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to the trained model weights",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="vit_base_patch16_224.mae",
        help="Model architecture name",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="data/ISIC_dataset",
        help="Dataset root directory",
    )
    parser.add_argument("--img-size", type=int, default=224, help="Input image size")
    parser.add_argument(
        "--eval-resize", type=int, default=256, help="Resize size for evaluation"
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Batch size for evaluation"
    )
    parser.add_argument(
        "--exclude-class",
        type=str,
        default="vascular lesion",
        help="Class that was excluded during training",
    )

    args = parser.parse_args()

    # Setup device
    device = get_device()
    print(f"Using device: {device}")

    # Load test dataset with explicit PIL loader
    val_tf = build_transforms(args.img_size, args.eval_resize)
    test_dataset = datasets.ImageFolder(
        str(Path(args.data_root) / "Test"),
        transform=val_tf,
        loader=pil_loader,  # Use explicit PIL loader
    )

    # Reduce number of workers to avoid compatibility issues
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,  # Set to 0 to avoid multiprocessing issues
    )

    # Get class names and handle excluded class mapping
    original_classes = test_dataset.classes
    print(f"All classes in test set: {original_classes}")

    # Create class mapping for the excluded vascular lesion
    class_mapping = None
    if args.exclude_class and args.exclude_class in original_classes:
        exclude_idx = original_classes.index(args.exclude_class)
        # Reconstruct the mapping used during training
        class_mapping = {}
        remaining_classes = [
            cls for cls in original_classes if cls != args.exclude_class
        ]
        for new_idx, cls in enumerate(remaining_classes):
            original_idx = original_classes.index(cls)
            class_mapping[new_idx] = original_idx
        # Add the excluded class mapping (vascular lesion gets the last index)
        class_mapping[len(remaining_classes)] = exclude_idx
        num_classes = len(remaining_classes)
        print(f"Excluded class during training: {args.exclude_class}")
        print(f"Model was trained on {num_classes} classes: {remaining_classes}")
    else:
        num_classes = len(original_classes)
        class_mapping = {i: i for i in range(num_classes)}
        print("No class exclusion detected")

    # Create and load model
    model = create_model(args.model_name, num_classes, device)
    try:
        # Handle different model weight formats
        state_dict = torch.load(args.model_path, map_location=device)
        if "model" in state_dict:
            state_dict = state_dict["model"]
        model.load_state_dict(state_dict)
        print(f"✓ Model loaded successfully from: {args.model_path}")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Trying to load with strict=False...")
        try:
            model.load_state_dict(state_dict, strict=False)
            print("Model loaded with strict=False")
        except Exception as e2:
            print(f"Failed to load model: {e2}")
            return

    # Run evaluation
    print(f"\nEvaluating on {len(test_dataset)} test samples...")
    print(f"Model: {args.model_name}")
    print(f"Trained with class exclusion: {args.exclude_class}")

    results = evaluate_model(
        model, test_loader, device, original_classes, class_mapping
    )

    # Save detailed results
    results_df = pd.DataFrame(
        {
            "true_label": results["y_true"],
            "predicted_label": results["y_pred"],
            "confidence": results["confidences"],
            "true_class": [original_classes[i] for i in results["y_true"]],
            "predicted_class": [original_classes[i] for i in results["y_pred"]],
        }
    )
    results_df["correct"] = results_df["true_label"] == results_df["predicted_label"]
    results_df.to_csv("evaluation_results_vascular_excluded.csv", index=False)
    print("\nDetailed results saved to 'evaluation_results_vascular_excluded.csv'")

    # Summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Model: {args.model_name}")
    print(f"Excluded during training: {args.exclude_class}")
    print(f"Overall Accuracy: {results['accuracy']:.4f}")
    if results["macro_auc"]:
        print(f"Macro AUC: {results['macro_auc']:.4f}")


if __name__ == "__main__":
    main()
