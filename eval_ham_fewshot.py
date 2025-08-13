#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import json
import torch
from easyfsl.methods import PrototypicalNetworks
import timm
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score
from collections import defaultdict

# From prepare_ham_fewshot.py
from utils.prepare_ham_fewshot import val_loader, class_names

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

def evaluate_fewshot(model, loader, device, class_names, n_way=5, n_shot=5, n_query=10, tau_grid=np.linspace(0, 2, 21), nevus_bias_grid=np.linspace(0, 1.5, 16)):
    model.eval()
    all_logits, all_labels = [], []
    per_class_correct = defaultdict(int)
    per_class_total = defaultdict(int)
    
    with torch.no_grad():
        for images, labels in loader:
            # Split batch into support and query sets
            support_images = images[:n_way * n_shot].to(device)
            support_labels = labels[:n_way * n_shot].to(device)
            query_images = images[n_way * n_shot:].to(device)
            query_labels = labels[n_way * n_shot:].to(device)
            
            logits = model(support_images, support_labels, query_images)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            
            for pred, true in zip(preds.cpu().numpy(), query_labels.cpu().numpy()):
                class_name = class_names[true]
                per_class_correct[class_name] += (pred == true)
                per_class_total[class_name] += 1
            
            all_logits.append(logits.cpu())
            all_labels.append(query_labels.cpu())
    
    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)
    probs = torch.softmax(logits, dim=1).numpy()
    y = labels.numpy()
    K = probs.shape[1]
    y_onehot = np.eye(K)[y]

    # Baseline metrics
    top1 = (probs.argmax(1) == y).mean()
    top2 = np.mean([y[i] in np.argsort(probs[i])[::-1][:2] for i in range(len(y))])
    cm_raw = confusion_matrix(y, probs.argmax(1))
    roc_macro = roc_auc_score(y_onehot, probs, multi_class="ovr", average="macro") if K > 2 else None
    pr_macro = average_precision_score(y_onehot, probs, average="macro")

    # Estimate prior
    prior = (y_onehot.sum(0) + 1e-12) / len(y)

    # Search tau and bias_nevus
    best = {"acc": -1, "tau": 0.0, "bias_nevus": 0.0}
    nevus_idx = class_names.index("nv") if "nv" in class_names else None
    for tau in tau_grid:
        base = logits - torch.from_numpy(np.log(prior)).float() * tau
        if nevus_idx is None:
            pred = base.argmax(1).numpy()
            acc = (pred == y).mean()
            if acc > best["acc"]:
                best.update({"acc": float(acc), "tau": float(tau), "bias_nevus": 0.0})
        else:
            for b in nevus_bias_grid:
                adj = base.clone()
                adj[:, nevus_idx] -= b
                pred = adj.argmax(1).numpy()
                acc = (pred == y).mean()
                if acc > best["acc"]:
                    best.update({"acc": float(acc), "tau": float(tau), "bias_nevus": float(b)})

    # Calibrated metrics
    logits_adj = logits - torch.from_numpy(np.log(prior)).float() * best["tau"]
    if nevus_idx is not None:
        logits_adj[:, nevus_idx] -= best["bias_nevus"]
    pred_adj = logits_adj.argmax(1).numpy()
    acc_adj = (pred_adj == y).mean()
    cm_adj = confusion_matrix(y, pred_adj)

    # Print results
    print(f"[EXTRA] Top-1={top1:.3f} Top-2={top2:.3f} Macro ROC-AUC={roc_macro if roc_macro is not None else 'NA'} Macro PR-AUC={pr_macro:.3f}")
    print(f"[EXTRA] Best Acc with (tau, bias_nevus): {best['acc']:.3f} at (tau={best['tau']:.2f}, bias={best['bias_nevus']:.2f})")
    print("[EXTRA] Confusion matrix (raw):\n", cm_raw)
    print("[EXTRA] Classes:", class_names)
    print(f"[CALIB] Acc after decision rule: {acc_adj:.3f} (vs raw Top-1 {top1:.3f})")
    print("[CALIB] Confusion matrix (calibrated):\n", cm_adj)
    for cls in class_names:
        acc = per_class_correct[cls] / per_class_total[cls] if per_class_total[cls] > 0 else 0
        print(f"Class {cls}: Accuracy {acc:.4f} ({per_class_correct[cls]}/{per_class_total[cls]})")

    return {
        "top1": top1, "top2": top2, "roc_macro": roc_macro, "pr_macro": pr_macro,
        "best_acc": best["acc"], "best_tau": best["tau"], "bias_nevus": best["bias_nevus"],
        "per_class_acc": {cls: per_class_correct[cls] / per_class_total[cls] if per_class_total[cls] > 0 else 0 for cls in class_names}
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="HAM10000_dataset")
    ap.add_argument("--ckpt", default="checkpoints/fewshot_model.pt")
    ap.add_argument("--model", default="vit_base_patch16_224.mae")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--out", default="checkpoints/fewshot_metrics.json")
    args = ap.parse_args()

    device = get_device()
    backbone = timm.create_model(args.model, pretrained=True, num_classes=0)
    model = PrototypicalNetworks(backbone).to(device)
    state = torch.load(args.ckpt, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if all(k.startswith("module.") for k in state.keys()):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
    model.load_state_dict(state, strict=False)

    metrics = evaluate_fewshot(model, val_loader, device, class_names)
    
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[OK] Saved {args.out}")

    # Plot
    import matplotlib.pyplot as plt
    accuracies = [metrics["per_class_acc"][cls] for cls in class_names]
    plt.bar(class_names, accuracies)
    plt.xlabel("Class")
    plt.ylabel("Accuracy")
    plt.title(f"Few-Shot Accuracy per Class (AUC: {metrics['roc_macro']:.3f if metrics['roc_macro'] is not None else 'NA'})")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("fewshot_accuracy.png")
    plt.show()

if __name__ == "__main__":
    main()