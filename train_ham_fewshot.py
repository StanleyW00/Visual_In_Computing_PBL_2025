#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import random
import numpy as np
from pathlib import Path
import torch
import torch.nn.functional as F
from easyfsl.methods import PrototypicalNetworks
import timm

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def train_one_epoch(model, loader, device, optimizer, n_way=5, n_shot=5, n_query=10, use_amp=False):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total = 0

    if use_amp and device.type == "cuda":
        scaler = torch.amp.GradScaler()
    else:
        scaler = None

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:
            with torch.amp.autocast():
                logits = model(images)  # Pass full batch only
                # Query labels start after support set
                query_labels = labels[n_way * n_shot:]
                loss = F.cross_entropy(logits, query_labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            query_labels = labels[n_way * n_shot:]
            loss = F.cross_entropy(logits, query_labels)
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * query_labels.size(0)
        preds = torch.argmax(logits, dim=1)
        total_correct += (preds == query_labels).sum().item()
        total += query_labels.size(0)

    return total_loss / total, total_correct / total


def evaluate(model, loader, device, n_way=5, n_shot=5, n_query=10):
    model.eval()
    total_correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            query_labels = labels[n_way * n_shot:]
            preds = torch.argmax(logits, dim=1)
            total_correct += (preds == query_labels).sum().item()
            total += query_labels.size(0)

    return total_correct / total

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="HAM10000_dataset")
    ap.add_argument("--model", default="vit_base_patch16_224.mae")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--amp", action="store_true", help="enable AMP")
    ap.add_argument("--outdir", default="checkpoints")
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device()
    print("[INFO] Device:", device)

    Path(args.outdir).mkdir(parents=True, exist_ok=True)

    # Load data
    from utils.prepare_ham_fewshot import train_loader, val_loader

    # Model
    backbone = timm.create_model(args.model, pretrained=True, num_classes=0)
    model = PrototypicalNetworks(backbone).to(device)

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    # Training loop
    best_val_acc = -1.0
    best_path = str(Path(args.outdir) / "fewshot_model.pt")

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, device, optimizer, use_amp=args.amp)
        val_acc = evaluate(model, val_loader, device)
        print(f"[Epoch {epoch}/{args.epochs}] train loss={train_loss:.4f} acc={train_acc:.4f} | val acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_path)
            print(f"[INFO] Saved: {best_path}")

    # Final validation evaluation
    val_acc = evaluate(model, val_loader, device)
    print(f"Final validation accuracy: {val_acc:.4f}")

if __name__ == "__main__":
    main()