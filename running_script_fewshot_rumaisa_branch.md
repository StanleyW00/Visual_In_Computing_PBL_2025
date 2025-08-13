# README: HAM10000 Few-Shot Training Guide

This guide walks you through preparing, training, and evaluating a few-shot learning model on the HAM10000 dataset.

## Table of Contents

- [Data Preparation](#data-preparation)
- [Few-Shot Episode Setup](#few-shot-episode-setup)
- [Training](#training)
- [Evaluation](#evaluation)
- [Troubleshooting](#troubleshooting)
- [Summary Table](#summary-table)

---

## Data Preparation

Organize the HAM10000 dataset into the required folder structure:

```bash
python3 utils/split_and_organize.py
```
- Creates `HAM10000_dataset/Train/<class>/` and `HAM10000_dataset/Test/<class>/` folders.

---

## Few-Shot Episode Setup

Generate episode specifications and verify the dataset structure:

```bash
python3 utils/prepare_ham_fewshot.py
```
- Prints dataset info and creates episode samplers/loaders.

---

## Training

Run few-shot training. If you encounter memory errors, reduce the batch size:

```bash
python3 train_ham_fewshot.py --batch-size 8
```
- Try smaller batch sizes (e.g., `--batch-size 4`) if needed.

---

## Evaluation

After training, evaluate the model and plot per-class accuracy:

```bash
python3 eval_ham_fewshot.py --ckpt checkpoints/fewshot_model.pt
```
- Saves metrics and a plot (`fewshot_accuracy.png`).

---

## Troubleshooting

- Lower batch size if you see "out of memory" errors.
- Ensure dataset folders and JSON specs are created before training.
- Change batch size via command line (`--batch-size 4`) or by editing script defaults.

---

## Summary Table

| Step                | Command                                      | Notes                        |
|---------------------|----------------------------------------------|------------------------------|
| Data organization   | `python3 utils/split_and_organize.py`        | Creates folder structure     |
| Few-shot episodes   | `python3 utils/prepare_ham_fewshot.py`       | Checks & prepares episodes   |
| Train model         | `python3 train_ham_fewshot.py --batch-size 8`| Lower batch size if needed   |
| Evaluate model      | `python3 eval_ham_fewshot.py --ckpt checkpoints/fewshot_model.pt` | Plots & saves metrics        |

---

**Follow these steps in order. If memory errors persist, keep lowering the batch size until training succeeds.**