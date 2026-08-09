# Flower Image Classification: Classical ML vs. Deep Learning vs. Transfer Learning

A comparative study of four approaches to image classification on the `tf_flowers` dataset (5 classes, 3,670 images), examining the accuracy–cost trade-off as model complexity increases from a hand-engineered-feature classifier to a from-scratch CNN to a fine-tuned pretrained backbone.

> **Status:** Notebook 4 (`04_transfer_learning.ipynb`) is written but not yet executed in this environment (no dataset/network access here). Run it in Colab or a local GPU environment, then fill in the actual accuracy/timing numbers in the table and chart below — see the notes cell at the end of that notebook.

## Motivation

Rather than treating k-NN, MLP, and CNN as separate coursework exercises, this project frames them as three points along a single spectrum: **how much does classification accuracy improve as we move from hand-crafted features to learned representations — and at what computational cost?**

## Dataset

- **Source:** `tf_flowers` (TensorFlow Datasets)
- **Classes:** dandelion, daisy, tulips, sunflowers, roses
- **Split:** 80% train / 10% validation / 10% test (2,936 / 367 / 367 images)
- **Class distribution (train):** dandelion 739, tulips 613, sunflowers 561, daisy 513, roses 510 — mild imbalance, not corrected in the current version (see Limitations)

## Methods

| | k-NN | MLP | CNN | MobileNetV2 (Transfer Learning) |
|---|---|---|---|---|
| **Input features** | 3D RGB color histogram (216-dim, 6 bins/channel) | Same 216-dim color histogram | Raw resized image (128×128×3) | Raw resized image (160×160×3), ImageNet preprocessing |
| **Hyperparameter search** | Bin size {2,4,6,8,12} × k {1..19} | 9 architectures, 1–3 hidden layers | Fixed 3-conv-block architecture | 2-stage: frozen-backbone head training, then fine-tune top 30 layers |
| **Selected config** | 6 bins, k=9 | Best of 9 (adam, relu, early stopping) | Conv(32)-Conv(64)-Conv(128) + Dense(128) | ImageNet-pretrained MobileNetV2 + GlobalAvgPool + Dense(5) |

## Results

![Accuracy vs cost trade-off](results/comparison_chart.png)

| Model | Test Accuracy | Macro F1 | Training Time | Inference Time / sample |
|---|---|---|---|---|
| k-NN | 43.0% | 0.43 | N/A (lazy learner) | 2.19 ms |
| MLP | 58.9% | ~0.58 | 55.6 s | 0.67 ms |
| CNN | 71.0% | 0.70 | 1,127.6 s (~19 min) | 82.0 ms |
| MobileNetV2 (Transfer Learning) | *TBD — run notebook 4* | *TBD* | *TBD* | *TBD* |

## Key findings

1. **Feature learning beats feature engineering.** Replacing hand-crafted color histograms with a CNN that learns its own features raised test accuracy from 43% to 71% (+28pp) on identical class labels.
2. **Accuracy gains come with real cost.** CNN training took ~20x longer than MLP and its per-sample inference (82ms) is ~120x slower than the MLP's (0.67ms) — a relevant trade-off for latency-sensitive deployment.
3. **Color-only features are fundamentally limited.** k-NN and MLP both rely solely on color histograms, which cannot capture shape or texture — this caps their ceiling regardless of hyperparameter tuning, as seen in the k-NN bin-size sweep where accuracy plateaus and then degrades past 6 bins.
4. **Sunflowers were consistently the easiest class** (highest recall across all three models — 0.82 CNN, up to 0.92 recall for MLP), likely due to their distinctive yellow/brown color profile — favorable even for the color-histogram-only models.

## Limitations / Next steps

- No k-fold cross-validation; single train/val/test split may not fully capture variance
- Class imbalance (739 vs. 510 images) not addressed via class weighting or resampling
- Notebook 4 (MobileNetV2 transfer learning) is written but not yet executed — run it and update the results table/chart with real numbers
- CNN and MobileNetV2 both trained only 10 epochs per stage with no learning-rate scheduling

## Repository structure

```
flower-classification-comparison/
├── README.md
├── notebooks/
│   ├── 01_knn_classifier.ipynb
│   ├── 02_mlp_classifier.ipynb
│   ├── 03_cnn_classifier.ipynb
│   └── 04_transfer_learning.ipynb   (MobileNetV2 — not yet run, see Status above)
└── results/
    └── comparison_chart.png
```

## Requirements

```
tensorflow
tensorflow-datasets
opencv-python
scikit-learn
numpy
matplotlib
```
