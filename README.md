# Flower Image Classification: Classical ML vs. Deep Learning vs. Transfer Learning

A comparative study of four approaches to image classification on the `tf_flowers` dataset (5 classes, 3,670 images), examining the accuracy–cost trade-off as model complexity increases from a hand-engineered-feature classifier to a from-scratch CNN to a fine-tuned pretrained backbone.

> **Status:** All four notebooks have been run. Notebook 4 (MobileNetV2) was trained on CPU (no GPU detected in the runtime), which is reflected in its longer wall-clock training time below.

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
| MobileNetV2 (Transfer Learning) | **92.0%** | 0.92 | 2,008.7 s (~33.5 min, CPU) | 110.96 ms |

MobileNetV2 per-class performance: precision/recall/F1 all in the 0.87–0.96 range across every class, with dandelion the strongest (F1 0.95) and roses the weakest (F1 0.90) — still far ahead of any class-level score from the earlier three models.

## Key findings

1. **Feature learning beats feature engineering.** Replacing hand-crafted color histograms with a CNN that learns its own features raised test accuracy from 43% to 71% (+28pp) on identical class labels.
2. **Pretrained representations beat learning from scratch, by a wide margin.** MobileNetV2 (ImageNet-pretrained, fine-tuned) reached 92% test accuracy — a further +21pp over the from-scratch CNN — despite the from-scratch CNN and the transfer-learning model having similar architectural depth. The ~1.4M images MobileNetV2 saw during ImageNet pretraining clearly transfer well to a ~2,900-image flower dataset.
3. **Transfer learning did *not* save wall-clock training time here — it cost more.** Counter to the usual expectation, MobileNetV2 took ~2,009s to train vs. the from-scratch CNN's ~1,128s. This is because (a) fine-tuning ran for 20 total epochs (10 frozen + 10 fine-tuned) vs. the CNN's 10, and (b) training ran on CPU only (no GPU was available in this runtime — see the notebook's own environment check). On a GPU, MobileNetV2 would very likely be faster per epoch than the from-scratch CNN despite having more parameters, since only 30 of its 154 layers were unfrozen during fine-tuning. This is a good illustration of how "efficiency" claims for transfer learning are hardware-dependent, not just architecture-dependent.
4. **Inference also got slower, not faster, moving to MobileNetV2** (110.96ms vs. the CNN's 82ms per sample) — again consistent with CPU-only execution and a larger backbone (2.26M parameters) than the compact from-scratch CNN.
5. **Color-only features are fundamentally limited.** k-NN and MLP both rely solely on color histograms, which cannot capture shape or texture — this caps their ceiling regardless of hyperparameter tuning, as seen in the k-NN bin-size sweep where accuracy plateaus and then degrades past 6 bins.
6. **Sunflowers were consistently the easiest class** for the color-histogram-only models (highest recall — up to 0.92 for MLP) — but under MobileNetV2, dandelion became the strongest class (F1 0.95), suggesting shape/texture features (which only the CNN-based models can see) matter more than color once a model is capable of using them.

## Limitations / Next steps

- No k-fold cross-validation; single train/val/test split may not fully capture variance
- Class imbalance (739 vs. 510 images) not addressed via class weighting or resampling
- CNN and MobileNetV2 both trained only 10 epochs per stage with no learning-rate scheduling
- Training/inference time comparisons involving MobileNetV2 are confounded by hardware: it ran on CPU while the other models' timings came from the same environment, but MobileNetV2's larger parameter count makes it more GPU-sensitive — a re-run on GPU would likely change the training/inference time story (though not the accuracy story)

## Repository structure

```
flower-classification-comparison/
├── README.md
├── notebooks/
│   ├── 01_knn_classifier.ipynb
│   ├── 02_mlp_classifier.ipynb
│   ├── 03_cnn_classifier.ipynb
│   └── 04_transfer_learning.ipynb   (MobileNetV2)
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
