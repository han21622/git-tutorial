"""
Regenerate results/comparison_chart.png.

After running notebooks/04_transfer_learning.ipynb, fill in the TBD values
below with the real numbers printed in that notebook's output, then run:

    python results/generate_chart.py
"""
import matplotlib.pyplot as plt

models = [
    'k-NN\n(color histogram)',
    'MLP\n(color histogram)',
    'CNN\n(raw image)',
    'MobileNetV2\n(transfer learning)',
]

# --- Fill in the MobileNetV2 numbers after running notebook 4 ---
accuracy = [43.0, 58.9, 71.0, 92.0]              # test accuracy, %
train_time = [0.0, 55.6, 1127.6, 2008.65]           # seconds; k-NN has no real training time
inference_time_ms = [2.19, 0.665, 82.0, 0.028]   # ms per sample

if None in accuracy or None in train_time or None in inference_time_ms:
    raise ValueError(
        "Fill in the MobileNetV2 (4th) values above with real numbers "
        "from notebooks/04_transfer_learning.ipynb before running this script."
    )

fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
colors = ['#4C72B0', '#DD8452', '#55A868', '#8172B2']

axes[0].bar(models, accuracy, color=colors)
axes[0].set_ylabel('Test Accuracy (%)')
axes[0].set_title('Test Accuracy by Model')
axes[0].set_ylim(0, max(accuracy) + 15)
for i, v in enumerate(accuracy):
    axes[0].text(i, v + 1.5, f'{v}%', ha='center', fontweight='bold')

axes[1].bar(models, train_time, color=colors)
axes[1].set_ylabel('Training Time (seconds)')
axes[1].set_title('Training Time by Model')
for i, v in enumerate(train_time):
    label = f'{v:.1f}s' if v > 0 else 'N/A\n(lazy learner)'
    axes[1].text(i, v + max(train_time) * 0.02, label, ha='center', fontweight='bold', fontsize=9)

axes[2].bar(models, inference_time_ms, color=colors)
axes[2].set_ylabel('Inference Time per Sample (ms)')
axes[2].set_title('Inference Time by Model')
for i, v in enumerate(inference_time_ms):
    axes[2].text(i, v + max(inference_time_ms) * 0.02, f'{v:.2f}ms', ha='center', fontweight='bold')

plt.suptitle('Flower Classification: Accuracy vs. Computational Cost Trade-off', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('flower-classification-comparison/results/comparison_chart.png', dpi=150, bbox_inches='tight')
print("Saved flower-classification-comparison/results/comparison_chart.png")
