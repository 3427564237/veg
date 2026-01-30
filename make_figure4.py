"""Generate Figure 4: Misclassified test images grid."""

import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

# Error details from error_report.json
errors = [
    {
        "file": "dataset_64x64/test/Ginger/Ginger_fromTempTest_20251228_043518_000161.jpg",
        "true": "Ginger",
        "pred": "Carrot",
        "confidence": 0.637
    },
    {
        "file": "dataset_64x64/test/Ginger/IMG_20251227_170003.jpg",
        "true": "Ginger",
        "pred": "Potato",
        "confidence": 0.923
    },
    {
        "file": "dataset_64x64/test/Onion/Onion_fromTempTest_20251228_043518_000003.jpg",
        "true": "Onion",
        "pred": "Ginger",
        "confidence": 0.978
    },
    {
        "file": "dataset_64x64/test/Potato/图片_20251227181517_1479_59.jpg",
        "true": "Potato",
        "pred": "Ginger",
        "confidence": 0.997
    },
    {
        "file": "dataset_64x64/test/Potato/图片_20251227181529_1489_59.jpg",
        "true": "Potato",
        "pred": "Ginger",
        "confidence": 0.711
    },
    {
        "file": "dataset_64x64/test/Potato/图片_20251227181532_1491_59.jpg",
        "true": "Potato",
        "pred": "Radish",
        "confidence": 0.965
    }
]

root = Path(__file__).parent

# Create figure: 2 rows x 3 columns
fig, axes = plt.subplots(2, 3, figsize=(10, 7))
axes = axes.flatten()

for idx, err in enumerate(errors):
    img_path = root / err["file"]
    img = Image.open(img_path)
    
    ax = axes[idx]
    ax.imshow(img)
    ax.axis("off")
    
    # Title: Ground Truth
    ax.set_title(f"GT: {err['true']}", fontsize=11, fontweight='bold', color='green')
    
    # Label below: Prediction with confidence
    ax.text(
        0.5, -0.12, 
        f"Pred: {err['pred']} ({err['confidence']*100:.1f}%)",
        transform=ax.transAxes,
        ha='center', va='top',
        fontsize=10, color='red', fontweight='bold'
    )

plt.tight_layout()
plt.subplots_adjust(hspace=0.35)

# Save figure
output_path = root / "figure4_misclassified.png"
plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig(root / "figure4_misclassified.pdf", bbox_inches='tight', facecolor='white')
print(f"Saved: {output_path}")
print(f"Saved: {root / 'figure4_misclassified.pdf'}")

plt.show()
