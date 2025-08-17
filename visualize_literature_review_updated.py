import matplotlib.pyplot as plt
import numpy as np

characteristics = [
    "Personalization",
    "Compatibility\nPrediction",
    "Complementary\nRetrieval",
    "Fusion Approach",
    "Cross-Attention"
]

# Define papers
papers = [
    "Our Work (FBP-Transformer, 2025)",
    "PersonalFashion (2024)",
    "StyleFusion (2024)",
    "FashionVibes (2023)",
    "OutfitTransformer (2023)",
    "FashionGPT (2023)",
    "MultiModal-Fashion (2023)",
    "PersonalStyle (2023)",
    "BipartiteGCN (2022)",
    "StyleGAN-CLIP (2022)",
    "FashionBERT-v2 (2022)",
    "OutfitGNN (2022)",
    "PersonalFit (2021)",
    "FashionVLP (2021)",
    "StyleRecom (2021)",
]
fusion_names = [
    "Gated Fusion",
    "Hierarchical Attention",
    "Hierarchical Attention",
    "Concat",
    "Transformer",
    "Transformer",
    "Hierarchical Attention",
    "Hierarchical Attention",
    "Concat",
    "Concat",
    "Concat",
    "Hierarchical Attention",
    "Concat",
    "Concat",
    "Concat",
]

# Matrix: 1=Tick, 0=Cross (no partial)
raw = [
    [1, 1, 1, 1, 1],
    [1, 1, 1, 1, 0],
    [0, 1, 1, 1, 1],
    [0, 1, 1, 0, 1],
    [0, 1, 1, 1, 1],
    [0, 1, 0, 1, 1],
    [0, 1, 1, 1, 1],
    [1, 1, 0, 1, 0],
    [0, 1, 1, 0, 0],
    [0, 1, 0, 0, 0],
    [0, 1, 1, 0, 1],
    [0, 1, 1, 1, 1],
    [1, 1, 0, 0, 0],
    [0, 1, 1, 0, 1],
    [0, 1, 0, 0, 0],
]

# Symbolic annotation
symbol_map = {1: "✓", 0: "✗"}
annot = []
for i, row in enumerate(raw):
    annot_row = []
    for j, val in enumerate(row):
        if j == 3:
            annot_row.append(fusion_names[i])
        else:
            annot_row.append(symbol_map[val])
    annot.append(annot_row)

fig, ax = plt.subplots(figsize=(13, 8))
table = ax.table(
    cellText=annot,
    rowLabels=papers,
    colLabels=characteristics,
    cellLoc='center',
    loc='center',
    colWidths=[0.16, 0.18, 0.18, 0.18, 0.18]
)
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 1.6)
ax.axis('off')

plt.tight_layout()
plt.savefig('results/figures/literature_review_comparison.png', dpi=300, bbox_inches='tight')
print("Updated literature review comparison saved as results/figures/literature_review_comparison.png")
