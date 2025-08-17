import matplotlib.pyplot as plt

models = [
    "Outfit-Transformer\n(Visual Only)",
    "Outfit-Transformer\n(Visual + Text)",
    "FBP-Transformer\n(Proposed)"
]
accuracies = [75, 75, 79.2]
colors = ['#3498db', '#f39c12', '#27ae60']

plt.figure(figsize=(6,5))
bars = plt.bar(models, accuracies, color=colors)

plt.ylim(50, 100)
plt.yticks(range(50, 101, 5))
plt.ylabel("Fill-in-the-Blank Accuracy (%)")
plt.title("Outfit Complementary Item Retrieval", pad=30)

# Annotate improvement
plt.text(2, 79.2 + 1, "+4.2%", ha='center', color='brown', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig("results/figures/compatibility_baseline.png", dpi=300, bbox_inches='tight')
plt.show()
