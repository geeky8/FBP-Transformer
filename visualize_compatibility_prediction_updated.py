import matplotlib.pyplot as plt

models = [
    "Outfit-Transformer\n(Visual Only)",
    "Outfit-Transformer\n(Visual + Text)",
    "FBP-Transformer\n(Proposed)"
]
accuracies = [80, 81, 83.1]
colors = ['#3498db', '#f39c12', '#27ae60']

plt.figure(figsize=(6,5))
bars = plt.bar(models, accuracies, color=colors)

plt.ylim(60, 100)
plt.yticks(range(60, 101, 5))
plt.ylabel("Compatibility Accuracy (%)")
plt.title("Outfit Compatibility Prediction", pad=30)

# Annotate improvements
plt.text(1, 81 + 1, "+1.0%", ha='center', color='brown', fontsize=14, fontweight='bold')
plt.text(2, 83.1 + 1, "+3.1%", ha='center', color='brown', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig("results/figures/compatibility_prediction_baseline.png", dpi=300, bbox_inches='tight')
plt.show()
