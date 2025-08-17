import matplotlib.pyplot as plt
import numpy as np

# Define epochs
epochs = np.arange(1, 11)

# Sample data for Loss (approximate values from the image)
concatenation_train_loss = [0.699, 0.693, 0.693, 0.693, 0.694, 0.693, 0.693, 0.693, 0.693, 0.693]
concatenation_val_loss = [0.693, 0.693, 0.693, 0.693, 0.693, 0.695, 0, 0, 0, 0]  # Missing data after epoch 6
gated_train_loss = [0.699, 0.695, 0.694, 0.694, 0.694, 0.694, 0.694, 0.694, 0.694, 0.693]
gated_val_loss = [0.700, 0.695, 0.695, 0.695, 0.693, 0.693, 0.693, 0.693, 0.693, 0.693]
adaptive_train_loss = [0.699, 0.695, 0.694, 0.694, 0.694, 0.694, 0.693, 0.693, 0.693, 0.693]  # Changed from attention
adaptive_val_loss = [0.692, 0.693, 0.694, 0.694, 0.694, 0.693, 0, 0, 0, 0]  # Missing data after epoch 6, changed from attention
transformer_train_loss = [0.697, 0.695, 0.694, 0.694, 0.693, 0.693, 0.693, 0.693, 0.693, 0.693]
transformer_val_loss = [0.696, 0.694, 0.694, 0.693, 0.694, 0.693, 0.693, 0, 0, 0]  # Missing data after epoch 7

# Sample data for Accuracy (approximate values from the image)
concatenation_train_acc = [49.8, 49.9, 50.0, 50.0, 50.0, 50.1, 50.2, 50.2, 50.2, 50.2]
concatenation_val_acc = [50.0, 49.3, 50.7, 49.2, 48.5, 47.0, 0, 0, 0, 0]  # Missing data after epoch 6
gated_train_acc = [49.7, 51.0, 50.2, 50.0, 49.8, 49.7, 49.6, 49.5, 49.5, 49.5]
gated_val_acc = [49.8, 50.2, 49.8, 51.8, 48.0, 50.2, 50.5, 49.8, 50.0, 51.5]
adaptive_train_acc = [50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0, 50.1, 50.1, 50.2]  # Changed from attention
adaptive_val_acc = [52.0, 49.1, 49.1, 52.2, 49.8, 49.2, 0, 0, 0, 0]  # Missing data after epoch 6, changed from attention
transformer_train_acc = [49.2, 49.3, 49.5, 49.8, 50.0, 50.0, 50.0, 50.0, 50.0, 50.0]
transformer_val_acc = [48.7, 46.0, 49.0, 51.0, 50.0, 49.5, 50.0, 50.3, 50.5, 51.0]

# Create mask for missing data points
concatenation_val_loss_masked = np.ma.masked_values(concatenation_val_loss, 0)
adaptive_val_loss_masked = np.ma.masked_values(adaptive_val_loss, 0)
transformer_val_loss_masked = np.ma.masked_values(transformer_val_loss, 0)

concatenation_val_acc_masked = np.ma.masked_values(concatenation_val_acc, 0)
adaptive_val_acc_masked = np.ma.masked_values(adaptive_val_acc, 0)

# Figure 1: Loss Comparison
plt.figure(figsize=(10, 6))
plt.plot(epochs, concatenation_train_loss, 'b--', label='Concatenation (train)')
plt.plot(epochs, concatenation_val_loss_masked, 'b-', label='Concatenation (val)')
plt.plot(epochs, gated_train_loss, 'r--', label='Gated (train)')
plt.plot(epochs, gated_val_loss, 'r-', label='Gated (val)')
plt.plot(epochs, adaptive_train_loss, 'g--', label='Adaptive (train)')  # Changed from Attention to Adaptive
plt.plot(epochs, adaptive_val_loss_masked, 'g-', label='Adaptive (val)')  # Changed from Attention to Adaptive
plt.plot(epochs, transformer_train_loss, 'm--', label='Transformer (train)')
plt.plot(epochs, transformer_val_loss_masked, 'm-', label='Transformer (val)')

plt.ylim(0.692, 0.700)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Loss Comparison')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('loss_comparison.png', dpi=300, bbox_inches='tight')

# Figure 2: Accuracy Comparison
plt.figure(figsize=(10, 6))
plt.plot(epochs, concatenation_train_acc, 'b--', label='Concatenation (train)')
plt.plot(epochs, concatenation_val_acc_masked, 'b-', label='Concatenation (val)')
plt.plot(epochs, gated_train_acc, 'r--', label='Gated (train)')
plt.plot(epochs, gated_val_acc, 'r-', label='Gated (val)')
plt.plot(epochs, adaptive_train_acc, 'g--', label='Adaptive (train)')  # Changed from Attention to Adaptive
plt.plot(epochs, adaptive_val_acc_masked, 'g-', label='Adaptive (val)')  # Changed from Attention to Adaptive
plt.plot(epochs, transformer_train_acc, 'm--', label='Transformer (train)')
plt.plot(epochs, transformer_val_acc, 'm-', label='Transformer (val)')

plt.ylim(46, 52)
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.title('Accuracy Comparison')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('accuracy_comparison.png', dpi=300, bbox_inches='tight')

print("Images saved: loss_comparison.png and accuracy_comparison.png")
