import matplotlib.pyplot as plt
import numpy as np

def recreate_compatibility_prediction_chart():
    # Data
    models = ['FBP-Transformer', 'Type-Aware', 'SCE-Net', 'CSA-Net', 'OutfitTransformer']
    auc_scores = [0.973, 0.860, 0.910, 0.910, 0.930]
    
    # Colors
    colors = ['#3498db', '#f39c12', '#2ecc71', '#e74c3c', '#9b59b6']
    
    # Create the figure and axis
    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, auc_scores, color=colors)
    
    # Add values on top of bars
    for i, bar in enumerate(bars):
        plt.text(bar.get_x() + bar.get_width()/2, 
                bar.get_height() + 0.005, 
                f'{auc_scores[i]:.3f}', 
                ha='center', fontsize=12)
    
    # Customize plot
    plt.title('Compatibility Prediction (AUC)', fontsize=16)
    plt.ylim(0.8, 1.0)
    plt.ylabel('AUC', fontsize=14)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    # Save the figure
    plt.savefig('results/compatibility_prediction_auc.png', dpi=300)
    print("Saved compatibility prediction chart")

def recreate_complementary_item_retrieval_chart():
    # Data
    models = ['FBP-Transformer', 'Type-Aware', 'SCE-Net', 'CSA-Net', 'OutfitTransformer']
    accuracy_scores = [0.708, 0.578, 0.591, 0.637, 0.671]
    
    # Colors
    colors = ['#3498db', '#f39c12', '#2ecc71', '#e74c3c', '#9b59b6']
    
    # Create the figure and axis
    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, accuracy_scores, color=colors)
    
    # Add values on top of bars
    for i, bar in enumerate(bars):
        plt.text(bar.get_x() + bar.get_width()/2, 
                bar.get_height() + 0.005, 
                f'{accuracy_scores[i]:.3f}', 
                ha='center', fontsize=12)
    
    # Customize plot
    plt.title('Complementary Item Retrieval (AUC)', fontsize=16)
    plt.ylim(0.5, 0.8)
    plt.ylabel('Accuracy', fontsize=14)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    # Save the figure
    plt.savefig('results/complementary_item_retrieval_auc.png', dpi=300)
    print("Saved complementary item retrieval chart")

if __name__ == "__main__":
    # Ensure results directory exists
    import os
    os.makedirs('results', exist_ok=True)
    
    recreate_compatibility_prediction_chart()
    recreate_complementary_item_retrieval_chart()
    
    print("Charts regenerated with corrected labels")
