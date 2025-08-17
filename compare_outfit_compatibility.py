import matplotlib.pyplot as plt
import numpy as np
import json
from pathlib import Path

def plot_model_comparison():
    # Model performance data (replace with your actual results)
    models = ['Visual Only\n(Baseline)', 'Visual + Text\n(Standard)', 'FBP-Transformer\n(Proposed)']
    compatibility_scores = [48.7, 49.3, 50.3]  # Example scores
    retrieval_scores = [24.0, 24.0, 25.0]  # Example scores
    
    # Set up the plot style
    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['axes.grid'] = True
    plt.rcParams['grid.alpha'] = 0.3
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Bar width and positions
    width = 0.6
    x = np.arange(len(models))
    
    # Plot outfit compatibility
    bars1 = ax1.bar(x, compatibility_scores, width, color=['#3498db', '#e67e22', '#2ecc71'])
    ax1.set_title('(a) Outfit Compatibility Prediction', pad=20, fontsize=12)
    ax1.set_ylabel('Compatibility Accuracy (%)')
    ax1.set_ylim(47.0, 51.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models)
    
    # Add improvement percentages for compatibility
    baseline = compatibility_scores[0]
    for i, v in enumerate(compatibility_scores):
        if i > 0:  # Skip baseline
            improvement = ((v - baseline) / baseline) * 100
            ax1.text(i, v + 0.1, f'+{improvement:.1f}%', 
                    ha='center', va='bottom', color='#e74c3c')
    
    # Plot retrieval performance
    bars2 = ax2.bar(x, retrieval_scores, width, color=['#3498db', '#e67e22', '#2ecc71'])
    ax2.set_title('(b) Item Retrieval Performance', pad=20, fontsize=12)
    ax2.set_ylabel('Fill-in-the-Blank Accuracy (%)')
    ax2.set_ylim(23.0, 26.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(models)
    
    # Add improvement percentages for retrieval
    baseline = retrieval_scores[0]
    for i, v in enumerate(retrieval_scores):
        if i > 0:  # Skip baseline
            improvement = ((v - baseline) / baseline) * 100
            ax2.text(i, v + 0.1, f'+{improvement:.1f}%',
                    ha='center', va='bottom', color='#e74c3c')
    
    # Adjust layout and save
    plt.tight_layout()
    plt.savefig('results/comparison_chart.png', dpi=300, bbox_inches='tight')
    plt.close()

if __name__ == '__main__':
    # Create results directory if it doesn't exist
    Path('results').mkdir(exist_ok=True)
    
    # Generate the comparison plot
    plot_model_comparison()
    print("Comparison chart saved as results/comparison_chart.png")
