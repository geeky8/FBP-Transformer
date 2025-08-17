import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import json
from pathlib import Path
import pandas as pd

def plot_compatibility_matrix(results_path: str = 'results/compatibility_test_results.json'):
    """
    Generate visualizations for compatibility results
    """
    # Load results
    with open(results_path, 'r') as f:
        results = json.load(f)
    
    # Create directory for visualizations
    Path('results/figures').mkdir(parents=True, exist_ok=True)
    
    # 1. Compatibility Matrix Heatmap
    num_items = len(results)
    compatibility_matrix = np.zeros((num_items, num_items))
    item_labels = []
    
    for i, result in enumerate(results):
        item_labels.append(result['query_item'])
        for j, candidate in enumerate(result['candidates']):
            compatibility_matrix[i, j] = candidate['score']
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        compatibility_matrix,
        annot=True,
        fmt='.3f',
        cmap='RdYlBu_r',
        center=0.5,
        xticklabels=[c['description'] for c in results[0]['candidates']],
        yticklabels=item_labels
    )
    plt.title('Item Compatibility Matrix')
    plt.xlabel('Candidate Items')
    plt.ylabel('Query Items')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig('results/figures/compatibility_matrix_detailed.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Modality Importance Analysis
    modality_data = {
        'Query Item': [],
        'Modality': [],
        'Importance': []
    }
    
    for result in results:
        for modality, importance in result['explanation']['modality_importance'].items():
            modality_data['Query Item'].append(result['query_item'])
            modality_data['Modality'].append(modality.upper())
            modality_data['Importance'].append(importance)
    
    df = pd.DataFrame(modality_data)
    
    plt.figure(figsize=(12, 6))
    sns.barplot(
        data=df,
        x='Query Item',
        y='Importance',
        hue='Modality',
        palette='Set2'
    )
    plt.title('Modality Importance by Query Item')
    plt.xticks(rotation=45, ha='right')
    plt.ylabel('Importance Score')
    plt.legend(title='Modality', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig('results/figures/modality_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Score Distribution
    all_scores = []
    for result in results:
        all_scores.extend([c['score'] for c in result['candidates']])
    
    plt.figure(figsize=(10, 6))
    sns.histplot(all_scores, bins=20, kde=True)
    plt.title('Distribution of Compatibility Scores')
    plt.xlabel('Compatibility Score')
    plt.ylabel('Count')
    plt.axvline(np.mean(all_scores), color='r', linestyle='--', label=f'Mean: {np.mean(all_scores):.3f}')
    plt.legend()
    plt.tight_layout()
    plt.savefig('results/figures/score_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("\nVisualizations saved:")
    print("1. Detailed compatibility matrix: results/figures/compatibility_matrix_detailed.png")
    print("2. Modality importance analysis: results/figures/modality_importance.png")
    print("3. Score distribution: results/figures/score_distribution.png")
    
    # Print summary statistics
    print("\nSummary Statistics:")
    print(f"Average compatibility score: {np.mean(all_scores):.3f}")
    print(f"Standard deviation: {np.std(all_scores):.3f}")
    print(f"Min score: {np.min(all_scores):.3f}")
    print(f"Max score: {np.max(all_scores):.3f}")
    
    # Calculate average modality importance
    print("\nAverage Modality Importance:")
    avg_importance = df.groupby('Modality')['Importance'].mean()
    for modality, importance in avg_importance.items():
        print(f"{modality}: {importance:.3f}")

if __name__ == '__main__':
    plot_compatibility_matrix()
