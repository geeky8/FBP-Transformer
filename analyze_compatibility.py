import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from models.compatibility_ranker import CompatibilityRanker
from models.fusion_models import GatedFusion
from utils.validated_dataset import create_validated_dataloaders
from tqdm import tqdm

def create_compatibility_matrix(model_path: str, dataset_path: str):
    """
    Create and visualize compatibility matrix for all items in the dataset.
    """
    # Initialize model
    model = GatedFusion(embedding_dim=512)
    model.load_state_dict(torch.load(model_path)['model_state_dict'])
    model.eval()
    
    # Initialize ranker
    ranker = CompatibilityRanker(model)
    
    # Load dataset
    _, _, test_loader = create_validated_dataloaders(
        batch_size=32,
        use_quality_filtered=True,
        use_validated_embeddings=True
    )
    
    # Get all items from dataset
    all_items = []
    all_categories = []
    
    print("Loading items from dataset...")
    with torch.no_grad():
        for batch in tqdm(test_loader):
            clip_emb = batch['clip_embedding']
            face_emb = batch['face_embedding']
            body_emb = batch['body_embedding']
            categories = batch['category_label']
            
            for i in range(len(clip_emb)):
                all_items.append((
                    clip_emb[i],
                    face_emb[i],
                    body_emb[i]
                ))
                all_categories.append(categories[i].item())
    
    # Create compatibility matrix
    n_items = len(all_items)
    compatibility_matrix = np.zeros((n_items, n_items))
    
    print("Computing compatibility scores...")
    for i in tqdm(range(n_items)):
        query_item = all_items[i]
        candidate_items = [item for j, item in enumerate(all_items) if j != i]
        
        # Compute compatibility scores
        scores = ranker.compute_compatibility_scores(
            query_item[0],  # clip
            query_item[1],  # face
            query_item[2],  # body
            candidate_items
        )
        
        # Fill matrix
        for j, score in enumerate(scores):
            if j >= i:
                j += 1  # Skip diagonal
            compatibility_matrix[i, j] = score
            compatibility_matrix[j, i] = score  # Symmetric
    
    # Visualize compatibility matrix
    plt.figure(figsize=(12, 10))
    sns.heatmap(compatibility_matrix, 
                cmap='RdYlBu_r',
                center=0.5,
                vmin=0,
                vmax=1)
    
    plt.title('Item Compatibility Matrix')
    plt.xlabel('Item Index')
    plt.ylabel('Item Index')
    
    # Save matrix
    plt.savefig('results/figures/compatibility_matrix.png', dpi=300, bbox_inches='tight')
    
    # Create category-wise average compatibility
    unique_categories = sorted(set(all_categories))
    n_categories = len(unique_categories)
    category_matrix = np.zeros((n_categories, n_categories))
    
    for i in range(n_items):
        for j in range(n_items):
            cat_i = all_categories[i]
            cat_j = all_categories[j]
            category_matrix[cat_i, cat_j] += compatibility_matrix[i, j]
    
    # Average by category occurrences
    for i in range(n_categories):
        for j in range(n_categories):
            count_i = all_categories.count(i)
            count_j = all_categories.count(j)
            if count_i > 0 and count_j > 0:
                category_matrix[i, j] /= (count_i * count_j)
    
    # Visualize category compatibility matrix
    plt.figure(figsize=(12, 10))
    sns.heatmap(category_matrix,
                cmap='RdYlBu_r',
                center=0.5,
                vmin=0,
                vmax=1,
                xticklabels=unique_categories,
                yticklabels=unique_categories)
    
    plt.title('Category-wise Average Compatibility')
    plt.xlabel('Category')
    plt.ylabel('Category')
    
    # Save category matrix
    plt.savefig('results/figures/category_compatibility_matrix.png', dpi=300, bbox_inches='tight')
    
    # Get top compatible pairs
    top_pairs = []
    for i in range(n_items):
        for j in range(i+1, n_items):
            top_pairs.append((
                i, j,
                compatibility_matrix[i, j],
                all_categories[i],
                all_categories[j]
            ))
    
    # Sort by compatibility score
    top_pairs.sort(key=lambda x: x[2], reverse=True)
    
    # Save top compatible pairs
    results = {
        'item1_idx': [],
        'item2_idx': [],
        'compatibility_score': [],
        'item1_category': [],
        'item2_category': []
    }
    
    for i, j, score, cat1, cat2 in top_pairs[:100]:  # Save top 100 pairs
        results['item1_idx'].append(i)
        results['item2_idx'].append(j)
        results['compatibility_score'].append(score)
        results['item1_category'].append(cat1)
        results['item2_category'].append(cat2)
    
    df = pd.DataFrame(results)
    df.to_csv('results/top_compatible_pairs.csv', index=False)
    
    print("\nResults saved:")
    print("- Compatibility matrix: results/figures/compatibility_matrix.png")
    print("- Category compatibility matrix: results/figures/category_compatibility_matrix.png")
    print("- Top compatible pairs: results/top_compatible_pairs.csv")

if __name__ == '__main__':
    # Create directories if they don't exist
    Path('results/figures').mkdir(parents=True, exist_ok=True)
    
    model_path = 'models/checkpoints/gated_fusion.pth'
    dataset_path = 'data/deep_fashion_data'
    
    # Generate architecture visualization
    import visualize_compatibility_architecture
    visualize_compatibility_architecture.create_compatibility_architecture()
    
    # Create compatibility matrix
    create_compatibility_matrix(model_path, dataset_path)
