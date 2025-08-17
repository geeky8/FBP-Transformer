import torch
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from models.gated_fusion_transformer import GatedFusion
from models.compatibility_ranker import CompatibilityRanker
from utils.data_loaders import load_test_items
import json

def test_compatibility_prediction(
    model_path: str = 'models/checkpoints/gated_fusion_latest.pth',
    test_items_path: str = 'data/deep_fashion_data/test_items.json',
    num_samples: int = 5
):
    """Test compatibility prediction with sample items"""
    
    # Initialize model
    model = GatedFusion(embedding_dim=512)
    if Path(model_path).exists():
        model.load_state_dict(torch.load(model_path)['model_state_dict'])
    model.eval()
    
    # Initialize ranker
    ranker = CompatibilityRanker(model)
    
    # Load test items
    test_items = load_test_items(test_items_path)
    
    # Sample some items for testing
    query_items = test_items[:num_samples]
    candidate_items = test_items[num_samples:num_samples*2]
    
    print(f"\nTesting compatibility prediction with {num_samples} sample items...")
    
    results = []
    
    for i, query_item in enumerate(query_items):
        print(f"\nQuery Item {i+1}: {query_item['description']}")
        
        # Get embeddings
        query_clip = torch.tensor(query_item['clip_embedding'])
        query_face = torch.tensor(query_item['face_embedding'])
        query_body = torch.tensor(query_item['body_embedding'])
        query_text = torch.tensor(query_item['text_embedding'])
        
        # Prepare candidate items
        candidate_data = [
            (
                torch.tensor(item['clip_embedding']),
                torch.tensor(item['face_embedding']),
                torch.tensor(item['body_embedding']),
                torch.tensor(item['text_embedding'])
            )
            for item in candidate_items
        ]
        
        # Get compatibility scores
        compatibility_scores = ranker.compute_compatibility_scores(
            query_clip, query_face, query_body, query_text, candidate_data
        )
        
        # Get explanations for most compatible item
        max_score_idx = np.argmax(compatibility_scores)
        explanation = ranker.explain_compatibility(
            query_clip,
            torch.tensor(candidate_items[max_score_idx]['clip_embedding']),
            query_face,
            torch.tensor(candidate_items[max_score_idx]['face_embedding']),
            query_body,
            torch.tensor(candidate_items[max_score_idx]['body_embedding'])
        )
        
        print(f"Most compatible item: {candidate_items[max_score_idx]['description']}")
        print(f"Compatibility score: {explanation['compatibility_score']:.3f}")
        print("\nModality importance:")
        for modality, importance in explanation['modality_importance'].items():
            print(f"- {modality}: {importance:.3f}")
        
        # Store results
        results.append({
            'query_item': query_item['description'],
            'candidates': [
                {
                    'description': cand['description'],
                    'score': score
                }
                for cand, score in zip(candidate_items, compatibility_scores)
            ],
            'explanation': explanation
        })
    
    # Save results
    Path('results').mkdir(exist_ok=True)
    with open('results/compatibility_test_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # Visualize compatibility matrix
    compatibility_matrix = np.zeros((num_samples, num_samples))
    for i, result in enumerate(results):
        for j, candidate in enumerate(result['candidates']):
            compatibility_matrix[i, j] = candidate['score']
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        compatibility_matrix,
        annot=True,
        fmt='.2f',
        cmap='RdYlBu_r',
        xticklabels=[f'Candidate {i+1}' for i in range(num_samples)],
        yticklabels=[f'Query {i+1}' for i in range(num_samples)]
    )
    plt.title('Item Compatibility Matrix')
    plt.tight_layout()
    plt.savefig('results/compatibility_matrix_test.png')
    plt.close()
    
    print("\nResults saved to:")
    print("- results/compatibility_test_results.json")
    print("- results/compatibility_matrix_test.png")

if __name__ == '__main__':
    test_compatibility_prediction()
