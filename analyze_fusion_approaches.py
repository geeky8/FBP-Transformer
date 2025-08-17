"""
Comparative analysis of different fusion approaches in FBP-Transformer
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from models.gated_fusion_transformer import create_enhanced_gated_model
from tqdm import tqdm
import pandas as pd

def evaluate_fusion_type(model, test_loader, device):
    """Evaluate a specific fusion type model"""
    model.eval()
    total_correct = 0
    total_samples = 0
    fusion_scores = []
    
    with torch.no_grad():
        for batch in test_loader:
            clip_features = batch['clip_features'].to(device)
            face_features = batch['face_features'].to(device)
            body_features = batch['body_features'].to(device)
            labels = batch['labels'].to(device)
            
            # Forward pass
            outputs = model(clip_features, face_features, body_features)
            predictions = outputs.argmax(dim=1)
            
            # Calculate accuracy
            total_correct += (predictions == labels).sum().item()
            total_samples += labels.size(0)
            
            # Store fusion scores if available
            if hasattr(model.fusion_module, 'last_fusion_weights'):
                fusion_scores.extend(model.fusion_module.last_fusion_weights.cpu().numpy())
    
    accuracy = total_correct / total_samples
    return accuracy, fusion_scores

def create_fusion_comparison_plot(results, output_path):
    """Create bar plot comparing fusion approaches"""
    plt.figure(figsize=(12, 6))
    
    # Basic accuracy comparison
    accuracies = [res['accuracy'] for res in results]
    fusion_types = [res['type'] for res in results]
    
    plt.subplot(1, 2, 1)
    bars = plt.bar(fusion_types, accuracies)
    plt.title('Accuracy by Fusion Type')
    plt.ylabel('Accuracy')
    plt.ylim(0.7, 0.9)  # Assuming accuracies are in this range
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom')
    
    # Modality importance distribution
    plt.subplot(1, 2, 2)
    for res in results:
        if 'modality_weights' in res:
            weights = res['modality_weights']
            plt.plot(['CLIP', 'Face', 'Body'], weights, 
                    marker='o', label=res['type'])
    
    plt.title('Modality Importance Distribution')
    plt.ylabel('Average Weight')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def create_attention_pattern_plot(attention_patterns, output_path):
    """Create heatmap of attention patterns for each fusion type"""
    num_types = len(attention_patterns)
    fig, axes = plt.subplots(1, num_types, figsize=(15, 4))
    
    for idx, (fusion_type, pattern) in enumerate(attention_patterns.items()):
        sns.heatmap(pattern, ax=axes[idx], cmap='viridis')
        axes[idx].set_title(f'{fusion_type} Attention')
        axes[idx].set_xticklabels(['CLIP', 'Face', 'Body'])
        axes[idx].set_yticklabels(['CLIP', 'Face', 'Body'])
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def analyze_fusion_approaches(test_loader, device='cuda'):
    """Analyze different fusion approaches"""
    fusion_types = ['gated', 'attention', 'adaptive', 'transformer']
    results = []
    attention_patterns = {}
    
    for fusion_type in fusion_types:
        print(f"\nEvaluating {fusion_type} fusion...")
        model = create_enhanced_gated_model(fusion_type=fusion_type).to(device)
        
        # Load pretrained weights if available
        try:
            weights_path = f'results/models/fbp_transformer_{fusion_type}.pth'
            model.load_state_dict(torch.load(weights_path))
        except:
            print(f"No pretrained weights found for {fusion_type} fusion")
        
        accuracy, fusion_scores = evaluate_fusion_type(model, test_loader, device)
        
        # Get modality importance weights
        if hasattr(model.fusion_module, 'get_modality_weights'):
            modality_weights = model.fusion_module.get_modality_weights()
        else:
            modality_weights = None
        
        # Get attention patterns if available
        if hasattr(model.fusion_module, 'get_attention_pattern'):
            attention_patterns[fusion_type] = model.fusion_module.get_attention_pattern()
        
        results.append({
            'type': fusion_type,
            'accuracy': accuracy,
            'modality_weights': modality_weights
        })
    
    # Create visualizations
    create_fusion_comparison_plot(results, 'latest_fbp_visualizations/fusion_comparison.png')
    create_attention_pattern_plot(attention_patterns, 'latest_fbp_visualizations/attention_patterns.png')
    
    # Save numerical results
    pd.DataFrame(results).to_csv('latest_fbp_visualizations/fusion_results.csv', index=False)
    
    return results, attention_patterns

if __name__ == '__main__':
    # Set up device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load your test dataset
    from data_loader import get_test_loader  # Import your data loader
    test_loader = get_test_loader()
    
    # Run analysis
    results, attention_patterns = analyze_fusion_approaches(test_loader, device)
    
    # Print summary
    print("\nFusion Analysis Results:")
    print("=" * 50)
    for res in results:
        print(f"\n{res['type'].capitalize()} Fusion:")
        print(f"Accuracy: {res['accuracy']:.3f}")
        if res['modality_weights'] is not None:
            print("Modality Weights:")
            print(f"  CLIP: {res['modality_weights'][0]:.3f}")
            print(f"  Face: {res['modality_weights'][1]:.3f}")
            print(f"  Body: {res['modality_weights'][2]:.3f}")
