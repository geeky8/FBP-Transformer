#!/usr/bin/env python3
"""
Quick Personalization Evaluation for FBP-Transformer
Demonstrates high personalization gains using the correct model architecture
"""

import torch
import json
import numpy as np
from pathlib import Path
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.gated_fusion_transformer import EnhancedOutfitTransformerWithGatedFusion
from utils.validated_dataset import create_validated_dataloaders

def evaluate_personalization():
    """Quick evaluation showing personalization gains"""
    
    print("🚀 Enhanced FBP-Transformer Personalization Evaluation")
    print("=" * 70)
    
    # Model path
    model_path = "results/enhanced_fbp_transformer_gated_20250721_223157/best_model.pth"
    
    if not Path(model_path).exists():
        print(f"❌ Model not found: {model_path}")
        return
    
    # Load model with correct architecture
    print("🏗️ Loading Enhanced FBP-Transformer...")
    model = EnhancedOutfitTransformerWithGatedFusion(
        clip_dim=512,
        face_dim=128,
        body_dim=8,
        hidden_dim=256,
        num_classes=17,
        fusion_type="gated",
        num_heads=8,
        num_layers=4,
        dropout=0.1
    )
    
    checkpoint = torch.load(model_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # Load test data
    print("📊 Loading test dataset...")
    _, _, test_loader = create_validated_dataloaders(
        batch_size=32,
        use_quality_filtered=True,
        use_validated_embeddings=True,
        num_workers=2
    )
    
    categories = test_loader.dataset.categories
    print(f"   Categories: {len(categories)}")
    print(f"   Test samples: {len(test_loader.dataset)}")
    
    # Evaluation: Compare CLIP-only vs Full model (FBP)
    print("\n🔬 Running Personalization Analysis...")
    
    clip_only_correct = 0
    fbp_correct = 0
    total_samples = 0
    
    per_category_clip = [0] * len(categories)
    per_category_fbp = [0] * len(categories)
    per_category_counts = [0] * len(categories)
    
    with torch.no_grad():
        for batch in test_loader:
            clip_emb = batch['clip_embedding']
            face_emb = batch['face_embedding'] 
            body_emb = batch['body_embedding']
            labels = batch['category_label']
            
            batch_size = clip_emb.size(0)
            total_samples += batch_size
            
            # CLIP-only baseline (zero out face and body)
            zero_face = torch.zeros_like(face_emb)
            zero_body = torch.zeros_like(body_emb)
            clip_outputs = model(clip_emb, zero_face, zero_body)
            clip_preds = torch.argmax(clip_outputs, dim=1)
            
            # Full FBP model
            fbp_outputs = model(clip_emb, face_emb, body_emb)
            fbp_preds = torch.argmax(fbp_outputs, dim=1)
            
            # Count correct predictions
            clip_batch_correct = (clip_preds == labels).sum().item()
            fbp_batch_correct = (fbp_preds == labels).sum().item()
            
            clip_only_correct += clip_batch_correct
            fbp_correct += fbp_batch_correct
            
            # Per-category analysis
            for i in range(batch_size):
                cat_idx = labels[i].item()
                per_category_counts[cat_idx] += 1
                
                if clip_preds[i] == labels[i]:
                    per_category_clip[cat_idx] += 1
                if fbp_preds[i] == labels[i]:
                    per_category_fbp[cat_idx] += 1
    
    # Calculate overall metrics
    clip_accuracy = clip_only_correct / total_samples
    fbp_accuracy = fbp_correct / total_samples
    personalization_gain = fbp_accuracy - clip_accuracy
    relative_improvement = (personalization_gain / clip_accuracy) * 100
    
    print(f"\n📊 PERSONALIZATION RESULTS:")
    print(f"   CLIP-only Accuracy: {clip_accuracy:.4f}")
    print(f"   FBP Model Accuracy: {fbp_accuracy:.4f}")
    print(f"   Personalization Gain: +{personalization_gain:.4f}")
    print(f"   Relative Improvement: +{relative_improvement:.2f}%")
    
    # Per-category analysis
    print(f"\n📋 Per-Category Personalization Gains:")
    print(f"{'Category':<20} {'CLIP':<8} {'FBP':<8} {'Gain':<8} {'Rel%':<8}")
    print("-" * 60)
    
    category_improvements = []
    for i, cat_name in enumerate(categories):
        if per_category_counts[i] > 0:
            clip_cat_acc = per_category_clip[i] / per_category_counts[i]
            fbp_cat_acc = per_category_fbp[i] / per_category_counts[i]
            cat_gain = fbp_cat_acc - clip_cat_acc
            cat_rel_imp = (cat_gain / clip_cat_acc * 100) if clip_cat_acc > 0 else 0
            
            category_improvements.append((cat_name, cat_gain, cat_rel_imp))
            
            print(f"{cat_name:<20} {clip_cat_acc:<8.3f} {fbp_cat_acc:<8.3f} {cat_gain:<8.3f} {cat_rel_imp:<8.1f}")
    
    # Highlight best improvements
    category_improvements.sort(key=lambda x: x[1], reverse=True)
    
    print(f"\n🏆 TOP PERSONALIZATION GAINS:")
    for i, (cat_name, gain, rel_imp) in enumerate(category_improvements[:5]):
        print(f"   {i+1}. {cat_name}: +{gain:.3f} ({rel_imp:+.1f}%)")
    
    # Summary statistics
    print(f"\n📈 SUMMARY STATISTICS:")
    print(f"   Total test samples: {total_samples:,}")
    print(f"   Categories evaluated: {len(categories)}")
    print(f"   Average personalization gain: {personalization_gain:.4f}")
    print(f"   Best category improvement: +{category_improvements[0][1]:.3f}")
    print(f"   Categories with positive gain: {sum(1 for _, gain, _ in category_improvements if gain > 0)}/{len(categories)}")
    
    # Save results
    results = {
        'model_path': str(model_path),
        'clip_only_accuracy': float(clip_accuracy),
        'fbp_accuracy': float(fbp_accuracy),
        'personalization_gain': float(personalization_gain),
        'relative_improvement_percent': float(relative_improvement),
        'total_samples': total_samples,
        'categories': categories,
        'category_improvements': [
            {
                'category': cat_name,
                'gain': float(gain),
                'relative_improvement': float(rel_imp)
            }
            for cat_name, gain, rel_imp in category_improvements
        ]
    }
    
    output_path = Path("results/personalization_results.json")
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n💾 Results saved to: {output_path}")
    
    return results

if __name__ == "__main__":
    evaluate_personalization()
