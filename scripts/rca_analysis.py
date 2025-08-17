#!/usr/bin/env python3
"""
Root Cause Analysis: Why Face and Body Embeddings Don't Affect Transformer Ratings
"""

import torch
import numpy as np
import json
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.outfit_transformer import OutfitTransformerWithFace
from utils.dataset import DeepFashionDataset
from torch.utils.data import DataLoader

def analyze_embedding_quality():
    """Analyze the quality and characteristics of face/body embeddings"""
    print("="*80)
    print("EMBEDDING QUALITY ANALYSIS")
    print("="*80)
    
    # Load a sample of data
    dataset = DeepFashionDataset("data/deep_fashion_data", split="test")
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False)
    
    face_embeddings = []
    body_embeddings = []
    clip_embeddings = []
    
    print("Collecting embedding statistics...")
    for batch in dataloader:
        face_embeddings.append(batch["face_embeddings"])
        body_embeddings.append(batch["body_embeddings"])
        clip_embeddings.append(batch["clip_features"])
    
    face_embeddings = torch.cat(face_embeddings, dim=0)
    body_embeddings = torch.cat(body_embeddings, dim=0)
    clip_embeddings = torch.cat(clip_embeddings, dim=0)
    
    print(f"\nEmbedding Statistics:")
    print(f"Face embeddings shape: {face_embeddings.shape}")
    print(f"Body embeddings shape: {body_embeddings.shape}")
    print(f"CLIP embeddings shape: {clip_embeddings.shape}")
    
    # Analyze face embeddings
    face_mean = face_embeddings.mean(dim=0)
    face_std = face_embeddings.std(dim=0)
    face_zeros = (face_embeddings == 0).float().mean()
    
    print(f"\nFace Embeddings Analysis:")
    print(f"  Mean norm: {face_embeddings.norm(dim=1).mean():.4f}")
    print(f"  Std norm: {face_embeddings.norm(dim=1).std():.4f}")
    print(f"  Zero embeddings: {face_zeros:.2%}")
    print(f"  Mean values: {face_mean.mean():.4f} ± {face_mean.std():.4f}")
    
    # Analyze body embeddings
    body_mean = body_embeddings.mean(dim=0)
    body_std = body_embeddings.std(dim=0)
    body_zeros = (body_embeddings == 0).float().mean()
    
    print(f"\nBody Embeddings Analysis:")
    print(f"  Mean norm: {body_embeddings.norm(dim=1).mean():.4f}")
    print(f"  Std norm: {body_embeddings.norm(dim=1).std():.4f}")
    print(f"  Zero embeddings: {body_zeros:.2%}")
    print(f"  Mean values: {body_mean.mean():.4f} ± {body_mean.std():.4f}")
    
    # Analyze CLIP embeddings
    clip_mean = clip_embeddings.mean(dim=0)
    clip_std = clip_embeddings.std(dim=0)
    
    print(f"\nCLIP Embeddings Analysis:")
    print(f"  Mean norm: {clip_embeddings.norm(dim=1).mean():.4f}")
    print(f"  Std norm: {clip_embeddings.norm(dim=1).std():.4f}")
    print(f"  Mean values: {clip_mean.mean():.4f} ± {clip_mean.std():.4f}")
    
    return {
        "face_embeddings": face_embeddings,
        "body_embeddings": body_embeddings,
        "clip_embeddings": clip_embeddings,
        "face_zeros": face_zeros,
        "body_zeros": body_zeros
    }

def analyze_fusion_mechanism():
    """Analyze the fusion mechanism in the enhanced model"""
    print("\n" + "="*80)
    print("FUSION MECHANISM ANALYSIS")
    print("="*80)
    
    # Create model
    model = OutfitTransformerWithFace(
        clip_dim=512,
        face_dim=128,
        body_dim=8,
        hidden_dim=512,
        num_classes=2
    )
    
    # Create dummy inputs
    batch_size = 4
    num_items = 3
    
    clip_features = torch.randn(batch_size, num_items, 512)
    face_embeddings = torch.randn(batch_size, num_items, 128)
    body_embeddings = torch.randn(batch_size, num_items, 8)
    
    print(f"Input shapes:")
    print(f"  CLIP features: {clip_features.shape}")
    print(f"  Face embeddings: {face_embeddings.shape}")
    print(f"  Body embeddings: {body_embeddings.shape}")
    
    # Analyze the fusion process step by step
    with torch.no_grad():
        # Step 1: Handle face/body embeddings
        if face_embeddings.dim() == 3:
            face_embeddings_agg = face_embeddings.mean(dim=1)  # [batch_size, face_dim]
        if body_embeddings.dim() == 3:
            body_embeddings_agg = body_embeddings.mean(dim=1)  # [batch_size, body_dim]
        
        print(f"\nAfter aggregation:")
        print(f"  Face embeddings: {face_embeddings_agg.shape}")
        print(f"  Body embeddings: {body_embeddings_agg.shape}")
        
        # Step 2: Project CLIP embeddings
        x = model.clip_projection(clip_features)  # [batch_size, num_items, hidden_dim]
        print(f"  Projected CLIP: {x.shape}")
        
        # Step 3: Project face/body embeddings
        face_projected = model.face_projection(face_embeddings_agg)  # [batch_size, hidden_dim]
        body_projected = model.body_projection(body_embeddings_agg)  # [batch_size, hidden_dim]
        print(f"  Projected face: {face_projected.shape}")
        print(f"  Projected body: {body_projected.shape}")
        
        # Step 4: Expand face/body to all items
        face_expanded = face_projected.unsqueeze(1).expand(-1, num_items, -1)
        body_expanded = body_projected.unsqueeze(1).expand(-1, num_items, -1)
        print(f"  Expanded face: {face_expanded.shape}")
        print(f"  Expanded body: {body_expanded.shape}")
        
        # Step 5: Concatenate all
        x_concat = torch.cat([x, face_expanded, body_expanded], dim=-1)
        print(f"  Concatenated: {x_concat.shape}")
        
        # Step 6: Fusion
        x_fused = model.fusion(x_concat)
        print(f"  After fusion: {x_fused.shape}")
        
        # Analyze the impact
        print(f"\nFusion Analysis:")
        print(f"  CLIP contribution: {x.norm().item():.4f}")
        print(f"  Face contribution: {face_expanded.norm().item():.4f}")
        print(f"  Body contribution: {body_expanded.norm().item():.4f}")
        print(f"  Fused output: {x_fused.norm().item():.4f}")
        
        # Check if face/body embeddings are being diluted
        face_ratio = face_expanded.norm() / x.norm()
        body_ratio = body_expanded.norm() / x.norm()
        print(f"  Face/CLIP ratio: {face_ratio:.4f}")
        print(f"  Body/CLIP ratio: {body_ratio:.4f}")

def analyze_training_impact():
    """Analyze how training affects the fusion mechanism"""
    print("\n" + "="*80)
    print("TRAINING IMPACT ANALYSIS")
    print("="*80)
    
    # Check if we have trained models
    import glob
    enhanced_models = glob.glob("results/compatibility_enhanced_*/best_model.pt")
    
    if enhanced_models:
        model_path = enhanced_models[0]
        print(f"Analyzing trained model: {model_path}")
        
        # Load model
        model = OutfitTransformerWithFace(
            clip_dim=512,
            face_dim=128,
            body_dim=8,
            hidden_dim=512,
            num_classes=2
        )
        
        checkpoint = torch.load(model_path, map_location='cpu')
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        
        # Analyze the learned projections
        print(f"\nLearned Projection Weights:")
        
        # Face projection weights
        face_weights = model.face_projection.weight.data
        face_bias = model.face_projection.bias.data
        print(f"  Face projection weights: {face_weights.shape}")
        print(f"  Face projection bias: {face_bias.shape}")
        print(f"  Face weights norm: {face_weights.norm():.4f}")
        print(f"  Face bias norm: {face_bias.norm():.4f}")
        
        # Body projection weights
        body_weights = model.body_projection.weight.data
        body_bias = model.body_projection.bias.data
        print(f"  Body projection weights: {body_weights.shape}")
        print(f"  Body projection bias: {body_bias.shape}")
        print(f"  Body weights norm: {body_weights.norm():.4f}")
        print(f"  Body bias norm: {body_bias.norm():.4f}")
        
        # Fusion weights
        fusion_weights = model.fusion[0].weight.data
        fusion_bias = model.fusion[0].bias.data
        print(f"  Fusion weights: {fusion_weights.shape}")
        print(f"  Fusion bias: {fusion_bias.shape}")
        print(f"  Fusion weights norm: {fusion_weights.norm():.4f}")
        print(f"  Fusion bias norm: {fusion_bias.norm():.4f}")
        
        # Check if weights are near zero (indicating unused features)
        face_weight_ratio = face_weights.norm() / fusion_weights.norm()
        body_weight_ratio = body_weights.norm() / fusion_weights.norm()
        print(f"  Face/Fusion weight ratio: {face_weight_ratio:.4f}")
        print(f"  Body/Fusion weight ratio: {body_weight_ratio:.4f}")
        
        if face_weight_ratio < 0.1:
            print("  ⚠️  Face weights are very small - face embeddings may be ignored")
        if body_weight_ratio < 0.1:
            print("  ⚠️  Body weights are very small - body embeddings may be ignored")
    
    else:
        print("No trained enhanced models found")

def identify_root_causes():
    """Identify the root causes of why face/body embeddings don't affect ratings"""
    print("\n" + "="*80)
    print("ROOT CAUSE IDENTIFICATION")
    print("="*80)
    
    print("\n🔍 POTENTIAL ROOT CAUSES:")
    print("="*50)
    
    print("\n1. EMBEDDING QUALITY ISSUES:")
    print("   - Face embeddings may be mostly zeros (no faces detected)")
    print("   - Body embeddings may be mostly zeros (no body detected)")
    print("   - Embeddings may have low variance (similar across samples)")
    print("   - Embeddings may not be discriminative enough")
    
    print("\n2. FUSION MECHANISM ISSUES:")
    print("   - Simple concatenation may not be optimal")
    print("   - Face/body embeddings may be diluted by CLIP features")
    print("   - The fusion layer may not learn to use face/body features")
    print("   - Face/body features may be averaged across items (losing personalization)")
    
    print("\n3. TRAINING ISSUES:")
    print("   - Model may not be trained long enough")
    print("   - Learning rate may be too high/low")
    print("   - Face/body features may not be properly initialized")
    print("   - Loss function may not encourage use of face/body features")
    
    print("\n4. ARCHITECTURAL ISSUES:")
    print("   - Face/body embeddings are averaged across items")
    print("   - No attention mechanism for face/body features")
    print("   - Face/body features may not be properly integrated")
    print("   - The fusion may be too simple (just concatenation + linear)")
    
    print("\n5. DATA ISSUES:")
    print("   - Face/body embeddings may not be meaningful for compatibility")
    print("   - The relationship between face/body and compatibility may be weak")
    print("   - Face/body features may not vary enough across users")
    print("   - The task may not benefit from personalization")

def suggest_improvements():
    """Suggest the best yet easy improvements"""
    print("\n" + "="*80)
    print("RECOMMENDED IMPROVEMENTS (Best Yet Easy)")
    print("="*80)
    
    print("\n🎯 HIGH-IMPACT, EASY IMPLEMENTATION:")
    print("="*50)
    
    print("\n1. IMPROVED FUSION MECHANISM:")
    print("   ✅ Replace simple concatenation with attention-based fusion")
    print("   ✅ Add gating mechanism to control face/body contribution")
    print("   ✅ Use weighted combination instead of equal weighting")
    print("   ✅ Add residual connections for face/body features")
    
    print("\n2. BETTER EMBEDDING INTEGRATION:")
    print("   ✅ Keep face/body embeddings per-item (don't average)")
    print("   ✅ Add cross-attention between CLIP and face/body features")
    print("   ✅ Use separate attention heads for face/body features")
    print("   ✅ Add feature importance learning")
    
    print("\n3. TRAINING IMPROVEMENTS:")
    print("   ✅ Add auxiliary loss to encourage face/body feature usage")
    print("   ✅ Use different learning rates for different components")
    print("   ✅ Add regularization to prevent face/body features from being ignored")
    print("   ✅ Use curriculum learning (start with CLIP, gradually add face/body)")
    
    print("\n4. ARCHITECTURAL ENHANCEMENTS:")
    print("   ✅ Add skip connections for face/body features")
    print("   ✅ Use multi-scale fusion (different resolutions)")
    print("   ✅ Add feature normalization for face/body embeddings")
    print("   ✅ Use adaptive fusion based on feature quality")
    
    print("\n5. DATA QUALITY IMPROVEMENTS:")
    print("   ✅ Filter out low-quality face/body embeddings")
    print("   ✅ Add data augmentation for face/body features")
    print("   ✅ Use better face/body embedding models")
    print("   ✅ Add confidence scores for face/body detections")
    
    print("\n🚀 QUICK WINS (Implement First):")
    print("="*50)
    print("1. Add gating mechanism to fusion layer")
    print("2. Keep face/body embeddings per-item (don't average)")
    print("3. Add auxiliary loss for face/body feature usage")
    print("4. Use weighted fusion instead of concatenation")
    print("5. Add feature normalization")

def main():
    """Run the complete RCA analysis"""
    print("🔍 ROOT CAUSE ANALYSIS: Face/Body Embeddings Impact")
    print("="*80)
    
    # Run analyses
    embedding_stats = analyze_embedding_quality()
    analyze_fusion_mechanism()
    analyze_training_impact()
    identify_root_causes()
    suggest_improvements()
    
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print("The main issues preventing face/body embeddings from affecting ratings are:")
    print("1. Poor fusion mechanism (simple concatenation)")
    print("2. Face/body embeddings being averaged across items")
    print("3. No attention mechanism for face/body features")
    print("4. Potential low-quality embeddings (many zeros)")
    print("5. Insufficient training to learn face/body importance")
    
    print("\nBest improvements to implement:")
    print("1. Replace concatenation with attention-based fusion")
    print("2. Keep face/body embeddings per-item")
    print("3. Add gating mechanism for feature importance")
    print("4. Use auxiliary loss to encourage face/body usage")
    print("5. Add feature normalization and quality filtering")

if __name__ == "__main__":
    main() 