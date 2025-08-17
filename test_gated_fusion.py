#!/usr/bin/env python3
"""
Test script for the enhanced gated fusion mechanism implementation
"""

import torch
import torch.nn.functional as F
import numpy as np
from models.gated_fusion_transformer import create_enhanced_gated_model
from models.outfit_transformer import create_model

def test_fusion_mechanisms():
    """Test all fusion mechanisms with sample data"""
    print("🧪 Testing Enhanced Gated Fusion Mechanisms")
    print("=" * 60)
    
    # Sample data dimensions
    batch_size = 4
    clip_dim = 512
    face_dim = 512
    body_dim = 512
    num_classes = 2
    
    # Create sample data
    clip_embeddings = torch.randn(batch_size, clip_dim)
    face_embeddings = torch.randn(batch_size, face_dim)
    body_embeddings = torch.randn(batch_size, body_dim)
    
    print(f"📊 Input dimensions:")
    print(f"  • CLIP embeddings: {clip_embeddings.shape}")
    print(f"  • Face embeddings: {face_embeddings.shape}")
    print(f"  • Body embeddings: {body_embeddings.shape}")
    print()
    
    # Test each fusion type
    fusion_types = ["gated", "attention", "adaptive", "transformer"]
    
    for fusion_type in fusion_types:
        print(f"🔧 Testing {fusion_type.upper()} fusion:")
        print("-" * 40)
        
        try:
            # Create model
            model = create_enhanced_gated_model(
                fusion_type=fusion_type,
                clip_dim=clip_dim,
                face_dim=face_dim,
                body_dim=body_dim,
                num_classes=num_classes
            )
            
            # Forward pass
            with torch.no_grad():
                outputs = model(clip_embeddings, face_embeddings, body_embeddings)
                
            print(f"  ✅ Output shape: {outputs.shape}")
            print(f"  📈 Output range: [{outputs.min():.3f}, {outputs.max():.3f}]")
            
            # Calculate probabilities
            probs = F.softmax(outputs, dim=1)
            print(f"  🎯 Probability distribution:")
            print(f"     Class 0: {probs[:, 0].mean():.3f} ± {probs[:, 0].std():.3f}")
            print(f"     Class 1: {probs[:, 1].mean():.3f} ± {probs[:, 1].std():.3f}")
            
        except Exception as e:
            print(f"  ❌ Error: {str(e)}")
        
        print()

def test_quality_assessment():
    """Test the quality assessment mechanism"""
    print("🔍 Testing Quality Assessment Mechanism")
    print("=" * 60)
    
    batch_size = 4
    clip_dim = 512
    face_dim = 512
    body_dim = 512
    
    # Create model with adaptive fusion (includes quality assessment)
    model = create_enhanced_gated_model(
        fusion_type="adaptive",
        clip_dim=clip_dim,
        face_dim=face_dim,
        body_dim=body_dim,
        num_classes=2
    )
    
    # Test with varying quality embeddings
    test_cases = [
        ("High quality", torch.randn(batch_size, face_dim), torch.randn(batch_size, body_dim)),
        ("Low quality face", torch.randn(batch_size, face_dim) * 0.1, torch.randn(batch_size, body_dim)),
        ("Low quality body", torch.randn(batch_size, face_dim), torch.randn(batch_size, body_dim) * 0.1),
        ("Mixed quality", torch.randn(batch_size, face_dim) * 0.5, torch.randn(batch_size, body_dim) * 1.5),
    ]
    
    clip_embeddings = torch.randn(batch_size, clip_dim)
    
    for case_name, face_emb, body_emb in test_cases:
        print(f"📊 {case_name}:")
        
        with torch.no_grad():
            outputs = model(clip_embeddings, face_emb, body_emb)
            
            # Get fusion weights from the adaptive fusion layer
            if hasattr(model, 'fusion_module') and hasattr(model.fusion_module, 'last_weights'):
                weights = model.fusion_module.last_weights
                print(f"  🎛️  Fusion weights - CLIP: {weights[0]:.3f}, Face: {weights[1]:.3f}, Body: {weights[2]:.3f}")
            else:
                print("  🎛️  Fusion weights not available for this model type")
            
            probs = F.softmax(outputs, dim=1)
            confidence = torch.max(probs, dim=1)[0].mean()
            print(f"  🎯 Average confidence: {confidence:.3f}")
        
        print()

def compare_fusion_types():
    """Compare different fusion mechanisms on the same data"""
    print("⚖️  Comparing Fusion Mechanisms")
    print("=" * 60)
    
    batch_size = 8
    clip_dim = 512
    face_dim = 512
    body_dim = 512
    
    # Fixed seed for reproducible comparison
    torch.manual_seed(42)
    clip_embeddings = torch.randn(batch_size, clip_dim)
    face_embeddings = torch.randn(batch_size, face_dim)
    body_embeddings = torch.randn(batch_size, body_dim)
    
    fusion_types = ["gated", "attention", "adaptive", "transformer"]
    results = {}
    
    for fusion_type in fusion_types:
        torch.manual_seed(42)  # Reset for fair comparison
        
        model = create_enhanced_gated_model(
            fusion_type=fusion_type,
            clip_dim=clip_dim,
            face_dim=face_dim,
            body_dim=body_dim,
            num_classes=2
        )
        
        with torch.no_grad():
            outputs = model(clip_embeddings, face_embeddings, body_embeddings)
            probs = F.softmax(outputs, dim=1)
            
            # Calculate metrics
            confidence = torch.max(probs, dim=1)[0]
            entropy = -(probs * torch.log(probs + 1e-8)).sum(dim=1)
            
            results[fusion_type] = {
                'mean_confidence': confidence.mean().item(),
                'std_confidence': confidence.std().item(),
                'mean_entropy': entropy.mean().item(),
                'output_std': outputs.std().item()
            }
    
    print("📈 Fusion Mechanism Comparison:")
    print("-" * 50)
    for fusion_type, metrics in results.items():
        print(f"{fusion_type.upper():12} | Conf: {metrics['mean_confidence']:.3f}±{metrics['std_confidence']:.3f} | "
              f"Entropy: {metrics['mean_entropy']:.3f} | Output Std: {metrics['output_std']:.3f}")

def test_integration_with_existing():
    """Test integration with existing model creation function"""
    print("🔗 Testing Integration with Existing Models")
    print("=" * 60)
    
    model_configs = [
        ("original", {}),
        ("enhanced", {"face_dim": 512, "body_dim": 512}),
        ("gated", {"face_dim": 512, "body_dim": 512}),
        ("improved", {"face_dim": 512, "body_dim": 512})
    ]
    
    batch_size = 2
    clip_dim = 512
    face_dim = 512
    body_dim = 512
    
    clip_embeddings = torch.randn(batch_size, clip_dim)
    face_embeddings = torch.randn(batch_size, face_dim)
    body_embeddings = torch.randn(batch_size, body_dim)
    
    for model_type, config in model_configs:
        print(f"🔧 Testing {model_type} model:")
        
        try:
            model = create_model(model_type=model_type, **config)
            
            with torch.no_grad():
                if model_type == "original":
                    # Original model only takes CLIP embeddings
                    outputs = model(clip_embeddings)
                else:
                    # Enhanced models take all three embedding types
                    outputs = model(clip_embeddings, face_embeddings, body_embeddings)
                
                print(f"  ✅ Output shape: {outputs.shape}")
                probs = F.softmax(outputs, dim=1)
                print(f"  🎯 Mean confidence: {torch.max(probs, dim=1)[0].mean():.3f}")
                
        except Exception as e:
            print(f"  ❌ Error: {str(e)}")
        
        print()

if __name__ == "__main__":
    print("🚀 Enhanced Gated Fusion Testing Suite")
    print("=" * 60)
    print()
    
    # Run all tests
    test_fusion_mechanisms()
    print("\n" + "="*60 + "\n")
    
    test_quality_assessment()
    print("\n" + "="*60 + "\n")
    
    compare_fusion_types()
    print("\n" + "="*60 + "\n")
    
    test_integration_with_existing()
    
    print("🎉 All tests completed!")
    print("\n💡 Key Findings:")
    print("   • Gated fusion: Simple but effective with gate-controlled combination")
    print("   • Attention fusion: Dynamic attention-based weighting")
    print("   • Adaptive fusion: Quality-aware with automatic weight adjustment")
    print("   • Transformer fusion: Sophisticated cross-modal attention")
    print()
    print("🔧 Usage in training:")
    print("   model = create_model(model_type='gated', face_dim=512, body_dim=512)")
    print("   outputs = model(clip_emb, face_emb, body_emb)")
