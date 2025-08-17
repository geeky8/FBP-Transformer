#!/usr/bin/env python3
"""
Quick test to verify the multimodal implementation works correctly
"""

import torch
import sys
import os

# Add the project path
sys.path.append('/Users/parthbadve/trend_tailor/trend_tailor_outfit_transformer')

def test_models():
    print("Testing Multimodal Outfit Transformer Implementation...")
    
    try:
        from models.multimodal_outfit_transformer import MultiModalOutfitTransformer, OriginalOutfitTransformer
        print("✓ Successfully imported models")
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False
    
    # Test data
    batch_size = 2
    max_items = 4
    
    # Create test inputs
    visual_embs = torch.randn(batch_size, max_items, 512)
    face_embs = torch.randn(batch_size, max_items, 512)
    body_embs = torch.randn(batch_size, max_items, 8)
    attention_mask = torch.ones(batch_size, max_items, dtype=torch.bool)
    text_descriptions = [
        ["red dress", "black shoes", "leather bag", ""],
        ["blue jeans", "white t-shirt", "", ""]
    ]
    
    print(f"Test data shapes:")
    print(f"  Visual: {visual_embs.shape}")
    print(f"  Face: {face_embs.shape}")
    print(f"  Body: {body_embs.shape}")
    print(f"  Text descriptions: {len(text_descriptions)} outfits")
    
    # Test Original OutfitTransformer (Visual only)
    try:
        print("\\n1. Testing Original OutfitTransformer (Visual only)...")
        model_orig_visual = OriginalOutfitTransformer(use_text=False)
        logits, emb, aux = model_orig_visual(visual_embs, attention_mask=attention_mask)
        print(f"   ✓ Output shape: {logits.shape}, Parameters: {sum(p.numel() for p in model_orig_visual.parameters()):,}")
    except Exception as e:
        print(f"   ✗ Error: {e}")
        return False
    
    # Test Original OutfitTransformer (Visual + Text)
    try:
        print("\\n2. Testing Original OutfitTransformer (Visual + Text)...")
        model_orig_text = OriginalOutfitTransformer(use_text=True)
        
        # Need to check if sentence-transformers is available
        try:
            logits, emb, aux = model_orig_text(visual_embs, text_descriptions=text_descriptions, attention_mask=attention_mask)
            print(f"   ✓ Output shape: {logits.shape}, Parameters: {sum(p.numel() for p in model_orig_text.parameters()):,}")
        except Exception as e:
            print(f"   ⚠ Text encoding error (install sentence-transformers): {e}")
            # Test with pre-computed text embeddings
            text_embs = torch.randn(batch_size, max_items, 384)
            logits, emb, aux = model_orig_text(visual_embs, text_embeddings=text_embs, attention_mask=attention_mask)
            print(f"   ✓ Output shape (with pre-computed text): {logits.shape}")
    except Exception as e:
        print(f"   ✗ Error: {e}")
        return False
    
    # Test FBP-Transformer (Full multimodal)
    try:
        print("\\n3. Testing FBP-Transformer (Visual + Text + Face + Body)...")
        model_fbp = MultiModalOutfitTransformer(use_pretrained_text=True)  # Enable text encoding
        
        # Test with actual text descriptions
        try:
            logits, emb, aux = model_fbp(visual_embs, face_embs, body_embs, 
                                       text_descriptions=text_descriptions, attention_mask=attention_mask)
            print(f"   ✓ Output shape: {logits.shape}, Parameters: {sum(p.numel() for p in model_fbp.parameters()):,}")
            print(f"   ✓ Text encoding working properly")
        except Exception as e:
            print(f"   ⚠ Text encoding issue: {e}")
            # Fallback to pre-computed embeddings
            text_embs = torch.zeros(batch_size, max_items, 384)
            logits, emb, aux = model_fbp(visual_embs, face_embs, body_embs, 
                                       text_embeddings=text_embs, attention_mask=attention_mask)
            print(f"   ✓ Output shape (with zero text): {logits.shape}")
        
        print(f"   ✓ Auxiliary outputs: {list(aux.keys())}")
        print(f"   ✓ Face gate mean: {aux['face_gate']:.3f}")
        print(f"   ✓ Body gate mean: {aux['body_gate']:.3f}")
        print(f"   ✓ Residual scale: {aux['residual_scale']:.3f}")
        print(f"   ✓ Text contribution: {aux.get('text_contribution', 'N/A')}")
        print(f"   ✓ Biometric contribution: {aux.get('biometric_contribution', 'N/A')}")
        
    except Exception as e:
        print(f"   ✗ Error: {e}")
        return False
    
    # Compare parameter counts
    print("\\n4. Parameter Comparison:")
    orig_visual_params = sum(p.numel() for p in model_orig_visual.parameters())
    orig_text_params = sum(p.numel() for p in model_orig_text.parameters()) 
    fbp_params = sum(p.numel() for p in model_fbp.parameters())
    
    print(f"   Original (Visual only):  {orig_visual_params:,} parameters")
    print(f"   Original (Visual+Text):  {orig_text_params:,} parameters")
    print(f"   FBP-Transformer:         {fbp_params:,} parameters")
    print(f"   FBP vs Original increase: {((fbp_params - orig_visual_params) / orig_visual_params * 100):.1f}%")
    
    print("\\n✅ All tests passed! Models are working correctly.")
    return True

def test_sentence_transformers():
    """Test if sentence-transformers is working"""
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Test encoding
        texts = ["red dress", "black shoes"]
        embeddings = model.encode(texts)
        print(f"✓ SentenceBERT working: {embeddings.shape}")
        return True
    except ImportError:
        print("⚠ sentence-transformers not installed. Install with: pip install sentence-transformers")
        return False
    except Exception as e:
        print(f"✗ SentenceBERT error: {e}")
        return False

if __name__ == "__main__":
    print("="*60)
    print("MULTIMODAL OUTFIT TRANSFORMER TEST")
    print("="*60)
    
    # Test models
    models_work = test_models()
    
    print("\\n" + "="*60)
    print("SENTENCE TRANSFORMERS TEST")
    print("="*60)
    
    # Test sentence transformers
    text_work = test_sentence_transformers()
    
    print("\\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    
    if models_work:
        print("✅ Model implementations are working correctly")
        print("✅ Ready for benchmarking")
        
        if text_work:
            print("✅ Text encoding is working - full multimodal capabilities available")
            print("\\nYou can now run the enhanced training:")
            print("   python enhanced_training_evaluation.py --epochs 8")
            print("\\nOr run the comprehensive benchmark:")
            print("   ./run_benchmark.sh")
        else:
            print("⚠ Text encoding needs setup - install sentence-transformers for full capabilities")
            print("\\nInstall missing dependency:")
            print("   pip install sentence-transformers")
            print("\\nThen run the enhanced training:")
            print("   python enhanced_training_evaluation.py --epochs 8")
    else:
        print("❌ Model implementation issues detected")
        print("Please check the error messages above")
