#!/usr/bin/env python3
"""
Complementary Item Retrieval Task
This script runs the complementary item retrieval task with the FBP-Transformer model.
"""

import argparse
import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from models.multimodal_outfit_transformer import MultimodalOutfitTransformer
from models.complementary_retriever import ComplementaryRetriever
from utils.compatibility_dataset import CompatibilityDataset
from utils.data_loader import load_dataset_splits

def parse_args():
    parser = argparse.ArgumentParser(description='Run complementary item retrieval with FBP-Transformer')
    parser.add_argument('--checkpoint', type=str, default='models/checkpoints/fbp_transformer_retrieval.pth',
                        help='Path to the model checkpoint')
    parser.add_argument('--data_dir', type=str, default='data/deep_fashion_data',
                        help='Directory containing the dataset')
    parser.add_argument('--fusion', type=str, default='transformer', choices=['concat', 'gated', 'adaptive', 'transformer'],
                        help='Fusion strategy to use')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for evaluation')
    parser.add_argument('--use_biometrics', action='store_true', default=True,
                        help='Whether to use biometric features')
    parser.add_argument('--use_text', action='store_true', default=True,
                        help='Whether to use text features')
    parser.add_argument('--top_k', type=int, default=5,
                        help='Number of top items to retrieve')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to use for computation')
    return parser.parse_args()

def evaluate_retrieval(model, retriever, dataloader, device, top_k=5):
    """Evaluate complementary item retrieval performance."""
    model.eval()
    retriever.eval()
    
    all_fitb_accuracy = []
    all_mrr = []
    
    with torch.no_grad():
        for batch in dataloader:
            # Unpack batch
            face_features = batch['face_features'].to(device) if 'face_features' in batch else None
            body_features = batch['body_features'].to(device) if 'body_features' in batch else None
            product_features = batch['product_features'].to(device)
            text_features = batch['text_features'].to(device) if 'text_features' in batch else None
            
            # For FITB task, we assume each batch contains partial outfits and candidate items
            partial_outfit_features = batch.get('partial_outfit_features', product_features[:, :-1]).to(device)
            candidates = batch.get('candidates', product_features[:, -1:]).to(device)
            ground_truth_idx = batch.get('ground_truth_idx', torch.zeros(len(candidates), dtype=torch.long)).to(device)
            
            # Get embeddings from the model
            outfit_embeddings = model.get_outfit_embedding(
                product_features=partial_outfit_features,
                face_features=face_features,
                body_features=body_features,
                text_features=text_features
            )
            
            # Retrieve complementary items
            rankings = retriever(
                outfit_embeddings=outfit_embeddings,
                candidates=candidates,
                face_features=face_features,
                body_features=body_features,
                text_features=text_features
            )
            
            # Calculate metrics
            # FITB accuracy: is ground truth in top-k?
            top_k_items = rankings[:, :top_k]
            fitb_acc = (top_k_items == ground_truth_idx.unsqueeze(1)).any(dim=1).float().mean().item()
            all_fitb_accuracy.append(fitb_acc)
            
            # MRR: Mean Reciprocal Rank
            ranks = torch.where(rankings == ground_truth_idx.unsqueeze(1))[1] + 1
            mrr = (1.0 / ranks.float()).mean().item()
            all_mrr.append(mrr)
    
    return {
        'fitb_accuracy': np.mean(all_fitb_accuracy) * 100,  # Convert to percentage
        'mrr': np.mean(all_mrr)
    }

def main():
    args = parse_args()
    device = torch.device(args.device)
    
    print(f"Loading data from {args.data_dir}...")
    train_data, val_data, test_data = load_dataset_splits(args.data_dir)
    
    test_dataset = CompatibilityDataset(
        data=test_data,
        use_biometrics=args.use_biometrics,
        use_text=args.use_text,
        mode='retrieval'  # Set mode to retrieval for FITB task
    )
    test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    print(f"Creating model with {args.fusion} fusion strategy...")
    model = MultimodalOutfitTransformer(
        fusion_type=args.fusion,
        use_biometrics=args.use_biometrics,
        use_text=args.use_text
    ).to(device)
    
    retriever = ComplementaryRetriever(
        outfit_transformer=model,
        use_biometrics=args.use_biometrics,
        use_text=args.use_text
    ).to(device)
    
    # Load checkpoint if it exists
    if os.path.exists(args.checkpoint):
        print(f"Loading checkpoint from {args.checkpoint}...")
        state_dict = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(state_dict['model'], strict=False)
        if 'retriever' in state_dict:
            retriever.load_state_dict(state_dict['retriever'])
    else:
        print(f"Warning: Checkpoint {args.checkpoint} not found. Using randomly initialized weights.")
    
    print("Evaluating complementary item retrieval...")
    results = evaluate_retrieval(model, retriever, test_dataloader, device, top_k=args.top_k)
    
    print("\n===== Complementary Item Retrieval Results =====")
    print(f"FITB Accuracy@{args.top_k}: {results['fitb_accuracy']:.2f}%")
    print(f"Mean Reciprocal Rank: {results['mrr']:.4f}")

if __name__ == "__main__":
    main()
