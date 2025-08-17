#!/usr/bin/env python3
"""
Compatibility Prediction Task
This script runs the compatibility prediction task with the FBP-Transformer model.
"""

import argparse
import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from models.multimodal_outfit_transformer import MultimodalOutfitTransformer
from utils.compatibility_dataset import CompatibilityDataset
from utils.data_loader import load_dataset_splits

def parse_args():
    parser = argparse.ArgumentParser(description='Run compatibility prediction with FBP-Transformer')
    parser.add_argument('--checkpoint', type=str, default='models/checkpoints/fbp_transformer_compatibility.pth',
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
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to use for computation')
    return parser.parse_args()

def evaluate_compatibility(model, dataloader, device):
    """Evaluate compatibility prediction performance."""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in dataloader:
            # Unpack batch
            face_features = batch['face_features'].to(device) if 'face_features' in batch else None
            body_features = batch['body_features'].to(device) if 'body_features' in batch else None
            product_features = batch['product_features'].to(device)
            text_features = batch['text_features'].to(device) if 'text_features' in batch else None
            labels = batch['compatibility'].to(device)
            
            # Forward pass
            outputs = model(
                product_features=product_features,
                face_features=face_features,
                body_features=body_features,
                text_features=text_features
            )
            
            # Get predictions
            preds = torch.sigmoid(outputs).detach().cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
    
    # Convert to numpy arrays
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    # Calculate metrics
    accuracy = np.mean((all_preds > 0.5) == all_labels)
    auc = calculate_auc(all_labels, all_preds)
    
    return {
        'accuracy': accuracy * 100,  # Convert to percentage
        'auc': auc
    }

def calculate_auc(y_true, y_pred):
    """Calculate Area Under the ROC Curve."""
    from sklearn.metrics import roc_auc_score
    try:
        return roc_auc_score(y_true, y_pred)
    except ValueError:
        # Handle case where all labels are the same
        return 0.5

def main():
    args = parse_args()
    device = torch.device(args.device)
    
    print(f"Loading data from {args.data_dir}...")
    train_data, val_data, test_data = load_dataset_splits(args.data_dir)
    
    test_dataset = CompatibilityDataset(
        data=test_data,
        use_biometrics=args.use_biometrics,
        use_text=args.use_text
    )
    test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    print(f"Creating model with {args.fusion} fusion strategy...")
    model = MultimodalOutfitTransformer(
        fusion_type=args.fusion,
        use_biometrics=args.use_biometrics,
        use_text=args.use_text
    ).to(device)
    
    # Load checkpoint if it exists
    if os.path.exists(args.checkpoint):
        print(f"Loading checkpoint from {args.checkpoint}...")
        model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    else:
        print(f"Warning: Checkpoint {args.checkpoint} not found. Using randomly initialized weights.")
    
    print("Evaluating compatibility prediction...")
    results = evaluate_compatibility(model, test_dataloader, device)
    
    print("\n===== Compatibility Prediction Results =====")
    print(f"Accuracy: {results['accuracy']:.2f}%")
    print(f"AUC: {results['auc']:.4f}")

if __name__ == "__main__":
    main()
