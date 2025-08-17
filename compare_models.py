import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from models.fusion_models import GatedFusionTransformer
from models.outfit_transformer import OutfitTransformer 
from utils.dataset import create_deepfashion_dataloader
import json
import numpy as np
from tqdm import tqdm
import os

def evaluate_model(model, dataloader, device):
    model.eval()
    total_loss = 0
    compatibility_scores = []
    labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            # Move batch to device
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()}
            
            # Forward pass
            outputs = model(batch)
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs
            compatibility = outputs.get("compatibility", loss)
            
            total_loss += loss.item()
            compatibility_scores.extend(compatibility.cpu().numpy().tolist())
            labels.extend(batch["label"].cpu().numpy().tolist())
            
    avg_loss = total_loss / len(dataloader)
    compatibility_scores = np.array(compatibility_scores)
    labels = np.array(labels)
    
    # Calculate metrics
    accuracy = np.mean((compatibility_scores > 0.5) == (labels > 0.5))
    auc = np.mean(np.abs(compatibility_scores - labels))
    
    return {
        "loss": avg_loss,
        "accuracy": float(accuracy),
        "auc": float(auc)
    }

def main():
    # Paths
    gated_model_path = "models/checkpoints/gated_fusion.pth"
    original_model_path = "results/original_20250724_030753/best_model_val.pt"
    data_dir = "data/deep_fashion_data"
    output_file = "results/model_comparison.json"
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load models
    print("Loading Gated Fusion model...")
    gated_model = GatedFusionTransformer(
        hidden_dim=512,
        num_layers=4,
        num_heads=8,
        dropout=0.1
    )
    gated_model.load_state_dict(torch.load(gated_model_path, map_location=device))
    gated_model = gated_model.to(device)
    
    print("Loading Original model...")
    original_model = OutfitTransformer(
        hidden_dim=512,
        num_layers=4,
        num_heads=8,
        dropout=0.1
    )
    original_model.load_state_dict(torch.load(original_model_path, map_location=device))
    original_model = original_model.to(device)
    
    # Create dataloaders
    print("Creating test dataloader...")
    test_loader = create_deepfashion_dataloader(
        data_dir=data_dir,
        split="test",
        batch_size=32,
        shuffle=False
    )
    
    # Evaluate both models
    print("\nEvaluating Gated Fusion Model...")
    gated_results = evaluate_model(gated_model, test_loader, device)
    
    print("\nEvaluating Original Model...")
    original_results = evaluate_model(original_model, test_loader, device)
    
    # Save results
    results = {
        "gated_fusion": gated_results,
        "original": original_results,
        "comparison": {
            "loss_diff": gated_results["loss"] - original_results["loss"],
            "accuracy_diff": gated_results["accuracy"] - original_results["accuracy"],
            "auc_diff": gated_results["auc"] - original_results["auc"]
        }
    }
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    
    print("\nResults:")
    print("Gated Fusion Model:")
    print(f"Loss: {gated_results['loss']:.4f}")
    print(f"Accuracy: {gated_results['accuracy']:.4f}")
    print(f"AUC: {gated_results['auc']:.4f}")
    
    print("\nOriginal Model:")
    print(f"Loss: {original_results['loss']:.4f}")
    print(f"Accuracy: {original_results['accuracy']:.4f}")
    print(f"AUC: {original_results['auc']:.4f}")
    
    print("\nComparison (Gated - Original):")
    print(f"Loss Difference: {results['comparison']['loss_diff']:.4f}")
    print(f"Accuracy Difference: {results['comparison']['accuracy_diff']:.4f}")
    print(f"AUC Difference: {results['comparison']['auc_diff']:.4f}")

if __name__ == "__main__":
    main()
