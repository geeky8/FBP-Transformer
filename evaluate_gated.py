import torch
from models.fusion_models import GatedFusion
from utils.dataset import create_deepfashion_dataloader
import json
import numpy as np
from tqdm import tqdm
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def evaluate_model(model_path, data_dir="data/deep_fashion_data", batch_size=32):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    model = GatedFusion(embedding_dim=512)
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    
    # Create dataloader
    test_loader = create_deepfashion_dataloader(
        data_dir=data_dir,
        split="test",
        batch_size=batch_size,
        shuffle=False
    )
    
    compatibility_scores = []
    labels = []
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            # Move batch to device
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()}
            
            # Forward pass
            outputs = model(batch)
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs
            compatibility = outputs.get("compatibility", loss)
            
            total_loss += loss.item()
            num_batches += 1
            compatibility_scores.extend(compatibility.cpu().numpy().tolist())
            labels.extend(batch["label"].cpu().numpy().tolist())
    
    avg_loss = total_loss / num_batches
    compatibility_scores = np.array(compatibility_scores)
    labels = np.array(labels)
    
    # Calculate metrics
    accuracy = np.mean((compatibility_scores > 0.5) == (labels > 0.5))
    auc = np.mean(np.abs(compatibility_scores - labels))
    
    return {
        "loss": avg_loss,
        "accuracy": float(accuracy),
        "auc": float(auc),
        "mean_compatibility": float(np.mean(compatibility_scores)),
        "std_compatibility": float(np.std(compatibility_scores))
    }

def main():
    # Evaluate gated fusion model
    gated_results = evaluate_model("models/checkpoints/gated_fusion.pth")
    
    # Save results
    os.makedirs("results", exist_ok=True)
    with open("results/gated_fusion_eval.json", "w") as f:
        json.dump(gated_results, f, indent=2)
    
    print("\nGated Fusion Model Results:")
    print(f"Loss: {gated_results['loss']:.4f}")
    print(f"Accuracy: {gated_results['accuracy']:.4f}")
    print(f"AUC: {gated_results['auc']:.4f}")
    print(f"Mean Compatibility Score: {gated_results['mean_compatibility']:.4f}")
    print(f"Std Compatibility Score: {gated_results['std_compatibility']:.4f}")

if __name__ == "__main__":
    main()
