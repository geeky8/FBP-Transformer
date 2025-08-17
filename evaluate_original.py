import torch
from models.outfit_transformer import OutfitTransformer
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
    model = OutfitTransformer(
        hidden_dim=512,
        num_layers=4,
        num_heads=8,
        dropout=0.1
    )
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    
    # Load test data
    test_data = torch.load(os.path.join(data_dir, "test_data.pt"))
    compatibility_scores = []
    
    with torch.no_grad():
        for batch in tqdm(test_data, desc="Evaluating"):
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()}
            outputs = model(batch)
            scores = outputs["compatibility"] if isinstance(outputs, dict) else outputs
            compatibility_scores.extend(scores.cpu().numpy().tolist())
    
    return {
        "compatibility_scores": compatibility_scores,
        "mean_score": float(np.mean(compatibility_scores)),
        "std_score": float(np.std(compatibility_scores))
    }

def main():
    # Evaluate original model
    original_results = evaluate_model("results/original_20250724_030753/best_model_val.pt")
    
    # Save results
    os.makedirs("results", exist_ok=True)
    with open("results/original_eval.json", "w") as f:
        json.dump(original_results, f, indent=2)
    
    print("\nOriginal Model Results:")
    print(f"Mean Compatibility Score: {original_results['mean_score']:.4f}")
    print(f"Std Compatibility Score: {original_results['std_score']:.4f}")

if __name__ == "__main__":
    main()
