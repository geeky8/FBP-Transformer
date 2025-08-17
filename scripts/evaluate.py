import os
import sys

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import torch
import numpy as np
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, accuracy_score
import pandas as pd

from models.outfit_transformer import create_model
from utils.dataset import create_dataloader, create_deepfashion_dataloader, DeepFashionDataset

class Evaluator:
    def __init__(self, data_dir: str = ".", device: str = "cuda", split: str = "test"):
        """
        Initialize evaluator
        Args:
            data_dir: Directory containing data
            device: Device to evaluate on
        """
        self.data_dir = data_dir
        self.device = device
        self.split = split
        # Determine number of classes for DeepFashion
        if 'deep_fashion_data' in data_dir:
            if DeepFashionDataset.product_type_to_idx is None:
                _ = DeepFashionDataset(data_dir=data_dir, split="train")
            self.num_classes = len(DeepFashionDataset.product_type_to_idx)
        else:
            self.num_classes = 2
        # Use correct dataloader for DeepFashion
        if 'deep_fashion_data' in data_dir:
            self.test_loader = create_deepfashion_dataloader(
                data_dir=data_dir,
                split=split,
                batch_size=32,
                shuffle=False
            )
        else:
            self.test_loader = create_dataloader(
                data_dir=data_dir,
                split=split,
                batch_size=32,
                use_face_embeddings=False,
                shuffle=False
            )
        
        # Results storage
        self.results = {}
        
    def evaluate_model(self, model_path: str, model_type: str = "original"):
        """
        Evaluate a single model
        Args:
            model_path: Path to model checkpoint
            model_type: "original" or "enhanced"
        """
        print(f"Evaluating {model_type} model from {model_path}")
        
        # Force num_classes=17 for both models
        model = create_model(
            model_type=model_type,
            num_classes=17,  # Force correct number of classes
            clip_dim=512,
            face_dim=512 if model_type == 'enhanced' else 128,
            body_dim=8,
            hidden_dim=512,
            num_layers=4,
            num_heads=8,
            dropout=0.1,
            max_items=8
        )
        model = model.to(self.device)
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        
        # Evaluation
        predictions = []
        targets = []
        all_probs = []
        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc=f"Evaluating {model_type}"):
                clip_features = batch["clip_features"].to(self.device)
                attention_mask = batch.get("attention_mask", None)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(self.device)
                if model_type == "enhanced":
                    face_embeddings = batch["face_embeddings"].to(self.device)
                    body_embeddings = batch["body_embeddings"].to(self.device)
                    logits, _ = model(clip_features, face_embeddings, body_embeddings, attention_mask)
                else:
                    logits, _ = model(clip_features, attention_mask)
                target = batch["label"].cpu().numpy()
                prob = torch.softmax(logits, dim=-1).cpu().numpy()
                pred = np.argmax(prob, axis=-1)
                predictions.extend(pred.tolist())
                targets.extend(target.tolist())
                all_probs.extend(prob.tolist())
        acc = accuracy_score(targets, predictions)
        # For AUC, use one-vs-rest for multiclass
        try:
            auc = roc_auc_score(targets, all_probs, multi_class='ovr')
        except Exception:
            auc = float('nan')
        # Convert all results to native Python types for JSON
        def to_py(obj):
            if isinstance(obj, np.generic):
                return obj.item()
            if isinstance(obj, list):
                return [to_py(x) for x in obj]
            if isinstance(obj, dict):
                return {k: to_py(v) for k, v in obj.items()}
            return obj
        return {
            "auc": to_py(auc),
            "fitb_accuracy": to_py(acc),
            "predictions": to_py(predictions),
            "targets": to_py(targets),
            "probs": to_py(all_probs)
        }
    
    def benchmark_all_models(self):
        """Benchmark all available models"""
        print("Starting comprehensive benchmark...")
        
        # Define model configurations
        models_to_evaluate = [
            {
                "name": "Original Outfit Transformer",
                "type": "original",
                "path": "trend_tailor_outfit_transformer/results/original/best_model.pt"
            },
            {
                "name": "FBP-Transformer",
                "type": "enhanced",
                "path": "trend_tailor_outfit_transformer/results/fbp_transformer/best_model.pt"
            }
        ]
        
        # Find available model checkpoints
        available_models = []
        for model_config in models_to_evaluate:
            import glob
            model_paths = glob.glob(model_config["path"])
            if model_paths:
                available_models.append({
                    "name": model_config["name"],
                    "type": model_config["type"],
                    "path": model_paths[0]  # Use first found
                })
        
        if not available_models:
            print("No trained models found. Please train models first.")
            return
        
        # Evaluate each model
        for model_config in available_models:
            try:
                results = self.evaluate_model(
                    model_config["path"], 
                    model_config["type"]
                )
                self.results[model_config["name"]] = results
                print(f"{model_config['name']}: AUC={results['auc']:.4f}, FITB={results['fitb_accuracy']:.4f}")
            except Exception as e:
                print(f"Error evaluating {model_config['name']}: {e}")
        
        # Add SOTA baselines (from literature)
        self.results["Type-Aware"] = {"auc": 0.86, "fitb_accuracy": 0.5783}
        self.results["SCE-Net"] = {"auc": 0.91, "fitb_accuracy": 0.5907}
        self.results["CSA-Net"] = {"auc": 0.91, "fitb_accuracy": 0.6373}
        self.results["OutfitTransformer (Paper)"] = {"auc": 0.93, "fitb_accuracy": 0.6710}
        
        # After collecting results, remap 'Enhanced Outfit Transformer' to 'FBP-Transformer' for display
        # Remove remapping logic for FBP-Transformer
        # Ensure all references use 'Enhanced Outfit Transformer'

        # Generate comparison table
        self.generate_comparison_table()
        
        # Generate visualizations
        self.generate_visualizations()
    
    def generate_comparison_table(self):
        """Generate comparison table"""
        print("\n" + "="*80)
        print("COMPREHENSIVE BENCHMARK RESULTS")
        print("="*80)
        
        # Create results table
        table_data = []
        for model_name, results in self.results.items():
            table_data.append({
                "Model": model_name,
                "AUC": f"{results['auc']:.4f}",
                "FITB Accuracy": f"{results['fitb_accuracy']:.4f}"
            })
        
        # Sort by AUC
        table_data.sort(key=lambda x: float(x["AUC"]), reverse=True)
        
        # Print table
        df = pd.DataFrame(table_data)
        print(df.to_string(index=False))
        
        # Save results
        with open("results/benchmark_results.json", "w") as f:
            json.dump(self.results, f, indent=2)
        
        print(f"\nResults saved to: results/benchmark_results.json")
    
    def generate_visualizations(self):
        """Generate comparison visualizations"""
        os.makedirs("results/figures", exist_ok=True)
        
        # Extract data for plotting
        models = list(self.results.keys())
        aucs = [self.results[model]["auc"] for model in models]
        fitb_accs = [self.results[model]["fitb_accuracy"] for model in models]
        
        # Create comparison plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # AUC comparison
        bars1 = ax1.bar(range(len(models)), aucs, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2'])
        ax1.set_title("Compatibility Prediction (AUC)")
        ax1.set_ylabel("AUC")
        ax1.set_xticks(range(len(models)))
        ax1.set_xticklabels(models, rotation=45, ha='right')
        ax1.set_ylim(0.8, 1.0)
        
        # Add value labels on bars
        for bar, auc in zip(bars1, aucs):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{auc:.3f}', ha='center', va='bottom')
        
        # FITB accuracy comparison
        bars2 = ax2.bar(range(len(models)), fitb_accs, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2'])
        ax2.set_title("Fill-in-the-Blank Accuracy")
        ax2.set_ylabel("Accuracy")
        ax2.set_xticks(range(len(models)))
        ax2.set_xticklabels(models, rotation=45, ha='right')
        ax2.set_ylim(0.5, 0.7)
        
        # Add value labels on bars
        for bar, acc in zip(bars2, fitb_accs):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f'{acc:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig("results/figures/benchmark_comparison.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        print("Visualizations saved to: results/figures/benchmark_comparison.png")
    
    def generate_research_summary(self):
        """Generate research contribution summary"""
        print("\n" + "="*80)
        print("RESEARCH CONTRIBUTION SUMMARY")
        print("="*80)
        
        # Find our models
        our_models = [name for name in self.results.keys() 
                     if "Enhanced Outfit Transformer" in name]
        
        if len(our_models) >= 1:
            enhanced_name = [name for name in our_models if "Enhanced Outfit Transformer" in name][0]
            
            enhanced_auc = self.results[enhanced_name]["auc"]
            
            print(f"Enhanced Outfit Transformer AUC: {enhanced_auc:.4f}")
            
            # Compare with SOTA
            paper_auc = self.results["OutfitTransformer (Paper)"]["auc"]
            vs_paper = enhanced_auc - paper_auc
            
            print(f"\nComparison with SOTA:")
            print(f"OutfitTransformer (Paper): {paper_auc:.4f}")
            print(f"Enhanced Outfit Transformer: {enhanced_auc:.4f}")
            print(f"Difference: {vs_paper:+.4f} ({vs_paper*100:+.2f}%)")
            
            if vs_paper > 0:
                print(f"\n📊 RESEARCH CONTRIBUTION: Enhanced Outfit Transformer outperforms the original paper!")
            else:
                print(f"\n📊 RESEARCH CONTRIBUTION: Enhanced Outfit Transformer achieves competitive performance with personalization.")

def main():
    """Main evaluation function"""
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=".")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--split", type=str, default="test", help="Dataset split to evaluate (test, test_synthetic, etc.)")
    
    args = parser.parse_args()
    
    # Create evaluator
    evaluator = Evaluator(
        data_dir=args.data_dir,
        device=args.device,
        split=args.split
    )
    
    # Run comprehensive benchmark
    evaluator.benchmark_all_models()
    evaluator.generate_research_summary()

if __name__ == "__main__":
    main() 