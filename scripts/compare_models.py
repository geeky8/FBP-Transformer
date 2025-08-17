#!/usr/bin/env python3
"""
Compare Original vs FBP (Face-Body-Personalized) Outfit Transformer Models
"""

import os
import sys
import torch
import numpy as np
import json
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report
import pandas as pd

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from models.outfit_transformer import create_model
from utils.dataset import create_deepfashion_dataloader, DeepFashionDataset

class ModelComparer:
    def __init__(self, data_dir: str = "data/deep_fashion_data", device: str = "cpu"):
        self.data_dir = data_dir
        self.device = device
        
        # Initialize dataset
        if DeepFashionDataset.product_type_to_idx is None:
            _ = DeepFashionDataset(data_dir=data_dir, split="train")
        self.num_classes = len(DeepFashionDataset.product_type_to_idx)
        
        # Create test dataloader
        self.test_loader = create_deepfashion_dataloader(
            data_dir=data_dir,
            split="test",
            batch_size=32,
            shuffle=False
        )
        
        self.results = {}
        
    def evaluate_model(self, model_path: str, model_type: str, model_name: str):
        """Evaluate a single model"""
        print(f"Evaluating {model_name} ({model_type}) from {model_path}")
        
        # Create model with appropriate face dimensions
        if model_type == "original":
            # Original model doesn't use face embeddings
            model = create_model(
                model_type=model_type,
                clip_dim=512,
                hidden_dim=512,
                num_layers=4,
                num_heads=8,
                dropout=0.1,
                max_items=8,
                num_classes=self.num_classes
            ).to(self.device)
        else:
            # Enhanced model uses 128D face embeddings (projected to 512D)
            model = create_model(
                model_type=model_type,
                clip_dim=512,
                face_dim=128,  # FBP model was trained with 128D face embeddings
                body_dim=8,
                hidden_dim=512,
                num_layers=4,
                num_heads=8,
                dropout=0.1,
                max_items=8,
                num_classes=self.num_classes
            ).to(self.device)
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        
        # Evaluation
        predictions = []
        targets = []
        all_probs = []
        
        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc=f"Evaluating {model_name}"):
                clip_features = batch["clip_features"].to(self.device)
                labels = batch["label"].to(self.device)
                
                # Skip invalid labels
                valid_mask = labels >= 0
                if not valid_mask.any():
                    continue
                    
                clip_features = clip_features[valid_mask]
                labels = labels[valid_mask]
                
                if model_type == "enhanced":
                    face_embeddings = batch["face_embeddings"].to(self.device)[valid_mask]
                    body_embeddings = batch["body_embeddings"].to(self.device)[valid_mask]
                    logits, _ = model(clip_features, face_embeddings, body_embeddings)
                else:
                    # Original model only takes CLIP features
                    logits, _ = model(clip_features)
                
                probs = torch.softmax(logits, dim=-1)
                preds = torch.argmax(logits, dim=1)
                
                predictions.extend(preds.cpu().numpy())
                targets.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        # Calculate metrics
        predictions = np.array(predictions)
        targets = np.array(targets)
        all_probs = np.array(all_probs)
        
        # Overall accuracy
        accuracy = accuracy_score(targets, predictions)
        
        # Per-class accuracy
        class_accuracy = {}
        for i in range(self.num_classes):
            class_mask = targets == i
            if class_mask.sum() > 0:
                class_acc = accuracy_score(targets[class_mask], predictions[class_mask])
                class_accuracy[f"class_{i}"] = class_acc
        
        # AUC (one-vs-rest)
        try:
            auc = roc_auc_score(targets, all_probs, multi_class='ovr', average='macro')
        except:
            auc = 0.5  # Default if AUC calculation fails
        
        results = {
            "accuracy": accuracy,
            "auc": auc,
            "class_accuracy": class_accuracy,
            "predictions": predictions.tolist(),
            "targets": targets.tolist(),
            "probs": all_probs.tolist()
        }
        
        self.results[model_name] = results
        print(f"{model_name}: Accuracy={accuracy:.4f}, AUC={auc:.4f}")
        
        return results
    
    def evaluate_model_with_data_dir(self, model_path: str, model_type: str, model_name: str, data_dir: str):
        """Evaluate a single model with specific data directory"""
        print(f"Evaluating {model_name} ({model_type}) from {model_path}")
        print(f"Using data directory: {data_dir}")
        
        # Create test dataloader for this specific data directory
        test_loader = create_deepfashion_dataloader(
            data_dir=data_dir,
            split="test",
            batch_size=32,
            shuffle=False
        )
        
        # Create model
        if model_type == "original":
            # Original model doesn't use face embeddings
            model = create_model(
                model_type=model_type,
                clip_dim=512,
                hidden_dim=512,
                num_layers=4,
                num_heads=8,
                dropout=0.1,
                max_items=8,
                num_classes=self.num_classes
            ).to(self.device)
        else:
            # Enhanced model uses 128D face embeddings (projected to 512D)
            model = create_model(
                model_type=model_type,
                clip_dim=512,
                face_dim=128,  # FBP model was trained with 128D face embeddings
                body_dim=8,
                hidden_dim=512,
                num_layers=4,
                num_heads=8,
                dropout=0.1,
                max_items=8,
                num_classes=self.num_classes
            ).to(self.device)
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        
        # Evaluation
        predictions = []
        targets = []
        all_probs = []
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc=f"Evaluating {model_name}"):
                clip_features = batch["clip_features"].to(self.device)
                labels = batch["label"].to(self.device)
                
                # Skip invalid labels
                valid_mask = labels >= 0
                if not valid_mask.any():
                    continue
                    
                clip_features = clip_features[valid_mask]
                labels = labels[valid_mask]
                
                if model_type == "enhanced":
                    face_embeddings = batch["face_embeddings"].to(self.device)[valid_mask]
                    body_embeddings = batch["body_embeddings"].to(self.device)[valid_mask]
                    logits, _ = model(clip_features, face_embeddings, body_embeddings)
                else:
                    # Original model only takes CLIP features
                    logits, _ = model(clip_features)
                
                probs = torch.softmax(logits, dim=-1)
                preds = torch.argmax(logits, dim=1)
                
                predictions.extend(preds.cpu().numpy())
                targets.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        # Calculate metrics
        predictions = np.array(predictions)
        targets = np.array(targets)
        all_probs = np.array(all_probs)
        
        # Overall accuracy
        accuracy = accuracy_score(targets, predictions)
        
        # Per-class accuracy
        class_accuracy = {}
        for i in range(self.num_classes):
            class_mask = targets == i
            if class_mask.sum() > 0:
                class_acc = accuracy_score(targets[class_mask], predictions[class_mask])
                class_accuracy[f"class_{i}"] = class_acc
        
        # AUC (one-vs-rest)
        try:
            auc = roc_auc_score(targets, all_probs, multi_class='ovr', average='macro')
        except:
            auc = 0.5  # Default if AUC calculation fails
        
        results = {
            "accuracy": accuracy,
            "auc": auc,
            "class_accuracy": class_accuracy,
            "predictions": predictions.tolist(),
            "targets": targets.tolist(),
            "probs": all_probs.tolist()
        }
        
        self.results[model_name] = results
        print(f"{model_name}: Accuracy={accuracy:.4f}, AUC={auc:.4f}")
        
        return results
    
    def compare_models(self):
        """Compare original vs FBP models"""
        print("Starting model comparison...")
        
        # Define models to compare
        models_to_evaluate = [
            {
                "name": "Original Outfit Transformer",
                "type": "original",
                "path": "results/original_20250720_225539/best_model.pt",
                "data_dir": "data/deep_fashion_data"  # Use original dataset
            },
            {
                "name": "FBP-Transformer (Enhanced)",
                "type": "enhanced", 
                "path": "results/fbp_20250720_205537/best_model.pt",
                "data_dir": "data/deep_fashion_data"  # Use original dataset with 128D face embeddings
            }
        ]
        
        # Evaluate each model
        for model_config in models_to_evaluate:
            if os.path.exists(model_config["path"]):
                try:
                    # Use model-specific data directory
                    model_data_dir = model_config.get("data_dir", self.data_dir)
                    self.evaluate_model_with_data_dir(
                        model_config["path"],
                        model_config["type"],
                        model_config["name"],
                        model_data_dir
                    )
                except Exception as e:
                    print(f"Error evaluating {model_config['name']}: {e}")
            else:
                print(f"Model not found: {model_config['path']}")
        
        # Generate comparison
        self.generate_comparison_table()
        self.generate_visualizations()
        self.generate_detailed_analysis()
    
    def generate_comparison_table(self):
        """Generate comparison table"""
        print("\n" + "="*80)
        print("MODEL COMPARISON RESULTS")
        print("="*80)
        
        table_data = []
        for model_name, results in self.results.items():
            table_data.append({
                "Model": model_name,
                "Accuracy": f"{results['accuracy']:.4f}",
                "AUC": f"{results['auc']:.4f}"
            })
        
        # Sort by accuracy
        table_data.sort(key=lambda x: float(x["Accuracy"]), reverse=True)
        
        df = pd.DataFrame(table_data)
        print(df.to_string(index=False))
        
        # Save results
        with open("results/model_comparison_results.json", "w") as f:
            json.dump(self.results, f, indent=2)
        
        print(f"\nResults saved to: results/model_comparison_results.json")
    
    def generate_visualizations(self):
        """Generate comparison visualizations"""
        os.makedirs("results/figures", exist_ok=True)
        
        if len(self.results) < 2:
            print("Need at least 2 models for comparison visualization")
            return
        
        # Extract data for plotting
        models = list(self.results.keys())
        accuracies = [self.results[model]["accuracy"] for model in models]
        aucs = [self.results[model]["auc"] for model in models]
        
        # Create comparison plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Accuracy comparison
        bars1 = ax1.bar(range(len(models)), accuracies, 
                        color=['#1f77b4', '#ff7f0e'], alpha=0.8)
        ax1.set_title("Model Accuracy Comparison", fontsize=14, fontweight='bold')
        ax1.set_ylabel("Accuracy")
        ax1.set_xticks(range(len(models)))
        ax1.set_xticklabels(models, rotation=45, ha='right')
        ax1.set_ylim(0, 1.0)
        
        # Add value labels on bars
        for bar, acc in zip(bars1, accuracies):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # AUC comparison
        bars2 = ax2.bar(range(len(models)), aucs, 
                        color=['#2ca02c', '#d62728'], alpha=0.8)
        ax2.set_title("Model AUC Comparison", fontsize=14, fontweight='bold')
        ax2.set_ylabel("AUC")
        ax2.set_xticks(range(len(models)))
        ax2.set_xticklabels(models, rotation=45, ha='right')
        ax2.set_ylim(0, 1.0)
        
        # Add value labels on bars
        for bar, auc in zip(bars2, aucs):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{auc:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig("results/figures/model_comparison.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        print("Visualizations saved to: results/figures/model_comparison.png")
    
    def generate_detailed_analysis(self):
        """Generate detailed analysis of model differences"""
        print("\n" + "="*80)
        print("DETAILED MODEL ANALYSIS")
        print("="*80)
        
        if len(self.results) < 2:
            return
        
        # Get model names
        model_names = list(self.results.keys())
        if len(model_names) >= 2:
            model1, model2 = model_names[0], model_names[1]
            
            acc_diff = self.results[model1]["accuracy"] - self.results[model2]["accuracy"]
            auc_diff = self.results[model1]["auc"] - self.results[model2]["auc"]
            
            print(f"\nComparison: {model1} vs {model2}")
            print(f"Accuracy Difference: {acc_diff:+.4f} ({acc_diff*100:+.2f}%)")
            print(f"AUC Difference: {auc_diff:+.4f} ({auc_diff*100:+.2f}%)")
            
            if acc_diff > 0:
                print(f"✅ {model1} performs better in accuracy")
            else:
                print(f"✅ {model2} performs better in accuracy")
                
            if auc_diff > 0:
                print(f"✅ {model1} performs better in AUC")
            else:
                print(f"✅ {model2} performs better in AUC")

def main():
    """Main comparison function"""
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/deep_fashion_data")
    parser.add_argument("--device", type=str, default="cpu")
    
    args = parser.parse_args()
    
    # Create comparer
    comparer = ModelComparer(
        data_dir=args.data_dir,
        device=args.device
    )
    
    # Run comparison
    comparer.compare_models()

if __name__ == "__main__":
    main() 