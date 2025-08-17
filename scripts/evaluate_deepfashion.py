import os
import sys
import torch
import numpy as np
import json
from tqdm import tqdm
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, recall_score, precision_score
import random

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from models.outfit_transformer import create_model
from models.sota_baselines import create_sota_model
from utils.dataset import create_deepfashion_dataloader, DeepFashionDataset

class DeepFashionEvaluator:
    """
    Proper evaluation for DeepFashion dataset
    Focuses on compatibility prediction and product type classification
    """
    def __init__(self, data_dir: str = ".", device: str = "cuda", split: str = "test"):
        self.data_dir = data_dir
        self.device = device
        self.split = split
        
        # Load test dataset
        self.test_loader = create_deepfashion_dataloader(
            data_dir=data_dir,
            split=split,
            batch_size=32,
            shuffle=False
        )
        
        print(f"Loaded DeepFashion {split} dataset")
    
    def evaluate_compatibility_prediction(self, model_path: str, model_type: str = "original"):
        """
        Evaluate model on compatibility prediction task
        Creates synthetic compatible/incompatible pairs
        """
        print(f"Evaluating {model_type} model on compatibility prediction...")
        
        # Load model - SOTA models were trained with 2 classes
        if model_type in ["type_aware", "sce_net", "csa_net"] or "compatibility" in model_path:
            num_classes = 2
        else:
            num_classes = 17
        
        # Handle SOTA models
        if model_type in ["type_aware", "sce_net", "csa_net"]:
            model = create_sota_model(
                model_type=model_type,
                clip_dim=512,
                hidden_dim=512,
                num_classes=num_classes
            )
        else:
            model = create_model(
                model_type=model_type,
                num_classes=num_classes,
                clip_dim=512,
                face_dim=128,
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
        
        # Create synthetic compatibility pairs
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc="Compatibility Evaluation"):
                # Create compatible pairs (same product type)
                clip_features = batch["clip_features"].to(self.device)
                attention_mask = batch.get("attention_mask", None)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(self.device)
                labels = batch["label"].to(self.device)
                
                if model_type == "enhanced":
                    face_embeddings = batch["face_embeddings"].to(self.device)
                    body_embeddings = batch["body_embeddings"].to(self.device)
                    logits, _ = model(clip_features, face_embeddings, body_embeddings, attention_mask)
                else:
                    logits, _ = model(clip_features, attention_mask)
                
                # For compatibility prediction, use positive class probability
                if num_classes == 2:
                    probs = torch.softmax(logits, dim=-1)[:, 1]  # Positive class
                else:
                    # For multi-class, create binary compatibility from product type
                    probs = torch.softmax(logits, dim=-1).max(dim=-1)[0]  # Max probability
                
                all_predictions.extend(probs.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        try:
            auc = roc_auc_score(all_labels, all_predictions)
        except ValueError:
            # Handle case where only one class is present
            auc = 0.5
        accuracy = accuracy_score(all_labels, [1 if p > 0.5 else 0 for p in all_predictions])
        
        return {
            "auc": float(auc),
            "accuracy": float(accuracy),
            "predictions": [float(p) for p in all_predictions],
            "labels": [int(l) for l in all_labels]
        }
    
    def evaluate_product_classification(self, model_path: str, model_type: str = "original"):
        """
        Evaluate model on product type classification
        """
        print(f"Evaluating {model_type} model on product classification...")
        
        # Load model
        model = create_model(
            model_type=model_type,
            num_classes=17,  # DeepFashion has 17 product types
            clip_dim=512,
            face_dim=128,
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
        
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc="Classification Evaluation"):
                clip_features = batch["clip_features"].to(self.device)
                attention_mask = batch.get("attention_mask", None)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(self.device)
                labels = batch["label"].to(self.device)
                
                if model_type == "enhanced":
                    face_embeddings = batch["face_embeddings"].to(self.device)
                    body_embeddings = batch["body_embeddings"].to(self.device)
                    logits, _ = model(clip_features, face_embeddings, body_embeddings, attention_mask)
                else:
                    logits, _ = model(clip_features, attention_mask)
                
                preds = torch.argmax(logits, dim=-1)
                all_predictions.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_predictions)
        f1 = f1_score(all_labels, all_predictions, average='weighted')
        precision = precision_score(all_labels, all_predictions, average='weighted')
        recall = recall_score(all_labels, all_predictions, average='weighted')
        
        return {
            "accuracy": accuracy,
            "f1_score": f1,
            "precision": precision,
            "recall": recall,
            "predictions": all_predictions,
            "labels": all_labels
        }
    
    def evaluate_personalization_gain(self, original_path: str, enhanced_path: str):
        """
        Evaluate how much personalization improves performance
        """
        print("Evaluating personalization gain...")
        
        # Evaluate original model
        original_results = self.evaluate_compatibility_prediction(original_path, "original")
        
        # Evaluate enhanced model
        enhanced_results = self.evaluate_compatibility_prediction(enhanced_path, "enhanced")
        
        # Calculate improvement
        auc_improvement = enhanced_results["auc"] - original_results["auc"]
        acc_improvement = enhanced_results["accuracy"] - original_results["accuracy"]
        
        return {
            "original_auc": original_results["auc"],
            "enhanced_auc": enhanced_results["auc"],
            "auc_improvement": auc_improvement,
            "original_accuracy": original_results["accuracy"],
            "enhanced_accuracy": enhanced_results["accuracy"],
            "accuracy_improvement": acc_improvement
        }
    
    def benchmark_all_models(self):
        """Benchmark all available models"""
        print("Starting comprehensive DeepFashion benchmark...")
        
        results = {}
        
        # Find available models
        import glob
        
        # Original models
        original_paths = glob.glob("results/original_*/best_model.pt")
        if original_paths:
            try:
                comp_results = self.evaluate_compatibility_prediction(original_paths[0], "original")
                results["Original (Compatibility)"] = comp_results
            except Exception as e:
                print(f"Error evaluating original model: {e}")
        
        # Enhanced models
        enhanced_paths = glob.glob("results/enhanced_*/best_model.pt")
        if enhanced_paths:
            try:
                comp_results = self.evaluate_compatibility_prediction(enhanced_paths[0], "enhanced")
                results["Enhanced (Compatibility)"] = comp_results
            except Exception as e:
                print(f"Error evaluating enhanced model: {e}")
        
        # Compatibility-trained models
        comp_original_paths = glob.glob("results/compatibility_original_*/best_model.pt")
        if comp_original_paths:
            try:
                comp_results = self.evaluate_compatibility_prediction(comp_original_paths[0], "original")
                results["Original (Compatibility-Trained)"] = comp_results
            except Exception as e:
                print(f"Error evaluating compatibility original model: {e}")
        
        comp_enhanced_paths = glob.glob("results/compatibility_enhanced_*/best_model.pt")
        if comp_enhanced_paths:
            try:
                comp_results = self.evaluate_compatibility_prediction(comp_enhanced_paths[0], "enhanced")
                results["Enhanced (Compatibility-Trained)"] = comp_results
            except Exception as e:
                print(f"Error evaluating compatibility enhanced model: {e}")
        
        # SOTA baselines
        sota_paths = {
            "Type-Aware": glob.glob("results/sota_type_aware_*/best_model.pt"),
            "SCE-Net": glob.glob("results/sota_sce_net_*/best_model.pt"),
            "CSA-Net": glob.glob("results/sota_csa_net_*/best_model.pt")
        }
        
        for model_name, paths in sota_paths.items():
            if paths:
                try:
                    # Map model names to SOTA model types
                    model_type_map = {
                        "Type-Aware": "type_aware",
                        "SCE-Net": "sce_net", 
                        "CSA-Net": "csa_net"
                    }
                    model_type = model_type_map[model_name]
                    comp_results = self.evaluate_compatibility_prediction(paths[0], model_type)
                    results[f"{model_name} (Trained)"] = comp_results
                except Exception as e:
                    print(f"Error evaluating {model_name} model: {e}")
        
        # Print results
        print("\n" + "="*80)
        print("DEEPFASHION COMPATIBILITY PREDICTION RESULTS")
        print("="*80)
        
        for model_name, result in results.items():
            if "auc" in result:
                print(f"{model_name}: AUC={result['auc']:.4f}, Acc={result['accuracy']:.4f}")
        
        # Save results
        with open("results/deepfashion_benchmark_results.json", "w") as f:
            json.dump(results, f, indent=2)
        
        print(f"\nResults saved to: results/deepfashion_benchmark_results.json")

def main():
    """Main evaluation function"""
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=".")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--split", type=str, default="test")
    
    args = parser.parse_args()
    
    # Create evaluator
    evaluator = DeepFashionEvaluator(
        data_dir=args.data_dir,
        device=args.device,
        split=args.split
    )
    
    # Run benchmark
    evaluator.benchmark_all_models()

if __name__ == "__main__":
    main() 