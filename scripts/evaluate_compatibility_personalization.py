#!/usr/bin/env python3
"""
DeepFashion Compatibility Prediction and Personalization Evaluation
Focuses on compatibility prediction AUC and personalization gain metrics
"""

import torch
import json
import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score
from tqdm import tqdm
import argparse
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.outfit_transformer import OutfitTransformer, OutfitTransformerWithFace
from models.sota_baselines import TypeAwareModel, SCENetModel, CSANetModel
from utils.dataset import DeepFashionDataset
from torch.utils.data import DataLoader


def create_model(model_type, num_classes=2, **kwargs):
    """Create model based on type"""
    if model_type == "original":
        return OutfitTransformer(num_classes=num_classes, **kwargs)
    elif model_type == "enhanced":
        return OutfitTransformerWithFace(num_classes=num_classes, **kwargs)
    elif model_type == "type_aware":
        return TypeAwareModel(**kwargs)
    elif model_type == "sce_net":
        return SCENetModel(**kwargs)
    elif model_type == "csa_net":
        return CSANetModel(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


class CompatibilityPersonalizationEvaluator:
    def __init__(self, data_dir, device="cpu"):
        self.data_dir = data_dir
        self.device = device
        
        # Load test dataset
        print("Loading DeepFashion test dataset...")
        self.test_dataset = DeepFashionDataset(
            data_dir=data_dir,
            split="test",
            max_items=8
        )
        self.test_loader = DataLoader(
            self.test_dataset,
            batch_size=32,
            shuffle=False,
            num_workers=0
        )
        print(f"Loaded {len(self.test_dataset)} test samples")
    
    def evaluate_compatibility_prediction(self, model_path, model_type="original"):
        """Evaluate model on compatibility prediction"""
        print(f"Evaluating {model_type} model on compatibility prediction...")
        
        # Load model with appropriate parameters for each type
        if model_type == "original":
            model = OutfitTransformer(
                num_classes=2,
                clip_dim=512,
                hidden_dim=512,
                num_layers=4,
                num_heads=8,
                dropout=0.1,
                max_items=8
            )
        elif model_type == "enhanced":
            model = OutfitTransformerWithFace(
                num_classes=2,
                clip_dim=512,
                face_dim=128,
                body_dim=8,
                hidden_dim=512,
                num_layers=4,
                num_heads=8,
                dropout=0.1,
                max_items=8
            )
        elif model_type in ["type_aware", "sce_net", "csa_net"]:
            # SOTA models don't need face/body parameters
            if model_type == "type_aware":
                model = TypeAwareModel(clip_dim=512, hidden_dim=512, num_classes=2)
            elif model_type == "sce_net":
                model = SCENetModel(clip_dim=512, hidden_dim=512, num_classes=2)
            elif model_type == "csa_net":
                model = CSANetModel(clip_dim=512, hidden_dim=512, num_classes=2)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        model = model.to(self.device)
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc="Compatibility Evaluation"):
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
                
                # Get compatibility probability
                probs = torch.softmax(logits, dim=-1)[:, 1]  # Positive class
                
                all_predictions.extend(probs.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        try:
            auc = roc_auc_score(all_labels, all_predictions)
        except ValueError:
            auc = 0.5
        
        accuracy = accuracy_score(all_labels, [1 if p > 0.5 else 0 for p in all_predictions])
        
        return {
            "auc": float(auc),
            "accuracy": float(accuracy),
            "predictions": [float(p) for p in all_predictions],
            "labels": [int(l) for l in all_labels]
        }
    
    def evaluate_personalization_gain(self, original_path, enhanced_path):
        """Evaluate personalization gain between original and enhanced models"""
        print("Evaluating personalization gain...")
        
        # Evaluate original model
        original_results = self.evaluate_compatibility_prediction(original_path, "original")
        
        # Evaluate enhanced model
        enhanced_results = self.evaluate_compatibility_prediction(enhanced_path, "enhanced")
        
        # Calculate improvements
        auc_improvement = enhanced_results["auc"] - original_results["auc"]
        acc_improvement = enhanced_results["accuracy"] - original_results["accuracy"]
        
        # Calculate relative improvements
        auc_relative_improvement = (auc_improvement / original_results["auc"]) * 100 if original_results["auc"] > 0 else 0
        acc_relative_improvement = (acc_improvement / original_results["accuracy"]) * 100 if original_results["accuracy"] > 0 else 0
        
        return {
            "original_auc": original_results["auc"],
            "enhanced_auc": enhanced_results["auc"],
            "auc_improvement": float(auc_improvement),
            "auc_relative_improvement": float(auc_relative_improvement),
            "original_accuracy": original_results["accuracy"],
            "enhanced_accuracy": enhanced_results["accuracy"],
            "accuracy_improvement": float(acc_improvement),
            "accuracy_relative_improvement": float(acc_relative_improvement)
        }
    
    def benchmark_all_models(self):
        """Benchmark all available models"""
        print("Starting compatibility prediction and personalization benchmark...")
        
        results = {}
        import glob
        
        # Find available models
        model_paths = {
            "Original": glob.glob("results/original_*/best_model.pt"),
            "Enhanced": glob.glob("results/enhanced_*/best_model.pt"),
            "Compatibility Original": glob.glob("results/compatibility_original_*/best_model.pt"),
            "Compatibility Enhanced": glob.glob("results/compatibility_enhanced_*/best_model.pt"),
            "Type-Aware": glob.glob("results/sota_type_aware_*/best_model.pt"),
            "SCE-Net": glob.glob("results/sota_sce_net_*/best_model.pt"),
            "CSA-Net": glob.glob("results/sota_csa_net_*/best_model.pt")
        }
        
        # Model type mapping
        model_type_map = {
            "Original": "original",
            "Enhanced": "enhanced", 
            "Compatibility Original": "original",
            "Compatibility Enhanced": "enhanced",
            "Type-Aware": "type_aware",
            "SCE-Net": "sce_net",
            "CSA-Net": "csa_net"
        }
        
        # Evaluate each model
        for model_name, paths in model_paths.items():
            if paths:
                try:
                    model_type = model_type_map[model_name]
                    comp_results = self.evaluate_compatibility_prediction(paths[0], model_type)
                    results[model_name] = comp_results
                    print(f"{model_name}: AUC={comp_results['auc']:.4f}, Acc={comp_results['accuracy']:.4f}")
                except Exception as e:
                    print(f"Error evaluating {model_name}: {e}")
        
        # Calculate personalization gain if both models available
        if (model_paths["Original"] and model_paths["Enhanced"]):
            try:
                personalization_results = self.evaluate_personalization_gain(
                    model_paths["Original"][0], 
                    model_paths["Enhanced"][0]
                )
                results["Personalization Gain"] = personalization_results
                print(f"\nPersonalization Gain:")
                print(f"  AUC Improvement: {personalization_results['auc_improvement']:.4f} ({personalization_results['auc_relative_improvement']:.2f}%)")
                print(f"  Accuracy Improvement: {personalization_results['accuracy_improvement']:.4f} ({personalization_results['accuracy_relative_improvement']:.2f}%)")
            except Exception as e:
                print(f"Error calculating personalization gain: {e}")
        
        # Print summary
        print("\n" + "="*80)
        print("COMPATIBILITY PREDICTION RESULTS")
        print("="*80)
        
        # Sort by AUC
        sorted_results = sorted(
            [(k, v) for k, v in results.items() if "auc" in v],
            key=lambda x: x[1]["auc"],
            reverse=True
        )
        
        for model_name, result in sorted_results:
            print(f"{model_name:25s}: AUC={result['auc']:.4f}, Acc={result['accuracy']:.4f}")
        
        # Save results
        os.makedirs("results", exist_ok=True)
        with open("results/compatibility_personalization_results.json", "w") as f:
            json.dump(results, f, indent=2)
        
        print(f"\nResults saved to: results/compatibility_personalization_results.json")
        
        return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate compatibility prediction and personalization")
    parser.add_argument("--data_dir", type=str, default="data/deep_fashion_data", help="Data directory")
    parser.add_argument("--device", type=str, default="cpu", help="Device to use")
    
    args = parser.parse_args()
    
    evaluator = CompatibilityPersonalizationEvaluator(args.data_dir, args.device)
    results = evaluator.benchmark_all_models()
    
    return results


if __name__ == "__main__":
    main() 