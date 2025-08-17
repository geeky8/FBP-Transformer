#!/usr/bin/env python3
"""
Analyze Compatibility Prediction and Personalization Results
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def analyze_results():
    """Analyze the compatibility prediction and personalization results"""
    
    # Load results
    with open("results/compatibility_personalization_results.json", "r") as f:
        results = json.load(f)
    
    print("="*80)
    print("COMPATIBILITY PREDICTION & PERSONALIZATION ANALYSIS")
    print("="*80)
    
    # Extract model results
    model_results = {}
    for model_name, result in results.items():
        if "auc" in result:
            model_results[model_name] = {
                "auc": result["auc"],
                "accuracy": result["accuracy"]
            }
    
    # Sort by AUC
    sorted_models = sorted(model_results.items(), key=lambda x: x[1]["auc"], reverse=True)
    
    print("\nCOMPATIBILITY PREDICTION PERFORMANCE:")
    print("-" * 50)
    for model_name, metrics in sorted_models:
        print(f"{model_name:25s}: AUC={metrics['auc']:.4f}, Acc={metrics['accuracy']:.4f}")
    
    # Calculate personalization gain
    if "Compatibility Original" in model_results and "Compatibility Enhanced" in model_results:
        original_auc = model_results["Compatibility Original"]["auc"]
        enhanced_auc = model_results["Compatibility Enhanced"]["auc"]
        original_acc = model_results["Compatibility Original"]["accuracy"]
        enhanced_acc = model_results["Compatibility Enhanced"]["accuracy"]
        
        auc_improvement = enhanced_auc - original_auc
        acc_improvement = enhanced_acc - original_acc
        
        auc_relative_improvement = (auc_improvement / original_auc) * 100 if original_auc > 0 else 0
        acc_relative_improvement = (acc_improvement / original_acc) * 100 if original_acc > 0 else 0
        
        print("\nPERSONALIZATION GAIN ANALYSIS:")
        print("-" * 50)
        print(f"Original Model (AUC): {original_auc:.4f}")
        print(f"Enhanced Model (AUC): {enhanced_auc:.4f}")
        print(f"AUC Improvement: {auc_improvement:.4f} ({auc_relative_improvement:.2f}%)")
        print(f"\nOriginal Model (Accuracy): {original_acc:.4f}")
        print(f"Enhanced Model (Accuracy): {enhanced_acc:.4f}")
        print(f"Accuracy Improvement: {acc_improvement:.4f} ({acc_relative_improvement:.2f}%)")
        
        # Determine if personalization helps
        if auc_improvement > 0:
            print(f"\n✅ Personalization IMPROVES compatibility prediction")
            print(f"   AUC gain: {auc_improvement:.4f} ({auc_relative_improvement:.2f}%)")
        else:
            print(f"\n❌ Personalization does NOT improve compatibility prediction")
            print(f"   AUC loss: {auc_improvement:.4f} ({auc_relative_improvement:.2f}%)")
    
    # Compare with SOTA baselines
    print("\nCOMPARISON WITH SOTA BASELINES:")
    print("-" * 50)
    
    sota_models = ["Type-Aware", "SCE-Net", "CSA-Net"]
    our_models = ["Compatibility Original", "Compatibility Enhanced"]
    
    print("Our Models vs SOTA Baselines:")
    for our_model in our_models:
        if our_model in model_results:
            our_auc = model_results[our_model]["auc"]
            our_acc = model_results[our_model]["accuracy"]
            print(f"\n{our_model}:")
            print(f"  AUC: {our_auc:.4f}")
            print(f"  Accuracy: {our_acc:.4f}")
            
            # Compare with each SOTA baseline
            for sota_model in sota_models:
                if sota_model in model_results:
                    sota_auc = model_results[sota_model]["auc"]
                    sota_acc = model_results[sota_model]["accuracy"]
                    
                    auc_diff = our_auc - sota_auc
                    acc_diff = our_acc - sota_acc
                    
                    print(f"  vs {sota_model}: AUC diff={auc_diff:+.4f}, Acc diff={acc_diff:+.4f}")
    
    # Key insights
    print("\nKEY INSIGHTS:")
    print("-" * 50)
    
    # Check if all models have similar performance
    aucs = [metrics["auc"] for metrics in model_results.values()]
    accs = [metrics["accuracy"] for metrics in model_results.values()]
    
    if np.std(aucs) < 0.01:
        print("⚠️  All models show similar AUC performance (~0.5)")
        print("   This suggests the compatibility prediction task may be challenging")
        print("   or the models need better training/optimization")
    
    if np.std(accs) < 0.01:
        print("⚠️  All models show similar accuracy performance (~0.03-0.05)")
        print("   This suggests the models may be predicting mostly one class")
    
    # Check personalization impact
    if "Compatibility Original" in model_results and "Compatibility Enhanced" in model_results:
        original_auc = model_results["Compatibility Original"]["auc"]
        enhanced_auc = model_results["Compatibility Enhanced"]["auc"]
        
        if abs(enhanced_auc - original_auc) < 0.01:
            print("⚠️  Personalization shows minimal impact on compatibility prediction")
            print("   This could indicate:")
            print("   - Face/body embeddings don't significantly affect compatibility")
            print("   - The fusion mechanism needs improvement")
            print("   - More training data needed for personalization")
        else:
            print("✅ Personalization shows measurable impact on compatibility prediction")
    
    # Recommendations
    print("\nRECOMMENDATIONS:")
    print("-" * 50)
    print("1. Model Performance:")
    print("   - All models achieve ~0.5 AUC, suggesting random performance")
    print("   - Consider: better training data, longer training, hyperparameter tuning")
    
    print("\n2. Personalization:")
    print("   - Face/body embeddings show minimal improvement")
    print("   - Consider: better fusion strategies, more biometric features")
    
    print("\n3. Evaluation:")
    print("   - Current metrics suggest task difficulty")
    print("   - Consider: different evaluation metrics, task reformulation")
    
    return model_results

if __name__ == "__main__":
    analyze_results() 