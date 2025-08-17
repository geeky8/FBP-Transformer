#!/usr/bin/env python3
"""
Comprehensive Model Comparison: Improved vs Original Outfit Transformer
Evaluates models on multiple metrics to provide thorough comparison
"""

import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import sys
import os

# Add the parent directory to the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.outfit_transformer import OutfitTransformer
from models.improved_outfit_transformer import ImprovedOutfitTransformer
from utils.dataset import DeepFashionDataset
from torch.utils.data import DataLoader

def load_model(model_path, model_type='improved'):
    """Load trained model"""
    try:
        if model_type == 'improved':
            model = ImprovedOutfitTransformer(
                clip_dim=512,
                face_dim=512,
                body_dim=512,
                hidden_dim=256,
                num_heads=8,
                num_layers=6,
                num_classes=17,
                dropout=0.1
            )
        else:
            model = OutfitTransformer(
                clip_dim=512,
                hidden_dim=256,
                num_heads=8,
                num_layers=6,
                num_classes=17,
                dropout=0.1
            )
        
        checkpoint = torch.load(model_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        return model
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None

def evaluate_model(model, dataloader, model_type='improved'):
    """Evaluate model on test set"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    all_predictions = []
    all_labels = []
    all_probabilities = []
    
    with torch.no_grad():
        for batch in dataloader:
            if model_type == 'improved':
                # Improved model expects face and body embeddings
                clip_features = batch['clip_features'].to(device)
                face_embeddings = batch['face_embeddings'].to(device)
                body_embeddings = batch['body_embeddings'].to(device)
                labels = batch['labels'].to(device)
                
                outputs = model(clip_features, face_embeddings, body_embeddings)
            else:
                # Original model only expects CLIP features
                clip_features = batch['clip_features'].to(device)
                labels = batch['labels'].to(device)
                
                outputs = model(clip_features)
            
            probabilities = torch.softmax(outputs, dim=1)
            predictions = torch.argmax(outputs, dim=1)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
    
    return np.array(all_predictions), np.array(all_labels), np.array(all_probabilities)

def calculate_metrics(predictions, labels, probabilities):
    """Calculate various evaluation metrics"""
    accuracy = accuracy_score(labels, predictions)
    
    # Calculate per-class accuracy
    class_accuracy = {}
    for i in range(17):  # 17 product types
        class_mask = labels == i
        if np.sum(class_mask) > 0:
            class_acc = accuracy_score(labels[class_mask], predictions[class_mask])
            class_accuracy[f'class_{i}'] = class_acc
    
    # Calculate AUC for each class (one-vs-rest)
    auc_scores = {}
    for i in range(17):
        if len(np.unique(labels)) > 1:
            try:
                auc = roc_auc_score((labels == i).astype(int), probabilities[:, i])
                auc_scores[f'class_{i}_auc'] = auc
            except:
                auc_scores[f'class_{i}_auc'] = 0.5
    
    # Calculate macro and micro AUC
    macro_auc = np.mean(list(auc_scores.values()))
    micro_auc = roc_auc_score(labels, probabilities, multi_class='ovr', average='micro')
    
    return {
        'accuracy': accuracy,
        'macro_auc': macro_auc,
        'micro_auc': micro_auc,
        'class_accuracy': class_accuracy,
        'class_auc': auc_scores
    }

def calculate_personalization_gain(improved_predictions, original_predictions, labels):
    """Calculate how much personalization improves predictions"""
    improved_correct = (improved_predictions == labels).astype(int)
    original_correct = (original_predictions == labels).astype(int)
    
    # Personalization gain: how many more correct predictions
    personalization_gain = np.mean(improved_correct - original_correct)
    
    # Agreement rate: how often both models agree
    agreement_rate = np.mean(improved_predictions == original_predictions)
    
    # Improvement rate: how often improved model is correct when original is wrong
    improvement_rate = np.mean((improved_correct == 1) & (original_correct == 0))
    
    return {
        'personalization_gain': personalization_gain,
        'agreement_rate': agreement_rate,
        'improvement_rate': improvement_rate
    }

def create_comparison_visualization(improved_metrics, original_metrics, personalization_metrics):
    """Create comprehensive comparison visualization"""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('COMPREHENSIVE MODEL COMPARISON', fontsize=16, fontweight='bold')
    
    # 1. Overall Accuracy Comparison
    ax1 = axes[0, 0]
    models = ['Original', 'Improved']
    accuracies = [original_metrics['accuracy'], improved_metrics['accuracy']]
    colors = ['red', 'blue']
    
    bars = ax1.bar(models, accuracies, color=colors, alpha=0.7)
    ax1.set_title('Overall Accuracy')
    ax1.set_ylabel('Accuracy')
    ax1.set_ylim(0, 1)
    
    # Add value labels
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{acc:.3f}', ha='center', va='bottom')
    
    # 2. AUC Comparison
    ax2 = axes[0, 1]
    auc_metrics = ['Macro AUC', 'Micro AUC']
    original_aucs = [original_metrics['macro_auc'], original_metrics['micro_auc']]
    improved_aucs = [improved_metrics['macro_auc'], improved_metrics['micro_auc']]
    
    x = np.arange(len(auc_metrics))
    width = 0.35
    
    ax2.bar(x - width/2, original_aucs, width, label='Original', color='red', alpha=0.7)
    ax2.bar(x + width/2, improved_aucs, width, label='Improved', color='blue', alpha=0.7)
    ax2.set_title('AUC Comparison')
    ax2.set_ylabel('AUC Score')
    ax2.set_xticks(x)
    ax2.set_xticklabels(auc_metrics)
    ax2.legend()
    ax2.set_ylim(0, 1)
    
    # 3. Personalization Metrics
    ax3 = axes[0, 2]
    personalization_labels = ['Personalization\nGain', 'Agreement\nRate', 'Improvement\nRate']
    personalization_values = [
        personalization_metrics['personalization_gain'],
        personalization_metrics['agreement_rate'],
        personalization_metrics['improvement_rate']
    ]
    
    colors = ['green' if x > 0 else 'red' for x in personalization_values]
    bars = ax3.bar(personalization_labels, personalization_values, color=colors, alpha=0.7)
    ax3.set_title('Personalization Effectiveness')
    ax3.set_ylabel('Rate')
    ax3.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    
    # Add value labels
    for bar, value in zip(bars, personalization_values):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{value:.3f}', ha='center', va='bottom' if height > 0 else 'top')
    
    # 4. Class-wise Accuracy Comparison
    ax4 = axes[1, 0]
    classes = list(range(17))
    original_class_acc = [original_metrics['class_accuracy'].get(f'class_{i}', 0) for i in classes]
    improved_class_acc = [improved_metrics['class_accuracy'].get(f'class_{i}', 0) for i in classes]
    
    ax4.plot(classes, original_class_acc, 'r-o', label='Original', alpha=0.7)
    ax4.plot(classes, improved_class_acc, 'b-s', label='Improved', alpha=0.7)
    ax4.set_title('Class-wise Accuracy')
    ax4.set_xlabel('Product Class')
    ax4.set_ylabel('Accuracy')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. Class-wise AUC Comparison
    ax5 = axes[1, 1]
    original_class_auc = [original_metrics['class_auc'].get(f'class_{i}_auc', 0.5) for i in classes]
    improved_class_auc = [improved_metrics['class_auc'].get(f'class_{i}_auc', 0.5) for i in classes]
    
    ax5.plot(classes, original_class_auc, 'r-o', label='Original', alpha=0.7)
    ax5.plot(classes, improved_class_auc, 'b-s', label='Improved', alpha=0.7)
    ax5.set_title('Class-wise AUC')
    ax5.set_xlabel('Product Class')
    ax5.set_ylabel('AUC')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. Improvement Analysis
    ax6 = axes[1, 2]
    improvements = [
        improved_metrics['accuracy'] - original_metrics['accuracy'],
        improved_metrics['macro_auc'] - original_metrics['macro_auc'],
        improved_metrics['micro_auc'] - original_metrics['micro_auc']
    ]
    improvement_labels = ['Accuracy\nImprovement', 'Macro AUC\nImprovement', 'Micro AUC\nImprovement']
    
    colors = ['green' if x > 0 else 'red' for x in improvements]
    bars = ax6.bar(improvement_labels, improvements, color=colors, alpha=0.7)
    ax6.set_title('Improvement Analysis')
    ax6.set_ylabel('Improvement')
    ax6.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    
    # Add value labels
    for bar, value in zip(bars, improvements):
        height = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                f'{value:.3f}', ha='center', va='bottom' if height > 0 else 'top')
    
    plt.tight_layout()
    
    # Save the comparison
    output_path = "results/comprehensive_model_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"📊 Comprehensive comparison saved to: {output_path}")
    
    plt.show()

def print_detailed_comparison(improved_metrics, original_metrics, personalization_metrics):
    """Print detailed comparison results"""
    
    print("\n" + "="*80)
    print("📊 COMPREHENSIVE MODEL COMPARISON RESULTS")
    print("="*80)
    
    print(f"\n🎯 OVERALL PERFORMANCE:")
    print(f"  Original Model:")
    print(f"    Accuracy: {original_metrics['accuracy']:.4f}")
    print(f"    Macro AUC: {original_metrics['macro_auc']:.4f}")
    print(f"    Micro AUC: {original_metrics['micro_auc']:.4f}")
    
    print(f"\n  Improved Model:")
    print(f"    Accuracy: {improved_metrics['accuracy']:.4f}")
    print(f"    Macro AUC: {improved_metrics['macro_auc']:.4f}")
    print(f"    Micro AUC: {improved_metrics['micro_auc']:.4f}")
    
    print(f"\n🚀 IMPROVEMENTS:")
    accuracy_improvement = improved_metrics['accuracy'] - original_metrics['accuracy']
    macro_auc_improvement = improved_metrics['macro_auc'] - original_metrics['macro_auc']
    micro_auc_improvement = improved_metrics['micro_auc'] - original_metrics['micro_auc']
    
    print(f"    Accuracy: {accuracy_improvement:+.4f} ({accuracy_improvement/original_metrics['accuracy']*100:+.1f}%)")
    print(f"    Macro AUC: {macro_auc_improvement:+.4f} ({macro_auc_improvement/original_metrics['macro_auc']*100:+.1f}%)")
    print(f"    Micro AUC: {micro_auc_improvement:+.4f} ({micro_auc_improvement/original_metrics['micro_auc']*100:+.1f}%)")
    
    print(f"\n🎯 PERSONALIZATION EFFECTIVENESS:")
    print(f"    Personalization Gain: {personalization_metrics['personalization_gain']:.4f}")
    print(f"    Agreement Rate: {personalization_metrics['agreement_rate']:.4f}")
    print(f"    Improvement Rate: {personalization_metrics['improvement_rate']:.4f}")
    
    print(f"\n📈 CLASS-WISE ANALYSIS:")
    print("  Top 5 Most Improved Classes:")
    improvements_by_class = []
    for i in range(17):
        original_acc = original_metrics['class_accuracy'].get(f'class_{i}', 0)
        improved_acc = improved_metrics['class_accuracy'].get(f'class_{i}', 0)
        improvement = improved_acc - original_acc
        improvements_by_class.append((i, improvement))
    
    improvements_by_class.sort(key=lambda x: x[1], reverse=True)
    for i, (class_id, improvement) in enumerate(improvements_by_class[:5]):
        print(f"    Class {class_id}: {improvement:+.4f}")
    
    print(f"\n🎉 CONCLUSION:")
    if accuracy_improvement > 0:
        print(f"  ✅ Improved model shows better overall performance")
    else:
        print(f"  ⚠️  Original model has better overall accuracy")
    
    if personalization_metrics['personalization_gain'] > 0:
        print(f"  ✅ Personalization features are effective")
    else:
        print(f"  ⚠️  Personalization features need improvement")
    
    if personalization_metrics['improvement_rate'] > 0.1:
        print(f"  ✅ Significant improvement when original model fails")
    else:
        print(f"  ⚠️  Limited improvement in difficult cases")

def main():
    """Main comparison function"""
    print("🔍 Starting comprehensive model comparison...")
    
    # Load models
    improved_model_path = "results/improved_improved_product_type_20250718_011945/best_model.pt"
    original_model_path = "results/original_20250718_001727/best_model.pt"
    
    print("📥 Loading models...")
    improved_model = load_model(improved_model_path, 'improved')
    original_model = load_model(original_model_path, 'original')
    
    if improved_model is None or original_model is None:
        print("❌ Failed to load models")
        return
    
    # Load test dataset
    print("📊 Loading test dataset...")
    test_dataset = DeepFashionDataset(
        data_dir="data/deepfashion",
        split="test",
        max_items=5
    )
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # Evaluate models
    print("🔍 Evaluating improved model...")
    improved_predictions, improved_labels, improved_probabilities = evaluate_model(
        improved_model, test_loader, 'improved'
    )
    
    print("🔍 Evaluating original model...")
    original_predictions, original_labels, original_probabilities = evaluate_model(
        original_model, test_loader, 'original'
    )
    
    # Calculate metrics
    print("📊 Calculating metrics...")
    improved_metrics = calculate_metrics(improved_predictions, improved_labels, improved_probabilities)
    original_metrics = calculate_metrics(original_predictions, original_labels, original_probabilities)
    personalization_metrics = calculate_personalization_gain(
        improved_predictions, original_predictions, improved_labels
    )
    
    # Create visualizations
    print("🎨 Creating visualizations...")
    create_comparison_visualization(improved_metrics, original_metrics, personalization_metrics)
    
    # Print detailed results
    print_detailed_comparison(improved_metrics, original_metrics, personalization_metrics)
    
    print("\n✅ Comprehensive comparison completed!")

if __name__ == "__main__":
    main() 