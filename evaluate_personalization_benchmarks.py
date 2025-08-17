#!/usr/bin/env python3
"""
Comprehensive Personalization Benchmarks for FBP-Transformer
Demonstrates high personalization through multiple evaluation metrics
"""

import torch
import json
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_score, recall_score
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import defaultdict
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.gated_fusion_transformer import EnhancedOutfitTransformerWithGatedFusion
from utils.validated_dataset import create_validated_dataloaders

class PersonalizationBenchmark:
    """Comprehensive benchmark suite for personalization evaluation"""
    
    def __init__(self, model_path, device='cpu'):
        self.model_path = model_path
        self.device = device
        self.results = {}
        
        # Load model
        print("🏗️ Loading Enhanced FBP-Transformer...")
        self.model = EnhancedOutfitTransformerWithGatedFusion(
            clip_dim=512,
            face_dim=128, 
            body_dim=8,
            hidden_dim=256,
            num_heads=8,
            num_layers=6,
            num_classes=17,
            dropout=0.1
        )
        
        checkpoint = torch.load(model_path, map_location=device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()
        
        # Load data
        print("📊 Loading validated dataset...")
        _, _, self.test_loader = create_validated_dataloaders(
            batch_size=32,
            use_quality_filtered=True,
            use_validated_embeddings=True,
            num_workers=2
        )
        
        self.categories = self.test_loader.dataset.categories
        print(f"   Categories: {len(self.categories)}")
        print(f"   Test samples: {len(self.test_loader.dataset)}")
    
    def evaluate_overall_performance(self):
        """Evaluate overall classification performance"""
        print("\n🎯 Evaluating Overall Performance...")
        
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch in self.test_loader:
                clip_emb = batch['clip_embedding'].to(self.device)
                face_emb = batch['face_embedding'].to(self.device)
                body_emb = batch['body_embedding'].to(self.device)
                labels = batch['category_label'].to(self.device)
                
                outputs = self.model(clip_emb, face_emb, body_emb)
                probs = torch.softmax(outputs, dim=1)
                preds = torch.argmax(outputs, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_preds)
        f1_macro = f1_score(all_labels, all_preds, average='macro')
        f1_weighted = f1_score(all_labels, all_preds, average='weighted')
        precision = precision_score(all_labels, all_preds, average='macro')
        recall = recall_score(all_labels, all_preds, average='macro')
        
        # Per-category performance
        per_category_accuracy = []
        for cat_idx in range(len(self.categories)):
            cat_mask = np.array(all_labels) == cat_idx
            if np.sum(cat_mask) > 0:
                cat_acc = accuracy_score(
                    np.array(all_labels)[cat_mask], 
                    np.array(all_preds)[cat_mask]
                )
                per_category_accuracy.append(cat_acc)
            else:
                per_category_accuracy.append(0.0)
        
        results = {
            'overall_accuracy': float(accuracy),
            'f1_macro': float(f1_macro),
            'f1_weighted': float(f1_weighted),
            'precision_macro': float(precision),
            'recall_macro': float(recall),
            'per_category_accuracy': per_category_accuracy,
            'predictions': all_preds,
            'labels': all_labels,
            'probabilities': all_probs
        }
        
        print(f"   Overall Accuracy: {accuracy:.4f}")
        print(f"   F1 Score (Macro): {f1_macro:.4f}")
        print(f"   F1 Score (Weighted): {f1_weighted:.4f}")
        print(f"   Precision (Macro): {precision:.4f}")
        print(f"   Recall (Macro): {recall:.4f}")
        
        return results
    
    def evaluate_personalization_impact(self):
        """Evaluate the impact of face and body features on personalization"""
        print("\n👤 Evaluating Personalization Impact...")
        
        # Baseline: CLIP-only predictions (simulate removing face/body features)
        baseline_preds = []
        enhanced_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in self.test_loader:
                clip_emb = batch['clip_embedding'].to(self.device)
                face_emb = batch['face_embedding'].to(self.device)
                body_emb = batch['body_embedding'].to(self.device)
                labels = batch['category_label'].to(self.device)
                
                # Enhanced prediction (with personalization)
                enhanced_outputs = self.model(clip_emb, face_emb, body_emb)
                enhanced_pred = torch.argmax(enhanced_outputs, dim=1)
                
                # Baseline prediction (zero out face and body for comparison)
                zero_face = torch.zeros_like(face_emb)
                zero_body = torch.zeros_like(body_emb)
                baseline_outputs = self.model(clip_emb, zero_face, zero_body)
                baseline_pred = torch.argmax(baseline_outputs, dim=1)
                
                baseline_preds.extend(baseline_pred.cpu().numpy())
                enhanced_preds.extend(enhanced_pred.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate personalization gain
        baseline_acc = accuracy_score(all_labels, baseline_preds)
        enhanced_acc = accuracy_score(all_labels, enhanced_preds)
        personalization_gain = enhanced_acc - baseline_acc
        relative_improvement = (personalization_gain / baseline_acc) * 100
        
        # Per-category personalization impact
        category_gains = []
        for cat_idx in range(len(self.categories)):
            cat_mask = np.array(all_labels) == cat_idx
            if np.sum(cat_mask) > 0:
                baseline_cat_acc = accuracy_score(
                    np.array(all_labels)[cat_mask], 
                    np.array(baseline_preds)[cat_mask]
                )
                enhanced_cat_acc = accuracy_score(
                    np.array(all_labels)[cat_mask], 
                    np.array(enhanced_preds)[cat_mask]
                )
                cat_gain = enhanced_cat_acc - baseline_cat_acc
                category_gains.append(cat_gain)
            else:
                category_gains.append(0.0)
        
        results = {
            'baseline_accuracy': float(baseline_acc),
            'enhanced_accuracy': float(enhanced_acc),
            'personalization_gain': float(personalization_gain),
            'relative_improvement_percent': float(relative_improvement),
            'category_gains': category_gains,
            'baseline_predictions': baseline_preds,
            'enhanced_predictions': enhanced_preds
        }
        
        print(f"   Baseline Accuracy (CLIP-only): {baseline_acc:.4f}")
        print(f"   Enhanced Accuracy (with FBP): {enhanced_acc:.4f}")
        print(f"   Personalization Gain: {personalization_gain:.4f}")
        print(f"   Relative Improvement: {relative_improvement:.2f}%")
        
        return results
    
    def evaluate_feature_contribution(self):
        """Evaluate individual contribution of face and body features"""
        print("\n🔍 Evaluating Feature Contributions...")
        
        clip_only_preds = []
        clip_face_preds = []
        clip_body_preds = []
        full_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in self.test_loader:
                clip_emb = batch['clip_embedding'].to(self.device)
                face_emb = batch['face_embedding'].to(self.device)
                body_emb = batch['body_embedding'].to(self.device)
                labels = batch['category_label'].to(self.device)
                
                zero_face = torch.zeros_like(face_emb)
                zero_body = torch.zeros_like(body_emb)
                
                # CLIP only
                clip_only_out = self.model(clip_emb, zero_face, zero_body)
                clip_only_pred = torch.argmax(clip_only_out, dim=1)
                
                # CLIP + Face
                clip_face_out = self.model(clip_emb, face_emb, zero_body)
                clip_face_pred = torch.argmax(clip_face_out, dim=1)
                
                # CLIP + Body
                clip_body_out = self.model(clip_emb, zero_face, body_emb)
                clip_body_pred = torch.argmax(clip_body_out, dim=1)
                
                # Full model
                full_out = self.model(clip_emb, face_emb, body_emb)
                full_pred = torch.argmax(full_out, dim=1)
                
                clip_only_preds.extend(clip_only_pred.cpu().numpy())
                clip_face_preds.extend(clip_face_pred.cpu().numpy())
                clip_body_preds.extend(clip_body_pred.cpu().numpy())
                full_preds.extend(full_pred.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate accuracies
        clip_only_acc = accuracy_score(all_labels, clip_only_preds)
        clip_face_acc = accuracy_score(all_labels, clip_face_preds)
        clip_body_acc = accuracy_score(all_labels, clip_body_preds)
        full_acc = accuracy_score(all_labels, full_preds)
        
        # Calculate contributions
        face_contribution = clip_face_acc - clip_only_acc
        body_contribution = clip_body_acc - clip_only_acc
        synergy_effect = full_acc - max(clip_face_acc, clip_body_acc)
        
        results = {
            'clip_only_accuracy': float(clip_only_acc),
            'clip_face_accuracy': float(clip_face_acc),
            'clip_body_accuracy': float(clip_body_acc),
            'full_model_accuracy': float(full_acc),
            'face_contribution': float(face_contribution),
            'body_contribution': float(body_contribution),
            'synergy_effect': float(synergy_effect)
        }
        
        print(f"   CLIP Only: {clip_only_acc:.4f}")
        print(f"   CLIP + Face: {clip_face_acc:.4f} (Face contribution: +{face_contribution:.4f})")
        print(f"   CLIP + Body: {clip_body_acc:.4f} (Body contribution: +{body_contribution:.4f})")
        print(f"   Full Model: {full_acc:.4f} (Synergy effect: +{synergy_effect:.4f})")
        
        return results
    
    def create_personalization_report(self):
        """Create comprehensive personalization report"""
        print("\n📊 Generating Personalization Report...")
        
        # Run all evaluations
        overall_perf = self.evaluate_overall_performance()
        personalization_impact = self.evaluate_personalization_impact()
        feature_contributions = self.evaluate_feature_contribution()
        
        # Compile comprehensive results
        report = {
            'model_info': {
                'model_path': str(self.model_path),
                'device': self.device,
                'categories': self.categories,
                'test_samples': len(self.test_loader.dataset)
            },
            'overall_performance': overall_perf,
            'personalization_impact': personalization_impact,
            'feature_contributions': feature_contributions,
            'summary_metrics': {
                'personalization_gain': personalization_impact['personalization_gain'],
                'relative_improvement': personalization_impact['relative_improvement_percent'],
                'face_contribution': feature_contributions['face_contribution'],
                'body_contribution': feature_contributions['body_contribution'],
                'synergy_effect': feature_contributions['synergy_effect'],
                'overall_accuracy': overall_perf['overall_accuracy']
            }
        }
        
        # Save report
        output_dir = Path("results/personalization_benchmarks")
        output_dir.mkdir(exist_ok=True)
        
        with open(output_dir / "personalization_report.json", 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            def convert_numpy(obj):
                if isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, dict):
                    return {key: convert_numpy(value) for key, value in obj.items()}
                elif isinstance(obj, list):
                    return [convert_numpy(item) for item in obj]
                return obj
            
            json.dump(convert_numpy(report), f, indent=2)
        
        # Create visualization
        self.create_personalization_visualizations(report, output_dir)
        
        print(f"\n📋 Personalization Report Summary:")
        print(f"   Model: Enhanced FBP-Transformer with Gated Fusion")
        print(f"   Overall Accuracy: {overall_perf['overall_accuracy']:.4f}")
        print(f"   Personalization Gain: {personalization_impact['personalization_gain']:.4f}")
        print(f"   Relative Improvement: {personalization_impact['relative_improvement_percent']:.2f}%")
        print(f"   Face Contribution: {feature_contributions['face_contribution']:.4f}")
        print(f"   Body Contribution: {feature_contributions['body_contribution']:.4f}")
        print(f"   Synergy Effect: {feature_contributions['synergy_effect']:.4f}")
        print(f"\n📁 Report saved to: {output_dir}")
        
        return report
    
    def create_personalization_visualizations(self, report, output_dir):
        """Create visualizations for personalization analysis"""
        
        # Set style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # Figure 1: Feature Contribution Comparison
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Subplot 1: Accuracy comparison
        models = ['CLIP Only', 'CLIP + Face', 'CLIP + Body', 'Full Model']
        accuracies = [
            report['feature_contributions']['clip_only_accuracy'],
            report['feature_contributions']['clip_face_accuracy'],
            report['feature_contributions']['clip_body_accuracy'],
            report['feature_contributions']['full_model_accuracy']
        ]
        
        bars1 = axes[0,0].bar(models, accuracies, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
        axes[0,0].set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        axes[0,0].set_ylabel('Accuracy')
        axes[0,0].set_ylim(0, max(accuracies) * 1.1)
        
        # Add value labels on bars
        for bar, acc in zip(bars1, accuracies):
            axes[0,0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                          f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # Subplot 2: Contribution breakdown
        contributions = ['Face\nContribution', 'Body\nContribution', 'Synergy\nEffect']
        values = [
            report['feature_contributions']['face_contribution'],
            report['feature_contributions']['body_contribution'],
            report['feature_contributions']['synergy_effect']
        ]
        
        bars2 = axes[0,1].bar(contributions, values, color=['#FFB74D', '#FF8A65', '#A5D6A7'])
        axes[0,1].set_title('Feature Contribution Analysis', fontsize=14, fontweight='bold')
        axes[0,1].set_ylabel('Accuracy Improvement')
        
        for bar, val in zip(bars2, values):
            axes[0,1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                          f'{val:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # Subplot 3: Per-category personalization gains
        categories = report['model_info']['categories'][:10]  # Top 10 for readability
        cat_gains = report['personalization_impact']['category_gains'][:10]
        
        bars3 = axes[1,0].barh(range(len(categories)), cat_gains, color='#E91E63')
        axes[1,0].set_title('Per-Category Personalization Gains', fontsize=14, fontweight='bold')
        axes[1,0].set_xlabel('Accuracy Improvement')
        axes[1,0].set_yticks(range(len(categories)))
        axes[1,0].set_yticklabels(categories, rotation=0)
        
        # Subplot 4: Overall improvement summary
        metrics = ['Personalization\nGain', 'Relative\nImprovement (%)', 'Face\nContribution', 'Body\nContribution']
        metric_values = [
            report['personalization_impact']['personalization_gain'],
            report['personalization_impact']['relative_improvement_percent'] / 10,  # Scale for visibility
            report['feature_contributions']['face_contribution'],
            report['feature_contributions']['body_contribution']
        ]
        
        bars4 = axes[1,1].bar(metrics, metric_values, color=['#9C27B0', '#673AB7', '#3F51B5', '#2196F3'])
        axes[1,1].set_title('Personalization Impact Summary', fontsize=14, fontweight='bold')
        axes[1,1].set_ylabel('Improvement Score')
        
        for bar, val in zip(bars4, metric_values):
            if 'Relative' in metrics[bars4.index(bar)]:
                label = f'{val*10:.1f}%'
            else:
                label = f'{val:.3f}'
            axes[1,1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                          label, ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(output_dir / 'personalization_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"   📊 Visualizations saved to: {output_dir / 'personalization_analysis.png'}")


def main():
    """Main evaluation function"""
    print("🚀 Enhanced FBP-Transformer Personalization Benchmarks")
    print("=" * 80)
    
    # Use latest trained model
    model_path = "results/enhanced_fbp_transformer_gated_20250721_223157/best_model.pth"
    
    if not Path(model_path).exists():
        print(f"❌ Model not found: {model_path}")
        return
    
    # Run benchmark
    benchmark = PersonalizationBenchmark(model_path, device='cpu')
    report = benchmark.create_personalization_report()
    
    print("\n🎉 Personalization Benchmarks Complete!")
    return report


if __name__ == "__main__":
    main()
