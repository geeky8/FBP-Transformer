#!/usr/bin/env python3
"""
Comprehensive evaluation and visualization script for research paper
Compares FBP-enhanced model with original Outfit Transformer
Generates publication-ready figures demonstrating novelty and impact
"""

import os
import sys

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import json
from sklearn.metrics import roc_auc_score, accuracy_score, confusion_matrix, roc_curve
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from tqdm import tqdm
from datetime import datetime

from models.outfit_transformer import create_model
from utils.dataset import create_deepfashion_dataloader, DeepFashionDataset

# Set style for publication quality plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

class PaperVisualizationGenerator:
    def __init__(self, data_dir="data/deep_fashion_data", device="cuda"):
        """
        Initialize the visualization generator
        Args:
            data_dir: Path to dataset
            device: Computing device
        """
        self.data_dir = data_dir
        self.device = device
        self.results_dir = "results/paper_figures"
        os.makedirs(self.results_dir, exist_ok=True)
        
        # Load dataset info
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
        
        # Model paths
        self.fbp_model_path = "results/fbp_20250721_014823/best_model_val.pt"
        self.original_model_path = "results/original_20250720_225539/best_model.pt"
        
        # Results storage
        self.evaluation_results = {}
        
    def load_models(self):
        """Load both FBP and Original models"""
        print("Loading models...")
        
        # Load FBP model
        self.fbp_model = create_model(
            model_type="fbp",
            num_classes=self.num_classes,
            clip_dim=512,
            face_dim=512,
            body_dim=512,
            hidden_dim=512,
            num_layers=4,
            num_heads=8,
            dropout=0.1,
            max_items=8
        ).to(self.device)
        
        fbp_checkpoint = torch.load(self.fbp_model_path, map_location=self.device)
        self.fbp_model.load_state_dict(fbp_checkpoint['model_state_dict'])
        self.fbp_model.eval()
        
        # Load Original model
        self.original_model = create_model(
            model_type="original",
            num_classes=self.num_classes,
            clip_dim=512,
            hidden_dim=512,
            num_layers=4,
            num_heads=8,
            dropout=0.1,
            max_items=8
        ).to(self.device)
        
        original_checkpoint = torch.load(self.original_model_path, map_location=self.device)
        self.original_model.load_state_dict(original_checkpoint['model_state_dict'])
        self.original_model.eval()
        
        print("Models loaded successfully!")
        
    def evaluate_models(self):
        """Evaluate both models and collect detailed metrics"""
        print("Evaluating models...")
        
        # Storage for predictions and true labels
        models = {
            'FBP-Transformer': self.fbp_model,
            'Original Transformer': self.original_model
        }
        
        for model_name, model in models.items():
            print(f"Evaluating {model_name}...")
            
            all_predictions = []
            all_probabilities = []
            all_true_labels = []
            all_embeddings = []
            
            with torch.no_grad():
                for batch in tqdm(self.test_loader, desc=f"Testing {model_name}"):
                    clip_features = batch['clip_features'].to(self.device)
                    labels = batch['label'].to(self.device)  # Note: 'label' not 'labels'
                    
                    if model_name == 'FBP-Transformer':
                        face_features = batch['face_embeddings'].to(self.device)  # Correct key name
                        body_features = batch['body_embeddings'].to(self.device)  # Correct key name
                        logits, embeddings = model(clip_features, face_features, body_features)
                    else:
                        logits, embeddings = model(clip_features)
                    
                    # Get predictions and probabilities
                    probabilities = torch.softmax(logits, dim=1)
                    predictions = torch.argmax(logits, dim=1)
                    
                    all_predictions.extend(predictions.cpu().numpy())
                    all_probabilities.extend(probabilities.cpu().numpy())
                    all_true_labels.extend(labels.cpu().numpy())
                    all_embeddings.extend(embeddings.cpu().numpy())
            
            # Calculate metrics
            accuracy = accuracy_score(all_true_labels, all_predictions)
            
            # For multiclass AUC, use ovr (one-vs-rest)
            try:
                auc = roc_auc_score(all_true_labels, all_probabilities, multi_class='ovr', average='weighted')
            except:
                auc = 0.0  # Fallback if AUC calculation fails
            
            # Per-class accuracy
            confusion_mat = confusion_matrix(all_true_labels, all_predictions)
            per_class_accuracy = confusion_mat.diagonal() / confusion_mat.sum(axis=1)
            
            # Store results
            self.evaluation_results[model_name] = {
                'accuracy': accuracy,
                'auc': auc,
                'predictions': all_predictions,
                'probabilities': all_probabilities,
                'true_labels': all_true_labels,
                'embeddings': all_embeddings,
                'per_class_accuracy': per_class_accuracy,
                'confusion_matrix': confusion_mat
            }
            
            print(f"{model_name} - Accuracy: {accuracy:.4f}, AUC: {auc:.4f}")
    
    def create_training_curves_comparison(self):
        """Figure 1: Training curves comparison"""
        print("Creating training curves comparison...")
        
        # Load training histories
        with open("results/fbp_20250721_014823/training_history.json", 'r') as f:
            fbp_history = json.load(f)
        
        with open("results/original_20250720_225539/training_history.json", 'r') as f:
            original_history = json.load(f)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Training loss comparison
        epochs_fbp = range(len(fbp_history['train_losses']))
        epochs_orig = range(len(original_history['train_losses']))
        
        ax1.plot(epochs_fbp, fbp_history['train_losses'], 'b-', linewidth=2, 
                label='FBP-Transformer', marker='o', markersize=4)
        ax1.plot(epochs_orig, original_history['train_losses'], 'r--', linewidth=2, 
                label='Original Transformer', marker='s', markersize=4)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Training Loss', fontsize=12)
        ax1.set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)
        
        # Validation loss comparison
        ax2.plot(epochs_fbp, fbp_history['val_losses'], 'b-', linewidth=2, 
                label='FBP-Transformer', marker='o', markersize=4)
        ax2.plot(epochs_orig, original_history['val_losses'], 'r--', linewidth=2, 
                label='Original Transformer', marker='s', markersize=4)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Validation Loss', fontsize=12)
        ax2.set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{self.results_dir}/training_curves_comparison.png", dpi=300, bbox_inches='tight')
        plt.savefig(f"{self.results_dir}/training_curves_comparison.pdf", bbox_inches='tight')
        plt.show()
        
    def create_performance_metrics_comparison(self):
        """Figure 2: Performance metrics bar chart"""
        print("Creating performance metrics comparison...")
        
        # Prepare data
        metrics = ['Accuracy', 'AUC']
        fbp_scores = [
            self.evaluation_results['FBP-Transformer']['accuracy'],
            self.evaluation_results['FBP-Transformer']['auc']
        ]
        original_scores = [
            self.evaluation_results['Original Transformer']['accuracy'],
            self.evaluation_results['Original Transformer']['auc']
        ]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bars1 = ax.bar(x - width/2, original_scores, width, label='Original Transformer', 
                      color='#ff7f7f', alpha=0.8, edgecolor='black', linewidth=1)
        bars2 = ax.bar(x + width/2, fbp_scores, width, label='FBP-Transformer', 
                      color='#7fbf7f', alpha=0.8, edgecolor='black', linewidth=1)
        
        # Add value labels on bars
        for i, (bar1, bar2) in enumerate(zip(bars1, bars2)):
            height1 = bar1.get_height()
            height2 = bar2.get_height()
            ax.text(bar1.get_x() + bar1.get_width()/2., height1 + 0.01,
                   f'{height1:.3f}', ha='center', va='bottom', fontweight='bold')
            ax.text(bar2.get_x() + bar2.get_width()/2., height2 + 0.01,
                   f'{height2:.3f}', ha='center', va='bottom', fontweight='bold')
            
            # Calculate improvement
            improvement = ((height2 - height1) / height1) * 100
            ax.text(x[i], max(height1, height2) + 0.05, f'+{improvement:.1f}%',
                   ha='center', va='bottom', fontsize=11, fontweight='bold', color='green')
        
        ax.set_xlabel('Metrics', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Performance Comparison: FBP vs Original Transformer', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim(0, 1.0)
        
        plt.tight_layout()
        plt.savefig(f"{self.results_dir}/performance_metrics_comparison.png", dpi=300, bbox_inches='tight')
        plt.savefig(f"{self.results_dir}/performance_metrics_comparison.pdf", bbox_inches='tight')
        plt.show()
        
    def create_confusion_matrix_comparison(self):
        """Figure 3: Confusion matrices side by side"""
        print("Creating confusion matrix comparison...")
        
        # Get product type names
        idx_to_product_type = {v: k for k, v in DeepFashionDataset.product_type_to_idx.items()}
        class_names = [idx_to_product_type[i] for i in range(self.num_classes)]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        
        # Original model confusion matrix
        cm_orig = self.evaluation_results['Original Transformer']['confusion_matrix']
        cm_orig_norm = cm_orig.astype('float') / cm_orig.sum(axis=1)[:, np.newaxis]
        
        sns.heatmap(cm_orig_norm, annot=True, fmt='.2f', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names, ax=ax1)
        ax1.set_title('Original Transformer\nConfusion Matrix', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Predicted Label', fontsize=12)
        ax1.set_ylabel('True Label', fontsize=12)
        
        # FBP model confusion matrix
        cm_fbp = self.evaluation_results['FBP-Transformer']['confusion_matrix']
        cm_fbp_norm = cm_fbp.astype('float') / cm_fbp.sum(axis=1)[:, np.newaxis]
        
        sns.heatmap(cm_fbp_norm, annot=True, fmt='.2f', cmap='Greens', 
                   xticklabels=class_names, yticklabels=class_names, ax=ax2)
        ax2.set_title('FBP-Transformer\nConfusion Matrix', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Predicted Label', fontsize=12)
        ax2.set_ylabel('True Label', fontsize=12)
        
        plt.tight_layout()
        plt.savefig(f"{self.results_dir}/confusion_matrix_comparison.png", dpi=300, bbox_inches='tight')
        plt.savefig(f"{self.results_dir}/confusion_matrix_comparison.pdf", bbox_inches='tight')
        plt.show()
        
    def create_per_class_accuracy_comparison(self):
        """Figure 4: Per-class accuracy comparison"""
        print("Creating per-class accuracy comparison...")
        
        # Get product type names
        idx_to_product_type = {v: k for k, v in DeepFashionDataset.product_type_to_idx.items()}
        class_names = [idx_to_product_type[i] for i in range(self.num_classes)]
        
        fbp_acc = self.evaluation_results['FBP-Transformer']['per_class_accuracy']
        orig_acc = self.evaluation_results['Original Transformer']['per_class_accuracy']
        
        # Create DataFrame for easier plotting
        df = pd.DataFrame({
            'Class': class_names,
            'Original Transformer': orig_acc,
            'FBP-Transformer': fbp_acc,
            'Improvement': fbp_acc - orig_acc
        })
        
        # Sort by improvement
        df = df.sort_values('Improvement', ascending=True)
        
        fig, ax = plt.subplots(figsize=(15, 10))
        
        x = np.arange(len(class_names))
        width = 0.35
        
        bars1 = ax.barh(x - width/2, df['Original Transformer'], width, 
                       label='Original Transformer', color='#ff7f7f', alpha=0.8)
        bars2 = ax.barh(x + width/2, df['FBP-Transformer'], width, 
                       label='FBP-Transformer', color='#7fbf7f', alpha=0.8)
        
        ax.set_xlabel('Accuracy', fontsize=12)
        ax.set_ylabel('Product Categories', fontsize=12)
        ax.set_title('Per-Class Accuracy Comparison', fontsize=14, fontweight='bold')
        ax.set_yticks(x)
        ax.set_yticklabels(df['Class'])
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3, axis='x')
        ax.set_xlim(0, 1.0)
        
        plt.tight_layout()
        plt.savefig(f"{self.results_dir}/per_class_accuracy_comparison.png", dpi=300, bbox_inches='tight')
        plt.savefig(f"{self.results_dir}/per_class_accuracy_comparison.pdf", bbox_inches='tight')
        plt.show()
        
    def create_embedding_visualization(self):
        """Figure 5: t-SNE visualization of learned embeddings"""
        print("Creating embedding visualization...")
        
        # Sample embeddings for visualization (use subset for computational efficiency)
        n_samples = 1000
        
        fbp_embeddings = np.array(self.evaluation_results['FBP-Transformer']['embeddings'][:n_samples])
        orig_embeddings = np.array(self.evaluation_results['Original Transformer']['embeddings'][:n_samples])
        labels = np.array(self.evaluation_results['FBP-Transformer']['true_labels'][:n_samples])
        
        # Apply t-SNE
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        
        fbp_tsne = tsne.fit_transform(fbp_embeddings)
        orig_tsne = tsne.fit_transform(orig_embeddings)
        
        # Get product type names for coloring
        idx_to_product_type = {v: k for k, v in DeepFashionDataset.product_type_to_idx.items()}
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        
        # Original model embeddings
        scatter1 = ax1.scatter(orig_tsne[:, 0], orig_tsne[:, 1], c=labels, 
                              cmap='tab20', alpha=0.6, s=20)
        ax1.set_title('Original Transformer\nEmbedding Visualization (t-SNE)', 
                     fontsize=14, fontweight='bold')
        ax1.set_xlabel('t-SNE Component 1', fontsize=12)
        ax1.set_ylabel('t-SNE Component 2', fontsize=12)
        
        # FBP model embeddings
        scatter2 = ax2.scatter(fbp_tsne[:, 0], fbp_tsne[:, 1], c=labels, 
                              cmap='tab20', alpha=0.6, s=20)
        ax2.set_title('FBP-Transformer\nEmbedding Visualization (t-SNE)', 
                     fontsize=14, fontweight='bold')
        ax2.set_xlabel('t-SNE Component 1', fontsize=12)
        ax2.set_ylabel('t-SNE Component 2', fontsize=12)
        
        plt.tight_layout()
        plt.savefig(f"{self.results_dir}/embedding_visualization.png", dpi=300, bbox_inches='tight')
        plt.savefig(f"{self.results_dir}/embedding_visualization.pdf", bbox_inches='tight')
        plt.show()
        
    def create_improvement_heatmap(self):
        """Figure 6: Improvement heatmap showing where FBP excels"""
        print("Creating improvement heatmap...")
        
        # Calculate per-class improvements
        fbp_acc = self.evaluation_results['FBP-Transformer']['per_class_accuracy']
        orig_acc = self.evaluation_results['Original Transformer']['per_class_accuracy']
        improvements = ((fbp_acc - orig_acc) / orig_acc) * 100
        
        # Get product type names
        idx_to_product_type = {v: k for k, v in DeepFashionDataset.product_type_to_idx.items()}
        class_names = [idx_to_product_type[i] for i in range(self.num_classes)]
        
        # Create improvement matrix (reshape for heatmap)
        improvement_matrix = improvements.reshape(-1, 1)
        
        fig, ax = plt.subplots(figsize=(8, 12))
        
        # Create heatmap
        sns.heatmap(improvement_matrix, 
                   annot=True, 
                   fmt='.1f', 
                   cmap='RdYlGn', 
                   center=0,
                   yticklabels=class_names,
                   xticklabels=['% Improvement'],
                   cbar_kws={'label': 'Accuracy Improvement (%)'},
                   ax=ax)
        
        ax.set_title('Per-Class Accuracy Improvement\n(FBP vs Original)', 
                    fontsize=14, fontweight='bold')
        ax.set_ylabel('Product Categories', fontsize=12)
        
        plt.tight_layout()
        plt.savefig(f"{self.results_dir}/improvement_heatmap.png", dpi=300, bbox_inches='tight')
        plt.savefig(f"{self.results_dir}/improvement_heatmap.pdf", bbox_inches='tight')
        plt.show()
        
    def create_summary_table(self):
        """Table 1: Comprehensive metrics summary"""
        print("Creating summary table...")
        
        # Calculate additional metrics
        fbp_results = self.evaluation_results['FBP-Transformer']
        orig_results = self.evaluation_results['Original Transformer']
        
        # Calculate macro and micro averages
        fbp_macro_acc = np.mean(fbp_results['per_class_accuracy'])
        orig_macro_acc = np.mean(orig_results['per_class_accuracy'])
        
        # Create summary table
        summary_data = {
            'Metric': [
                'Overall Accuracy',
                'Macro-Average Accuracy', 
                'Weighted AUC',
                'Best Class Accuracy',
                'Worst Class Accuracy',
                'Std Dev of Class Accuracies'
            ],
            'Original Transformer': [
                f"{orig_results['accuracy']:.4f}",
                f"{orig_macro_acc:.4f}",
                f"{orig_results['auc']:.4f}",
                f"{np.max(orig_results['per_class_accuracy']):.4f}",
                f"{np.min(orig_results['per_class_accuracy']):.4f}",
                f"{np.std(orig_results['per_class_accuracy']):.4f}"
            ],
            'FBP-Transformer': [
                f"{fbp_results['accuracy']:.4f}",
                f"{fbp_macro_acc:.4f}",
                f"{fbp_results['auc']:.4f}",
                f"{np.max(fbp_results['per_class_accuracy']):.4f}",
                f"{np.min(fbp_results['per_class_accuracy']):.4f}",
                f"{np.std(fbp_results['per_class_accuracy']):.4f}"
            ],
            'Improvement': [
                f"{((fbp_results['accuracy'] - orig_results['accuracy']) / orig_results['accuracy'] * 100):+.2f}%",
                f"{((fbp_macro_acc - orig_macro_acc) / orig_macro_acc * 100):+.2f}%",
                f"{((fbp_results['auc'] - orig_results['auc']) / orig_results['auc'] * 100):+.2f}%",
                f"{((np.max(fbp_results['per_class_accuracy']) - np.max(orig_results['per_class_accuracy'])) / np.max(orig_results['per_class_accuracy']) * 100):+.2f}%",
                f"{((np.min(fbp_results['per_class_accuracy']) - np.min(orig_results['per_class_accuracy'])) / np.min(orig_results['per_class_accuracy']) * 100):+.2f}%",
                f"{((np.std(orig_results['per_class_accuracy']) - np.std(fbp_results['per_class_accuracy'])) / np.std(orig_results['per_class_accuracy']) * 100):+.2f}%"
            ]
        }
        
        df_summary = pd.DataFrame(summary_data)
        
        # Create table visualization
        fig, ax = plt.subplots(figsize=(14, 8))
        ax.axis('tight')
        ax.axis('off')
        
        table = ax.table(cellText=df_summary.values,
                        colLabels=df_summary.columns,
                        cellLoc='center',
                        loc='center',
                        bbox=[0, 0, 1, 1])
        
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1, 2)
        
        # Style the table
        for (i, j), cell in table.get_celld().items():
            if i == 0:  # Header row
                cell.set_text_props(weight='bold')
                cell.set_facecolor('#40466e')
                cell.set_text_props(color='white')
            elif j == 3:  # Improvement column
                improvement_val = float(df_summary.iloc[i-1, j].replace('%', '').replace('+', ''))
                if improvement_val > 0:
                    cell.set_facecolor('#d4edda')  # Light green
                else:
                    cell.set_facecolor('#f8d7da')  # Light red
            else:
                cell.set_facecolor('#f8f9fa')
        
        plt.title('Comprehensive Performance Comparison\nFBP-Transformer vs Original Transformer', 
                 fontsize=16, fontweight='bold', pad=20)
        plt.savefig(f"{self.results_dir}/summary_table.png", dpi=300, bbox_inches='tight')
        plt.savefig(f"{self.results_dir}/summary_table.pdf", bbox_inches='tight')
        plt.show()
        
        # Save as CSV for LaTeX tables
        df_summary.to_csv(f"{self.results_dir}/summary_table.csv", index=False)
        
    def generate_all_visualizations(self):
        """Generate all publication-ready visualizations"""
        print("=" * 50)
        print("GENERATING PUBLICATION-READY VISUALIZATIONS")
        print("=" * 50)
        
        # Load models and evaluate
        self.load_models()
        self.evaluate_models()
        
        # Generate all figures
        self.create_training_curves_comparison()           # Figure 1
        self.create_performance_metrics_comparison()       # Figure 2  
        self.create_confusion_matrix_comparison()          # Figure 3
        self.create_per_class_accuracy_comparison()        # Figure 4
        self.create_embedding_visualization()              # Figure 5
        self.create_improvement_heatmap()                  # Figure 6
        self.create_summary_table()                        # Table 1
        
        # Save evaluation results
        results_summary = {
            'timestamp': datetime.now().isoformat(),
            'fbp_model_path': self.fbp_model_path,
            'original_model_path': self.original_model_path,
            'evaluation_results': {
                'FBP-Transformer': {
                    'accuracy': float(self.evaluation_results['FBP-Transformer']['accuracy']),
                    'auc': float(self.evaluation_results['FBP-Transformer']['auc']),
                    'per_class_accuracy': self.evaluation_results['FBP-Transformer']['per_class_accuracy'].tolist()
                },
                'Original Transformer': {
                    'accuracy': float(self.evaluation_results['Original Transformer']['accuracy']),
                    'auc': float(self.evaluation_results['Original Transformer']['auc']),
                    'per_class_accuracy': self.evaluation_results['Original Transformer']['per_class_accuracy'].tolist()
                }
            }
        }
        
        with open(f"{self.results_dir}/evaluation_summary.json", 'w') as f:
            json.dump(results_summary, f, indent=2)
        
        print("\n" + "=" * 50)
        print("ALL VISUALIZATIONS GENERATED SUCCESSFULLY!")
        print(f"Figures saved in: {self.results_dir}/")
        print("=" * 50)

def main():
    """Main execution function"""
    # Check if CUDA is available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Initialize visualization generator
    viz_gen = PaperVisualizationGenerator(
        data_dir="data/deep_fashion_data",
        device=device
    )
    
    # Generate all visualizations
    viz_gen.generate_all_visualizations()

if __name__ == "__main__":
    main()
