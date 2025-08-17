"""
Benchmark FBP-Transformer model against baseline
Compare performance across key metrics
"""

import torch
import torch.nn as nn
from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from models.outfit_transformer import OutfitTransformer
from models.fusion_models import GatedFusion
from utils.validated_dataset import create_validated_dataloaders

class ModelBenchmark:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.results_dir = Path("results/benchmark")
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup data
        print("Loading datasets...")
        _, _, self.test_loader = create_validated_dataloaders(
            batch_size=32,
            use_quality_filtered=True,
            use_validated_embeddings=True
        )
        
        self.num_classes = len(self.test_loader.dataset.categories)
        
        # Load models
        print("Loading models...")
        self.baseline = self.load_baseline_model()
        self.gated_model = self.load_gated_model()
        
        # Loss function
        self.criterion = nn.CrossEntropyLoss()
        
        # Results storage
        self.results = {
            'compatibility': {'baseline': 0, 'gated': 0},
            'retrieval': {'baseline': 0, 'gated': 0}
        }
    
    def load_baseline_model(self):
        print("Loading baseline transformer model...")
        model = OutfitTransformer(
            clip_dim=512,
            text_dim=512,
            hidden_dim=512,
            num_classes=self.num_classes
        ).to(self.device)
        
        checkpoint = torch.load('best_fbp-transformer.pth', map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        return model
    
    def load_gated_model(self):
        print("Loading gated fusion model...")
        model = GatedFusion(
            input_dim=512,
            hidden_dim=512,
            num_classes=self.num_classes
        ).to(self.device)
        
        checkpoint = torch.load('models/checkpoints/gated_fusion.pth', map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        return model
    
    def evaluate_model(self, model, task='compatibility'):
        correct = 0
        total = 0
        total_loss = 0
        
        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc=f"Evaluating {task}"):
                # Move data to device
                inputs = {k: v.to(self.device) if torch.is_tensor(v) else v 
                         for k, v in batch.items()}
                
                # Forward pass
                if isinstance(model, GatedFusion):
                    outputs = model(
                        inputs['clip_embedding'],
                        inputs['face_embedding'],
                        inputs['body_embedding']
                    )
                else:
                    outputs = model(
                        inputs['clip_embedding'],
                        text_embeddings=inputs['face_embedding']
                    )
                
                # Calculate metrics
                labels = inputs['category_label']
                loss = self.criterion(outputs, labels)
                total_loss += loss.item()
                
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        accuracy = 100. * correct / total
        avg_loss = total_loss / len(self.test_loader)
        
        return accuracy, avg_loss
    
    def run_benchmark(self):
        print("\nStarting benchmark evaluation...")
        
        # Evaluate compatibility prediction
        print("\nEvaluating outfit compatibility prediction:")
        baseline_comp_acc, baseline_comp_loss = self.evaluate_model(self.baseline, 'compatibility')
        gated_comp_acc, gated_comp_loss = self.evaluate_model(self.gated_model, 'compatibility')
        
        # Store results
        self.results['compatibility']['baseline'] = baseline_comp_acc
        self.results['compatibility']['gated'] = gated_comp_acc
        
        # Evaluate retrieval performance
        print("\nEvaluating item retrieval performance:")
        baseline_ret_acc, baseline_ret_loss = self.evaluate_model(self.baseline, 'retrieval')
        gated_ret_acc, gated_ret_loss = self.evaluate_model(self.gated_model, 'retrieval')
        
        # Store results
        self.results['retrieval']['baseline'] = baseline_ret_acc
        self.results['retrieval']['gated'] = gated_ret_acc
        
        # Print results
        print("\nFinal Results:")
        print(f"Compatibility Task:")
        print(f"  Baseline:     {baseline_comp_acc:.2f}% (loss: {baseline_comp_loss:.4f})")
        print(f"  Gated Fusion: {gated_comp_acc:.2f}% (loss: {gated_comp_loss:.4f})")
        print(f"\nRetrieval Task:")
        print(f"  Baseline:     {baseline_ret_acc:.2f}% (loss: {baseline_ret_loss:.4f})")
        print(f"  Gated Fusion: {gated_ret_acc:.2f}% (loss: {gated_ret_loss:.4f})")
        
        # Save results
        self.save_results()
        self.create_visualization()
    
    def save_results(self):
        """Save benchmark results to JSON"""
        with open(self.results_dir / 'benchmark_results.json', 'w') as f:
            json.dump(self.results, f, indent=2)
        print(f"\nResults saved to: {self.results_dir}/benchmark_results.json")
    
    def create_visualization(self):
        """Generate comparison visualization"""
        plt.style.use('default')
        plt.rcParams['figure.facecolor'] = 'white'
        plt.rcParams['axes.grid'] = True
        plt.rcParams['grid.alpha'] = 0.3
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Data
        models = ['Original\nModel', 'Gated Fusion\nModel']
        compatibility_scores = [
            self.results['compatibility']['baseline'],
            self.results['compatibility']['gated']
        ]
        retrieval_scores = [
            self.results['retrieval']['baseline'],
            self.results['retrieval']['gated']
        ]
        
        # Plot compatibility
        x = np.arange(len(models))
        width = 0.6
        
        ax1.bar(x, compatibility_scores, width, color=['#3498db', '#2ecc71'])
        ax1.set_title('(a) Outfit Compatibility Prediction', pad=20, fontsize=12)
        ax1.set_ylabel('Compatibility Accuracy (%)')
        ax1.set_xticks(x)
        ax1.set_xticklabels(models)
        
        # Add improvement percentage for compatibility
        improvement = ((compatibility_scores[1] - compatibility_scores[0]) / compatibility_scores[0]) * 100
        ax1.text(1, compatibility_scores[1] + 0.1, f'+{improvement:.1f}%', 
                ha='center', va='bottom', color='#e74c3c')
        
        # Plot retrieval
        ax2.bar(x, retrieval_scores, width, color=['#3498db', '#2ecc71'])
        ax2.set_title('(b) Item Retrieval Performance', pad=20, fontsize=12)
        ax2.set_ylabel('Fill-in-the-Blank Accuracy (%)')
        ax2.set_xticks(x)
        ax2.set_xticklabels(models)
        
        # Add improvement percentage for retrieval
        improvement = ((retrieval_scores[1] - retrieval_scores[0]) / retrieval_scores[0]) * 100
        ax2.text(1, retrieval_scores[1] + 0.1, f'+{improvement:.1f}%',
                ha='center', va='bottom', color='#e74c3c')
        
        plt.tight_layout()
        
        # Save visualization
        plt.savefig(self.results_dir / 'model_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Visualization saved to: {self.results_dir}/model_comparison.png")

if __name__ == '__main__':
    benchmark = ModelBenchmark()
    benchmark.run_benchmark()
