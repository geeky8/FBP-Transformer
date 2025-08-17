import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from models.outfit_transformer import OutfitTransformer
from models.fusion_models import GatedFusion
from utils.validated_dataset import create_validated_dataloaders
import torch.nn as nntorch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from models.outfit_transformer import OutfitTransformer
from utils.validated_dataset import create_validated_dataloaders

class ModelComparison:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.batch_size = 32
        
        # Setup data
        print("Loading datasets...")
        self.train_loader, self.val_loader, self.test_loader = create_validated_dataloaders(
            batch_size=self.batch_size,
            use_quality_filtered=True,
            use_validated_embeddings=True
        )
        
        # Initialize models
        print("Initializing models...")
        self.original_model = self.load_original_model()
        self.gated_model = self.load_gated_model()
        
    def load_original_model(self):
        model = OutfitTransformer(
            clip_dim=512,
            text_dim=512,
            hidden_dim=512,  # Match the checkpoint dimensions
            num_classes=len(self.train_loader.dataset.categories),
            num_heads=8,
            num_layers=4,
            max_items=8
        ).to(self.device)
        
        # Load pretrained weights for original model
        checkpoint = torch.load('results/original_20250724_030753/best_model_val.pt', map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        return model
        
    def load_gated_model(self):
        model = GatedFusion(
            embedding_dim=512
        ).to(self.device)
        
        # Load pretrained weights for gated fusion model
        checkpoint = torch.load('models/checkpoints/gated_fusion.pth', map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        return model
    
    def evaluate_model(self, model, data_loader, task='compatibility'):
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in data_loader:
                clip_emb = batch['clip_embedding'].to(self.device)
                face_emb = batch['face_embedding'].to(self.device)
                body_emb = batch['body_embedding'].to(self.device)
                labels = batch['category_label'].to(self.device)
                
                if isinstance(model, GatedFusion):
                    # Pad face and body embeddings to match clip_emb size
                    padded_face_emb = torch.zeros_like(clip_emb)
                    padded_face_emb[:, :face_emb.shape[1]] = face_emb
                    
                    padded_body_emb = torch.zeros_like(clip_emb)
                    padded_body_emb[:, :body_emb.shape[1]] = body_emb
                    
                    # For text embeddings, create zero tensor of same size
                    text_emb = torch.zeros_like(clip_emb)
                    
                    outputs = model(clip_emb, padded_face_emb, padded_body_emb, text_emb)
                    predicted = outputs > 0  # Convert to binary predictions (0 or 1)
                    target = (labels > 0).float()  # Convert labels to binary format
                else:
                    # Original model expects [batch_size, num_items, clip_dim]
                    clip_emb = clip_emb.unsqueeze(1)  # [batch_size, 1, clip_dim]
                    outputs, _ = model(clip_emb)  # Get logits only, ignore embeddings
                    _, predicted = outputs.max(1)
                    target = labels
                
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        accuracy = 100. * correct / total
        return accuracy
    
    def run_comparison(self):
        print("\nEvaluating Original Model...")
        original_accuracy = self.evaluate_model(self.original_model, self.test_loader)
        print(f"Original Model Test Accuracy: {original_accuracy:.2f}%")
        
        print("\nEvaluating Gated Fusion Model...")
        gated_accuracy = self.evaluate_model(self.gated_model, self.test_loader)
        print(f"Gated Fusion Model Test Accuracy: {gated_accuracy:.2f}%")
        
        # Calculate improvement
        improvement = ((gated_accuracy - original_accuracy) / original_accuracy) * 100
        print(f"\nRelative Improvement: {improvement:+.2f}%")
        
        # Create visualization
        self.visualize_results(original_accuracy, gated_accuracy)
    
    def visualize_results(self, original_accuracy, gated_accuracy):
        plt.rcParams['figure.facecolor'] = 'white'
        plt.rcParams['axes.grid'] = True
        plt.rcParams['grid.alpha'] = 0.3
        
        plt.figure(figsize=(10, 6))
        
        # Data
        models = ['Original Model', 'Gated Fusion Model']
        accuracies = [original_accuracy, gated_accuracy]
        
        # Create bar plot
        x = np.arange(len(models))
        width = 0.6
        
        plt.bar(x, accuracies, width, color=['#3498db', '#2ecc71'])
        plt.title('Model Performance Comparison on DeepFashion Test Set', pad=20, fontsize=14)
        plt.ylabel('Test Accuracy (%)', fontsize=12)
        plt.xticks(x, models, fontsize=10)
        
        # Add value labels on bars
        for i, acc in enumerate(accuracies):
            plt.text(i, acc + 0.5, f'{acc:.2f}%', 
                    ha='center', va='bottom', fontsize=11)
        
        # Add improvement percentage
        improvement = ((gated_accuracy - original_accuracy) / original_accuracy) * 100
        plt.text(1, gated_accuracy + 2, f'+{improvement:.1f}%', 
                ha='center', va='bottom', color='#e74c3c', fontsize=12)
        
        plt.tight_layout()
        
        # Create results directory if it doesn't exist
        Path('results/figures').mkdir(parents=True, exist_ok=True)
        plt.savefig('results/figures/model_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("\nVisualization saved as results/figures/model_comparison.png")

if __name__ == '__main__':
    comparison = ModelComparison()
    comparison.run_comparison()
