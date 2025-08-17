"""
Train and evaluate different fusion mechanisms using standardized embeddings
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import json
from pathlib import Path
from tqdm import tqdm
import numpy as np

from models.fusion_models import (
    ConcatenationFusion,
    GatedFusion,
    AttentionFusion,
    CrossModalTransformer
)

class MultimodalDataset(Dataset):
    def __init__(self, data_dir, split='train'):
        self.data_dir = Path(data_dir)
        self.split = split
        
        # Load embeddings paths
        self.clip_files = sorted(list((self.data_dir / 'clip_features').glob('*.npy')))
        self.face_files = sorted(list((self.data_dir / 'face_embeddings').glob('*.npy')))
        self.body_files = sorted(list((self.data_dir / 'body_embeddings').glob('*.npy')))
        self.text_files = sorted(list((self.data_dir / 'text_embeddings').glob('*.npy')))
        
        # Verify matching counts
        assert len(self.clip_files) == len(self.face_files) == len(self.body_files) == len(self.text_files)
        
        # Split data
        total_samples = len(self.clip_files)
        if split == 'train':
            self.indices = list(range(int(0.8 * total_samples)))
        elif split == 'val':
            self.indices = list(range(int(0.8 * total_samples), int(0.9 * total_samples)))
        else:  # test
            self.indices = list(range(int(0.9 * total_samples), total_samples))
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        idx = self.indices[idx]
        
        # Load embeddings and ensure 2D tensors
        clip_emb = torch.from_numpy(np.load(self.clip_files[idx])).float()
        face_emb = torch.from_numpy(np.load(self.face_files[idx])).float()
        body_emb = torch.from_numpy(np.load(self.body_files[idx])).float()
        text_emb = torch.from_numpy(np.load(self.text_files[idx])).float()
        
        # Ensure all embeddings are 2D with shape [1, 512]
        if clip_emb.dim() == 1:
            clip_emb = clip_emb.unsqueeze(0)
        if face_emb.dim() == 1:
            face_emb = face_emb.unsqueeze(0)
        if body_emb.dim() == 1:
            body_emb = body_emb.unsqueeze(0)
        if text_emb.dim() == 1:
            text_emb = text_emb.unsqueeze(0)
        
        if clip_emb.dim() == 3:
            clip_emb = clip_emb.squeeze(0)
        if face_emb.dim() == 3:
            face_emb = face_emb.squeeze(0)
        if body_emb.dim() == 3:
            body_emb = body_emb.squeeze(0)
        if text_emb.dim() == 3:
            text_emb = text_emb.squeeze(0)
            
        # Ensure all embeddings are 2D
        assert clip_emb.dim() == 2 and face_emb.dim() == 2 and body_emb.dim() == 2 and text_emb.dim() == 2
        
        # Generate synthetic compatibility label for demonstration
        # In a real scenario, you would load actual labels
        label = torch.randint(0, 2, (1,)).float()  # Binary classification
        
        return {
            'clip_embedding': clip_emb,
            'face_embedding': face_emb,
            'body_embedding': body_emb,
            'text_embedding': text_emb,
            'label': label
        }

class FusionModelTrainer:
    def __init__(self, model_name, embedding_dim=512, device='cuda'):
        self.model_name = model_name
        self.embedding_dim = embedding_dim
        self.device = device
        
        # Initialize model
        if model_name == 'concatenation':
            self.model = ConcatenationFusion(embedding_dim)
        elif model_name == 'gated':
            self.model = GatedFusion(embedding_dim)
        elif model_name == 'attention':
            self.model = AttentionFusion(embedding_dim)
        elif model_name == 'transformer':
            self.model = CrossModalTransformer(embedding_dim)
        else:
            raise ValueError(f"Unknown model type: {model_name}")
        
        self.model = self.model.to(device)
        
        # Loss and optimizer
        self.criterion = nn.BCEWithLogitsLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-4)
        
        # Metrics tracking
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        self.patience = 5  # Number of epochs to wait for improvement
        self.patience_counter = 0
        self.min_delta = 0.001  # Minimum change in validation loss to qualify as an improvement
    
    def train_epoch(self, train_loader):
        self.model.train()
        total_loss = 0
        total_correct = 0
        total_samples = 0
        
        pbar = tqdm(train_loader, desc=f"Training {self.model_name}")
        for batch in pbar:
            # Get embeddings
            clip_emb = batch['clip_embedding'].to(self.device)
            face_emb = batch['face_embedding'].to(self.device)
            body_emb = batch['body_embedding'].to(self.device)
            text_emb = batch['text_embedding'].to(self.device)
            labels = batch['label'].to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(clip_emb, face_emb, body_emb, text_emb)
            
            # Calculate loss
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Calculate accuracy
            predictions = (outputs > 0).float()
            correct = (predictions == labels).sum().item()
            
            total_loss += loss.item()
            total_correct += correct
            total_samples += labels.size(0)
            
            # Update progress bar
            avg_loss = total_loss / (pbar.n + 1)
            accuracy = 100 * total_correct / total_samples
            pbar.set_postfix({'loss': f'{avg_loss:.4f}', 'acc': f'{accuracy:.2f}%'})
        
        avg_loss = total_loss / len(train_loader)
        self.train_losses.append(avg_loss)
        return avg_loss, accuracy
    
    def validate(self, val_loader):
        self.model.eval()
        total_loss = 0
        total_correct = 0
        total_samples = 0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Validating {self.model_name}"):
                # Get embeddings
                clip_emb = batch['clip_embedding'].to(self.device)
                face_emb = batch['face_embedding'].to(self.device)
                body_emb = batch['body_embedding'].to(self.device)
                text_emb = batch['text_embedding'].to(self.device)
                labels = batch['label'].to(self.device)
                
                # Forward pass
                outputs = self.model(clip_emb, face_emb, body_emb, text_emb)
                
                # Calculate loss
                loss = self.criterion(outputs, labels)
                
                # Calculate accuracy
                predictions = (outputs > 0).float()
                correct = (predictions == labels).sum().item()
                
                total_loss += loss.item()
                total_correct += correct
                total_samples += labels.size(0)
        
        avg_loss = total_loss / len(val_loader)
        accuracy = 100 * total_correct / total_samples
        
        self.val_losses.append(avg_loss)
        
        # Check for improvement
        if avg_loss < (self.best_val_loss - self.min_delta):
            self.best_val_loss = avg_loss
            self.patience_counter = 0
            self.save_model()
        else:
            self.patience_counter += 1
        
        should_stop = self.patience_counter >= self.patience
        return avg_loss, accuracy, should_stop
    
    def save_model(self):
        save_path = Path(f"models/checkpoints/{self.model_name}_fusion.pth")
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss
        }, save_path)

def train_all_models(data_dir, batch_size=32, num_epochs=10):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create data loaders
    train_dataset = MultimodalDataset(data_dir, 'train')
    val_dataset = MultimodalDataset(data_dir, 'val')
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    # Initialize all models
    models = {
        'concatenation': FusionModelTrainer('concatenation', device=device),
        'gated': FusionModelTrainer('gated', device=device),
        'attention': FusionModelTrainer('attention', device=device),
        'transformer': FusionModelTrainer('transformer', device=device)
    }
    
    # Training results
    results = {name: {'train_losses': [], 'val_losses': [], 
                     'train_accs': [], 'val_accs': []} for name in models}
    
    # Train each model
    active_models = set(models.keys())
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        for name in list(active_models):  # Convert to list to avoid modifying set during iteration
            trainer = models[name]
            print(f"\nTraining {name} fusion model...")
            train_loss, train_acc = trainer.train_epoch(train_loader)
            val_loss, val_acc, should_stop = trainer.validate(val_loader)
            
            results[name]['train_losses'].append(train_loss)
            results[name]['val_losses'].append(val_loss)
            results[name]['train_accs'].append(train_acc)
            results[name]['val_accs'].append(val_acc)
            
            print(f"{name.capitalize()} Fusion:")
            print(f"Train - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
            print(f"Val   - Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            
            if should_stop:
                print(f"Early stopping {name} fusion model after {epoch + 1} epochs")
                active_models.remove(name)
        
        if not active_models:
            print("\nAll models have converged. Stopping training.")
            break
    
    # Save results
    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)
    with open(results_dir / 'fusion_comparison.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    return results

def plot_comparison(results):
    import matplotlib.pyplot as plt
    
    # Create a figure with 2 subplots (loss and accuracy)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Colors for different models
    colors = {
        'concatenation': 'blue',
        'gated': 'red',
        'attention': 'green',
        'transformer': 'purple'
    }
    
    # Plot training and validation losses
    for model_name, metrics in results.items():
        epochs = range(1, len(metrics['train_losses']) + 1)
        ax1.plot(epochs, metrics['train_losses'], '--', color=colors[model_name], 
                label=f'{model_name.capitalize()} (train)', alpha=0.5)
        ax1.plot(epochs, metrics['val_losses'], '-', color=colors[model_name], 
                label=f'{model_name.capitalize()} (val)')
    
    ax1.set_title('Loss Comparison')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot training and validation accuracies
    for model_name, metrics in results.items():
        epochs = range(1, len(metrics['train_accs']) + 1)
        ax2.plot(epochs, metrics['train_accs'], '--', color=colors[model_name], 
                label=f'{model_name.capitalize()} (train)', alpha=0.5)
        ax2.plot(epochs, metrics['val_accs'], '-', color=colors[model_name], 
                label=f'{model_name.capitalize()} (val)')
    
    ax2.set_title('Accuracy Comparison')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/fusion_comparison.png')
    plt.close()

def main():
    # Train models
    data_dir = "data/deep_fashion_data/processed/standardized_embeddings"
    results = train_all_models(data_dir, batch_size=32, num_epochs=10)
    
    # Generate visualization
    plot_comparison(results)
    
    # Print final results
    print("\nTraining completed! Final validation metrics:")
    for model_name, metrics in results.items():
        final_val_loss = metrics['val_losses'][-1]
        final_val_acc = metrics['val_accs'][-1]
        print(f"{model_name.capitalize()} Fusion:")
        print(f"Val Loss: {final_val_loss:.4f}, Val Acc: {final_val_acc:.2f}%")

if __name__ == "__main__":
    main()