#!/usr/bin/env python3
"""
Enhanced training script for FBP-Transformer using validated embeddings
Includes quality monitoring and improved fusion mechanisms
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import json
from pathlib import Path
import time
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

# Import our enhanced components
from utils.validated_dataset import create_validated_dataloaders
from models.gated_fusion_transformer import EnhancedOutfitTransformerWithGatedFusion
from models.improved_outfit_transformer import ImprovedOutfitTransformer

class EarlyStopping:
    """Early stopping to prevent overfitting"""
    
    def __init__(self, patience=7, min_delta=0.001, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss = None
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(model)
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.save_checkpoint(model)
        else:
            self.counter += 1
            
        if self.counter >= self.patience:
            if self.restore_best_weights:
                model.load_state_dict(self.best_weights)
            return True
        return False
    
    def save_checkpoint(self, model):
        """Saves model when validation loss decrease."""
        self.best_weights = model.state_dict().copy()

class EmbeddingQualityTracker:
    """Track embedding quality during training"""
    
    def __init__(self):
        self.reset_stats()
    
    def reset_stats(self):
        self.clip_norms = []
        self.face_norms = []
        self.body_norms = []
        self.batch_count = 0
    
    def update(self, batch):
        """Update statistics with a training batch"""
        self.batch_count += 1
        
        # Calculate norms
        clip_norms = torch.norm(batch['clip_embedding'].flatten(1), dim=-1)
        face_norms = torch.norm(batch['face_embedding'], dim=-1)
        body_norms = torch.norm(batch['body_embedding'], dim=-1)
        
        self.clip_norms.extend(clip_norms.detach().cpu().numpy())
        self.face_norms.extend(face_norms.detach().cpu().numpy())
        self.body_norms.extend(body_norms.detach().cpu().numpy())
    
    def get_stats(self):
        """Get current embedding quality statistics"""
        if not self.clip_norms:
            return None
            
        return {
            'clip_norm_mean': np.mean(self.clip_norms),
            'clip_norm_std': np.std(self.clip_norms),
            'face_norm_mean': np.mean(self.face_norms),
            'face_norm_std': np.std(self.face_norms), 
            'body_norm_mean': np.mean(self.body_norms),
            'body_norm_std': np.std(self.body_norms),
            'zero_face_rate': np.mean(np.array(self.face_norms) < 0.01),
            'zero_body_rate': np.mean(np.array(self.body_norms) < 0.01),
            'batches_processed': self.batch_count
        }

class ValidatedTrainer:
    """Enhanced trainer for models using validated embeddings"""
    
    def __init__(
        self,
        model_name="enhanced_fbp_transformer",
        fusion_type="gated",
        use_validated_embeddings=True,
        use_quality_filtered=True,
        batch_size=32,
        learning_rate=1e-4,
        device=None,
        early_stopping_patience=7,
        early_stopping_min_delta=0.001
    ):
        self.model_name = model_name
        self.fusion_type = fusion_type
        self.use_validated = use_validated_embeddings
        self.use_quality_filtered = use_quality_filtered
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Early stopping parameters
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_min_delta = early_stopping_min_delta
        
        # Create output directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = Path(f"results/{model_name}_{fusion_type}_{timestamp}")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize tracking
        self.quality_tracker = EmbeddingQualityTracker()
        self.training_stats = {
            'train_losses': [],
            'val_losses': [],
            'train_accuracies': [],
            'val_accuracies': [],
            'embedding_quality': [],
            'learning_rates': []
        }
        
        print(f"🚀 Initializing Validated Trainer")
        print(f"   Model: {model_name}")
        print(f"   Fusion: {fusion_type}")
        print(f"   Validated embeddings: {use_validated_embeddings}")
        print(f"   Quality filtered: {use_quality_filtered}")
        print(f"   Output: {self.output_dir}")
    
    def setup_data(self):
        """Setup data loaders with validated embeddings"""
        print("📊 Setting up data loaders...")
        
        self.train_loader, self.val_loader, self.test_loader = create_validated_dataloaders(
            batch_size=self.batch_size,
            use_quality_filtered=self.use_quality_filtered,
            use_validated_embeddings=self.use_validated,
            min_quality_score=0.0,  # Use all quality-filtered data
            num_workers=4
        )
        
        # Get dataset info
        self.num_classes = len(self.train_loader.dataset.categories)
        self.categories = self.train_loader.dataset.categories
        
        print(f"   Categories: {self.num_classes}")
        print(f"   Train batches: {len(self.train_loader):,}")
        print(f"   Val batches: {len(self.val_loader):,}")
        
        # Print initial dataset quality statistics
        print("\n📈 Initial Dataset Quality Check:")
        sample_batch = next(iter(self.train_loader))
        self.quality_tracker.update(sample_batch)
        stats = self.quality_tracker.get_stats()
        if stats:
            print(f"   CLIP norm: {stats['clip_norm_mean']:.3f} ± {stats['clip_norm_std']:.3f}")
            print(f"   Face norm: {stats['face_norm_mean']:.3f} ± {stats['face_norm_std']:.3f}")
            print(f"   Body norm: {stats['body_norm_mean']:.3f} ± {stats['body_norm_std']:.3f}")
            print(f"   Zero face rate: {stats['zero_face_rate']*100:.2f}%")
            print(f"   Zero body rate: {stats['zero_body_rate']*100:.2f}%")
        
        self.quality_tracker.reset_stats()  # Reset for training
    
    def setup_model(self):
        """Setup model architecture"""
        print(f"🏗️  Setting up {self.model_name} model...")
        
        if "enhanced" in self.model_name.lower():
            # Use enhanced FBP transformer with gated fusion
            # NO CONCATENATION - Uses advanced multi-modal fusion:
            # - Gated fusion mechanisms
            # - Cross-attention between modalities  
            # - Adaptive fusion weights
            # - Transformer-based fusion
            self.model = EnhancedOutfitTransformerWithGatedFusion(
                clip_dim=512,
                face_dim=128,
                body_dim=8,
                hidden_dim=256,
                num_classes=self.num_classes,
                fusion_type=self.fusion_type,
                num_heads=8,
                num_layers=4,
                dropout=0.1
            )
        else:
            # Use improved outfit transformer
            self.model = ImprovedOutfitTransformer(
                clip_dim=512,
                face_dim=128,
                body_dim=8,
                hidden_dim=256,
                num_classes=self.num_classes,
                num_heads=8,
                num_layers=4
            )
        
        self.model = self.model.to(self.device)
        
        # Setup optimizer and scheduler
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=1e-5
        )
        
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=50,
            eta_min=1e-6
        )
        
        self.criterion = nn.CrossEntropyLoss()
        
        # Print model info
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"   Total parameters: {total_params:,}")
        print(f"   Trainable parameters: {trainable_params:,}")
        print(f"   Device: {self.device}")
    
    def train_epoch(self, epoch):
        """Train for one epoch with quality monitoring"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, batch in enumerate(self.train_loader):
            # Move batch to device
            clip_emb = batch['clip_embedding'].to(self.device)
            face_emb = batch['face_embedding'].to(self.device)
            body_emb = batch['body_embedding'].to(self.device)
            labels = batch['category_label'].to(self.device)
            
            # Update quality tracking
            self.quality_tracker.update(batch)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            # Use gated fusion - pass embeddings separately for cross-attention fusion
            # No concatenation! The model uses advanced fusion mechanisms
            outputs = self.model(clip_emb, face_emb, body_emb)
            
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Progress reporting
            if batch_idx % 100 == 0:
                print(f'   Batch {batch_idx:4d}/{len(self.train_loader):4d} | '
                      f'Loss: {loss.item():.4f} | '
                      f'Acc: {100.*correct/total:.2f}%')
        
        # Epoch statistics
        avg_loss = total_loss / len(self.train_loader)
        accuracy = 100. * correct / total
        
        # Get embedding quality stats
        quality_stats = self.quality_tracker.get_stats()
        
        return avg_loss, accuracy, quality_stats
    
    def validate_epoch(self):
        """Validate model performance"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                # Move batch to device
                clip_emb = batch['clip_embedding'].to(self.device)
                face_emb = batch['face_embedding'].to(self.device)
                body_emb = batch['body_embedding'].to(self.device)
                labels = batch['category_label'].to(self.device)
                
                # Forward pass with gated fusion - no concatenation!
                # Use advanced cross-attention fusion mechanisms
                outputs = self.model(clip_emb, face_emb, body_emb)
                
                loss = self.criterion(outputs, labels)
                
                # Statistics
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy
    
    def train(self, num_epochs=50):
        """Full training loop with early stopping"""
        print(f"\n🚀 Starting training for {num_epochs} epochs...")
        print(f"   Early stopping: patience={self.early_stopping_patience}, min_delta={self.early_stopping_min_delta}")
        print("=" * 80)
        
        best_val_acc = 0
        start_time = time.time()
        
        # Initialize early stopping
        early_stopping = EarlyStopping(
            patience=self.early_stopping_patience,
            min_delta=self.early_stopping_min_delta,
            restore_best_weights=True
        )
        
        for epoch in range(num_epochs):
            epoch_start = time.time()
            
            # Training
            train_loss, train_acc, quality_stats = self.train_epoch(epoch)
            self.quality_tracker.reset_stats()  # Reset for next epoch
            
            # Validation
            val_loss, val_acc = self.validate_epoch()
            
            # Learning rate scheduling
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update statistics
            self.training_stats['train_losses'].append(train_loss)
            self.training_stats['val_losses'].append(val_loss)
            self.training_stats['train_accuracies'].append(train_acc)
            self.training_stats['val_accuracies'].append(val_acc)
            self.training_stats['learning_rates'].append(current_lr)
            if quality_stats:
                self.training_stats['embedding_quality'].append(quality_stats)
            
            # Progress reporting
            epoch_time = time.time() - epoch_start
            print(f"\nEpoch {epoch+1:3d}/{num_epochs} ({epoch_time:.1f}s)")
            print(f"   Train: Loss {train_loss:.4f} | Acc {train_acc:.2f}%")
            print(f"   Val:   Loss {val_loss:.4f} | Acc {val_acc:.2f}%")
            print(f"   LR: {current_lr:.2e}")
            
            if quality_stats:
                print(f"   Quality: Face {quality_stats['face_norm_mean']:.3f}±{quality_stats['face_norm_std']:.3f} | "
                      f"Body {quality_stats['body_norm_mean']:.3f}±{quality_stats['body_norm_std']:.3f} | "
                      f"Zero rates: {quality_stats['zero_face_rate']*100:.1f}%/{quality_stats['zero_body_rate']*100:.1f}%")
            
            # Check early stopping
            if early_stopping(val_loss, self.model):
                print(f"   🛑 Early stopping triggered after {epoch+1} epochs")
                print(f"   📈 Validation loss hasn't improved for {self.early_stopping_patience} epochs")
                print(f"   🔄 Restored best model weights")
                break
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_acc,
                    'train_acc': train_acc,
                    'val_loss': val_loss,
                    'train_loss': train_loss
                }, self.output_dir / 'best_model.pth')
                print(f"   🎯 New best validation accuracy: {val_acc:.2f}%")
            
            # Save checkpoint every 10 epochs
            if (epoch + 1) % 10 == 0:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'training_stats': self.training_stats
                }, self.output_dir / f'checkpoint_epoch_{epoch+1}.pth')
        
        total_time = time.time() - start_time
        print(f"\n✅ Training completed in {total_time/3600:.2f} hours")
        print(f"   Best validation accuracy: {best_val_acc:.2f}%")
        
        # Save final results
        self.save_results(best_val_acc, total_time)
        self.plot_training_curves()
        
        return best_val_acc
    
    def save_results(self, best_val_acc, training_time):
        """Save training results and statistics"""
        
        def convert_to_serializable(obj):
            """Convert numpy types to native Python types for JSON serialization"""
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, (np.int32, np.int64)):
                return int(obj)
            elif isinstance(obj, dict):
                return {key: convert_to_serializable(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            else:
                return obj
        
        results = {
            'model_name': self.model_name,
            'fusion_type': self.fusion_type,
            'use_validated_embeddings': self.use_validated,
            'use_quality_filtered': self.use_quality_filtered,
            'best_validation_accuracy': float(best_val_acc),
            'training_time_hours': training_time / 3600,
            'batch_size': self.batch_size,
            'learning_rate': self.learning_rate,
            'num_classes': self.num_classes,
            'categories': self.categories,
            'training_stats': convert_to_serializable(self.training_stats),
            'final_embedding_quality': convert_to_serializable(self.training_stats['embedding_quality'][-1]) if self.training_stats['embedding_quality'] else None,
            'early_stopping_triggered': True,  # Since we're using early stopping
            'epochs_completed': len(self.training_stats['train_losses'])
        }
        
        with open(self.output_dir / 'training_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"📊 Results saved to: {self.output_dir / 'training_results.json'}")
    
    def plot_training_curves(self):
        """Plot training curves and embedding quality"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        epochs = range(1, len(self.training_stats['train_losses']) + 1)
        
        # Loss curves
        axes[0, 0].plot(epochs, self.training_stats['train_losses'], label='Train', alpha=0.8)
        axes[0, 0].plot(epochs, self.training_stats['val_losses'], label='Validation', alpha=0.8)
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Accuracy curves
        axes[0, 1].plot(epochs, self.training_stats['train_accuracies'], label='Train', alpha=0.8)
        axes[0, 1].plot(epochs, self.training_stats['val_accuracies'], label='Validation', alpha=0.8)
        axes[0, 1].set_title('Training and Validation Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy (%)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Learning rate
        axes[1, 0].plot(epochs, self.training_stats['learning_rates'], alpha=0.8)
        axes[1, 0].set_title('Learning Rate Schedule')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Learning Rate')
        axes[1, 0].set_yscale('log')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Embedding quality
        if self.training_stats['embedding_quality']:
            face_norms = [stats['face_norm_mean'] for stats in self.training_stats['embedding_quality']]
            body_norms = [stats['body_norm_mean'] for stats in self.training_stats['embedding_quality']]
            zero_face_rates = [stats['zero_face_rate']*100 for stats in self.training_stats['embedding_quality']]
            
            ax = axes[1, 1]
            ax2 = ax.twinx()
            
            ax.plot(epochs[:len(face_norms)], face_norms, label='Face Norm', color='blue', alpha=0.8)
            ax.plot(epochs[:len(body_norms)], body_norms, label='Body Norm', color='green', alpha=0.8)
            ax2.plot(epochs[:len(zero_face_rates)], zero_face_rates, label='Zero Face %', color='red', alpha=0.8, linestyle='--')
            
            ax.set_title('Embedding Quality During Training')
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Embedding Norm')
            ax2.set_ylabel('Zero Face Rate (%)')
            ax.legend(loc='upper left')
            ax2.legend(loc='upper right')
            ax.grid(True, alpha=0.3)
        else:
            axes[1, 1].text(0.5, 0.5, 'No embedding quality data', 
                           transform=axes[1, 1].transAxes, ha='center', va='center')
            axes[1, 1].set_title('Embedding Quality')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'training_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"📈 Training curves saved to: {self.output_dir / 'training_curves.png'}")

def main():
    """Main training function with early stopping"""
    print("🚀 Enhanced Training with Validated Embeddings")
    print("=" * 80)
    
    # Configuration
    config = {
        'model_name': 'enhanced_fbp_transformer',
        'fusion_type': 'gated',  # Options: 'gated', 'attention', 'adaptive', 'transformer'
        'use_validated_embeddings': True,
        'use_quality_filtered': True,
        'batch_size': 32,
        'learning_rate': 1e-4,
        'num_epochs': 50,
        'early_stopping_patience': 7,  # Stop if val loss doesn't improve for 7 epochs
        'early_stopping_min_delta': 0.001  # Minimum improvement to reset patience
    }
    
    print("📋 Configuration:")
    for key, value in config.items():
        print(f"   {key}: {value}")
    
    # Initialize trainer with early stopping
    trainer = ValidatedTrainer(
        model_name=config['model_name'],
        fusion_type=config['fusion_type'],
        use_validated_embeddings=config['use_validated_embeddings'],
        use_quality_filtered=config['use_quality_filtered'],
        batch_size=config['batch_size'],
        learning_rate=config['learning_rate'],
        early_stopping_patience=config['early_stopping_patience'],
        early_stopping_min_delta=config['early_stopping_min_delta']
    )
    
    # Setup and train
    trainer.setup_data()
    trainer.setup_model()
    best_acc = trainer.train(config['num_epochs'])
    
    print(f"\n🎯 Training Complete!")
    print(f"   Best validation accuracy: {best_acc:.2f}%")
    print(f"   Results saved to: {trainer.output_dir}")
    
    return trainer

if __name__ == "__main__":
    trainer = main()
