#!/usr/bin/env python3
"""
Training script for improved outfit transformer with product type classification
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import sys
import json
from datetime import datetime
from tqdm import tqdm
import argparse

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.improved_outfit_transformer import create_improved_model
from utils.dataset import create_deepfashion_dataloader


class ImprovedTrainer:
    def __init__(self, model_type="improved", device="cpu"):
        self.model_type = model_type
        self.device = device
        
        # Create model for product type classification (17 classes)
        self.model = create_improved_model(
            model_type=model_type,
            clip_dim=512,
            face_dim=128,
            body_dim=8,
            hidden_dim=512,
            num_layers=4,
            num_heads=8,
            dropout=0.1,
            max_items=8,
            num_classes=17  # DeepFashion has 17 product types
        ).to(device)
        
        # Loss functions
        self.criterion = nn.CrossEntropyLoss()
        self.auxiliary_criterion = nn.CrossEntropyLoss()
        
        # Optimizer with different learning rates
        self.optimizer = optim.AdamW([
            {'params': self.model.clip_projection.parameters(), 'lr': 1e-4},
            {'params': self.model.face_projection.parameters(), 'lr': 2e-4},
            {'params': self.model.body_projection.parameters(), 'lr': 2e-4},
            {'params': self.model.face_gate.parameters(), 'lr': 1e-3},
            {'params': self.model.body_gate.parameters(), 'lr': 1e-3},
            {'params': self.model.cross_attention.parameters(), 'lr': 1e-4},
            {'params': self.model.transformer.parameters(), 'lr': 1e-4},
            {'params': self.model.classification_head.parameters(), 'lr': 1e-3},
            {'params': self.model.face_auxiliary.parameters(), 'lr': 1e-3},
            {'params': self.model.body_auxiliary.parameters(), 'lr': 1e-3}
        ], weight_decay=1e-4)
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=3
        )
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        
    def train_epoch(self, train_loader):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch in tqdm(train_loader, desc="Training"):
            # Move data to device
            clip_features = batch["clip_features"].to(self.device)
            face_embeddings = batch["face_embeddings"].to(self.device)
            body_embeddings = batch["body_embeddings"].to(self.device)
            labels = batch["label"].to(self.device)
            
            # Skip invalid labels (-1)
            valid_mask = labels >= 0
            if not valid_mask.any():
                continue
                
            clip_features = clip_features[valid_mask]
            face_embeddings = face_embeddings[valid_mask]
            body_embeddings = body_embeddings[valid_mask]
            labels = labels[valid_mask]
            
            if len(labels) == 0:
                continue
            
            # Forward pass
            logits, outfit_embedding, auxiliary_outputs = self.model(
                clip_features, face_embeddings, body_embeddings
            )
            
            # Calculate losses
            main_loss = self.criterion(logits, labels)
            face_aux_loss = self.auxiliary_criterion(auxiliary_outputs["face_auxiliary"], labels)
            body_aux_loss = self.auxiliary_criterion(auxiliary_outputs["body_auxiliary"], labels)
            
            # Gate regularization to encourage usage
            gate_loss = torch.mean(1 - auxiliary_outputs["face_gate"]) + torch.mean(1 - auxiliary_outputs["body_gate"])
            
            # Total loss with auxiliary components
            total_loss_batch = main_loss + 0.1 * face_aux_loss + 0.1 * body_aux_loss + 0.01 * gate_loss
            
            # Backward pass
            self.optimizer.zero_grad()
            total_loss_batch.backward()
            self.optimizer.step()
            
            # Statistics
            total_loss += total_loss_batch.item()
            _, predicted = torch.max(logits, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        accuracy = correct / total if total > 0 else 0
        avg_loss = total_loss / len(train_loader) if len(train_loader) > 0 else 0
        
        return avg_loss, accuracy
    
    def validate_epoch(self, val_loader):
        """Validate for one epoch"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                # Move data to device
                clip_features = batch["clip_features"].to(self.device)
                face_embeddings = batch["face_embeddings"].to(self.device)
                body_embeddings = batch["body_embeddings"].to(self.device)
                labels = batch["label"].to(self.device)
                
                # Skip invalid labels (-1)
                valid_mask = labels >= 0
                if not valid_mask.any():
                    continue
                    
                clip_features = clip_features[valid_mask]
                face_embeddings = face_embeddings[valid_mask]
                body_embeddings = body_embeddings[valid_mask]
                labels = labels[valid_mask]
                
                if len(labels) == 0:
                    continue
                
                # Forward pass
                logits, outfit_embedding, auxiliary_outputs = self.model(
                    clip_features, face_embeddings, body_embeddings
                )
                
                # Calculate loss
                loss = self.criterion(logits, labels)
                
                # Statistics
                total_loss += loss.item()
                _, predicted = torch.max(logits, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = correct / total if total > 0 else 0
        avg_loss = total_loss / len(val_loader) if len(val_loader) > 0 else 0
        
        return avg_loss, accuracy
    
    def train(self, train_loader, val_loader, num_epochs=10, save_dir="results"):
        """Train the model"""
        print(f"Training {self.model_type} model for product type classification (17 classes)")
        print(f"Training for {num_epochs} epochs...")
        
        best_val_loss = float('inf')
        os.makedirs(save_dir, exist_ok=True)
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print("-" * 50)
            
            # Train
            train_loss, train_acc = self.train_epoch(train_loader)
            
            # Validate
            val_loss, val_acc = self.validate_epoch(val_loader)
            
            # Update learning rate
            self.scheduler.step(val_loss)
            
            # Save history
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)
            
            # Print progress
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'train_acc': train_acc,
                    'val_acc': val_acc
                }, os.path.join(save_dir, 'best_model.pt'))
                print(f"✅ New best model saved! Val Loss: {val_loss:.4f}")
            
            # Save checkpoint
            torch.save({
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'train_losses': self.train_losses,
                'val_losses': self.val_losses,
                'train_accuracies': self.train_accuracies,
                'val_accuracies': self.val_accuracies
            }, os.path.join(save_dir, 'checkpoint.pt'))
        
        # Save training history
        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accuracies': self.train_accuracies,
            'val_accuracies': self.val_accuracies
        }
        
        with open(os.path.join(save_dir, 'training_history.json'), 'w') as f:
            json.dump(history, f, indent=2)
        
        print(f"\nTraining completed! Best val loss: {best_val_loss:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Train improved outfit transformer for product type classification")
    parser.add_argument("--data_dir", type=str, default="data/deep_fashion_data")
    parser.add_argument("--model_type", type=str, default="improved", choices=["improved", "adaptive"])
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--num_epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    
    args = parser.parse_args()
    
    # Create data loaders
    train_loader = create_deepfashion_dataloader(
        args.data_dir, split="train", batch_size=args.batch_size, shuffle=True
    )
    val_loader = create_deepfashion_dataloader(
        args.data_dir, split="val", batch_size=args.batch_size, shuffle=False
    )
    
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    
    # Create trainer
    trainer = ImprovedTrainer(model_type=args.model_type, device=args.device)
    
    # Create save directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = f"results/improved_{args.model_type}_product_type_{timestamp}"
    
    # Train
    trainer.train(train_loader, val_loader, num_epochs=args.num_epochs, save_dir=save_dir)
    
    print(f"Model saved to: {save_dir}")


if __name__ == "__main__":
    main() 