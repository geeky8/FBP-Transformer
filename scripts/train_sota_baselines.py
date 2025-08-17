import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import json
from datetime import datetime
import random

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from models.sota_baselines import create_sota_model
from scripts.train_compatibility_fixed import CompatibilityDataset, create_compatibility_dataloader

class SOTABaselineTrainer:
    def __init__(self, 
                 model_type: str = "type_aware",
                 data_dir: str = ".",
                 batch_size: int = 32,
                 learning_rate: float = 1e-4,
                 num_epochs: int = 50,
                 device: str = "cuda"):
        """
        Initialize trainer for SOTA baseline models
        """
        self.model_type = model_type
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.device = device
        
        # Create SOTA model
        self.model = create_sota_model(
            model_type=model_type,
            clip_dim=512,
            hidden_dim=512,
            num_classes=2
        ).to(device)
        
        # Create dataloaders
        self.train_loader = create_compatibility_dataloader(
            data_dir=data_dir,
            split="train",
            batch_size=batch_size,
            shuffle=True
        )
        
        self.val_loader = create_compatibility_dataloader(
            data_dir=data_dir,
            split="val",
            batch_size=batch_size,
            shuffle=False
        )
        
        # Loss function and optimizer
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5
        )
        
        self.results_dir = f"results/sota_{model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        os.makedirs(self.results_dir, exist_ok=True)
        
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        
        print(f"Initialized SOTA trainer for {model_type} model")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        num_batches = 0
        
        progress_bar = tqdm(self.train_loader, desc="Training")
        
        for batch in progress_bar:
            # Move data to device
            clip_features = batch["clip_features"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["label"].long().to(self.device)
            
            # Forward pass
            logits, _ = self.model(clip_features, attention_mask)
            
            loss = self.criterion(logits, labels)
            
            # Calculate accuracy
            pred = torch.argmax(logits, dim=1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            accuracy = correct / total
            progress_bar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc": f"{accuracy:.4f}"
            })
        
        return total_loss / num_batches, correct / total
    
    def validate(self):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                # Move data to device
                clip_features = batch["clip_features"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["label"].long().to(self.device)
                
                # Forward pass
                logits, _ = self.model(clip_features, attention_mask)
                
                loss = self.criterion(logits, labels)
                total_loss += loss.item()
                
                # Calculate accuracy
                pred = torch.argmax(logits, dim=1)
                correct += (pred == labels).sum().item()
                total += labels.size(0)
        
        accuracy = correct / total
        return total_loss / len(self.val_loader), accuracy
    
    def save_checkpoint(self, epoch, val_loss, val_accuracy):
        """Save model checkpoint"""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "train_accuracies": self.train_accuracies,
            "val_accuracies": self.val_accuracies
        }
        
        checkpoint_path = os.path.join(self.results_dir, f"checkpoint_epoch_{epoch}.pt")
        torch.save(checkpoint, checkpoint_path)
        print(f"Checkpoint saved at epoch {epoch} with Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.4f}")
        
        # Save best model
        if val_loss == min(self.val_losses):
            best_path = os.path.join(self.results_dir, "best_model.pt")
            torch.save(checkpoint, best_path)
            print(f"New best model saved with Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.4f}")
    
    def train(self):
        """Main training loop"""
        print(f"Starting SOTA training for {self.num_epochs} epochs...")
        
        best_val_loss = float('inf')
        
        for epoch in range(self.num_epochs):
            print(f"\nEpoch {epoch+1}/{self.num_epochs}")
            
            # Train
            train_loss, train_accuracy = self.train_epoch()
            self.train_losses.append(train_loss)
            self.train_accuracies.append(train_accuracy)
            
            # Validate
            val_loss, val_accuracy = self.validate()
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_accuracy)
            
            # Learning rate scheduling
            self.scheduler.step(val_loss)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.4f}")
            
            # Save checkpoint
            self.save_checkpoint(epoch, val_loss, val_accuracy)
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
        
        print("Training completed!")

def main():
    """Main training function"""
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", type=str, default="type_aware", 
                       choices=["type_aware", "sce_net", "csa_net"])
    parser.add_argument("--data_dir", type=str, default=".")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--num_epochs", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda")
    
    args = parser.parse_args()
    
    # Set random seed
    random.seed(42)
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Create trainer
    trainer = SOTABaselineTrainer(
        model_type=args.model_type,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_epochs=args.num_epochs,
        device=args.device
    )
    
    # Train
    trainer.train()

if __name__ == "__main__":
    main() 