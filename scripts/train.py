import os
import sys

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import json
from datetime import datetime

from models.outfit_transformer import create_model
from utils.dataset import create_deepfashion_dataloader, DeepFashionDataset

# Set default dropout to 0.3
DEFAULT_DROPOUT = 0.3
DEFAULT_WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 7

class Trainer:
    def __init__(self, 
                 model_type: str = "fbp",
                 data_dir: str = ".",
                 batch_size: int = 32,
                 learning_rate: float = 1e-4,
                 num_epochs: int = 50,
                 device: str = "cuda"):
        """
        Initialize trainer
        Args:
            model_type: "original" or "fbp"
            data_dir: Directory containing data
            batch_size: Training batch size
            learning_rate: Learning rate
            num_epochs: Number of training epochs
            device: Device to train on
        """
        self.model_type = model_type
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.device = device
        # Determine number of classes for DeepFashion
        if 'deep_fashion_data' in data_dir:
            if DeepFashionDataset.product_type_to_idx is None:
                # Build mapping if not already built
                _ = DeepFashionDataset(data_dir=data_dir, split="train")
            num_classes = len(DeepFashionDataset.product_type_to_idx)
        else:
            num_classes = 2  # Default for Polyvore or other datasets
        # Create model
        self.model = create_model(
            model_type=model_type,
            clip_dim=512,
            face_dim=512,  # Updated to 512D
            body_dim=512,  # Updated to 512D
            hidden_dim=512,
            num_layers=4,
            num_heads=8,
            dropout=DEFAULT_DROPOUT,
            max_items=8,
            num_classes=num_classes
        ).to(device)
        # Create dataloaders
        self.train_loader = create_deepfashion_dataloader(
            data_dir=data_dir,
            split="train",
            batch_size=batch_size,
            shuffle=True
        )
        self.val_loader = create_deepfashion_dataloader(
            data_dir=data_dir,
            split="val",
            batch_size=batch_size,
            shuffle=False
        )
        # Loss function and optimizer
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate, weight_decay=DEFAULT_WEIGHT_DECAY)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=3
        )
        # Use absolute path to project results directory
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.results_dir = os.path.join(project_root, "results", f"{model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        os.makedirs(self.results_dir, exist_ok=True)
        self.train_losses = []
        self.val_losses = []
        print(f"Initialized trainer for {model_type} model")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        progress_bar = tqdm(self.train_loader, desc="Training")
        
        for batch in progress_bar:
            # Move data to device
            clip_features = batch["clip_features"].to(self.device)
            attention_mask = batch.get("attention_mask", None)
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)
            if self.model_type == "fbp":
                face_embeddings = batch["face_embeddings"].to(self.device)
                body_embeddings = batch["body_embeddings"].to(self.device)
                logits, _ = self.model(clip_features, face_embeddings, body_embeddings, attention_mask)
                target = batch["label"].long().to(self.device)
                loss = self.criterion(logits, target)
            else:
                text_features = batch["text_features"].to(self.device)
                logits, _ = self.model(clip_features, text_features, attention_mask)
                target = batch["label"].long().to(self.device)
                loss = self.criterion(logits, target)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})
        
        return total_loss / num_batches
    
    def validate(self):
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                # Move data to device
                clip_features = batch["clip_features"].to(self.device)
                attention_mask = batch.get("attention_mask", None)
                if attention_mask is not None:
                    attention_mask = attention_mask.to(self.device)
                if self.model_type == "fbp":
                    face_embeddings = batch["face_embeddings"].to(self.device)
                    body_embeddings = batch["body_embeddings"].to(self.device)
                    logits, _ = self.model(clip_features, face_embeddings, body_embeddings, attention_mask)
                    target = batch["label"].long().to(self.device)
                    loss = self.criterion(logits, target)
                else:
                    text_features = batch["text_features"].to(self.device)
                    logits, _ = self.model(clip_features, text_features, attention_mask)
                    target = batch["label"].long().to(self.device)
                    loss = self.criterion(logits, target)
                total_loss += loss.item()
        
        return total_loss / len(self.val_loader)
    
    def save_checkpoint(self, epoch, train_loss, val_loss):
        """Save model checkpoint with comprehensive tracking"""
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "model_type": self.model_type,
            "model_config": {
                "clip_dim": 512,
                "face_dim": 512,
                "body_dim": 512,
                "hidden_dim": 512,
                "num_layers": 4,
                "num_heads": 8
            }
        }
        
        checkpoint_path = os.path.join(self.results_dir, f"checkpoint_epoch_{epoch}.pt")
        torch.save(checkpoint, checkpoint_path)
        print(f"Checkpoint saved at epoch {epoch} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        # Save best model based on validation loss
        if val_loss == min(self.val_losses):
            best_val_path = os.path.join(self.results_dir, "best_model_val.pt")
            torch.save(checkpoint, best_val_path)
            print(f"🎯 New best model (val loss) saved with Val Loss: {val_loss:.4f}")
        
        # Save best model based on training loss
        if train_loss == min(self.train_losses):
            best_train_path = os.path.join(self.results_dir, "best_model_train.pt")
            torch.save(checkpoint, best_train_path)
            print(f"🏆 New best model (train loss) saved with Train Loss: {train_loss:.4f}")
    
    def train(self):
        """Main training loop"""
        print(f"Starting training for {self.num_epochs} epochs...")
        
        best_val_loss = float('inf')
        epochs_no_improve = 0
        
        for epoch in range(self.num_epochs):
            print(f"\nEpoch {epoch+1}/{self.num_epochs}")
            
            # Train
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)
            
            # Validate
            val_loss = self.validate()
            self.val_losses.append(val_loss)
            
            # Update learning rate
            self.scheduler.step(val_loss)
            
            # Print results
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}")
            
            # Save checkpoint
            self.save_checkpoint(epoch, train_loss, val_loss)
            
            # Update best val loss
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
                    print(f"Early stopping triggered at epoch {epoch+1}. Best val loss: {best_val_loss}")
                    break
        
        # Save training history
        history = {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "best_val_loss": best_val_loss,
            "best_train_loss": min(self.train_losses),
            "model_type": self.model_type,
            "model_config": {
                "clip_dim": 512,
                "face_dim": 512,
                "body_dim": 512,
                "hidden_dim": 512,
                "num_layers": 4,
                "num_heads": 8
            },
            "training_config": {
                "batch_size": self.batch_size,
                "learning_rate": self.learning_rate,
                "num_epochs": self.num_epochs,
                "device": self.device
            }
        }
        
        with open(os.path.join(self.results_dir, "training_history.json"), "w") as f:
            json.dump(history, f, indent=2)
        
        print(f"\n🎉 Training completed!")
        print(f"📊 Best validation loss: {best_val_loss:.4f}")
        print(f"📈 Best training loss: {min(self.train_losses):.4f}")
        print(f"💾 Results saved to: {self.results_dir}")
        print(f"🎯 Best model (val): {os.path.join(self.results_dir, 'best_model_val.pt')}")
        print(f"🏆 Best model (train): {os.path.join(self.results_dir, 'best_model_train.pt')}")

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", type=str, default="fbp", 
                       choices=["original", "fbp"])
    parser.add_argument("--data_dir", type=str, default=".")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--num_epochs", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    trainer = Trainer(
        model_type=args.model_type,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_epochs=args.num_epochs,
        device=args.device
    )
    trainer.train()

if __name__ == "__main__":
    main() 