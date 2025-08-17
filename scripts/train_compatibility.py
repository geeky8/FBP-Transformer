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

from models.outfit_transformer import create_model

class CompatibilityDataset(torch.utils.data.Dataset):
    """
    Dataset for compatibility prediction
    Creates positive (compatible) and negative (incompatible) outfit pairs
    """
    def __init__(self, data_dir: str, split: str = "train", max_items: int = 8):
        self.data_dir = data_dir
        self.split = split
        self.max_items = max_items
        
        # Load all items
        self.all_items = self._load_all_items()
        
        # Create outfit pairs
        self.outfit_pairs = self._create_outfit_pairs()
        
        print(f"Created {len(self.outfit_pairs)} outfit pairs for {split}")
    
    def _load_all_items(self):
        """Load all available items"""
        import pandas as pd
        
        all_items = []
        csv_path = os.path.join(self.data_dir, "labels_front.csv")
        df = pd.read_csv(csv_path)
        
        clip_dir = os.path.join(self.data_dir, "processed/clip_features")
        face_dir = os.path.join(self.data_dir, "processed/face_embeddings")
        body_dir = os.path.join(self.data_dir, "processed/body_embeddings")
        
        for idx, row in df.iterrows():
            image_file = row['path']
            
            # Load CLIP features
            clip_path = os.path.join(clip_dir, image_file.replace('.jpg', '.pt'))
            if os.path.exists(clip_path):
                clip_feat = torch.load(clip_path).squeeze(0)
            else:
                continue
                
            # Load face embeddings
            face_path = os.path.join(face_dir, image_file.replace('.jpg', '.npy'))
            if os.path.exists(face_path):
                face_feat = torch.from_numpy(np.load(face_path)).float()
            else:
                face_feat = torch.zeros(128)
                
            # Load body embeddings
            body_path = os.path.join(body_dir, image_file.replace('.jpg', '.npy'))
            if os.path.exists(body_path):
                body_feat = torch.from_numpy(np.load(body_path)).float()
            else:
                body_feat = torch.zeros(8)
            
            all_items.append({
                'image_id': row['image_id'],
                'product_type': row['product_type'],
                'clip_features': clip_feat,
                'face_embeddings': face_feat,
                'body_embeddings': body_feat
            })
        
        return all_items
    
    def _create_outfit_pairs(self):
        """Create positive and negative outfit pairs"""
        outfit_pairs = []
        
        # Create positive pairs (compatible outfits)
        for _ in range(1000):  # 1000 positive pairs
            # Sample 3-5 items of similar types for positive pairs
            num_items = random.randint(3, 5)
            
            # Sample items of similar product types
            base_type = random.choice(self.all_items)['product_type']
            similar_items = [item for item in self.all_items 
                           if item['product_type'] == base_type]
            
            if len(similar_items) >= num_items:
                outfit_items = random.sample(similar_items, num_items)
                
                # Create outfit features
                clip_features = torch.stack([item['clip_features'] for item in outfit_items])
                face_features = torch.stack([item['face_embeddings'] for item in outfit_items])
                body_features = torch.stack([item['body_embeddings'] for item in outfit_items])
                
                # Pad to max_items
                while clip_features.size(0) < self.max_items:
                    clip_features = torch.cat([clip_features, torch.zeros(1, 512)], dim=0)
                    face_features = torch.cat([face_features, torch.zeros(1, 128)], dim=0)
                    body_features = torch.cat([body_features, torch.zeros(1, 8)], dim=0)
                
                attention_mask = torch.zeros(self.max_items, dtype=torch.bool)
                attention_mask[:len(outfit_items)] = True
                
                outfit_pairs.append({
                    'clip_features': clip_features,
                    'face_embeddings': face_features,
                    'body_embeddings': body_features,
                    'attention_mask': attention_mask,
                    'label': 1,  # Compatible
                    'outfit_id': f"pos_{_}"
                })
        
        # Create negative pairs (incompatible outfits)
        for _ in range(1000):  # 1000 negative pairs
            # Sample 3-5 items of different types for negative pairs
            num_items = random.randint(3, 5)
            
            # Sample items of different product types
            different_types = list(set([item['product_type'] for item in self.all_items]))
            selected_types = random.sample(different_types, min(num_items, len(different_types)))
            
            outfit_items = []
            for type_name in selected_types:
                type_items = [item for item in self.all_items if item['product_type'] == type_name]
                if type_items:
                    outfit_items.append(random.choice(type_items))
            
            if len(outfit_items) >= 3:  # At least 3 items
                # Create outfit features
                clip_features = torch.stack([item['clip_features'] for item in outfit_items])
                face_features = torch.stack([item['face_embeddings'] for item in outfit_items])
                body_features = torch.stack([item['body_embeddings'] for item in outfit_items])
                
                # Pad to max_items
                while clip_features.size(0) < self.max_items:
                    clip_features = torch.cat([clip_features, torch.zeros(1, 512)], dim=0)
                    face_features = torch.cat([face_features, torch.zeros(1, 128)], dim=0)
                    body_features = torch.cat([body_features, torch.zeros(1, 8)], dim=0)
                
                attention_mask = torch.zeros(self.max_items, dtype=torch.bool)
                attention_mask[:len(outfit_items)] = True
                
                outfit_pairs.append({
                    'clip_features': clip_features,
                    'face_embeddings': face_features,
                    'body_embeddings': body_features,
                    'attention_mask': attention_mask,
                    'label': 0,  # Incompatible
                    'outfit_id': f"neg_{_}"
                })
        
        return outfit_pairs
    
    def __len__(self):
        return len(self.outfit_pairs)
    
    def __getitem__(self, idx):
        return self.outfit_pairs[idx]

def create_compatibility_dataloader(data_dir: str, split: str = "train", batch_size: int = 32, shuffle: bool = True):
    """Create dataloader for compatibility prediction"""
    dataset = CompatibilityDataset(data_dir=data_dir, split=split)
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=4
    )

class CompatibilityTrainer:
    def __init__(self, 
                 model_type: str = "original",
                 data_dir: str = ".",
                 batch_size: int = 32,
                 learning_rate: float = 1e-4,
                 num_epochs: int = 50,
                 device: str = "cuda"):
        """
        Initialize trainer for compatibility prediction
        """
        self.model_type = model_type
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.device = device
        
        # Create model for binary compatibility prediction
        self.model = create_model(
            model_type=model_type,
            clip_dim=512,
            face_dim=128,
            body_dim=8,
            hidden_dim=512,
            num_layers=4,
            num_heads=8,
            dropout=0.1,
            max_items=8,
            num_classes=2  # Binary: compatible/incompatible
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
        
        self.results_dir = f"results/compatibility_{model_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        os.makedirs(self.results_dir, exist_ok=True)
        
        self.train_losses = []
        self.val_losses = []
        
        print(f"Initialized compatibility trainer for {model_type} model")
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
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["label"].long().to(self.device)
            
            if self.model_type == "enhanced":
                face_embeddings = batch["face_embeddings"].to(self.device)
                body_embeddings = batch["body_embeddings"].to(self.device)
                logits, _ = self.model(clip_features, face_embeddings, body_embeddings, attention_mask)
            else:
                logits, _ = self.model(clip_features, attention_mask)
            
            loss = self.criterion(logits, labels)
            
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
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                # Move data to device
                clip_features = batch["clip_features"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["label"].long().to(self.device)
                
                if self.model_type == "enhanced":
                    face_embeddings = batch["face_embeddings"].to(self.device)
                    body_embeddings = batch["body_embeddings"].to(self.device)
                    logits, _ = self.model(clip_features, face_embeddings, body_embeddings, attention_mask)
                else:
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
            "val_losses": self.val_losses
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
        print(f"Starting compatibility training for {self.num_epochs} epochs...")
        
        best_val_loss = float('inf')
        
        for epoch in range(self.num_epochs):
            print(f"\nEpoch {epoch+1}/{self.num_epochs}")
            
            # Train
            train_loss = self.train_epoch()
            self.train_losses.append(train_loss)
            
            # Validate
            val_loss, val_accuracy = self.validate()
            self.val_losses.append(val_loss)
            
            # Learning rate scheduling
            self.scheduler.step(val_loss)
            
            print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, Val Acc: {val_accuracy:.4f}")
            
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
    parser.add_argument("--model_type", type=str, default="original", choices=["original", "enhanced"])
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
    trainer = CompatibilityTrainer(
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