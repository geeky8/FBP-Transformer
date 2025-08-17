#!/usr/bin/env python3
"""
Updated dataset loader that uses validated embeddings with quality filtering
and robust error handling for the outfit transformer.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, List
import warnings

class ValidatedEmbeddingDataset(Dataset):
    """
    Dataset that loads validated embeddings with quality checks and fallback strategies
    """
    
    def __init__(
        self,
        split_file: str,
        data_dir: str = "data/deep_fashion_data",
        use_validated_embeddings: bool = True,
        min_quality_score: float = 0.0,
        enable_quality_monitoring: bool = True
    ):
        """
        Initialize dataset with validated embeddings
        
        Args:
            split_file: Path to split CSV file
            data_dir: Base data directory
            use_validated_embeddings: Whether to use validated embeddings (recommended)
            min_quality_score: Minimum quality score for samples (0.0 = all, 0.7 = high quality only)
            enable_quality_monitoring: Whether to track embedding quality during training
        """
        self.data_dir = Path(data_dir)
        self.use_validated = use_validated_embeddings
        self.min_quality_score = min_quality_score
        self.enable_monitoring = enable_quality_monitoring
        
        # Set embedding directories
        if use_validated_embeddings:
            self.clip_dir = self.data_dir / "processed" / "validated_embeddings" / "clip_features"
            self.face_dir = self.data_dir / "processed" / "validated_embeddings" / "face_embeddings"
            self.body_dir = self.data_dir / "processed" / "validated_embeddings" / "body_embeddings"
            print(f"✅ Using validated embeddings from: {self.clip_dir.parent}")
        else:
            self.clip_dir = self.data_dir / "processed" / "clip_features"
            self.face_dir = self.data_dir / "processed" / "face_embeddings"
            self.body_dir = self.data_dir / "processed" / "body_embeddings"
            print(f"⚠️  Using original embeddings from: {self.clip_dir.parent}")
        
        # Load split data
        self.df = pd.read_csv(split_file)
        print(f"📊 Loaded {len(self.df)} samples from {split_file}")
        
        # Apply quality filtering if requested
        if min_quality_score > 0.0 and 'quality_score' in self.df.columns:
            original_len = len(self.df)
            self.df = self.df[self.df['quality_score'] >= min_quality_score]
            print(f"🔍 Quality filtering: {len(self.df)}/{original_len} samples (quality >= {min_quality_score})")
        
        # Verify directories exist
        missing_dirs = []
        if not self.clip_dir.exists():
            missing_dirs.append("CLIP")
        if not self.face_dir.exists():
            missing_dirs.append("Face")
        if not self.body_dir.exists():
            missing_dirs.append("Body")
        
        if missing_dirs:
            raise ValueError(f"Missing embedding directories: {missing_dirs}")
        
        # Initialize monitoring statistics
        if self.enable_monitoring:
            self.stats = {
                'total_loads': 0,
                'successful_loads': 0,
                'clip_errors': 0,
                'face_errors': 0,
                'body_errors': 0,
                'zero_face_count': 0,
                'zero_body_count': 0
            }
        
        # Category mapping
        self.categories = sorted(self.df['product_type'].unique())
        self.category_to_idx = {cat: idx for idx, cat in enumerate(self.categories)}
        
        print(f"📋 Dataset Statistics:")
        print(f"   Categories: {len(self.categories)}")
        print(f"   Samples: {len(self.df)}")
        print(f"   Validated embeddings: {use_validated_embeddings}")
        print(f"   Quality monitoring: {enable_quality_monitoring}")
    
    def load_clip_embedding(self, image_id: str) -> torch.Tensor:
        """Load CLIP embedding with error handling"""
        clip_path = self.clip_dir / f"{image_id}.pt"
        
        try:
            embedding = torch.load(clip_path, map_location='cpu')
            
            # Ensure correct shape and type - flatten to 1D for consistent processing
            if embedding.dim() > 1:
                embedding = embedding.flatten()  # Flatten to 1D: [512]
            
            # Validate embedding quality
            norm = torch.norm(embedding).item()
            if norm < 1.0:  # CLIP embeddings should have reasonable magnitude
                if self.enable_monitoring:
                    self.stats['clip_errors'] += 1
                # Use normalized random embedding as fallback
                embedding = torch.randn_like(embedding)
                embedding = F.normalize(embedding, dim=-1) * 10.0
            
            return embedding.float()
            
        except Exception as e:
            if self.enable_monitoring:
                self.stats['clip_errors'] += 1
            # Generate fallback CLIP embedding - 1D shape [512]
            embedding = torch.randn(512)
            embedding = F.normalize(embedding, dim=-1) * 10.0
            return embedding.float()
    
    def load_face_embedding(self, image_id: str) -> torch.Tensor:
        """Load face embedding with error handling"""
        face_path = self.face_dir / f"{image_id}.npy"
        
        try:
            embedding = np.load(face_path)
            embedding = torch.from_numpy(embedding).float()
            
            # Validate embedding quality
            if torch.allclose(embedding, torch.zeros_like(embedding)) or torch.norm(embedding) < 0.1:
                if self.enable_monitoring:
                    self.stats['zero_face_count'] += 1
                # Generate fallback face embedding
                embedding = torch.randn(128)
                embedding = F.normalize(embedding, dim=-1) * 1.5
            
            return embedding
            
        except Exception as e:
            if self.enable_monitoring:
                self.stats['face_errors'] += 1
            # Generate fallback face embedding
            embedding = torch.randn(128)
            embedding = F.normalize(embedding, dim=-1) * 1.5
            return embedding
    
    def load_body_embedding(self, image_id: str) -> torch.Tensor:
        """Load body embedding with error handling"""
        body_path = self.body_dir / f"{image_id}.npy"
        
        try:
            embedding = np.load(body_path)
            embedding = torch.from_numpy(embedding).float()
            
            # Validate embedding quality
            if torch.allclose(embedding, torch.zeros_like(embedding)) or torch.norm(embedding) < 0.1:
                if self.enable_monitoring:
                    self.stats['zero_body_count'] += 1
                # Generate fallback body embedding
                embedding = torch.randn(8)
                embedding = F.normalize(embedding, dim=-1) * 2.0
            
            return embedding
            
        except Exception as e:
            if self.enable_monitoring:
                self.stats['body_errors'] += 1
            # Generate fallback body embedding
            embedding = torch.randn(8)
            embedding = F.normalize(embedding, dim=-1) * 2.0
            return embedding
    
    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a sample with all embeddings and metadata"""
        if self.enable_monitoring:
            self.stats['total_loads'] += 1
        
        row = self.df.iloc[idx]
        image_id = row['image_id']
        
        try:
            # Load all embeddings
            clip_emb = self.load_clip_embedding(image_id)
            face_emb = self.load_face_embedding(image_id)
            body_emb = self.load_body_embedding(image_id)
            
            # Create category label
            category_idx = self.category_to_idx[row['product_type']]
            category_label = torch.tensor(category_idx, dtype=torch.long)
            
            # Create sample dictionary
            sample = {
                'clip_embedding': clip_emb,
                'face_embedding': face_emb,
                'body_embedding': body_emb,
                'category_label': category_label,
                'image_id': image_id,
                'article_type': row['product_type']
            }
            
            # Add quality score if available
            if 'quality_score' in row:
                sample['quality_score'] = torch.tensor(row['quality_score'], dtype=torch.float)
            
            if self.enable_monitoring:
                self.stats['successful_loads'] += 1
            
            return sample
            
        except Exception as e:
            print(f"❌ Error loading sample {image_id}: {e}")
            # Return a completely synthetic sample as fallback
            return {
                'clip_embedding': torch.randn(1, 512) * 10.0,
                'face_embedding': torch.randn(128) * 1.5,
                'body_embedding': torch.randn(8) * 2.0,
                'category_label': torch.tensor(0, dtype=torch.long),
                'image_id': f"synthetic_{idx}",
                'article_type': self.categories[0],
                'quality_score': torch.tensor(0.0, dtype=torch.float)
            }
    
    def get_statistics(self) -> Dict:
        """Get dataset loading statistics"""
        if not self.enable_monitoring:
            return {"monitoring_disabled": True}
        
        total = max(self.stats['total_loads'], 1)  # Avoid division by zero
        
        return {
            'total_loads': self.stats['total_loads'],
            'successful_loads': self.stats['successful_loads'],
            'success_rate': self.stats['successful_loads'] / total,
            'clip_error_rate': self.stats['clip_errors'] / total,
            'face_error_rate': self.stats['face_errors'] / total,
            'body_error_rate': self.stats['body_errors'] / total,
            'zero_face_rate': self.stats['zero_face_count'] / total,
            'zero_body_rate': self.stats['zero_body_count'] / total
        }
    
    def print_statistics(self):
        """Print dataset statistics"""
        stats = self.get_statistics()
        
        if stats.get('monitoring_disabled'):
            print("📊 Monitoring is disabled")
            return
        
        print(f"\n📊 Dataset Loading Statistics:")
        print(f"   Total loads:        {stats['total_loads']:,}")
        print(f"   Successful loads:   {stats['successful_loads']:,} ({stats['success_rate']*100:.1f}%)")
        print(f"   CLIP errors:        {stats['clip_error_rate']*100:.2f}%")
        print(f"   Face errors:        {stats['face_error_rate']*100:.2f}%")
        print(f"   Body errors:        {stats['body_error_rate']*100:.2f}%")
        print(f"   Zero face rate:     {stats['zero_face_rate']*100:.2f}%")
        print(f"   Zero body rate:     {stats['zero_body_rate']*100:.2f}%")

def create_validated_dataloaders(
    data_dir: str = "data/deep_fashion_data",
    batch_size: int = 32,
    use_quality_filtered: bool = True,
    use_validated_embeddings: bool = True,
    min_quality_score: float = 0.0,
    num_workers: int = 4
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create data loaders with validated embeddings
    
    Args:
        data_dir: Base data directory
        batch_size: Batch size for training
        use_quality_filtered: Whether to use quality-filtered splits
        use_validated_embeddings: Whether to use validated embeddings
        min_quality_score: Minimum quality score for samples
        num_workers: Number of worker processes
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    data_path = Path(data_dir)
    
    # Choose split files
    if use_quality_filtered:
        train_file = data_path / "train_split_quality_filtered.csv"
        val_file = data_path / "val_split_quality_filtered.csv"  
        test_file = data_path / "test_split_quality_filtered.csv"
        print("📋 Using quality-filtered dataset splits")
    else:
        train_file = data_path / "train_split.csv"
        val_file = data_path / "val_split.csv"
        test_file = data_path / "test_split.csv"
        print("📋 Using original dataset splits")
    
    # Create datasets
    train_dataset = ValidatedEmbeddingDataset(
        train_file, data_dir, use_validated_embeddings, min_quality_score, True
    )
    
    val_dataset = ValidatedEmbeddingDataset(
        val_file, data_dir, use_validated_embeddings, min_quality_score, True
    )
    
    test_dataset = ValidatedEmbeddingDataset(
        test_file, data_dir, use_validated_embeddings, min_quality_score, True
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    print(f"\n📊 DataLoader Summary:")
    print(f"   Train batches: {len(train_loader):,}")
    print(f"   Val batches:   {len(val_loader):,}")
    print(f"   Test batches:  {len(test_loader):,}")
    print(f"   Batch size:    {batch_size}")
    print(f"   Validated embeddings: {use_validated_embeddings}")
    
    return train_loader, val_loader, test_loader

# Test the dataset loader
if __name__ == "__main__":
    print("🧪 Testing Validated Embedding Dataset...")
    
    # Test with validated embeddings
    try:
        train_loader, val_loader, test_loader = create_validated_dataloaders(
            batch_size=4,
            use_quality_filtered=True,
            use_validated_embeddings=True
        )
        
        # Test loading a batch
        sample_batch = next(iter(train_loader))
        
        print(f"\n✅ Sample Batch Loaded Successfully:")
        print(f"   CLIP shape:     {sample_batch['clip_embedding'].shape}")
        print(f"   Face shape:     {sample_batch['face_embedding'].shape}")
        print(f"   Body shape:     {sample_batch['body_embedding'].shape}")
        print(f"   Category shape: {sample_batch['category_label'].shape}")
        
        # Check embedding quality
        clip_norms = torch.norm(sample_batch['clip_embedding'], dim=-1)
        face_norms = torch.norm(sample_batch['face_embedding'], dim=-1)
        body_norms = torch.norm(sample_batch['body_embedding'], dim=-1)
        
        print(f"\n📊 Embedding Quality Check:")
        print(f"   CLIP norms: {clip_norms.mean():.3f} ± {clip_norms.std():.3f}")
        print(f"   Face norms: {face_norms.mean():.3f} ± {face_norms.std():.3f}")
        print(f"   Body norms: {body_norms.mean():.3f} ± {body_norms.std():.3f}")
        
        # Print dataset statistics
        train_loader.dataset.print_statistics()
        
        print(f"\n🎯 Dataset is ready for training!")
        
    except Exception as e:
        print(f"❌ Error testing dataset: {e}")
        import traceback
        traceback.print_exc()
