"""
Data loading utilities for DeepFashion dataset
Handles loading of images, text, face, and body features
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import json
from pathlib import Path
import h5py

class DeepFashionDataset(Dataset):
    def __init__(self, data_root, split='train'):
        self.data_root = Path(data_root)
        self.split = split
        
        # Load split information
        with open(self.data_root / f"{split}_info.json", 'r') as f:
            self.data_info = json.load(f)
            
        # Load features
        self.features = {
            'images': h5py.File(self.data_root / f"{split}_images.h5", 'r'),
            'face': h5py.File(self.data_root / f"{split}_face_features.h5", 'r'),
            'body': h5py.File(self.data_root / f"{split}_body_features.h5", 'r'),
            'text': h5py.File(self.data_root / f"{split}_text_features.h5", 'r')
        }
        
        # Load labels
        self.labels = np.load(self.data_root / f"{split}_labels.npy")
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        # Load all features for the item
        sample = {
            'images': torch.FloatTensor(self.features['images'][str(idx)][()]),
            'face_features': torch.FloatTensor(self.features['face'][str(idx)][()]),
            'body_features': torch.FloatTensor(self.features['body'][str(idx)][()]),
            'text_features': torch.FloatTensor(self.features['text'][str(idx)][()]),
            'labels': torch.LongTensor([self.labels[idx]])
        }
        return sample

def get_deepfashion_loaders(data_root="data/deepfashion", batch_size=32):
    """
    Get DataLoader objects for train, validation, and test sets
    
    Args:
        data_root: Path to DeepFashion dataset
        batch_size: Batch size for DataLoader
    
    Returns:
        train_loader, val_loader, test_loader
    """
    train_dataset = DeepFashionDataset(data_root, 'train')
    val_dataset = DeepFashionDataset(data_root, 'val')
    test_dataset = DeepFashionDataset(data_root, 'test')
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader
