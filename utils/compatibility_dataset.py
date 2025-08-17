import torch
from torch.utils.data import Dataset
import numpy as np
from utils.dataset import DeepFashionDataset

class CompatibilityDataset(Dataset):
    """
    Dataset wrapper that converts DeepFashion product type labels to binary compatibility
    """
    def __init__(self, data_dir: str, split: str = "train", max_items: int = 1):
        self.dataset = DeepFashionDataset(data_dir=data_dir, split=split, max_items=max_items)
        
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        item = self.dataset[idx]
        
        # Convert product type label to binary compatibility
        # For now, we'll use a simple heuristic:
        # - Valid product types (0-16) -> compatible (1)
        # - Invalid product types (-1) -> incompatible (0)
        original_label = item["label"]
        
        if original_label >= 0:
            compatibility_label = torch.tensor(1, dtype=torch.long)  # Compatible
        else:
            compatibility_label = torch.tensor(0, dtype=torch.long)  # Incompatible
        
        return {
            "clip_features": item["clip_features"],
            "face_embeddings": item["face_embeddings"],
            "body_embeddings": item["body_embeddings"],
            "label": compatibility_label,
            "image_id": item["image_id"]
        }

def create_compatibility_dataloader(data_dir: str, split: str = "train", batch_size: int = 32, shuffle: bool = True):
    """Create dataloader for compatibility training"""
    from torch.utils.data import DataLoader
    
    dataset = CompatibilityDataset(data_dir=data_dir, split=split)
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=deepfashion_collate_fn,
        num_workers=0  # Use 0 for CPU training
    )

def deepfashion_collate_fn(batch):
    """Collate function for DeepFashion compatibility dataset"""
    collated = {}
    for key in batch[0]:
        if key == "image_id":
            collated[key] = [item[key] for item in batch]
        else:
            collated[key] = torch.stack([item[key] for item in batch])
    return collated 