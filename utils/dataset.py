import os
import torch
import numpy as np
import json
from torch.utils.data import Dataset
from typing import List, Dict, Tuple
import pandas as pd
import re

class DeepFashionDataset(Dataset):
    """
    Dataset for DeepFashion outfit compatibility prediction
    """
    product_type_to_idx = None  # Class variable to store product type mapping
    
    def __init__(self, 
                 data_dir: str,
                 split: str = "train",
                 max_items: int = 8,
                 use_face_embeddings: bool = True):
        """
        Args:
            data_dir: Directory containing processed data
            split: "train", "val", or "test"
            max_items: Maximum number of items per outfit
            use_face_embeddings: Whether to include face embeddings
        """
        self.data_dir = data_dir
        self.split = split
        self.max_items = max_items
        self.use_face_embeddings = use_face_embeddings
        
        # Load outfit annotations
        self.outfits = self._load_outfit_annotations()
        
        # Load feature directories
        self.clip_dir = os.path.join(data_dir, "processed/standardized_embeddings/clip_features")
        self.face_dir = os.path.join(data_dir, "processed/standardized_embeddings/face_embeddings")
        self.text_dir = os.path.join(data_dir, "processed/standardized_embeddings/text_embeddings")
        
        print(f"Loaded {len(self.outfits)} outfits for {split} split")
    
    def _load_outfit_annotations(self) -> List[Dict]:
        """Load outfit annotations from JSON files"""
        # Use converted annotation files for all splits
        if self.split == 'test_synthetic':
            annotations_file = os.path.join(self.data_dir, f"raw/nondisjoint/test_synthetic_converted.json")
        else:
            annotations_file = os.path.join(self.data_dir, f"raw/nondisjoint/{self.split}_converted.json")
        
        if not os.path.exists(annotations_file):
            print(f"Annotations file {annotations_file} not found. Creating dummy data.")
            return self._create_dummy_annotations()
        
        with open(annotations_file, 'r') as f:
            annotations = json.load(f)
        
        return annotations
    
    def _create_dummy_annotations(self) -> List[Dict]:
        """Create dummy annotations for testing"""
        # Use correct image directory
        image_dir = os.path.join(self.data_dir, "raw/images")
        if not os.path.exists(image_dir):
            return []
        
        image_files = [f for f in os.listdir(image_dir) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        # Create dummy outfits (groups of 2-6 items)
        outfits = []
        for i in range(0, len(image_files), 4):
            outfit_items = image_files[i:i+4]
            if len(outfit_items) >= 2:
                outfits.append({
                    "outfit_id": f"outfit_{i//4}",
                    "items": outfit_items,
                    "compatibility": 1.0,  # Dummy compatibility score
                    "split": self.split
                })
        
        return outfits
    
    def __len__(self):
        return len(self.outfits)
    
    def __getitem__(self, idx):
        outfit = self.outfits[idx]
        items = outfit["items"][:self.max_items]
        
        # Load CLIP features and text embeddings
        clip_features = []
        text_features = []
        for item in items:
            # Load CLIP features
            clip_path = os.path.join(self.clip_dir, 
                                   item.replace('.jpg', '.pt')
                                       .replace('.jpeg', '.pt')
                                       .replace('.png', '.pt'))
            if os.path.exists(clip_path):
                clip_feat = torch.load(clip_path).squeeze(0)  # [512]
            else:
                clip_feat = torch.zeros(512)
            clip_features.append(clip_feat)
            
            # Load text features
            text_path = os.path.join(self.text_dir, 
                                   item.replace('.jpg', '.pt')
                                       .replace('.jpeg', '.pt')
                                       .replace('.png', '.pt'))
            if os.path.exists(text_path):
                text_feat = torch.load(text_path).squeeze(0)  # [512]
            else:
                text_feat = torch.zeros(512)
            text_features.append(text_feat)
            
        clip_features = torch.stack(clip_features)  # [num_items, 512]
        text_features = torch.stack(text_features)  # [num_items, 512]
        
        # Pad to max_items
        while len(clip_features) < self.max_items:
            clip_features = torch.cat([clip_features, torch.zeros(1, 512)])
            text_features = torch.cat([text_features, torch.zeros(1, 512)])
            
        clip_features = clip_features[:self.max_items]  # [max_items, 512]
        text_features = text_features[:self.max_items]  # [max_items, 512]
        
        # Load face embeddings if requested
        face_embeddings = None
        if self.use_face_embeddings:
            face_features = []
            for item in items:
                face_path = os.path.join(self.face_dir, 
                                       item.replace('.jpg', '.npy')
                                           .replace('.jpeg', '.npy')
                                           .replace('.png', '.npy'))
                if os.path.exists(face_path):
                    face_feat = torch.from_numpy(np.load(face_path)).float()  # [128]
                else:
                    face_feat = torch.zeros(128)
                face_features.append(face_feat)
            
            # Use the first face embedding as the outfit's face embedding
            face_embeddings = face_features[0] if face_features else torch.zeros(128)
        
        # Create attention mask
        attention_mask = torch.zeros(self.max_items, dtype=torch.bool)
        attention_mask[:len(items)] = True
        
        # Compatibility label
        compatibility = torch.tensor(outfit.get("compatibility", 1.0), dtype=torch.float32)
        
        # Return appropriate dictionary based on model type
        output_dict = {
            "clip_features": clip_features,
            "text_features": text_features,
            "attention_mask": attention_mask,
            "label": compatibility,
            "outfit_id": outfit["outfit_id"]
        }
        
        if self.use_face_embeddings:
            output_dict["face_embeddings"] = face_embeddings if face_embeddings is not None else torch.zeros(128)
            
        return output_dict

class DeepFashionTestDataset(Dataset):
    """
    Dataset for testing and evaluation on DeepFashion
    """
    def __init__(self, data_dir: str, split: str = "test"):
        self.data_dir = data_dir
        self.split = split
        self.dataset = DeepFashionDataset(data_dir, split, use_face_embeddings=True)
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        return self.dataset[idx]

def deepfashion_collate_fn(batch):
    """Custom collate function for batching DeepFashion data"""
    keys = batch[0].keys()
    collated = {}
    
    for key in keys:
        values = [item[key] for item in batch]
        if key == "path":
            # Don't stack strings
            collated[key] = values
        elif isinstance(values[0], torch.Tensor):
            # Stack any tensor values
            if values[0].dim() == 3:  # For features like [1, 1, dim]
                stacked = torch.cat(values, dim=0)  # [batch_size, 1, dim]
                collated[key] = stacked.squeeze(1)  # [batch_size, dim]
            else:  # For label and attention_mask
                collated[key] = torch.stack(values)
    
    return collated

def create_deepfashion_dataloader(data_dir: str, 
                     split: str = "train", 
                     batch_size: int = 32,
                     shuffle: bool = True):
    """Create dataloader for the DeepFashion dataset"""
    from torch.utils.data import DataLoader
    
    dataset = DeepFashionDataset(
        data_dir=data_dir,
        split=split
    )
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=deepfashion_collate_fn,
        num_workers=4
    ) 

class DeepFashionDataset(Dataset):
    """
    Dataset for DeepFashion with CLIP, face, and body embeddings
    """
    # Class-level mapping for product_type to index
    product_type_to_idx = None
    idx_to_product_type = None
    @staticmethod
    def build_class_mapping(df):
        # Only keep product_types that are single words or underscore-separated (no long text, no filenames, no header)
        valid_types = set()
        for pt in df['product_type'].unique():
            if pt and isinstance(pt, str):
                # Exclude header, filenames, and long text
                if pt == 'product_type':
                    continue
                if len(pt) > 40:
                    continue
                if re.match(r'.*\.(jpg|jpeg|png)$', pt, re.IGNORECASE):
                    continue
                if re.match(r'^[A-Za-z0-9_\-/]+$', pt):
                    valid_types.add(pt)
        product_type_to_idx = {pt: i for i, pt in enumerate(sorted(valid_types))}
        idx_to_product_type = {i: pt for pt, i in product_type_to_idx.items()}
        return product_type_to_idx, idx_to_product_type
    def __init__(self, data_dir: str, split: str = "train", max_items: int = 1):
        self.data_dir = data_dir
        self.split = split
        self.max_items = max_items
        # Load metadata
        csv_path = os.path.join(data_dir, "labels_front.csv")
        df = pd.read_csv(csv_path)
        # Build class mapping once
        if DeepFashionDataset.product_type_to_idx is None:
            DeepFashionDataset.product_type_to_idx, DeepFashionDataset.idx_to_product_type = self.build_class_mapping(df)
        # Split
        if split == "train":
            train_csv_path = os.path.join(data_dir, "train_split.csv")
            if os.path.exists(train_csv_path):
                self.df = pd.read_csv(train_csv_path)
            else:
                self.df = df.sample(frac=0.8, random_state=42)
        elif split == "val":
            val_csv_path = os.path.join(data_dir, "val_split.csv")
            if os.path.exists(val_csv_path):
                self.df = pd.read_csv(val_csv_path)
            else:
                self.df = df.drop(df.sample(frac=0.8, random_state=42).index).sample(frac=0.5, random_state=42)
        elif split == "test":
            test_csv_path = os.path.join(data_dir, "test_split.csv")
            if os.path.exists(test_csv_path):
                self.df = pd.read_csv(test_csv_path)
            else:
                self.df = df.drop(df.sample(frac=0.8, random_state=42).index).drop(df.drop(df.sample(frac=0.8, random_state=42).index).sample(frac=0.5, random_state=42).index)
        elif split == "test_balanced":
            test_balanced_csv_path = os.path.join(data_dir, "test_balanced_split.csv")
            if os.path.exists(test_balanced_csv_path):
                self.df = pd.read_csv(test_balanced_csv_path)
            else:
                # Fallback to regular test split
                test_csv_path = os.path.join(data_dir, "test_split.csv")
                if os.path.exists(test_csv_path):
                    self.df = pd.read_csv(test_csv_path)
                else:
                    self.df = df.drop(df.sample(frac=0.8, random_state=42).index).drop(df.drop(df.sample(frac=0.8, random_state=42).index).sample(frac=0.5, random_state=42).index)
        else:
            self.df = df
        self.image_dir = os.path.join(data_dir, "selected_images")
        self.clip_dir = os.path.join(data_dir, "processed/clip_features")
        self.face_dir = os.path.join(data_dir, "processed/face_shape_embeddings")  # Use 512D face shape embeddings
        self.body_dir = os.path.join(data_dir, "processed/body_embeddings_512d")   # Use 512D body embeddings
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_file = row['path']
        product_type = row.get('product_type', 'unknown')
        label = DeepFashionDataset.product_type_to_idx.get(product_type, 0) if product_type in DeepFashionDataset.product_type_to_idx else 0

        # Load all embeddings
        clip_path = os.path.join(self.clip_dir, image_file.replace('.jpg', '.pt'))
        text_path = os.path.join(self.data_dir, "processed/text_embeddings", image_file.replace('.jpg', '.pt'))
        face_path = os.path.join(self.face_dir, image_file.replace('.jpg', '.npy'))
        body_path = os.path.join(self.body_dir, image_file.replace('.jpg', '.npy'))

        # Initialize feature tensors
        clip_feat = torch.load(clip_path).squeeze(0) if os.path.exists(clip_path) else torch.zeros(512)
        text_feat = torch.load(text_path).squeeze(0) if os.path.exists(text_path) else torch.zeros(512)
        face_feat = torch.from_numpy(np.load(face_path)).float() if os.path.exists(face_path) else torch.zeros(512)
        body_feat = torch.from_numpy(np.load(body_path)).float() if os.path.exists(body_path) else torch.zeros(512)

        # Return dictionary with all features
        return {
            # Add batch and num_items dimensions for each feature
            "clip_features": clip_feat.unsqueeze(0).unsqueeze(0),  # [1, 1, 512]
            "text_features": text_feat.unsqueeze(0).unsqueeze(0),  # [1, 1, 512]
            "face_embeddings": face_feat.unsqueeze(0).unsqueeze(0),  # [1, 1, 512]
            "body_embeddings": body_feat.unsqueeze(0).unsqueeze(0),  # [1, 1, 512]
            "attention_mask": torch.ones(1, 1, dtype=torch.bool),  # [1, 1]
            "label": torch.tensor(label, dtype=torch.long),  # []
            "path": image_file  # string
        }
def deepfashion_collate_fn(batch):
    """Custom collate function for batching DeepFashion data"""
    # Collate function for DeepFashion: stack all tensor fields, keep path as list
    collated = {}
    # Get all keys from first batch item
    keys = batch[0].keys()
    
    for key in keys:
        if key == "path":  # Don't stack string fields
            collated[key] = [item[key] for item in batch]
        else:  # Stack all tensor fields
            try:
                if key == "label":
                    collated[key] = torch.stack([item[key] for item in batch])
                else:
                    # For features, keep the num_items dimension (remove only the batch dimension)
                    items = [item[key].squeeze(0) for item in batch]  # Remove batch dim but keep num_items
                    collated[key] = torch.stack(items)  # Stack along batch dimension
            except Exception as e:
                print(f"Error stacking key: {key}")
                print(f"Shape of first item: {batch[0][key].shape}")
                print(f"Error: {str(e)}")
                raise
                
    return collated
def create_deepfashion_dataloader(data_dir: str, split: str = "train", batch_size: int = 32, shuffle: bool = True):
    from torch.utils.data import DataLoader
    dataset = DeepFashionDataset(data_dir=data_dir, split=split)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=deepfashion_collate_fn) 