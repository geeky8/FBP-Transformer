"""
Convert CLIP features from PyTorch format to NumPy format
"""

import torch
import numpy as np
from pathlib import Path
from tqdm import tqdm

def convert_clip_features():
    input_dir = Path("data/deep_fashion_data/processed/validated_embeddings/clip_features")
    output_dir = input_dir.parent / "clip_features_numpy"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n📊 Converting CLIP features from PyTorch to NumPy format...")
    
    for file_path in tqdm(list(input_dir.glob("*.pt"))):
        try:
            # Load PyTorch tensor
            tensor = torch.load(file_path)
            
            # Convert to NumPy
            array = tensor.cpu().numpy()
            
            # Save as NumPy file
            output_path = output_dir / f"{file_path.stem}.npy"
            np.save(output_path, array)
            
        except Exception as e:
            print(f"Error processing {file_path}: {str(e)}")
    
    print("\n✅ CLIP features converted successfully!")

if __name__ == "__main__":
    convert_clip_features()
