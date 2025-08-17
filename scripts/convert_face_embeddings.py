#!/usr/bin/env python3
"""
Convert 128D face embeddings to 512D embeddings for fair model comparison
"""

import os
import sys
import torch
import numpy as np
from tqdm import tqdm
import glob

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

def convert_face_embeddings(data_dir):
    """Convert 128D face embeddings to 512D using a simple projection"""
    print("Converting 128D face embeddings to 512D...")
    
    # Paths
    face_emb_dir = os.path.join(data_dir, "processed/face_embeddings")
    face_emb_512_dir = os.path.join(data_dir, "processed/face_embeddings_512")
    
    # Create output directory
    os.makedirs(face_emb_512_dir, exist_ok=True)
    
    # Create a simple projection layer (128 -> 512)
    projection = torch.nn.Linear(128, 512)
    
    # Get all face embedding files
    face_files = glob.glob(os.path.join(face_emb_dir, "*.npy"))
    print(f"Found {len(face_files)} face embedding files")
    
    # Convert each file
    for face_file in tqdm(face_files, desc="Converting face embeddings"):
        # Load 128D embedding
        face_emb_128 = np.load(face_file)
        
        # Convert to tensor and project
        face_tensor = torch.from_numpy(face_emb_128).float()
        face_emb_512 = projection(face_tensor).detach().numpy()
        
        # Save 512D embedding
        filename = os.path.basename(face_file)
        output_path = os.path.join(face_emb_512_dir, filename)
        np.save(output_path, face_emb_512)
    
    print(f"Converted {len(face_files)} face embeddings to 512D")
    print(f"Saved to: {face_emb_512_dir}")

def update_dataset_to_use_512d_embeddings(data_dir):
    """Update dataset to use 512D face embeddings"""
    print("Updating dataset to use 512D face embeddings...")
    
    # Create a new dataset directory for 512D embeddings
    data_512_dir = data_dir + "_512d"
    os.makedirs(data_512_dir, exist_ok=True)
    
    # Copy all directories except face_embeddings
    import shutil
    for item in os.listdir(data_dir):
        src = os.path.join(data_dir, item)
        dst = os.path.join(data_512_dir, item)
        
        if os.path.isdir(src):
            if item != "face_embeddings":
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                # Copy face_embeddings_512 as face_embeddings
                src_512 = os.path.join(data_dir, "processed/face_embeddings_512")
                if os.path.exists(src_512):
                    shutil.copytree(src_512, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)
    
    print(f"Created 512D dataset at: {data_512_dir}")
    return data_512_dir

def main():
    """Main conversion function"""
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/deep_fashion_data")
    
    args = parser.parse_args()
    
    # Convert face embeddings
    convert_face_embeddings(args.data_dir)
    
    # Create new dataset with 512D embeddings
    data_512_dir = update_dataset_to_use_512d_embeddings(args.data_dir)
    
    print(f"\n✅ Conversion complete!")
    print(f"Original dataset: {args.data_dir}")
    print(f"512D dataset: {data_512_dir}")
    print(f"Use the 512D dataset for fair model comparison")

if __name__ == "__main__":
    main() 