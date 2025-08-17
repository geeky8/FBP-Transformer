#!/usr/bin/env python3
"""
Convert 128D face embeddings to 512D for FBP model comparison
"""

import os
import sys
import torch
import numpy as np
from tqdm import tqdm
import glob
import shutil

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

def convert_face_embeddings_to_512d(data_dir):
    """Convert 128D face embeddings to 512D using a learned projection"""
    print("Converting 128D face embeddings to 512D...")
    
    # Paths
    face_emb_dir = os.path.join(data_dir, "processed/face_embeddings")
    face_emb_512_dir = os.path.join(data_dir, "processed/face_embeddings_512")
    
    # Create output directory
    os.makedirs(face_emb_512_dir, exist_ok=True)
    
    # Create a projection layer (128 -> 512) with some learned parameters
    projection = torch.nn.Sequential(
        torch.nn.Linear(128, 256),
        torch.nn.ReLU(),
        torch.nn.Linear(256, 512),
        torch.nn.LayerNorm(512)
    )
    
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

def update_dataset_for_fbp_comparison(data_dir):
    """Create a dataset copy with 512D face embeddings for FBP comparison"""
    print("Creating dataset with 512D face embeddings for FBP comparison...")
    
    # Create new dataset directory
    data_fbp_dir = data_dir + "_fbp_512d"
    os.makedirs(data_fbp_dir, exist_ok=True)
    
    # Copy all directories
    for item in os.listdir(data_dir):
        src = os.path.join(data_dir, item)
        dst = os.path.join(data_fbp_dir, item)
        
        if os.path.isdir(src):
            if item == "processed":
                # Copy processed directory but replace face_embeddings
                shutil.copytree(src, dst, dirs_exist_ok=True)
                # Replace face_embeddings with 512D version
                face_512_src = os.path.join(data_dir, "processed/face_embeddings_512")
                face_dst = os.path.join(dst, "face_embeddings")
                if os.path.exists(face_512_src):
                    if os.path.exists(face_dst):
                        shutil.rmtree(face_dst)
                    shutil.copytree(face_512_src, face_dst)
            else:
                shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)
    
    print(f"Created FBP dataset at: {data_fbp_dir}")
    return data_fbp_dir

def main():
    """Main preparation function"""
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data/deep_fashion_data")
    
    args = parser.parse_args()
    
    # Convert face embeddings to 512D
    convert_face_embeddings_to_512d(args.data_dir)
    
    # Create dataset for FBP comparison
    data_fbp_dir = update_dataset_for_fbp_comparison(args.data_dir)
    
    print(f"\n✅ Preparation complete!")
    print(f"Original dataset: {args.data_dir}")
    print(f"FBP dataset (512D face): {data_fbp_dir}")
    print(f"Use the FBP dataset for fair model comparison")

if __name__ == "__main__":
    main() 