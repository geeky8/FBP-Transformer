import os
import sys

# Add project root to Python path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import torch
import clip
from PIL import Image
from tqdm import tqdm
import numpy as np
from models.face_extractor import FaceEmbeddingExtractor
from models.body_extractor import BodyEmbeddingExtractor
from models.face_shape_extractor import FaceShapeEmbeddingExtractor

def extract_clip_features(image_dir, output_dir, max_images=50000):
    """Extract CLIP features from images (limit to max_images)"""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, preprocess = clip.load("ViT-B/32", device=device)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    for ext in image_extensions:
        image_files.extend([f for f in os.listdir(image_dir) if f.lower().endswith(ext)])
    image_files = sorted(image_files)[:max_images]  # Limit to first max_images
    
    print(f"Found {len(image_files)} images for CLIP feature extraction (limited)")
    
    # Process each image
    successful_extractions = 0
    for image_file in tqdm(image_files, desc="Extracting CLIP features"):
        image_path = os.path.join(image_dir, image_file)
        try:
            image = preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)
            with torch.no_grad():
                features = model.encode_image(image)
            
            # Save features
            output_path = os.path.join(output_dir, 
                                     image_file.replace('.jpg', '.pt')
                                               .replace('.jpeg', '.pt')
                                               .replace('.png', '.pt')
                                               .replace('.bmp', '.pt'))
            torch.save(features.cpu(), output_path)
            successful_extractions += 1
            
        except Exception as e:
            print(f"Error processing {image_file}: {e}")
    
    print(f"Successfully extracted CLIP features from {successful_extractions}/{len(image_files)} images")
    return successful_extractions

def extract_face_embeddings(image_dir, output_dir, max_images=50000):
    """Extract face embeddings from images (limit to max_images)"""
    extractor = FaceEmbeddingExtractor()
    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    for ext in image_extensions:
        image_files.extend([f for f in os.listdir(image_dir) if f.lower().endswith(ext)])
    image_files = sorted(image_files)[:max_images]  # Limit to first max_images
    return extractor.extract_face_embeddings_batch(image_dir, output_dir, image_files=image_files)

def extract_body_embeddings(image_dir, output_dir, max_images=50000):
    """Extract body embeddings from images (limit to max_images)"""
    extractor = BodyEmbeddingExtractor()
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    for ext in image_extensions:
        image_files.extend([f for f in os.listdir(image_dir) if f.lower().endswith(ext)])
    image_files = sorted(image_files)[:max_images]
    return extractor.extract_body_embeddings_batch(image_dir, output_dir, image_files=image_files)

def extract_face_shape_embeddings(image_dir, output_dir, pca_save_path=None, max_images=50000):
    """Extract face shape embeddings (512D) using MediaPipe Face Mesh + PCA"""
    extractor = FaceShapeEmbeddingExtractor(pca_components=512)
    return extractor.extract_and_save_embeddings_batch(
        image_dir, output_dir, pca_save_path=pca_save_path, fit_pca_on_all=True, max_images=max_images)

# Normalization utilities

def compute_mean_std(emb_dir, max_files=50000):
    """Compute mean and std for all .npy files in a directory"""
    import glob
    files = sorted(glob.glob(os.path.join(emb_dir, '*.npy')))[:max_files]
    embs = [np.load(f) for f in files]
    embs = np.stack(embs)
    mean = embs.mean(axis=0)
    std = embs.std(axis=0)
    return mean, std

def save_mean_std(mean, std, out_path):
    np.savez(out_path, mean=mean, std=std)

def compute_mean_std_from_split(emb_dir, split_csv, max_files=50000, file_ext='.npy'):
    """Compute mean and std for embedding files listed in split_csv (train split)
    file_ext: '.npy' for face/body, '.pt' for CLIP
    """
    import pandas as pd
    import glob
    import os
    df = pd.read_csv(split_csv)
    # Remove file extension from 'path' column for matching
    image_files = set([os.path.splitext(p)[0] for p in df['path'].tolist()])
    all_files = sorted(glob.glob(os.path.join(emb_dir, '*' + file_ext)))
    # Only keep files that are in the train split
    files = [f for f in all_files if os.path.splitext(os.path.basename(f))[0] in image_files][:max_files]
    embs = []
    for f in files:
        if file_ext == '.npy':
            embs.append(np.load(f))
        elif file_ext == '.pt':
            embs.append(torch.load(f).squeeze(0).numpy())
    if not embs:
        raise ValueError('No matching embedding files found for train split. Check filename conventions.')
    embs = np.stack(embs)
    mean = embs.mean(axis=0)
    std = embs.std(axis=0)
    return mean, std

def main():
    """Extract all features and compute normalization stats (train split only)"""
    print("Starting feature extraction...")
    # DeepFashion paths
    image_dir = "trend_tailor_outfit_transformer/data/deep_fashion_data/selected_images"
    clip_output_dir = "trend_tailor_outfit_transformer/data/deep_fashion_data/processed/clip_features"
    face_output_dir = "trend_tailor_outfit_transformer/data/deep_fashion_data/processed/face_shape_embeddings"
    body_output_dir = "trend_tailor_outfit_transformer/data/deep_fashion_data/processed/body_embeddings"
    pca_save_path = "trend_tailor_outfit_transformer/data/deep_fashion_data/processed/face_shape_pca.pkl"
    train_split_csv = "trend_tailor_outfit_transformer/data/deep_fashion_data/train_split.csv"
    max_images = 50000
    if not os.path.exists(image_dir):
        print(f"Image directory {image_dir} not found. Please download the dataset first.")
        return
    # (Extraction code omitted for normalization-only run)
    print("\n=== Computing Normalization Stats (Train Split Only) ===")
    clip_mean, clip_std = compute_mean_std_from_split(clip_output_dir, train_split_csv, file_ext='.pt')
    save_mean_std(clip_mean, clip_std, os.path.join(clip_output_dir, 'norm_stats.npz'))
    face_mean, face_std = compute_mean_std_from_split(face_output_dir, train_split_csv, file_ext='.npy')
    save_mean_std(face_mean, face_std, os.path.join(face_output_dir, 'norm_stats.npz'))
    body_mean, body_std = compute_mean_std_from_split(body_output_dir, train_split_csv, file_ext='.npy')
    save_mean_std(body_mean, body_std, os.path.join(body_output_dir, 'norm_stats.npz'))
    print("Normalization stats (mean/std) saved for all embeddings using train split only.")
    # Save extraction statistics (optional)
    stats = {
        "clip_features": 0, # No extraction, just normalization
        "face_shape_embeddings": 0, # No extraction, just normalization
        "body_embeddings": 0, # No extraction, just normalization
        "total_images": max_images
    }
    import json
    with open("data/deep_fashion_data/processed/extraction_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print("Extraction statistics saved to data/deep_fashion_data/processed/extraction_stats.json")

if __name__ == "__main__":
    main() 