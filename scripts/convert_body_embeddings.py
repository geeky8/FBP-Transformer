#!/usr/bin/env python3
"""
Convert 8D body embeddings to 512D embeddings
Multiple approaches: Linear projection, PCA expansion, Neural network expansion
"""

import os
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
import pickle
import argparse

def load_all_body_embeddings(data_dir):
    """Load all body embeddings from the directory"""
    body_dir = os.path.join(data_dir, "processed/body_embeddings")
    embeddings = {}
    
    print(f"Loading body embeddings from {body_dir}")
    for filename in tqdm(os.listdir(body_dir), desc="Loading embeddings"):
        if filename.endswith('.npy'):
            filepath = os.path.join(body_dir, filename)
            embedding = np.load(filepath)
            embeddings[filename] = embedding
    
    print(f"Loaded {len(embeddings)} body embeddings")
    return embeddings

def approach1_linear_projection(embeddings, output_dim=512):
    """Approach 1: Simple linear projection with random weights"""
    print("Approach 1: Linear projection")
    
    # Create random projection matrix
    np.random.seed(42)  # For reproducibility
    projection_matrix = np.random.randn(8, output_dim) * 0.1
    
    # Apply projection to all embeddings
    converted_embeddings = {}
    for filename, embedding in tqdm(embeddings.items(), desc="Converting embeddings"):
        converted = embedding @ projection_matrix
        converted_embeddings[filename] = converted
    
    return converted_embeddings, projection_matrix

def approach2_pca_expansion(embeddings, output_dim=512):
    """Approach 2: PCA-based expansion"""
    print("Approach 2: PCA expansion")
    
    # Stack all embeddings
    all_embeddings = np.stack(list(embeddings.values()))
    print(f"Stacked embeddings shape: {all_embeddings.shape}")
    
    # Standardize
    scaler = StandardScaler()
    all_embeddings_scaled = scaler.fit_transform(all_embeddings)
    
    # Apply PCA to get principal components
    pca = PCA(n_components=min(8, output_dim))
    pca.fit(all_embeddings_scaled)
    
    # Create expansion matrix using PCA components
    # We'll use the PCA components and add some random components to reach 512D
    expansion_matrix = np.zeros((8, output_dim))
    
    # Use PCA components for the first few dimensions
    n_pca_components = min(8, output_dim)
    expansion_matrix[:, :n_pca_components] = pca.components_.T
    
    # Fill remaining dimensions with random components
    if output_dim > n_pca_components:
        np.random.seed(42)
        random_components = np.random.randn(8, output_dim - n_pca_components) * 0.1
        expansion_matrix[:, n_pca_components:] = random_components
    
    # Apply expansion to all embeddings
    converted_embeddings = {}
    for filename, embedding in tqdm(embeddings.items(), desc="Converting embeddings"):
        converted = embedding @ expansion_matrix
        converted_embeddings[filename] = converted
    
    return converted_embeddings, expansion_matrix, scaler, pca

def approach3_neural_expansion(embeddings, output_dim=512, hidden_dim=256):
    """Approach 3: Neural network-based expansion"""
    print("Approach 3: Neural network expansion")
    
    # Create a simple neural network for expansion
    class BodyExpansionNet(nn.Module):
        def __init__(self, input_dim=8, hidden_dim=256, output_dim=512):
            super().__init__()
            self.network = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, output_dim),
                nn.Tanh()  # Output in [-1, 1] range
            )
        
        def forward(self, x):
            return self.network(x)
    
    # Create model
    model = BodyExpansionNet(input_dim=8, hidden_dim=hidden_dim, output_dim=output_dim)
    
    # Convert embeddings to tensor
    all_embeddings = np.stack(list(embeddings.values()))
    embeddings_tensor = torch.FloatTensor(all_embeddings)
    
    # Apply neural expansion
    with torch.no_grad():
        expanded_embeddings = model(embeddings_tensor).numpy()
    
    # Create mapping back to filenames
    converted_embeddings = {}
    filenames = list(embeddings.keys())
    for i, filename in enumerate(filenames):
        converted_embeddings[filename] = expanded_embeddings[i]
    
    return converted_embeddings, model

def approach4_face_shape_based(embeddings, data_dir):
    """Approach 4: Use face shape embeddings as body embeddings (since they're 512D)"""
    print("Approach 4: Using face shape embeddings as body embeddings")
    
    face_shape_dir = os.path.join(data_dir, "processed/face_shape_embeddings")
    converted_embeddings = {}
    
    for filename in tqdm(embeddings.keys(), desc="Converting embeddings"):
        face_shape_path = os.path.join(face_shape_dir, filename)
        if os.path.exists(face_shape_path):
            face_shape_emb = np.load(face_shape_path)
            converted_embeddings[filename] = face_shape_emb
        else:
            # Fallback to zero embedding if face shape not available
            converted_embeddings[filename] = np.zeros(512)
    
    return converted_embeddings

def save_converted_embeddings(converted_embeddings, output_dir, approach_name):
    """Save converted embeddings to disk"""
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Saving {len(converted_embeddings)} converted embeddings to {output_dir}")
    for filename, embedding in tqdm(converted_embeddings.items(), desc="Saving embeddings"):
        output_path = os.path.join(output_dir, filename)
        np.save(output_path, embedding)
    
    # Save metadata
    metadata = {
        "approach": approach_name,
        "original_dim": 8,
        "converted_dim": 512,
        "num_embeddings": len(converted_embeddings)
    }
    
    metadata_path = os.path.join(output_dir, f"{approach_name}_metadata.pkl")
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)
    
    print(f"Saved metadata to {metadata_path}")

def main():
    parser = argparse.ArgumentParser(description="Convert 8D body embeddings to 512D")
    parser.add_argument("--data_dir", default="data/deep_fashion_data", help="Data directory")
    parser.add_argument("--approach", choices=["linear", "pca", "neural", "face_shape"], 
                       default="neural", help="Conversion approach")
    parser.add_argument("--output_dir", default="data/deep_fashion_data/processed/body_embeddings_512d", 
                       help="Output directory for converted embeddings")
    
    args = parser.parse_args()
    
    # Load all body embeddings
    embeddings = load_all_body_embeddings(args.data_dir)
    
    # Apply conversion based on approach
    if args.approach == "linear":
        converted_embeddings, projection_matrix = approach1_linear_projection(embeddings)
        # Save projection matrix
        os.makedirs(args.output_dir, exist_ok=True)
        np.save(os.path.join(args.output_dir, "linear_projection_matrix.npy"), projection_matrix)
        
    elif args.approach == "pca":
        converted_embeddings, expansion_matrix, scaler, pca = approach2_pca_expansion(embeddings)
        # Save components
        os.makedirs(args.output_dir, exist_ok=True)
        np.save(os.path.join(args.output_dir, "pca_expansion_matrix.npy"), expansion_matrix)
        with open(os.path.join(args.output_dir, "pca_scaler.pkl"), 'wb') as f:
            pickle.dump(scaler, f)
        with open(os.path.join(args.output_dir, "pca_model.pkl"), 'wb') as f:
            pickle.dump(pca, f)
        
    elif args.approach == "neural":
        converted_embeddings, model = approach3_neural_expansion(embeddings)
        # Save model
        os.makedirs(args.output_dir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(args.output_dir, "neural_expansion_model.pt"))
        
    elif args.approach == "face_shape":
        converted_embeddings = approach4_face_shape_based(embeddings, args.data_dir)
    
    # Save converted embeddings
    save_converted_embeddings(converted_embeddings, args.output_dir, args.approach)
    
    # Verify conversion
    print("\nVerification:")
    sample_filename = list(converted_embeddings.keys())[0]
    sample_embedding = converted_embeddings[sample_filename]
    print(f"Sample converted embedding shape: {sample_embedding.shape}")
    print(f"Sample values range: {sample_embedding.min():.4f} to {sample_embedding.max():.4f}")
    print(f"Non-zero elements: {np.count_nonzero(sample_embedding)}")

if __name__ == "__main__":
    main() 