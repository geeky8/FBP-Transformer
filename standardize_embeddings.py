"""
Process and standardize all embeddings to 512 dimensions
1. Fix CLIP features format
2. Project face embeddings (128D -> 512D)
3. Project body embeddings (8D -> 512D)
4. Generate text embeddings
"""

import torch
import torch.nn as nn
import numpy as np
import h5py
from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
import os

class EmbeddingProjector(nn.Module):
    def __init__(self, input_dim, output_dim=512):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.ReLU(),
            nn.Linear(output_dim, output_dim),
            nn.LayerNorm(output_dim)
        )
    
    def forward(self, x):
        return self.projection(x)

class EmbeddingProcessor:
    def __init__(self, data_dir="data/deep_fashion_data/processed/validated_embeddings"):
        self.data_dir = Path(data_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize projectors
        self.face_projector = EmbeddingProjector(128, 512).to(self.device)
        self.body_projector = EmbeddingProjector(8, 512).to(self.device)
        self.text_projector = EmbeddingProjector(768, 512).to(self.device)  # BERT outputs 768D
        
        # Initialize text model
        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        self.text_model = AutoModel.from_pretrained("bert-base-uncased").to(self.device)
        
        # Create output directories
        self.output_dir = self.data_dir.parent / "standardized_embeddings"
        for emb_type in ['clip_features', 'face_embeddings', 'body_embeddings', 'text_embeddings']:
            (self.output_dir / emb_type).mkdir(parents=True, exist_ok=True)
    
    def fix_clip_features(self):
        """Fix CLIP features format and ensure 512D"""
        print("\n📊 Processing CLIP features...")
        clip_dir = self.data_dir / "clip_features"
        out_dir = self.output_dir / "clip_features"
        
        for file_path in tqdm(list(clip_dir.glob("*"))):
            try:
                # Load and verify data
                # Try to load PyTorch tensor first
                try:
                    data = torch.load(file_path)
                    if isinstance(data, torch.Tensor):
                        data = data.detach().cpu().numpy()
                    else:
                        data = np.array(data)
                except:
                    try:
                        # Fallback to numpy loading
                        data = np.load(file_path, allow_pickle=True)
                    except:
                        print(f"Error: Could not load {file_path} as tensor or numpy array")
                        continue
                
                # Check dimensions
                if not isinstance(data, np.ndarray) or data.size == 0:
                    print(f"Error: Invalid data in {file_path}")
                    continue
                    
                if len(data.shape) == 1:
                    data = data.reshape(1, -1)
                    
                if data.shape[-1] != 512:
                    print(f"⚠️  Warning: Unexpected CLIP dimension {data.shape[-1]} in {file_path}")
                    continue
                
                # Save in correct format
                output_path = out_dir / f"{file_path.stem}.npy"
                np.save(output_path, data.astype(np.float32))
            except Exception as e:
                print(f"Error processing {file_path}: {str(e)}")
    
    def project_face_embeddings(self):
        """Project face embeddings from 128D to 512D"""
        print("\n😊 Processing face embeddings...")
        face_dir = self.data_dir / "face_embeddings"
        out_dir = self.output_dir / "face_embeddings"
        
        for file_path in tqdm(list(face_dir.glob("*"))):
            try:
                # Load 128D embeddings
                data = torch.tensor(np.load(file_path)).float().to(self.device)
                
                # Project to 512D
                with torch.no_grad():
                    projected = self.face_projector(data)
                
                # Save projected embeddings
                output_path = out_dir / f"{file_path.stem}.npy"
                np.save(output_path, projected.cpu().numpy())
            except Exception as e:
                print(f"Error processing {file_path}: {str(e)}")
    
    def project_body_embeddings(self):
        """Project body embeddings from 8D to 512D"""
        print("\n👤 Processing body embeddings...")
        body_dir = self.data_dir / "body_embeddings"
        out_dir = self.output_dir / "body_embeddings"
        
        for file_path in tqdm(list(body_dir.glob("*"))):
            try:
                # Load 8D embeddings
                data = torch.tensor(np.load(file_path)).float().to(self.device)
                
                # Project to 512D
                with torch.no_grad():
                    projected = self.body_projector(data)
                
                # Save projected embeddings
                output_path = out_dir / f"{file_path.stem}.npy"
                np.save(output_path, projected.cpu().numpy())
            except Exception as e:
                print(f"Error processing {file_path}: {str(e)}")
    
    def generate_text_embeddings(self, descriptions_file):
        """Generate 512D text embeddings from descriptions"""
        print("\n📝 Generating text embeddings...")
        out_dir = self.output_dir / "text_embeddings"
        
        # Load descriptions
        import pandas as pd
        descriptions = pd.read_csv(descriptions_file)
        
        for idx, row in tqdm(descriptions.iterrows(), total=len(descriptions)):
            try:
                # Tokenize and generate embeddings
                inputs = self.tokenizer(row['description'], 
                                     return_tensors="pt", 
                                     max_length=512, 
                                     truncation=True,
                                     padding=True).to(self.device)
                
                with torch.no_grad():
                    outputs = self.text_model(**inputs)
                    # Use [CLS] token embedding (768D)
                    embedding = outputs.last_hidden_state[:, 0, :]
                    # Project from 768D to 512D
                    projected_embedding = self.text_projector(embedding)
                
                # Save projected text embeddings (512D)
                output_path = out_dir / f"text_{idx}.npy"
                np.save(output_path, projected_embedding.cpu().numpy())
            except Exception as e:
                print(f"Error processing text {idx}: {str(e)}")
    
    def verify_dimensions(self):
        """Verify all embeddings are 512D"""
        print("\n✅ Verifying embedding dimensions...")
        
        for emb_type in ['clip_features', 'face_embeddings', 'body_embeddings', 'text_embeddings']:
            dir_path = self.output_dir / emb_type
            if not dir_path.exists():
                print(f"⚠️  Missing directory: {emb_type}")
                continue
            
            files = list(dir_path.glob("*.npy"))
            if not files:
                print(f"⚠️  No files found in {emb_type}")
                continue
            
            sample = np.load(files[0])
            print(f"{emb_type}: {sample.shape[-1]}D")
            assert sample.shape[-1] == 512, f"Wrong dimension in {emb_type}: {sample.shape[-1]}"
    
    def process_all(self, descriptions_file):
        """Process all embedding types"""
        print("Starting embedding standardization...")
        
        self.fix_clip_features()
        self.project_face_embeddings()
        self.project_body_embeddings()
        self.generate_text_embeddings(descriptions_file)
        self.verify_dimensions()
        
        print("\n✨ All embeddings processed and standardized to 512D!")

def main():
    processor = EmbeddingProcessor()
    descriptions_file = "data/deep_fashion_data/item_descriptions.csv"  # Update path as needed
    processor.process_all(descriptions_file)

if __name__ == "__main__":
    main()
