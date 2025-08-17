"""
Different fusion mechanisms for combining multimodal embeddings (CLIP, face, body, text)
1. Concatenation Fusion
2. Gated Fusion
3. Attention-based Fusion 
4. Cross-Modal Transformer Fusion
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class BaseFusionModel(nn.Module):
    def __init__(self, embedding_dim=512):
        super().__init__()
        self.embedding_dim = embedding_dim
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1)  # Single output for binary classification
        )
        
    def load_embeddings(self, clip_emb, face_emb, body_emb, text_emb):
        """Load and verify embeddings"""
        assert clip_emb.shape[-1] == self.embedding_dim
        assert face_emb.shape[-1] == self.embedding_dim
        assert body_emb.shape[-1] == self.embedding_dim
        assert text_emb.shape[-1] == self.embedding_dim
        return clip_emb, face_emb, body_emb, text_emb
        
    def classify(self, fused_embedding):
        """Convert fused embedding to binary classification output"""
        return self.classifier(fused_embedding).squeeze(-1)

class ConcatenationFusion(BaseFusionModel):
    def __init__(self, embedding_dim=512, output_dim=512):
        super().__init__(embedding_dim)
        self.fusion_layer = nn.Sequential(
            nn.Linear(embedding_dim * 4, embedding_dim * 2),
            nn.ReLU(),
            nn.Linear(embedding_dim * 2, output_dim),
            nn.LayerNorm(output_dim)
        )
    
    def forward(self, clip_emb, face_emb, body_emb, text_emb):
        clip_emb, face_emb, body_emb, text_emb = self.load_embeddings(
            clip_emb, face_emb, body_emb, text_emb)
        # Simple concatenation
        fused = torch.cat([clip_emb, face_emb, body_emb, text_emb], dim=-1)
        fused = self.fusion_layer(fused)
        return self.classify(fused)

class GatedFusion(BaseFusionModel):
    def __init__(self, embedding_dim=512):
        super().__init__(embedding_dim)
        # Gate networks for each modality
        self.clip_gate = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.Sigmoid()
        )
        self.face_gate = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.Sigmoid()
        )
        self.body_gate = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.Sigmoid()
        )
        self.text_gate = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.Sigmoid()
        )
        
        # Final fusion layer
        self.fusion_layer = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim)
        )
    
    def forward(self, clip_emb, face_emb, body_emb, text_emb):
        clip_emb, face_emb, body_emb, text_emb = self.load_embeddings(
            clip_emb, face_emb, body_emb, text_emb)
        
        # Calculate gates
        clip_weight = self.clip_gate(clip_emb)
        face_weight = self.face_gate(face_emb)
        body_weight = self.body_gate(body_emb)
        text_weight = self.text_gate(text_emb)
        
        # Apply gated fusion
        fused = (clip_weight * clip_emb + 
                face_weight * face_emb + 
                body_weight * body_emb + 
                text_weight * text_emb)
        
        fused = self.fusion_layer(fused)
        return self.classify(fused)

class AttentionFusion(BaseFusionModel):
    def __init__(self, embedding_dim=512):
        super().__init__(embedding_dim)
        
        # Self-attention layer
        self.attention_weights = nn.Linear(embedding_dim, embedding_dim)
        
        # Final fusion layer
        self.fusion_layer = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim)
        )
    
    def forward(self, clip_emb, face_emb, body_emb, text_emb):
        clip_emb, face_emb, body_emb, text_emb = self.load_embeddings(
            clip_emb, face_emb, body_emb, text_emb)
            
        # Stack embeddings: (batch_size, 4, embedding_dim)
        stacked = torch.stack([clip_emb, face_emb, body_emb, text_emb], dim=1)
        
        # Compute attention weights
        attn_weights = torch.softmax(self.attention_weights(stacked), dim=1)
        
        # Apply attention
        fused = (stacked * attn_weights).sum(dim=1)  # (batch_size, embedding_dim)
        
        # Final fusion and classification
        fused = self.fusion_layer(fused)
        return self.classify(fused)

class CrossModalTransformer(BaseFusionModel):
    def __init__(self, embedding_dim=512):
        super().__init__(embedding_dim)
        
        # Multi-layer attention weights
        self.query_proj = nn.Linear(embedding_dim, embedding_dim)
        self.key_proj = nn.Linear(embedding_dim, embedding_dim)
        self.value_proj = nn.Linear(embedding_dim, embedding_dim)
        
        # Final fusion layer
        self.fusion_layer = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, embedding_dim)
        )
    
    def forward(self, clip_emb, face_emb, body_emb, text_emb):
        clip_emb, face_emb, body_emb, text_emb = self.load_embeddings(
            clip_emb, face_emb, body_emb, text_emb)
            
        # Stack embeddings: (batch_size, 4, embedding_dim)
        stacked = torch.stack([clip_emb, face_emb, body_emb, text_emb], dim=1)
        
        # Compute Q, K, V
        Q = self.query_proj(stacked)  # (batch_size, 4, embedding_dim)
        K = self.key_proj(stacked)    # (batch_size, 4, embedding_dim)
        V = self.value_proj(stacked)  # (batch_size, 4, embedding_dim)
        
        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.embedding_dim)
        attn_weights = torch.softmax(scores, dim=-1)
        
        # Apply attention
        attended = torch.matmul(attn_weights, V)  # (batch_size, 4, embedding_dim)
        
        # Mean pooling across modalities
        fused = torch.mean(attended, dim=1)  # (batch_size, embedding_dim)
        
        # Final fusion and classification
        fused = self.fusion_layer(fused)
        return self.classify(fused)
        # Stack embeddings for transformer
        # Shape: (batch_size, 4, embedding_dim)
        stacked = torch.stack([clip_emb, face_emb, body_emb, text_emb], dim=1)
        
        # Pass through transformer
        transformed = self.transformer(stacked)
        
        # Pool transformer outputs
        fused = torch.mean(transformed, dim=1)
        
        return self.fusion_layer(fused)
