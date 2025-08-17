#!/usr/bin/env python3
"""
Advanced Gated Fusion Mechanisms for Multi-modal Outfit Transformers
Implements state-of-the-art fusion techniques for CLIP, Face, Body and Text embeddings
Based on the Outfit Transformer architecture with additional modalities
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from typing import Optional

class GatedFusion(nn.Module):
    def __init__(self, 
                embedding_dim: int = 512,
                hidden_dim: int = 1024,
                dropout: float = 0.1):
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        
        # Gating networks for each modality
        self.clip_gate = nn.Sequential(
            nn.Linear(embedding_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        self.face_gate = nn.Sequential(
            nn.Linear(embedding_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        self.body_gate = nn.Sequential(
            nn.Linear(embedding_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        self.text_gate = nn.Sequential(
            nn.Linear(embedding_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        # Feature transformation layers
        self.clip_transform = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim)
        )
        
        self.face_transform = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim)
        )
        
        self.body_transform = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim)
        )
        
        self.text_transform = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim)
        )
        
        # Final fusion layers
        self.fusion_layer = nn.Sequential(
            nn.Linear(embedding_dim * 4, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Compatibility prediction head
        self.compatibility_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
        
    def forward(self, clip_emb: torch.Tensor, face_emb: torch.Tensor, 
              body_emb: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        """
        Forward pass implementing gated multimodal fusion for compatibility prediction.
        
        Args:
            clip_emb: CLIP image embeddings
            face_emb: MediaPipe face mesh embeddings
            body_emb: MediaPipe pose embeddings
            text_emb: Text description embeddings
            
        Returns:
            Tensor of shape (1,) containing compatibility score in [0,1]
        """
        # Calculate attention gates for each modality
        clip_attention = self.clip_gate(clip_emb)
        face_attention = self.face_gate(face_emb)
        body_attention = self.body_gate(body_emb)
        text_attention = self.text_gate(text_emb)
        
        # Transform features through non-linear layers
        clip_features = self.clip_transform(clip_emb)
        face_features = self.face_transform(face_emb)
        body_features = self.body_transform(body_emb)
        text_features = self.text_transform(text_emb)
        
        # Apply gated attention
        clip_gated = clip_features * clip_attention
        face_gated = face_features * face_attention
        body_gated = body_features * body_attention
        text_gated = text_features * text_attention
        
        # Concatenate all gated features
        combined_features = torch.cat([
            clip_gated,
            face_gated,
            body_gated,
            text_gated
        ], dim=-1)
        
        # Fuse features through non-linear layers
        fused_features = self.fusion_layer(combined_features)
        
        # Predict final compatibility score
        # Take mean of pairwise compatibility scores
        compatibility = self.compatibility_head(fused_features)
        
        # Return mean compatibility score
        return compatibility.mean()
    
    def get_gate_activations(self):
        """Returns the latest gate activation values for analysis"""
        return {
            'clip': self.clip_gate[3].weight.mean().item(),  # Get weights from the final linear layer
            'face': self.face_gate[3].weight.mean().item(),
            'body': self.body_gate[3].weight.mean().item(),
            'text': self.text_gate[3].weight.mean().item()
        }
        
    def generate_target_embedding(self,
                                outfit_clips: torch.Tensor,
                                outfit_faces: torch.Tensor,
                                outfit_bodies: torch.Tensor,
                                target_clip: torch.Tensor,
                                target_face: torch.Tensor,
                                target_body: torch.Tensor,
                                target_text: torch.Tensor) -> torch.Tensor:
        """
        Generate target item embedding based on partial outfit and target description.
        Instead of using transformer encoder with outfit token, we use gated fusion
        to combine partial outfit features with target description.
        
        Args:
            outfit_clips: CLIP embeddings of partial outfit items
            outfit_faces: Face embeddings of partial outfit items
            outfit_bodies: Body embeddings of partial outfit items
            target_clip: Empty CLIP embedding for target (zeros)
            target_face: Empty face embedding for target (zeros)
            target_body: Empty body embedding for target (zeros)
            target_text: Text embedding of target description
            
        Returns:
            Target item embedding that captures outfit compatibility and description
        """
        # Process outfit features through gates
        outfit_clip_gates = self.clip_gate(outfit_clips).mean(dim=0)
        outfit_face_gates = self.face_gate(outfit_faces).mean(dim=0)
        outfit_body_gates = self.body_gate(outfit_bodies).mean(dim=0)
        
        # Transform outfit features
        outfit_clip_features = self.clip_transform(outfit_clips).mean(dim=0)
        outfit_face_features = self.face_transform(outfit_faces).mean(dim=0)
        outfit_body_features = self.body_transform(outfit_bodies).mean(dim=0)
        
        # Apply outfit gates
        outfit_clip_gated = outfit_clip_features * outfit_clip_gates
        outfit_face_gated = outfit_face_features * outfit_face_gates
        outfit_body_gated = outfit_body_features * outfit_body_gates
        
        # Transform target features
        target_text_features = self.text_transform(target_text)
        target_text_gate = self.text_gate(target_text)
        target_text_gated = target_text_features * target_text_gate
        
        # Combine outfit and target features
        combined_features = torch.cat([
            outfit_clip_gated,
            outfit_face_gated,
            outfit_body_gated,
            target_text_gated
        ], dim=-1)
        
        # Generate target embedding through fusion
        target_embedding = self.fusion_layer(combined_features)
        
        return target_embedding
    
    def compute_retrieval_score(self,
                              target_embedding: torch.Tensor,
                              candidate_clip: torch.Tensor,
                              candidate_face: torch.Tensor,
                              candidate_body: torch.Tensor,
                              candidate_text: torch.Tensor) -> torch.Tensor:
        """
        Compute retrieval score between target embedding and candidate item.
        
        Args:
            target_embedding: Generated target item embedding
            candidate_clip: CLIP embedding of candidate item
            candidate_face: Face embedding of candidate item
            candidate_body: Body embedding of candidate item
            candidate_text: Text embedding of candidate item
            
        Returns:
            Retrieval compatibility score
        """
        # Get gated features for candidate
        clip_gate = self.clip_gate(candidate_clip)
        face_gate = self.face_gate(candidate_face)
        body_gate = self.body_gate(candidate_body)
        text_gate = self.text_gate(candidate_text)
        
        # Transform candidate features
        clip_features = self.clip_transform(candidate_clip)
        face_features = self.face_transform(candidate_face)
        body_features = self.body_transform(candidate_body)
        text_features = self.text_transform(candidate_text)
        
        # Apply gates
        clip_gated = clip_features * clip_gate
        face_gated = face_features * face_gate
        body_gated = body_features * body_gate
        text_gated = text_features * text_gate
        
        # Combine features
        candidate_features = torch.cat([
            clip_gated,
            face_gated,
            body_gated,
            text_gated
        ], dim=-1)
        
        # Get candidate representation
        candidate_repr = self.fusion_layer(candidate_features)
        
        # Compute compatibility score
        score = F.cosine_similarity(target_embedding, candidate_repr, dim=-1)
        
        return score
import math

class MultiModalGatedFusion(nn.Module):
    """
    Advanced gated fusion for CLIP, Face, and Body embeddings
    Implements multiple fusion strategies with learnable gating
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_fusion_weights = None
        self.last_attention_pattern = None
    
    def __init__(self, clip_dim=512, face_dim=512, body_dim=512, hidden_dim=512, fusion_type="adaptive"):
        super().__init__()
        
        self.fusion_type = fusion_type
        self.hidden_dim = hidden_dim
        
        # Input projections
        self.clip_proj = nn.Linear(clip_dim, hidden_dim)
        self.face_proj = nn.Linear(face_dim, hidden_dim)
        self.body_proj = nn.Linear(body_dim, hidden_dim)
        
        # Feature normalization
        self.clip_norm = nn.LayerNorm(hidden_dim)
        self.face_norm = nn.LayerNorm(hidden_dim)
        self.body_norm = nn.LayerNorm(hidden_dim)
        
        if fusion_type == "gated":
            self._init_gated_fusion()
        elif fusion_type == "attention":
            self._init_attention_fusion()
        elif fusion_type == "adaptive":
            self._init_adaptive_fusion()
        elif fusion_type == "transformer":
            self._init_transformer_fusion()
        else:
            raise ValueError(f"Unknown fusion type: {fusion_type}")
    
    def _init_gated_fusion(self):
        """Initialize gated fusion components"""
        # Individual gates for each modality
        self.clip_gate = self._create_gate_network(self.hidden_dim)
        self.face_gate = self._create_gate_network(self.hidden_dim)
        self.body_gate = self._create_gate_network(self.hidden_dim)
        
        # Cross-modal gates (how much each modality influences others)
        self.cross_gate = nn.Sequential(
            nn.Linear(self.hidden_dim * 3, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 3),
            nn.Softmax(dim=-1)
        )
        
        # Final fusion
        self.fusion_net = nn.Sequential(
            nn.Linear(self.hidden_dim * 3, self.hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim)
        )
    
    def _init_attention_fusion(self):
        """Initialize attention-based fusion"""
        # Multi-head attention for fusion
        self.multimodal_attention = nn.MultiheadAttention(
            embed_dim=self.hidden_dim,
            num_heads=8,
            batch_first=True
        )
        
        # Learnable query for fusion
        self.fusion_query = nn.Parameter(torch.randn(1, 1, self.hidden_dim))
        
        # Output projection
        self.output_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
    
    def _init_adaptive_fusion(self):
        """Initialize adaptive fusion with quality assessment"""
        # Quality assessment networks
        self.clip_quality = self._create_quality_network(self.hidden_dim)
        self.face_quality = self._create_quality_network(self.hidden_dim)
        self.body_quality = self._create_quality_network(self.hidden_dim)
        
        # Adaptive weight calculation
        self.weight_net = nn.Sequential(
            nn.Linear(3, 64),  # 3 quality scores
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 3),
            nn.Softmax(dim=-1)
        )
        
        # Feature interaction networks
        self.clip_face_interaction = self._create_interaction_network()
        self.clip_body_interaction = self._create_interaction_network()
        self.face_body_interaction = self._create_interaction_network()
        
        # Final fusion
        self.adaptive_fusion = nn.Sequential(
            nn.Linear(self.hidden_dim * 6, self.hidden_dim * 2),  # 3 original + 3 interactions
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim)
        )
    
    def _init_transformer_fusion(self):
        """Initialize transformer-based fusion"""
        # Fusion transformer
        encoder_layer = TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=8,
            dim_feedforward=self.hidden_dim * 2,
            dropout=0.1,
            batch_first=True
        )
        self.fusion_transformer = TransformerEncoder(encoder_layer, num_layers=2)
        
        # Modality embeddings
        self.modality_embeddings = nn.Embedding(3, self.hidden_dim)  # CLIP, Face, Body
        
        # Final pooling
        self.pooling = nn.AdaptiveAvgPool1d(1)
    
    def _create_gate_network(self, dim):
        """Create a gating network"""
        return nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.ReLU(),
            nn.Linear(dim // 2, dim),
            nn.Sigmoid()
        )
    
    def _create_quality_network(self, dim):
        """Create a quality assessment network"""
        return nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.ReLU(),
            nn.Linear(dim // 4, 1),
            nn.Sigmoid()
        )
    
    def _create_interaction_network(self):
        """Create interaction network between modalities"""
        return nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.Tanh()
        )
    
    def forward(self, clip_features, face_features, body_features):
        """
        Forward pass through fusion mechanism
        Args:
            clip_features: [batch_size, (num_items), clip_dim]
            face_features: [batch_size, (num_items), face_dim]  
            body_features: [batch_size, (num_items), body_dim]
        Returns:
            fused_features: [batch_size, (num_items), hidden_dim]
        """
        # Handle both 2D and 3D inputs
        if len(clip_features.shape) == 2:
            clip_features = clip_features.unsqueeze(1)
            face_features = face_features.unsqueeze(1)
            body_features = body_features.unsqueeze(1)
            squeeze_output = True
        else:
            squeeze_output = False
            
        batch_size, num_items, _ = clip_features.shape
        
        # Project and normalize features
        clip_proj = self.clip_norm(self.clip_proj(clip_features))
        face_proj = self.face_norm(self.face_proj(face_features))
        body_proj = self.body_norm(self.body_proj(body_features))
        
        if self.fusion_type == "gated":
            result = self._gated_fusion_forward(clip_proj, face_proj, body_proj)
        elif self.fusion_type == "attention":
            result = self._attention_fusion_forward(clip_proj, face_proj, body_proj)
        elif self.fusion_type == "adaptive":
            result = self._adaptive_fusion_forward(clip_proj, face_proj, body_proj)
        elif self.fusion_type == "transformer":
            result = self._transformer_fusion_forward(clip_proj, face_proj, body_proj)
        
        # Squeeze back to 2D if input was 2D
        if squeeze_output:
            result = result.squeeze(1)
            
        return result
    
    def _gated_fusion_forward(self, clip_proj, face_proj, body_proj):
        """Gated fusion forward pass"""
        # Apply individual gates
        clip_gated = clip_proj * self.clip_gate(clip_proj)
        face_gated = face_proj * self.face_gate(face_proj)
        body_gated = body_proj * self.body_gate(body_proj)
        
        # Cross-modal gating
        all_features = torch.cat([clip_gated, face_gated, body_gated], dim=-1)
        cross_weights = self.cross_gate(all_features)  # [batch_size, num_items, 3]
        
        # Store fusion weights for analysis
        self.last_fusion_weights = cross_weights.mean(dim=(0, 1)).detach()
        
        # Apply cross-modal weights
        clip_final = clip_gated * cross_weights[:, :, 0:1]
        face_final = face_gated * cross_weights[:, :, 1:2]
        body_final = body_gated * cross_weights[:, :, 2:3]
        
        # Final fusion
        fused = torch.cat([clip_final, face_final, body_final], dim=-1)
        return self.fusion_net(fused)
    
    def _attention_fusion_forward(self, clip_proj, face_proj, body_proj):
        """Attention-based fusion forward pass"""
        batch_size, num_items = clip_proj.shape[:2]
        
        # Stack all modalities
        all_modalities = torch.stack([clip_proj, face_proj, body_proj], dim=2)  # [B, N, 3, H]
        all_modalities = all_modalities.reshape(batch_size * num_items, 3, self.hidden_dim)
        
        # Expand fusion query
        query = self.fusion_query.expand(batch_size * num_items, -1, -1)
        
        # Apply attention
        fused, attention_weights = self.multimodal_attention(query, all_modalities, all_modalities)
        
        # Store attention pattern for analysis
        self.last_attention_pattern = attention_weights.mean(dim=0).detach()
        # Store fusion weights (attention weights across modalities)
        self.last_fusion_weights = attention_weights.mean(dim=(0, 1)).detach()
        
        # Reshape back
        fused = fused.reshape(batch_size, num_items, self.hidden_dim)
        
        return self.output_proj(fused)
    
    def _adaptive_fusion_forward(self, clip_proj, face_proj, body_proj):
        """Adaptive fusion forward pass"""
        # Assess quality of each modality
        clip_quality = self.clip_quality(clip_proj.mean(dim=1))  # [B, 1]
        face_quality = self.face_quality(face_proj.mean(dim=1))  # [B, 1]
        body_quality = self.body_quality(body_proj.mean(dim=1))  # [B, 1]
        
        # Calculate adaptive weights
        quality_scores = torch.cat([clip_quality, face_quality, body_quality], dim=1)
        weights = self.weight_net(quality_scores)  # [B, 3]
        
        # Store fusion weights for analysis
        self.last_fusion_weights = weights.mean(dim=0).detach()
        
        # Apply weights
        clip_weighted = clip_proj * weights[:, 0:1].unsqueeze(1)
        face_weighted = face_proj * weights[:, 1:2].unsqueeze(1)
        body_weighted = body_proj * weights[:, 2:3].unsqueeze(1)
        
        # Calculate interactions
        clip_face_int = self.clip_face_interaction(torch.cat([clip_weighted, face_weighted], dim=-1))
        clip_body_int = self.clip_body_interaction(torch.cat([clip_weighted, body_weighted], dim=-1))
        face_body_int = self.face_body_interaction(torch.cat([face_weighted, body_weighted], dim=-1))
        
        # Combine all features
        all_features = torch.cat([
            clip_weighted, face_weighted, body_weighted,
            clip_face_int, clip_body_int, face_body_int
        ], dim=-1)
        
        return self.adaptive_fusion(all_features)
    
    def _transformer_fusion_forward(self, clip_proj, face_proj, body_proj):
        """Transformer-based fusion forward pass"""
        batch_size, num_items = clip_proj.shape[:2]
        
        # Add modality embeddings
        modality_embs = self.modality_embeddings(torch.arange(3, device=clip_proj.device))
        
        clip_with_emb = clip_proj + modality_embs[0]
        face_with_emb = face_proj + modality_embs[1]
        body_with_emb = body_proj + modality_embs[2]
        
        # Stack and reshape for transformer
        all_modalities = torch.stack([clip_with_emb, face_with_emb, body_with_emb], dim=2)
        all_modalities = all_modalities.reshape(batch_size * num_items, 3, self.hidden_dim)
        
        # Apply fusion transformer
        fused = self.fusion_transformer(all_modalities)
        
        # Pool across modalities
        fused = fused.permute(0, 2, 1)  # [B*N, H, 3]
        fused = self.pooling(fused).squeeze(-1)  # [B*N, H]
        
        # Reshape back
        return fused.reshape(batch_size, num_items, self.hidden_dim)


class EnhancedOutfitTransformerWithGatedFusion(nn.Module):
    """
    Enhanced Outfit Transformer with advanced gated fusion mechanisms
    """
    
    def __init__(self, 
                 clip_dim=512,
                 face_dim=512, 
                 body_dim=512,
                 hidden_dim=512,
                 num_layers=4,
                 num_heads=8,
                 dropout=0.1,
                 max_items=8,
                 num_classes=2,
                 fusion_type="adaptive"):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.max_items = max_items
        
        # Advanced gated fusion
        self.fusion_module = MultiModalGatedFusion(
            clip_dim=clip_dim,
            face_dim=face_dim,
            body_dim=body_dim,
            hidden_dim=hidden_dim,
            fusion_type=fusion_type
        )
        
        # Positional encoding
        self.positional_encoding = nn.Parameter(torch.randn(1, max_items, hidden_dim))
        
        # Main transformer
        encoder_layer = TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='relu',
            batch_first=True
        )
        self.transformer = TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Classification head
        self.classification_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
    
    def forward(self, item_embeddings, face_embeddings, body_embeddings, attention_mask=None):
        """
        Forward pass with enhanced gated fusion
        """
        # Handle both 2D (batch_size, embedding_dim) and 3D (batch_size, num_items, embedding_dim) inputs
        if len(item_embeddings.shape) == 2:
            # Add sequence dimension for 2D inputs
            item_embeddings = item_embeddings.unsqueeze(1)  # (batch_size, 1, embedding_dim)
            face_embeddings = face_embeddings.unsqueeze(1)
            body_embeddings = body_embeddings.unsqueeze(1)
            squeeze_output = True
        else:
            squeeze_output = False
            
        batch_size, num_items, _ = item_embeddings.shape
        
        # Apply advanced fusion
        fused_features = self.fusion_module(item_embeddings, face_embeddings, body_embeddings)
        
        # Add positional encoding
        fused_features = fused_features + self.positional_encoding[:, :num_items, :]
        
        # Apply transformer
        if attention_mask is None:
            attention_mask = torch.ones(batch_size, num_items, dtype=torch.bool, device=fused_features.device)
        
        transformed = self.transformer(fused_features, src_key_padding_mask=~attention_mask)
        
        # Global pooling and classification
        if squeeze_output:
            # For 2D inputs, squeeze back to 2D
            outfit_embedding = transformed.squeeze(1)
        else:
            outfit_embedding = transformed.mean(dim=1)
            
        logits = self.classification_head(outfit_embedding)
        
        return logits


# Factory function for easy model creation
    def get_modality_weights(self):
        """Return the last computed modality weights"""
        if self.last_fusion_weights is not None:
            return self.last_fusion_weights.cpu().numpy()
        return None
        
    def get_attention_pattern(self):
        """Return the last computed attention pattern"""
        if self.last_attention_pattern is not None:
            return self.last_attention_pattern.cpu().numpy()
        return None

def create_enhanced_gated_model(fusion_type="adaptive", **kwargs):
    """
    Create enhanced model with specified fusion type
    
    Args:
        fusion_type: "gated", "attention", "adaptive", or "transformer"
    """
    return EnhancedOutfitTransformerWithGatedFusion(fusion_type=fusion_type, **kwargs)
