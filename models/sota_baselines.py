import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import TransformerEncoder, TransformerEncoderLayer
import math

class TypeAwareModel(nn.Module):
    """
    Type-Aware baseline implementation
    Based on: "Type-Aware Fashion Item Recommendation" (CVPR 2019)
    """
    def __init__(self, clip_dim=512, hidden_dim=512, num_classes=2):
        super(TypeAwareModel, self).__init__()
        
        self.clip_dim = clip_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        
        # Feature projection
        self.feature_projection = nn.Linear(clip_dim, hidden_dim)
        
        # Type-aware attention
        self.type_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            batch_first=True
        )
        
        # Compatibility classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        
    def forward(self, item_embeddings, attention_mask=None):
        batch_size, num_items, _ = item_embeddings.shape
        
        # Project features
        x = self.feature_projection(item_embeddings)  # [batch_size, num_items, hidden_dim]
        
        # Type-aware attention
        if attention_mask is not None:
            # Create attention mask for transformer
            src_key_padding_mask = ~attention_mask
        else:
            src_key_padding_mask = None
            
        attended_features, _ = self.type_attention(
            x, x, x, 
            key_padding_mask=src_key_padding_mask
        )
        
        # Global pooling
        if attention_mask is not None:
            # Masked mean pooling
            mask_expanded = attention_mask.unsqueeze(-1).float()
            pooled = (attended_features * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1)
        else:
            pooled = attended_features.mean(dim=1)
        
        # Classification
        logits = self.classifier(pooled)
        
        return logits, pooled

class SCENetModel(nn.Module):
    """
    SCE-Net baseline implementation
    Based on: "SCE-Net: Learning Semantic Compatible Embeddings" (CVPR 2018)
    """
    def __init__(self, clip_dim=512, hidden_dim=512, num_classes=2):
        super(SCENetModel, self).__init__()
        
        self.clip_dim = clip_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        
        # Semantic embedding projection
        self.semantic_projection = nn.Linear(clip_dim, hidden_dim)
        
        # Compatibility embedding projection
        self.compatibility_projection = nn.Linear(clip_dim, hidden_dim)
        
        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        
    def forward(self, item_embeddings, attention_mask=None):
        batch_size, num_items, _ = item_embeddings.shape
        
        # Semantic embeddings
        semantic_features = self.semantic_projection(item_embeddings)
        
        # Compatibility embeddings
        compatibility_features = self.compatibility_projection(item_embeddings)
        
        # Fusion
        combined_features = torch.cat([semantic_features, compatibility_features], dim=-1)
        fused_features = self.fusion(combined_features)
        
        # Global pooling
        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).float()
            pooled = (fused_features * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1)
        else:
            pooled = fused_features.mean(dim=1)
        
        # Classification
        logits = self.classifier(pooled)
        
        return logits, pooled

class CSANetModel(nn.Module):
    """
    CSA-Net baseline implementation
    Based on: "CSA-Net: Cross-Scale Attention Network for Fashion Item Recommendation" (CVPR 2020)
    """
    def __init__(self, clip_dim=512, hidden_dim=512, num_classes=2):
        super(CSANetModel, self).__init__()
        
        self.clip_dim = clip_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        
        # Feature projection
        self.feature_projection = nn.Linear(clip_dim, hidden_dim)
        
        # Cross-scale attention
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            batch_first=True
        )
        
        # Self-attention
        self.self_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            batch_first=True
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        
    def forward(self, item_embeddings, attention_mask=None):
        batch_size, num_items, _ = item_embeddings.shape
        
        # Project features
        x = self.feature_projection(item_embeddings)
        
        # Create attention mask
        if attention_mask is not None:
            src_key_padding_mask = ~attention_mask
        else:
            src_key_padding_mask = None
        
        # Cross-scale attention
        cross_attended, _ = self.cross_attention(
            x, x, x,
            key_padding_mask=src_key_padding_mask
        )
        
        # Self-attention
        self_attended, _ = self.self_attention(
            cross_attended, cross_attended, cross_attended,
            key_padding_mask=src_key_padding_mask
        )
        
        # Global pooling
        if attention_mask is not None:
            mask_expanded = attention_mask.unsqueeze(-1).float()
            pooled = (self_attended * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1)
        else:
            pooled = self_attended.mean(dim=1)
        
        # Classification
        logits = self.classifier(pooled)
        
        return logits, pooled

def create_sota_model(model_type="type_aware", **kwargs):
    """Create SOTA baseline models"""
    if model_type == "type_aware":
        return TypeAwareModel(**kwargs)
    elif model_type == "sce_net":
        return SCENetModel(**kwargs)
    elif model_type == "csa_net":
        return CSANetModel(**kwargs)
    else:
        raise ValueError(f"Unknown SOTA model type: {model_type}") 