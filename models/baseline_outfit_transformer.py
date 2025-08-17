"""
Baseline Outfit Transformer implementation using ResNet-18 features
Implements both Visual-only and Visual+Text variants
"""

import torch
import torch.nn as nn
from torchvision.models import resnet18
from torch.nn import TransformerEncoder, TransformerEncoderLayer

class BaselineOutfitTransformer(nn.Module):
    def __init__(self, 
                 use_text=False,
                 hidden_dim=512,
                 num_layers=4,
                 num_heads=8,
                 dropout=0.1,
                 max_items=8):
        super().__init__()
        
        # ResNet-18 feature extractor
        resnet = resnet18(pretrained=True)
        self.visual_encoder = nn.Sequential(*list(resnet.children())[:-1])
        self.visual_proj = nn.Linear(512, hidden_dim)
        
        # Text embedding projection (if enabled)
        self.use_text = use_text
        if use_text:
            self.text_proj = nn.Linear(768, hidden_dim)  # Assuming BERT embeddings
            self.text_norm = nn.LayerNorm(hidden_dim)
            input_dim = hidden_dim * 2  # Visual + Text
        else:
            input_dim = hidden_dim
            
        # Positional encoding
        self.pos_embedding = nn.Parameter(torch.randn(1, max_items, hidden_dim))
        
        # Transformer encoder
        encoder_layer = TransformerEncoderLayer(
            d_model=input_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output head
        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2)  # Binary compatibility prediction
        )
        
    def forward(self, images, text_embeddings=None, attention_mask=None):
        batch_size = images.shape[0]
        
        # Extract visual features
        visual_features = self.visual_encoder(images)
        visual_features = self.visual_proj(visual_features.view(batch_size, -1))
        
        if self.use_text and text_embeddings is not None:
            # Project and normalize text features
            text_features = self.text_norm(self.text_proj(text_embeddings))
            # Concatenate visual and text features
            features = torch.cat([visual_features, text_features], dim=-1)
        else:
            features = visual_features
            
        # Add positional embeddings
        features = features + self.pos_embedding[:, :features.size(1), :]
        
        # Apply transformer
        if attention_mask is None:
            attention_mask = torch.ones(batch_size, features.size(1), dtype=torch.bool, device=features.device)
        transformed = self.transformer(features, src_key_padding_mask=~attention_mask)
        
        # Global pooling and prediction
        pooled = transformed.mean(dim=1)
        logits = self.fc(pooled)
        
        return logits
