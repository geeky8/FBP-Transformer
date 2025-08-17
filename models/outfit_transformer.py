import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import TransformerEncoder, TransformerEncoderLayer
import math

class OutfitTransformer(nn.Module):
    """
    Original Outfit Transformer (CVPR 2023)
    Baseline model with visual and text embeddings
    """
    def __init__(self, 
                 clip_dim=512,
                 text_dim=512, 
                 hidden_dim=512, 
                 num_layers=4, 
                 num_heads=8, 
                 dropout=0.1,
                 max_items=8,
                 num_classes=2):
        super(OutfitTransformer, self).__init__()
        
        self.clip_dim = clip_dim
        self.text_dim = text_dim
        self.hidden_dim = hidden_dim
        self.max_items = max_items
        self.num_classes = num_classes
        
        # Project CLIP embeddings to transformer dimension
        self.clip_projection = nn.Linear(clip_dim, hidden_dim)
        
        # Project text embeddings
        self.text_projection = nn.Linear(text_dim, hidden_dim)
        self.text_norm = nn.LayerNorm(hidden_dim)
        
        # Fusion layer for combining visual and text features
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Positional encoding for items in outfit
        self.positional_encoding = nn.Parameter(torch.randn(1, max_items, hidden_dim))
        
        # Transformer encoder
        encoder_layer = TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation='relu',
            batch_first=True
        )
        self.transformer = TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output layers: classification head
        self.classification_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        
        # Global outfit representation
        self.outfit_pooling = nn.AdaptiveAvgPool1d(1)
        
    def forward(self, item_embeddings, text_embeddings=None, attention_mask=None):
        """
        Forward pass
        Args:
            item_embeddings: [batch_size, num_items, clip_dim] - CLIP embeddings of items
            text_embeddings: [batch_size, num_items, text_dim] - Text embeddings of items (optional)
            attention_mask: [batch_size, num_items] - Mask for valid items
        Returns:
            compatibility_score: [batch_size] - Compatibility score for the outfit
            outfit_embedding: [batch_size, hidden_dim] - Global outfit representation
        """
        batch_size, num_items, _ = item_embeddings.shape
        
        # Project CLIP embeddings
        x_visual = self.clip_projection(item_embeddings)  # [batch_size, num_items, hidden_dim]
        
        # Process text embeddings if provided
        if text_embeddings is not None:
            x_text = self.text_norm(self.text_projection(text_embeddings))
            # Concatenate along feature dimension and apply fusion
            x = torch.cat([x_visual, x_text], dim=-1)  # [batch_size, num_items, hidden_dim*2]
            x = self.fusion(x)  # [batch_size, num_items, hidden_dim]
        else:
            x = x_visual
            
        # Add positional encoding
        x = x + self.positional_encoding[:, :num_items, :]
        
        # Create attention mask if not provided
        if attention_mask is None:
            attention_mask = torch.ones(batch_size, num_items, dtype=torch.bool, device=x.device)
        
        # Apply transformer
        x = self.transformer(x, src_key_padding_mask=~attention_mask)
        
        # Global outfit representation (mean pooling over items)
        outfit_embedding = x.mean(dim=1)  # [batch_size, hidden_dim]
        
        # Compatibility prediction
        logits = self.classification_head(outfit_embedding)  # [batch_size, num_classes]
        
        return logits, outfit_embedding

class OutfitTransformerWithFace(OutfitTransformer):
    """
    FBP-Transformer with face and body embeddings
    Research contribution: Personalization through biometric and body shape embeddings
    """
    def __init__(self, 
                 clip_dim=512, 
                 face_dim=512,  # Now expects 512D face embeddings
                 body_dim=512,  # Updated to 512D body embeddings
                 hidden_dim=512, 
                 num_layers=4, 
                 num_heads=8, 
                 dropout=0.1,
                 max_items=8,
                 num_classes=2):
        super(OutfitTransformerWithFace, self).__init__(
            clip_dim=clip_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            max_items=max_items,
            num_classes=num_classes
        )
        # Face embedding projection
        self.face_projection = nn.Linear(face_dim, hidden_dim)  # 512 -> 512
        # Body embedding projection
        self.body_projection = nn.Linear(body_dim, hidden_dim)
        # FBP-Transformer with face+body fusion
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
    def forward(self, item_embeddings, face_embeddings, body_embeddings, attention_mask=None):
        batch_size, num_items, _ = item_embeddings.shape
        
        # Handle face/body embeddings - they come as [batch_size, num_items, feature_dim]
        # We need to aggregate them to [batch_size, feature_dim] for personalization
        if face_embeddings.dim() == 3:
            # Take mean across items for personalization
            face_embeddings = face_embeddings.mean(dim=1)  # [batch_size, face_dim]
        if body_embeddings.dim() == 3:
            body_embeddings = body_embeddings.mean(dim=1)  # [batch_size, body_dim]
        
        # Project CLIP embeddings
        x = self.clip_projection(item_embeddings)  # [batch_size, num_items, hidden_dim]
        
        # Project face embeddings
        face_projected = self.face_projection(face_embeddings)  # [batch_size, hidden_dim]
        
        # Project body embeddings
        body_projected = self.body_projection(body_embeddings)  # [batch_size, hidden_dim]
        
        # Expand face/body to all items
        face_expanded = face_projected.unsqueeze(1).expand(-1, num_items, -1)
        body_expanded = body_projected.unsqueeze(1).expand(-1, num_items, -1)
        
        # Concatenate all
        x = torch.cat([x, face_expanded, body_expanded], dim=-1)  # [batch_size, num_items, hidden_dim*3]
        x = self.fusion(x)  # [batch_size, num_items, hidden_dim]
        
        # Add positional encoding
        x = x + self.positional_encoding[:, :num_items, :]
        
        if attention_mask is None:
            attention_mask = torch.ones(batch_size, num_items, dtype=torch.bool, device=x.device)
        
        x = self.transformer(x, src_key_padding_mask=~attention_mask)
        outfit_embedding = x.mean(dim=1)
        logits = self.classification_head(outfit_embedding)  # [batch_size, num_classes]
        return logits, outfit_embedding

def create_model(model_type="original", **kwargs):
    num_classes = kwargs.get('num_classes', 2)
    if 'num_classes' in kwargs:
        del kwargs['num_classes']
    if model_type == "original":
        kwargs.pop('face_dim', None)
        kwargs.pop('body_dim', None)
        return OutfitTransformer(num_classes=num_classes, **kwargs)
    elif model_type in ["enhanced", "fbp"]:
        return OutfitTransformerWithFace(num_classes=num_classes, **kwargs)
    elif model_type == "gated":
        from .gated_fusion_transformer import create_enhanced_gated_model
        return create_enhanced_gated_model(fusion_type="adaptive", num_classes=num_classes, **kwargs)
    elif model_type == "improved":
        from .improved_outfit_transformer import create_improved_model
        return create_improved_model(model_type="adaptive", num_classes=num_classes, **kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}") 