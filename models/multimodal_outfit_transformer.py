import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from sentence_transformers import SentenceTransformer
import math

class MultiModalOutfitTransformer(nn.Module):
    """
    FBP-Transformer with full multimodal integration:
    - CLIP visual embeddings (512D)
    - SentenceBERT text descriptions (384D -> 512D)
    - Face embeddings (512D)
    - Body shape embeddings (8D -> 512D)
    
    Key features:
    1. Four-modality gated fusion
    2. Item-level visual+text concatenation (as per original OutfitTransformer)
    3. Cross-attention between item features and biometric features
    4. Quality-aware training with auxiliary losses
    """
    def __init__(self, 
                 clip_dim=512, 
                 text_dim=384,  # SentenceBERT default
                 face_dim=512,
                 body_dim=8,    # Original body measurements
                 hidden_dim=512, 
                 num_layers=4, 
                 num_heads=8, 
                 dropout=0.1,
                 max_items=8,
                 num_classes=2,
                 use_pretrained_text=True):  # Default to True for text integration
        super(MultiModalOutfitTransformer, self).__init__()
        
        self.clip_dim = clip_dim
        self.text_dim = text_dim
        self.face_dim = face_dim
        self.body_dim = body_dim
        self.hidden_dim = hidden_dim
        self.max_items = max_items
        self.num_classes = num_classes
        self.use_pretrained_text = use_pretrained_text
        
        # Text encoder (SentenceBERT) - ALWAYS ENABLE for proper comparison
        self.text_encoder = SentenceTransformer('all-MiniLM-L6-v2')  # 384D output
        # Freeze text encoder during training to focus on fusion learning
        for param in self.text_encoder.parameters():
            param.requires_grad = False
        
        # Modality projections to unified hidden space
        self.clip_projection = nn.Linear(clip_dim, hidden_dim)  # 512 -> 512
        self.text_projection = nn.Linear(text_dim, hidden_dim)  # 384 -> 512
        self.face_projection = nn.Linear(face_dim, hidden_dim)  # 512 -> 512  
        self.body_projection = nn.Linear(body_dim, hidden_dim)  # 8 -> 512
        
        # Feature normalization
        self.clip_norm = nn.LayerNorm(hidden_dim)
        self.text_norm = nn.LayerNorm(hidden_dim)
        self.face_norm = nn.LayerNorm(hidden_dim)
        self.body_norm = nn.LayerNorm(hidden_dim)
        
        # Item-level fusion (Visual + Text -> 1024D -> 512D)
        # Following original OutfitTransformer approach
        self.item_fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # 1024 -> 512
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Gated fusion for biometric features
        self.face_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, hidden_dim),
            nn.Sigmoid()
        )
        
        self.body_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.ReLU(),
            nn.Linear(hidden_dim // 4, hidden_dim),
            nn.Sigmoid()
        )
        
        # Cross-attention: Item features attend to biometric features
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True,
            dropout=dropout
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
        
        # Output classification head
        self.classification_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        
        # Auxiliary loss components
        self.face_auxiliary = nn.Linear(hidden_dim, num_classes)
        self.body_auxiliary = nn.Linear(hidden_dim, num_classes)
        
        # Learnable scaling parameter for residual connection
        self.residual_scale = nn.Parameter(torch.tensor(0.1))
        
    def encode_text_descriptions(self, text_descriptions, target_items=None):
        """
        Encode text descriptions using SentenceBERT
        Args:
            text_descriptions: List of lists of strings [batch_size][num_items]
                              e.g., [["red dress", "black shoes"], ["blue top", "jeans"]]
            target_items: Target number of items (uses self.max_items if None)
        Returns:
            text_embeddings: [batch_size, target_items, text_dim]
        """
        # Get target number of items
        if target_items is None:
            target_items = self.max_items
            
        batch_embeddings = []
        for outfit_descriptions in text_descriptions:
            item_embeddings = []
            for desc in outfit_descriptions:
                if desc is None or desc == "":
                    # Handle missing descriptions with zero embedding
                    emb = torch.zeros(self.text_dim)
                else:
                    emb = torch.tensor(self.text_encoder.encode(desc))
                item_embeddings.append(emb)
            
            # Pad or truncate to target_items
            while len(item_embeddings) < target_items:
                item_embeddings.append(torch.zeros(self.text_dim))
            item_embeddings = item_embeddings[:target_items]
            
            batch_embeddings.append(torch.stack(item_embeddings))
        
        return torch.stack(batch_embeddings).to(next(self.parameters()).device)
    
    def forward(self, item_embeddings, face_embeddings, body_embeddings, 
                text_descriptions=None, text_embeddings=None, attention_mask=None):
        """
        Forward pass with four-modality fusion
        Args:
            item_embeddings: [batch_size, num_items, clip_dim] - CLIP visual embeddings
            face_embeddings: [batch_size, num_items, face_dim] - Face embeddings per item
            body_embeddings: [batch_size, num_items, body_dim] - Body embeddings per item
            text_descriptions: List of lists of strings (optional)
            text_embeddings: [batch_size, num_items, text_dim] - Pre-computed text embeddings (optional)
            attention_mask: [batch_size, num_items] - Mask for valid items
        Returns:
            logits: [batch_size, num_classes] - Compatibility scores
            outfit_embedding: [batch_size, hidden_dim] - Global outfit representation
            auxiliary_outputs: Dict with auxiliary outputs and attention weights
        """
        batch_size, num_items, _ = item_embeddings.shape
        device = item_embeddings.device
        
        # Handle text embeddings
        if text_embeddings is None:
            if text_descriptions is not None:
                text_embeddings = self.encode_text_descriptions(text_descriptions, target_items=num_items)
            else:
                # Use zero embeddings if no text available
                text_embeddings = torch.zeros(batch_size, num_items, self.text_dim, device=device)
        
        # Project all modalities to hidden space
        x_clip = self.clip_norm(self.clip_projection(item_embeddings))  # [B, N, H]
        x_text = self.text_norm(self.text_projection(text_embeddings))  # [B, N, H]
        x_face = self.face_norm(self.face_projection(face_embeddings))  # [B, N, H]
        x_body = self.body_norm(self.body_projection(body_embeddings))  # [B, N, H]
        
        # Item-level fusion: Visual + Text (following OutfitTransformer)
        x_item_concat = torch.cat([x_clip, x_text], dim=-1)  # [B, N, 2*H]
        x_item_fused = self.item_fusion(x_item_concat)  # [B, N, H]
        
        # Gated biometric features
        face_gate = self.face_gate(x_face)
        body_gate = self.body_gate(x_body)
        
        x_face_gated = x_face * face_gate
        x_body_gated = x_body * body_gate
        
        # Combine biometric features
        x_biometric = x_face_gated + x_body_gated  # [B, N, H]
        
        # Cross-attention: Item features attend to biometric features
        if attention_mask is None:
            attention_mask = torch.ones(batch_size, num_items, dtype=torch.bool, device=device)
        
        attended_features, attention_weights = self.cross_attention(
            query=x_item_fused,
            key=x_biometric,
            value=x_biometric,
            key_padding_mask=~attention_mask
        )
        
        # Residual connection with learnable scaling
        x_fused = x_item_fused + self.residual_scale * attended_features
        
        # Add positional encoding
        x_fused = x_fused + self.positional_encoding[:, :num_items, :]
        
        # Apply transformer
        x_transformed = self.transformer(x_fused, src_key_padding_mask=~attention_mask)
        
        # Global outfit representation (mean pooling over valid items)
        if attention_mask is not None:
            # Mask invalid positions before pooling
            x_masked = x_transformed * attention_mask.unsqueeze(-1).float()
            outfit_embedding = x_masked.sum(dim=1) / attention_mask.sum(dim=1, keepdim=True).float()
        else:
            outfit_embedding = x_transformed.mean(dim=1)
        
        # Main compatibility prediction
        logits = self.classification_head(outfit_embedding)
        
        # Auxiliary outputs for multi-task learning
        face_auxiliary = self.face_auxiliary(x_face_gated.mean(dim=1))
        body_auxiliary = self.body_auxiliary(x_body_gated.mean(dim=1))
        
        auxiliary_outputs = {
            "face_auxiliary": face_auxiliary,
            "body_auxiliary": body_auxiliary,
            "face_gate": face_gate.mean(),
            "body_gate": body_gate.mean(),
            "attention_weights": attention_weights,
            "residual_scale": self.residual_scale.item(),
            "text_contribution": torch.norm(x_text, dim=-1).mean().item(),
            "biometric_contribution": torch.norm(x_biometric, dim=-1).mean().item()
        }
        
        return logits, outfit_embedding, auxiliary_outputs

class OriginalOutfitTransformer(nn.Module):
    """
    Original OutfitTransformer baseline with optional text support
    This serves as our baseline for benchmarking
    """
    def __init__(self, 
                 clip_dim=512, 
                 text_dim=384,
                 hidden_dim=512, 
                 num_layers=4, 
                 num_heads=8, 
                 dropout=0.1,
                 max_items=8,
                 num_classes=2,
                 use_text=True):
        super(OriginalOutfitTransformer, self).__init__()
        
        self.clip_dim = clip_dim
        self.text_dim = text_dim
        self.hidden_dim = hidden_dim
        self.max_items = max_items
        self.num_classes = num_classes
        self.use_text = use_text
        
        # Text encoder
        if use_text:
            self.text_encoder = SentenceTransformer('all-MiniLM-L6-v2')
            for param in self.text_encoder.parameters():
                param.requires_grad = False
            
            # Item fusion (Visual + Text)
            self.item_projection = nn.Linear(clip_dim + text_dim, hidden_dim)
        else:
            # Visual only
            self.item_projection = nn.Linear(clip_dim, hidden_dim)
        
        # Positional encoding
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
        
        # Classification head
        self.classification_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes)
        )
    
    def encode_text_descriptions(self, text_descriptions, target_items=None):
        """Same text encoding as multimodal version"""
        if not self.use_text:
            return None
        
        # Get target number of items from the batch if not specified
        if target_items is None:
            target_items = self.max_items
            
        batch_embeddings = []
        for outfit_descriptions in text_descriptions:
            item_embeddings = []
            for desc in outfit_descriptions:
                if desc is None or desc == "":
                    emb = torch.zeros(self.text_dim)
                else:
                    emb = torch.tensor(self.text_encoder.encode(desc))
                item_embeddings.append(emb)
            
            # Pad or truncate to target_items
            while len(item_embeddings) < target_items:
                item_embeddings.append(torch.zeros(self.text_dim))
            item_embeddings = item_embeddings[:target_items]
            
            batch_embeddings.append(torch.stack(item_embeddings))
        
        return torch.stack(batch_embeddings).to(next(self.parameters()).device)
    
    def forward(self, item_embeddings, text_descriptions=None, text_embeddings=None, attention_mask=None):
        """
        Forward pass for original OutfitTransformer
        Args:
            item_embeddings: [batch_size, num_items, clip_dim]
            text_descriptions: List of lists of strings (optional)
            text_embeddings: [batch_size, num_items, text_dim] (optional)
            attention_mask: [batch_size, num_items]
        """
        batch_size, num_items, _ = item_embeddings.shape
        device = item_embeddings.device
        
        if self.use_text:
            # Handle text embeddings
            if text_embeddings is None and text_descriptions is not None:
                text_embeddings = self.encode_text_descriptions(text_descriptions, target_items=num_items)
            elif text_embeddings is None:
                text_embeddings = torch.zeros(batch_size, num_items, self.text_dim, device=device)
            
            # Concatenate visual and text features
            x_input = torch.cat([item_embeddings, text_embeddings], dim=-1)
        else:
            x_input = item_embeddings
        
        # Project to hidden dimension
        x = self.item_projection(x_input)
        
        # Add positional encoding
        x = x + self.positional_encoding[:, :num_items, :]
        
        # Create attention mask
        if attention_mask is None:
            attention_mask = torch.ones(batch_size, num_items, dtype=torch.bool, device=device)
        
        # Apply transformer
        x_transformed = self.transformer(x, src_key_padding_mask=~attention_mask)
        
        # Global representation
        if attention_mask is not None:
            x_masked = x_transformed * attention_mask.unsqueeze(-1).float()
            outfit_embedding = x_masked.sum(dim=1) / attention_mask.sum(dim=1, keepdim=True).float()
        else:
            outfit_embedding = x_transformed.mean(dim=1)
        
        # Classification
        logits = self.classification_head(outfit_embedding)
        
        return logits, outfit_embedding, {}

def create_model(model_type="multimodal", **kwargs):
    """Factory function to create models"""
    if model_type == "multimodal":
        return MultiModalOutfitTransformer(**kwargs)
    elif model_type == "original":
        return OriginalOutfitTransformer(**kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
