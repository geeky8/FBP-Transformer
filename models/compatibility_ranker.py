import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
import numpy as np

class CompatibilityRanker:
    def __init__(self, gated_fusion_model):
        self.model = gated_fusion_model
        self.model.eval()  # Set to evaluation mode
        
    def compute_compatibility_scores(self, 
                                  query_item_clip: torch.Tensor,
                                  query_item_face: torch.Tensor,
                                  query_item_body: torch.Tensor,
                                  query_item_text: torch.Tensor,
                                  candidate_items: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]) -> List[float]:
        """
        Compute compatibility scores between a query item and candidate items based on the Outfit Transformer architecture.
        
        Args:
            query_item_clip: CLIP embedding of the query item (Eimg)
            query_item_face: Face embedding from MediaPipe face mesh
            query_item_body: Body embedding from MediaPipe pose
            query_item_text: Text embedding of item description (Etext)
            candidate_items: List of (clip_emb, face_emb, body_emb, text_emb) tuples for candidate items
            
        Returns:
            List of compatibility scores in [0,1] where 1 indicates perfect compatibility
        """
        scores = []
        
        with torch.no_grad():
            # Process each candidate item
            for cand_clip, cand_face, cand_body, cand_text in candidate_items:
                # Create outfit feature vectors by concatenating embeddings
                query_features = torch.cat([
                    query_item_clip,  # Image features from CLIP
                    query_item_face,  # Face mesh features 
                    query_item_body,  # Pose features
                    query_item_text   # Text description features
                ], dim=-1)
                
                cand_features = torch.cat([
                    cand_clip,
                    cand_face, 
                    cand_body,
                    cand_text
                ], dim=-1)
                
                # Split features back into modalities for the model
                # Each modality pair consists of [query_feature, candidate_feature]
                clip_features = torch.stack([query_item_clip, cand_clip])
                face_features = torch.stack([query_item_face, cand_face])
                body_features = torch.stack([query_item_body, cand_body])
                text_features = torch.stack([query_item_text, cand_text])
                
                # Pass through model
                score = self.model(clip_features, face_features, body_features, text_features)
                scores.append(score.item())
        
        return scores
    
    def rank_compatible_items(self,
                            query_item_clip: torch.Tensor,
                            query_item_face: torch.Tensor,
                            query_item_body: torch.Tensor,
                            query_item_text: torch.Tensor,
                            candidate_items: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
                            candidate_metadata: List[dict] = None) -> List[Tuple[int, float]]:
        """
        Rank candidate items by compatibility with query item using the Outfit Transformer architecture.
        
        Args:
            query_item_clip: CLIP embedding of the query item (Eimg)
            query_item_face: Face embedding from MediaPipe face mesh
            query_item_body: Body embedding from MediaPipe pose
            query_item_text: Text embedding of item description (Etext)
            candidate_items: List of (clip_emb, face_emb, body_emb, text_emb) tuples for candidate items
            candidate_metadata: Optional list of metadata dicts for candidates
            
        Returns:
            List of (candidate_index, compatibility_score) tuples, sorted by decreasing compatibility
        """
        # Compute compatibility scores
        compatibility_scores = self.compute_compatibility_scores(
            query_item_clip, query_item_face, query_item_body, candidate_items
        )
        
        # Create index-score pairs
        ranked_pairs = list(enumerate(compatibility_scores))
        
        # Sort by decreasing compatibility score
        ranked_pairs.sort(key=lambda x: x[1], reverse=True)
        
        return ranked_pairs
    
    def get_top_k_compatible_items(self,
                                 query_item_clip: torch.Tensor,
                                 query_item_face: torch.Tensor,
                                 query_item_body: torch.Tensor,
                                 query_item_text: torch.Tensor,
                                 candidate_items: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
                                 k: int = 5,
                                 threshold: float = 0.5) -> List[Tuple[int, float]]:
        """
        Get top-k most compatible items that meet minimum compatibility threshold using the Outfit Transformer architecture.
        
        Args:
            query_item_clip: CLIP embedding of the query item (Eimg)
            query_item_face: Face embedding from MediaPipe face mesh
            query_item_body: Body embedding from MediaPipe pose
            query_item_text: Text embedding of item description (Etext)
            candidate_items: List of (clip_emb, face_emb, body_emb, text_emb) tuples for candidate items
            k: Number of top items to return
            threshold: Minimum compatibility score threshold
            
        Returns:
            List of (candidate_index, compatibility_score) tuples for top-k compatible items
        """
        # Get ranked items
        ranked_items = self.rank_compatible_items(
            query_item_clip, query_item_face, query_item_body, candidate_items
        )
        
        # Filter by threshold and take top k
        filtered_items = [(idx, score) for idx, score in ranked_items if score >= threshold]
        return filtered_items[:k]
    
    def explain_compatibility(self,
                            query_item_clip: torch.Tensor,
                            candidate_clip: torch.Tensor,
                            query_item_face: torch.Tensor = None,
                            candidate_face: torch.Tensor = None,
                            query_item_body: torch.Tensor = None,
                            candidate_body: torch.Tensor = None) -> dict:
        """
        Explain compatibility score between query and candidate item by analyzing gate activations.
        
        Args:
            query_item_clip: CLIP embedding of query item
            candidate_clip: CLIP embedding of candidate item
            query_item_face: Optional face embedding of query item
            candidate_face: Optional face embedding of candidate item
            query_item_body: Optional body embedding of query item
            candidate_body: Optional body embedding of candidate item
            
        Returns:
            Dict with compatibility explanation including:
            - Overall compatibility score
            - Gate activation values showing importance of each modality
            - Contribution of each modality to final score
        """
        with torch.no_grad():
            # Create pair embeddings
            pair_clip = torch.stack([query_item_clip, candidate_clip])
            
            # Use zero tensors if face/body embeddings not provided
            pair_face = torch.stack([query_item_face, candidate_face]) if query_item_face is not None else torch.zeros_like(pair_clip)
            pair_body = torch.stack([query_item_body, candidate_body]) if query_item_body is not None else torch.zeros_like(pair_clip)
            text_emb = torch.zeros_like(pair_clip)
            
            # Get compatibility score
            score = self.model(pair_clip, pair_face, pair_body, text_emb)
            
            # Get gate activations from model's internal state
            gates = self.model.get_gate_activations()
            
            explanation = {
                'compatibility_score': score.item(),
                'modality_importance': gates
            }
            
            return explanation
