import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Dict
import numpy as np

class ComplementaryItemRetriever:
    def __init__(self, gated_fusion_model):
        self.model = gated_fusion_model
        self.model.eval()
    
    def generate_target_embedding(self,
                                partial_outfit_clips: List[torch.Tensor],
                                partial_outfit_faces: List[torch.Tensor],
                                partial_outfit_bodies: List[torch.Tensor],
                                target_description_text: torch.Tensor) -> torch.Tensor:
        """
        Generate target item embedding considering partial outfit compatibility and target description.
        Unlike original transformer that uses outfit token, we use gated fusion of partial outfit features.
        
        Args:
            partial_outfit_clips: List of CLIP embeddings for partial outfit items
            partial_outfit_faces: List of face embeddings for partial outfit items
            partial_outfit_bodies: List of body embeddings for partial outfit items
            target_description_text: Text embedding of target item description
            
        Returns:
            Target item embedding that captures both outfit compatibility and description matching
        """
        with torch.no_grad():
            # Stack partial outfit embeddings
            outfit_clips = torch.stack(partial_outfit_clips)
            outfit_faces = torch.stack(partial_outfit_faces)
            outfit_bodies = torch.stack(partial_outfit_bodies)
            
            # Create empty image embedding for target (following paper's approach)
            target_clip = torch.zeros_like(outfit_clips[0])
            target_face = torch.zeros_like(outfit_faces[0])
            target_body = torch.zeros_like(outfit_bodies[0])
            
            # Generate target embedding through gated fusion
            target_embedding = self.model.generate_target_embedding(
                outfit_clips=outfit_clips,
                outfit_faces=outfit_faces,
                outfit_bodies=outfit_bodies,
                target_clip=target_clip,
                target_face=target_face,
                target_body=target_body,
                target_text=target_description_text
            )
            
            return target_embedding
    
    def compute_retrieval_scores(self,
                               target_embedding: torch.Tensor,
                               candidate_items: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]) -> List[float]:
        """
        Compute retrieval scores between target embedding and candidate items.
        
        Args:
            target_embedding: Generated target item embedding
            candidate_items: List of (clip_emb, face_emb, body_emb, text_emb) tuples for candidates
            
        Returns:
            List of retrieval scores for each candidate item
        """
        scores = []
        
        with torch.no_grad():
            for clip_emb, face_emb, body_emb, text_emb in candidate_items:
                # Compute similarity score
                score = self.model.compute_retrieval_score(
                    target_embedding,
                    clip_emb,
                    face_emb,
                    body_emb,
                    text_emb
                )
                scores.append(score.item())
        
        return scores
    
    def retrieve_complementary_items(self,
                                   partial_outfit_clips: List[torch.Tensor],
                                   partial_outfit_faces: List[torch.Tensor],
                                   partial_outfit_bodies: List[torch.Tensor],
                                   target_description_text: torch.Tensor,
                                   candidate_items: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
                                   k: int = 5) -> List[Tuple[int, float]]:
        """
        Retrieve top-k complementary items that match target description and are compatible with partial outfit.
        
        Args:
            partial_outfit_clips: List of CLIP embeddings for partial outfit items
            partial_outfit_faces: List of face embeddings for partial outfit items
            partial_outfit_bodies: List of body embeddings for partial outfit items
            target_description_text: Text embedding of target item description
            candidate_items: List of (clip_emb, face_emb, body_emb, text_emb) tuples for candidates
            k: Number of items to retrieve
            
        Returns:
            List of (candidate_index, retrieval_score) tuples for top-k items
        """
        # Generate target embedding
        target_embedding = self.generate_target_embedding(
            partial_outfit_clips,
            partial_outfit_faces,
            partial_outfit_bodies,
            target_description_text
        )
        
        # Get retrieval scores
        retrieval_scores = self.compute_retrieval_scores(target_embedding, candidate_items)
        
        # Create index-score pairs
        ranked_pairs = list(enumerate(retrieval_scores))
        
        # Sort by descending score
        ranked_pairs.sort(key=lambda x: x[1], reverse=True)
        
        return ranked_pairs[:k]
    
    def train_with_curriculum(self,
                            outfits: List[Dict],
                            epochs_per_stage: int = 10,
                            batch_size: int = 50,
                            learning_rate: float = 1e-5,
                            margin: float = 2.0,
                            num_negatives: int = 10):
        """
        Train the retriever using curriculum learning with set-wise outfit ranking loss.
        
        Args:
            outfits: List of outfit dictionaries containing items and their embeddings
            epochs_per_stage: Number of epochs for each curriculum stage
            batch_size: Training batch size
            learning_rate: Initial learning rate
            margin: Margin for ranking loss
            num_negatives: Number of negative samples per outfit
        """
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
        
        # Stage 1: Sample negatives from same high-level category
        print("Stage 1: Training with same category negatives...")
        self._train_stage(
            outfits, 
            epochs_per_stage, 
            batch_size,
            optimizer,
            scheduler,
            margin,
            num_negatives,
            use_fine_grained=False
        )
        
        # Stage 2: Sample negatives from fine-grained categories
        print("Stage 2: Training with fine-grained category negatives...")
        self._train_stage(
            outfits,
            epochs_per_stage,
            batch_size,
            optimizer,
            scheduler,
            margin,
            num_negatives,
            use_fine_grained=True
        )
    
    def _train_stage(self,
                    outfits: List[Dict],
                    epochs: int,
                    batch_size: int,
                    optimizer: torch.optim.Optimizer,
                    scheduler: torch.optim.lr_scheduler._LRScheduler,
                    margin: float,
                    num_negatives: int,
                    use_fine_grained: bool):
        """Helper function for training each curriculum stage"""
        
        for epoch in range(epochs):
            total_loss = 0
            num_batches = 0
            
            # Shuffle outfits
            np.random.shuffle(outfits)
            
            for i in range(0, len(outfits), batch_size):
                batch_outfits = outfits[i:i + batch_size]
                
                # Sample positives and negatives
                pos_samples, neg_samples = self._sample_items(
                    batch_outfits,
                    num_negatives,
                    use_fine_grained
                )
                
                # Compute loss
                loss = self._compute_ranking_loss(
                    pos_samples,
                    neg_samples,
                    margin
                )
                
                # Update weights
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
            
            # Update learning rate
            scheduler.step()
            
            avg_loss = total_loss / num_batches
            print(f"Epoch {epoch+1}, Average Loss: {avg_loss:.4f}")
    
    def _compute_ranking_loss(self,
                            pos_samples: torch.Tensor,
                            neg_samples: torch.Tensor,
                            margin: float) -> torch.Tensor:
        """
        Compute set-wise outfit ranking loss combining all-samples loss and hard-negative loss.
        
        Args:
            pos_samples: Positive sample embeddings
            neg_samples: Negative sample embeddings
            margin: Margin for ranking loss
            
        Returns:
            Combined ranking loss
        """
        # Compute distances
        pos_dist = F.pairwise_distance(self.target_embedding, pos_samples)
        neg_dists = F.pairwise_distance(self.target_embedding.unsqueeze(1), neg_samples, p=2)
        
        # All samples loss
        all_loss = (pos_dist.unsqueeze(1) - neg_dists + margin).clamp(min=0).mean()
        
        # Hard negative loss
        hard_neg_dist = neg_dists.min(dim=1)[0]
        hard_loss = (pos_dist - hard_neg_dist + margin).clamp(min=0)
        
        return all_loss + hard_loss
