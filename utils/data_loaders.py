import json
import torch
import numpy as np
from pathlib import Path
from typing import List, Dict, Any

def load_test_items(json_path: str) -> List[Dict[str, Any]]:
    """
    Load test items with their embeddings and metadata
    
    Args:
        json_path: Path to JSON file containing test items
        
    Returns:
        List of dictionaries containing item data with embeddings
    """
    if not Path(json_path).exists():
        # If no test data exists, create dummy data for testing
        print(f"No test data found at {json_path}, creating dummy data...")
        return create_dummy_test_data()
    
    with open(json_path, 'r') as f:
        return json.load(f)

def create_dummy_test_data(num_items: int = 10) -> List[Dict[str, Any]]:
    """
    Create dummy test data for demonstration
    
    Args:
        num_items: Number of dummy items to create
        
    Returns:
        List of dictionaries containing dummy item data
    """
    categories = ['shirt', 'pants', 'dress', 'skirt', 'jacket']
    colors = ['red', 'blue', 'green', 'black', 'white']
    
    dummy_items = []
    
    for i in range(num_items):
        category = np.random.choice(categories)
        color = np.random.choice(colors)
        
        # Create random embeddings
        dummy_item = {
            'description': f"A {color} {category}",
            'category': category,
            'color': color,
            'clip_embedding': torch.randn(512).numpy().tolist(),
            'face_embedding': torch.randn(512).numpy().tolist(),
            'body_embedding': torch.randn(512).numpy().tolist(),
            'text_embedding': torch.randn(512).numpy().tolist()
        }
        
        dummy_items.append(dummy_item)
    
    return dummy_items
