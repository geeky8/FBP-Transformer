import graphviz
from pathlib import Path

def create_complementary_retrieval_comparison():
    """Create comparison diagrams between original transformer and our gated fusion approach for complementary item retrieval"""
    
    # Create results directory
    Path('results/figures/comparison').mkdir(parents=True, exist_ok=True)
    
    # 1. Original Transformer Approach
    orig = graphviz.Digraph('original_retrieval')
    orig.attr(rankdir='TB')
    orig.attr(label='\nOriginal Transformer Approach for Complementary Item Retrieval\n', fontsize='20')
    
    # Create clusters
    with orig.subgraph(name='cluster_0') as c:
        c.attr(label='Partial Outfit', style='rounded')
        c.node('item1', 'Item 1\nEimg || Etext', shape='box')
        c.node('item2', 'Item 2\nEimg || Etext', shape='box')
        c.node('item3', 'Item 3\nEimg || Etext', shape='box')
    
    with orig.subgraph(name='cluster_1') as c:
        c.attr(label='Target Specification', style='rounded')
        c.node('target_spec', 'Empty Image\n+ Description', shape='box')
    
    # Transformer components
    orig.node('transformer', 'Transformer\nEncoder', shape='box')
    orig.node('target_token', 'Target Item\nToken', shape='diamond')
    orig.node('mlp', 'MLP', shape='box')
    orig.node('embedding', 'Target Item\nEmbedding', shape='oval')
    orig.node('knn', 'KNN Search', shape='box')
    orig.node('results', 'Retrieved\nItems', shape='oval')
    
    # Add edges
    for item in ['item1', 'item2', 'item3', 'target_spec']:
        orig.edge(item, 'transformer')
    orig.edge('target_token', 'transformer')
    orig.edge('transformer', 'mlp')
    orig.edge('mlp', 'embedding')
    orig.edge('embedding', 'knn')
    orig.edge('knn', 'results')
    
    # Save original approach diagram
    orig.render('results/figures/comparison/original_retrieval', format='png', cleanup=True)
    
    # 2. Our Gated Fusion Approach
    ours = graphviz.Digraph('gated_fusion_retrieval')
    ours.attr(rankdir='TB')
    ours.attr(label='\nOur Gated Fusion Approach for Complementary Item Retrieval\n', fontsize='20')
    
    # Create clusters
    with ours.subgraph(name='cluster_0') as c:
        c.attr(label='Partial Outfit Items', style='rounded')
        for i in range(3):
            c.node(f'clip{i}', 'CLIP\nFeatures', shape='box')
            c.node(f'face{i}', 'Face\nFeatures', shape='box')
            c.node(f'body{i}', 'Body\nFeatures', shape='box')
    
    with ours.subgraph(name='cluster_1') as c:
        c.attr(label='Target Specification', style='rounded')
        c.node('target_desc', 'Target\nDescription', shape='box')
        c.node('empty_clip', 'Empty CLIP', shape='box')
        c.node('empty_face', 'Empty Face', shape='box')
        c.node('empty_body', 'Empty Body', shape='box')
    
    # Gating mechanism
    ours.node('clip_gate', 'CLIP Gate', shape='diamond')
    ours.node('face_gate', 'Face Gate', shape='diamond')
    ours.node('body_gate', 'Body Gate', shape='diamond')
    ours.node('text_gate', 'Text Gate', shape='diamond')
    
    # Feature processing
    ours.node('fusion', 'Feature\nFusion', shape='box')
    ours.node('target_emb', 'Target Item\nEmbedding', shape='oval')
    ours.node('knn', 'KNN Search', shape='box')
    ours.node('results', 'Retrieved\nItems', shape='oval')
    
    # Add edges for partial outfit
    for i in range(3):
        ours.edge(f'clip{i}', 'clip_gate')
        ours.edge(f'face{i}', 'face_gate')
        ours.edge(f'body{i}', 'body_gate')
    
    # Add edges for target spec
    ours.edge('target_desc', 'text_gate')
    ours.edge('empty_clip', 'clip_gate')
    ours.edge('empty_face', 'face_gate')
    ours.edge('empty_body', 'body_gate')
    
    # Add edges for fusion and retrieval
    for gate in ['clip_gate', 'face_gate', 'body_gate', 'text_gate']:
        ours.edge(gate, 'fusion')
    
    ours.edge('fusion', 'target_emb')
    ours.edge('target_emb', 'knn')
    ours.edge('knn', 'results')
    
    # Save our approach diagram
    ours.render('results/figures/comparison/gated_fusion_retrieval', format='png', cleanup=True)
    
    print("\nArchitecture comparison diagrams generated:")
    print("1. Original transformer approach: results/figures/comparison/original_retrieval.png")
    print("2. Our gated fusion approach: results/figures/comparison/gated_fusion_retrieval.png")
    
    print("\nKey differences in complementary item retrieval:")
    print("1. Feature Processing:")
    print("   - Original: Uses transformer encoder with target token")
    print("   - Ours: Uses gated fusion with modality-specific gates")
    
    print("\n2. Target Specification:")
    print("   - Original: Combines empty image with text description")
    print("   - Ours: Uses empty embeddings for visual modalities with text description")
    
    print("\n3. Feature Integration:")
    print("   - Original: Self-attention in transformer captures relationships")
    print("   - Ours: Gated fusion learns importance of each modality")
    
    print("\n4. Computational Efficiency:")
    print("   - Original: O(n^2) complexity from transformer self-attention")
    print("   - Ours: O(n) complexity from direct feature fusion")

if __name__ == '__main__':
    create_complementary_retrieval_comparison()
