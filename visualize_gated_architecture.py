import graphviz
from pathlib import Path

def create_gated_fusion_architecture():
    """Create architectural diagram for our gated fusion approach in paper style"""
    
    # Create results directory
    Path('results/figures').mkdir(parents=True, exist_ok=True)
    
    # Create digraph
    dot = graphviz.Digraph('gated_fusion_architecture')
    dot.attr(rankdir='TB')
    
    # Add header for set-wise outfit ranking loss
    with dot.subgraph(name='cluster_header') as c:
        c.attr(style='invis')
        c.node('loss', 'Set-wise outfit ranking loss', shape='box')
        c.node('target_emb', 'Target item embedding', shape='box', style='rounded')
        c.node('mlp', 'MLP', shape='box')
    
    # Create main gated fusion block
    with dot.subgraph(name='cluster_fusion') as c:
        c.attr(label='Gated Fusion Network', style='rounded')
        
        # Feature gates
        c.node('clip_gate', 'CLIP Gate', shape='diamond')
        c.node('face_gate', 'Face Gate', shape='diamond')
        c.node('body_gate', 'Body Gate', shape='diamond')
        c.node('text_gate', 'Text Gate', shape='diamond')
        
        # Feature transformers
        c.node('clip_transform', 'Feature\nTransform', shape='box')
        c.node('face_transform', 'Feature\nTransform', shape='box')
        c.node('body_transform', 'Feature\nTransform', shape='box')
        c.node('text_transform', 'Feature\nTransform', shape='box')
        
        # Feature fusion
        c.node('fusion', 'Multi-Modal\nFeature Fusion', shape='box', style='rounded')
    
    # Create target specification cluster
    with dot.subgraph(name='cluster_target') as c:
        c.attr(label='Target item\nspecification', style='rounded,dashed', color='red')
        c.node('empty_clip', '?', shape='box', style='rounded')
        c.node('empty_face', '?', shape='box', style='rounded')
        c.node('empty_body', '?', shape='box', style='rounded')
        c.node('target_text', 'Etext', shape='box', style='rounded,filled', fillcolor='lightblue')
        c.node('target_desc', 'Target item\ndescription\n(category or text)', shape='box', style='rounded')
        
    # Create outfit items cluster
    with dot.subgraph(name='cluster_outfit') as c:
        c.attr(label='Set of outfit items', style='rounded,dashed', color='green')
        
        # Create three example items
        items = ['bag', 'shoes', 'pants', 'OutfitTransformer']
        descs = ['tan leather bag', 'beige pointed-toe heels', 'silk off-white\nwide-leg pant', 'OutfitTransformer']
        
        for i, (item, desc) in enumerate(zip(items, descs)):
            label = desc if item != 'OutfitTransformer' else 'OutfitTransformer'
            c.node(f'clip_{item}', 'Eimg', shape='box', style='rounded,filled', fillcolor='lightgreen')
            c.node(f'face_{item}', 'Eface', shape='box', style='rounded,filled', fillcolor='lightgreen')
            c.node(f'body_{item}', 'Ebody', shape='box', style='rounded,filled', fillcolor='lightgreen')
            c.node(f'text_{item}', 'Etext', shape='box', style='rounded,filled', fillcolor='lightblue')
            c.node(f'img_{item}', label, shape='box', style='rounded')
    
    # Add edges
    # Target specification edges
    dot.edge('target_desc', 'target_text')
    for modal in ['clip', 'face', 'body', 'text']:
        if modal == 'text':
            dot.edge('target_text', 'text_gate')
        else:
            dot.edge(f'empty_{modal}', f'{modal}_gate')
    
    # Outfit items edges
    for item in items:
        dot.edge(f'img_{item}', f'clip_{item}')
        for modal in ['clip', 'face', 'body', 'text']:
            src = f'{modal}_{item}'
            if modal == 'clip':
                dot.edge(src, 'clip_transform')
            elif modal == 'face':
                dot.edge(src, 'face_transform')
            elif modal == 'body':
                dot.edge(src, 'body_transform')
            else:
                dot.edge(src, 'text_transform')
    
    # Transform to gate edges
    dot.edge('clip_transform', 'clip_gate')
    dot.edge('face_transform', 'face_gate')
    dot.edge('body_transform', 'body_gate')
    dot.edge('text_transform', 'text_gate')
    
    # Gate to fusion edges
    for gate in ['clip_gate', 'face_gate', 'body_gate', 'text_gate']:
        dot.edge(gate, 'fusion')
    
    # Final edges
    dot.edge('fusion', 'mlp')
    dot.edge('mlp', 'target_emb')
    dot.edge('target_emb', 'loss')
    
    # Save diagram
    dot.render('results/figures/gated_fusion_architecture', format='png', cleanup=True)
    
    print("Architectural diagram generated:")
    print("results/figures/gated_fusion_architecture.png")
    
    print("\nKey components in our architecture:")
    print("1. Multi-modal inputs:")
    print("   - CLIP image embeddings (Eimg)")
    print("   - Face embeddings (Eface)")
    print("   - Body embeddings (Ebody)")
    print("   - Text embeddings (Etext)")
    
    print("\n2. Gated Fusion Network:")
    print("   - Modality-specific feature transformation")
    print("   - Learned gating mechanism for each modality")
    print("   - Multi-modal feature fusion")
    
    print("\n3. Target Generation:")
    print("   - Empty visual embeddings for target")
    print("   - Text description integration")
    print("   - Feature fusion through gates")
    
    print("\n4. Training:")
    print("   - Set-wise outfit ranking loss")
    print("   - Target embedding generation")
    print("   - MLP for final predictions")

if __name__ == '__main__':
    create_gated_fusion_architecture()
