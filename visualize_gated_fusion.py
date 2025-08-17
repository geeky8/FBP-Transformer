import graphviz
from pathlib import Path

def create_gated_fusion_diagrams():
    """Create diagrams illustrating our gated fusion approach for compatibility prediction and item retrieval"""
    
    # Create results directory
    Path('results/figures').mkdir(parents=True, exist_ok=True)
    
    # 1. Our Compatibility Prediction Architecture
    comp_pred = graphviz.Digraph('gated_fusion_compatibility')
    comp_pred.attr(rankdir='TB')
    
    # Add title
    comp_pred.attr(label='\nMulti-Modal Compatibility Prediction with Gated Fusion\n', fontsize='20')
    
    # Create clusters for different parts
    with comp_pred.subgraph(name='cluster_0') as c:
        c.attr(label='Query Item', style='rounded')
        c.node('query_clip', 'CLIP Features\n(Eimg)', shape='box')
        c.node('query_face', 'Face Features', shape='box')
        c.node('query_body', 'Body Features', shape='box')
        c.node('query_text', 'Text Features\n(Etext)', shape='box')
        
    with comp_pred.subgraph(name='cluster_1') as c:
        c.attr(label='Candidate Item', style='rounded')
        c.node('cand_clip', 'CLIP Features\n(Eimg)', shape='box')
        c.node('cand_face', 'Face Features', shape='box')
        c.node('cand_body', 'Body Features', shape='box')
        c.node('cand_text', 'Text Features\n(Etext)', shape='box')
    
    # Gating mechanism
    comp_pred.node('gate_clip', 'CLIP Gate', shape='diamond')
    comp_pred.node('gate_face', 'Face Gate', shape='diamond')
    comp_pred.node('gate_body', 'Body Gate', shape='diamond')
    comp_pred.node('gate_text', 'Text Gate', shape='diamond')
    
    # Feature fusion
    comp_pred.node('fusion', 'Multi-Modal\nFeature Fusion', shape='box', style='rounded')
    
    # MLP layers
    comp_pred.node('mlp', 'MLP', shape='box')
    comp_pred.node('score', 'Compatibility\nScore', shape='oval')
    
    # Add edges
    for prefix in ['query_', 'cand_']:
        comp_pred.edge(f'{prefix}clip', 'gate_clip')
        comp_pred.edge(f'{prefix}face', 'gate_face')
        comp_pred.edge(f'{prefix}body', 'gate_body')
        comp_pred.edge(f'{prefix}text', 'gate_text')
    
    for gate in ['gate_clip', 'gate_face', 'gate_body', 'gate_text']:
        comp_pred.edge(gate, 'fusion')
    
    comp_pred.edge('fusion', 'mlp')
    comp_pred.edge('mlp', 'score')
    
    # Save compatibility prediction diagram
    comp_pred.render('results/figures/gated_fusion_compatibility', format='png', cleanup=True)
    
    # 2. Our Complementary Item Retrieval Architecture
    comp_retr = graphviz.Digraph('gated_fusion_retrieval')
    comp_retr.attr(rankdir='TB')
    
    # Add title
    comp_retr.attr(label='\nMulti-Modal Complementary Item Retrieval with Gated Fusion\n', fontsize='20')
    
    # Create clusters for different parts
    with comp_retr.subgraph(name='cluster_0') as c:
        c.attr(label='Target Item', style='rounded')
        c.node('target_clip', 'CLIP Features\n(Eimg)', shape='box')
        c.node('target_face', 'Face Features', shape='box')
        c.node('target_body', 'Body Features', shape='box')
        c.node('target_text', 'Text Features\n(Etext)', shape='box')
    
    # Gating mechanism
    comp_retr.node('gate_clip', 'CLIP Gate', shape='diamond')
    comp_retr.node('gate_face', 'Face Gate', shape='diamond')
    comp_retr.node('gate_body', 'Body Gate', shape='diamond')
    comp_retr.node('gate_text', 'Text Gate', shape='diamond')
    
    # Feature fusion and ranking
    comp_retr.node('fusion', 'Multi-Modal\nFeature Fusion', shape='box', style='rounded')
    comp_retr.node('mlp', 'MLP', shape='box')
    comp_retr.node('ranking', 'Ranked\nComplementary\nItems', shape='oval')
    
    # Item database
    comp_retr.node('db', 'Multi-Modal\nItem Database', shape='cylinder')
    
    # Add edges
    for modal in ['clip', 'face', 'body', 'text']:
        comp_retr.edge(f'target_{modal}', f'gate_{modal}')
        comp_retr.edge(f'gate_{modal}', 'fusion')
    
    comp_retr.edge('fusion', 'mlp')
    comp_retr.edge('mlp', 'ranking')
    comp_retr.edge('db', 'ranking')
    
    # Save complementary retrieval diagram
    comp_retr.render('results/figures/gated_fusion_retrieval', format='png', cleanup=True)
    
    print("\nArchitecture diagrams generated:")
    print("1. Gated fusion compatibility prediction: results/figures/gated_fusion_compatibility.png")
    print("2. Gated fusion complementary retrieval: results/figures/gated_fusion_retrieval.png")
    
    print("\nKey differences from original transformer:")
    print("1. Gated fusion mechanism instead of transformer encoder")
    print("2. Additional modalities: face and body features alongside CLIP and text")
    print("3. Direct multi-modal feature fusion through learned gates")
    print("4. No outfit token - compatibility computed through weighted feature fusion")
    print("5. Modality-specific importance through gating weights")

if __name__ == '__main__':
    create_gated_fusion_diagrams()
