import graphviz

def create_architecture_diagram():
    # Create a new directed graph
    dot = graphviz.Digraph(comment='Gated Fusion Architecture')
    dot.attr(rankdir='LR')  # Left to Right layout for better flow
    dot.attr('node', fontname='Arial')
    dot.attr('edge', fontname='Arial')
    
    # Adjust graph attributes for better spacing
    dot.attr(nodesep='0.8')
    dot.attr(ranksep='1.5')
    dot.attr(splines='ortho')  # Orthogonal lines for cleaner appearance
    
    # Define common styles
    input_style = {'shape': 'box', 'style': 'rounded,filled', 'fillcolor': '#E6F3FF', 'penwidth': '2'}
    gate_style = {'shape': 'diamond', 'style': 'filled', 'fillcolor': '#FFE6E6', 'penwidth': '2'}
    fusion_style = {'shape': 'box', 'style': 'rounded,filled', 'fillcolor': '#E6FFE6', 'penwidth': '2'}
    output_style = {'shape': 'oval', 'style': 'filled', 'fillcolor': '#FFE6FF', 'penwidth': '2'}
    
    # Create input subgraph
    with dot.subgraph(name='cluster_inputs') as c:
        c.attr(label='Input Embeddings', style='rounded', color='#4A90E2', penwidth='2')
        c.node('clip', 'CLIP Embedding\n(512-dim)', **input_style)
        c.node('face', 'Face Embedding\n(512-dim)', **input_style)
        c.node('body', 'Body Embedding\n(512-dim)', **input_style)
        c.node('text', 'Text Embedding\n(512-dim)', **input_style)
        c.attr(rank='same')
    
    # Create gating subgraph
    with dot.subgraph(name='cluster_gates') as c:
        c.attr(label='Gating Networks', style='rounded', color='#E24A4A', penwidth='2')
        c.node('clip_gate', 'CLIP Gate\nLinear → Sigmoid', **gate_style)
        c.node('face_gate', 'Face Gate\nLinear → Sigmoid', **gate_style)
        c.node('body_gate', 'Body Gate\nLinear → Sigmoid', **gate_style)
        c.node('text_gate', 'Text Gate\nLinear → Sigmoid', **gate_style)
        c.attr(rank='same')
    
    # Create weighted feature nodes
    dot.node('clip_weighted', 'Weighted\nCLIP Features', shape='box', style='rounded,filled', fillcolor='#F0F7FF')
    dot.node('face_weighted', 'Weighted\nFace Features', shape='box', style='rounded,filled', fillcolor='#F0F7FF')
    dot.node('body_weighted', 'Weighted\nBody Features', shape='box', style='rounded,filled', fillcolor='#F0F7FF')
    dot.node('text_weighted', 'Weighted\nText Features', shape='box', style='rounded,filled', fillcolor='#F0F7FF')
    
    # Create fusion and output nodes
    dot.node('fusion', 'Feature Fusion Layer\nSum + LayerNorm', **fusion_style)
    dot.node('classifier', 'Multi-Layer Perceptron\nClassification Head', 
             shape='box', style='rounded,filled', fillcolor='#FFF0F7')
    
    # Create output nodes
    with dot.subgraph(name='cluster_outputs') as c:
        c.attr(label='Outputs', style='rounded', color='#9B4AE2', penwidth='2')
        c.node('compatibility', 'Outfit\nCompatibility\nScore', **output_style)
        c.node('retrieval', 'Item\nRetrieval\nRanking', **output_style)
        c.attr(rank='same')
    
    # Connect inputs to gates
    for src, gate in [('clip', 'clip_gate'), ('face', 'face_gate'), 
                      ('body', 'body_gate'), ('text', 'text_gate')]:
        dot.edge(src, gate, color='#4A90E2', penwidth='1.5')
    
    # Connect gates to weighted features
    dot.edge('clip_gate', 'clip_weighted', color='#E24A4A', penwidth='1.5')
    dot.edge('face_gate', 'face_weighted', color='#E24A4A', penwidth='1.5')
    dot.edge('body_gate', 'body_weighted', color='#E24A4A', penwidth='1.5')
    dot.edge('text_gate', 'text_weighted', color='#E24A4A', penwidth='1.5')
    
    # Connect inputs to weighted features
    dot.edge('clip', 'clip_weighted', color='#4A90E2', penwidth='1.5', style='dashed')
    dot.edge('face', 'face_weighted', color='#4A90E2', penwidth='1.5', style='dashed')
    dot.edge('body', 'body_weighted', color='#4A90E2', penwidth='1.5', style='dashed')
    dot.edge('text', 'text_weighted', color='#4A90E2', penwidth='1.5', style='dashed')
    
    # Connect weighted features to fusion
    for src in ['clip_weighted', 'face_weighted', 'body_weighted', 'text_weighted']:
        dot.edge(src, 'fusion', color='#4AE24A', penwidth='1.5')
    
    # Connect fusion to classifier
    dot.edge('fusion', 'classifier', color='#9B4AE2', penwidth='1.5')
    
    # Connect classifier to outputs
    dot.edge('classifier', 'compatibility', color='#9B4AE2', penwidth='1.5')
    dot.edge('classifier', 'retrieval', color='#9B4AE2', penwidth='1.5')
    
    # Save with high DPI for better quality
    dot.attr(dpi='300')
    dot.render('results/figures/gated_fusion_architecture', format='png', cleanup=True)

if __name__ == '__main__':
    create_architecture_diagram()
