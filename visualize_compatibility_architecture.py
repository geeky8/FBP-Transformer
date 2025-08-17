import graphviz

def create_compatibility_architecture():
    dot = graphviz.Digraph(comment='Compatibility Prediction Architecture')
    dot.attr(rankdir='LR')
    dot.attr('node', fontname='Arial')
    dot.attr('edge', fontname='Arial')
    
    # Adjust graph attributes
    dot.attr(nodesep='0.8')
    dot.attr(ranksep='1.5')
    dot.attr(splines='ortho')
    
    # Style definitions
    input_style = {'shape': 'box', 'style': 'rounded,filled', 'fillcolor': '#E6F3FF', 'penwidth': '2'}
    embedding_style = {'shape': 'box', 'style': 'rounded,filled', 'fillcolor': '#FFE6E6', 'penwidth': '2'}
    fusion_style = {'shape': 'box', 'style': 'rounded,filled', 'fillcolor': '#E6FFE6', 'penwidth': '2'}
    output_style = {'shape': 'oval', 'style': 'filled', 'fillcolor': '#FFE6FF', 'penwidth': '2'}
    
    # Query Item
    with dot.subgraph(name='cluster_query') as c:
        c.attr(label='Query Item', style='rounded', color='#4A90E2', penwidth='2')
        c.node('query_img', 'Query Item\nImage', **input_style)
        c.node('query_clip', 'CLIP\nEmbedding', **embedding_style)
        c.node('query_face', 'Face\nEmbedding', **embedding_style)
        c.node('query_body', 'Body\nEmbedding', **embedding_style)
    
    # Candidate Items
    with dot.subgraph(name='cluster_candidates') as c:
        c.attr(label='Candidate Items', style='rounded', color='#4A90E2', penwidth='2')
        c.node('cand_img', 'Candidate Item\nImage', **input_style)
        c.node('cand_clip', 'CLIP\nEmbedding', **embedding_style)
        c.node('cand_face', 'Face\nEmbedding', **embedding_style)
        c.node('cand_body', 'Body\nEmbedding', **embedding_style)
    
    # Gated Fusion
    with dot.subgraph(name='cluster_fusion') as c:
        c.attr(label='Gated Fusion', style='rounded', color='#E24A4A', penwidth='2')
        c.node('fusion', 'Feature\nFusion', **fusion_style)
        c.node('attention', 'Attention\nGating', **fusion_style)
    
    # Compatibility Prediction
    with dot.subgraph(name='cluster_prediction') as c:
        c.attr(label='Compatibility Score', style='rounded', color='#9B4AE2', penwidth='2')
        c.node('mlp', 'MLP\nClassifier', **fusion_style)
        c.node('score', 'Compatibility\nScore', **output_style)
        c.node('ranking', 'Ranked\nCandidates', **output_style)
    
    # Connect query item nodes
    dot.edge('query_img', 'query_clip', color='#4A90E2', penwidth='1.5')
    dot.edge('query_img', 'query_face', color='#4A90E2', penwidth='1.5')
    dot.edge('query_img', 'query_body', color='#4A90E2', penwidth='1.5')
    
    # Connect candidate item nodes
    dot.edge('cand_img', 'cand_clip', color='#4A90E2', penwidth='1.5')
    dot.edge('cand_img', 'cand_face', color='#4A90E2', penwidth='1.5')
    dot.edge('cand_img', 'cand_body', color='#4A90E2', penwidth='1.5')
    
    # Connect to fusion
    dot.edge('query_clip', 'fusion', color='#E24A4A', penwidth='1.5')
    dot.edge('query_face', 'fusion', color='#E24A4A', penwidth='1.5')
    dot.edge('query_body', 'fusion', color='#E24A4A', penwidth='1.5')
    dot.edge('cand_clip', 'fusion', color='#E24A4A', penwidth='1.5')
    dot.edge('cand_face', 'fusion', color='#E24A4A', penwidth='1.5')
    dot.edge('cand_body', 'fusion', color='#E24A4A', penwidth='1.5')
    
    # Connect fusion to attention
    dot.edge('fusion', 'attention', color='#E24A4A', penwidth='1.5')
    
    # Connect to prediction
    dot.edge('attention', 'mlp', color='#9B4AE2', penwidth='1.5')
    dot.edge('mlp', 'score', color='#9B4AE2', penwidth='1.5')
    dot.edge('score', 'ranking', color='#9B4AE2', penwidth='1.5')
    
    # Save with high DPI
    dot.attr(dpi='300')
    dot.render('results/figures/compatibility_prediction_architecture', format='png', cleanup=True)

if __name__ == '__main__':
    create_compatibility_architecture()
