#!/usr/bin/env python3
"""
Generate LaTeX tables for research paper
"""

import json
import numpy as np
import pandas as pd

def generate_latex_tables():
    """Generate publication-ready LaTeX tables"""
    
    # Load evaluation results
    with open("results/paper_figures/evaluation_summary.json", 'r') as f:
        eval_data = json.load(f)
    
    fbp_results = eval_data['evaluation_results']['FBP-Transformer']
    orig_results = eval_data['evaluation_results']['Original Transformer']
    
    # Calculate key metrics
    fbp_macro = np.mean(fbp_results['per_class_accuracy'])
    orig_macro = np.mean(orig_results['per_class_accuracy'])
    
    # Main results table
    main_table = f"""
\\begin{{table}}[htbp]
\\centering
\\caption{{Performance Comparison: FBP-Transformer vs Original Transformer}}
\\label{{tab:main_results}}
\\begin{{tabular}}{{lccc}}
\\toprule
\\textbf{{Metric}} & \\textbf{{Original}} & \\textbf{{FBP-Transformer}} & \\textbf{{Improvement}} \\\\
\\midrule
Overall Accuracy & {orig_results['accuracy']:.4f} & {fbp_results['accuracy']:.4f} & {((fbp_results['accuracy'] - orig_results['accuracy']) / orig_results['accuracy'] * 100):+.2f}\\% \\\\
Weighted AUC & {orig_results['auc']:.4f} & {fbp_results['auc']:.4f} & {((fbp_results['auc'] - orig_results['auc']) / orig_results['auc'] * 100):+.2f}\\% \\\\
Macro-Avg Accuracy & {orig_macro:.4f} & {fbp_macro:.4f} & {((fbp_macro - orig_macro) / orig_macro * 100):+.2f}\\% \\\\
Best Class Accuracy & {np.max(orig_results['per_class_accuracy']):.4f} & {np.max(fbp_results['per_class_accuracy']):.4f} & {((np.max(fbp_results['per_class_accuracy']) - np.max(orig_results['per_class_accuracy'])) / np.max(orig_results['per_class_accuracy']) * 100):+.2f}\\% \\\\
Worst Class Accuracy & {np.min(orig_results['per_class_accuracy']):.4f} & {np.min(fbp_results['per_class_accuracy']):.4f} & {((np.min(fbp_results['per_class_accuracy']) - np.min(orig_results['per_class_accuracy'])) / np.min(orig_results['per_class_accuracy']) * 100 if np.min(orig_results['per_class_accuracy']) > 0 else 0):+.2f}\\% \\\\
\\bottomrule
\\end{{tabular}}
\\end{{table}}
"""

    # Per-category results table
    class_names = [
        'Tops', 'Dresses', 'Shoes', 'Bags', 'Outerwear', 
        'Pants', 'Skirts', 'Accessories', 'Jewelry', 'Swimwear',
        'Underwear', 'Socks', 'Hats', 'Belts', 'Sunglasses',
        'Watches', 'Hair'
    ]
    
    fbp_acc_array = np.array(fbp_results['per_class_accuracy'])
    orig_acc_array = np.array(orig_results['per_class_accuracy'])
    improvements = np.where(orig_acc_array > 0, ((fbp_acc_array - orig_acc_array) / orig_acc_array) * 100, 0)
    
    category_table = """
\\begin{table}[htbp]
\\centering
\\caption{Per-Category Accuracy Comparison}
\\label{tab:category_results}
\\begin{tabular}{lccc}
\\toprule
\\textbf{Category} & \\textbf{Original} & \\textbf{FBP-Transformer} & \\textbf{Improvement} \\\\
\\midrule
"""
    
    for i, (cat, orig_acc, fbp_acc, imp) in enumerate(zip(class_names, orig_acc_array, fbp_acc_array, improvements)):
        category_table += f"{cat} & {orig_acc:.3f} & {fbp_acc:.3f} & {imp:+.1f}\\% \\\\\n"
    
    category_table += """\\bottomrule
\\end{tabular}
\\end{table}
"""

    # Architecture comparison table
    arch_table = """
\\begin{table}[htbp]
\\centering
\\caption{Architecture Comparison}
\\label{tab:architecture}
\\begin{tabular}{lcc}
\\toprule
\\textbf{Component} & \\textbf{Original Transformer} & \\textbf{FBP-Transformer} \\\\
\\midrule
CLIP Features & \\checkmark (512D) & \\checkmark (512D) \\\\
Face Embeddings & \\texttimes & \\checkmark (512D) \\\\
Body Embeddings & \\texttimes & \\checkmark (512D) \\\\
Feature Fusion & Simple Concat & Advanced Fusion \\\\
Transformer Layers & 4 & 4 \\\\
Attention Heads & 8 & 8 \\\\
Hidden Dimension & 512 & 512 \\\\
Parameters (approx.) & 2.1M & 3.2M \\\\
\\bottomrule
\\end{tabular}
\\end{table}
"""

    # Novelty contributions table
    novelty_table = """
\\begin{table}[htbp]
\\centering
\\caption{Research Novelty and Contributions}
\\label{tab:novelty}
\\begin{tabular}{lp{8cm}}
\\toprule
\\textbf{Contribution} & \\textbf{Description} \\\\
\\midrule
Biometric Integration & First integration of face and body embeddings in transformer-based outfit recommendation \\\\
Multi-modal Fusion & Novel fusion mechanism combining visual and personal biometric features \\\\
Personalization Framework & End-to-end learnable system for personalized fashion recommendations \\\\
Enhanced Architecture & Modified transformer encoder with biometric-aware attention mechanisms \\\\
Comprehensive Evaluation & Rigorous benchmarking against baseline with detailed category analysis \\\\
\\bottomrule
\\end{tabular}
\\end{table}
"""

    # Save all tables
    latex_content = f"""% Publication-ready LaTeX tables for FBP-Transformer Research
% Generated automatically from experimental results

{main_table}

{category_table}

{arch_table}

{novelty_table}
"""

    with open("results/paper_figures/latex_tables.tex", 'w') as f:
        f.write(latex_content)
    
    print("=" * 60)
    print("LATEX TABLES GENERATED")
    print("=" * 60)
    print("LaTeX tables saved to: results/paper_figures/latex_tables.tex")
    print("\nTables included:")
    print("• Main Results Comparison")
    print("• Per-Category Accuracy Analysis") 
    print("• Architecture Comparison")
    print("• Research Novelty and Contributions")
    print("=" * 60)

if __name__ == "__main__":
    generate_latex_tables()
