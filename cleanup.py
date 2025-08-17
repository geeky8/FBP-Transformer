#!/usr/bin/env python3
"""
Cleanup script for the FBP-Transformer project.
Removes unnecessary files while preserving the core functionality.
"""

import os
import shutil
import glob
import re

# Base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Files to be removed - visualization files
visualization_files = [
    'visualize_*.py',
    'generate_plots.py',
    'update_charts.py',
    'visualize_architecture.py',
    'visualize_complementary_retrieval.py',
    'visualize_gated_fusion.py',
    'visualize_literature_review*.py',
    'visualize_compatibility*.py',
]

# LaTeX and paper-related files to be removed
latex_files = [
    '*.tex',
    'research_paper_*.tex',
    'compile_paper.sh',
    'latex_compilation_guide.md',
    'latex_paper_summary.md',
    'LATEX_PAPER_FINAL_SUMMARY.md',
    'FBP_paper_dir/research_paper_latex.tex',
]

# Documentation and auxiliary files that aren't needed for functionality
auxiliary_files = [
    'CLEANED_PROJECT_STRUCTURE.md',
    'research_paper_complete.md',
    'RESEARCH_SUMMARY.md',
    'cleanup_report.json',
    'cleanup_project.py',  # We'll keep our new cleanup.py
    'literature_review_comparison_update.txt',
    'BACKGROUND_AND_RELATED_WORK.md',
    'NEXT_STEPS.md',
    'generate_solutions_summary.py',
    'FBP_paper_dir.zip',
]

# BibTeX files to remove (preserve the main references.bib if needed)
bib_files = [
    'FBP_paper_dir/references.bib',
    'FBP_transfromer_paper/egbib.bib',
]

# Directories to remove completely
dirs_to_remove = [
    'FBP_paper_dir',
    'FBP_transfromer_paper',
    'figures',
    '4_chapter4',
    'tables',
    'sections',
]

def remove_files_by_pattern(patterns):
    """Remove files matching the given patterns."""
    for pattern in patterns:
        for file_path in glob.glob(os.path.join(BASE_DIR, pattern)):
            if os.path.isfile(file_path):
                print(f"Removing file: {file_path}")
                os.remove(file_path)

def remove_directories(directories):
    """Remove entire directories."""
    for dir_name in directories:
        dir_path = os.path.join(BASE_DIR, dir_name)
        if os.path.isdir(dir_path):
            print(f"Removing directory: {dir_path}")
            shutil.rmtree(dir_path)

def preserve_essential_files():
    """Create a README explaining the project structure."""
    readme_content = """# FBP-Transformer

## Face, Body, and Product Transformer for Personalized Fashion Recommendation

This repository contains the implementation of the FBP-Transformer, a novel deep learning architecture for personalized fashion recommendation that integrates Face, Body, and Product features using transformer-based mechanisms.

### Project Structure

- `models/`: Implementation of the FBP-Transformer architecture
  - `baseline_outfit_transformer.py`: Original OutfitTransformer implementation
  - `multimodal_outfit_transformer.py`: Enhanced model with multimodal support
  - `gated_fusion_transformer.py`: Implementation of gated fusion mechanism
  - `fusion_models.py`: Various fusion strategies
  - `face_extractor.py` & `body_extractor.py`: Biometric feature extractors

- `scripts/`: Scripts for training, evaluation, and analysis
  - `train.py`: Main training script
  - `evaluate.py`: Evaluation script for both compatibility and retrieval tasks
  - `download_dataset.py`: Script to download and prepare the dataset
  - `extract_features.py`: Extract features from images

- `utils/`: Utility functions and classes
  - `data_loader.py`: Data loading utilities
  - `compatibility_dataset.py`: Dataset class for compatibility prediction
  - `dataset.py`: Base dataset class

- `data/`: Directory for datasets (not included, will be downloaded)

- `requirements.txt`: List of dependencies

### Setup and Usage

1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

2. Download and prepare the dataset:
   ```
   python scripts/download_dataset.py
   ```

3. Extract features:
   ```
   python scripts/extract_features.py
   ```

4. Train the model:
   ```
   python scripts/train.py --fusion transformer
   ```

5. Evaluate the model:
   ```
   python scripts/evaluate.py --task compatibility
   python scripts/evaluate.py --task retrieval
   ```

### Tasks

1. **Compatibility Prediction**: Predicts whether a set of fashion items go well together
2. **Complementary Item Retrieval**: Recommends items that complement an existing partial outfit

### License

MIT License
"""
    
    with open(os.path.join(BASE_DIR, 'README.md'), 'w') as f:
        f.write(readme_content)
    
    # Create a basic requirements.txt if it doesn't exist
    if not os.path.exists(os.path.join(BASE_DIR, 'requirements.txt')):
        requirements = """torch>=1.9.0
torchvision>=0.10.0
numpy>=1.20.0
pandas>=1.3.0
scikit-learn>=0.24.0
matplotlib>=3.4.0
transformers>=4.8.0
pillow>=8.2.0
tqdm>=4.61.0
"""
        with open(os.path.join(BASE_DIR, 'requirements.txt'), 'w') as f:
            f.write(requirements)

def main():
    """Main cleanup function."""
    print("Starting project cleanup...")
    
    # Create essential files
    preserve_essential_files()
    
    # Remove unnecessary files
    remove_files_by_pattern(visualization_files)
    remove_files_by_pattern(latex_files)
    remove_files_by_pattern(auxiliary_files)
    remove_files_by_pattern(bib_files)
    
    # Remove unnecessary directories
    remove_directories(dirs_to_remove)
    
    print("Cleanup completed.")

if __name__ == "__main__":
    main()
