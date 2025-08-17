# FBP-Transformer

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
