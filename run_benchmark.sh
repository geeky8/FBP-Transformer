#!/bin/bash

# Setup and run the FBP-Transformer vs OutfitTransformer benchmark

echo "==================================="
echo "FBP-Transformer Benchmarking Setup"
echo "==================================="

# Check if we're in the right directory
if [ ! -f "benchmark_architectures.py" ]; then
    echo "Error: Please run this script from the trend_tailor_outfit_transformer directory"
    exit 1
fi

# Install required dependencies
echo "Installing dependencies..."
pip install sentence-transformers

# Check if CUDA is available
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

echo ""
echo "Starting benchmark..."
echo "This will compare three models:"
echo "1. Original OutfitTransformer (Visual only)"
echo "2. Original OutfitTransformer (Visual + Text)"  
echo "3. FBP-Transformer (Visual + Text + Face + Body)"
echo ""

# Run the benchmark
python benchmark_architectures.py \
    --epochs 5 \
    --output-dir benchmark_results \
    --models original_visual_only original_visual_text fbp_transformer

echo ""
echo "Benchmark complete! Check the benchmark_results/ directory for:"
echo "- benchmark_results.json: Detailed numerical results"
echo "- plots/: Visualization graphs"
echo ""
echo "Key metrics to look for:"
echo "- AUC Score improvement"
echo "- FITB (Fill-in-the-Blank) accuracy improvement"
echo "- Parameter count vs performance trade-off"
echo "- Inference speed comparison"
