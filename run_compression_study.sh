#!/bin/bash
# Compression Study Pipeline Runner
# This script runs the complete compression comparison pipeline

echo "================================================================================"
echo "COMPRESSION STUDY PIPELINE"
echo "================================================================================"
echo ""

# Check Python environment
echo "Python: $(which python)"
python --version
echo ""

# Step 0: Test pipeline (optional)
echo "================================================================================"
echo "STEP 0: Testing Pipeline (Optional)"
echo "================================================================================"
echo ""
read -p "Do you want to run the test suite first? (y/n): " run_test

if [[ "$run_test" == "y" ]]; then
    echo "Running test suite..."
    python test_compression_pipeline.py

    if [ $? -ne 0 ]; then
        echo ""
        echo "Test failed! Please fix errors before continuing."
        exit 1
    fi

    echo ""
    echo "Tests passed!"
    echo ""
fi

# Step 1: Compress dataset
echo "================================================================================"
echo "STEP 1: Compress Dataset"
echo "================================================================================"
echo ""
echo "This will compress ModelNet40 using all compression methods."
echo ""
echo "Options:"
echo "  1. Full dataset (all methods) - RECOMMENDED"
echo "  2. Quick test (2 methods, smaller config)"
echo "  3. Custom methods"
echo "  4. Skip this step"
echo ""
read -p "Select option (1-4): " compress_option

compressed_dir="data/compressed_modelnet40"

if [ "$compress_option" == "1" ]; then
    echo ""
    echo "Running full compression with all methods..."
    echo "This may take several hours depending on your hardware."
    echo ""

    python compress_dataset.py \
        --input_dir data/ModelNet40 \
        --output_dir data/compressed_modelnet40 \
        --num_points 2048 \
        --device cpu \
        --slices 32 \
        --octree_depth 8 \
        --voxel_resolution 32

    if [ $? -ne 0 ]; then
        echo ""
        echo "Compression failed!"
        exit 1
    fi

elif [ "$compress_option" == "2" ]; then
    echo ""
    echo "Running quick test compression..."
    echo "This will process only 2 methods for testing purposes."
    echo ""

    python compress_dataset.py \
        --input_dir data/ModelNet40 \
        --output_dir data/compressed_modelnet40_test \
        --num_points 1024 \
        --device cpu \
        --methods binary_encoder_approx octree \
        --slices 16 \
        --octree_depth 6

    if [ $? -ne 0 ]; then
        echo ""
        echo "Compression failed!"
        exit 1
    fi

    compressed_dir="data/compressed_modelnet40_test"

elif [ "$compress_option" == "3" ]; then
    echo ""
    echo "Enter methods separated by spaces:"
    echo "Available: binary_encoder_distance binary_encoder_approx octree binary_octree"
    echo "           binary_octree_sc voxel_grid kdtree bsp_tree rle_voxel"
    echo "           quantized_points adaptive_voxel"
    echo ""
    read -p "Methods: " custom_methods

    python compress_dataset.py \
        --input_dir data/ModelNet40 \
        --output_dir data/compressed_modelnet40 \
        --num_points 2048 \
        --device cpu \
        --methods $custom_methods

    if [ $? -ne 0 ]; then
        echo ""
        echo "Compression failed!"
        exit 1
    fi

elif [ "$compress_option" == "4" ]; then
    echo ""
    echo "Skipping compression step."
    echo ""
fi

# Step 2: Compare methods
echo ""
echo "================================================================================"
echo "STEP 2: Compare Methods"
echo "================================================================================"
echo ""
echo "This will analyze compressed data and generate comparison reports."
echo ""
read -p "Do you want to run the comparison? (y/n): " run_compare

if [[ "$run_compare" == "y" ]]; then
    echo ""
    echo "Running comparison analysis..."
    echo ""

    python compare_methods.py \
        --compressed_dir $compressed_dir \
        --original_dir data/ModelNet40 \
        --output_dir compression_comparison \
        --num_points 2048

    if [ $? -ne 0 ]; then
        echo ""
        echo "Comparison failed!"
        exit 1
    fi

    echo ""
    echo "================================================================================"
    echo "RESULTS"
    echo "================================================================================"
    echo ""
    echo "Results saved to: compression_comparison/"
    echo ""
    echo "Files generated:"
    echo "  - comparison_results.json       : Detailed metrics"
    echo "  - comparison_summary.txt         : Human-readable report"
    echo "  - figures/                       : Visualization plots"
    echo ""
    echo "Opening summary report..."
    cat compression_comparison/comparison_summary.txt
    echo ""
fi

echo ""
echo "================================================================================"
echo "PIPELINE COMPLETE"
echo "================================================================================"
echo ""
echo "To view results:"
echo "  - Summary: cat compression_comparison/comparison_summary.txt"
echo "  - Figures: open compression_comparison/figures"
echo "  - JSON: cat compression_comparison/comparison_results.json"
echo ""
