@echo off
REM Compression Study Pipeline Runner
REM This script runs the complete compression comparison pipeline

echo ================================================================================
echo COMPRESSION STUDY PIPELINE
echo ================================================================================
echo.

REM Check if virtual environment is activated
python -c "import sys; print('Python:', sys.executable)"
echo.

REM Step 0: Test pipeline (optional)
echo ================================================================================
echo STEP 0: Testing Pipeline (Optional)
echo ================================================================================
echo.
echo Do you want to run the test suite first? (y/n)
set /p run_test="> "

if /i "%run_test%"=="y" (
    echo Running test suite...
    python test_compression_pipeline.py
    if errorlevel 1 (
        echo.
        echo Test failed! Please fix errors before continuing.
        pause
        exit /b 1
    )
    echo.
    echo Tests passed!
    echo.
)

REM Step 1: Compress dataset
echo ================================================================================
echo STEP 1: Compress Dataset
echo ================================================================================
echo.
echo This will compress ModelNet40 using all compression methods.
echo.
echo Options:
echo   1. Full dataset (all methods) - RECOMMENDED
echo   2. Quick test (2 methods, first 2 classes)
echo   3. Custom methods
echo   4. Skip this step
echo.
set /p compress_option="Select option (1-4): "

if "%compress_option%"=="1" (
    echo.
    echo Running full compression with all methods...
    echo This may take several hours depending on your hardware.
    echo.
    python compress_dataset.py ^
        --input_dir data/ModelNet40 ^
        --output_dir data/compressed_modelnet40 ^
        --num_points 2048 ^
        --device cpu ^
        --slices 32 ^
        --octree_depth 8 ^
        --voxel_resolution 32

    if errorlevel 1 (
        echo.
        echo Compression failed!
        pause
        exit /b 1
    )
)

if "%compress_option%"=="2" (
    echo.
    echo Running quick test compression...
    echo This will process only 2 methods for testing purposes.
    echo.
    python compress_dataset.py ^
        --input_dir data/ModelNet40 ^
        --output_dir data/compressed_modelnet40_test ^
        --num_points 1024 ^
        --device cpu ^
        --methods binary_encoder_approx octree ^
        --slices 16 ^
        --octree_depth 6

    if errorlevel 1 (
        echo.
        echo Compression failed!
        pause
        exit /b 1
    )

    REM Update path for comparison
    set compressed_dir=data/compressed_modelnet40_test
)

if "%compress_option%"=="3" (
    echo.
    echo Enter methods separated by spaces:
    echo Available: binary_encoder_distance binary_encoder_approx octree binary_octree
    echo            binary_octree_sc voxel_grid kdtree bsp_tree rle_voxel
    echo            quantized_points adaptive_voxel
    echo.
    set /p custom_methods="Methods: "

    python compress_dataset.py ^
        --input_dir data/ModelNet40 ^
        --output_dir data/compressed_modelnet40 ^
        --num_points 2048 ^
        --device cpu ^
        --methods %custom_methods%

    if errorlevel 1 (
        echo.
        echo Compression failed!
        pause
        exit /b 1
    )
)

if "%compress_option%"=="4" (
    echo.
    echo Skipping compression step.
    echo.
)

if not "%compressed_dir%"=="" (
    set output_dir=data/compressed_modelnet40
)
if "%compressed_dir%"=="" (
    set compressed_dir=data/compressed_modelnet40
)

REM Step 2: Compare methods
echo.
echo ================================================================================
echo STEP 2: Compare Methods
echo ================================================================================
echo.
echo This will analyze compressed data and generate comparison reports.
echo.
set /p run_compare="Do you want to run the comparison? (y/n): "

if /i "%run_compare%"=="y" (
    echo.
    echo Running comparison analysis...
    echo.
    python compare_methods.py ^
        --compressed_dir %compressed_dir% ^
        --original_dir data/ModelNet40 ^
        --output_dir compression_comparison ^
        --num_points 2048

    if errorlevel 1 (
        echo.
        echo Comparison failed!
        pause
        exit /b 1
    )

    echo.
    echo ================================================================================
    echo RESULTS
    echo ================================================================================
    echo.
    echo Results saved to: compression_comparison/
    echo.
    echo Files generated:
    echo   - comparison_results.json       : Detailed metrics
    echo   - comparison_summary.txt         : Human-readable report
    echo   - figures/                       : Visualization plots
    echo.
    echo Opening summary report...
    type compression_comparison\comparison_summary.txt
    echo.
)

echo.
echo ================================================================================
echo PIPELINE COMPLETE
echo ================================================================================
echo.
echo To view results:
echo   - Summary: type compression_comparison\comparison_summary.txt
echo   - Figures: start compression_comparison\figures
echo   - JSON: notepad compression_comparison\comparison_results.json
echo.
pause
