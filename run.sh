#!/bin/bash

# Script to run the complete point cloud classification pipeline
# This script includes both training and testing phases

echo "=========================================="
echo "3D Point Cloud Classification"
echo "=========================================="

# Default parameters
EPOCHS=100
BATCH_SIZE=32
LEARNING_RATE=0.001
NUM_POINTS=2048
DEVICE="cuda"
SEED=42

# Parse command-line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --batch_size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --learning_rate)
            LEARNING_RATE="$2"
            shift 2
            ;;
        --num_points)
            NUM_POINTS="$2"
            shift 2
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1"
            shift
            ;;
    esac
done

# Create necessary directories
mkdir -p ./data
mkdir -p ./checkpoints
mkdir -p ./outputs
mkdir -p ./logs

echo ""
echo "=========================================="
echo "DOWNLOADING DATASET"
echo "=========================================="
echo "Descargando ModelNet-10 (si no existe)..."
python download_dataset.py ./data
if [ $? -ne 0 ]; then
    echo "Error al descargar dataset"
    exit 1
fi

echo ""
echo "=========================================="
echo "TRAINING PHASE"
echo "=========================================="
echo "Parameters:"
echo "  Epochs: $EPOCHS"
echo "  Batch Size: $BATCH_SIZE"
echo "  Learning Rate: $LEARNING_RATE"
echo "  Num Points: $NUM_POINTS"
echo "  Device: $DEVICE"
echo "  Seed: $SEED"
echo ""

# Run training
python main.py \
    --mode train \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --learning_rate $LEARNING_RATE \
    --num_points $NUM_POINTS \
    --device $DEVICE \
    --seed $SEED \
    --checkpoint_dir ./checkpoints \
    --output_dir ./outputs \
    --log_dir ./logs

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "TESTING PHASE"
    echo "=========================================="
    echo ""
    
    # Run testing with best checkpoint
    python main.py \
        --mode test \
        --checkpoint_path ./checkpoints/best_model.pt \
        --batch_size $BATCH_SIZE \
        --num_points $NUM_POINTS \
        --device $DEVICE \
        --seed $SEED \
        --output_dir ./outputs
    
    if [ $? -eq 0 ]; then
        echo ""
        echo "=========================================="
        echo "VISUALIZATION PHASE"
        echo "=========================================="
        echo ""
        
        # Run visualization
        python main.py \
            --mode visualize \
            --checkpoint_path ./checkpoints/best_model.pt \
            --num_points $NUM_POINTS \
            --device $DEVICE \
            --seed $SEED \
            --output_dir ./outputs
        
        echo ""
        echo "=========================================="
        echo "ALL PHASES COMPLETED SUCCESSFULLY!"
        echo "=========================================="
        echo ""
        echo "Results saved to:"
        echo "  - Checkpoints: ./checkpoints/"
        echo "  - Outputs: ./outputs/"
        echo "  - Logs: ./logs/"
        echo ""
    else
        echo "Visualization phase failed!"
        exit 1
    fi
else
    echo "Training phase failed!"
    exit 1
fi
