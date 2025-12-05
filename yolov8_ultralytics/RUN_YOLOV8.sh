#!/bin/bash

# YOLOv8 Training Script with Environment Fix
# This script sets up the environment and runs YOLOv8 training

echo "============================================================"
echo "YOLOv8 Training - Environment Setup"
echo "============================================================"

# Set library paths for CUDA
export LD_LIBRARY_PATH=/usr/local/lib/python3.10/dist-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH

# Downgrade numpy to fix compatibility
echo "Fixing NumPy version..."
pip3 install --user "numpy<2.0" --quiet

# Navigate to project directory
cd /home/cvlab/xyli/docker/temp/files/yolov8_ultralytics

# Run training with GPU
echo ""
echo "Starting YOLOv8 training..."
echo "============================================================"

python3 << 'EOF'
from ultralytics import YOLO

print("Loading YOLOv8n model...")
model = YOLO('yolov8n.pt')

print("Starting training...")
results = model.train(
    data='coco_mini_yolo/data.yaml',
    epochs=20,
    imgsz=640,
    batch=16,
    device=0,  # Use GPU 0
    project='runs/train',
    name='yolov8n_coco_mini',
    exist_ok=True,
    verbose=True
)

print("\n✅ Training complete!")
print(f"Results saved to: runs/train/yolov8n_coco_mini")
EOF

echo ""
echo "============================================================"
echo "✅ Done!"
echo "============================================================"
