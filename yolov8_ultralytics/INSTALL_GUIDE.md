# YOLOv8 Ultralytics - Installation and Training Guide

## Issue: PyTorch Version Conflict

The current system has multiple PyTorch versions:
- `/home/cvlab/.local/lib/python3.10/site-packages/torch/` (version 1.13.1) - Used by ultralytics
- System PyTorch (version 2.8.0) - Used by YOLOv1 training

This causes `libcudnn.so.8` missing error when trying to run ultralytics.

---

## Solution 1: Create Clean Virtual Environment (Recommended)

```bash
# Navigate to yolov8_ultralytics directory
cd /home/cvlab/xyli/docker/temp/files/yolov8_ultralytics

# Create new virtual environment
python3 -m venv yolov8_env

# Activate environment
source yolov8_env/bin/activate

# Install PyTorch with CUDA 12.8
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# Install ultralytics
pip3 install ultralytics

# Train YOLOv8
python3 train_yolov8.py
```

---

## Solution 2: Use Docker (Best for Clean Environment)

```bash
# Pull ultralytics Docker image
docker pull ultralytics/ultralytics:latest

# Run training in Docker
docker run --gpus all -v $(pwd):/workspace ultralytics/ultralytics:latest \
    yolo train data=/workspace/coco_mini_yolo/data.yaml model=yolov8n.pt epochs=50 imgsz=640
```

---

## Solution 3: Fix Current Environment

```bash
# Remove conflicting torch
pip3 uninstall torch torchvision -y

# Reinstall correct version
pip3 install torch==2.8.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu128

# Reinstall ultralytics
pip3 install ultralytics --no-deps
pip3 install ultralytics
```

---

## Quick Test After Installation

```python
from ultralytics import YOLO

# Load pre-trained model
model = YOLO('yolov8n.pt')

# Check if it works
print("✅ Ultralytics loaded successfully!")
```

---

## Manual Training Commands

### Basic Training
```bash
cd /home/cvlab/xyli/docker/temp/files/yolov8_ultralytics
python3 train_yolov8.py
```

### Command Line Training
```bash
yolo train \
    data=coco_mini_yolo/data.yaml \
    model=yolov8n.pt \
    epochs=50 \
    imgsz=640 \
    batch=16 \
    device=0
```

### Python API Training
```python
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
results = model.train(
    data='coco_mini_yolo/data.yaml',
    epochs=50,
    imgsz=640,
    batch=16
)
```

---

## Files Created

✅ **convert_coco_to_yolo.py** - COCO to YOLO format converter
✅ **train_yolov8.py** - Full training script with validation
✅ **train_yolov8_simple.py** - Simplified training script
✅ **coco_mini_yolo/** - Dataset in YOLO format
✅ **coco_mini_yolo/data.yaml** - Dataset configuration
✅ **README.md** - Complete usage guide

---

## Alternative: Use YOLOv1 PyTorch Implementation

Since YOLOv1 PyTorch is already working correctly in your environment, you can continue using that instead:

```bash
cd /home/cvlab/xyli/docker/temp/files/yolov1_pytorch
python3 train.py
```

This avoids the torch version conflict issue entirely.

---

## Summary

**Current Status:**
- ✅ COCO data converted to YOLO format
- ✅ YOLOv8 training scripts created
- ❌ Cannot run due to PyTorch version conflict

**Best Solution:**
Create a new virtual environment or use Docker to avoid conflicts.

**Alternative:**
Use the YOLOv1 PyTorch implementation which is already working.
