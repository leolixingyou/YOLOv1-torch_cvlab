# YOLOv1 PyTorch Implementation

A complete PyTorch implementation of YOLOv1 (You Only Look Once) object detection model with training and inference capabilities.

## Table of Contents
- [Environment Setup](#environment-setup)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Training](#training)
- [Inference](#inference)
- [Results](#results)

---

## Environment Setup

### System Requirements
- **OS**: Linux / Windows / macOS
- **Python**: 3.8 - 3.11
- **GPU**: NVIDIA GPU with CUDA (optional but recommended)
- **RAM**: 8GB+ (16GB+ recommended)

### Installation Steps

#### 1. Create Virtual Environment
```bash
python3 -m venv yolo_env
source yolo_env/bin/activate  # Linux/Mac
# OR yolo_env\Scripts\activate  # Windows
# OR docker images
```

#### 2. Install PyTorch
**For GPU (CUDA 12.8):**
```bash
pip3 install torch==2.8.0 torchvision==0.14.1 --index-url https://download.pytorch.org/whl/cu128
```

**For CPU:**
```bash
pip3 install torch torchvision
```

#### 3. Install Dependencies
```bash
pip3 install -r requirements.txt
```

#### 4. Verify Installation
```bash
python3 -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available())"
```
# 
---

## Project Structure

```
yolov1_pytorch/
├── README.md                    # This file
├── requirements.txt             # Dependencies
│
├── config.py                    # Configuration
├── model.py                     # YOLOv1 model
├── dataset.py                   # COCO dataset
├── loss.py                      # Loss function
├── train.py                     # Training script
├── inference.py                 # Inference utils
├── run_inference.py             # Quick inference
│
├── data/
│   ├── images/                 # 100 COCO images
│   └── annotations/            # train.json, val.json
│
├── models/
│   └── best_model.pth          # Trained model (2GB)
│
└── outputs/
    ├── training_history.json
    └── inference_results/       # Detection images
```

---

## Quick Start

### 1. Check Data
```bash
ls data/images/ | wc -l  # Should show 100 images
ls data/annotations/     # Should have train.json and val.json
```

### 2. Train Model
```bash
python3 train.py
```

Trains for 5 epochs (demo), saves model to `models/best_model.pth`

### 3. Run Inference
```bash
python3 run_inference.py
```

Generates detection results in `outputs/inference_results/`

---

## Training

### Basic Training
```bash
python3 train.py
```

### Customize Training

Edit `train.py` (line 464-472):
```python
config = YOLOv1Config()
config.training.EPOCHS = 100          # Number of epochs
config.training.BATCH_SIZE = 16       # Batch size
config.training.LEARNING_RATE = 0.001 # Learning rate
config.training.NUM_WORKERS = 4       # Data workers
```

### Configuration Options

Edit `config.py`:

**Model Settings** (line 58-70):
```python
INPUT_SIZE: int = 448      # Input size
GRID_SIZE: int = 7         # Grid 7×7
NUM_BOXES: int = 2         # Boxes per cell
NUM_CLASSES: int = 80      # COCO classes
BACKBONE: str = 'resnet18' # resnet18/34/50
```

**Training Settings** (line 78-92):
```python
BATCH_SIZE: int = 16       # Batch size
LEARNING_RATE: float = 0.001
EPOCHS: int = 100
DEVICE: str = 'cuda'       # or 'cpu'
```

### Backbone Options

| Backbone | Parameters | Speed | Accuracy |
|----------|-----------|-------|----------|
| ResNet18 | 258M | Fast | Good |
| ResNet34 | 272M | Medium | Better |
| ResNet50 | 340M | Slower | Best |

---

## Inference

### Quick Inference
```bash
python3 run_inference.py
```

### Custom Inference
```python
from inference import YOLOv1Detector, visualize_detections

detector = YOLOv1Detector('models/best_model.pth')
detections, image = detector.detect('image.jpg', conf_threshold=0.3)

for det in detections:
    print(f"Class {det['class_id']}: {det['confidence']:.3f}")

visualize_detections(image, detections, 'output.png')
```

---

## Results

### Training Output
- Model: `models/best_model.pth` (2GB)
- History: `outputs/training_history.json`
- Logs: `training_real_coco.log`

### Inference Output
Detection results in `outputs/inference_results/`:
```
000000001146_detection.png
000000005802_detection.png
...
```

---

## Troubleshooting

### CUDA Out of Memory
```python
# Reduce batch size in train.py
config.training.BATCH_SIZE = 4  # or 2
```

### Missing Dependencies
```bash
pip3 install torch torchvision numpy Pillow matplotlib opencv-python pycocotools
```

### CPU Training (Slow)
- Use smaller model: `BACKBONE = 'resnet18'`
- Reduce epochs: `EPOCHS = 5`
- Consider Google Colab for free GPU

---

## System Requirements

### Minimal (CPU)
- Python 3.8+
- 8GB RAM
- 5GB disk

### Recommended (GPU)
- Python 3.10
- NVIDIA GPU 6GB+ VRAM
- 16GB RAM
- CUDA 11.7+

### Optimal
- NVIDIA RTX 3090/4090 or A6000
- 32GB RAM
- CUDA 12.0+

---

## COCO Dataset

- **Images**: 100 COCO images (448×448)
- **Format**: COCO JSON
- **Classes**: 80 categories

### 80 COCO Classes
person, bicycle, car, motorcycle, airplane, bus, train, truck, boat, traffic light, fire hydrant, stop sign, parking meter, bench, bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe, backpack, umbrella, handbag, tie, suitcase, frisbee, skis, snowboard, sports ball, kite, baseball bat, baseball glove, skateboard, surfboard, tennis racket, bottle, wine glass, cup, fork, knife, spoon, bowl, banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake, chair, couch, potted plant, bed, dining table, toilet, tv, laptop, mouse, remote, keyboard, cell phone, microwave, oven, toaster, sink, refrigerator, book, clock, vase, scissors, teddy bear, hair drier, toothbrush

---

## References

- **Paper**: [You Only Look Once: Unified, Real-Time Object Detection](https://arxiv.org/abs/1506.02640)
- **Published**: CVPR 2016
- **Author**: Joseph Redmon et al.

---

## Quick Commands

```bash
# Setup
python3 -m venv yolo_env && source yolo_env/bin/activate
pip3 install -r requirements.txt

# Train
python3 train.py

# Inference
python3 run_inference.py

# Check GPU
nvidia-smi
```

---

**Happy Training! 🚀**
