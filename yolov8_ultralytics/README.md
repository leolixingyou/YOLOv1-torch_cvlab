# YOLOv8 Training with Ultralytics

Train YOLOv8 object detection model on COCO mini dataset using the official Ultralytics library.

## Quick Start

### 1. Install Ultralytics
```bash
pip3 install ultralytics
```

### 2. Convert COCO to YOLO format
```bash
python3 convert_coco_to_yolo.py
```

This will create:
- `coco_mini_yolo/images/` - Training images
- `coco_mini_yolo/labels/` - YOLO format labels
- `coco_mini_yolo/data.yaml` - Dataset configuration

### 3. Train YOLOv8
```bash
python3 train_yolov8.py
```

Training parameters:
- **Model**: YOLOv8n (nano) - Fastest, good for quick training
- **Epochs**: 50
- **Batch size**: 16
- **Image size**: 640×640
- **Optimizer**: AdamW

### 4. Results

After training completes:
- **Model weights**: `runs/train/yolov8n_coco_mini/weights/best.pt`
- **Training plots**: `runs/train/yolov8n_coco_mini/`
- **Validation metrics**: mAP, Precision, Recall
- **Test predictions**: `runs/predict/test/`

---

## YOLOv8 Model Variants

| Model | Size | mAP | Speed | Best for |
|-------|------|-----|-------|----------|
| YOLOv8n | 3.2M | ⭐⭐ | 🚀🚀🚀 | Real-time, edge devices |
| YOLOv8s | 11.2M | ⭐⭐⭐ | 🚀🚀 | Balanced |
| YOLOv8m | 25.9M | ⭐⭐⭐⭐ | 🚀 | High accuracy |
| YOLOv8l | 43.7M | ⭐⭐⭐⭐⭐ | ⚡ | Maximum accuracy |
| YOLOv8x | 68.2M | ⭐⭐⭐⭐⭐ | ⚡ | Best performance |

To use a different model, change `yolov8n.pt` to `yolov8s.pt`, `yolov8m.pt`, etc. in `train_yolov8.py`.

---

## Custom Training

Edit `train_yolov8.py` to customize training:

```python
results = model.train(
    data='coco_mini_yolo/data.yaml',
    epochs=100,              # Increase for better results
    imgsz=640,               # Image size
    batch=32,                # Increase if GPU allows
    lr0=0.01,                # Initial learning rate
    device='cuda',           # or 'cpu'
)
```

---

## Inference

### Python API
```python
from ultralytics import YOLO

# Load model
model = YOLO('runs/train/yolov8n_coco_mini/weights/best.pt')

# Run inference
results = model.predict('image.jpg', conf=0.25, save=True)

# Print results
for r in results:
    print(f"Detected {len(r.boxes)} objects")
```

### Command Line
```bash
yolo predict model=runs/train/yolov8n_coco_mini/weights/best.pt source=image.jpg
```

---

## Export Model

Export to different formats:

```python
from ultralytics import YOLO

model = YOLO('runs/train/yolov8n_coco_mini/weights/best.pt')

# ONNX
model.export(format='onnx')

# TensorRT
model.export(format='engine')

# CoreML (for iOS)
model.export(format='coreml')

# TFLite (for mobile)
model.export(format='tflite')
```

---

## Project Structure

```
yolov8_ultralytics/
├── README.md                       # This file
├── convert_coco_to_yolo.py        # COCO to YOLO converter
├── train_yolov8.py                # Training script
│
├── coco_mini_yolo/                # Dataset (YOLO format)
│   ├── images/                    # Training images
│   ├── labels/                    # YOLO format labels
│   └── data.yaml                  # Dataset config
│
└── runs/                          # Training outputs
    ├── train/                     # Training results
    │   └── yolov8n_coco_mini/
    │       ├── weights/           # Model weights
    │       ├── results.png        # Training curves
    │       └── confusion_matrix.png
    └── predict/                   # Prediction results
        └── test/
```

---

## Advantages of YOLOv8 (Ultralytics)

✅ **Easy to use** - Simple Python API
✅ **Pre-trained models** - Transfer learning from COCO
✅ **Fast training** - Optimized training pipeline
✅ **Built-in data augmentation** - Mosaic, mixup, etc.
✅ **Export support** - ONNX, TensorRT, CoreML, TFLite
✅ **Active development** - Regular updates and improvements
✅ **Comprehensive docs** - Excellent documentation

---

## Comparison: YOLOv1 vs YOLOv8

| Feature | YOLOv1 (Our Implementation) | YOLOv8 (Ultralytics) |
|---------|----------------------------|----------------------|
| Architecture | Single stage, 7×7 grid | Multi-scale, anchor-free |
| Backbone | ResNet18/34/50 | CSPDarknet + C2f |
| mAP (COCO) | ~40-50% | ~50-70% |
| Speed | 45 FPS | 80+ FPS |
| Training | Custom implementation | Production-ready |
| Export | PyTorch only | ONNX, TRT, CoreML, etc. |

---

## Troubleshooting

### CUDA Out of Memory
```python
# Reduce batch size
batch=8  # or 4
```

### Low mAP
- Train for more epochs (100+)
- Use larger model (YOLOv8s or YOLOv8m)
- Add more training data
- Check data quality

### Slow Training
- Use GPU if available
- Reduce image size to 416 or 320
- Use smaller model (YOLOv8n)
- Reduce batch size

---

## References

- **YOLOv8 Paper**: [YOLOv8: Real-Time Object Detection](https://docs.ultralytics.com/)
- **Ultralytics GitHub**: https://github.com/ultralytics/ultralytics
- **Documentation**: https://docs.ultralytics.com/

---

**Happy Training! 🚀**
