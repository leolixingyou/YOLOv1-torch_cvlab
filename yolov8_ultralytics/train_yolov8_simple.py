"""
YOLOv8 Training Script - Simplified Version
Train YOLOv8 on COCO mini dataset (CPU-safe)
"""

import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''  # Force CPU to avoid CUDA issues

from ultralytics import YOLO

def train_yolov8_simple():
    """Train YOLOv8 on COCO mini dataset - CPU mode"""

    print("=" * 60)
    print("YOLOv8 Training - Ultralytics (CPU Mode)")
    print("=" * 60)

    # Load YOLOv8 model (nano version)
    print(f"\n📦 Loading YOLOv8n model...")
    model = YOLO('yolov8n.pt')

    # Dataset configuration
    data_yaml = 'coco_mini_yolo/data.yaml'
    print(f"📊 Dataset: {data_yaml}")
    print(f"\n🚀 Starting training (CPU mode)...")
    print("=" * 60)

    # Train with minimal settings for fast completion
    results = model.train(
        data=data_yaml,
        epochs=10,              # Reduced for CPU training
        imgsz=320,              # Smaller image size for CPU
        batch=4,                # Small batch for CPU
        device='cpu',           # Force CPU
        project='runs/train',
        name='yolov8n_coco_mini_cpu',
        exist_ok=True,
        pretrained=True,
        workers=2,              # Reduced workers
        plots=True,
        save=True,
        verbose=True,
    )

    print("\n" + "=" * 60)
    print("✅ Training complete!")
    print(f"📁 Results: runs/train/yolov8n_coco_mini_cpu")
    print("=" * 60)

    return results


if __name__ == "__main__":
    train_yolov8_simple()
