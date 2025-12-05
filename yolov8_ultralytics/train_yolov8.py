"""
YOLOv8 Training Script using Ultralytics
Train YOLOv8 on COCO mini dataset
"""

from ultralytics import YOLO
import torch

def train_yolov8():
    """Train YOLOv8 on COCO mini dataset"""

    print("=" * 60)
    print("YOLOv8 Training - Ultralytics")
    print("=" * 60)

    # Check CUDA
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n🔧 Device: {device}")
    if device == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # Load YOLOv8 model (nano version for fast training)
    print(f"\n📦 Loading YOLOv8n (nano) model...")
    model = YOLO('yolov8n.pt')  # Pre-trained on COCO

    # Dataset configuration
    data_yaml = 'coco_mini_yolo/data.yaml'

    print(f"\n📊 Dataset: {data_yaml}")
    print(f"\n🚀 Starting training...")
    print("=" * 60)

    # Train the model
    results = model.train(
        data=data_yaml,
        epochs=50,              # Number of epochs
        imgsz=640,              # Image size
        batch=16,               # Batch size (adjust based on GPU)
        device=device,          # Use GPU if available
        project='runs/train',   # Save directory
        name='yolov8n_coco_mini',  # Experiment name
        exist_ok=True,          # Overwrite if exists
        pretrained=True,        # Use pretrained weights
        optimizer='AdamW',      # Optimizer
        lr0=0.01,              # Initial learning rate
        lrf=0.01,              # Final learning rate
        momentum=0.937,         # Momentum
        weight_decay=0.0005,    # Weight decay
        warmup_epochs=3,        # Warmup epochs
        warmup_momentum=0.8,    # Warmup momentum
        box=7.5,               # Box loss weight
        cls=0.5,               # Class loss weight
        dfl=1.5,               # DFL loss weight
        plots=True,            # Generate plots
        save=True,             # Save checkpoints
        save_period=10,        # Save checkpoint every N epochs
        cache=False,           # Cache images
        workers=8,             # Number of workers
        verbose=True,          # Verbose output
    )

    print("\n" + "=" * 60)
    print("✅ Training complete!")
    print(f"📁 Results saved to: runs/train/yolov8n_coco_mini")
    print("=" * 60)

    return results


def validate_model():
    """Validate the trained model"""

    print("\n" + "=" * 60)
    print("📊 Validating model...")
    print("=" * 60)

    # Load best model
    model = YOLO('runs/train/yolov8n_coco_mini/weights/best.pt')

    # Validate
    metrics = model.val(data='coco_mini_yolo/data.yaml')

    print(f"\n📈 Validation Results:")
    print(f"   mAP50: {metrics.box.map50:.4f}")
    print(f"   mAP50-95: {metrics.box.map:.4f}")
    print(f"   Precision: {metrics.box.mp:.4f}")
    print(f"   Recall: {metrics.box.mr:.4f}")

    return metrics


def test_inference():
    """Test inference on a sample image"""

    print("\n" + "=" * 60)
    print("🔍 Testing inference...")
    print("=" * 60)

    # Load best model
    model = YOLO('runs/train/yolov8n_coco_mini/weights/best.pt')

    # Get first image from dataset
    import glob
    images = glob.glob('coco_mini_yolo/images/*.jpg')
    if images:
        test_img = images[0]
        print(f"\n📷 Test image: {test_img}")

        # Run inference
        results = model.predict(
            test_img,
            save=True,
            save_txt=True,
            conf=0.25,
            project='runs/predict',
            name='test'
        )

        print(f"✅ Detection complete!")
        print(f"   Detected {len(results[0].boxes)} objects")
        print(f"   Results saved to: runs/predict/test")
    else:
        print("❌ No test images found")


if __name__ == "__main__":
    # Train model
    results = train_yolov8()

    # Validate model
    metrics = validate_model()

    # Test inference
    test_inference()

    print("\n" + "=" * 60)
    print("🎉 All done!")
    print("=" * 60)
