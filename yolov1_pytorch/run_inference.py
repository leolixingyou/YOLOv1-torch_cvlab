"""
Quick inference script to test trained YOLOv1 model
"""

import os
import glob
from inference import YOLOv1Detector, visualize_detections, COCO_CLASSES

def main():
    # Model path
    model_path = "models/best_model.pth"

    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        return

    print("🔧 Loading model...")
    detector = YOLOv1Detector(model_path)

    # Get some test images from training data
    image_dir = "data/images"
    image_files = sorted(glob.glob(os.path.join(image_dir, "*.jpg")))[:5]  # Test first 5 images

    if not image_files:
        print(f"❌ No images found in {image_dir}")
        return

    print(f"\n🔍 Running inference on {len(image_files)} images...\n")

    # Create output directory
    os.makedirs("outputs/inference_results", exist_ok=True)

    for idx, image_path in enumerate(image_files, 1):
        image_name = os.path.basename(image_path)
        print(f"[{idx}/{len(image_files)}] Processing {image_name}...")

        # Detect objects
        detections, original_image = detector.detect(image_path, conf_threshold=0.3)

        print(f"  ✅ Detected {len(detections)} objects")

        # Print detections
        for i, det in enumerate(detections, 1):
            class_id = det['class_id']
            class_name = COCO_CLASSES[class_id] if class_id < len(COCO_CLASSES) else f"Class {class_id}"
            conf = det['confidence']
            print(f"     {i}. {class_name} (conf: {conf:.3f})")

        # Save visualization
        output_path = f"outputs/inference_results/{image_name.replace('.jpg', '_detection.png')}"
        visualize_detections(original_image, detections, output_path=output_path)
        print(f"  📊 Saved to {output_path}\n")

    print("=" * 60)
    print("✅ Inference complete!")
    print(f"📁 Results saved in: outputs/inference_results/")
    print("=" * 60)

if __name__ == "__main__":
    main()
