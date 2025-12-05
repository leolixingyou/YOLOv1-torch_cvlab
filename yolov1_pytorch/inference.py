"""
YOLOv1 PyTorch Implementation - Inference Script
=================================================
Load trained model and perform object detection on images
"""

import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from typing import List, Tuple
import os

from model import YOLOv1
from config import YOLOv1Config, DEFAULT_CONFIG


class YOLOv1Detector:
    """
    YOLOv1 Object Detector

    Loads trained model and performs inference on images
    """

    def __init__(self, model_path: str, config: YOLOv1Config = None):
        """
        Initialize detector

        Args:
            model_path: Path to trained model (.pth file)
            config: Configuration object
        """
        self.config = config if config else DEFAULT_CONFIG
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        print(f"Loading model from {model_path}")
        print(f"Using device: {self.device}")

        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)

        # Create model
        from model import create_model
        self.model = create_model(self.config)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()

        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((self.config.model.INPUT_SIZE, self.config.model.INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.config.data.MEAN,
                               std=self.config.data.STD)
        ])

        print("✅ Detector initialized successfully!")

    def preprocess_image(self, image_path: str) -> Tuple[torch.Tensor, Image.Image]:
        """
        Load and preprocess image

        Args:
            image_path: Path to image file

        Returns:
            image_tensor: Preprocessed tensor (1, 3, 448, 448)
            original_image: Original PIL Image
        """
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0)  # Add batch dimension
        image_tensor = image_tensor.to(self.device)

        return image_tensor, image

    def parse_predictions(
        self,
        predictions: torch.Tensor,
        conf_threshold: float = 0.3,
        nms_threshold: float = 0.5
    ) -> List[dict]:
        """
        Parse YOLO predictions into bounding boxes

        Args:
            predictions: Model output (7, 7, 90)
            conf_threshold: Confidence threshold
            nms_threshold: NMS IoU threshold

        Returns:
            List of detected objects with format:
            {
                'class_id': int,
                'class_name': str,
                'confidence': float,
                'bbox': [x1, y1, x2, y2]  # Normalized coordinates
            }
        """
        S = self.config.model.GRID_SIZE
        B = self.config.model.NUM_BOXES

        predictions = predictions.cpu()
        boxes = []

        for i in range(S):
            for j in range(S):
                cell = predictions[i, j]

                # Check both bounding boxes
                for b in range(B):
                    idx = b * 5
                    x_offset = cell[idx].item()
                    y_offset = cell[idx+1].item()
                    w = cell[idx+2].item()
                    h = cell[idx+3].item()
                    conf = cell[idx+4].item()

                    if conf < conf_threshold:
                        continue

                    # Convert to absolute coordinates
                    x_center = (j + x_offset) / S
                    y_center = (i + y_offset) / S

                    # Clip to valid range
                    w = max(0, min(1, w))
                    h = max(0, min(1, h))

                    # Convert to corner coordinates
                    x1 = max(0, x_center - w/2)
                    y1 = max(0, y_center - h/2)
                    x2 = min(1, x_center + w/2)
                    y2 = min(1, y_center + h/2)

                    # Get class
                    class_probs = cell[B*5:]
                    class_id = torch.argmax(class_probs).item()
                    class_conf = class_probs[class_id].item()

                    # Final confidence
                    final_conf = conf * class_conf

                    if final_conf < conf_threshold:
                        continue

                    boxes.append({
                        'class_id': int(class_id),
                        'confidence': float(final_conf),
                        'bbox': [float(x1), float(y1), float(x2), float(y2)]
                    })

        # Apply NMS
        boxes = self._non_max_suppression(boxes, nms_threshold)

        return boxes

    def _non_max_suppression(self, boxes: List[dict], iou_threshold: float) -> List[dict]:
        """
        Apply Non-Maximum Suppression

        Args:
            boxes: List of detected boxes
            iou_threshold: IoU threshold for NMS

        Returns:
            Filtered boxes
        """
        if len(boxes) == 0:
            return []

        # Sort by confidence
        boxes = sorted(boxes, key=lambda x: x['confidence'], reverse=True)

        keep = []
        while len(boxes) > 0:
            # Keep highest confidence box
            best = boxes.pop(0)
            keep.append(best)

            # Remove overlapping boxes
            boxes = [
                box for box in boxes
                if self._compute_iou(best['bbox'], box['bbox']) < iou_threshold
                or best['class_id'] != box['class_id']
            ]

        return keep

    def _compute_iou(self, box1: List[float], box2: List[float]) -> float:
        """Compute IoU between two boxes"""
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2

        # Intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)

        inter_area = max(0, x2_i - x1_i) * max(0, y2_i - y1_i)

        # Union
        box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
        box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
        union_area = box1_area + box2_area - inter_area

        return inter_area / (union_area + 1e-6)

    def detect(self, image_path: str, conf_threshold: float = 0.3) -> List[dict]:
        """
        Detect objects in image

        Args:
            image_path: Path to image
            conf_threshold: Confidence threshold

        Returns:
            List of detections
        """
        # Preprocess
        image_tensor, original_image = self.preprocess_image(image_path)

        # Inference
        with torch.no_grad():
            predictions = self.model(image_tensor)[0]  # (7, 7, 90)

        # Parse predictions
        detections = self.parse_predictions(predictions, conf_threshold)

        return detections, original_image


# COCO class names (80 classes)
COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
    'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]


def visualize_detections(image: Image.Image, detections: List[dict], output_path: str = None):
    """
    Visualize detections on image

    Args:
        image: PIL Image
        detections: List of detections
        output_path: Path to save visualization (optional)
    """
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
    except ImportError:
        print("⚠️ matplotlib not installed. Cannot visualize. Install with: pip install matplotlib")
        return

    fig, ax = plt.subplots(1, figsize=(12, 8))
    ax.imshow(image)

    img_w, img_h = image.size

    for det in detections:
        x1, y1, x2, y2 = det['bbox']
        class_id = det['class_id']
        conf = det['confidence']

        # Convert to pixel coordinates
        x1_px = x1 * img_w
        y1_px = y1 * img_h
        x2_px = x2 * img_w
        y2_px = y2 * img_h

        width = x2_px - x1_px
        height = y2_px - y1_px

        # Draw bounding box
        rect = patches.Rectangle(
            (x1_px, y1_px), width, height,
            linewidth=2, edgecolor='red', facecolor='none'
        )
        ax.add_patch(rect)

        # Add label
        class_name = COCO_CLASSES[class_id] if class_id < len(COCO_CLASSES) else f"Class {class_id}"
        label = f"{class_name}: {conf:.2f}"
        ax.text(x1_px, y1_px-5, label,
                bbox=dict(facecolor='red', alpha=0.7),
                fontsize=10, color='white')

    plt.axis('off')
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✅ Visualization saved to {output_path}")

    plt.show()


def main():
    """
    Example usage
    """
    # Configuration
    model_path = "models/best_model.pth"

    # Check if model exists
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        print("Please train the model first by running: python train.py")
        return

    # Initialize detector
    detector = YOLOv1Detector(model_path)

    # Example: Detect objects in an image
    # Replace with your image path
    image_path = "test_image.jpg"

    if not os.path.exists(image_path):
        print(f"\n⚠️  No test image found at {image_path}")
        print("Please provide an image path to test inference.")
        print("\nExample usage:")
        print("  detector = YOLOv1Detector('models/best_model.pth')")
        print("  detections, image = detector.detect('your_image.jpg')")
        print("  visualize_detections(image, detections)")
        return

    print(f"\n🔍 Detecting objects in {image_path}...")

    # Perform detection
    detections, original_image = detector.detect(image_path, conf_threshold=0.3)

    # Print results
    print(f"\n✅ Detected {len(detections)} objects:")
    print("=" * 60)

    for i, det in enumerate(detections, 1):
        class_id = det['class_id']
        class_name = COCO_CLASSES[class_id] if class_id < len(COCO_CLASSES) else f"Class {class_id}"
        conf = det['confidence']
        bbox = det['bbox']

        print(f"{i}. {class_name}")
        print(f"   Confidence: {conf:.3f}")
        print(f"   BBox: ({bbox[0]:.3f}, {bbox[1]:.3f}, {bbox[2]:.3f}, {bbox[3]:.3f})")

    # Visualize
    print("\n📊 Generating visualization...")
    visualize_detections(original_image, detections, output_path="detection_result.png")

    print("\n✅ Inference complete!")


if __name__ == "__main__":
    main()
