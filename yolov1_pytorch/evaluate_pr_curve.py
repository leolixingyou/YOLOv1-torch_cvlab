"""
Evaluation Script - Generate PR Curve for YOLOv1
================================================
Calculate Precision-Recall curve and mAP on validation set
"""

import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import json
from collections import defaultdict

from inference import YOLOv1Detector
from dataset import COCODataset
from config import YOLOv1Config
from torch.utils.data import DataLoader


def calculate_iou(box1, box2):
    """
    Calculate IoU between two boxes [x1, y1, x2, y2]
    """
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


def evaluate_model(model_path, config, iou_threshold=0.5):
    """
    Evaluate model on validation set

    Returns:
        pr_data: dict with precision-recall data for each class
        mAP: mean Average Precision
    """
    print("=" * 60)
    print("YOLOv1 Evaluation - PR Curve Generation")
    print("=" * 60)

    # Load model
    print(f"\n📦 Loading model from {model_path}...")
    detector = YOLOv1Detector(model_path, config)

    # Load validation dataset
    print(f"\n📊 Loading validation dataset...")
    val_dataset = COCODataset(
        images_dir=config.paths.IMAGES_DIR,
        ann_file=config.paths.VAL_ANN,
        config=config,
        train=False
    )

    print(f"   Validation samples: {len(val_dataset)}")

    # Store all predictions and ground truths
    all_predictions = defaultdict(list)  # class_id -> [(confidence, is_correct), ...]
    class_gt_counts = defaultdict(int)   # class_id -> num_gt_boxes

    print(f"\n🔍 Running inference on validation set...")

    # Run inference on all validation images
    for idx in tqdm(range(len(val_dataset)), desc="Evaluating"):
        # Get ground truth
        image_tensor, target = val_dataset[idx]
        img_id = val_dataset.image_ids[idx]
        img_info = val_dataset.images[img_id]
        img_path = f"{val_dataset.images_dir}/{img_info['file_name']}"

        # Extract ground truth boxes
        gt_boxes = []
        S = config.model.GRID_SIZE
        B = config.model.NUM_BOXES

        for i in range(S):
            for j in range(S):
                if target[i, j, 4] > 0:  # Has object
                    # Get bbox
                    x_offset = target[i, j, 0]
                    y_offset = target[i, j, 1]
                    w = target[i, j, 2]
                    h = target[i, j, 3]

                    # Convert to absolute coordinates
                    x_center = (j + x_offset) / S
                    y_center = (i + y_offset) / S

                    x1 = max(0, x_center - w/2)
                    y1 = max(0, y_center - h/2)
                    x2 = min(1, x_center + w/2)
                    y2 = min(1, y_center + h/2)

                    # Get class
                    class_probs = target[i, j, B*5:]
                    class_id = int(torch.argmax(class_probs))

                    gt_boxes.append({
                        'bbox': [x1, y1, x2, y2],
                        'class_id': class_id,
                        'matched': False
                    })
                    class_gt_counts[class_id] += 1

        # Run detection
        detections, _ = detector.detect(img_path, conf_threshold=0.01)  # Low threshold to get all

        # Match predictions with ground truth
        for det in detections:
            class_id = det['class_id']
            confidence = det['confidence']
            pred_box = det['bbox']

            # Find best matching GT box of same class
            best_iou = 0
            best_gt_idx = -1

            for gt_idx, gt in enumerate(gt_boxes):
                if gt['class_id'] == class_id and not gt['matched']:
                    iou = calculate_iou(pred_box, gt['bbox'])
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = gt_idx

            # Check if match is valid
            is_correct = False
            if best_iou >= iou_threshold and best_gt_idx >= 0:
                is_correct = True
                gt_boxes[best_gt_idx]['matched'] = True

            all_predictions[class_id].append((confidence, is_correct))

    print(f"\n📈 Calculating Precision-Recall curves...")

    # Calculate PR curve for each class
    pr_data = {}
    average_precisions = []

    for class_id in sorted(all_predictions.keys()):
        if class_gt_counts[class_id] == 0:
            continue

        # Sort predictions by confidence (descending)
        preds = sorted(all_predictions[class_id], key=lambda x: x[0], reverse=True)

        # Calculate precision and recall at each threshold
        precisions = []
        recalls = []

        tp = 0
        fp = 0
        num_gt = class_gt_counts[class_id]

        for conf, is_correct in preds:
            if is_correct:
                tp += 1
            else:
                fp += 1

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / num_gt if num_gt > 0 else 0

            precisions.append(precision)
            recalls.append(recall)

        # Calculate Average Precision (area under PR curve)
        ap = 0
        if len(recalls) > 0:
            # Use 11-point interpolation
            for t in np.linspace(0, 1, 11):
                precisions_above_t = [p for p, r in zip(precisions, recalls) if r >= t]
                if len(precisions_above_t) > 0:
                    ap += max(precisions_above_t) / 11

        pr_data[class_id] = {
            'precisions': precisions,
            'recalls': recalls,
            'ap': ap,
            'num_predictions': len(preds),
            'num_gt': num_gt
        }

        average_precisions.append(ap)

    # Calculate mAP
    mAP = np.mean(average_precisions) if len(average_precisions) > 0 else 0

    print(f"\n✅ Evaluation complete!")
    print(f"   mAP@{iou_threshold}: {mAP:.4f}")
    print(f"   Classes evaluated: {len(pr_data)}")

    return pr_data, mAP


def plot_pr_curves(pr_data, mAP, output_path='outputs/pr_curve.png'):
    """
    Plot Precision-Recall curves
    """
    from inference import COCO_CLASSES

    plt.figure(figsize=(12, 8))

    # Plot PR curve for each class (limit to classes with most detections)
    sorted_classes = sorted(pr_data.items(),
                          key=lambda x: x[1]['num_predictions'],
                          reverse=True)[:10]  # Top 10 classes

    for class_id, data in sorted_classes:
        class_name = COCO_CLASSES[class_id] if class_id < len(COCO_CLASSES) else f"Class {class_id}"
        plt.plot(data['recalls'], data['precisions'],
                label=f"{class_name} (AP={data['ap']:.3f})",
                linewidth=2)

    plt.xlabel('Recall', fontsize=14)
    plt.ylabel('Precision', fontsize=14)
    plt.title(f'Precision-Recall Curves (mAP@0.5 = {mAP:.4f})', fontsize=16)
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.xlim([0, 1])
    plt.ylim([0, 1])

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n📊 PR curve saved to {output_path}")

    # Also plot average PR curve
    plt.figure(figsize=(10, 8))

    all_precisions = []
    all_recalls = []

    for data in pr_data.values():
        all_precisions.extend(data['precisions'])
        all_recalls.extend(data['recalls'])

    # Bin by recall values
    recall_bins = np.linspace(0, 1, 100)
    precision_means = []

    for r_bin in recall_bins:
        bin_precisions = [p for p, r in zip(all_precisions, all_recalls)
                         if abs(r - r_bin) < 0.05]
        if bin_precisions:
            precision_means.append(np.mean(bin_precisions))
        else:
            precision_means.append(0)

    plt.plot(recall_bins, precision_means, 'b-', linewidth=3, label='Average PR')
    plt.fill_between(recall_bins, precision_means, alpha=0.3)

    plt.xlabel('Recall', fontsize=14)
    plt.ylabel('Precision', fontsize=14)
    plt.title(f'Average Precision-Recall Curve (mAP@0.5 = {mAP:.4f})', fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.xlim([0, 1])
    plt.ylim([0, 1])

    plt.tight_layout()
    avg_pr_path = output_path.replace('.png', '_average.png')
    plt.savefig(avg_pr_path, dpi=300, bbox_inches='tight')
    print(f"📊 Average PR curve saved to {avg_pr_path}")


def save_metrics(pr_data, mAP, output_path='outputs/evaluation_metrics.json'):
    """
    Save evaluation metrics to JSON
    """
    from inference import COCO_CLASSES

    metrics = {
        'mAP@0.5': float(mAP),
        'num_classes_evaluated': len(pr_data),
        'per_class_metrics': {}
    }

    for class_id, data in pr_data.items():
        class_name = COCO_CLASSES[class_id] if class_id < len(COCO_CLASSES) else f"Class {class_id}"
        metrics['per_class_metrics'][class_name] = {
            'class_id': class_id,
            'AP': float(data['ap']),
            'num_predictions': data['num_predictions'],
            'num_ground_truth': data['num_gt']
        }

    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"💾 Metrics saved to {output_path}")


def main():
    """Main evaluation function"""
    # Configuration
    config = YOLOv1Config()
    model_path = "models/best_model.pth"

    # Evaluate model
    pr_data, mAP = evaluate_model(model_path, config, iou_threshold=0.5)

    # Plot PR curves
    plot_pr_curves(pr_data, mAP, output_path='outputs/pr_curve.png')

    # Save metrics
    save_metrics(pr_data, mAP, output_path='outputs/evaluation_metrics.json')

    print("\n" + "=" * 60)
    print("✅ Evaluation complete!")
    print(f"📊 mAP@0.5: {mAP:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
