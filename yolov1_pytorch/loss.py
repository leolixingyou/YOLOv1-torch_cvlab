"""
YOLOv1 PyTorch Implementation - Loss Function
==============================================
PyTorch version's YOLOv1 loss function

NumPy version vs PyTorch version comparison:
┌──────────────────┬─────────────────────────┬──────────────────────────────┐
│ Feature          │ NumPy Implementation    │ PyTorch Implementation        │
├──────────────────┼─────────────────────────┼──────────────────────────────┤
│ Tensor ops       │ np.sum, np.max etc      │ torch.sum, torch.max etc      │
│ Gradient         │ Manual backward()       │ Automatic differentiation     │
│ GPU support      │ Not supported           │ Automatic support             │
│ IOU calculation  │ Hand-written NumPy      │ Hand-written PyTorch          │
│ Loss aggregation │ Manual summation        │ reduction parameter support   │
└──────────────────┴─────────────────────────┴──────────────────────────────┘

Loss function composition:
L = λ_coord * L_coord + L_obj + λ_noobj * L_noobj + L_class

1. L_coord: Coordinate loss (MSE of x, y, √w, √h)
2. L_obj: Object confidence loss
3. L_noobj: No-object confidence loss
4. L_class: Classification loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict

from config import YOLOv1Config, DEFAULT_CONFIG


class YOLOv1Loss(nn.Module):
    """
    YOLOv1 loss function

    [Corresponds to NumPy version]
    Same functionality as NumPy version's YOLOv1Loss
    Main differences:
    - Uses PyTorch tensor operations
    - No need for manual backward implementation (automatic differentiation)
    - Supports GPU computation
    """

    def __init__(self, config: YOLOv1Config = None):
        super().__init__()

        self.config = config if config else DEFAULT_CONFIG

        # Loss weights
        self.lambda_coord = self.config.loss.LAMBDA_COORD
        self.lambda_noobj = self.config.loss.LAMBDA_NOOBJ
        self.lambda_obj = self.config.loss.LAMBDA_OBJ
        self.lambda_class = self.config.loss.LAMBDA_CLASS

        # Model parameters
        self.S = self.config.model.GRID_SIZE
        self.B = self.config.model.NUM_BOXES
        self.C = self.config.model.NUM_CLASSES
    
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Calculate loss

        [Corresponds to NumPy version]
        NumPy version returns float and dict
        PyTorch version returns torch.Tensor (automatic differentiation enabled)

        Args:
            predictions: (B, S, S, 5*B + C) model predictions
            targets: (B, S, S, 5*B + C) ground truth labels

        Returns:
            total_loss: total loss (torch.Tensor)
            loss_dict: individual loss components (for logging)
        """
        batch_size = predictions.size(0)
        device = predictions.device

        # Parse predictions and targets
        pred_boxes = []
        for b in range(self.B):
            idx = b * 5
            pred_boxes.append(predictions[..., idx:idx+5])

        pred_class = predictions[..., self.B * 5:]

        target_box = targets[..., :5]
        target_class = targets[..., self.B * 5:]

        # Object masks
        obj_mask = (target_box[..., 4:5] > 0).float()  # (B, S, S, 1)
        noobj_mask = 1 - obj_mask

        # ============================================================
        # 1. Calculate IOU to select responsible predictor
        # ============================================================
        ious = []
        for b in range(self.B):
            iou = self._compute_iou(pred_boxes[b][..., :4], target_box[..., :4])
            ious.append(iou)
        
        ious = torch.stack(ious, dim=-1)  # (B, S, S, num_boxes)
        best_box_idx = ious.argmax(dim=-1)  # (B, S, S)

        # Responsible mask
        responsible_mask = torch.zeros(batch_size, self.S, self.S, self.B, device=device)
        for b in range(self.B):
            responsible_mask[..., b] = (best_box_idx == b).float()

        # ============================================================
        # 2. Coordinate loss
        # ============================================================
        coord_loss = torch.tensor(0.0, device=device)

        for b in range(self.B):
            pred_xy = pred_boxes[b][..., :2]
            pred_wh = pred_boxes[b][..., 2:4]

            target_xy = target_box[..., :2]
            target_wh = target_box[..., 2:4]

            resp = responsible_mask[..., b:b+1]

            # XY loss
            xy_loss = (obj_mask * resp * (pred_xy - target_xy) ** 2).sum()

            # WH loss (sqrt space)
            pred_wh_sqrt = torch.sign(pred_wh) * torch.sqrt(torch.abs(pred_wh) + 1e-6)
            target_wh_sqrt = torch.sqrt(target_wh + 1e-6)
            wh_loss = (obj_mask * resp * (pred_wh_sqrt - target_wh_sqrt) ** 2).sum()

            coord_loss = coord_loss + xy_loss + wh_loss

        coord_loss = self.lambda_coord * coord_loss / batch_size

        # ============================================================
        # 3. Confidence loss
        # ============================================================
        obj_loss = torch.tensor(0.0, device=device)
        noobj_loss = torch.tensor(0.0, device=device)

        for b in range(self.B):
            pred_conf = pred_boxes[b][..., 4:5]
            target_conf = target_box[..., 4:5]

            resp = responsible_mask[..., b:b+1]

            # Object loss
            obj_loss = obj_loss + (obj_mask * resp * (pred_conf - target_conf) ** 2).sum()

            # No-object loss
            noobj_loss = noobj_loss + (noobj_mask * pred_conf ** 2).sum()
            noobj_loss = noobj_loss + (obj_mask * (1 - resp) * pred_conf ** 2).sum()

        obj_loss = self.lambda_obj * obj_loss / batch_size
        noobj_loss = self.lambda_noobj * noobj_loss / batch_size

        # ============================================================
        # 4. Classification loss
        # ============================================================
        class_loss = (obj_mask * (pred_class - target_class) ** 2).sum()
        class_loss = self.lambda_class * class_loss / batch_size

        # ============================================================
        # Total loss
        # ============================================================
        total_loss = coord_loss + obj_loss + noobj_loss + class_loss
        
        loss_dict = {
            'total': total_loss.item(),
            'coord': coord_loss.item(),
            'obj': obj_loss.item(),
            'noobj': noobj_loss.item(),
            'class': class_loss.item()
        }
        
        return total_loss, loss_dict
    
    def _compute_iou(
        self,
        box1: torch.Tensor,
        box2: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculate IOU

        [Corresponds to NumPy version]
        Same as NumPy version's _compute_iou
        Uses PyTorch tensor operations

        Args:
            box1: (..., 4) [x, y, w, h] (x,y are relative offsets)
            box2: (..., 4) [x, y, w, h]

        Returns:
            iou: (...) IOU values
        """
        # Convert to corner format
        box1_x1 = box1[..., 0] - box1[..., 2] / 2
        box1_y1 = box1[..., 1] - box1[..., 3] / 2
        box1_x2 = box1[..., 0] + box1[..., 2] / 2
        box1_y2 = box1[..., 1] + box1[..., 3] / 2

        box2_x1 = box2[..., 0] - box2[..., 2] / 2
        box2_y1 = box2[..., 1] - box2[..., 3] / 2
        box2_x2 = box2[..., 0] + box2[..., 2] / 2
        box2_y2 = box2[..., 1] + box2[..., 3] / 2

        # Intersection
        inter_x1 = torch.max(box1_x1, box2_x1)
        inter_y1 = torch.max(box1_y1, box2_y1)
        inter_x2 = torch.min(box1_x2, box2_x2)
        inter_y2 = torch.min(box1_y2, box2_y2)

        inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * torch.clamp(inter_y2 - inter_y1, min=0)

        # Union
        box1_area = (box1_x2 - box1_x1) * (box1_y2 - box1_y1)
        box2_area = (box2_x2 - box2_x1) * (box2_y2 - box2_y1)
        union_area = box1_area + box2_area - inter_area

        # IOU
        iou = inter_area / (union_area + 1e-6)

        return iou


# ============================================================================
# Auxiliary loss functions
# ============================================================================

class FocalLoss(nn.Module):
    """
    Focal Loss (optional alternative for classification loss)

    Addresses class imbalance problem
    """
    
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pred: (B, S, S, C) predicted probabilities
            target: (B, S, S, C) target (one-hot)
        """
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pt = torch.exp(-bce)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce
        return focal_loss.mean()


class GIoULoss(nn.Module):
    """
    Generalized IoU Loss (optional alternative for coordinate loss)

    Better suited for bounding box regression than MSE
    """

    def forward(
        self,
        pred_box: torch.Tensor,
        target_box: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            pred_box: (B, S, S, 4) [x, y, w, h]
            target_box: (B, S, S, 4)
            mask: (B, S, S, 1) mask for cells with objects
        """
        # Convert to corner format
        pred_x1 = pred_box[..., 0] - pred_box[..., 2] / 2
        pred_y1 = pred_box[..., 1] - pred_box[..., 3] / 2
        pred_x2 = pred_box[..., 0] + pred_box[..., 2] / 2
        pred_y2 = pred_box[..., 1] + pred_box[..., 3] / 2

        target_x1 = target_box[..., 0] - target_box[..., 2] / 2
        target_y1 = target_box[..., 1] - target_box[..., 3] / 2
        target_x2 = target_box[..., 0] + target_box[..., 2] / 2
        target_y2 = target_box[..., 1] + target_box[..., 3] / 2

        # Intersection
        inter_x1 = torch.max(pred_x1, target_x1)
        inter_y1 = torch.max(pred_y1, target_y1)
        inter_x2 = torch.min(pred_x2, target_x2)
        inter_y2 = torch.min(pred_y2, target_y2)
        inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * torch.clamp(inter_y2 - inter_y1, min=0)

        # Union
        pred_area = (pred_x2 - pred_x1) * (pred_y2 - pred_y1)
        target_area = (target_x2 - target_x1) * (target_y2 - target_y1)
        union_area = pred_area + target_area - inter_area

        # Enclosing box
        enclose_x1 = torch.min(pred_x1, target_x1)
        enclose_y1 = torch.min(pred_y1, target_y1)
        enclose_x2 = torch.max(pred_x2, target_x2)
        enclose_y2 = torch.max(pred_y2, target_y2)
        enclose_area = (enclose_x2 - enclose_x1) * (enclose_y2 - enclose_y1)
        
        # GIoU
        iou = inter_area / (union_area + 1e-6)
        giou = iou - (enclose_area - union_area) / (enclose_area + 1e-6)
        
        # Loss
        loss = 1 - giou
        loss = (loss * mask.squeeze(-1)).sum() / (mask.sum() + 1e-6)

        return loss


# ============================================================================
# Testing
# ============================================================================

if __name__ == "__main__":
    config = YOLOv1Config()
    config.model.NUM_CLASSES = 20

    print("=" * 60)
    print("Testing YOLOv1 Loss (PyTorch)")
    print("=" * 60)

    loss_fn = YOLOv1Loss(config)

    B = 2
    S = config.model.GRID_SIZE
    D = config.model.OUTPUT_DEPTH

    # Create test data
    predictions = torch.randn(B, S, S, D)
    targets = torch.zeros(B, S, S, D)

    # Add one target
    targets[0, 3, 3, :5] = torch.tensor([0.5, 0.5, 0.2, 0.3, 1.0])
    targets[0, 3, 3, 5:10] = torch.tensor([0.5, 0.5, 0.2, 0.3, 1.0])
    targets[0, 3, 3, 10] = 1.0  # class 0

    # Calculate loss
    total_loss, loss_dict = loss_fn(predictions, targets)

    print(f"\nTotal Loss: {loss_dict['total']:.4f}")
    print(f"Coord Loss: {loss_dict['coord']:.4f}")
    print(f"Obj Loss: {loss_dict['obj']:.4f}")
    print(f"NoObj Loss: {loss_dict['noobj']:.4f}")
    print(f"Class Loss: {loss_dict['class']:.4f}")

    # Test backward pass
    print("\n" + "-" * 40)
    print("Testing backward pass...")

    predictions.requires_grad = True
    total_loss, _ = loss_fn(predictions, targets)
    total_loss.backward()

    print(f"Gradient shape: {predictions.grad.shape}")
    print(f"Gradient range: [{predictions.grad.min():.4f}, {predictions.grad.max():.4f}]")

    print("\n✅ Loss function test completed!")
