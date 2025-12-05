"""
YOLOv1 PyTorch Implementation - Training Script
================================================
PyTorch version's training script

NumPy version vs PyTorch version comparison:
┌──────────────────┬─────────────────────────┬──────────────────────────────┐
│ Feature          │ NumPy Implementation    │ PyTorch Implementation        │
├──────────────────┼─────────────────────────┼──────────────────────────────┤
│ Training loop    │ Manual implementation   │ Standard PyTorch loop         │
│ Backward pass    │ Call model.backward()   │ loss.backward()               │
│ Parameter update │ Manual Adam update      │ optimizer.step()              │
│ LR scheduling    │ Manual adjustment       │ lr_scheduler.step()           │
│ GPU training     │ Not supported           │ model.to(device)              │
│ Mixed precision  │ Not supported           │ torch.cuda.amp                │
│ Gradient clipping│ Manual implementation   │ torch.nn.utils.clip_grad_norm │
│ Model saving     │ np.savez                │ torch.save                    │
│ TensorBoard      │ Not supported           │ Native support                │
└──────────────────┴─────────────────────────┴──────────────────────────────┘
"""

import os
import time
import json
import numpy as np
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import MultiStepLR
from torch.cuda.amp import autocast, GradScaler

from config import YOLOv1Config, DEFAULT_CONFIG
from dataset import COCODataset, create_demo_data
from model import YOLOv1, create_model, count_parameters
from loss import YOLOv1Loss


class Trainer:
    """
    PyTorch trainer

    [Corresponds to NumPy version]
    NumPy version needs:
    - Manual backward pass implementation
    - Manual parameter updates
    - No GPU support

    PyTorch version:
    - Automatic differentiation
    - Automatic optimizer updates
    - GPU acceleration
    - Mixed precision training
    """

    def __init__(self, config: YOLOv1Config = None):
        self.config = config if config else DEFAULT_CONFIG

        # Set device
        self.device = torch.device(self.config.training.DEVICE)
        print(f"🖥️  Using device: {self.device}")

        # Set random seed
        self._set_seed()

        # Components
        self.model: Optional[nn.Module] = None
        self.loss_fn: Optional[nn.Module] = None
        self.optimizer: Optional[optim.Optimizer] = None
        self.scheduler: Optional[MultiStepLR] = None
        self.scaler: Optional[GradScaler] = None  # Mixed precision

        self.train_loader: Optional[DataLoader] = None
        self.val_loader: Optional[DataLoader] = None

        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rate': []
        }

        self.best_val_loss = float('inf')
        self.start_epoch = 1

    def _set_seed(self):
        """Set random seed"""
        seed = self.config.training.SEED
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    
    def setup(self):
        """Setup training environment"""
        print("=" * 60)
        print("YOLOv1 PyTorch Training Setup")
        print("=" * 60)

        # 1. Prepare data
        print("\n📊 Setting up data...")
        self._setup_data()

        # 2. Create model
        print("\n🏗️  Creating model...")
        self.model = create_model(self.config)
        self.model = self.model.to(self.device)
        print(f"   Parameters: {count_parameters(self.model):,}")

        # 3. Loss function
        print("\n⚖️  Creating loss function...")
        self.loss_fn = YOLOv1Loss(self.config)

        # 4. Optimizer
        print("\n🔧 Creating optimizer...")
        self.optimizer = optim.SGD(
            self.model.parameters(),
            lr=self.config.training.LEARNING_RATE,
            momentum=self.config.training.MOMENTUM,
            weight_decay=self.config.training.WEIGHT_DECAY
        )

        # 5. Learning rate scheduler
        self.scheduler = MultiStepLR(
            self.optimizer,
            milestones=self.config.training.LR_MILESTONES,
            gamma=self.config.training.LR_GAMMA
        )

        # 6. Mixed precision (if using GPU)
        if self.device.type == 'cuda':
            self.scaler = GradScaler()
            print("   Mixed precision: enabled")

        print("\n✅ Setup complete!")

    def _setup_data(self):
        """Setup data loaders"""
        # Using real COCO data - no need to create demo data
        # create_demo_data(self.config)

        # Create datasets
        train_dataset = COCODataset(
            images_dir=self.config.paths.IMAGES_DIR,
            ann_file=self.config.paths.TRAIN_ANN,
            config=self.config,
            train=True
        )
        
        val_dataset = COCODataset(
            images_dir=self.config.paths.IMAGES_DIR,
            ann_file=self.config.paths.VAL_ANN,
            config=self.config,
            train=False
        )

        # Create DataLoaders
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config.training.BATCH_SIZE,
            shuffle=True,
            num_workers=self.config.training.NUM_WORKERS,
            pin_memory=True,
            drop_last=True
        )

        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.config.training.BATCH_SIZE,
            shuffle=False,
            num_workers=self.config.training.NUM_WORKERS,
            pin_memory=True
        )

        print(f"   Train: {len(train_dataset)} samples, {len(self.train_loader)} batches")
        print(f"   Val:   {len(val_dataset)} samples, {len(self.val_loader)} batches")

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Train one epoch

        [Corresponds to NumPy version]
        NumPy version needs:
        - Manual model.forward() calls
        - Manual loss.backward() calls
        - Manual parameter updates

        PyTorch version:
        - Uses standard training loop
        - Automatic differentiation
        - Automatic optimizer updates
        """
        self.model.train()

        total_loss = 0.0
        loss_components = {'coord': 0, 'obj': 0, 'noobj': 0, 'class': 0}
        num_batches = 0

        for batch_idx, (images, targets) in enumerate(self.train_loader):
            # Move to device
            images = images.to(self.device)
            targets = targets.to(self.device)

            # Zero gradients
            self.optimizer.zero_grad()

            # Forward pass (mixed precision)
            if self.scaler:
                with autocast():
                    predictions = self.model(images)
                    loss, loss_dict = self.loss_fn(predictions, targets)

                # Backward pass
                self.scaler.scale(loss).backward()

                # Gradient clipping
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

                # Update parameters
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                predictions = self.model(images)
                loss, loss_dict = self.loss_fn(predictions, targets)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

            # Accumulate loss
            total_loss += loss.item()
            for key in loss_components:
                loss_components[key] += loss_dict[key]
            num_batches += 1

            # Print progress
            if (batch_idx + 1) % self.config.training.PRINT_FREQ == 0:
                print(f"  Batch [{batch_idx + 1}/{len(self.train_loader)}] "
                      f"Loss: {loss.item():.4f}")

        # Calculate average loss
        metrics = {
            'loss': total_loss / num_batches,
            **{k: v / num_batches for k, v in loss_components.items()}
        }

        return metrics

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """
        Validate model

        [Corresponds to NumPy version]
        NumPy version needs manual eval mode setting
        PyTorch uses @torch.no_grad() decorator to automatically disable gradients
        """
        self.model.eval()
        
        total_loss = 0.0
        num_batches = 0
        
        for images, targets in self.val_loader:
            images = images.to(self.device)
            targets = targets.to(self.device)
            
            predictions = self.model(images)
            loss, _ = self.loss_fn(predictions, targets)
            
            total_loss += loss.item()
            num_batches += 1
        
        return {'loss': total_loss / num_batches if num_batches > 0 else 0.0}
    
    def train(self, num_epochs: int = None):
        """
        Complete training loop

        Args:
            num_epochs: number of training epochs
        """
        if num_epochs is None:
            num_epochs = self.config.training.EPOCHS

        print("\n" + "=" * 60)
        print("Starting Training")
        print("=" * 60)

        for epoch in range(self.start_epoch, num_epochs + 1):
            epoch_start = time.time()

            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"\nEpoch {epoch}/{num_epochs} (lr={current_lr:.6f})")
            print("-" * 40)

            # Training
            train_metrics = self.train_epoch(epoch)

            # Validation
            val_metrics = self.validate()

            # Learning rate scheduling
            self.scheduler.step()

            # Record history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['learning_rate'].append(current_lr)

            epoch_time = time.time() - epoch_start

            print(f"\n  Train Loss: {train_metrics['loss']:.4f}")
            print(f"  Val Loss:   {val_metrics['loss']:.4f}")
            print(f"  Time:       {epoch_time:.2f}s")

            # Save best model
            if val_metrics['loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['loss']
                self.save_checkpoint(
                    os.path.join(self.config.paths.MODEL_DIR, 'best_model.pth'),
                    epoch
                )
                print(f"  📌 Best model saved!")

            # Periodic save
            if epoch % self.config.training.SAVE_FREQ == 0:
                self.save_checkpoint(
                    os.path.join(self.config.paths.MODEL_DIR, f'checkpoint_epoch{epoch}.pth'),
                    epoch
                )

        print("\n" + "=" * 60)
        print("Training Complete!")
        print(f"Best Validation Loss: {self.best_val_loss:.4f}")
        print("=" * 60)

    def save_checkpoint(self, path: str, epoch: int):
        """
        Save checkpoint

        [Corresponds to NumPy version]
        NumPy uses np.savez for saving
        PyTorch uses torch.save, supports more complete state saving
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': {
                'num_classes': self.config.model.NUM_CLASSES,
                'grid_size': self.config.model.GRID_SIZE,
                'num_boxes': self.config.model.NUM_BOXES
            }
        }
        
        if self.scaler:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str):
        """Load checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_val_loss = checkpoint['best_val_loss']
        self.start_epoch = checkpoint['epoch'] + 1

        if self.scaler and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        print(f"📂 Loaded checkpoint from epoch {checkpoint['epoch']}")

    def save_history(self):
        """Save training history"""
        history_path = os.path.join(self.config.paths.OUTPUT_DIR, 'training_history.json')
        os.makedirs(os.path.dirname(history_path), exist_ok=True)

        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)

        print(f"📊 Training history saved to {history_path}")


# ============================================================================
# Inference functions
# ============================================================================

def decode_predictions(
    predictions: torch.Tensor,
    config: YOLOv1Config,
    conf_threshold: float = 0.5,
    nms_threshold: float = 0.4
) -> list:
    """
    Decode prediction results

    Args:
        predictions: (B, S, S, 5*B + C)
        config: configuration object
        conf_threshold: confidence threshold
        nms_threshold: NMS threshold

    Returns:
        detections: list of detection results
    """
    B = predictions.size(0)
    S = config.model.GRID_SIZE
    num_B = config.model.NUM_BOXES
    C = config.model.NUM_CLASSES

    detections = []

    for b in range(B):
        pred = predictions[b]
        boxes = []

        for i in range(S):
            for j in range(S):
                for box_idx in range(num_B):
                    idx = box_idx * 5
                    x, y, w, h, conf = pred[i, j, idx:idx+5]

                    if conf < conf_threshold:
                        continue

                    class_probs = pred[i, j, num_B * 5:]
                    class_idx = class_probs.argmax()
                    class_prob = class_probs[class_idx]

                    score = conf * class_prob

                    if score < conf_threshold:
                        continue

                    # Convert to absolute coordinates
                    cx = (j + x) / S
                    cy = (i + y) / S

                    boxes.append({
                        'bbox': [cx - w/2, cy - h/2, cx + w/2, cy + h/2],
                        'score': score.item(),
                        'class': class_idx.item()
                    })

        detections.append(boxes)

    return detections


# ============================================================================
# Main function
# ============================================================================

def main():
    """Main function"""
    # Create configuration
    config = YOLOv1Config()
    # Use real COCO data with 80 classes (DO NOT override to 3!)
    # config.model.NUM_CLASSES = 3  # REMOVED - using real COCO with 80 classes
    config.training.EPOCHS = 20  # Train for 20 epochs
    config.training.BATCH_SIZE = 4
    config.training.NUM_WORKERS = 0  # Single process for demo

    config.print_config()

    # Create trainer
    trainer = Trainer(config)

    # Setup training environment
    trainer.setup()

    # Start training
    trainer.train()

    # Save history
    trainer.save_history()


if __name__ == "__main__":
    main()
