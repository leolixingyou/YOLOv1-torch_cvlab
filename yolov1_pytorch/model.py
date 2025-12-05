"""
YOLOv1 PyTorch Implementation - Model
======================================
YOLOv1 network in PyTorch

NumPy vs PyTorch Comparison:
┌──────────────────┬─────────────────────────┬──────────────────────────────┐
│ Component        │ NumPy Implementation    │ PyTorch Implementation       │
├──────────────────┼─────────────────────────┼──────────────────────────────┤
│ Conv2D           │ Hand-written im2col+mul │ nn.Conv2d                    │
│ BatchNorm        │ Hand-written mean/var   │ nn.BatchNorm2d               │
│ MaxPool          │ reshape + max           │ nn.MaxPool2d                 │
│ Dense            │ Hand-written matmul     │ nn.Linear                    │
│ LeakyReLU        │ np.where                │ nn.LeakyReLU                 │
│ Dropout          │ Hand-written mask       │ nn.Dropout                   │
│ Forward pass     │ Manual layer calls      │ nn.Sequential or forward()   │
│ Backward pass    │ Manual implementation   │ Auto differentiation         │
│ Param init       │ Hand-written He init    │ Pretrained or auto init      │
│ GPU support      │ Not supported           │ .to(device)                  │
└──────────────────┴─────────────────────────┴──────────────────────────────┘

Model Architecture:
=========
Using pretrained ResNet as backbone, replacing final classification layer with YOLO detection head

Input: (B, 3, 448, 448)
  ↓
[Backbone: ResNet18/34/50 (pretrained)]
  ↓
Feature Map: (B, 512/2048, 14, 14)
  ↓
[Detection Head: Conv + Dense]
  ↓
Output: (B, S, S, 5*B + C) = (B, 7, 7, 90)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from typing import Tuple, Optional

from config import YOLOv1Config, DEFAULT_CONFIG


# ============================================================================
# Basic Modules
# ============================================================================

class ConvBlock(nn.Module):
    """
    Convolution Block: Conv + BatchNorm + LeakyReLU

    [Corresponds to NumPy version]
    NumPy version needs to implement Conv2D, BatchNorm2D, LeakyReLU separately
    and manually call each layer's forward

    PyTorch uses nn.Sequential to automatically chain them
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0
    ):
        super().__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1, inplace=True)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


# ============================================================================
# YOLOv1 Backbone
# ============================================================================

class DarknetBackbone(nn.Module):
    """
    Simplified Darknet Backbone

    [Corresponds to NumPy version]
    Corresponds to the convolution layers in NumPy version's YOLOv1 class
    But here uses a deeper network with standard implementation
    """
    
    def __init__(self):
        super().__init__()
        
        self.features = nn.Sequential(
            # Block 1
            ConvBlock(3, 64, 7, stride=2, padding=3),
            nn.MaxPool2d(2, 2),
            
            # Block 2
            ConvBlock(64, 192, 3, padding=1),
            nn.MaxPool2d(2, 2),
            
            # Block 3
            ConvBlock(192, 128, 1),
            ConvBlock(128, 256, 3, padding=1),
            ConvBlock(256, 256, 1),
            ConvBlock(256, 512, 3, padding=1),
            nn.MaxPool2d(2, 2),
            
            # Block 4
            *[nn.Sequential(
                ConvBlock(512, 256, 1),
                ConvBlock(256, 512, 3, padding=1)
            ) for _ in range(4)],
            ConvBlock(512, 512, 1),
            ConvBlock(512, 1024, 3, padding=1),
            nn.MaxPool2d(2, 2),
            
            # Block 5
            ConvBlock(1024, 512, 1),
            ConvBlock(512, 1024, 3, padding=1),
            ConvBlock(1024, 512, 1),
            ConvBlock(512, 1024, 3, padding=1),
            ConvBlock(1024, 1024, 3, padding=1),
            ConvBlock(1024, 1024, 3, stride=2, padding=1),
            
            # Block 6
            ConvBlock(1024, 1024, 3, padding=1),
            ConvBlock(1024, 1024, 3, padding=1),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


class ResNetBackbone(nn.Module):
    """
    Using pretrained ResNet as Backbone

    [Recommended for use]
    Pretrained models can greatly improve performance and convergence speed
    """

    def __init__(self, backbone_name: str = 'resnet18', pretrained: bool = True):
        super().__init__()

        # Load pretrained model
        if backbone_name == 'resnet18':
            resnet = models.resnet18(weights='IMAGENET1K_V1' if pretrained else None)
            self.out_channels = 512
        elif backbone_name == 'resnet34':
            resnet = models.resnet34(weights='IMAGENET1K_V1' if pretrained else None)
            self.out_channels = 512
        elif backbone_name == 'resnet50':
            resnet = models.resnet50(weights='IMAGENET1K_V1' if pretrained else None)
            self.out_channels = 2048
        else:
            raise ValueError(f"Unknown backbone: {backbone_name}")

        # Remove final classification layer
        self.features = nn.Sequential(*list(resnet.children())[:-2])
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x)


# ============================================================================
# Detection Head
# ============================================================================

class DetectionHead(nn.Module):
    """
    YOLO detection head

    Converts backbone output feature map to detection results
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        num_boxes: int = 2,
        grid_size: int = 7
    ):
        super().__init__()

        self.S = grid_size
        self.B = num_boxes
        self.C = num_classes
        self.output_size = self.S * self.S * (5 * self.B + self.C)

        # Convolutional layers
        self.conv = nn.Sequential(
            ConvBlock(in_channels, 1024, 3, padding=1),
            ConvBlock(1024, 1024, 3, stride=2, padding=1),
            ConvBlock(1024, 1024, 3, padding=1),
            ConvBlock(1024, 1024, 3, padding=1),
        )

        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(1024 * self.S * self.S, 4096),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, self.output_size)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) backbone output

        Returns:
            out: (B, S, S, 5*B + C) detection results
        """
        B = x.size(0)

        x = self.conv(x)
        x = self.fc(x)

        x = x.view(B, self.S, self.S, 5 * self.B + self.C)

        return x


# ============================================================================
# Complete YOLOv1 Model
# ============================================================================

class YOLOv1(nn.Module):
    """
    Complete YOLOv1 model

    [Corresponds to NumPy version]
    NumPy version needs:
    - Manual implementation of each layer
    - Manual calls to forward/backward
    - Manual parameter and gradient management

    PyTorch version:
    - Uses nn.Module for automatic management
    - Automatic differentiation for gradient computation
    - GPU acceleration support
    - Can use pretrained models
    """
    
    def __init__(self, config: YOLOv1Config = None):
        super().__init__()
        
        self.config = config if config else DEFAULT_CONFIG

        # Backbone
        if self.config.model.BACKBONE.startswith('resnet'):
            self.backbone = ResNetBackbone(
                self.config.model.BACKBONE,
                self.config.model.PRETRAINED
            )
            backbone_out = self.backbone.out_channels
        else:
            self.backbone = DarknetBackbone()
            backbone_out = 1024

        # Adaptation layer (adjust feature map size)
        self.adapt = nn.Sequential(
            ConvBlock(backbone_out, 1024, 3, padding=1),
            nn.AdaptiveAvgPool2d((self.config.model.GRID_SIZE, self.config.model.GRID_SIZE))
        )

        # Detection head
        self.head = nn.Sequential(
            ConvBlock(1024, 1024, 3, padding=1),
            ConvBlock(1024, 1024, 3, padding=1),
            nn.Flatten(),
            nn.Linear(1024 * self.config.model.GRID_SIZE ** 2, 4096),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, self.config.model.GRID_SIZE ** 2 * self.config.model.OUTPUT_DEPTH)
        )

        # Initialize detection head weights
        self._init_weights()
        
        print(f"🏗️  YOLOv1 Model initialized:")
        print(f"   Backbone: {self.config.model.BACKBONE}")
        print(f"   Output: ({self.config.model.GRID_SIZE}, {self.config.model.GRID_SIZE}, "
              f"{self.config.model.OUTPUT_DEPTH})")
    
    def _init_weights(self):
        """Initialize weights"""
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        S = self.config.model.GRID_SIZE
        D = self.config.model.OUTPUT_DEPTH

        # Backbone
        x = self.backbone(x)

        # Adaptation layer
        x = self.adapt(x)

        # Detection head
        x = self.head(x)

        # Reshape
        x = x.view(B, S, S, D)

        return x


# Helper functions
# ============================================================================

def create_model(config: YOLOv1Config = None) -> nn.Module:
    """
    Create model

    Args:
        config: configuration object
    Returns:
        model: YOLOv1 model
    """
    return YOLOv1(config)


def count_parameters(model: nn.Module) -> int:
    """Count model parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ============================================================================
# Testing
# ============================================================================

if __name__ == "__main__":
    config = YOLOv1Config()
    config.model.NUM_CLASSES = 20  # VOC

    print("=" * 60)
    print("Testing YOLOv1 Model (PyTorch)")
    print("=" * 60)

    # Test complete model
    model = YOLOv1(config)

    # Create random input
    x = torch.randn(2, 3, 448, 448)

    # Forward pass
    with torch.no_grad():
        output = model(x)

    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Expected: (2, {config.model.GRID_SIZE}, {config.model.GRID_SIZE}, "
          f"{config.model.OUTPUT_DEPTH})")
    print(f"Parameters: {count_parameters(model):,}")

    # Test backward pass
    print("\n" + "-" * 40)
    print("Testing backward pass...")

    output = model(x)
    loss = output.sum()
    loss.backward()

    print("✅ Backward pass successful!")
    print("\n✅ Model test completed!")
