"""
YOLOv1 PyTorch Implementation - Configuration
==============================================
Unified parameter management module

【Parts to modify when replacing dataset】
1. PathConfig: Modify data paths
2. ModelConfig.NUM_CLASSES: Change to your number of classes
3. DataConfig: Adjust data augmentation parameters as needed
"""

import os
import torch
from dataclasses import dataclass, field
from typing import List, Tuple


@dataclass
class PathConfig:
    """
    Path configuration

    【Replace Dataset】Modify the paths here to point to your data
    """
    ROOT_DIR: str = os.path.dirname(os.path.abspath(__file__))

    # ============================================================
    # 【Modification Point 1】Data directory - Change to your dataset path
    # ============================================================
    DATA_DIR: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data"
    ))

    # Images directory
    IMAGES_DIR: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data", "images"
    ))

    # Annotation file path (COCO JSON format)
    TRAIN_ANN: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data", "annotations", "train.json"
    ))

    VAL_ANN: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data", "annotations", "val.json"
    ))
    
    MODEL_DIR: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "models"
    ))
    
    OUTPUT_DIR: str = field(default_factory=lambda: os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "outputs"
    ))


@dataclass
class ModelConfig:
    """YOLOv1 model architecture configuration"""
    INPUT_SIZE: int = 448
    GRID_SIZE: int = 7
    NUM_BOXES: int = 2

    # ============================================================
    # 【Modification Point 2】Number of classes - Change to your dataset's class count
    # ============================================================
    NUM_CLASSES: int = 80  # COCO:80, VOC:20, Custom:based on your dataset
    
    PRETRAINED: bool = True
    BACKBONE: str = 'resnet18'  # 'resnet18', 'resnet34', 'resnet50'
    
    @property
    def OUTPUT_DEPTH(self) -> int:
        return self.NUM_BOXES * 5 + self.NUM_CLASSES


@dataclass
class TrainingConfig:
    """Training configuration"""
    BATCH_SIZE: int = 16
    LEARNING_RATE: float = 0.001
    WEIGHT_DECAY: float = 0.0005
    MOMENTUM: float = 0.9
    EPOCHS: int = 100
    SEED: int = 42
    NUM_WORKERS: int = 4
    LR_MILESTONES: List[int] = field(default_factory=lambda: [60, 80])
    LR_GAMMA: float = 0.1
    PRINT_FREQ: int = 10
    SAVE_FREQ: int = 10
    DEVICE: str = 'cuda' if torch.cuda.is_available() else 'cpu'


@dataclass
class LossConfig:
    """Loss function weights"""
    LAMBDA_COORD: float = 5.0
    LAMBDA_NOOBJ: float = 0.5
    LAMBDA_OBJ: float = 1.0
    LAMBDA_CLASS: float = 1.0


@dataclass
class DataConfig:
    """Data configuration"""
    TRAIN_RATIO: float = 0.8
    VAL_RATIO: float = 0.1
    USE_AUGMENTATION: bool = True
    FLIP_PROB: float = 0.5
    COLOR_JITTER: bool = True
    BRIGHTNESS: float = 0.2
    CONTRAST: float = 0.2
    SATURATION: float = 0.2
    HUE: float = 0.1
    SCALE_RANGE: Tuple[float, float] = (0.8, 1.2)
    MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass
class YOLOv1Config:
    """YOLOv1 main configuration class"""
    paths: PathConfig = field(default_factory=PathConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    data: DataConfig = field(default_factory=DataConfig)
    
    def __post_init__(self):
        os.makedirs(self.paths.DATA_DIR, exist_ok=True)
        os.makedirs(self.paths.MODEL_DIR, exist_ok=True)
        os.makedirs(self.paths.OUTPUT_DIR, exist_ok=True)
    
    def print_config(self):
        print("=" * 60)
        print("YOLOv1 PyTorch Configuration")
        print("=" * 60)
        print(f"\n📁 Paths: {self.paths.DATA_DIR}")
        print(f"🏗️  Model: {self.model.INPUT_SIZE}x{self.model.INPUT_SIZE}, "
              f"Grid={self.model.GRID_SIZE}, Classes={self.model.NUM_CLASSES}")
        print(f"🎯 Training: BS={self.training.BATCH_SIZE}, "
              f"LR={self.training.LEARNING_RATE}, Device={self.training.DEVICE}")
        print("=" * 60)


DEFAULT_CONFIG = YOLOv1Config()
