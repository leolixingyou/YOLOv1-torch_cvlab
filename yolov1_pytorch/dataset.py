"""
YOLOv1 PyTorch Implementation - Dataset & DataLoader
=====================================================
PyTorch version's data loader

This file contains:
1. COCODataset: Standard COCO format dataset
2. CustomDataset: Custom dataset template (shows how to replace data)
3. Data augmentation and target encoding

[How to replace with your own dataset]
================================================
Method 1: Use COCO format (recommended)
    - Convert annotations to COCO JSON format
    - Directly use COCODataset class

Method 2: Inherit from CustomDataset
    - Override _load_annotations() and _load_image() methods
    - Refer to CustomDataset class example

Annotation format requirements:
- image_id: Image ID
- bbox: [x, y, width, height] (top-left corner + size)
- category_id: Category ID
================================================

NumPy version vs PyTorch version comparison:
┌─────────────────┬──────────────────────┬─────────────────────────┐
│ Feature         │ NumPy Implementation │ PyTorch Implementation  │
├─────────────────┼──────────────────────┼─────────────────────────┤
│ Image loading   │ np.load()            │ PIL.Image + ToTensor    │
│ Resize          │ Hand-written bilinear│ torchvision.Resize      │
│ Normalization   │ (x - mean) / std     │ transforms.Normalize    │
│ Horizontal flip │ np.fliplr()          │ transforms.RandomHFlip  │
│ Color jitter    │ Hand-written bright. │ transforms.ColorJitter  │
│ Batch assembly  │ np.stack()           │ DataLoader automatic    │
│ Parallel load   │ Not supported        │ num_workers parameter   │
│ GPU transfer    │ Not supported        │ pin_memory=True         │
└─────────────────┴──────────────────────┴─────────────────────────┘
"""

import os
import json
import numpy as np
from PIL import Image
from typing import Dict, List, Tuple, Optional, Callable

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.transforms.functional as TF

from config import YOLOv1Config, DEFAULT_CONFIG


# ============================================================================
# Data Augmentation (PyTorch version)
# ============================================================================

class YOLOTransform:
    """
    YOLOv1 data augmentation

    [Corresponds to NumPy version]
    NumPy version's _augment() and _preprocess() methods
    PyTorch uses torchvision.transforms for the same functionality
    """

    def __init__(self, config: YOLOv1Config, train: bool = True):
        self.config = config
        self.train = train
        self.input_size = config.model.INPUT_SIZE

        # Normalization parameters
        self.mean = config.data.MEAN
        self.std = config.data.STD

    def __call__(
        self,
        image: Image.Image,
        bboxes: np.ndarray,
        labels: np.ndarray
    ) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
        """
        Apply transforms

        Args:
            image: PIL Image
            bboxes: (N, 4) [x, y, w, h]
            labels: (N,) class indices

        Returns:
            image: (3, H, W) tensor
            bboxes: (N, 4) normalized bboxes
            labels: (N,) class indices
        """
        orig_w, orig_h = image.size

        # Data augmentation during training
        if self.train and self.config.data.USE_AUGMENTATION:
            # 1. Horizontal flip
            if np.random.random() < self.config.data.FLIP_PROB:
                image = TF.hflip(image)
                if len(bboxes) > 0:
                    # Flip bbox: new_x = image_width - (old_x + old_width)
                    bboxes[:, 0] = orig_w - (bboxes[:, 0] + bboxes[:, 2])

            # 2. Color jitter
            if self.config.data.COLOR_JITTER:
                color_jitter = T.ColorJitter(
                    brightness=self.config.data.BRIGHTNESS,
                    contrast=self.config.data.CONTRAST,
                    saturation=self.config.data.SATURATION,
                    hue=self.config.data.HUE
                )
                image = color_jitter(image)

        # Resize to target size
        image = TF.resize(image, (self.input_size, self.input_size))

        # Adjust bbox coordinates
        if len(bboxes) > 0:
            bboxes = bboxes.astype(np.float32)  # Convert to float for scaling
            scale_x = self.input_size / orig_w
            scale_y = self.input_size / orig_h
            bboxes[:, 0] *= scale_x
            bboxes[:, 1] *= scale_y
            bboxes[:, 2] *= scale_x
            bboxes[:, 3] *= scale_y

        # Convert to Tensor and normalize
        image = TF.to_tensor(image)  # (3, H, W), [0, 1]
        image = TF.normalize(image, self.mean, self.std)

        return image, bboxes, labels


# ============================================================================
# Target Encoding (PyTorch version)
# ============================================================================

def encode_targets(
    bboxes: np.ndarray,
    labels: np.ndarray,
    config: YOLOv1Config
) -> torch.Tensor:
    """
    Encode annotations to YOLOv1 format

    [Corresponds to NumPy version]
    Same functionality as NumPy version's _encode_targets()
    Here output is PyTorch Tensor

    Args:
        bboxes: (N, 4) [x, y, w, h] pixel coordinates (scaled to INPUT_SIZE)
        labels: (N,) class indices
        config: configuration object

    Returns:
        target: (S, S, 5*B + C) tensor
    """
    S = config.model.GRID_SIZE
    B = config.model.NUM_BOXES
    C = config.model.NUM_CLASSES
    input_size = config.model.INPUT_SIZE

    target = torch.zeros((S, S, 5 * B + C), dtype=torch.float32)
    cell_size = input_size / S

    for i in range(len(bboxes)):
        bbox = bboxes[i]
        label = int(labels[i])

        # Convert to center coordinates
        x, y, w, h = bbox
        cx = x + w / 2
        cy = y + h / 2

        # Determine which grid cell
        cell_j = int(cx / cell_size)
        cell_i = int(cy / cell_size)
        cell_j = min(cell_j, S - 1)
        cell_i = min(cell_i, S - 1)

        # Calculate relative offset
        x_offset = (cx - cell_j * cell_size) / cell_size
        y_offset = (cy - cell_i * cell_size) / cell_size
        w_ratio = w / input_size
        h_ratio = h / input_size

        # Fill only if cell has no target
        if target[cell_i, cell_j, 4] == 0:
            for b in range(B):
                idx = b * 5
                target[cell_i, cell_j, idx:idx+5] = torch.tensor([
                    x_offset, y_offset, w_ratio, h_ratio, 1.0
                ])

            # Class one-hot
            target[cell_i, cell_j, 5*B + label] = 1.0

    return target


# ============================================================================
# COCO format dataset
# ============================================================================

class COCODataset(Dataset):
    """
    COCO format dataset

    [Method 1 to replace dataset]
    Convert your annotations to COCO JSON format, then use this class directly

    COCO JSON format:
    {
        "images": [
            {"id": 1, "file_name": "xxx.jpg", "width": 640, "height": 480},
            ...
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [x, y, w, h]},
            ...
        ],
        "categories": [
            {"id": 1, "name": "person"},
            ...
        ]
    }
    """

    def __init__(
        self,
        images_dir: str,
        ann_file: str,
        config: YOLOv1Config = None,
        train: bool = True
    ):
        """
        Args:
            images_dir: images directory path
            ann_file: COCO format annotation file path
            config: configuration object
            train: whether in training mode
        """
        self.config = config if config else DEFAULT_CONFIG
        self.images_dir = images_dir
        self.train = train

        # Load annotations
        with open(ann_file, 'r') as f:
            self.coco = json.load(f)

        # Build indices
        self.images = {img['id']: img for img in self.coco['images']}
        self.categories = {cat['id']: cat for cat in self.coco['categories']}

        # Map category_id to continuous index
        self.cat_id_to_idx = {
            cat['id']: idx for idx, cat in enumerate(self.coco['categories'])
        }

        # Organize annotations by image_id
        self.img_to_anns: Dict[int, List] = {}
        for ann in self.coco['annotations']:
            img_id = ann['image_id']
            if img_id not in self.img_to_anns:
                self.img_to_anns[img_id] = []
            self.img_to_anns[img_id].append(ann)

        self.image_ids = list(self.images.keys())

        # Data augmentation
        self.transform = YOLOTransform(self.config, train=train)

        print(f"📊 COCODataset: {len(self.image_ids)} images, "
              f"{len(self.coco['annotations'])} annotations")

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get single sample

        [Corresponds to NumPy version]
        Same as NumPy version's __getitem__, but:
        - Uses PIL to load images
        - Uses torchvision for transforms
        - Returns PyTorch Tensor
        """
        img_id = self.image_ids[idx]
        img_info = self.images[img_id]

        # Load image
        img_path = os.path.join(self.images_dir, img_info['file_name'])
        image = Image.open(img_path).convert('RGB')

        # Get annotations
        annotations = self.img_to_anns.get(img_id, [])
        bboxes = []
        labels = []

        for ann in annotations:
            bbox = ann['bbox']  # [x, y, w, h]
            cat_idx = self.cat_id_to_idx[ann['category_id']]
            bboxes.append(bbox)
            labels.append(cat_idx)

        bboxes = np.array(bboxes) if bboxes else np.zeros((0, 4))
        labels = np.array(labels) if labels else np.zeros((0,), dtype=np.int64)

        # Apply transforms
        image, bboxes, labels = self.transform(image, bboxes, labels)

        # Encode targets
        target = encode_targets(bboxes, labels, self.config)

        return image, target

    def get_class_names(self) -> List[str]:
        """Get class name list"""
        return [cat['name'] for cat in self.coco['categories']]


# ============================================================================
# Custom dataset template
# ============================================================================

class CustomDataset(Dataset):
    """
    Custom dataset template

    [Method 2 to replace dataset]
    Inherit this class and override the following methods:
    1. _load_annotations(): Load your annotation format
    2. _load_image(): Load images (if special format)

    Example: Assuming your annotations are one txt file per image
    Format: class_id x_center y_center width height (YOLO format, normalized coords)
    """
    
    def __init__(
        self,
        images_dir: str,
        labels_dir: str,
        class_names: List[str],
        config: YOLOv1Config = None,
        train: bool = True
    ):
        """
        Args:
            images_dir: images directory
            labels_dir: labels directory (each image corresponds to a .txt file)
            class_names: list of class names
            config: configuration object
            train: whether in training mode
        """
        self.config = config if config else DEFAULT_CONFIG
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.class_names = class_names
        self.train = train

        # ============================================================
        # [Modification point] Override this method to load your annotation format
        # ============================================================
        self.samples = self._load_annotations()

        self.transform = YOLOTransform(self.config, train=train)

        print(f"📊 CustomDataset: {len(self.samples)} samples, "
              f"{len(class_names)} classes")

    def _load_annotations(self) -> List[Dict]:
        """
        Load annotation files

        [Needs to be overridden] Modify this method according to your annotation format

        Returns:
            samples: list of samples, each sample contains:
                - image_path: image path
                - bboxes: (N, 4) [x, y, w, h] pixel coordinates
                - labels: (N,) class indices
        """
        samples = []

        # Iterate through image files
        for img_name in os.listdir(self.images_dir):
            if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue

            img_path = os.path.join(self.images_dir, img_name)

            # Corresponding annotation file
            label_name = os.path.splitext(img_name)[0] + '.txt'
            label_path = os.path.join(self.labels_dir, label_name)

            if not os.path.exists(label_path):
                continue

            # Get image size
            with Image.open(img_path) as img:
                img_w, img_h = img.size

            # Read YOLO format annotations
            bboxes = []
            labels = []

            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue

                    class_id = int(parts[0])
                    # YOLO format: normalized center point coordinates
                    cx, cy, w, h = map(float, parts[1:5])

                    # Convert to pixel coordinates [x, y, w, h]
                    x = (cx - w / 2) * img_w
                    y = (cy - h / 2) * img_h
                    w = w * img_w
                    h = h * img_h

                    bboxes.append([x, y, w, h])
                    labels.append(class_id)

            samples.append({
                'image_path': img_path,
                'bboxes': np.array(bboxes) if bboxes else np.zeros((0, 4)),
                'labels': np.array(labels) if labels else np.zeros((0,), dtype=np.int64)
            })

        return samples

    def _load_image(self, image_path: str) -> Image.Image:
        """
        Load image

        [Optional override] Override this method if your image format is special
        """
        return Image.open(image_path).convert('RGB')
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]

        # Load image
        image = self._load_image(sample['image_path'])
        bboxes = sample['bboxes'].copy()
        labels = sample['labels'].copy()

        # Apply transforms
        image, bboxes, labels = self.transform(image, bboxes, labels)

        # Encode targets
        target = encode_targets(bboxes, labels, self.config)

        return image, target
    
    def get_class_names(self) -> List[str]:
        return self.class_names


# ============================================================================
# VOC format dataset example
# ============================================================================

class VOCDataset(Dataset):
    """
    Pascal VOC format dataset

    [Method 3 to replace dataset]
    If your data is VOC XML format, use this class
    """

    # VOC 20 classes
    VOC_CLASSES = [
        'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
        'bus', 'car', 'cat', 'chair', 'cow',
        'diningtable', 'dog', 'horse', 'motorbike', 'person',
        'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
    ]
    
    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        config: YOLOv1Config = None
    ):
        """
        Args:
            data_dir: VOC dataset root directory (contains JPEGImages, Annotations etc)
            split: 'train', 'val', 'trainval'
            config: configuration object
        """
        self.config = config if config else DEFAULT_CONFIG
        self.data_dir = data_dir
        self.split = split
        
        # Modify config number of classes
        self.config.model.NUM_CLASSES = 20
        
        self.images_dir = os.path.join(data_dir, 'JPEGImages')
        self.ann_dir = os.path.join(data_dir, 'Annotations')
        
        # Read split file
        split_file = os.path.join(data_dir, 'ImageSets', 'Main', f'{split}.txt')
        with open(split_file, 'r') as f:
            self.image_ids = [line.strip() for line in f]
        
        self.class_to_idx = {c: i for i, c in enumerate(self.VOC_CLASSES)}
        self.transform = YOLOTransform(self.config, train=(split == 'train'))
        
        print(f"📊 VOCDataset: {len(self.image_ids)} images, 20 classes")
    
    def __len__(self) -> int:
        return len(self.image_ids)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_id = self.image_ids[idx]
        
        # Load image
        img_path = os.path.join(self.images_dir, f'{img_id}.jpg')
        image = Image.open(img_path).convert('RGB')
        
        # Parse XML annotations
        import xml.etree.ElementTree as ET
        ann_path = os.path.join(self.ann_dir, f'{img_id}.xml')
        tree = ET.parse(ann_path)
        root = tree.getroot()
        
        bboxes = []
        labels = []
        
        for obj in root.findall('object'):
            name = obj.find('name').text
            if name not in self.class_to_idx:
                continue
            
            bbox = obj.find('bndbox')
            xmin = float(bbox.find('xmin').text)
            ymin = float(bbox.find('ymin').text)
            xmax = float(bbox.find('xmax').text)
            ymax = float(bbox.find('ymax').text)
            
            # Convert to [x, y, w, h] format
            bboxes.append([xmin, ymin, xmax - xmin, ymax - ymin])
            labels.append(self.class_to_idx[name])
        
        bboxes = np.array(bboxes) if bboxes else np.zeros((0, 4))
        labels = np.array(labels) if labels else np.zeros((0,), dtype=np.int64)
        
        # Apply transforms
        image, bboxes, labels = self.transform(image, bboxes, labels)
        target = encode_targets(bboxes, labels, self.config)
        
        return image, target


# ============================================================================
# DataLoader creation function
# ============================================================================

def create_dataloaders(
    config: YOLOv1Config = None,
    dataset_type: str = 'coco'
) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation DataLoaders
    
    【NumPyCorresponds to】
    NumPy version needs manual implementation of batch assembly and shuffling
    PyTorch DataLoader automatically handles:
    - Automatic batch assembly
    - Multi-process data loading (num_workers)
    - Automatic shuffle
    - GPU memory pinning (pin_memory)
    
    Args:
        config: configuration object
        dataset_type: 'coco', 'voc', 'custom'
        
    Returns:
        train_loader, val_loader
    """
    if config is None:
        config = DEFAULT_CONFIG
    
    # Create dataset based on type
    if dataset_type == 'coco':
        train_dataset = COCODataset(
            images_dir=config.paths.IMAGES_DIR,
            ann_file=config.paths.TRAIN_ANN,
            config=config,
            train=True
        )
        val_dataset = COCODataset(
            images_dir=config.paths.IMAGES_DIR,
            ann_file=config.paths.VAL_ANN,
            config=config,
            train=False
        )
    elif dataset_type == 'voc':
        train_dataset = VOCDataset(config.paths.DATA_DIR, 'train', config)
        val_dataset = VOCDataset(config.paths.DATA_DIR, 'val', config)
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")
    
    # Create DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.BATCH_SIZE,
        shuffle=True,
        num_workers=config.training.NUM_WORKERS,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.BATCH_SIZE,
        shuffle=False,
        num_workers=config.training.NUM_WORKERS,
        pin_memory=True,
        drop_last=False
    )
    
    print(f"\n📦 DataLoaders created:")
    print(f"   Train: {len(train_dataset)} samples, {len(train_loader)} batches")
    print(f"   Val:   {len(val_dataset)} samples, {len(val_loader)} batches")
    
    return train_loader, val_loader


# ============================================================================
# Test code
# ============================================================================

def create_demo_data(config: YOLOv1Config):
    """Create demo data"""
    import json
    
    images_dir = config.paths.IMAGES_DIR
    ann_dir = os.path.dirname(config.paths.TRAIN_ANN)
    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(ann_dir, exist_ok=True)
    
    # Create demo images and annotations
    annotations = {
        "images": [],
        "annotations": [],
        "categories": [
            {"id": 0, "name": "cat"},
            {"id": 1, "name": "dog"},
            {"id": 2, "name": "bird"}
        ]
    }
    
    np.random.seed(42)
    ann_id = 1
    
    for i in range(20):
        # Create random image
        img = np.random.randint(0, 256, (480, 640, 3), dtype=np.uint8)
        img_pil = Image.fromarray(img)
        img_name = f"demo_{i:04d}.jpg"
        img_pil.save(os.path.join(images_dir, img_name))
        
        annotations["images"].append({
            "id": i,
            "file_name": img_name,
            "width": 640,
            "height": 480
        })
        
        # Random annotations
        for _ in range(np.random.randint(1, 4)):
            annotations["annotations"].append({
                "id": ann_id,
                "image_id": i,
                "category_id": np.random.randint(0, 3),
                "bbox": [
                    np.random.randint(0, 400),
                    np.random.randint(0, 300),
                    np.random.randint(50, 150),
                    np.random.randint(50, 150)
                ]
            })
            ann_id += 1
    
    # Save annotations
    with open(config.paths.TRAIN_ANN, 'w') as f:
        json.dump(annotations, f)
    with open(config.paths.VAL_ANN, 'w') as f:
        json.dump(annotations, f)
    
    print(f"✅ Demo data created in {config.paths.DATA_DIR}")


if __name__ == "__main__":
    config = YOLOv1Config()
    config.model.NUM_CLASSES = 3  # Use 3 classes for demo
    
    # Create demo data
    create_demo_data(config)
    
    # Test dataset
    print("\n" + "=" * 60)
    print("Testing COCODataset")
    print("=" * 60)
    
    dataset = COCODataset(
        images_dir=config.paths.IMAGES_DIR,
        ann_file=config.paths.TRAIN_ANN,
        config=config,
        train=True
    )
    
    # Get one sample
    image, target = dataset[0]
    print(f"\nImage shape: {image.shape}")
    print(f"Target shape: {target.shape}")
    print(f"Image dtype: {image.dtype}")
    print(f"Image range: [{image.min():.3f}, {image.max():.3f}]")
    
    # Test DataLoader
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    for images, targets in loader:
        print(f"\nBatch - Images: {images.shape}, Targets: {targets.shape}")
        break
    
    print("\n✅ Dataset test completed!")
