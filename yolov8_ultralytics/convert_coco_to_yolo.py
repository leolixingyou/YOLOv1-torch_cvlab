"""
Convert COCO format annotations to YOLO format for Ultralytics
"""

import json
import os
from pathlib import Path
import shutil

def convert_coco_to_yolo(coco_json, images_dir, output_dir):
    """
    Convert COCO JSON to YOLO format

    Args:
        coco_json: Path to COCO JSON file
        images_dir: Directory containing images
        output_dir: Output directory for YOLO format
    """
    # Load COCO annotations
    with open(coco_json, 'r') as f:
        coco = json.load(f)

    # Create output directories
    labels_dir = Path(output_dir) / 'labels'
    images_out_dir = Path(output_dir) / 'images'
    labels_dir.mkdir(parents=True, exist_ok=True)
    images_out_dir.mkdir(parents=True, exist_ok=True)

    # Build image ID to image info mapping
    images_dict = {img['id']: img for img in coco['images']}

    # Build category ID to index mapping (0-indexed for YOLO)
    cat_id_to_idx = {cat['id']: idx for idx, cat in enumerate(coco['categories'])}

    # Organize annotations by image ID
    img_to_anns = {}
    for ann in coco['annotations']:
        img_id = ann['image_id']
        if img_id not in img_to_anns:
            img_to_anns[img_id] = []
        img_to_anns[img_id].append(ann)

    # Convert each image
    for img_id, img_info in images_dict.items():
        # Get annotations for this image
        anns = img_to_anns.get(img_id, [])

        if not anns:
            continue

        # Image dimensions
        img_w = img_info['width']
        img_h = img_info['height']
        img_filename = img_info['file_name']

        # Copy image
        src_img_path = os.path.join(images_dir, img_filename)
        dst_img_path = images_out_dir / img_filename
        if os.path.exists(src_img_path):
            shutil.copy2(src_img_path, dst_img_path)

        # Create YOLO format label file
        label_filename = Path(img_filename).stem + '.txt'
        label_path = labels_dir / label_filename

        with open(label_path, 'w') as f:
            for ann in anns:
                # COCO bbox: [x, y, width, height] (top-left corner)
                x, y, w, h = ann['bbox']
                cat_id = ann['category_id']
                class_idx = cat_id_to_idx[cat_id]

                # Convert to YOLO format: class_id, x_center, y_center, width, height (normalized)
                x_center = (x + w / 2) / img_w
                y_center = (y + h / 2) / img_h
                width_norm = w / img_w
                height_norm = h / img_h

                f.write(f"{class_idx} {x_center:.6f} {y_center:.6f} {width_norm:.6f} {height_norm:.6f}\n")

    print(f"✅ Conversion complete!")
    print(f"   Images: {images_out_dir}")
    print(f"   Labels: {labels_dir}")
    print(f"   Converted {len(img_to_anns)} images")


def create_yolo_yaml(output_dir, num_classes, class_names):
    """Create YOLO dataset configuration YAML file"""

    yaml_content = f"""# YOLOv8 Dataset Configuration
path: {output_dir}  # dataset root dir
train: images  # train images (relative to 'path')
val: images    # val images (relative to 'path')

# Classes
nc: {num_classes}  # number of classes
names: {class_names}  # class names
"""

    yaml_path = Path(output_dir) / 'data.yaml'
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)

    print(f"✅ Created dataset config: {yaml_path}")
    return str(yaml_path)


if __name__ == "__main__":
    # Paths
    base_dir = "/home/cvlab/xyli/docker/temp/files"
    coco_json = f"{base_dir}/yolov1_pytorch/data/annotations/train.json"
    images_dir = f"{base_dir}/yolov1_pytorch/data/images"
    output_dir = "/home/cvlab/xyli/docker/temp/files/yolov8_ultralytics/coco_mini_yolo"

    print("=" * 60)
    print("Converting COCO to YOLO format")
    print("=" * 60)

    # Convert annotations
    convert_coco_to_yolo(coco_json, images_dir, output_dir)

    # Load class names from COCO
    with open(coco_json, 'r') as f:
        coco = json.load(f)
    class_names = [cat['name'] for cat in coco['categories']]

    # Create YAML config
    yaml_path = create_yolo_yaml(output_dir, len(class_names), class_names)

    print("\n" + "=" * 60)
    print("✅ Ready for YOLOv8 training!")
    print(f"📁 Dataset: {output_dir}")
    print(f"📄 Config: {yaml_path}")
    print("=" * 60)
