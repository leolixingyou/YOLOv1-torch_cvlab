"""
Download COCO mini dataset (100 images) for YOLOv1 training
"""

import os
import json
import urllib.request
from pycocotools.coco import COCO
from tqdm import tqdm

def download_coco_mini(
    ann_file='/home/cvlab/xyli/coco_mini/annotations/instances_train2017.json',
    output_dir='/home/cvlab/xyli/docker/temp/files/coco_mini_images',
    num_images=100
):
    """
    Download COCO mini dataset

    Args:
        ann_file: COCO annotation file path
        output_dir: Output directory for images
        num_images: Number of images to download
    """
    print("=" * 60)
    print("Downloading COCO Mini Dataset")
    print("=" * 60)

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Load COCO annotations
    print(f"\nLoading annotations from {ann_file}...")
    coco = COCO(ann_file)

    # Get image IDs
    img_ids = list(coco.imgs.keys())[:num_images]
    print(f"Selected {len(img_ids)} images")

    # Download images
    print(f"\nDownloading images to {output_dir}...")
    downloaded = 0
    failed = 0

    for img_id in tqdm(img_ids):
        img_info = coco.imgs[img_id]
        img_url = img_info['coco_url']
        img_filename = img_info['file_name']
        img_path = os.path.join(output_dir, img_filename)

        # Skip if already exists
        if os.path.exists(img_path):
            downloaded += 1
            continue

        # Download
        try:
            urllib.request.urlretrieve(img_url, img_path)
            downloaded += 1
        except Exception as e:
            print(f"\nFailed to download {img_filename}: {e}")
            failed += 1
            continue

    print(f"\n✅ Download complete!")
    print(f"   Downloaded: {downloaded}/{num_images}")
    print(f"   Failed: {failed}")
    print(f"   Images saved to: {output_dir}")

    # Create filtered annotation file
    output_ann_file = os.path.join(output_dir, 'instances_mini.json')
    print(f"\nCreating filtered annotation file...")

    # Filter annotations
    filtered_data = {
        'images': [coco.imgs[img_id] for img_id in img_ids if img_id in coco.imgs],
        'annotations': [ann for ann in coco.dataset['annotations'] if ann['image_id'] in img_ids],
        'categories': coco.dataset['categories']
    }

    with open(output_ann_file, 'w') as f:
        json.dump(filtered_data, f)

    print(f"✅ Annotation file saved to: {output_ann_file}")
    print(f"   Images: {len(filtered_data['images'])}")
    print(f"   Annotations: {len(filtered_data['annotations'])}")
    print(f"   Categories: {len(filtered_data['categories'])}")

    return output_dir, output_ann_file


if __name__ == "__main__":
    download_coco_mini(num_images=100)
