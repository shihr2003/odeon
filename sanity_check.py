"""
Sanity check visualization: randomly sample chips and draw labels on them.
Helps users verify that chip generation and labeling is correct.
"""

import random
import cv2
import numpy as np
from pathlib import Path

def denormalize_bbox(bbox, img_width, img_height):
    """Convert YOLO format (center_x, center_y, width, height) normalized to pixel coords."""
    center_x, center_y, width, height = bbox
    
    center_x_px = center_x * img_width
    center_y_px = center_y * img_height
    width_px = width * img_width
    height_px = height * img_height
    
    x1 = int(center_x_px - width_px / 2)
    y1 = int(center_y_px - height_px / 2)
    x2 = int(center_x_px + width_px / 2)
    y2 = int(center_y_px + height_px / 2)
    
    return (x1, y1, x2, y2)

def visualize_sample_chips(chips_dir, sample_size=10, output_dir="sanity_check"):
    """
    Randomly sample chips from each split (train/val/test) and draw labels.
    Save visualizations to output_dir for user review.
    
    Args:
        chips_dir: Path to directory containing train/val/test folders with images/labels
        sample_size: Number of chips to sample per split
        output_dir: Where to save visualized chips
    """
    
    chips_dir = Path(chips_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    colors = {
        0: (0, 255, 0),      # Green
        1: (255, 0, 0),      # Blue
        2: (0, 0, 255),      # Red
    }
    
    total_processed = 0
    
    for split in ["train", "val", "test"]:
        split_images_dir = chips_dir / split / "images"
        split_labels_dir = chips_dir / split / "labels"
        split_output_dir = output_dir / split
        
        if not split_images_dir.exists():
            continue
        
        # Get all images in split
        image_files = list(split_images_dir.glob("*.png"))
        
        if not image_files:
            continue
        
        # Randomly sample
        sampled = random.sample(image_files, min(sample_size, len(image_files)))
        
        split_output_dir.mkdir(parents=True, exist_ok=True)
        
        for image_path in sampled:
            image_name = image_path.stem
            label_path = split_labels_dir / f"{image_name}.txt"
            output_path = split_output_dir / f"{image_path.name}"
            
            # Read image
            img = cv2.imread(str(image_path))
            if img is None:
                continue
            
            img_height, img_width = img.shape[:2]
            
            # Read and draw labels
            if label_path.exists():
                with open(label_path, 'r') as f:
                    lines = f.readlines()
                
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    
                    class_id = int(parts[0])
                    bbox = [float(x) for x in parts[1:5]]
                    
                    color = colors.get(class_id, (255, 255, 255))
                    x1, y1, x2, y2 = denormalize_bbox(bbox, img_width, img_height)
                    
                    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(
                        img, f"Class {class_id}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, color, 2
                    )
            
            # Save
            cv2.imwrite(str(output_path), img)
            total_processed += 1
    
    return output_dir, total_processed
