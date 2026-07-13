import os
import cv2
import numpy as np
from pathlib import Path

# Configuration
CONFIG = {
    "input_root": "/Users/anaisjoubert/Desktop/prepared",
    "output_root": "/Users/anaisjoubert/Desktop/prepared_labeled",
    "splits": ["train", "val", "test"],
    "colors": {
        0: (0, 255, 0),      # Green for class 0
        1: (255, 0, 0),      # Blue for class 1
        2: (0, 0, 255),      # Red for class 2
    },
    "thickness": 2,
    "font_scale": 0.6,
}

def denormalize_bbox(bbox, img_width, img_height):
    """
    Convert YOLO format (center_x, center_y, width, height) normalized to pixel coords.
    Returns (x1, y1, x2, y2) in pixel coordinates.
    """
    center_x, center_y, width, height = bbox
    
    # Convert from normalized to pixels
    center_x_px = center_x * img_width
    center_y_px = center_y * img_height
    width_px = width * img_width
    height_px = height * img_height
    
    # Convert from center to top-left, bottom-right
    x1 = int(center_x_px - width_px / 2)
    y1 = int(center_y_px - height_px / 2)
    x2 = int(center_x_px + width_px / 2)
    y2 = int(center_y_px + height_px / 2)
    
    return (x1, y1, x2, y2)

def draw_labels_on_image(image_path, label_path, output_path):
    """
    Draw bounding boxes on image and save to output_path.
    """
    # Read image
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"⚠️  Could not read image: {image_path}")
        return False
    
    img_height, img_width = img.shape[:2]
    
    # Read labels if file exists
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        # Draw each bounding box
        for line in lines:
            line = line.strip()
            if not line:  # Skip empty lines
                continue
            
            parts = line.split()
            if len(parts) < 5:
                continue
            
            class_id = int(parts[0])
            bbox = [float(x) for x in parts[1:5]]
            
            # Get color for this class
            color = CONFIG["colors"].get(class_id, (255, 255, 255))
            
            # Denormalize bbox
            x1, y1, x2, y2 = denormalize_bbox(bbox, img_width, img_height)
            
            # Draw rectangle
            cv2.rectangle(img, (x1, y1), (x2, y2), color, CONFIG["thickness"])
            
            # Add class label
            label_text = f"Class {class_id}"
            cv2.putText(
                img,
                label_text,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                CONFIG["font_scale"],
                color,
                CONFIG["thickness"]
            )
    
    # Save output image
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(str(output_path), img)
    return True

def main():
    input_root = Path(CONFIG["input_root"])
    output_root = Path(CONFIG["output_root"])
    
    # Create output root
    output_root.mkdir(parents=True, exist_ok=True)
    
    processed_count = 0
    
    # Process each split
    for split in CONFIG["splits"]:
        images_dir = input_root / split / "images"
        labels_dir = input_root / split / "labels"
        output_split_dir = output_root / split
        
        if not images_dir.exists():
            print(f"⚠️  Images directory not found: {images_dir}")
            continue
        
        # Get all images
        image_files = sorted(images_dir.glob("*.png"))
        
        print(f"\n📁 Processing {split} split ({len(image_files)} images)...")
        
        import os
import cv2
import numpy as np
from pathlib import Path

# Configuration
CONFIG = {
    "input_root": "/Users/anaisjoubert/Desktop/prepared",
    "output_root": "/Users/anaisjoubert/Desktop/prepared_labeled",
    "splits": ["train", "val", "test"],
    "colors": {
        0: (0, 255, 0),      # Green for class 0
        1: (255, 0, 0),      # Blue for class 1
        2: (0, 0, 255),      # Red for class 2
    },
    "thickness": 2,
    "font_scale": 0.6,
}

def denormalize_bbox(bbox, img_width, img_height):
    """
    Convert YOLO format (center_x, center_y, width, height) normalized to pixel coords.
    Returns (x1, y1, x2, y2) in pixel coordinates.
    """
    center_x, center_y, width, height = bbox
    
    # Convert from normalized to pixels
    center_x_px = center_x * img_width
    center_y_px = center_y * img_height
    width_px = width * img_width
    height_px = height * img_height
    
    # Convert from center to top-left, bottom-right
    x1 = int(center_x_px - width_px / 2)
    y1 = int(center_y_px - height_px / 2)
    x2 = int(center_x_px + width_px / 2)
    y2 = int(center_y_px + height_px / 2)
    
    return (x1, y1, x2, y2)

def draw_labels_on_image(image_path, label_path, output_path):
    """
    Draw bounding boxes on image and save to output_path.
    """
    # Read image
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"⚠️  Could not read image: {image_path}")
        return False
    
    img_height, img_width = img.shape[:2]
    
    # Read labels if file exists
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            lines = f.readlines()
        
        # Draw each bounding box
        for line in lines:
            line = line.strip()
            if not line:  # Skip empty lines
                continue
            
            parts = line.split()
            if len(parts) < 5:
                continue
            
            class_id = int(parts[0])
            bbox = [float(x) for x in parts[1:5]]
            
            # Get color for this class
            color = CONFIG["colors"].get(class_id, (255, 255, 255))
            
            # Denormalize bbox
            x1, y1, x2, y2 = denormalize_bbox(bbox, img_width, img_height)
            
            # Draw rectangle
            cv2.rectangle(img, (x1, y1), (x2, y2), color, CONFIG["thickness"])
            
            # Add class label
            label_text = f"Class {class_id}"
            cv2.putText(
                img,
                label_text,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                CONFIG["font_scale"],
                color,
                CONFIG["thickness"]
            )
    
    # Save output image
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(str(output_path), img)
    return True

def main():
    input_root = Path(CONFIG["input_root"])
    output_root = Path(CONFIG["output_root"])
    
    # Create output root
    output_root.mkdir(parents=True, exist_ok=True)
    
    processed_count = 0
    
    # Process each split
    for split in CONFIG["splits"]:
        images_dir = input_root / split / "images"
        labels_dir = input_root / split / "labels"
        output_split_dir = output_root / split
        
        if not images_dir.exists():
            print(f"⚠️  Images directory not found: {images_dir}")
            continue
        
        # Get all images
        image_files = sorted(images_dir.glob("*.png"))
        
        print(f"\n📁 Processing {split} split ({len(image_files)} images)...")
        
        for image_path in image_files:
            image_name = image_path.stem
            label_path = labels_dir / f"{image_name}.txt"
            output_path = output_split_dir / f"{image_path.name}"
            
            success = draw_labels_on_image(image_path, label_path, output_path)
            
            if success:
                processed_count += 1
                print(f"✅ {image_path.name}")
            else:
                print(f"❌ {image_path.name}")
    
    print(f"\n🎉 Done! Processed {processed_count} images.")
    print(f"📂 Output saved to: {output_root}")

if __name__ == "__main__":
    main()
