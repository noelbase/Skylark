import json
import os
import matplotlib.pyplot as plt
from collections import Counter
import numpy as np
from PIL import Image

def run_eda(json_path, img_dir):
    with open(json_path, 'r') as f:
        data = json.load(f)
        
    print(f"Total labeled items in JSON: {len(data)}")
    
    shapes = []
    xs = []
    ys = []
    missing_images = 0
    img_resolutions = set()
    
    for path, labels in data.items():
        shape = labels.get('verified_shape')
        if not shape: continue
        shapes.append(shape)
        xs.append(labels['mark']['x'])
        ys.append(labels['mark']['y'])
        
        full_path = os.path.join(img_dir, path)
        if not os.path.exists(full_path):
            missing_images += 1
        else:
            # We don't want to open all images, it's too slow. Let's just track presence.
            pass
            
    print(f"Missing images in train dataset: {missing_images}")
    
    shape_counts = Counter(shapes)
    print("\nShape Distribution:")
    for shape, count in shape_counts.items():
        print(f"  {shape}: {count}")
        
    print(f"\nX coordinates - Min: {min(xs):.2f}, Max: {max(xs):.2f}, Mean: {np.mean(xs):.2f}")
    print(f"Y coordinates - Min: {min(ys):.2f}, Max: {max(ys):.2f}, Mean: {np.mean(ys):.2f}")
    
    # Check test dataset
    test_dir = os.path.join(os.path.dirname(img_dir), 'test_dataset')
    test_count = sum([len(files) for r, d, files in os.walk(test_dir) if any(f.endswith('.JPG') or f.endswith('.jpg') for f in files)])
    print(f"\nTotal images in test dataset: {test_count}")

if __name__ == '__main__':
    run_eda("data/GCP_Assignment_Datasets/train_dataset/gcp_marks.json", "data/GCP_Assignment_Datasets/train_dataset")
