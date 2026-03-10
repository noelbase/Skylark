import os
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as TF
import torchvision.transforms as T

class GCPDataset(Dataset):
    def __init__(self, data_list, img_dir, target_size=(512, 512), is_train=True):
        self.data_list = data_list
        self.img_dir = img_dir
        self.target_size = target_size
        self.is_train = is_train
        
        # Mapping shapes to integers
        self.shape_to_idx = {"Cross": 0, "Square": 1, "L-Shaped": 2, "L-Shape": 2}
        # For simplicity in reverse lookup, we just use the first three
        self.idx_to_shape = {0: "Cross", 1: "Square", 2: "L-Shape"}

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        item = self.data_list[idx]
        img_path = os.path.join(self.img_dir, item['image_path'])
        
        # Load image
        img = Image.open(img_path).convert("RGB")
        orig_w, orig_h = img.size
        
        # Target size
        target_h, target_w = self.target_size
        
        # Resize image
        img = img.resize((target_w, target_h), Image.Resampling.BILINEAR)
        img_tensor = TF.to_tensor(img)
        img_tensor = TF.normalize(img_tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        
        # Check if we have labels (for Training/Validation)
        if 'mark' in item:
            orig_x, orig_y = item['mark']['x'], item['mark']['y']
            
            # Scale coordinates to normalized [0, 1] range based on original image dimensions
            norm_x = orig_x / orig_w
            norm_y = orig_y / orig_h
            keypoint = torch.tensor([norm_x, norm_y], dtype=torch.float32)
            
            shape_str = item['verified_shape']
            shape_label = torch.tensor(self.shape_to_idx[shape_str], dtype=torch.long)
            
            return img_tensor, keypoint, shape_label, img_path, orig_w, orig_h
        else:
            # For Test set inference
            return img_tensor, img_path, orig_w, orig_h

def load_data_list(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    data_list = []
    for rel_path, labels in data.items():
        if 'verified_shape' not in labels:
            continue
        item = {
            'image_path': rel_path,
            'mark': labels['mark'],
            'verified_shape': labels['verified_shape']
        }
        data_list.append(item)
    return data_list
