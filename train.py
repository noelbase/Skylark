import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from dataset import GCPDataset, load_data_list
from model import GCPModel
import numpy as np
from sklearn.metrics import f1_score
from tqdm import tqdm
from torchvision.transforms import ToPILImage
import traceback

def compute_pck(gt_kp, pred_kp, thresholds=[10, 25, 50]):
    # gt_kp and pred_kp are in absolute pixels
    distances = torch.norm(gt_kp - pred_kp, dim=1)
    
    pck_metrics = {}
    for t in thresholds:
        correct = (distances < t).sum().item()
        pck_metrics[f'PCK@{t}px'] = correct / distances.size(0)
    
    return pck_metrics

def train_model(json_path, img_dir, epochs=3, batch_size=8, lr=1e-4, img_size=(256, 256)):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    data_list = load_data_list(json_path)
    print(f"Loaded {len(data_list)} items from annotations.")
    
    # Due to hardware constraints (CPU only), we train on a small random subset
    import random
    random.seed(42)
    data_list = random.sample(data_list, min(400, len(data_list)))
    
    # Split 80/20
    train_size = int(0.8 * len(data_list))
    val_size = len(data_list) - train_size
    train_list, val_list = random_split(data_list, [train_size, val_size], generator=torch.Generator().manual_seed(42))
    
    train_dataset = GCPDataset([data_list[i] for i in train_list.indices], img_dir, target_size=img_size, is_train=True)
    val_dataset = GCPDataset([data_list[i] for i in val_list.indices], img_dir, target_size=img_size, is_train=False)
    
    # DataLoader with small batches to avoid OOM
    # If number of workers > 0 on Windows, it might crash without if __name__ == '__main__':
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    model = GCPModel(backbone_name="resnet34").to(device)
    
    # Losses
    loc_criterion = nn.SmoothL1Loss()
    cls_criterion = nn.CrossEntropyLoss()
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        loc_loss_total = 0.0
        cls_loss_total = 0.0
        
        for batch_idx, (imgs, keypoints, labels, paths, orig_w, orig_h) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} - Train")):
            imgs = imgs.to(device)
            keypoints = keypoints.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            pred_locs, pred_logits = model(imgs)
            
            # Keypoints are [0, 1]. Smooth L1 is fine here.
            loc_l = loc_criterion(pred_locs, keypoints)
            cls_l = cls_criterion(pred_logits, labels)
            
            # Since loc_loss is computed on [0, 1] range, it will be small. Give it a larger weight.
            loss = 100.0 * loc_l + cls_l
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * imgs.size(0)
            loc_loss_total += loc_l.item() * imgs.size(0)
            cls_loss_total += cls_l.item() * imgs.size(0)
            
        train_loss /= len(train_dataset)
        loc_loss_total /= len(train_dataset)
        cls_loss_total /= len(train_dataset)
        
        print(f"Epoch {epoch+1}/{epochs} Train Loss: {train_loss:.4f} (Loc: {loc_loss_total:.4f}, Cls: {cls_loss_total:.4f})")
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_loc_loss_total = 0.0
        val_cls_loss_total = 0.0
        all_preds_cls = []
        all_true_cls = []
        
        gt_abs_kp_list = []
        pred_abs_kp_list = []
        
        with torch.no_grad():
            for imgs, keypoints, labels, paths, orig_w, orig_h in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} - Val"):
                imgs = imgs.to(device)
                keypoints = keypoints.to(device)
                labels = labels.to(device)
                
                pred_locs, pred_logits = model(imgs)
                
                # Losses
                loc_l = loc_criterion(pred_locs, keypoints)
                cls_l = cls_criterion(pred_logits, labels)
                loss = 100.0 * loc_l + cls_l
                
                val_loss += loss.item() * imgs.size(0)
                val_loc_loss_total += loc_l.item() * imgs.size(0)
                val_cls_loss_total += cls_l.item() * imgs.size(0)
                
                # Class predictions
                preds_cls = torch.argmax(pred_logits, dim=1)
                all_preds_cls.extend(preds_cls.cpu().numpy())
                all_true_cls.extend(labels.cpu().numpy())
                
                # PCK computation setup
                # Scale predictions and targets back to absolute pixels
                for i in range(imgs.size(0)):
                    w = orig_w[i].item()
                    h = orig_h[i].item()
                    
                    gt_x = keypoints[i, 0].item() * w
                    gt_y = keypoints[i, 1].item() * h
                    gt_abs_kp_list.append([gt_x, gt_y])
                    
                    pred_x = pred_locs[i, 0].item() * w
                    pred_y = pred_locs[i, 1].item() * h
                    pred_abs_kp_list.append([pred_x, pred_y])
                    
        val_loss /= len(val_dataset)
        val_loc_loss_total /= len(val_dataset)
        val_cls_loss_total /= len(val_dataset)
        
        scheduler.step(val_loss)
        
        # Metrics Calculation
        macro_f1 = f1_score(all_true_cls, all_preds_cls, average='macro', zero_division=0)
        
        gt_abs = torch.tensor(gt_abs_kp_list)
        pred_abs = torch.tensor(pred_abs_kp_list)
        pck_metrics = compute_pck(gt_abs, pred_abs)
        
        print(f"Epoch {epoch+1}/{epochs} Val Loss: {val_loss:.4f} (Loc: {val_loc_loss_total:.4f}, Cls: {val_cls_loss_total:.4f})")
        print(f"Validation F1-Macro: {macro_f1:.4f}")
        for k, v in pck_metrics.items():
            print(f"Validation {k}: {v:.4f}")
            
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            print(f"Saving new best model with Val Loss: {best_val_loss:.4f}")
            torch.save(model.state_dict(), "best_gcp_model.pth")
            
    print("Training Completed.")

if __name__ == "__main__":
    train_model(json_path="data/GCP_Assignment_Datasets/train_dataset/gcp_marks.json", img_dir="data/GCP_Assignment_Datasets/train_dataset")
