import os
import json
import torch
from dataset import GCPDataset, load_data_list
from model import GCPModel
from torch.utils.data import DataLoader
from tqdm import tqdm

def run_inference(image_dir, model_path, output_json, img_size=(512, 512)):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # In test set, there is no JSON. We need to create a dummy test list of files
    test_data_list = []
    
    # Recursively find all JPG images
    for root, dirs, files in os.walk(image_dir):
        for file in files:
            if file.lower().endswith('.jpg') or file.lower().endswith('.jpeg'):
                rel_path = os.path.relpath(os.path.join(root, file), image_dir)
                test_data_list.append({'image_path': rel_path})
                
    print(f"Found {len(test_data_list)} images for inference.")
    
    if len(test_data_list) == 0:
        print("No images found in the test dataset directory. Exiting inference.")
        return
        
    test_dataset = GCPDataset(test_data_list, image_dir, target_size=img_size, is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=0)
    
    model = GCPModel(backbone_name="resnet34", pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    
    predictions = {}
    
    with torch.no_grad():
        for imgs, paths, orig_w, orig_h in tqdm(test_loader, desc="Inference"):
            imgs = imgs.to(device)
            
            pred_locs, pred_logits = model(imgs)
            
            preds_cls = torch.argmax(pred_logits, dim=1)
            
            for i in range(imgs.size(0)):
                w = orig_w[i].item()
                h = orig_h[i].item()
                
                pred_x = pred_locs[i, 0].item() * w
                pred_y = pred_locs[i, 1].item() * h
                
                shape_str = test_dataset.idx_to_shape[preds_cls[i].item()]
                rel_path = paths[i]
                
                # Transform absolute paths back to relative to match output format requirement
                if os.path.isabs(rel_path):
                     rel_path = os.path.relpath(rel_path, image_dir)
                     
                # Using forward slashes for cross-platform compatibility
                rel_path = rel_path.replace("\\", "/")
                     
                predictions[rel_path] = {
                    "mark": {
                        "x": round(pred_x, 2),
                        "y": round(pred_y, 2)
                    },
                    "verified_shape": shape_str
                }
                
    with open(output_json, 'w') as f:
        json.dump(predictions, f, indent=4)
        
    print(f"Predictions saved to {output_json}")

if __name__ == "__main__":
    run_inference(image_dir="data/GCP_Assignment_Datasets/test_dataset", model_path="best_gcp_model.pth", output_json="predictions.json")
