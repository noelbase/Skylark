import gradio as gr
import torch
import cv2
import numpy as np
import torchvision.transforms as transforms
from PIL import Image
from model import GCPModel

# Initialize and load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = GCPModel().to(device)

try:
    weights = torch.load('best_gcp_model.pth', map_location=device)
    model.load_state_dict(weights)
    model.eval()
    print("Model weights loaded successfully.")
except Exception as e:
    print(f"Failed to load model weights: {e}")

idx_to_shape = {0: "Cross", 1: "Square", 2: "L-Shape"}
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])

def predict(img):
    if img is None:
        return None, "No image provided", "--"
    
    # Process image
    pil_img = Image.fromarray(img).convert("RGB")
    orig_w, orig_h = pil_img.size
    
    input_t = transform(pil_img).unsqueeze(0).to(device)
    
    # Run Inference
    with torch.no_grad():
        loc_pred, cls_pred = model(input_t)
        
    loc = loc_pred[0].cpu().numpy()
    cls_idx = torch.argmax(cls_pred[0]).item()
    
    predicted_shape = idx_to_shape.get(cls_idx, "Unknown")
    
    # Scale coordinates back to original image
    pred_x = int(loc[0] * orig_w)
    pred_y = int(loc[1] * orig_h)
    
    # Draw crosshair on image
    out_img = img.copy()
    cv2.circle(out_img, (pred_x, pred_y), radius=20, color=(255, 0, 0), thickness=5)
    cv2.line(out_img, (pred_x - 30, pred_y), (pred_x + 30, pred_y), color=(255, 0, 0), thickness=3)
    cv2.line(out_img, (pred_x, pred_y - 30), (pred_x, pred_y + 30), color=(255, 0, 0), thickness=3)
    
    coord_text = f"X: {pred_x}, Y: {pred_y}"
    
    return out_img, predicted_shape, coord_text

with gr.Blocks(title="Aerial GCP Pose Estimation") as demo:
    gr.Markdown("# 🚁 Aerial GCP Pose Estimation Demo")
    gr.Markdown("Upload an aerial snapshot containing a Ground Control Point marker. The model will localize the center coordinate and classify its shape (Cross, Square, L-Shape).")
    
    with gr.Row():
        with gr.Column():
            input_img = gr.Image(label="Input Image")
            submit_btn = gr.Button("Predict Pose & Shape", variant="primary")
        with gr.Column():
            output_img = gr.Image(label="Predicted Keypoint")
            out_shape = gr.Textbox(label="Predicted Shape")
            out_coords = gr.Textbox(label="Predicted Coordinates (x, y)")
            
    submit_btn.click(predict, inputs=input_img, outputs=[output_img, out_shape, out_coords])

if __name__ == "__main__":
    app, local_url, share_url = demo.launch(server_name="0.0.0.0", share=True, prevent_thread_lock=True)
    if share_url:
        with open("url.txt", "w") as f:
            f.write(share_url)
    import time
    while True:
        time.sleep(1)
