import torch
import torch.nn as nn
import torchvision.models as models

class GCPModel(nn.Module):
    def __init__(self, backbone_name="resnet34", pretrained=True):
        super(GCPModel, self).__init__()
        
        # Load pre-trained backbone
        if backbone_name == "resnet34":
            backbone = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        elif backbone_name == "resnet50":
            backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")
            
        in_features = backbone.fc.in_features
        
        # Remove the original fully connected layer
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        
        # Localization Head (predicts normalized x, y in range [0,1])
        self.loc_head = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 2),
            nn.Sigmoid() # to constrain predictions to [0, 1]
        )
        
        # Classification Head (predicts 3 classes: Cross, Square, L-Shaped)
        self.cls_head = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 3)
        )

    def forward(self, x):
        # Extract features
        features = self.backbone(x)
        features = features.view(features.size(0), -1)
        
        # Pass through heads
        loc_preds = self.loc_head(features)
        cls_preds = self.cls_head(features)
        
        return loc_preds, cls_preds
