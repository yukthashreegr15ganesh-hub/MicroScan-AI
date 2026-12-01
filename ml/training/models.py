import torch
import torch.nn as nn
from torchvision import models

class CustomMicroplasticCNN(nn.Module):
    """
    4-Stage Convolutional Neural Network designed specifically
    for microscopy particle classification with batch normalization and dropout.
    """
    def __init__(self, num_classes=2):
        super(CustomMicroplasticCNN, self).__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2), # 112x112

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2), # 56x56

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2), # 28x28

            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2), # 14x14
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        feat = self.features(x)
        pooled = self.pool(feat)
        out = self.classifier(pooled)
        return out

def get_mobilenet_v2(num_classes=2, pretrained=True):
    """MobileNetV2 transfer learning model."""
    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)
    # Freeze lower features
    for param in model.features[:-2].parameters():
        param.requires_grad = False
    for param in model.features[-2:].parameters():
        param.requires_grad = True
        
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_features, num_classes)
    )
    return model

def get_resnet18(num_classes=2, pretrained=True):
    """ResNet18 with residual skip connections."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    # Freeze layers 1-3, fine-tune layer 4
    for name, param in model.named_parameters():
        if "layer4" in name or "fc" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False
            
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_features, num_classes)
    )
    return model

def get_efficientnet_b0(num_classes=2, pretrained=True):
    """EfficientNet-B0 with compound scaling & SE attention blocks."""
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    # Freeze earlier stages
    for param in model.features[:-2].parameters():
        param.requires_grad = False
    for param in model.features[-2:].parameters():
        param.requires_grad = True
        
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_features, num_classes)
    )
    return model

def build_model(model_name="MobileNetV2", num_classes=2, pretrained=True):
    if model_name == "CustomCNN":
        return CustomMicroplasticCNN(num_classes=num_classes)
    elif model_name == "MobileNetV2":
        return get_mobilenet_v2(num_classes=num_classes, pretrained=pretrained)
    elif model_name == "ResNet18":
        return get_resnet18(num_classes=num_classes, pretrained=pretrained)
    elif model_name == "EfficientNetB0":
        return get_efficientnet_b0(num_classes=num_classes, pretrained=pretrained)
    else:
        raise ValueError(f"Unsupported model architecture: {model_name}")
