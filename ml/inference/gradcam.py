import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.cm as cm

sys.path.append(os.path.abspath("."))
from ml.training.models import build_model

class GradCAMExplainer:
    """
    Scientifically sound Gradient-weighted Class Activation Mapping (Grad-CAM)
    for microscopy convolutional neural networks (EfficientNetB0, ResNet18, MobileNetV2).
    
    Academic Disclosure:
    Grad-CAM highlights coarse visual receptive fields and saliency regions that
    influence the neural prediction. It must NOT be described as a pixel-accurate
    particle segmentation mask.
    """
    def __init__(self, model, model_name="EfficientNetB0", device=None):
        self.model = model
        self.model_name = model_name
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

        self.gradients = None
        self.activations = None

        # Determine target convolutional layer
        self.target_layer = self._get_target_layer()
        self._register_hooks()

    def _get_target_layer(self):
        if self.model_name == "ResNet18":
            return self.model.layer4[-1]
        elif self.model_name == "EfficientNetB0":
            return self.model.features[-1]
        elif self.model_name == "MobileNetV2":
            return self.model.features[-1]
        elif self.model_name == "CustomCNN":
            return self.model.features[12] # Block 4 Conv2d
        else:
            # Fallback to last Conv2d child
            for module in reversed(list(self.model.modules())):
                if isinstance(module, torch.nn.Conv2d):
                    return module
            raise ValueError(f"Could not find a convolutional target layer for {self.model_name}")

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate_heatmap(self, input_tensor, target_class=None):
        """
        Computes the normalized 2D Grad-CAM saliency heatmap for the given input tensor.
        """
        self.model.zero_grad()
        logits = self.model(input_tensor)

        if target_class is None:
            target_class = torch.argmax(logits, dim=1).item()

        # Score for class of interest
        score = logits[0, target_class]
        score.backward(retain_graph=True)

        # Global average pooling of gradients
        # gradients shape: [1, C, H, W]
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        # Weighted linear combination of activation maps
        cam = torch.sum(weights * self.activations, dim=1).squeeze(0)
        
        # Apply ReLU to retain only features with positive influence
        cam = F.relu(cam)

        cam_np = cam.cpu().numpy()
        # Normalize between 0 and 1
        if cam_np.max() > cam_np.min():
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
        else:
            cam_np = np.zeros_like(cam_np)

        return cam_np, target_class, logits.detach()

    def create_overlay(self, original_pil_image, cam_heatmap, alpha=0.45, colormap_name="turbo"):
        """
        Overlays the 2D Grad-CAM heatmap onto the original image.
        Returns:
            overlay_pil: PIL.Image of the blended visualization
            heatmap_pil: PIL.Image of the pure colored heatmap
        """
        orig_w, orig_h = original_pil_image.size
        # Resize heatmap to original dimensions
        heatmap_img = Image.fromarray(np.uint8(cam_heatmap * 255)).resize((orig_w, orig_h), Image.Resampling.BICUBIC)
        heatmap_arr = np.array(heatmap_img) / 255.0

        # Apply colormap
        import matplotlib
        cmap = matplotlib.colormaps[colormap_name]
        colored_heatmap = cmap(heatmap_arr)[:, :, :3] # discard alpha channel -> RGB in [0, 1]
        colored_heatmap = np.uint8(colored_heatmap * 255)
        heatmap_pil = Image.fromarray(colored_heatmap)

        # Blend with original
        orig_rgb = np.array(original_pil_image.convert("RGB"))
        blended = np.uint8((1.0 - alpha) * orig_rgb + alpha * colored_heatmap)
        overlay_pil = Image.fromarray(blended)

        return overlay_pil, heatmap_pil

if __name__ == "__main__":
    # Test on real sample
    sample_path = "ml/dataset/raw/sample_test/MP2235.tif"
    if os.path.exists(sample_path):
        from ml.inference.predictor import MicroplasticPredictor
        pred_service = MicroplasticPredictor()
        explainer = GradCAMExplainer(pred_service.model, model_name=pred_service.model_name)
        
        with Image.open(sample_path) as img:
            pil_img = img.convert("RGB")
            
        tensor = pred_service.transform(pil_img).unsqueeze(0).to(pred_service.device)
        cam, cls_idx, logits = explainer.generate_heatmap(tensor)
        print(f"Generated Grad-CAM for class {cls_idx}. Heatmap shape: {cam.shape}, min: {cam.min():.3f}, max: {cam.max():.3f}")
        
        overlay, colored = explainer.create_overlay(pil_img, cam)
        os.makedirs("reports/gradcam_samples", exist_ok=True)
        overlay.save("reports/gradcam_samples/test_overlay.png")
        print("Successfully saved test overlay to reports/gradcam_samples/test_overlay.png!")
