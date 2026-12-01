import os
import sys
import time
from PIL import Image
import torch
import torchvision.transforms as transforms

sys.path.append(os.path.abspath("."))
from ml.training.models import build_model

class MicroplasticPredictor:
    """
    Production-grade inference service for MicroScan AI.
    Loads real PyTorch checkpoint, validates image format/dimensions,
    normalizes input tensor and produces genuine classification confidence.
    """
    CLASS_NAMES = {
        0: "No Microplastic Detected",
        1: "Microplastic Present"
    }

    def __init__(self, checkpoint_path=None, device=None):
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        if checkpoint_path is None:
            checkpoint_path = os.getenv("CLASSIFIER_CHECKPOINT_PATH") or os.path.join(base_dir, "ml", "saved_models", "best_model.pt")
        if not os.path.isabs(checkpoint_path):
            if not os.path.exists(checkpoint_path):
                checkpoint_path = os.path.join(base_dir, checkpoint_path)
        self.checkpoint_path = checkpoint_path
        env_device = os.getenv("CLASSIFIER_DEVICE")
        if device is not None:
            self.device = device
        elif env_device:
            self.device = torch.device(env_device if (env_device == "cpu" or torch.cuda.is_available()) else "cpu")
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.model_name = "MobileNetV2"
        self.target_size = (224, 224)
        
        # Preprocessing transform
        self.transform = transforms.Compose([
            transforms.Resize(self.target_size, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self._load_checkpoint()

    def _load_checkpoint(self):
        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(f"Checkpoint file {self.checkpoint_path} not found.")
            
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        self.model_name = checkpoint.get("model_name", "MobileNetV2")
        self.model = build_model(model_name=self.model_name, num_classes=2, pretrained=False)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(self.device)
        self.model.eval()
        print(f"[MicroplasticPredictor] Successfully loaded {self.model_name} from {self.checkpoint_path} on {self.device}")

    def predict(self, image_path, original_filename=None):
        """
        Executes genuine deep learning inference on an input image.
        Returns:
            dict matching the exact required schema:
            {
                "prediction": "Microplastic Present",
                "confidence": 0.0,
                "model_name": "...",
                "processing_time": 0.0,
                "image_name": "...",
                "dimensions": [w, h],
                "raw_probabilities": {"no_microplastic": 0.0, "microplastic_present": 0.0}
            }
        """
        start_time = time.perf_counter()
        
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Input image not found at {image_path}")
            
        fname = original_filename or os.path.basename(image_path)
        
        # Validate readability and load image
        try:
            with Image.open(image_path) as raw_img:
                raw_img.verify()
            with Image.open(image_path) as pil_img:
                pil_img = pil_img.convert("RGB")
                orig_w, orig_h = pil_img.size
        except Exception as e:
            raise ValueError(f"Invalid or corrupted microscopy image: {e}")

        # Preprocess to tensor
        input_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        
        # Inference
        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0)
            
        prob_nmp = float(probs[0].item())
        prob_mp = float(probs[1].item())
        
        predicted_idx = 1 if prob_mp >= 0.50 else 0
        predicted_class = self.CLASS_NAMES[predicted_idx]
        confidence = prob_mp if predicted_idx == 1 else prob_nmp
        
        elapsed_sec = time.perf_counter() - start_time
        
        return {
            "prediction": predicted_class,
            "confidence": round(confidence, 4),
            "model_name": self.model_name,
            "processing_time": round(elapsed_sec, 4),
            "image_name": fname,
            "dimensions": [orig_w, orig_h],
            "raw_probabilities": {
                "no_microplastic": round(prob_nmp, 4),
                "microplastic_present": round(prob_mp, 4)
            }
        }

if __name__ == "__main__":
    predictor = MicroplasticPredictor()
    # Test on one real raw image
    sample_img = "ml/dataset/raw/sample_test/MP2235.tif"
    if os.path.exists(sample_img):
        res = predictor.predict(sample_img)
        print("Inference Result on MP2235.tif:")
        import pprint
        pprint.pprint(res)
