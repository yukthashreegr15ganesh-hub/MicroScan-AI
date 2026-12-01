import os
import uuid
import json
from PIL import Image
from backend.app.models.analysis import AnalysisRecord
from ml.inference.predictor import MicroplasticPredictor
from ml.inference.gradcam import GradCAMExplainer

class AnalyzerService:
    def __init__(self, upload_dir=None, results_dir=None):
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        if upload_dir is None:
            upload_dir = os.getenv("UPLOAD_STORAGE_DIR") or os.path.join(base_dir, "uploads")
        if results_dir is None:
            results_dir = os.getenv("RESULTS_STORAGE_DIR") or os.path.join(base_dir, "results")
            
        self.upload_dir = os.path.abspath(upload_dir)
        self.results_dir = os.path.abspath(results_dir)
        os.makedirs(self.upload_dir, exist_ok=True)
        os.makedirs(self.results_dir, exist_ok=True)
        
        # Initialize singleton predictor and explainer
        self.predictor = MicroplasticPredictor()
        self.explainer = GradCAMExplainer(
            self.predictor.model,
            model_name=self.predictor.model_name,
            device=self.predictor.device
        )
        
    def analyze_file(self, file_bytes: bytes, original_filename: str, db_session) -> dict:
        # Validate allowed extensions
        allowed_exts = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
        ext = os.path.splitext(original_filename)[1].lower()
        if ext not in allowed_exts:
            raise ValueError(f"Unsupported file format '{ext}'. Supported formats: .tif, .tiff, .png, .jpg, .jpeg")
            
        file_uuid = uuid.uuid4().hex
        stored_raw_name = f"{file_uuid}{ext}"
        stored_raw_path = os.path.join(self.upload_dir, stored_raw_name)
        
        # Save raw file
        with open(stored_raw_path, "wb") as f:
            f.write(file_bytes)
            
        # Create web-displayable preview image (PNG)
        web_preview_name = f"{file_uuid}.png"
        web_preview_path = os.path.join(self.results_dir, web_preview_name)
        try:
            with Image.open(stored_raw_path) as img:
                rgb_img = img.convert("RGB")
                rgb_img.save(web_preview_path, "PNG")
        except Exception as e:
            if os.path.exists(stored_raw_path):
                os.remove(stored_raw_path)
            raise ValueError(f"Corrupted microscopy image file: {e}")
            
        # Run genuine model inference
        inference_result = self.predictor.predict(stored_raw_path, original_filename=original_filename)
        
        # Generate Grad-CAM Explainability Visualization
        heatmap_preview_name = f"{file_uuid}_gradcam.png"
        heatmap_preview_path = os.path.join(self.results_dir, heatmap_preview_name)
        try:
            tensor = self.predictor.transform(rgb_img).unsqueeze(0).to(self.predictor.device)
            target_cls = 1 if inference_result["prediction"] == "Microplastic Present" else 0
            cam_heatmap, _, _ = self.explainer.generate_heatmap(tensor, target_class=target_cls)
            overlay_pil, _ = self.explainer.create_overlay(rgb_img, cam_heatmap)
            overlay_pil.save(heatmap_preview_path, "PNG")
            heatmap_url = f"/static/results/{heatmap_preview_name}"
        except Exception as e:
            print(f"[AnalyzerService] Warning: Grad-CAM generation failed: {e}")
            heatmap_preview_name = None
            heatmap_url = None

        # Save record in SQLite
        record = AnalysisRecord(
            image_name=original_filename,
            stored_filename=web_preview_name,
            heatmap_filename=heatmap_preview_name,
            file_size_bytes=len(file_bytes),
            width=inference_result["dimensions"][0],
            height=inference_result["dimensions"][1],
            prediction=inference_result["prediction"],
            confidence=inference_result["confidence"],
            prob_microplastic=inference_result["raw_probabilities"]["microplastic_present"],
            prob_no_microplastic=inference_result["raw_probabilities"]["no_microplastic"],
            processing_time_sec=inference_result["processing_time"],
            model_name=inference_result["model_name"]
        )
        db_session.add(record)
        db_session.commit()
        db_session.refresh(record)
        
        inference_result["id"] = record.id
        inference_result["image_url"] = f"/static/results/{web_preview_name}"
        inference_result["heatmap_url"] = heatmap_url
        inference_result["created_at"] = record.created_at
        return inference_result

    def get_model_info(self) -> dict:
        eval_path = "ml/saved_models/evaluation_report.json"
        eval_data = {}
        if os.path.exists(eval_path):
            try:
                with open(eval_path, "r") as f:
                    eval_data = json.load(f)
            except Exception:
                pass

        hist_path = "ml/saved_models/training_history.json"
        hist_data = {}
        if os.path.exists(hist_path):
            try:
                with open(hist_path, "r") as f:
                    hist_data = json.load(f)
            except Exception:
                pass
                
        val_acc = max(hist_data.get("val_acc", [0.0])) if hist_data.get("val_acc") else None
        val_f1 = max(hist_data.get("val_f1", [0.0])) if hist_data.get("val_f1") else None

        family_map = {
            "ResNet18": "Deep Residual Network (ResNet18 Transfer Learning)",
            "MobileNetV2": "Inverted Residuals CNN (MobileNetV2 Transfer Learning)",
            "EfficientNetB0": "Compound Scaled CNN (EfficientNet-B0 Transfer Learning)",
            "CustomCNN": "Custom 4-Block Conv2D with BatchNorm"
        }
        arch_family = family_map.get(self.predictor.model_name, "Deep Convolutional Neural Network")

        return {
            "model_name": self.predictor.model_name,
            "architecture_family": arch_family,
            "input_resolution": [224, 224, 3],
            "total_classes": 2,
            "classes": ["No Microplastic Detected", "Microplastic Present"],
            "training_dataset": "ImaMPs (Images of Microplastics in Freshwater from State of Mexico)",
            "citation_doi": "10.5281/zenodo.18027599",
            "validation_accuracy": val_acc,
            "validation_f1": val_f1,
            "test_accuracy": eval_data.get("accuracy"),
            "test_f1": eval_data.get("f1"),
            "test_roc_auc": eval_data.get("roc_auc"),
            "confusion_matrix": eval_data.get("confusion_matrix"),
            "checkpoint_timestamp": eval_data.get("evaluation_timestamp")
        }
