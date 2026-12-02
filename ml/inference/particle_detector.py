"""
MicroScan AI - Particle Detection & Morphology Inference Module
Loads and runs the trained YOLOv8 particle detector (Phase 2.5 champion).
Extracts bounding boxes, counts, morphology classes (Fragment vs Fiber),
aspect ratios, and optional microscope scale calibration (um/pixel).
"""

import os
import time
import cv2
import numpy as np
from PIL import Image

# Ensure custom ultralytics configuration directory without overriding container/env settings
os.environ.setdefault(
    'YOLO_CONFIG_DIR',
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".ultralytics"))
)

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except Exception as e:
    ULTRALYTICS_AVAILABLE = False
    YOLO = None
    print(f"[ParticleDetector] Warning: Ultralytics YOLO not available: {e}")

class MicroplasticParticleDetector:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(MicroplasticParticleDetector, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, model_path=None):
        if self._initialized:
            return
            
        base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        p7_env = os.getenv("DETECTOR_CHAMPION_PATH")
        p2_5_env = os.getenv("DETECTOR_FALLBACK_PATH")
        p7_champ = p7_env or os.path.join(base_dir, "models", "particle_detector", "phase7_yolov8s_champion.pt")
        p2_5 = p2_5_env or os.path.join(base_dir, "models", "particle_detector", "phase2_5_best.pt")
        p2_orig = os.path.join(base_dir, "models", "particle_detector", "best_particle_detector.pt")

        if model_path is None:
            # Phase 7 Champion Checkpoint: YOLOv8s with Phase 2.5 and Phase 2 fallbacks
            if os.path.exists(p7_champ):
                model_path = p7_champ
                self.model_name = "YOLOv8s"
            elif os.path.exists(p2_5):
                model_path = p2_5
                self.model_name = "YOLOv8n"
            else:
                model_path = p2_orig
                self.model_name = "YOLOv8n"
        else:
            self.model_name = "YOLOv8s" if "yolov8s" in str(model_path).lower() else "YOLOv8n"
            
        self.model_path = os.path.abspath(model_path)
        self.fallback_model_path = os.path.abspath(p2_5)
        self.model = None
        self.status = "unloaded"
        self.load_error = None
        env_device = os.getenv("DETECTOR_DEVICE")
        if env_device == "cuda":
            try:
                import torch
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                self.device = "cpu"
        else:
            self.device = "cpu"
        
        # Verified Champion Inference Configuration (YOLOv8s @ 800-1024)
        self.default_imgsz = 800
        self.default_conf = 0.20
        self.default_iou = 0.40
        self.default_max_det = 515
        self.class_names = {0: "Fragment", 1: "Fiber"}
        
        self.load_model()
        self._initialized = True

    def load_model(self):
        if not ULTRALYTICS_AVAILABLE:
            self.status = "unavailable"
            self.load_error = "Ultralytics package not importable."
            return
            
        if not os.path.exists(self.model_path):
            self.status = "not_found"
            self.load_error = f"Checkpoint not found at: {self.model_path}"
            return
            
        try:
            print(f"[ParticleDetector] Loading YOLOv8 model from {self.model_path} on {self.device}...")
            self.model = YOLO(self.model_path)
            self.status = "loaded"
            self.load_error = None
            print(f"[ParticleDetector] Successfully loaded {self.model_name} particle detector!")
        except Exception as e:
            self.status = "error"
            self.load_error = str(e)
            print(f"[ParticleDetector] Error loading model: {e}")

    def detect(
        self,
        image_input,
        conf_threshold: float = None,
        iou_threshold: float = None,
        max_detections: int = None,
        calibration_factor: float = None,
        calibration_unit: str = "um"
    ) -> dict:
        """
        Executes particle detection on an image input (file path, bytes, or numpy array).
        Returns structured detection output with bounding boxes, pixel dimensions,
        aspect ratios, counts, and optional physical calibration measurements.
        """
        if self.status != "loaded" or self.model is None:
            raise RuntimeError(f"Particle detector is not ready (status: {self.status}). Error: {self.load_error}")
            
        conf = self.default_conf if conf_threshold is None else float(conf_threshold)
        iou = self.default_iou if iou_threshold is None else float(iou_threshold)
        max_det = self.default_max_det if max_detections is None else int(max_detections)
        
        # Load image into numpy RGB
        if isinstance(image_input, (str, os.PathLike)):
            img = cv2.imread(str(image_input))
            if img is None:
                raise ValueError(f"Could not read image file at {image_input}")
            orig_h, orig_w = img.shape[:2]
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        elif isinstance(image_input, bytes):
            nparr = np.frombuffer(image_input, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("Could not decode image bytes into valid picture.")
            orig_h, orig_w = img.shape[:2]
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        elif isinstance(image_input, np.ndarray):
            orig_h, orig_w = image_input.shape[:2]
            rgb_img = image_input
        else:
            raise ValueError(f"Unsupported image_input type: {type(image_input)}")
            
        # Run inference
        t0 = time.time()
        results = self.model.predict(
            rgb_img,
            imgsz=self.default_imgsz,
            device=self.device,
            conf=conf,
            iou=iou,
            max_det=max_det,
            verbose=False
        )[0]
        inference_time_ms = round((time.time() - t0) * 1000.0, 2)
        
        boxes = results.boxes
        num_detected = len(boxes)
        
        detections = []
        class_counts = {
            "fragment": 0,
            "fiber": 0,
            "Fragment": 0,
            "Fiber": 0
        }
        
        has_calibration = (calibration_factor is not None and calibration_factor > 0)
        
        for idx, b in enumerate(boxes):
            cid = int(b.cls[0].item())
            confidence = round(float(b.conf[0].item()), 4)
            xyxy = b.xyxy[0].cpu().numpy()
            
            # Clamp coordinates to original image boundaries
            x1 = max(0, min(orig_w, int(round(xyxy[0]))))
            y1 = max(0, min(orig_h, int(round(xyxy[1]))))
            x2 = max(0, min(orig_w, int(round(xyxy[2]))))
            y2 = max(0, min(orig_h, int(round(xyxy[3]))))
            
            w_px = max(1, x2 - x1)
            h_px = max(1, y2 - y1)
            area_px2 = w_px * h_px
            aspect_ratio = round(max(w_px, h_px) / max(1e-3, min(w_px, h_px)), 2)
            
            cname = self.class_names.get(cid, f"Class_{cid}")
            if cid == 0 or cname.lower() == "fragment":
                class_counts["fragment"] += 1
                class_counts["Fragment"] += 1
            elif cid == 1 or cname.lower() == "fiber":
                class_counts["fiber"] += 1
                class_counts["Fiber"] += 1
                
            det_item = {
                "id": idx + 1,
                "class_id": cid,
                "class_name": cname,
                "confidence": confidence,
                "bbox": {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2
                },
                "width_px": w_px,
                "height_px": h_px,
                "area_px2": area_px2,
                "aspect_ratio": aspect_ratio
            }
            
            # Optional microscope calibration
            if has_calibration:
                det_item["calibrated_dimensions"] = {
                    "width_um": round(w_px * calibration_factor, 2),
                    "height_um": round(h_px * calibration_factor, 2),
                    "area_um2": round(area_px2 * (calibration_factor ** 2), 2),
                    "estimated_length_um": round(max(w_px, h_px) * calibration_factor, 2),
                    "unit": calibration_unit
                }
                
            detections.append(det_item)
            
        total_counted = len(detections)
        frag_pct = round((class_counts["Fragment"] / max(1, total_counted)) * 100.0, 2) if total_counted > 0 else 0.0
        fib_pct = round((class_counts["Fiber"] / max(1, total_counted)) * 100.0, 2) if total_counted > 0 else 0.0
        
        response = {
            "success": True,
            "model": self.model_name,
            "status": "experimental",
            "image_width": orig_w,
            "image_height": orig_h,
            "total_particles_detected": total_counted,
            "class_counts": class_counts,
            "class_percentages": {
                "fragment": frag_pct,
                "fiber": fib_pct,
                "Fragment": frag_pct,
                "Fiber": fib_pct
            },
            "inference_time_ms": inference_time_ms,
            "inference_parameters": {
                "imgsz": self.default_imgsz,
                "confidence_threshold": conf,
                "nms_iou_threshold": iou,
                "max_detections": max_det,
                "device": self.device
            },
            "calibration": {
                "calibration_available": has_calibration,
                "physical_measurements_available": has_calibration,
                "measurement_unit": calibration_unit if has_calibration else "pixels",
                "calibration_factor_um_per_px": calibration_factor if has_calibration else None
            },
            "scientific_disclaimer": "Detected particle count reflects optical bounding boxes on the photographed field of view, not certified volumetric water concentration. Morphology is limited to visual categories (Fragment/Fiber) and does not identify chemical polymer composition without spectroscopy.",
            "detections": detections
        }
        
        return response

    def render_annotated_image(self, rgb_img: np.ndarray, detections: list) -> np.ndarray:
        """
        Renders bounding boxes and class labels directly onto a copy of the original image,
        preserving original image dimensions with high-contrast badge colors.
        Cyan = Fragment, Magenta = Fiber.
        """
        annotated = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR) if len(rgb_img.shape) == 3 else rgb_img.copy()
        
        colors = {
            0: (230, 180, 0),   # Cyan / Blue
            1: (200, 50, 220)   # Magenta / Pink
        }
        
        for det in detections:
            cid = det["class_id"]
            cname = det["class_name"]
            conf = det["confidence"]
            b = det["bbox"]
            x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
            
            color = colors.get(cid, (0, 255, 0))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            
            label_text = f"{cname} {conf:.2f}"
            (tw, th), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(annotated, label_text, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
        return annotated
