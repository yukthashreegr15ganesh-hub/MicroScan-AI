from pydantic import BaseModel
from typing import Optional, Dict, Any, List
from datetime import datetime

class AnalysisResponse(BaseModel):
    id: Optional[int] = None
    prediction: str
    confidence: float
    model_name: str
    processing_time: float
    image_name: str
    dimensions: List[int]
    raw_probabilities: Dict[str, float]
    image_url: Optional[str] = None
    heatmap_url: Optional[str] = None
    created_at: Optional[datetime] = None

class AnalysisHistoryItem(BaseModel):
    id: int
    image_name: str
    stored_filename: str
    prediction: str
    confidence: float
    processing_time_sec: float
    model_name: str
    width: Optional[int] = None
    height: Optional[int] = None
    image_url: str
    heatmap_url: Optional[str] = None
    created_at: datetime

    class Config:
        from_attributes = True

class StatisticsResponse(BaseModel):
    total_analyzed: int
    positive_count: int
    negative_count: int
    positive_percentage: float
    avg_confidence: float
    avg_processing_time: float
    recent_activity: List[Dict[str, Any]]

class ModelInfoResponse(BaseModel):
    model_name: str
    architecture_family: str
    input_resolution: List[int]
    total_classes: int
    classes: List[str]
    training_dataset: str
    citation_doi: str
    validation_accuracy: Optional[float] = None
    validation_f1: Optional[float] = None
    test_accuracy: Optional[float] = None
    test_f1: Optional[float] = None
    test_roc_auc: Optional[float] = None
    confusion_matrix: Optional[List[List[int]]] = None
    checkpoint_timestamp: Optional[str] = None


# ========================================================
# Phase 3: Particle Detection Schemas
# ========================================================

class BoundingBox(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int

class CalibratedDimensions(BaseModel):
    width_um: float
    height_um: float
    area_um2: float
    estimated_length_um: float
    unit: str = "um"

class ParticleDetectionItem(BaseModel):
    id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: BoundingBox
    width_px: int
    height_px: int
    area_px2: int
    aspect_ratio: float
    calibrated_dimensions: Optional[CalibratedDimensions] = None
    review_status: Optional[str] = "unreviewed"  # "unreviewed", "accepted", "rejected", "needs_review"

class ParticleDetectionResponse(BaseModel):
    success: bool
    session_id: Optional[str] = None
    model: str
    status: str
    image_width: int
    image_height: int
    total_particles_detected: int
    class_counts: Dict[str, int]
    class_percentages: Dict[str, float]
    inference_time_ms: float
    inference_parameters: Dict[str, Any]
    calibration: Dict[str, Any]
    annotated_image_url: Optional[str] = None
    scientific_disclaimer: str
    human_verification: Optional[Dict[str, Any]] = None
    detections: List[ParticleDetectionItem]

class DetectorInfoResponse(BaseModel):
    detector_name: str
    architecture: str
    checkpoint_availability: bool
    checkpoint_path: str
    class_names: Dict[int, str]
    default_inference_settings: Dict[str, Any]
    input_image_size: List[int]
    device: str
    model_initialization_status: str
    status: str
    evaluation_metrics: Dict[str, Any]
    scientific_notice: str

# -------------------------------------------------------------------------
# Phase 5 Schemas: Calibration Protocol & Human Verification Layer
# -------------------------------------------------------------------------

class CalibrationCalculateRequest(BaseModel):
    known_distance_um: float
    measured_distance_px: float
    objective_magnification: Optional[str] = "10x"

class CalibrationCalculateResponse(BaseModel):
    success: bool
    known_distance_um: float
    measured_distance_px: float
    calculated_um_per_pixel: float
    objective_magnification: str
    formula: str = "um_per_pixel = known_distance_um / measured_distance_px"
    scientific_notice: str

class CalibrationProfileCreate(BaseModel):
    profile_name: str
    objective_magnification: str
    known_distance_um: float
    measured_distance_px: float
    microscope_model: Optional[str] = None
    camera_model: Optional[str] = None
    notes: Optional[str] = None

class CalibrationProfileResponse(BaseModel):
    id: int
    profile_name: str
    objective_magnification: str
    known_distance_um: float
    measured_distance_px: float
    um_per_pixel: float
    microscope_model: Optional[str] = None
    camera_model: Optional[str] = None
    notes: Optional[str] = None
    created_at: str

class HumanReviewDecisionRequest(BaseModel):
    detection_id: int
    decision: str  # "accepted", "rejected", "needs_review"
    reviewer_id: Optional[str] = "Reviewer"
    notes: Optional[str] = None

class ManualParticleAddRequest(BaseModel):
    class_name: str  # "Fragment" or "Fiber"
    bbox: BoundingBox
    reviewer_id: Optional[str] = "Reviewer"
    notes: Optional[str] = None

class SessionVerificationSummaryResponse(BaseModel):
    session_id: str
    image_name: str
    total_ai_detected: int
    verified_accepted_count: int
    verified_rejected_count: int
    needs_review_count: int
    manual_additions_count: int
    human_decisions: Dict[str, Any]
    manual_particles: List[Dict[str, Any]]
    scientific_notice: str

