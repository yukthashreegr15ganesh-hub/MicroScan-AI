from sqlalchemy import Column, Integer, String, Float, DateTime, Text, Boolean
from datetime import datetime
from backend.app.database import Base

class AnalysisRecord(Base):
    """Whole-slide image classification history record (Preserved 100%)."""
    __tablename__ = "analyses"

    id = Column(Integer, primary_key=True, index=True)
    image_name = Column(String(255), nullable=False)
    stored_filename = Column(String(255), nullable=False)
    heatmap_filename = Column(String(255), nullable=True)
    file_size_bytes = Column(Integer, nullable=False)
    width = Column(Integer, nullable=True)
    height = Column(Integer, nullable=True)
    prediction = Column(String(64), nullable=False)
    confidence = Column(Float, nullable=False)
    prob_microplastic = Column(Float, nullable=False)
    prob_no_microplastic = Column(Float, nullable=False)
    processing_time_sec = Column(Float, nullable=False)
    model_name = Column(String(64), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

class CalibrationProfile(Base):
    """Laboratory microscope optical calibration profile."""
    __tablename__ = "calibration_profiles"

    id = Column(Integer, primary_key=True, index=True)
    profile_name = Column(String(128), unique=True, index=True, nullable=False)
    objective_magnification = Column(String(64), nullable=False)  # e.g. "10x", "20x", "40x"
    known_distance_um = Column(Float, nullable=False)
    measured_distance_px = Column(Float, nullable=False)
    um_per_pixel = Column(Float, nullable=False)
    microscope_model = Column(String(128), nullable=True)
    camera_model = Column(String(128), nullable=True)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

class ParticleDetectionSession(Base):
    """
    Particle detection session with immutable AI predictions and separated human review layer.
    Original model outputs are preserved permanently in raw_ai_detections_json.
    """
    __tablename__ = "particle_detection_sessions"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(64), unique=True, index=True, nullable=False)
    image_name = Column(String(255), nullable=False)
    stored_image_path = Column(String(512), nullable=False)
    annotated_image_url = Column(String(512), nullable=True)
    image_width = Column(Integer, nullable=False)
    image_height = Column(Integer, nullable=False)
    model_name = Column(String(64), default="YOLOv8n", nullable=False)
    confidence_threshold = Column(Float, nullable=False)
    iou_threshold = Column(Float, nullable=False)
    
    # Original Immutable AI Predicted Counts
    total_ai_detected = Column(Integer, default=0, nullable=False)
    ai_fragment_count = Column(Integer, default=0, nullable=False)
    ai_fiber_count = Column(Integer, default=0, nullable=False)

    # Optical Calibration Metadata
    calibration_profile = Column(String(128), nullable=True)
    calibration_factor = Column(Float, nullable=True)
    calibration_unit = Column(String(32), default="pixels", nullable=False)

    # Immutable raw AI predictions JSON: [{"id": 0, "class_name": "Fragment", "confidence": 0.85, ...}]
    raw_ai_detections_json = Column(Text, nullable=False)

    # Human Review Layer: Separated review decisions (never mutates raw_ai_detections_json)
    # Format: {"0": {"status": "accepted", "reviewer": "Dr. Smith", "notes": "Confirmed fragment", "timestamp": "..."}}
    human_decisions_json = Column(Text, default="{}", nullable=False)

    # Manually Recorded Missed Particles (Added by human reviewer)
    # Format: [{"id": "m1", "class_name": "Fiber", "bbox": {...}, "reviewer": "...", "timestamp": "..."}]
    manual_particles_json = Column(Text, default="[]", nullable=False)

    # Aggregate Review Summary Counters
    verified_accepted_count = Column(Integer, default=0, nullable=False)
    verified_rejected_count = Column(Integer, default=0, nullable=False)
    needs_review_count = Column(Integer, default=0, nullable=False)
    manual_additions_count = Column(Integer, default=0, nullable=False)

    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

