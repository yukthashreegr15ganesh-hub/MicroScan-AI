import os
import json
import uuid
from datetime import datetime
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from sqlalchemy import func, desc
from typing import List, Optional, Dict, Any
import numpy as np

from backend.app.database import get_db
from backend.app.models.analysis import AnalysisRecord, CalibrationProfile, ParticleDetectionSession
from backend.app.schemas.analysis import (
    AnalysisResponse, AnalysisHistoryItem, StatisticsResponse, ModelInfoResponse,
    ParticleDetectionResponse, DetectorInfoResponse,
    CalibrationCalculateRequest, CalibrationCalculateResponse,
    CalibrationProfileCreate, CalibrationProfileResponse,
    HumanReviewDecisionRequest, ManualParticleAddRequest, SessionVerificationSummaryResponse
)
from backend.app.services.analyzer import AnalyzerService
from backend.app.security import verify_write_access, is_auth_enabled
from ml.inference.particle_detector import MicroplasticParticleDetector

router = APIRouter()
analyzer_service = AnalyzerService()
particle_detector = MicroplasticParticleDetector()

@router.get("/health")
def health_check():
    return {
        "status": "healthy",
        "backend": "healthy",
        "service": "MicroScan AI API",
        "classifier": "loaded" if analyzer_service.predictor.model is not None else "unavailable",
        "gradcam": "available" if analyzer_service.explainer is not None else "unavailable",
        "particle_detector": particle_detector.status,
        "detector_model": particle_detector.model_name,
        "particle_detector_status": "experimental",
        "model_loaded": analyzer_service.predictor.model is not None,
        "model_name": analyzer_service.predictor.model_name,
        "auth_required": is_auth_enabled()
    }

@router.post("/analyze", response_model=AnalysisResponse)
async def analyze_image(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    _: None = Depends(verify_write_access)
):
    # Validate extension
    allowed_exts = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed types: .tif, .tiff, .png, .jpg, .jpeg"
        )

    # Read bytes
    contents = await file.read()
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(contents) > 50 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File size exceeds maximum 50MB limit.")

    try:
        result = analyzer_service.analyze_file(contents, file.filename, db)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/history", response_model=List[AnalysisHistoryItem])
def get_analysis_history(
    limit: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db)
):
    records = db.query(AnalysisRecord).order_by(desc(AnalysisRecord.created_at)).limit(limit).all()
    history = []
    for r in records:
        history.append(AnalysisHistoryItem(
            id=r.id,
            image_name=r.image_name,
            stored_filename=r.stored_filename,
            prediction=r.prediction,
            confidence=r.confidence,
            processing_time_sec=r.processing_time_sec,
            model_name=r.model_name,
            width=r.width,
            height=r.height,
            image_url=f"/static/results/{r.stored_filename}",
            heatmap_url=f"/static/results/{r.heatmap_filename}" if r.heatmap_filename else None,
            created_at=r.created_at
        ))
    return history

@router.get("/statistics", response_model=StatisticsResponse)
def get_statistics(db: Session = Depends(get_db)):
    total = db.query(AnalysisRecord).count()
    if total == 0:
        return StatisticsResponse(
            total_analyzed=0,
            positive_count=0,
            negative_count=0,
            positive_percentage=0.0,
            avg_confidence=0.0,
            avg_processing_time=0.0,
            recent_activity=[]
        )

    pos_count = db.query(AnalysisRecord).filter(AnalysisRecord.prediction == "Microplastic Present").count()
    neg_count = total - pos_count
    pos_pct = round((pos_count / total) * 100, 2)

    avg_conf = db.query(func.avg(AnalysisRecord.confidence)).scalar() or 0.0
    avg_time = db.query(func.avg(AnalysisRecord.processing_time_sec)).scalar() or 0.0

    recent_records = db.query(AnalysisRecord).order_by(desc(AnalysisRecord.created_at)).limit(7).all()
    recent = [
        {
            "id": r.id,
            "image_name": r.image_name,
            "prediction": r.prediction,
            "confidence": r.confidence,
            "created_at": r.created_at.isoformat()
        }
        for r in recent_records
    ]

    return StatisticsResponse(
        total_analyzed=total,
        positive_count=pos_count,
        negative_count=neg_count,
        positive_percentage=pos_pct,
        avg_confidence=round(float(avg_conf), 4),
        avg_processing_time=round(float(avg_time), 4),
        recent_activity=recent
    )

@router.get("/model-info", response_model=ModelInfoResponse)
def get_model_info():
    info = analyzer_service.get_model_info()
    return info

@router.get("/samples")
def get_sample_images():
    """Provides a list of real ImaMPs microscopy sample images available on disk for quick one-click testing."""
    sample_dir = os.path.abspath("ml/dataset/raw")
    samples = []
    
    # Check CLASE_1
    c1_dir = os.path.join(sample_dir, "CLASE_1")
    if os.path.exists(c1_dir):
        for f in os.listdir(c1_dir)[:5]:
            if f.endswith((".tif", ".png")):
                samples.append({
                    "name": f,
                    "ground_truth": "Microplastic Present",
                    "path": f"/static/samples/CLASE_1/{f}"
                })
                
    # Check CLASE_0
    c0_dir = os.path.join(sample_dir, "CLASE_0")
    if os.path.exists(c0_dir):
        for f in os.listdir(c0_dir)[:5]:
            if f.endswith((".tif", ".png")):
                samples.append({
                    "name": f,
                    "ground_truth": "No Microplastic Detected",
                    "path": f"/static/samples/CLASE_0/{f}"
                })
                
    return samples


# ========================================================
# Phase 3: Particle Detection & Morphology Endpoints
# ========================================================

@router.post("/detect-particles", response_model=ParticleDetectionResponse)
async def detect_particles(
    file: UploadFile = File(...),
    confidence_threshold: Optional[float] = Query(None, ge=0.01, le=1.0, description="Confidence threshold (default: 0.20)"),
    iou_threshold: Optional[float] = Query(None, ge=0.01, le=1.0, description="NMS IoU threshold (default: 0.40)"),
    max_detections: Optional[int] = Query(None, ge=1, le=1000, description="Max detected particles per image (default: 515)"),
    calibration_factor: Optional[float] = Query(None, gt=0.0, description="Microscope calibration factor (um per pixel)"),
    calibration_unit: Optional[str] = Query("um", description="Physical measurement unit (default: um)"),
    calibration_profile: Optional[str] = Query(None, description="Active calibration profile name"),
    render_annotation: Optional[bool] = Query(True, description="Generate annotated visualization overlay"),
    _: None = Depends(verify_write_access),
    db: Session = Depends(get_db)
):
    """
    Detects individual microplastic particles in a microscopy image using YOLOv8n.
    Returns particle coordinates, pixel dimensions, aspect ratio, class breakdown
    (Fragment vs Fiber), and optional calibrated micrometer measurements.
    Saves a persistent ParticleDetectionSession to enable the human verification layer.
    """
    if particle_detector.status != "loaded":
        raise HTTPException(
            status_code=503,
            detail=f"Particle detector is unavailable (status: {particle_detector.status}). Reason: {particle_detector.load_error}"
        )

    # Validate file format
    allowed_exts = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed_exts:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext}'. Allowed formats: .tif, .tiff, .png, .jpg, .jpeg"
        )

    # Read bytes with 50MB safe limit
    contents = await file.read()
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(contents) > 50 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File size exceeds maximum 50MB limit.")

    try:
        # Run genuine particle detection
        result = particle_detector.detect(
            contents,
            conf_threshold=confidence_threshold,
            iou_threshold=iou_threshold,
            max_detections=max_detections,
            calibration_factor=calibration_factor,
            calibration_unit=calibration_unit
        )

        # Generate annotated image if requested
        annotated_url = None
        session_id = f"pdet_{uuid.uuid4().hex}"
        stored_path = os.path.join(analyzer_service.results_dir, f"{session_id}_orig{ext}")
        with open(stored_path, "wb") as f_orig:
            f_orig.write(contents)

        if render_annotation:
            import cv2
            nparr = np.frombuffer(contents, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is not None:
                annotated_img = particle_detector.render_annotated_image(img, result["detections"])
                out_name = f"particle_det_{uuid.uuid4().hex}.jpg"
                out_path = os.path.join(analyzer_service.results_dir, out_name)
                cv2.imwrite(out_path, annotated_img)
                annotated_url = f"/static/results/{out_name}"

        # Persist session in database to support human verification without mutating AI predictions
        conf_used = result["inference_parameters"].get("confidence_threshold", 0.20)
        iou_used = result["inference_parameters"].get("nms_iou_threshold", 0.40)
        frag_cnt = result["class_counts"].get("Fragment", result["class_counts"].get("fragment", 0))
        fiber_cnt = result["class_counts"].get("Fiber", result["class_counts"].get("fiber", 0))

        db_session = ParticleDetectionSession(
            session_id=session_id,
            image_name=file.filename,
            stored_image_path=stored_path,
            annotated_image_url=annotated_url,
            image_width=result["image_width"],
            image_height=result["image_height"],
            model_name=result["model"],
            confidence_threshold=conf_used,
            iou_threshold=iou_used,
            total_ai_detected=result["total_particles_detected"],
            ai_fragment_count=frag_cnt,
            ai_fiber_count=fiber_cnt,
            calibration_profile=calibration_profile,
            calibration_factor=calibration_factor,
            calibration_unit=calibration_unit or "pixels",
            raw_ai_detections_json=json.dumps(result["detections"]),
            human_decisions_json="{}",
            manual_particles_json="[]",
            verified_accepted_count=0,
            verified_rejected_count=0,
            needs_review_count=0,
            manual_additions_count=0
        )
        db.add(db_session)
        db.commit()

        result["session_id"] = session_id
        result["annotated_image_url"] = annotated_url
        result["human_verification"] = {
            "verified_accepted_count": 0,
            "verified_rejected_count": 0,
            "needs_review_count": 0,
            "manual_additions_count": 0,
            "status": "unreviewed"
        }
        return result

    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Particle detection inference error: {str(e)}")

# -------------------------------------------------------------------------
# Phase 5 API Endpoints: Scientific Calibration Protocol & Profiles
# -------------------------------------------------------------------------

@router.post("/calibration/calculate", response_model=CalibrationCalculateResponse)
def calculate_calibration(req: CalibrationCalculateRequest):
    """
    Computes spatial scale factor S = known_distance_um / measured_distance_px
    with strict positive numeric validation according to the standard calibration protocol.
    """
    if req.known_distance_um <= 0:
        raise HTTPException(status_code=422, detail="Known reference distance must be greater than 0.")
    if req.measured_distance_px <= 0:
        raise HTTPException(status_code=422, detail="Measured image distance in pixels must be greater than 0.")

    um_per_px = round(req.known_distance_um / req.measured_distance_px, 6)
    return CalibrationCalculateResponse(
        success=True,
        known_distance_um=req.known_distance_um,
        measured_distance_px=req.measured_distance_px,
        calculated_um_per_pixel=um_per_px,
        objective_magnification=req.objective_magnification or "10x",
        scientific_notice="Physical measurements are calibrated estimates strictly dependent on micrometer precision. Optical sizing does not indicate polymer composition."
    )

@router.get("/calibration/profiles", response_model=List[CalibrationProfileResponse])
def get_calibration_profiles(db: Session = Depends(get_db)):
    """
    Retrieves all saved laboratory microscope calibration profiles.
    """
    profiles = db.query(CalibrationProfile).order_by(CalibrationProfile.created_at.desc()).all()
    return [
        CalibrationProfileResponse(
            id=p.id,
            profile_name=p.profile_name,
            objective_magnification=p.objective_magnification,
            known_distance_um=p.known_distance_um,
            measured_distance_px=p.measured_distance_px,
            um_per_pixel=p.um_per_pixel,
            microscope_model=p.microscope_model,
            camera_model=p.camera_model,
            notes=p.notes,
            created_at=p.created_at.isoformat() if p.created_at else ""
        )
        for p in profiles
    ]

@router.post("/calibration/profiles", response_model=CalibrationProfileResponse)
def create_calibration_profile(
    profile: CalibrationProfileCreate,
    _: None = Depends(verify_write_access),
    db: Session = Depends(get_db)
):
    """
    Saves a new microscope calibration profile with objective magnification separation.
    """
    if profile.known_distance_um <= 0 or profile.measured_distance_px <= 0:
        raise HTTPException(status_code=422, detail="Calibration reference values must be positive non-zero numbers.")

    existing = db.query(CalibrationProfile).filter(CalibrationProfile.profile_name == profile.profile_name).first()
    if existing:
        raise HTTPException(status_code=400, detail=f"A calibration profile with name '{profile.profile_name}' already exists.")

    um_per_px = round(profile.known_distance_um / profile.measured_distance_px, 6)
    new_profile = CalibrationProfile(
        profile_name=profile.profile_name,
        objective_magnification=profile.objective_magnification,
        known_distance_um=profile.known_distance_um,
        measured_distance_px=profile.measured_distance_px,
        um_per_pixel=um_per_px,
        microscope_model=profile.microscope_model,
        camera_model=profile.camera_model,
        notes=profile.notes
    )
    db.add(new_profile)
    db.commit()
    db.refresh(new_profile)

    return CalibrationProfileResponse(
        id=new_profile.id,
        profile_name=new_profile.profile_name,
        objective_magnification=new_profile.objective_magnification,
        known_distance_um=new_profile.known_distance_um,
        measured_distance_px=new_profile.measured_distance_px,
        um_per_pixel=new_profile.um_per_pixel,
        microscope_model=new_profile.microscope_model,
        camera_model=new_profile.camera_model,
        notes=new_profile.notes,
        created_at=new_profile.created_at.isoformat() if new_profile.created_at else ""
    )

# -------------------------------------------------------------------------
# Phase 5 API Endpoints: Human Verification Layer
# -------------------------------------------------------------------------

@router.get("/detections/{session_id}", response_model=SessionVerificationSummaryResponse)
def get_detection_session(session_id: str, db: Session = Depends(get_db)):
    """
    Fetches the particle detection session, merging immutable raw AI predictions with
    recorded human reviewer decisions without mutating the underlying model outputs.
    """
    session = db.query(ParticleDetectionSession).filter(ParticleDetectionSession.session_id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail=f"Detection session '{session_id}' not found.")

    decisions = json.loads(session.human_decisions_json) if session.human_decisions_json else {}
    manuals = json.loads(session.manual_particles_json) if session.manual_particles_json else []

    return SessionVerificationSummaryResponse(
        session_id=session.session_id,
        image_name=session.image_name,
        total_ai_detected=session.total_ai_detected,
        verified_accepted_count=session.verified_accepted_count,
        verified_rejected_count=session.verified_rejected_count,
        needs_review_count=session.needs_review_count,
        manual_additions_count=session.manual_additions_count,
        human_decisions=decisions,
        manual_particles=manuals,
        scientific_notice="Human review decisions are preserved separately. Original AI detections remain immutable."
    )

@router.post("/detections/{session_id}/review")
def submit_human_review_decision(
    session_id: str,
    req: HumanReviewDecisionRequest,
    _: None = Depends(verify_write_access),
    db: Session = Depends(get_db)
):
    """
    Records a human reviewer's decision (accepted, rejected, needs_review) for a specific detection.
    The underlying AI prediction and confidence score are never modified.
    """
    valid_decisions = {"accepted", "rejected", "needs_review"}
    if req.decision not in valid_decisions:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid decision '{req.decision}'. Allowed decisions: {sorted(list(valid_decisions))}"
        )

    session = db.query(ParticleDetectionSession).filter(ParticleDetectionSession.session_id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail=f"Detection session '{session_id}' not found.")

    decisions = json.loads(session.human_decisions_json) if session.human_decisions_json else {}
    decisions[str(req.detection_id)] = {
        "status": req.decision,
        "reviewer_id": req.reviewer_id or "Human Reviewer",
        "notes": req.notes,
        "timestamp": datetime.utcnow().isoformat()
    }

    # Recalculate summary counters
    accepted = sum(1 for v in decisions.values() if v.get("status") == "accepted")
    rejected = sum(1 for v in decisions.values() if v.get("status") == "rejected")
    needs_review = sum(1 for v in decisions.values() if v.get("status") == "needs_review")

    session.human_decisions_json = json.dumps(decisions)
    session.verified_accepted_count = accepted
    session.verified_rejected_count = rejected
    session.needs_review_count = needs_review
    session.updated_at = datetime.utcnow()

    db.commit()

    return {
        "success": True,
        "session_id": session_id,
        "detection_id": req.detection_id,
        "decision": req.decision,
        "verified_accepted_count": accepted,
        "verified_rejected_count": rejected,
        "needs_review_count": needs_review,
        "unreviewed_count": max(0, session.total_ai_detected - (accepted + rejected + needs_review))
    }

@router.post("/detections/{session_id}/manual-particle")
def add_manual_particle(
    session_id: str,
    req: ManualParticleAddRequest,
    _: None = Depends(verify_write_access),
    db: Session = Depends(get_db)
):
    """
    Allows a human expert to manually record a particle that was missed by the YOLO detector.
    """
    if req.class_name not in {"Fragment", "Fiber"}:
        raise HTTPException(status_code=422, detail="Class name must be either 'Fragment' or 'Fiber'.")

    session = db.query(ParticleDetectionSession).filter(ParticleDetectionSession.session_id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail=f"Detection session '{session_id}' not found.")

    manuals = json.loads(session.manual_particles_json) if session.manual_particles_json else []
    new_manual_id = f"manual_{len(manuals) + 1}"
    manual_entry = {
        "id": new_manual_id,
        "class_name": req.class_name,
        "bbox": req.bbox.dict(),
        "reviewer_id": req.reviewer_id or "Human Reviewer",
        "notes": req.notes,
        "timestamp": datetime.utcnow().isoformat()
    }
    manuals.append(manual_entry)

    session.manual_particles_json = json.dumps(manuals)
    session.manual_additions_count = len(manuals)
    session.updated_at = datetime.utcnow()

    db.commit()

    return {
        "success": True,
        "session_id": session_id,
        "manual_particle_id": new_manual_id,
        "total_manual_additions": len(manuals)
    }


@router.get("/detector-info", response_model=DetectorInfoResponse)
def get_detector_info():
    """
    Returns architecture, configuration, checkpoint provenance, and empirical evaluation metrics
    for the active YOLOv8 particle detector.
    """
    import json
    metrics_data = {}

    if particle_detector.model_name == "YOLOv8s":
        p7_table = os.path.abspath("reports/phase7/model_comparison_table.json")
        if os.path.exists(p7_table):
            try:
                with open(p7_table) as f:
                    rows = json.load(f)
                for r in rows:
                    if r.get("architecture") == "YOLOv8s":
                        metrics_data = {
                            "evaluation_split": "EDAM-13 Validation Split (202 images, 4,047 ground-truth particles; external validation pending)",
                            "precision": r.get("precision"),
                            "recall": r.get("recall"),
                            "f1_score": r.get("f1_score"),
                            "map50": r.get("map50"),
                            "map50_95": r.get("map50_95"),
                            "fragment_precision": r.get("fragment_precision"),
                            "fragment_recall": r.get("fragment_recall"),
                            "fiber_precision": r.get("fiber_precision"),
                            "fiber_recall": r.get("fiber_recall"),
                        }
                        break
            except Exception:
                pass
        arch_label = "Ultralytics YOLOv8s (Small Detection Head, 11.13M params)"
    else:
        arch_label = "Ultralytics YOLOv8n (Nano Detection Head, 3.01M params)"

    if not metrics_data:
        metrics_file = os.path.abspath("reports/phase2_5/phase2_5_final_test_metrics.json")
        if not os.path.exists(metrics_file):
            metrics_file = os.path.abspath("reports/phase2_evaluation_metrics.json")
        if os.path.exists(metrics_file):
            try:
                with open(metrics_file) as f:
                    metrics_data = json.load(f)
            except Exception:
                pass

    return DetectorInfoResponse(
        detector_name="MicroScan AI YOLOv8 Particle Detector",
        architecture=arch_label,
        checkpoint_availability=(particle_detector.status == "loaded"),
        checkpoint_path=particle_detector.model_path,
        class_names=particle_detector.class_names,
        default_inference_settings={
            "input_resolution": [particle_detector.default_imgsz, particle_detector.default_imgsz],
            "confidence_threshold": particle_detector.default_conf,
            "nms_iou_threshold": particle_detector.default_iou,
            "max_detections": particle_detector.default_max_det
        },
        input_image_size=[particle_detector.default_imgsz, particle_detector.default_imgsz],
        device=particle_detector.device,
        model_initialization_status=particle_detector.status,
        status="experimental",
        evaluation_metrics=metrics_data,
        scientific_notice="Metrics are measured on the EDAM-13 Microplastics in Sewage validation split (Lee et al., 2024; 202 images, 4,047 particles). Independent external multi-center validation has not yet been completed, and optical vision does not identify chemical polymer composition."
    )
