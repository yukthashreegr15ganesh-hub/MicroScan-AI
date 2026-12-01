import React, { useState, useRef, useEffect } from 'react';
import {
  Upload,
  Microscope,
  FileText,
  AlertTriangle,
  RefreshCw,
  Sparkles,
  Image as ImageIcon,
  Info,
  Layers,
  Cpu,
  Clock,
  Download,
  Sliders,
  CheckCircle2,
  Trash2,
  HelpCircle,
  ExternalLink,
} from 'lucide-react';
import DetectionCanvas from './DetectionCanvas';
import ParticleDetailsTable from './ParticleDetailsTable';
import CalibrationPanel from './CalibrationPanel';
import DetectorInfoModal from './DetectorInfoModal';
import { detectParticles, submitHumanReview } from '../services/api';

export default function ParticleDetectionView() {
  // File & Image state
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [imageDimensions, setImageDimensions] = useState({ width: 0, height: 0 });

  // Detection parameters
  const [confidenceThreshold, setConfidenceThreshold] = useState(0.20);
  const [iouThreshold, setIouThreshold] = useState(0.40);
  const [maxDetections, setMaxDetections] = useState(515);
  const [generateAnnotatedImage, setGenerateAnnotatedImage] = useState(true);

  // Calibration state
  const [calibrationFactor, setCalibrationFactor] = useState('');
  const [activeProfileName, setActiveProfileName] = useState(null);

  // Execution state
  const [detecting, setDetecting] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  // Human Review State
  const [reviewDecisions, setReviewDecisions] = useState({});

  // Canvas display toggles & selection
  const [selectedId, setSelectedId] = useState(null);
  const [showFragments, setShowFragments] = useState(true);
  const [showFibers, setShowFibers] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [showBoxes, setShowBoxes] = useState(true);
  const [viewMode, setViewMode] = useState('canvas'); // 'canvas' | 'server_annotated'

  // Modal state
  const [isInfoModalOpen, setIsInfoModalOpen] = useState(false);

  const fileInputRef = useRef(null);

  // Measure natural dimensions of the uploaded image
  useEffect(() => {
    if (previewUrl) {
      const img = new Image();
      img.onload = () => {
        setImageDimensions({ width: img.naturalWidth, height: img.naturalHeight });
      };
      img.src = previewUrl;
    } else {
      setImageDimensions({ width: 0, height: 0 });
    }
  }, [previewUrl]);

  const handleFileSelect = (selectedFile) => {
    if (!selectedFile) return;

    // Validate image format
    const validTypes = ['image/jpeg', 'image/png', 'image/tiff', 'image/tif', 'image/webp'];
    const validExtensions = ['.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp'];
    const hasValidExt = validExtensions.some((ext) => selectedFile.name.toLowerCase().endsWith(ext));

    if (!validTypes.includes(selectedFile.type) && !hasValidExt) {
      setError('Unsupported file format. Please upload a standard microscopy image (JPEG, PNG, or TIFF).');
      return;
    }

    // Validate size (max 50 MB)
    const maxBytes = 50 * 1024 * 1024;
    if (selectedFile.size > maxBytes) {
      setError(`File is too large (${(selectedFile.size / (1024 * 1024)).toFixed(1)} MB). Maximum allowed size is 50 MB.`);
      return;
    }

    setError(null);
    setResult(null);
    setSelectedId(null);
    setFile(selectedFile);

    const url = URL.createObjectURL(selectedFile);
    setPreviewUrl(url);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileSelect(e.dataTransfer.files[0]);
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
  };

  const clearImage = () => {
    setFile(null);
    setPreviewUrl(null);
    setResult(null);
    setError(null);
    setSelectedId(null);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  const runDetection = async () => {
    if (!file) {
      setError('Please select or upload a microscopy image first.');
      return;
    }

    // Validate calibration factor if user entered something
    let cleanCalibFactor = null;
    if (calibrationFactor !== '' && calibrationFactor !== null) {
      const num = Number(calibrationFactor);
      if (isNaN(num) || num <= 0) {
        setError('Calibration factor must be a valid positive number greater than 0.');
        return;
      }
      cleanCalibFactor = num;
    }

    setDetecting(true);
    setError(null);
    setSelectedId(null);
    setReviewDecisions({});

    try {
      const data = await detectParticles(file, {
        confidenceThreshold,
        iouThreshold,
        maxDetections,
        generateAnnotatedImage,
        calibrationFactor: cleanCalibFactor,
        calibrationProfile: activeProfileName,
      });

      setResult(data);
    } catch (err) {
      const msg =
        err.response?.data?.detail ||
        err.message ||
        'Particle detection failed. Please ensure the backend is running.';
      setError(msg);
    } finally {
      setDetecting(false);
    }
  };

  const handleReviewDecision = async (detectionId, decision) => {
    if (!result?.session_id) return;
    try {
      await submitHumanReview(result.session_id, detectionId, decision, 'Analyst');
      setReviewDecisions((prev) => ({
        ...prev,
        [String(detectionId)]: { status: decision, timestamp: new Date().toISOString() }
      }));
    } catch (err) {
      console.error('Failed to submit review:', err);
    }
  };

  // Quick-test sample loader using existing static sample images
  const loadQuickTest = async () => {
    try {
      setDetecting(true);
      setError(null);
      // Fetch an existing sample image from backend
      const res = await fetch('/static/results/particle_det_b8a904c6f7984fde8bb6a63a9cb3a066.jpg');
      if (!res.ok) {
        throw new Error('Test specimen image could not be loaded directly. Please upload an image.');
      }
      const blob = await res.blob();
      const testFile = new File([blob], 'sample_microscopy_val.jpg', { type: 'image/jpeg' });
      handleFileSelect(testFile);
    } catch (err) {
      setError(`Notice: ${err.message}`);
    } finally {
      setDetecting(false);
    }
  };

  return (
    <div className="space-y-8 max-w-7xl mx-auto">
      {/* Title & Diagnostic Bar */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-slate-200">
        <div>
          <div className="inline-flex items-center gap-2 px-2.5 py-0.5 rounded-full bg-cyan-100/80 border border-cyan-200 text-cyan-900 text-xs font-semibold mb-2">
            <span className="w-2 h-2 rounded-full bg-cyan-600 animate-pulse" />
            YOLOv8 Particle-Level Optical Detection & Morphology
          </div>
          <h1 className="text-2xl sm:text-3xl font-extrabold tracking-tight text-slate-900">
            Microplastic Particle Detection & Morphological Analysis
          </h1>
          <p className="text-xs sm:text-sm text-slate-600 mt-1 max-w-3xl">
            Locate individual microplastic particles, quantify pixel cross-sectional morphologies, delineate fragments vs. fibers, and calibrate physical dimensions in micrometres.
          </p>
        </div>

        {/* Top Action Buttons */}
        <div className="flex items-center gap-2">
          <button
            onClick={() => setIsInfoModalOpen(true)}
            className="px-3.5 py-2 rounded-xl bg-white border border-slate-200 text-slate-700 hover:text-slate-900 hover:bg-slate-50 text-xs font-semibold flex items-center gap-1.5 shadow-xs transition-all"
          >
            <Cpu className="w-3.5 h-3.5 text-sky-600" />
            <span>Detector Architecture & Metrics</span>
          </button>
        </div>
      </div>

      {/* Main Analysis Workflow: 2-Column Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        {/* Left Column (5 cols): Upload, Controls, Calibration */}
        <div className="lg:col-span-5 space-y-6">
          {/* 1. Upload Box */}
          <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-sm space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-xs font-bold uppercase tracking-wider text-slate-500 flex items-center gap-1.5">
                <Upload className="w-3.5 h-3.5 text-sky-600" />
                <span>Upload Microscopy Specimen</span>
              </h2>
              {file && (
                <button
                  onClick={clearImage}
                  className="text-slate-400 hover:text-rose-600 text-xs flex items-center gap-1 transition-colors"
                  title="Remove image"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  <span>Remove</span>
                </button>
              )}
            </div>

            {/* Dropzone */}
            <div
              onDrop={handleDrop}
              onDragOver={handleDragOver}
              onClick={() => fileInputRef.current?.click()}
              className="border-2 border-dashed border-slate-300 hover:border-cyan-500 rounded-xl p-6 text-center cursor-pointer bg-slate-50/50 hover:bg-cyan-50/20 transition-all"
            >
              <input
                ref={fileInputRef}
                type="file"
                accept=".tif,.tiff,.png,.jpg,.jpeg,.webp"
                onChange={(e) => handleFileSelect(e.target.files?.[0])}
                className="hidden"
              />
              <div className="w-12 h-12 rounded-full bg-cyan-100/80 text-cyan-700 flex items-center justify-center mx-auto mb-3">
                <Microscope className="w-6 h-6" />
              </div>
              <p className="text-sm font-semibold text-slate-800">
                Click to browse or drop microscopy image
              </p>
              <p className="text-xs text-slate-500 mt-1">
                Supports TIFF, PNG, JPEG, and WebP (up to 50 MB)
              </p>
            </div>

            {/* File Info & Dimensions */}
            {file && (
              <div className="p-3 bg-slate-50 border border-slate-200 rounded-xl flex items-center justify-between text-xs">
                <div className="flex items-center gap-2 overflow-hidden">
                  <FileText className="w-4 h-4 text-cyan-600 shrink-0" />
                  <div className="truncate">
                    <span className="font-semibold text-slate-800 block truncate">{file.name}</span>
                    <span className="text-slate-400 text-[11px]">
                      {(file.size / (1024 * 1024)).toFixed(2)} MB
                      {imageDimensions.width > 0 && ` • ${imageDimensions.width}×${imageDimensions.height} px`}
                    </span>
                  </div>
                </div>
              </div>
            )}

            {/* Error Message */}
            {error && (
              <div className="p-3.5 bg-rose-50 border border-rose-200 rounded-xl flex items-start gap-2.5 text-xs text-rose-800">
                <AlertTriangle className="w-4 h-4 text-rose-600 shrink-0 mt-0.5" />
                <div>
                  <span className="font-semibold">Execution Notice: </span>
                  {error}
                </div>
              </div>
            )}
          </div>

          {/* 2. Detection Controls Card */}
          <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-sm space-y-5">
            <h2 className="text-xs font-bold uppercase tracking-wider text-slate-500 flex items-center gap-1.5 pb-2 border-b border-slate-100">
              <Sliders className="w-3.5 h-3.5 text-sky-600" />
              <span>Inference & Filtering Hyperparameters</span>
            </h2>

            {/* Confidence Threshold */}
            <div className="space-y-1.5">
              <div className="flex justify-between text-xs">
                <span className="font-semibold text-slate-700">Confidence Threshold</span>
                <span className="font-mono font-bold text-sky-700">
                  {(confidenceThreshold * 100).toFixed(0)}% ({confidenceThreshold.toFixed(2)})
                </span>
              </div>
              <input
                type="range"
                min="0.05"
                max="1.0"
                step="0.01"
                value={confidenceThreshold}
                onChange={(e) => setConfidenceThreshold(parseFloat(e.target.value))}
                className="w-full accent-sky-600 cursor-pointer"
              />
              <div className="flex justify-between text-[10px] text-slate-400">
                <span>0.05 (High Recall)</span>
                <span>Default: 0.20</span>
                <span>1.0 (High Precision)</span>
              </div>
            </div>

            {/* IoU NMS Threshold */}
            <div className="space-y-1.5">
              <div className="flex justify-between text-xs">
                <span className="font-semibold text-slate-700">NMS IoU Threshold</span>
                <span className="font-mono font-bold text-sky-700">
                  {iouThreshold.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min="0.10"
                max="1.0"
                step="0.01"
                value={iouThreshold}
                onChange={(e) => setIouThreshold(parseFloat(e.target.value))}
                className="w-full accent-sky-600 cursor-pointer"
              />
              <div className="flex justify-between text-[10px] text-slate-400">
                <span>0.10 (Aggressive NMS)</span>
                <span>Default: 0.40</span>
                <span>1.0 (No Suppression)</span>
              </div>
            </div>

            {/* Maximum Detections */}
            <div className="space-y-1.5">
              <div className="flex justify-between text-xs">
                <span className="font-semibold text-slate-700">Maximum Detections</span>
                <span className="font-mono font-bold text-sky-700">{maxDetections}</span>
              </div>
              <input
                type="number"
                min="1"
                max="1000"
                value={maxDetections}
                onChange={(e) => setMaxDetections(Math.max(1, Math.min(1000, parseInt(e.target.value) || 100)))}
                className="w-full px-3 py-1.5 bg-slate-50 border border-slate-200 rounded-xl text-xs font-mono text-slate-800 focus:outline-none focus:ring-1 focus:ring-sky-500"
              />
            </div>

            {/* Annotated Image Generation Toggle */}
            <div className="pt-2 border-t border-slate-100 flex items-center justify-between">
              <label htmlFor="gen-annot" className="text-xs font-semibold text-slate-700 cursor-pointer">
                Generate Server-Side Annotated Export
              </label>
              <input
                id="gen-annot"
                type="checkbox"
                checked={generateAnnotatedImage}
                onChange={(e) => setGenerateAnnotatedImage(e.target.checked)}
                className="w-4 h-4 text-cyan-600 rounded border-slate-300 focus:ring-cyan-500 cursor-pointer"
              />
            </div>
          </div>

          {/* 3. Microscope Calibration Panel */}
          <CalibrationPanel
            calibrationFactor={calibrationFactor}
            setCalibrationFactor={setCalibrationFactor}
            calibrationAvailable={result?.calibration?.calibration_available || false}
            disabled={detecting}
            activeProfileName={activeProfileName}
            onProfileSelect={(name) => setActiveProfileName(name)}
          />

          {/* 4. Run Detection Button */}
          <div className="space-y-2">
            <button
              onClick={runDetection}
              disabled={detecting || !file}
              className="w-full py-3.5 px-6 rounded-xl bg-gradient-to-r from-sky-600 to-cyan-600 hover:from-sky-700 hover:to-cyan-700 text-white font-bold text-sm shadow-md hover:shadow-lg transition-all flex items-center justify-center gap-2 disabled:opacity-50 disabled:cursor-not-allowed cursor-pointer"
            >
              {detecting ? (
                <>
                  <RefreshCw className="w-4 h-4 animate-spin" />
                  <span>Executing YOLOv8 Inference (1024×1024)...</span>
                </>
              ) : (
                <>
                  <Microscope className="w-4 h-4" />
                  <span>Run Particle Detection & Morphology</span>
                </>
              )}
            </button>
            <p className="text-[11px] text-center text-slate-400">
              Inference runs on fine-tuned YOLOv8s champion detector with CPU/GPU support.
            </p>
          </div>
        </div>

        {/* Right Column (7 cols): Canvas, Summary Stats, Table */}
        <div className="lg:col-span-7 space-y-6">
          {/* Results Summary & Visualization Header */}
          <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-sm space-y-6">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 pb-4 border-b border-slate-100">
              <div>
                <h2 className="text-xs font-bold uppercase tracking-wider text-slate-500 flex items-center gap-1.5">
                  <CheckCircle2 className="w-3.5 h-3.5 text-teal-600" />
                  <span>Microscopy Detection Canvas</span>
                </h2>
                <span className="text-xs font-semibold text-slate-900 block mt-0.5">
                  AI-Predicted Particle Detections
                </span>
              </div>

              {/* View Switcher (Interactive Canvas vs Server Export) */}
              {result && (
                <div className="inline-flex rounded-lg border border-slate-200 p-0.5 bg-slate-50 text-xs">
                  <button
                    onClick={() => setViewMode('canvas')}
                    className={`px-3 py-1 rounded-md font-semibold transition-colors ${
                      viewMode === 'canvas'
                        ? 'bg-white shadow-xs text-sky-700'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    Interactive Canvas
                  </button>
                  {result.annotated_image_url && (
                    <button
                      onClick={() => setViewMode('server_annotated')}
                      className={`px-3 py-1 rounded-md font-semibold transition-colors ${
                        viewMode === 'server_annotated'
                          ? 'bg-white shadow-xs text-sky-700'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      Server Annotated Image
                    </button>
                  )}
                </div>
              )}
            </div>

            {/* Results Statistics Dashboard Banner */}
            {result ? (() => {
              // Authoritative AI Prediction Counts calculated directly from raw AI detections
              // ensuring case-insensitivity, exact alignment with detections table,
              // and absolute independence from UI display filters or human edits
              const rawDetections = Array.isArray(result.detections) ? result.detections : [];
              const aiCandidateCount = result.total_particles_detected ?? rawDetections.length;
              
              const aiFragmentCount = result.class_counts?.Fragment ??
                result.class_counts?.fragment ??
                rawDetections.filter(d => (d.class_name || '').toLowerCase() === 'fragment').length;
                
              const aiFiberCount = result.class_counts?.Fiber ??
                result.class_counts?.fiber ??
                rawDetections.filter(d => (d.class_name || '').toLowerCase() === 'fiber').length;

              const fragPct = aiCandidateCount > 0
                ? (result.class_percentages?.Fragment ?? result.class_percentages?.fragment ?? ((aiFragmentCount / aiCandidateCount) * 100)).toFixed(1)
                : '0.0';

              const fibPct = aiCandidateCount > 0
                ? (result.class_percentages?.Fiber ?? result.class_percentages?.fiber ?? ((aiFiberCount / aiCandidateCount) * 100)).toFixed(1)
                : '0.0';

              const verifiedAcceptedCount = Object.values(reviewDecisions).filter(v => v.status === 'accepted').length;

              return (
                <div className="space-y-4">
                  {/* 5 Metric Badges */}
                  <div className="grid grid-cols-2 sm:grid-cols-5 gap-2.5">
                    <div className="p-3 bg-slate-50 border border-slate-200 rounded-xl text-center">
                      <span className="text-[10px] text-slate-500 uppercase font-semibold block">AI Candidates</span>
                      <span className="text-lg font-extrabold text-slate-900 font-mono">
                        {aiCandidateCount}
                      </span>
                      <span className="text-[10px] text-slate-400 block mt-0.5">Unverified</span>
                    </div>

                    <div className="p-3 bg-emerald-50/70 border border-emerald-200 rounded-xl text-center">
                      <span className="text-[10px] text-emerald-800 uppercase font-semibold block">Human Verified</span>
                      <span className="text-lg font-extrabold text-emerald-950 font-mono">
                        {verifiedAcceptedCount}
                      </span>
                      <span className="text-[10px] text-emerald-700 block mt-0.5 font-semibold">Accepted</span>
                    </div>

                    <div className="p-3 bg-cyan-50/70 border border-cyan-200 rounded-xl text-center">
                      <span className="text-[10px] text-cyan-800 uppercase font-semibold block">Fragments</span>
                      <span className="text-lg font-extrabold text-cyan-950 font-mono">
                        {aiFragmentCount}
                      </span>
                      <span className="text-[10px] text-cyan-700 block mt-0.5 font-semibold">
                        {fragPct}%
                      </span>
                    </div>

                    <div className="p-3 bg-fuchsia-50/70 border border-fuchsia-200 rounded-xl text-center">
                      <span className="text-[10px] text-fuchsia-800 uppercase font-semibold block">Fibers</span>
                      <span className="text-lg font-extrabold text-fuchsia-950 font-mono">
                        {aiFiberCount}
                      </span>
                      <span className="text-[10px] text-fuchsia-700 block mt-0.5 font-semibold">
                        {fibPct}%
                      </span>
                    </div>

                    <div className="p-3 bg-slate-50 border border-slate-200 rounded-xl text-center">
                      <span className="text-[10px] text-slate-500 uppercase font-semibold block">Inference</span>
                      <span className="text-lg font-extrabold text-slate-900 font-mono">
                        {typeof result.inference_time_ms === 'number' ? result.inference_time_ms.toFixed(0) : '—'} ms
                      </span>
                      <span className="text-[10px] text-slate-400 block mt-0.5">YOLOv8 CPU</span>
                    </div>
                  </div>

                {/* Canvas Toggles Toolbar */}
                {viewMode === 'canvas' && (
                  <div className="flex flex-wrap items-center justify-between gap-2 p-2 bg-slate-50 border border-slate-200 rounded-xl text-xs">
                    <span className="text-slate-500 font-semibold text-[11px] uppercase tracking-wider pl-1">
                      Display Filters:
                    </span>
                    <div className="flex flex-wrap items-center gap-3">
                      <label className="flex items-center gap-1.5 cursor-pointer text-slate-700 font-medium">
                        <input
                          type="checkbox"
                          checked={showFragments}
                          onChange={(e) => setShowFragments(e.target.checked)}
                          className="w-3.5 h-3.5 text-cyan-600 rounded border-slate-300 focus:ring-cyan-500"
                        />
                        <span>Fragments</span>
                      </label>
                      <label className="flex items-center gap-1.5 cursor-pointer text-slate-700 font-medium">
                        <input
                          type="checkbox"
                          checked={showFibers}
                          onChange={(e) => setShowFibers(e.target.checked)}
                          className="w-3.5 h-3.5 text-fuchsia-600 rounded border-slate-300 focus:ring-fuchsia-500"
                        />
                        <span>Fibers</span>
                      </label>
                      <label className="flex items-center gap-1.5 cursor-pointer text-slate-700 font-medium">
                        <input
                          type="checkbox"
                          checked={showBoxes}
                          onChange={(e) => setShowBoxes(e.target.checked)}
                          className="w-3.5 h-3.5 text-sky-600 rounded border-slate-300 focus:ring-sky-500"
                        />
                        <span>Boxes</span>
                      </label>
                      <label className="flex items-center gap-1.5 cursor-pointer text-slate-700 font-medium">
                        <input
                          type="checkbox"
                          checked={showLabels}
                          onChange={(e) => setShowLabels(e.target.checked)}
                          className="w-3.5 h-3.5 text-sky-600 rounded border-slate-300 focus:ring-sky-500"
                        />
                        <span>Confidence Labels</span>
                      </label>
                    </div>
                  </div>
                )}

                {/* Main Visual Display (Canvas or Server Annotated Image) */}
                {viewMode === 'canvas' ? (
                  <DetectionCanvas
                    imageUrl={previewUrl}
                    imageWidth={result.image_width}
                    imageHeight={result.image_height}
                    detections={result.detections}
                    selectedId={selectedId}
                    onSelectDetection={(id) => setSelectedId(id)}
                    showFragments={showFragments}
                    showFibers={showFibers}
                    showLabels={showLabels}
                    showBoxes={showBoxes}
                    calibrationAvailable={result.calibration?.calibration_available}
                    unit={result.calibration?.measurement_unit || 'px'}
                  />
                ) : (
                  <div className="space-y-3">
                    <div className="relative rounded-2xl overflow-hidden border border-slate-200 bg-slate-900 flex items-center justify-center max-h-[580px]">
                      <img
                        src={result.annotated_image_url}
                        alt="Server-Generated Annotated Overlay"
                        className="w-full h-full object-contain max-h-[580px]"
                      />
                    </div>
                    {/* Export / Download Buttons */}
                    <div className="flex items-center justify-between p-3 bg-slate-50 border border-slate-200 rounded-xl">
                      <span className="text-xs text-slate-600">
                        High-resolution server-rendered bounding overlay
                      </span>
                      <a
                        href={result.annotated_image_url}
                        download="microscan_annotated_detection.jpg"
                        target="_blank"
                        rel="noreferrer"
                        className="px-4 py-2 bg-sky-600 hover:bg-sky-700 text-white rounded-lg text-xs font-semibold flex items-center gap-1.5 shadow-xs transition-colors"
                      >
                        <Download className="w-3.5 h-3.5" />
                        <span>Download Annotated Image</span>
                      </a>
                    </div>
                  </div>
                )}

                {/* Empirical Recall & Scientific Limitations Notice */}
                <div className="p-3.5 bg-amber-50/80 border border-amber-200 rounded-xl text-[11px] text-amber-900 space-y-1">
                  <div className="flex items-center gap-1.5 font-bold text-amber-950">
                    <Info className="w-4 h-4 text-amber-700 shrink-0" />
                    <span>Scientific Limitations & Empirical Recall Disclosure</span>
                  </div>
                  <p className="leading-relaxed">
                    The fine-tuned YOLOv8s champion detector achieves <strong>41.41% recall</strong> on the EDAM-13 validation split (missing approximately <strong>58.6%</strong> of ground-truth annotations, with higher miss rates for small particles &lt;1,024 px²; external validation pending).
                  </p>
                  <p className="leading-relaxed text-amber-800">
                    AI-predicted counts are preliminary candidates requiring expert human verification. Bounding-box area represents a 2D rectangular envelope and overestimates irregular particle geometry. Optical sizing does <em>not</em> determine volumetric water concentration (particles/L) or polymer chemical composition (FTIR/Raman required).
                  </p>
                </div>
              </div>
            );
          })() : previewUrl ? (
              /* Preview state before running detection */
              <div className="space-y-4">
                <div className="relative w-full h-[460px] bg-slate-900 rounded-2xl overflow-hidden border border-slate-700 flex items-center justify-center">
                  <img
                    src={previewUrl}
                    alt="Loaded microscopy specimen"
                    className="max-h-full max-w-full object-contain"
                  />
                </div>
                <div className="p-4 bg-sky-50/60 border border-sky-100 rounded-xl text-center text-xs text-slate-600">
                  Image ready for detection. Configure hyperparameters on the left and click <strong>"Run Particle Detection & Morphology"</strong>.
                </div>
              </div>
            ) : (
              /* Empty state */
              <div className="py-24 text-center text-slate-400">
                <Microscope className="w-12 h-12 mx-auto mb-3 opacity-30 text-cyan-600" />
                <p className="text-sm font-medium text-slate-600">No Specimen Uploaded</p>
                <p className="text-xs text-slate-400 mt-1 max-w-xs mx-auto">
                  Upload a microscopy image from the left panel to execute particle-level object detection with bounding boxes and morphology measurements.
                </p>
              </div>
            )}
          </div>

          {/* Morphological Particle Details Table (When results exist) */}
          {result && result.detections && (
            <ParticleDetailsTable
              detections={result.detections}
              selectedId={selectedId}
              onSelectDetection={(id) => setSelectedId(id)}
              calibrationAvailable={result.calibration?.calibration_available}
              unit={result.calibration?.measurement_unit || 'px'}
              reviewDecisions={reviewDecisions}
              onReviewDecision={handleReviewDecision}
            />
          )}
        </div>
      </div>

      {/* Model Architecture & Benchmarks Modal */}
      <DetectorInfoModal
        isOpen={isInfoModalOpen}
        onClose={() => setIsInfoModalOpen(false)}
      />
    </div>
  );
}
