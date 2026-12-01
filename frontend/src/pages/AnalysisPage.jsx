import React, { useState, useEffect, useRef } from 'react';
import {
  Upload,
  Microscope,
  FileText,
  CheckCircle2,
  AlertTriangle,
  Clock,
  Cpu,
  RefreshCw,
  Sparkles,
  Image as ImageIcon,
  Info,
  Eye,
  Layers,
  SplitSquareVertical,
  Crosshair,
  Sliders,
} from 'lucide-react';
import axios from 'axios';
import ParticleDetectionView from '../components/ParticleDetectionView';

export default function AnalysisPage({ initialMode = 'particles' }) {
  const [activeMode, setActiveMode] = useState(initialMode); // 'particles' or 'classification'

  // Whole-slide classifier state (Preserved 100%)
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [samples, setSamples] = useState([]);
  const [loadingSamples, setLoadingSamples] = useState(false);
  const [viewMode, setViewMode] = useState('side_by_side'); // 'side_by_side', 'heatmap', 'original'
  const fileInputRef = useRef(null);

  useEffect(() => {
    setActiveMode(initialMode);
  }, [initialMode]);

  useEffect(() => {
    setLoadingSamples(true);
    axios.get('/api/samples')
      .then(res => {
        setSamples(res.data);
      })
      .catch(() => {
        setSamples([]);
      })
      .finally(() => setLoadingSamples(false));
  }, []);

  const handleFileSelect = (selectedFile) => {
    if (!selectedFile) return;
    setError(null);
    setResult(null);
    setFile(selectedFile);

    if (selectedFile.type.startsWith('image/')) {
      const url = URL.createObjectURL(selectedFile);
      setPreviewUrl(url);
    } else {
      setPreviewUrl(null);
    }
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

  const runAnalysis = async () => {
    if (!file) {
      setError('Please select or upload a microscopy image first.');
      return;
    }

    setAnalyzing(true);
    setError(null);
    setResult(null);

    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await axios.post('/api/analyze', formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      });
      setResult(res.data);
    } catch (err) {
      const msg = err.response?.data?.detail || err.message || 'Analysis failed. Please check backend connection.';
      setError(msg);
    } finally {
      setAnalyzing(false);
    }
  };

  const loadSample = async (sample) => {
    try {
      setError(null);
      setResult(null);
      setAnalyzing(true);
      const res = await axios.get(sample.path, { responseType: 'blob' });
      const sampleBlob = new Blob([res.data]);
      const sampleFile = new File([sampleBlob], sample.name, { type: 'image/tiff' });
      setFile(sampleFile);
      setPreviewUrl(sample.path);

      const formData = new FormData();
      formData.append('file', sampleFile);
      const analyzeRes = await axios.post('/api/analyze', formData);
      setResult(analyzeRes.data);
    } catch (err) {
      setError(`Failed to load sample: ${err.message}`);
    } finally {
      setAnalyzing(false);
    }
  };

  const isPositive = result?.prediction === 'Microplastic Present';

  return (
    <div className="space-y-6 py-4 max-w-7xl mx-auto">
      {/* Top Mode Selector Tabs */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 p-2 bg-white border border-slate-200 rounded-2xl shadow-xs">
        <div className="inline-flex rounded-xl p-1 bg-slate-100/90 text-xs font-bold">
          <button
            onClick={() => setActiveMode('particles')}
            className={`flex items-center gap-2 px-4 py-2.5 rounded-lg transition-all ${
              activeMode === 'particles'
                ? 'bg-white text-slate-900 shadow-sm border border-slate-200/80 font-extrabold'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <Crosshair className="w-4 h-4 text-cyan-600" />
            <span>Particle Detection & Morphology (YOLOv8)</span>
            <span className="px-1.5 py-0.5 rounded bg-cyan-100 text-cyan-900 font-bold text-[10px]">
              Phase 4
            </span>
          </button>

          <button
            onClick={() => setActiveMode('classification')}
            className={`flex items-center gap-2 px-4 py-2.5 rounded-lg transition-all ${
              activeMode === 'classification'
                ? 'bg-white text-slate-900 shadow-sm border border-slate-200/80 font-extrabold'
                : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            <Layers className="w-4 h-4 text-sky-600" />
            <span>Whole-Slide Classification (EfficientNet + Grad-CAM)</span>
          </button>
        </div>

        <div className="text-right px-3 hidden sm:block">
          <span className="text-[11px] text-slate-400 font-medium">Dual Deep Learning Pipeline</span>
          <span className="text-xs font-bold text-slate-700 block">
            {activeMode === 'particles' ? 'Object Detection Engine' : 'Convolutional Classifier'}
          </span>
        </div>
      </div>

      {/* Mode 1: Particle Detection View */}
      {activeMode === 'particles' && (
        <ParticleDetectionView />
      )}

      {/* Mode 2: Preserved Whole-Slide Classification View */}
      {activeMode === 'classification' && (
        <div className="space-y-10 py-2 max-w-6xl mx-auto">
          {/* Header */}
          <div>
            <h1 className="text-3xl font-extrabold tracking-tight text-slate-900">
              Microscopy Sample Analysis & Explainability
            </h1>
            <p className="text-sm text-slate-600 mt-1">
              Upload optical stereomicroscopy imagery for deep learning detection with real-time Grad-CAM saliency heatmaps.
            </p>
          </div>

          {/* Main Grid */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
            {/* Left Column: Upload Box & Samples */}
            <div className="lg:col-span-5 space-y-6">
              <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-sm">
                <h2 className="text-sm font-bold uppercase tracking-wider text-slate-500 mb-4 flex items-center gap-2">
                  <Upload className="w-4 h-4 text-sky-600" />
                  <span>Upload Water Specimen</span>
                </h2>

                {/* Drag & Drop Area */}
                <div
                  onDrop={handleDrop}
                  onDragOver={handleDragOver}
                  onClick={() => fileInputRef.current?.click()}
                  className="border-2 border-dashed border-slate-300 hover:border-sky-500 rounded-xl p-8 text-center cursor-pointer bg-slate-50/50 hover:bg-sky-50/30 transition-all"
                >
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept=".tif,.tiff,.png,.jpg,.jpeg"
                    onChange={(e) => handleFileSelect(e.target.files?.[0])}
                    className="hidden"
                  />
                  <div className="w-12 h-12 rounded-full bg-sky-100 text-sky-600 flex items-center justify-center mx-auto mb-3">
                    <Microscope className="w-6 h-6" />
                  </div>
                  <p className="text-sm font-semibold text-slate-800">
                    Click to browse or drag and drop image
                  </p>
                  <p className="text-xs text-slate-500 mt-1">
                    Supports TIFF, PNG, and JPEG (up to 50MB)
                  </p>
                </div>

                {/* Selected File Details */}
                {file && (
                  <div className="mt-4 p-3 bg-slate-50 border border-slate-200 rounded-xl flex items-center justify-between text-xs">
                    <div className="flex items-center gap-2 overflow-hidden">
                      <FileText className="w-4 h-4 text-sky-600 shrink-0" />
                      <span className="font-semibold text-slate-800 truncate">{file.name}</span>
                      <span className="text-slate-400">({(file.size / (1024 * 1024)).toFixed(2)} MB)</span>
                    </div>
                    <button
                      onClick={runAnalysis}
                      disabled={analyzing}
                      className="px-4 py-2 bg-sky-600 hover:bg-sky-700 text-white font-semibold rounded-lg shrink-0 flex items-center gap-1.5 shadow-sm transition-all disabled:opacity-50"
                    >
                      {analyzing ? (
                        <>
                          <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                          <span>Analyzing...</span>
                        </>
                      ) : (
                        <>
                          <Microscope className="w-3.5 h-3.5" />
                          <span>Run AI Detection</span>
                        </>
                      )}
                    </button>
                  </div>
                )}

                {/* Error Banner */}
                {error && (
                  <div className="mt-4 p-3 bg-rose-50 border border-rose-200 rounded-xl flex items-start gap-2.5 text-xs text-rose-800">
                    <AlertTriangle className="w-4 h-4 text-rose-600 shrink-0 mt-0.5" />
                    <div>
                      <span className="font-semibold">Analysis Error: </span>
                      {error}
                    </div>
                  </div>
                )}
              </div>

              {/* Quick-Test ImaMPs Sample Dataset */}
              <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-sm">
                <div className="flex items-center justify-between mb-3">
                  <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2">
                    <Sparkles className="w-4 h-4 text-sky-600" />
                    <span>Instant Test Samples (ImaMPs Dataset)</span>
                  </h3>
                  <span className="text-[11px] text-slate-500 font-medium">Zenodo Records</span>
                </div>
                <p className="text-xs text-slate-600 mb-4">
                  Select any preloaded optical stereomicroscopy specimen to execute the deep learning pipeline with Grad-CAM:
                </p>

                <div className="space-y-2">
                  {samples.map((s, idx) => {
                    const isMP = s.ground_truth.includes('Present');
                    return (
                      <button
                        key={idx}
                        onClick={() => loadSample(s)}
                        disabled={analyzing}
                        className="w-full flex items-center justify-between p-2.5 rounded-xl border border-slate-200 hover:border-sky-300 bg-slate-50 hover:bg-sky-50/50 text-left transition-colors"
                      >
                        <div className="flex items-center gap-2.5">
                          <ImageIcon className="w-4 h-4 text-slate-400" />
                          <div>
                            <span className="text-xs font-semibold text-slate-800">{s.name}</span>
                            <span className="text-[10px] text-slate-500 block">Ground Truth: {s.ground_truth}</span>
                          </div>
                        </div>
                        <span className={`text-[10px] px-2 py-0.5 rounded-full font-semibold border ${
                          isMP ? 'bg-amber-50 text-amber-800 border-amber-200' : 'bg-emerald-50 text-emerald-800 border-emerald-200'
                        }`}>
                          {isMP ? 'Microplastic' : 'Clean / Non-MP'}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>

            {/* Right Column: Visual Result Card & Grad-CAM */}
            <div className="lg:col-span-7 space-y-6">
              <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-sm min-h-[500px] flex flex-col justify-between">
                <div>
                  <div className="flex items-center justify-between pb-4 border-b border-slate-100">
                    <h2 className="text-sm font-bold uppercase tracking-wider text-slate-500 flex items-center gap-2">
                      <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                      <span>Detection & Explainable AI (Grad-CAM)</span>
                    </h2>
                    {result && (
                      <div className="flex items-center gap-2">
                        <span className="text-[11px] font-mono px-2 py-0.5 bg-slate-100 text-slate-600 rounded">
                          ID #{result.id}
                        </span>
                      </div>
                    )}
                  </div>

                  {/* Result State */}
                  {result ? (
                    <div className="mt-6 space-y-6">
                      {/* Outcome Banner */}
                      <div className={`p-5 rounded-2xl border flex items-center gap-4 ${
                        isPositive 
                          ? 'bg-rose-50/80 border-rose-200 text-rose-900' 
                          : 'bg-emerald-50/80 border-emerald-200 text-emerald-900'
                      }`}>
                        <div className={`w-12 h-12 rounded-xl flex items-center justify-center shrink-0 ${
                          isPositive ? 'bg-rose-100 text-rose-600' : 'bg-emerald-100 text-emerald-600'
                        }`}>
                          {isPositive ? <AlertTriangle className="w-6 h-6" /> : <CheckCircle2 className="w-6 h-6" />}
                        </div>
                        <div>
                          <div className="text-xs uppercase tracking-wider font-bold opacity-75">Classification Result</div>
                          <div className="text-xl font-extrabold">{result.prediction}</div>
                          <div className="text-xs mt-0.5 opacity-90">
                            Confidence:{' '}
                            <span className="font-bold">{(result.confidence * 100).toFixed(1)}%</span>
                          </div>
                        </div>
                      </div>

                      {/* Probability Meter */}
                      <div className="space-y-2">
                        <div className="flex justify-between text-xs font-semibold text-slate-700">
                          <span>Neural Activation Distribution</span>
                          <span>Microplastic vs Clean</span>
                        </div>
                        <div className="w-full h-3 bg-slate-100 rounded-full overflow-hidden flex border border-slate-200">
                          <div
                            style={{ width: `${(result.raw_probabilities.no_microplastic * 100).toFixed(1)}%` }}
                            className="bg-emerald-500 h-full transition-all duration-500"
                          />
                          <div
                            style={{ width: `${(result.raw_probabilities.microplastic_present * 100).toFixed(1)}%` }}
                            className="bg-rose-500 h-full transition-all duration-500"
                          />
                        </div>
                        <div className="flex justify-between text-[11px] text-slate-500 font-medium">
                          <span className="text-emerald-700">Clean: {(result.raw_probabilities.no_microplastic * 100).toFixed(1)}%</span>
                          <span className="text-rose-700">Microplastic: {(result.raw_probabilities.microplastic_present * 100).toFixed(1)}%</span>
                        </div>
                      </div>

                      {/* Technical Diagnostic Metrics */}
                      <div className="grid grid-cols-3 gap-3">
                        <div className="p-3 bg-slate-50 border border-slate-200 rounded-xl text-center">
                          <Clock className="w-4 h-4 text-slate-400 mx-auto mb-1" />
                          <div className="text-[10px] text-slate-500 uppercase font-semibold">Latency</div>
                          <div className="text-xs font-bold text-slate-900 font-mono">
                            {(result.processing_time * 1000).toFixed(1)} ms
                          </div>
                        </div>

                        <div className="p-3 bg-slate-50 border border-slate-200 rounded-xl text-center">
                          <Cpu className="w-4 h-4 text-slate-400 mx-auto mb-1" />
                          <div className="text-[10px] text-slate-500 uppercase font-semibold">Model</div>
                          <div className="text-xs font-bold text-slate-900 truncate">
                            {result.model_name}
                          </div>
                        </div>

                        <div className="p-3 bg-slate-50 border border-slate-200 rounded-xl text-center">
                          <ImageIcon className="w-4 h-4 text-slate-400 mx-auto mb-1" />
                          <div className="text-[10px] text-slate-500 uppercase font-semibold">Resolution</div>
                          <div className="text-xs font-bold text-slate-900 font-mono">
                            {result.dimensions ? `${result.dimensions[0]}×${result.dimensions[1]}` : '224×224'}
                          </div>
                        </div>
                      </div>

                      {/* Side-by-Side Visual Inspection & Grad-CAM */}
                      <div className="space-y-3 pt-2">
                        <div className="flex items-center justify-between">
                          <span className="text-xs font-bold uppercase tracking-wider text-slate-700 flex items-center gap-1.5">
                            <Layers className="w-4 h-4 text-sky-600" />
                            <span>Visual Explainability (Side-by-Side)</span>
                          </span>

                          {/* View Mode Switcher */}
                          <div className="inline-flex rounded-lg border border-slate-200 p-0.5 bg-slate-50 text-xs">
                            <button
                              onClick={() => setViewMode('side_by_side')}
                              className={`px-2.5 py-1 rounded-md font-medium transition-colors ${
                                viewMode === 'side_by_side' ? 'bg-white shadow-xs text-sky-700 font-semibold' : 'text-slate-600 hover:text-slate-900'
                              }`}
                            >
                              Side-by-Side
                            </button>
                            <button
                              onClick={() => setViewMode('heatmap')}
                              className={`px-2.5 py-1 rounded-md font-medium transition-colors ${
                                viewMode === 'heatmap' ? 'bg-white shadow-xs text-sky-700 font-semibold' : 'text-slate-600 hover:text-slate-900'
                              }`}
                            >
                              Grad-CAM
                            </button>
                            <button
                              onClick={() => setViewMode('original')}
                              className={`px-2.5 py-1 rounded-md font-medium transition-colors ${
                                viewMode === 'original' ? 'bg-white shadow-xs text-sky-700 font-semibold' : 'text-slate-600 hover:text-slate-900'
                              }`}
                            >
                              Original
                            </button>
                          </div>
                        </div>

                        {/* Image Displays */}
                        {viewMode === 'side_by_side' && (
                          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                            <div className="space-y-1">
                              <span className="text-[11px] font-semibold text-slate-500">Original Microscope Specimen:</span>
                              <div className="rounded-xl overflow-hidden border border-slate-200 bg-slate-50 aspect-video flex items-center justify-center">
                                <img
                                  src={result.image_url}
                                  alt="Original Specimen"
                                  className="w-full h-full object-contain"
                                />
                              </div>
                            </div>

                            <div className="space-y-1">
                              <span className="text-[11px] font-semibold text-slate-500">Grad-CAM Activation Overlay:</span>
                              <div className="rounded-xl overflow-hidden border border-slate-200 bg-slate-50 aspect-video flex items-center justify-center">
                                {result.heatmap_url ? (
                                  <img
                                    src={result.heatmap_url}
                                    alt="Grad-CAM Activation Overlay"
                                    className="w-full h-full object-contain"
                                  />
                                ) : (
                                  <p className="text-xs text-slate-400">Heatmap unavailable</p>
                                )}
                              </div>
                            </div>
                          </div>
                        )}

                        {viewMode === 'heatmap' && (
                          <div className="rounded-xl overflow-hidden border border-slate-200 bg-slate-50 max-h-80 flex items-center justify-center">
                            <img
                              src={result.heatmap_url || result.image_url}
                              alt="Grad-CAM Saliency Overlay"
                              className="w-full h-full object-contain max-h-80"
                            />
                          </div>
                        )}

                        {viewMode === 'original' && (
                          <div className="rounded-xl overflow-hidden border border-slate-200 bg-slate-50 max-h-80 flex items-center justify-center">
                            <img
                              src={result.image_url}
                              alt="Original Specimen"
                              className="w-full h-full object-contain max-h-80"
                            />
                          </div>
                        )}

                        {/* Scientific Explainability Guide */}
                        <div className="p-3 bg-sky-50/60 border border-sky-100 rounded-xl text-[11px] text-slate-600 leading-relaxed">
                          <strong className="text-sky-900 font-semibold block mb-0.5">How to Interpret the Grad-CAM Saliency:</strong>
                          The warm-colored regions (red, orange, yellow) indicate spatial receptive fields in the final convolutional stage that exerted the strongest positive gradient contribution toward predicting <span className="font-semibold text-slate-800">{result.prediction}</span>. Cool regions (blue, purple) contributed minimally to this classification decision.
                        </div>
                      </div>
                    </div>
                  ) : (
                    <div className="py-24 text-center text-slate-400">
                      <Microscope className="w-12 h-12 mx-auto mb-3 opacity-30 text-sky-600" />
                      <p className="text-sm font-medium text-slate-600">No Specimen Analyzed Yet</p>
                      <p className="text-xs text-slate-400 mt-1 max-w-xs mx-auto">
                        Select a sample from the left or upload your own microscopy image to view the neural classification and Grad-CAM saliency overlay.
                      </p>
                    </div>
                  )}
                </div>

                {/* Scientific Transparency Footnote */}
                <div className="mt-6 pt-4 border-t border-slate-100 flex items-start gap-2 text-[11px] text-slate-500">
                  <Info className="w-4 h-4 text-sky-600 shrink-0 mt-0.5" />
                  <span>
                    <strong>Academic Scoping Notice:</strong> Grad-CAM highlights gradient-weighted convolutional activations influencing image-level classification. It is an explainability diagnostic tool and must <em>not</em> be described as a calibrated pixel-level segmentation mask or particle counter.
                  </span>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
