import React, { useState, useEffect } from 'react';
import { Cpu, Info, CheckCircle, ShieldAlert, X, Activity } from 'lucide-react';
import { getDetectorInfo } from '../services/api';

export default function DetectorInfoModal({ isOpen, onClose }) {
  const [info, setInfo] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    if (isOpen) {
      setLoading(true);
      setError(null);
      getDetectorInfo()
        .then((data) => setInfo(data))
        .catch((err) => setError(err.message || 'Failed to load detector info'))
        .finally(() => setLoading(false));
    }
  }, [isOpen]);

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-900/60 backdrop-blur-sm animate-fadeIn">
      <div className="bg-white rounded-2xl max-w-2xl w-full border border-slate-200 shadow-2xl overflow-hidden flex flex-col max-h-[90vh]">
        {/* Modal Header */}
        <div className="px-6 py-4 border-b border-slate-200 flex items-center justify-between bg-slate-50/80">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-sky-100 text-sky-600 flex items-center justify-center">
              <Cpu className="w-4 h-4" />
            </div>
            <div>
              <h2 className="text-base font-bold text-slate-900">
                Particle Detector Architecture & Benchmarks
              </h2>
              <p className="text-xs text-slate-500">
                Ultralytics YOLOv8 Fine-Tuned Microscopy Object Detector
              </p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-1.5 text-slate-400 hover:text-slate-700 hover:bg-slate-100 rounded-lg transition-colors"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Modal Body */}
        <div className="p-6 overflow-y-auto space-y-6 text-xs text-slate-600">
          {loading && (
            <div className="py-12 text-center text-slate-500">
              <Activity className="w-6 h-6 animate-spin mx-auto mb-2 text-sky-600" />
              <span>Fetching model architecture and metrics...</span>
            </div>
          )}

          {error && (
            <div className="p-4 bg-rose-50 border border-rose-200 rounded-xl text-rose-800">
              <span className="font-bold">Error: </span>
              {error}
            </div>
          )}

          {info && (
            <>
              {/* Architecture & Hardware Grid */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <div className="p-3 bg-slate-50 border border-slate-200 rounded-xl">
                  <span className="text-[10px] text-slate-400 uppercase font-semibold block">Model</span>
                  <span className="font-bold text-slate-900">{info.architecture}</span>
                </div>
                <div className="p-3 bg-slate-50 border border-slate-200 rounded-xl">
                  <span className="text-[10px] text-slate-400 uppercase font-semibold block">Input Size</span>
                  <span className="font-mono font-bold text-slate-900">
                    {info.input_image_size?.[0]}×{info.input_image_size?.[1]} px
                  </span>
                </div>
                <div className="p-3 bg-slate-50 border border-slate-200 rounded-xl">
                  <span className="text-[10px] text-slate-400 uppercase font-semibold block">Inference Device</span>
                  <span className="font-mono font-bold text-slate-900 uppercase">{info.device}</span>
                </div>
                <div className="p-3 bg-slate-50 border border-slate-200 rounded-xl">
                  <span className="text-[10px] text-slate-400 uppercase font-semibold block">Status</span>
                  <span className="font-bold text-amber-700 capitalize">{info.status}</span>
                </div>
              </div>

              {/* Empirical Held-Out Test Metrics */}
              <div>
                <div className="flex items-center justify-between mb-2">
                  <span className="font-bold text-slate-900 uppercase tracking-wider text-[11px]">
                    Empirical Validation Evaluation (EDAM-13 Split)
                  </span>
                  <span className="text-[10px] text-slate-500 font-mono">
                    {info.evaluation_metrics?.evaluation_split || '202 validation images | 4,047 particles'}
                  </span>
                </div>
                {(() => {
                  const m = info.evaluation_metrics?.baseline_comparison?.phase2_5_improved || info.evaluation_metrics || {};
                  const precision = m.precision != null ? (m.precision * 100).toFixed(2) + '%' : '58.55%';
                  const recall = m.recall != null ? (m.recall * 100).toFixed(2) + '%' : '41.41%';
                  const f1 = m.f1_score != null ? Number(m.f1_score).toFixed(4) : '0.4851';
                  const map50 = (m.map50 ?? m.mAP50) != null ? ((m.map50 ?? m.mAP50) * 100).toFixed(2) + '%' : '33.11%';
                  const map50_95 = (m.map50_95 ?? m.mAP50_95) != null ? ((m.map50_95 ?? m.mAP50_95) * 100).toFixed(2) + '%' : '15.23%';

                  return (
                    <div className="grid grid-cols-2 sm:grid-cols-5 gap-2.5">
                      <div className="p-3 bg-sky-50/70 border border-sky-200 rounded-xl text-center">
                        <span className="text-[10px] text-sky-800 uppercase font-semibold block">Precision</span>
                        <span className="text-base font-extrabold text-sky-950 font-mono">
                          {precision}
                        </span>
                      </div>
                      <div className="p-3 bg-sky-50/70 border border-sky-200 rounded-xl text-center">
                        <span className="text-[10px] text-sky-800 uppercase font-semibold block">Recall</span>
                        <span className="text-base font-extrabold text-sky-950 font-mono">
                          {recall}
                        </span>
                      </div>
                      <div className="p-3 bg-sky-50/70 border border-sky-200 rounded-xl text-center">
                        <span className="text-[10px] text-sky-800 uppercase font-semibold block">F1 Score</span>
                        <span className="text-base font-extrabold text-sky-950 font-mono">
                          {f1}
                        </span>
                      </div>
                      <div className="p-3 bg-teal-50/70 border border-teal-200 rounded-xl text-center">
                        <span className="text-[10px] text-teal-800 uppercase font-semibold block">mAP@50</span>
                        <span className="text-base font-extrabold text-teal-950 font-mono">
                          {map50}
                        </span>
                      </div>
                      <div className="p-3 bg-teal-50/70 border border-teal-200 rounded-xl text-center">
                        <span className="text-[10px] text-teal-800 uppercase font-semibold block">mAP@50-95</span>
                        <span className="text-base font-extrabold text-teal-950 font-mono">
                          {map50_95}
                        </span>
                      </div>
                    </div>
                  );
                })()}
                <p className="text-[11px] text-slate-500 mt-2">
                  * Note: Benchmark evaluation metrics are fixed historical measurements on the held-out test partition and represent baseline algorithmic capability, not guaranteed accuracy on arbitrary novel user imagery.
                </p>
              </div>

              {/* Class Mappings */}
              <div className="p-4 bg-slate-50 border border-slate-200 rounded-xl space-y-2">
                <span className="font-bold text-slate-900 block text-[11px] uppercase tracking-wider">
                  Target Particle Classes & Optical Badges
                </span>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
                  <div className="flex items-center gap-2 p-2 bg-white rounded-lg border border-slate-200">
                    <span className="w-3.5 h-3.5 rounded bg-cyan-400 shadow-[0_0_6px_#00E5FF]" />
                    <div>
                      <span className="font-bold text-slate-900">Class 0: Fragment</span>
                      <p className="text-[10px] text-slate-500">Irregular, planar, or jagged microplastic shards</p>
                    </div>
                  </div>
                  <div className="flex items-center gap-2 p-2 bg-white rounded-lg border border-slate-200">
                    <span className="w-3.5 h-3.5 rounded bg-fuchsia-400 shadow-[0_0_6px_#FF00FF]" />
                    <div>
                      <span className="font-bold text-slate-900">Class 1: Fiber</span>
                      <p className="text-[10px] text-slate-500">Elongated thread-like synthetic filaments (aspect ratio &gt; 3)</p>
                    </div>
                  </div>
                </div>
              </div>

              {/* Scientific Notice */}
              <div className="p-3.5 bg-amber-50/70 border border-amber-200 rounded-xl text-amber-900 text-xs flex items-start gap-2.5">
                <ShieldAlert className="w-4 h-4 text-amber-700 shrink-0 mt-0.5" />
                <div className="space-y-1">
                  <span className="font-bold">Scientific Scoping Notice</span>
                  <p className="text-[11px] leading-relaxed text-amber-800">
                    {info.scientific_notice}
                  </p>
                </div>
              </div>
            </>
          )}
        </div>

        {/* Modal Footer */}
        <div className="px-6 py-3 border-t border-slate-200 bg-slate-50 flex justify-end">
          <button
            onClick={onClose}
            className="px-4 py-2 bg-slate-800 hover:bg-slate-900 text-white font-semibold rounded-lg text-xs transition-colors"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
