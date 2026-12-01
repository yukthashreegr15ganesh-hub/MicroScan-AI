import React from 'react';
import { Microscope, ExternalLink, ShieldCheck, Database, Layers, AlertCircle, Cpu, BookOpen, Activity, Crosshair, CheckCircle2 } from 'lucide-react';

export default function AboutPage() {
  return (
    <div className="space-y-12 py-6 max-w-4xl mx-auto">
      {/* Title */}
      <div>
        <h1 className="text-3xl font-extrabold tracking-tight text-slate-900">Project Methodology & Scientific Foundation</h1>
        <p className="text-sm text-slate-600 mt-2 leading-relaxed">
          MicroScan AI is an open academic computer vision initiative dedicated to verifiable, deep learning-based detection and morphological quantification of microplastics in aquatic environments.
        </p>
      </div>

      {/* The Environmental Crisis */}
      <section className="bg-white border border-slate-200 rounded-2xl p-6 sm:p-8 shadow-sm space-y-4">
        <div className="flex items-center gap-2 text-sky-700 font-bold text-sm uppercase tracking-wider">
          <BookOpen className="w-4 h-4" />
          <span>The Freshwater Microplastic Crisis</span>
        </div>
        <h2 className="text-xl font-bold text-slate-900">Why Automated Microplastic Detection Matters</h2>
        <p className="text-sm text-slate-600 leading-relaxed">
          Microplastics (&lt;5 mm synthetic polymer particulates) represent a ubiquitous threat to global hydrological systems and aquatic biota. Traditional manual microscopic visual enumeration is exceptionally labor-intensive, operator-dependent, error-prone, and impossible to scale for routine environmental surveillance. MicroScan AI integrates a complementary two-tier deep learning architecture to provide both whole-sample contamination screening and localized particle-level morphological analysis.
        </p>
      </section>

      {/* Benchmark Datasets */}
      <section className="bg-white border border-slate-200 rounded-2xl p-6 sm:p-8 shadow-sm space-y-6">
        <div className="flex items-center gap-2 text-sky-700 font-bold text-sm uppercase tracking-wider">
          <Database className="w-4 h-4" />
          <span>Primary Scientific Datasets</span>
        </div>
        <h2 className="text-xl font-bold text-slate-900">Peer-Reviewed Benchmark Datasets</h2>
        
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
          {/* Dataset 1 */}
          <div className="p-4 bg-slate-50 border border-slate-200 rounded-xl space-y-2">
            <span className="font-bold text-slate-900 block text-sm">1. ImaMPs Dataset (Whole-Slide Screening)</span>
            <div className="space-y-1.5 text-slate-600">
              <div className="flex justify-between border-b border-slate-200 pb-1">
                <span className="text-slate-500 font-medium">DOI:</span>
                <a
                  href="https://doi.org/10.5281/zenodo.18027599"
                  target="_blank"
                  rel="noreferrer"
                  className="text-sky-700 hover:underline font-mono font-bold flex items-center gap-1"
                >
                  10.5281/zenodo.18027599 <ExternalLink className="w-3 h-3" />
                </a>
              </div>
              <div className="flex justify-between border-b border-slate-200 py-1">
                <span className="text-slate-500 font-medium">Images:</span>
                <span className="text-slate-800 font-semibold">6,000 TIFF Images</span>
              </div>
              <div className="flex justify-between border-b border-slate-200 py-1">
                <span className="text-slate-500 font-medium">Task:</span>
                <span className="text-slate-800 font-semibold">Binary Contamination Classification</span>
              </div>
              <div className="flex justify-between pt-1">
                <span className="text-slate-500 font-medium">Sensor:</span>
                <span className="text-slate-800 font-semibold">Velab VE-S5C Optical Stereomicroscope</span>
              </div>
            </div>
          </div>

          {/* Dataset 2 */}
          <div className="p-4 bg-slate-50 border border-slate-200 rounded-xl space-y-2">
            <span className="font-bold text-slate-900 block text-sm">2. Microplastics in Sewage Dataset (YOLO Particle Level)</span>
            <div className="space-y-1.5 text-slate-600">
              <div className="flex justify-between border-b border-slate-200 pb-1">
                <span className="text-slate-500 font-medium">Reference:</span>
                <span className="text-slate-800 font-semibold">Lee et al. (2024) EDAM-13</span>
              </div>
              <div className="flex justify-between border-b border-slate-200 py-1">
                <span className="text-slate-500 font-medium">Annotations:</span>
                <span className="text-slate-800 font-semibold">44,741 Particles (1,935 Images)</span>
              </div>
              <div className="flex justify-between border-b border-slate-200 py-1">
                <span className="text-slate-500 font-medium">Task:</span>
                <span className="text-slate-800 font-semibold">Object Detection & Morphology</span>
              </div>
              <div className="flex justify-between pt-1">
                <span className="text-slate-500 font-medium">Classes:</span>
                <span className="text-slate-800 font-semibold">Fragment & Fiber</span>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Two-Tier Machine Learning Architecture */}
      <section className="bg-white border border-slate-200 rounded-2xl p-6 sm:p-8 shadow-sm space-y-6">
        <div className="flex items-center gap-2 text-sky-700 font-bold text-sm uppercase tracking-wider">
          <Cpu className="w-4 h-4" />
          <span>Dual Deep Learning Architecture</span>
        </div>
        <h2 className="text-xl font-bold text-slate-900">Two Complementary Models for Distinct Scientific Tasks</h2>
        <p className="text-sm text-slate-600 leading-relaxed">
          MicroScan AI strictly distinguishes between sample-level contamination classification and particle-level morphology detection. These operations are conducted by two distinct, independently evaluated deep learning models:
        </p>

        <div className="space-y-4 text-xs text-slate-700">
          {/* Model 1: EfficientNet-B0 */}
          <div className="p-4 rounded-xl bg-sky-50/60 border border-sky-200 space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-bold text-sky-950 text-sm flex items-center gap-1.5">
                <Activity className="w-4 h-4 text-sky-700" />
                Model 1: EfficientNet-B0 (Whole-Slide Binary Classifier)
              </span>
              <span className="px-2 py-0.5 rounded bg-sky-200 text-sky-900 font-semibold text-[10px]">
                Image-Level Screening
              </span>
            </div>
            <p className="text-slate-600 leading-relaxed">
              <strong>Purpose:</strong> Rapid screening to determine whether a whole filtered membrane image contains microplastic contamination (Microplastic Present vs. Clean/Non-Microplastic).
            </p>
            <ul className="list-disc pl-5 space-y-1 text-slate-600">
              <li><strong>Outputs:</strong> Overall sample contamination verdict, binary prediction confidence, and visual explanation.</li>
              <li><strong>Grad-CAM Visual Explainer:</strong> Employs Gradient-Weighted Class Activation Mapping (Grad-CAM) to generate a coarse saliency heatmap over the final convolutional layer.</li>
              <li><strong className="text-amber-800">Crucial Scientific Clarification:</strong> Grad-CAM highlights discriminative visual regions that drove the whole-image classification score. <em>Grad-CAM is not an individual particle detector or segmentation mask</em> and does not provide individual particle coordinates or counts.</li>
            </ul>
          </div>

          {/* Model 2: YOLOv8s */}
          <div className="p-4 rounded-xl bg-teal-50/60 border border-teal-200 space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-bold text-teal-950 text-sm flex items-center gap-1.5">
                <Crosshair className="w-4 h-4 text-teal-700" />
                Model 2: Ultralytics YOLOv8s Champion (Microplastic Particle Detector)
              </span>
              <span className="px-2 py-0.5 rounded bg-teal-200 text-teal-900 font-semibold text-[10px]">
                Particle-Level Localization
              </span>
            </div>
            <p className="text-slate-600 leading-relaxed">
              <strong>Purpose:</strong> Optical detection, bounding-box localization, and 2D morphological classification of discrete microplastic particles on the filter surface.
            </p>
            <ul className="list-disc pl-5 space-y-1 text-slate-600">
              <li><strong>Target Classes:</strong> Class 0: <em>Fragment</em> (irregular planar/jagged shards) and Class 1: <em>Fiber</em> (elongated synthetic filaments with aspect ratio &gt; 3).</li>
              <li><strong>Outputs:</strong> Exact bounding-box coordinates (x₁, y₁, x₂, y₂), detection confidence, particle count, pixel area, aspect ratio, and optional calibrated micrometre dimensions.</li>
              <li><strong>Benchmark Metrics (EDAM-13 Validation Split: 202 images, 4,047 particles):</strong> Precision: 58.55%, Recall: 41.41%, F1-Score: 0.4851, mAP@50: 33.11%, mAP@50-95: 15.23% (compared against Phase 2.5 YOLOv8n historical held-out test baseline: 53.13% Precision, 34.89% Recall, 25.95% mAP@50). Independent multi-center external validation has not yet been completed.</li>
              <li><strong className="text-amber-800">Chemical Scoping Clarification:</strong> YOLOv8 performs optical shape and contrast pattern detection. <em>YOLOv8 does not identify polymer chemistry</em> (e.g. distinguishing polyethylene vs. polypropylene requires vibrational spectroscopy such as FTIR or Raman).</li>
            </ul>
          </div>
        </div>
      </section>

      {/* Scientific Limitations & Honest Scoping */}
      <section className="bg-white border border-slate-200 rounded-2xl p-6 sm:p-8 shadow-sm space-y-4">
        <div className="flex items-center gap-2 text-rose-700 font-bold text-sm uppercase tracking-wider">
          <AlertCircle className="w-4 h-4" />
          <span>Scientific Boundaries & Scoping Disclosures</span>
        </div>
        <h2 className="text-xl font-bold text-slate-900">Measurement Integrity & Practical Limitations</h2>
        <div className="space-y-3 text-xs text-slate-600 leading-relaxed">
          <div className="p-3.5 bg-slate-50 border border-slate-200 rounded-xl space-y-1">
            <span className="font-bold text-slate-900 block">1. Empirical Recall & False Negative Risk</span>
            <p>
              The fine-tuned YOLOv8s champion detector exhibits 41.41% empirical recall on the EDAM-13 validation split (40.90% on elongated fibers), missing approximately 58.6% of ground-truth annotations (primarily tiny sub-threshold particulates &lt;1,024 px²). AI-predicted counts are preliminary candidates requiring expert human verification.
            </p>
          </div>

          <div className="p-3.5 bg-slate-50 border border-slate-200 rounded-xl space-y-1">
            <span className="font-bold text-slate-900 block">2. Geometric Bounding Box Envelopes</span>
            <p>
              Calculated 2D particle areas represent orthogonal bounding rectangles (w × h) and inherently overestimate the true cross-sectional area of irregular, concave microplastic particles.
            </p>
          </div>

          <div className="p-3.5 bg-slate-50 border border-slate-200 rounded-xl space-y-1">
            <span className="font-bold text-slate-900 block">3. Field-of-View vs. Volumetric Concentration</span>
            <p>
              Particle counts apply strictly to the photographed optical field of view. Converting counts to environmental volumetric metrics (particles/L) requires knowing the total filtered liquid volume, effective filtration membrane diameter, and optical sampling fraction.
            </p>
          </div>

          <div className="p-3.5 bg-amber-50 border border-amber-200 rounded-xl text-amber-900 space-y-1">
            <span className="font-bold block">4. Human Review & Immutability Guarantee</span>
            <p>
              MicroScan AI preserves raw AI predictions in an unmutated state. Reviewer decisions (Accept, Reject, Flag) and manual additions are stored in dedicated audit logs to maintain reproducibility and scientific traceability.
            </p>
          </div>
        </div>
      </section>
    </div>
  );
}
