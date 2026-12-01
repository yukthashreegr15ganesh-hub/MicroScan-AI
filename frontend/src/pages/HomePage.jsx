import React from 'react';
import { Microscope, ArrowRight, ShieldCheck, Cpu, Database, Eye, CheckCircle2 } from 'lucide-react';

export default function HomePage({ setActiveTab }) {
  return (
    <div className="space-y-16 py-8">
      {/* Hero Section */}
      <section className="relative overflow-hidden rounded-3xl bg-gradient-to-b from-sky-50/70 via-white to-white border border-sky-100 p-8 sm:p-12 lg:p-16">
        <div className="max-w-3xl">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-sky-100/80 border border-sky-200 text-sky-800 text-xs font-semibold mb-6">
            <span className="w-2 h-2 rounded-full bg-sky-600 animate-pulse" />
            AI-Powered Environmental Computer Vision
          </div>
          
          <h1 className="text-4xl sm:text-5xl font-extrabold tracking-tight text-slate-900 leading-tight">
            Detecting Invisible Threats. <br />
            <span className="text-sky-600 font-extrabold">Protecting Our Water.</span>
          </h1>
          
          <p className="mt-5 text-lg text-slate-600 leading-relaxed max-w-2xl">
            MicroScan AI brings rigorous deep learning and computer vision to optical microscopy. 
            Identify microplastic particulates in freshwater samples with peer-reviewed scientific accuracy, 
            instant probability metrics, and reproducible environmental intelligence.
          </p>

          <div className="mt-8 flex flex-wrap items-center gap-4">
            <button
              onClick={() => setActiveTab('analyze')}
              className="inline-flex items-center gap-2 px-6 py-3.5 rounded-xl bg-sky-600 text-white font-semibold text-sm shadow-sm hover:bg-sky-700 transition-all hover:shadow"
            >
              <Microscope className="w-5 h-5" />
              <span>Start Analysis</span>
              <ArrowRight className="w-4 h-4 ml-1" />
            </button>
            <button
              onClick={() => setActiveTab('about')}
              className="inline-flex items-center gap-2 px-6 py-3.5 rounded-xl bg-white border border-slate-300 text-slate-700 font-semibold text-sm hover:bg-slate-50 transition-all"
            >
              <Database className="w-4 h-4 text-slate-500" />
              <span>Dataset & Methodology</span>
            </button>
          </div>
        </div>

        {/* Feature Highlights Grid */}
        <div className="mt-14 grid grid-cols-1 sm:grid-cols-3 gap-6 pt-10 border-t border-slate-200">
          <div className="flex items-start gap-3">
            <div className="w-10 h-10 rounded-xl bg-sky-50 border border-sky-200 flex items-center justify-center text-sky-600 shrink-0">
              <ShieldCheck className="w-5 h-5" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-slate-900">Zero Synthetic Data</h3>
              <p className="text-xs text-slate-600 mt-1 leading-normal">
                Models trained exclusively on verified in situ freshwater microscopy samples.
              </p>
            </div>
          </div>

          <div className="flex items-start gap-3">
            <div className="w-10 h-10 rounded-xl bg-teal-50 border border-teal-200 flex items-center justify-center text-teal-600 shrink-0">
              <Eye className="w-5 h-5" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-slate-900">Native TIFF Support</h3>
              <p className="text-xs text-slate-600 mt-1 leading-normal">
                High-bitdepth scientific TIFF files from stereomicroscopes supported natively.
              </p>
            </div>
          </div>

          <div className="flex items-start gap-3">
            <div className="w-10 h-10 rounded-xl bg-emerald-50 border border-emerald-200 flex items-center justify-center text-emerald-600 shrink-0">
              <Cpu className="w-5 h-5" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-slate-900">Deep Learning Backbones</h3>
              <p className="text-xs text-slate-600 mt-1 leading-normal">
                Transfer learning with MobileNetV2 and custom CNN feature extractors.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* How the Technology Works */}
      <section className="space-y-8">
        <div className="text-center max-w-2xl mx-auto">
          <h2 className="text-2xl font-bold tracking-tight text-slate-900">How MicroScan AI Works</h2>
          <p className="text-sm text-slate-600 mt-2">
            A scientifically honest pipeline connecting optical filtration microscopy with convolutional neural networks.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-4 gap-6">
          <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-sm hover:border-sky-300 transition-colors">
            <div className="w-8 h-8 rounded-lg bg-sky-50 text-sky-700 font-bold text-xs flex items-center justify-center mb-4 border border-sky-100">
              01
            </div>
            <h3 className="text-base font-bold text-slate-900">Water Filtration</h3>
            <p className="text-xs text-slate-600 mt-2 leading-relaxed">
              Freshwater specimens are vacuum-filtered through 0.22 µm pore cellulose membranes to capture microparticulates.
            </p>
          </div>

          <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-sm hover:border-sky-300 transition-colors">
            <div className="w-8 h-8 rounded-lg bg-sky-50 text-sky-700 font-bold text-xs flex items-center justify-center mb-4 border border-sky-100">
              02
            </div>
            <h3 className="text-base font-bold text-slate-900">Stereomicroscopy</h3>
            <p className="text-xs text-slate-600 mt-2 leading-relaxed">
              Membranes are scanned under a Velab VE-S5C stereoscopic optical microscope with adjustable RGB illumination bands.
            </p>
          </div>

          <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-sm hover:border-sky-300 transition-colors">
            <div className="w-8 h-8 rounded-lg bg-sky-50 text-sky-700 font-bold text-xs flex items-center justify-center mb-4 border border-sky-100">
              03
            </div>
            <h3 className="text-base font-bold text-slate-900">Neural Inference</h3>
            <p className="text-xs text-slate-600 mt-2 leading-relaxed">
              High-resolution imagery is normalized and classified by PyTorch deep learning models trained on ImaMPs records.
            </p>
          </div>

          <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-sm hover:border-sky-300 transition-colors">
            <div className="w-8 h-8 rounded-lg bg-sky-50 text-sky-700 font-bold text-xs flex items-center justify-center mb-4 border border-sky-100">
              04
            </div>
            <h3 className="text-base font-bold text-slate-900">Verifiable Results</h3>
            <p className="text-xs text-slate-600 mt-2 leading-relaxed">
              Statistical probabilities and inference latencies are reported transparently and persisted to the research database.
            </p>
          </div>
        </div>
      </section>

      {/* Dataset Callout */}
      <section className="bg-slate-50 border border-slate-200 rounded-3xl p-8 flex flex-col md:flex-row items-center justify-between gap-6">
        <div>
          <h3 className="text-lg font-bold text-slate-900">Built on the Peer-Reviewed ImaMPs Dataset</h3>
          <p className="text-sm text-slate-600 mt-1 max-w-2xl leading-relaxed">
            Collected from three major ecological freshwater zones in Mexico (Valle de Bravo Dam, Chalma River, and Lerma Wetlands). 
            6,000 total validated optical stereomicroscopy images indexed on Zenodo.
          </p>
        </div>
        <button
          onClick={() => setActiveTab('about')}
          className="px-5 py-2.5 rounded-xl bg-white border border-slate-300 text-slate-700 font-semibold text-xs hover:bg-slate-100 shrink-0 shadow-sm"
        >
          View Scientific Report
        </button>
      </section>
    </div>
  );
}
