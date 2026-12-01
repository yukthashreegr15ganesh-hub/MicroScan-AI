import React from 'react';
import { Microscope, ExternalLink, ShieldCheck } from 'lucide-react';

export default function Footer() {
  return (
    <footer className="bg-white border-t border-slate-200 mt-20">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
          <div>
            <div className="flex items-center gap-2 mb-3">
              <Microscope className="w-5 h-5 text-sky-600" />
              <span className="font-bold text-slate-900">MicroScan AI</span>
            </div>
            <p className="text-sm text-slate-600 leading-relaxed">
              Academic deep learning computer vision system for microplastic contamination detection in freshwater environments.
            </p>
            <p className="text-xs text-slate-400 mt-3">
              &copy; {new Date().getFullYear()} MicroScan AI Research. Licensed under CC-BY-4.0.
            </p>
          </div>

          <div>
            <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-3">Primary Dataset & Hardware</h4>
            <ul className="space-y-2 text-sm text-slate-600">
              <li>
                <span className="font-medium text-slate-800">Dataset:</span> ImaMPs Freshwater Microplastics
              </li>
              <li>
                <span className="font-medium text-slate-800">DOI:</span>{' '}
                <a
                  href="https://doi.org/10.5281/zenodo.18027599"
                  target="_blank"
                  rel="noreferrer"
                  className="text-sky-600 hover:text-sky-800 underline inline-flex items-center gap-1"
                >
                  10.5281/zenodo.18027599 <ExternalLink className="w-3 h-3" />
                </a>
              </li>
              <li>
                <span className="font-medium text-slate-800">Microscope:</span> Velab VE-S5C Optical Stereomicroscope
              </li>
              <li>
                <span className="font-medium text-slate-800">Filtration:</span> 0.22 µm pore cellulose membranes
              </li>
            </ul>
          </div>

          <div>
            <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-3">Scientific Integrity</h4>
            <div className="p-3 bg-slate-50 border border-slate-200 rounded-xl text-xs text-slate-600 leading-relaxed">
              <div className="flex items-center gap-1.5 font-semibold text-slate-800 mb-1">
                <ShieldCheck className="w-4 h-4 text-emerald-600" />
                <span>Zero Synthetic Fabrication</span>
              </div>
              All classifications and confidence intervals are computed strictly by genuine PyTorch deep learning models trained on verified environmental microscopy samples.
            </div>
          </div>
        </div>
      </div>
    </footer>
  );
}
