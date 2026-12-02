import React, { useState, useEffect } from 'react';
import { Waves, Microscope, BarChart3, Clock, Info, KeyRound } from 'lucide-react';
import axios from 'axios';
import { getApiAuthToken, setApiAuthToken } from '../services/api';

export default function Navbar({ activeTab, setActiveTab }) {
  const [health, setHealth] = useState({ healthy: false, model: 'Loading...', detector: 'Loading...', authRequired: false });
  const [hasToken, setHasToken] = useState(() => Boolean(getApiAuthToken()));

  useEffect(() => {
    axios.get('/api/health')
      .then(res => {
        setHealth({
          healthy: res.data.status === 'healthy',
          model: res.data.classifier_model || res.data.model_name || 'EfficientNet-B0',
          detector: res.data.particle_detector === 'loaded' ? (res.data.detector_model || 'YOLOv8s') : 'Offline',
          authRequired: Boolean(res.data.auth_required),
        });
      })
      .catch(() => {
        setHealth({ healthy: false, model: 'Disconnected', detector: 'Disconnected', authRequired: false });
      });
  }, []);

  const handleConfigureKey = () => {
    const current = getApiAuthToken();
    const entered = window.prompt(
      'Enter MicroScan AI Lab Access Key (leave blank to clear from this session):',
      current
    );
    if (entered !== null) {
      setApiAuthToken(entered);
      setHasToken(Boolean(getApiAuthToken()));
    }
  };

  const navItems = [
    { id: 'home', label: 'Home', icon: Waves },
    { id: 'analyze', label: 'Analyze & Detect', icon: Microscope },
    { id: 'dashboard', label: 'Dashboard', icon: BarChart3 },
    { id: 'history', label: 'Analysis History', icon: Clock },
    { id: 'about', label: 'Methodology & Data', icon: Info },
  ];

  return (
    <header className="sticky top-0 z-50 bg-white/95 backdrop-blur-sm border-b border-slate-200">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between h-16">
          {/* Logo & Brand */}
          <div 
            onClick={() => setActiveTab('home')}
            className="flex items-center gap-3 cursor-pointer group"
          >
            <div className="w-10 h-10 rounded-xl bg-sky-50 border border-sky-200 flex items-center justify-center text-sky-600 shadow-sm group-hover:bg-sky-100 transition-colors">
              <Microscope className="w-5 h-5 text-sky-600" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-lg font-bold tracking-tight text-slate-900">MicroScan</span>
                <span className="text-xs px-1.5 py-0.5 rounded bg-sky-100 text-sky-800 font-semibold tracking-wide">AI</span>
              </div>
              <p className="text-[11px] text-slate-500 font-medium hidden sm:block">Microplastic Detection in Water</p>
            </div>
          </div>

          {/* Navigation Links */}
          <nav className="flex items-center gap-1">
            {navItems.map(item => {
              const Icon = item.icon;
              const isActive = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setActiveTab(item.id)}
                  className={`flex items-center gap-2 px-3 py-2 rounded-lg text-sm font-medium transition-all ${
                    isActive
                      ? 'bg-sky-50 text-sky-700 border border-sky-200/80 shadow-sm'
                      : 'text-slate-600 hover:text-slate-900 hover:bg-slate-100/80'
                  }`}
                >
                  <Icon className={`w-4 h-4 ${isActive ? 'text-sky-600' : 'text-slate-400'}`} />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>

          {/* System Health Status */}
          <div className="hidden lg:flex items-center gap-3 px-3 py-1.5 rounded-full bg-slate-50 border border-slate-200 text-xs">
            <div className="flex items-center gap-1.5">
              <span className={`w-2 h-2 rounded-full ${health.healthy ? 'bg-emerald-500' : 'bg-rose-500'}`} />
              <span className="text-slate-500">Classifier:</span>
              <span className="text-slate-900 font-semibold">{health.model}</span>
            </div>
            <div className="h-3 w-px bg-slate-200" />
            <div className="flex items-center gap-1.5">
              <span className={`w-2 h-2 rounded-full ${health.detector && health.detector !== 'Offline' && health.detector !== 'Disconnected' ? 'bg-cyan-500' : 'bg-amber-500'}`} />
              <span className="text-slate-500">Detector:</span>
              <span className="text-slate-900 font-semibold">{health.detector}</span>
            </div>
            {health.authRequired && (
              <>
                <div className="h-3 w-px bg-slate-200" />
                <button
                  type="button"
                  onClick={handleConfigureKey}
                  title="Configure Lab Access Key for inference endpoints"
                  className={`flex items-center gap-1 px-2 py-0.5 rounded-full font-medium transition-colors ${
                    hasToken
                      ? 'bg-emerald-100 text-emerald-800 hover:bg-emerald-200'
                      : 'bg-amber-100 text-amber-800 hover:bg-amber-200'
                  }`}
                >
                  <KeyRound className="w-3 h-3" />
                  <span>{hasToken ? 'Key Set' : 'Lab Key'}</span>
                </button>
              </>
            )}
          </div>
        </div>
      </div>
    </header>
  );
}
