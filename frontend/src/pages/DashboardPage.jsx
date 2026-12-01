import React, { useState, useEffect } from 'react';
import { BarChart3, PieChart, Activity, ShieldCheck, CheckCircle2, AlertTriangle, Clock, RefreshCw, Cpu, Layers } from 'lucide-react';
import axios from 'axios';

export default function DashboardPage({ setActiveTab }) {
  const [stats, setStats] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);
  const [loading, setLoading] = useState(true);

  const fetchDashboardData = async () => {
    setLoading(true);
    try {
      const [statsRes, modelRes] = await Promise.all([
        axios.get('/api/statistics'),
        axios.get('/api/model-info')
      ]);
      setStats(statsRes.data);
      setModelInfo(modelRes.data);
    } catch (err) {
      console.error('Failed to load dashboard data:', err);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchDashboardData();
  }, []);

  if (loading) {
    return (
      <div className="py-20 text-center text-slate-500 flex flex-col items-center justify-center">
        <RefreshCw className="w-8 h-8 animate-spin text-sky-600 mb-3" />
        <p className="text-sm font-medium">Loading Real Research Statistics...</p>
      </div>
    );
  }

  const total = stats?.total_analyzed || 0;
  const positive = stats?.positive_count || 0;
  const negative = stats?.negative_count || 0;
  const posPct = stats?.positive_percentage || 0;

  return (
    <div className="space-y-10 py-6 max-w-6xl mx-auto">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-3xl font-extrabold tracking-tight text-slate-900">Research & Intelligence Dashboard</h1>
          <p className="text-sm text-slate-600 mt-1">
            Real aggregated analytics derived exclusively from stored SQLite analysis records and actual model checkpoints.
          </p>
        </div>
        <button
          onClick={fetchDashboardData}
          className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-white border border-slate-300 hover:bg-slate-50 text-slate-700 text-xs font-semibold shadow-sm transition-all"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          <span>Refresh Metrics</span>
        </button>
      </div>

      {/* Key Metric KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
        <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-sm">
          <div className="flex items-center justify-between text-slate-500 mb-2">
            <span className="text-xs font-bold uppercase tracking-wider">Total Water Scans</span>
            <Activity className="w-4 h-4 text-sky-600" />
          </div>
          <div className="text-3xl font-extrabold text-slate-900">{total}</div>
          <p className="text-xs text-slate-500 mt-1">Samples analyzed and stored</p>
        </div>

        <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-sm">
          <div className="flex items-center justify-between text-slate-500 mb-2">
            <span className="text-xs font-bold uppercase tracking-wider">Contaminated Samples</span>
            <AlertTriangle className="w-4 h-4 text-rose-600" />
          </div>
          <div className="text-3xl font-extrabold text-rose-600">{positive}</div>
          <p className="text-xs text-slate-500 mt-1">{posPct}% contamination rate</p>
        </div>

        <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-sm">
          <div className="flex items-center justify-between text-slate-500 mb-2">
            <span className="text-xs font-bold uppercase tracking-wider">Clean / Negative</span>
            <CheckCircle2 className="w-4 h-4 text-emerald-600" />
          </div>
          <div className="text-3xl font-extrabold text-emerald-600">{negative}</div>
          <p className="text-xs text-slate-500 mt-1">{(100 - posPct).toFixed(1)}% uncontaminated</p>
        </div>

        <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-sm">
          <div className="flex items-center justify-between text-slate-500 mb-2">
            <span className="text-xs font-bold uppercase tracking-wider">Mean Inference Speed</span>
            <Clock className="w-4 h-4 text-sky-600" />
          </div>
          <div className="text-3xl font-extrabold text-slate-900">
            {stats?.avg_processing_time ? `${(stats.avg_processing_time * 1000).toFixed(1)}` : '0.0'}
            <span className="text-sm font-normal text-slate-500 ml-1">ms</span>
          </div>
          <p className="text-xs text-slate-500 mt-1">PyTorch CPU inference</p>
        </div>
      </div>

      {/* Main Charts & Model Performance */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Contamination Distribution Chart */}
        <div className="lg:col-span-6 bg-white border border-slate-200 rounded-2xl p-6 shadow-sm">
          <h2 className="text-sm font-bold uppercase tracking-wider text-slate-500 mb-4 flex items-center gap-2">
            <PieChart className="w-4 h-4 text-sky-600" />
            <span>Sample Distribution Breakdown</span>
          </h2>

          {total > 0 ? (
            <div className="space-y-6 pt-2">
              <div className="flex items-center justify-center gap-8 py-6">
                <div className="text-center">
                  <div className="text-2xl font-extrabold text-rose-600">{positive}</div>
                  <div className="text-xs font-semibold text-slate-600 mt-0.5">Microplastic Present</div>
                  <div className="text-[11px] text-slate-400 font-mono">{posPct}%</div>
                </div>
                <div className="h-14 w-px bg-slate-200" />
                <div className="text-center">
                  <div className="text-2xl font-extrabold text-emerald-600">{negative}</div>
                  <div className="text-xs font-semibold text-slate-600 mt-0.5">No Microplastic</div>
                  <div className="text-[11px] text-slate-400 font-mono">{(100 - posPct).toFixed(1)}%</div>
                </div>
              </div>

              {/* Graphical Bar */}
              <div className="space-y-1.5">
                <div className="w-full h-4 bg-slate-100 rounded-full overflow-hidden flex border border-slate-200">
                  <div
                    style={{ width: `${posPct}%` }}
                    className="bg-rose-500 h-full transition-all duration-500"
                  />
                  <div
                    style={{ width: `${100 - posPct}%` }}
                    className="bg-emerald-500 h-full transition-all duration-500"
                  />
                </div>
                <div className="flex justify-between text-xs text-slate-500 font-medium">
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-full bg-rose-500" /> Positive ({posPct}%)
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-full bg-emerald-500" /> Negative ({(100 - posPct).toFixed(1)}%)
                  </span>
                </div>
              </div>
            </div>
          ) : (
            <div className="py-16 text-center text-slate-400">
              <BarChart3 className="w-10 h-10 mx-auto mb-2 opacity-30 text-sky-600" />
              <p className="text-xs">No analysis records available yet in SQLite database.</p>
              <button
                onClick={() => setActiveTab('analyze')}
                className="mt-3 px-3 py-1.5 rounded-lg bg-sky-50 text-sky-700 text-xs font-semibold hover:bg-sky-100 border border-sky-200"
              >
                Scan First Sample
              </button>
            </div>
          )}
        </div>

        {/* Model Card & Scientific Evaluation */}
        <div className="lg:col-span-6 bg-white border border-slate-200 rounded-2xl p-6 shadow-sm">
          <h2 className="text-sm font-bold uppercase tracking-wider text-slate-500 mb-4 flex items-center gap-2">
            <Cpu className="w-4 h-4 text-sky-600" />
            <span>Active Deep Learning Model Card</span>
          </h2>

          {modelInfo ? (
            <div className="space-y-4">
              <div className="p-3 bg-slate-50 border border-slate-200 rounded-xl space-y-1 text-xs">
                <div className="flex justify-between">
                  <span className="text-slate-500">Architecture:</span>
                  <span className="font-bold text-slate-900">{modelInfo.model_name}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Family:</span>
                  <span className="font-medium text-slate-800">{modelInfo.architecture_family}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">Dataset Source:</span>
                  <span className="font-medium text-slate-800">{modelInfo.training_dataset}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-500">DOI Reference:</span>
                  <span className="font-mono text-sky-700">{modelInfo.citation_doi}</span>
                </div>
              </div>

              {/* Genuine Metrics */}
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-2">
                <div className="p-3 bg-sky-50/60 border border-sky-200 rounded-xl text-center">
                  <div className="text-[10px] text-sky-800 uppercase font-semibold">Val Accuracy</div>
                  <div className="text-base font-extrabold text-sky-900 mt-0.5">
                    {modelInfo.validation_accuracy ? `${(modelInfo.validation_accuracy * 100).toFixed(1)}%` : 'N/A'}
                  </div>
                </div>

                <div className="p-3 bg-sky-50/60 border border-sky-200 rounded-xl text-center">
                  <div className="text-[10px] text-sky-800 uppercase font-semibold">Val F1-Score</div>
                  <div className="text-base font-extrabold text-sky-900 mt-0.5">
                    {modelInfo.validation_f1 ? `${modelInfo.validation_f1.toFixed(3)}` : 'N/A'}
                  </div>
                </div>

                <div className="p-3 bg-slate-50 border border-slate-200 rounded-xl text-center">
                  <div className="text-[10px] text-slate-500 uppercase font-semibold">Test Accuracy</div>
                  <div className="text-base font-extrabold text-slate-900 mt-0.5">
                    {modelInfo.test_accuracy ? `${(modelInfo.test_accuracy * 100).toFixed(1)}%` : 'N/A'}
                  </div>
                </div>

                <div className="p-3 bg-slate-50 border border-slate-200 rounded-xl text-center">
                  <div className="text-[10px] text-slate-500 uppercase font-semibold">Test ROC-AUC</div>
                  <div className="text-base font-extrabold text-slate-900 mt-0.5">
                    {modelInfo.test_roc_auc ? `${modelInfo.test_roc_auc.toFixed(3)}` : 'N/A'}
                  </div>
                </div>
              </div>

              {/* Confusion Matrix Display */}
              {modelInfo.confusion_matrix && (
                <div className="p-3 bg-slate-50 border border-slate-200 rounded-xl text-xs space-y-2">
                  <div className="font-semibold text-slate-700">Held-Out Test Confusion Matrix:</div>
                  <div className="grid grid-cols-2 gap-2 text-center font-mono">
                    <div className="p-2 bg-white rounded border border-slate-200">
                      <div className="text-[10px] text-slate-400">True Neg (TN)</div>
                      <div className="text-sm font-bold text-slate-800">{modelInfo.confusion_matrix[0][0]}</div>
                    </div>
                    <div className="p-2 bg-white rounded border border-slate-200">
                      <div className="text-[10px] text-slate-400">False Pos (FP)</div>
                      <div className="text-sm font-bold text-slate-800">{modelInfo.confusion_matrix[0][1]}</div>
                    </div>
                    <div className="p-2 bg-white rounded border border-slate-200">
                      <div className="text-[10px] text-slate-400">False Neg (FN)</div>
                      <div className="text-sm font-bold text-slate-800">{modelInfo.confusion_matrix[1][0]}</div>
                    </div>
                    <div className="p-2 bg-white rounded border border-slate-200">
                      <div className="text-[10px] text-slate-400">True Pos (TP)</div>
                      <div className="text-sm font-bold text-slate-800">{modelInfo.confusion_matrix[1][1]}</div>
                    </div>
                  </div>
                </div>
              )}
            </div>
          ) : (
            <p className="text-xs text-slate-400">Unable to load model information.</p>
          )}
        </div>
      </div>
    </div>
  );
}
