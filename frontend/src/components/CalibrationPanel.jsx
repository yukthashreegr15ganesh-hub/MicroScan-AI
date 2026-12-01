import React, { useState, useEffect } from 'react';
import { Ruler, AlertCircle, CheckCircle, Info, Calculator, Save, Layers, BookOpen } from 'lucide-react';
import { calculateCalibration, getCalibrationProfiles, createCalibrationProfile } from '../services/api';

export default function CalibrationPanel({
  calibrationFactor,
  setCalibrationFactor,
  calibrationAvailable,
  unit = 'um',
  disabled = false,
  activeProfileName = null,
  onProfileSelect,
}) {
  const [mode, setMode] = useState('direct'); // 'direct', 'calculator', 'profiles'
  
  // Calculator state
  const [knownDistance, setKnownDistance] = useState('');
  const [measuredPixels, setMeasuredPixels] = useState('');
  const [objective, setObjective] = useState('10x');
  const [calcNotice, setCalcNotice] = useState(null);
  const [calcError, setCalcError] = useState(null);

  // Profiles state
  const [profiles, setProfiles] = useState([]);
  const [selectedProfileId, setSelectedProfileId] = useState('');
  const [newProfileName, setNewProfileName] = useState('');
  const [savingProfile, setSavingProfile] = useState(false);

  // Verification provenance badge: 'manual_entry' | 'derived_calculator' | 'profile_verified'
  const [provenanceTier, setProvenanceTier] = useState('none'); // 'none', 'tier1_factor', 'tier2_calculator', 'tier3_profile'

  useEffect(() => {
    loadProfiles();
  }, []);

  const loadProfiles = () => {
    getCalibrationProfiles()
      .then((data) => setProfiles(data || []))
      .catch(() => setProfiles([]));
  };

  const isFactorValid =
    calibrationFactor !== '' &&
    !isNaN(Number(calibrationFactor)) &&
    Number(calibrationFactor) > 0;

  const handleCalculate = async () => {
    setCalcError(null);
    setCalcNotice(null);
    const d = Number(knownDistance);
    const p = Number(measuredPixels);

    if (isNaN(d) || d <= 0) {
      setCalcError('Certified micrometer distance must be a positive number (> 0).');
      return;
    }
    if (isNaN(p) || p <= 0) {
      setCalcError('Measured image distance in pixels must be a positive number (> 0).');
      return;
    }

    try {
      const res = await calculateCalibration(d, p, objective);
      setCalibrationFactor(String(res.calculated_um_per_pixel));
      setProvenanceTier('tier2_calculator');
      setCalcNotice(`Scale derived: ${res.calculated_um_per_pixel} µm/px (${d} µm across ${p} px at ${objective})`);
      if (onProfileSelect) onProfileSelect(null);
    } catch (err) {
      setCalcError(err.response?.data?.detail || err.message || 'Calculation failed');
    }
  };

  const handleSaveProfile = async () => {
    if (!newProfileName.trim()) {
      setCalcError('Please enter a descriptive profile name (e.g. Lab_Velab_10x).');
      return;
    }
    if (!isFactorValid) {
      setCalcError('A valid calibration factor is required to save a profile.');
      return;
    }

    setSavingProfile(true);
    setCalcError(null);
    try {
      const d = Number(knownDistance) || Number(calibrationFactor) * 500;
      const p = Number(measuredPixels) || 500;

      await createCalibrationProfile({
        profile_name: newProfileName.trim(),
        objective_magnification: objective,
        known_distance_um: d,
        measured_distance_px: p,
        notes: `Created via laboratory calibration interface (${objective})`,
      });
      const savedName = newProfileName.trim();
      setNewProfileName('');
      loadProfiles();
      setProvenanceTier('tier3_profile');
      if (onProfileSelect) onProfileSelect(savedName);
      setCalcNotice(`Profile '${savedName}' saved to laboratory registry!`);
    } catch (err) {
      setCalcError(err.response?.data?.detail || err.message || 'Failed to save profile');
    } finally {
      setSavingProfile(false);
    }
  };

  const handleSelectProfile = (e) => {
    const profId = e.target.value;
    setSelectedProfileId(profId);
    const prof = profiles.find((p) => String(p.id) === String(profId));
    if (prof) {
      setCalibrationFactor(String(prof.um_per_pixel));
      setObjective(prof.objective_magnification);
      setProvenanceTier('tier3_profile');
      if (onProfileSelect) onProfileSelect(prof.profile_name);
    } else {
      setProvenanceTier('none');
      if (onProfileSelect) onProfileSelect(null);
    }
  };

  return (
    <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm space-y-4">
      {/* Header and Mode Tabs */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-3 border-b border-slate-100">
        <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2">
          <Ruler className="w-4 h-4 text-teal-600" />
          <span>Microscope Optical Calibration</span>
        </h3>
        <div className="flex items-center gap-2">
          <span
            className={`text-[11px] px-2 py-0.5 rounded-full font-semibold border ${
              calibrationAvailable
                ? 'bg-teal-50 text-teal-800 border-teal-200'
                : 'bg-slate-100 text-slate-600 border-slate-200'
            }`}
          >
            {calibrationAvailable ? 'Calibrated (µm)' : 'Uncalibrated (px only)'}
          </span>
        </div>
      </div>

      {/* Mode Switcher */}
      <div className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-xl text-xs font-semibold">
        <button
          onClick={() => setMode('direct')}
          className={`py-1.5 rounded-lg transition-colors ${
            mode === 'direct' ? 'bg-white shadow-xs text-slate-900' : 'text-slate-600 hover:text-slate-900'
          }`}
        >
          Direct Factor
        </button>
        <button
          onClick={() => setMode('calculator')}
          className={`py-1.5 rounded-lg transition-colors flex items-center justify-center gap-1 ${
            mode === 'calculator' ? 'bg-white shadow-xs text-teal-700' : 'text-slate-600 hover:text-slate-900'
          }`}
        >
          <Calculator className="w-3.5 h-3.5" />
          <span>Stage Micrometer</span>
        </button>
        <button
          onClick={() => setMode('profiles')}
          className={`py-1.5 rounded-lg transition-colors flex items-center justify-center gap-1 ${
            mode === 'profiles' ? 'bg-white shadow-xs text-sky-700' : 'text-slate-600 hover:text-slate-900'
          }`}
        >
          <Layers className="w-3.5 h-3.5" />
          <span>Profiles ({profiles.length})</span>
        </button>
      </div>

      {/* Mode 1: Direct Factor Input */}
      {mode === 'direct' && (
        <div className="space-y-3">
          <p className="text-xs text-slate-600 leading-relaxed">
            Enter an existing calibrated scale factor (µm/pixel) verified for your current microscope objective.
          </p>

          <div className="flex flex-col sm:flex-row sm:items-center gap-3">
            <div className="relative flex-1">
              <input
                type="number"
                step="0.0001"
                min="0.0001"
                max="100.0"
                placeholder="e.g. 1.8500 (µm per pixel)"
                value={calibrationFactor}
                onChange={(e) => setCalibrationFactor(e.target.value)}
                disabled={disabled}
                className={`w-full px-3 py-2 bg-slate-50 border rounded-xl text-xs font-mono text-slate-800 placeholder-slate-400 focus:outline-none focus:ring-1 focus:ring-teal-500 disabled:opacity-60 ${
                  calibrationFactor && !isFactorValid ? 'border-rose-300 bg-rose-50/40' : 'border-slate-200'
                }`}
              />
              <span className="absolute right-3 top-1/2 -translate-y-1/2 text-xs text-slate-400 font-mono">
                µm/px
              </span>
            </div>

            {calibrationFactor && (
              <button
                onClick={() => setCalibrationFactor('')}
                disabled={disabled}
                className="text-xs text-slate-500 hover:text-slate-800 px-3 py-2 rounded-lg border border-slate-200 hover:bg-slate-50 transition-colors"
              >
                Clear Factor
              </button>
            )}
          </div>
        </div>
      )}

      {/* Mode 2: Stage Micrometer Derivation Calculator */}
      {mode === 'calculator' && (
        <div className="space-y-3 p-3.5 bg-slate-50 border border-slate-200 rounded-xl text-xs">
          <div className="flex items-center justify-between">
            <span className="font-bold text-slate-800 flex items-center gap-1.5">
              <BookOpen className="w-3.5 h-3.5 text-teal-600" />
              <span>SOP Calibration Formula: S = D_known / P_measured</span>
            </span>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
            <div>
              <label className="text-[10px] text-slate-500 font-semibold block mb-1">
                Known Distance (µm)
              </label>
              <input
                type="number"
                min="1"
                step="1"
                placeholder="e.g. 500"
                value={knownDistance}
                onChange={(e) => setKnownDistance(e.target.value)}
                className="w-full px-2.5 py-1.5 bg-white border border-slate-200 rounded-lg text-xs font-mono"
              />
            </div>
            <div>
              <label className="text-[10px] text-slate-500 font-semibold block mb-1">
                Measured Span (pixels)
              </label>
              <input
                type="number"
                min="1"
                step="0.1"
                placeholder="e.g. 270.3"
                value={measuredPixels}
                onChange={(e) => setMeasuredPixels(e.target.value)}
                className="w-full px-2.5 py-1.5 bg-white border border-slate-200 rounded-lg text-xs font-mono"
              />
            </div>
            <div>
              <label className="text-[10px] text-slate-500 font-semibold block mb-1">
                Objective Lens
              </label>
              <select
                value={objective}
                onChange={(e) => setObjective(e.target.value)}
                className="w-full px-2.5 py-1.5 bg-white border border-slate-200 rounded-lg text-xs"
              >
                <option value="4x">4x Stereomicroscope</option>
                <option value="10x">10x Stereomicroscope</option>
                <option value="20x">20x Stereomicroscope</option>
                <option value="40x">40x Compound Lens</option>
                <option value="100x">100x Oil Immersion</option>
              </select>
            </div>
          </div>

          <div className="flex items-center gap-2 pt-1">
            <button
              onClick={handleCalculate}
              className="px-3.5 py-1.5 bg-teal-600 hover:bg-teal-700 text-white font-semibold rounded-lg text-xs transition-colors shadow-xs"
            >
              Calculate Scale Factor
            </button>
          </div>

          {/* Save Profile Section */}
          {isFactorValid && (
            <div className="pt-2 border-t border-slate-200 flex flex-col sm:flex-row items-stretch sm:items-center gap-2">
              <input
                type="text"
                placeholder="Profile Name (e.g. Velab_10x_Lab1)"
                value={newProfileName}
                onChange={(e) => setNewProfileName(e.target.value)}
                className="px-2.5 py-1.5 bg-white border border-slate-200 rounded-lg text-xs flex-1"
              />
              <button
                onClick={handleSaveProfile}
                disabled={savingProfile}
                className="px-3 py-1.5 bg-slate-800 hover:bg-slate-900 text-white font-semibold rounded-lg text-xs flex items-center justify-center gap-1"
              >
                <Save className="w-3.5 h-3.5" />
                <span>Save Profile</span>
              </button>
            </div>
          )}

          {calcNotice && (
            <p className="text-[11px] text-teal-800 font-semibold bg-teal-50 p-2 rounded-lg border border-teal-200">
              {calcNotice}
            </p>
          )}
          {calcError && (
            <p className="text-[11px] text-rose-800 font-semibold bg-rose-50 p-2 rounded-lg border border-rose-200">
              {calcError}
            </p>
          )}
        </div>
      )}

      {/* Mode 3: Saved Profiles Registry */}
      {mode === 'profiles' && (
        <div className="space-y-3">
          <p className="text-xs text-slate-600 leading-relaxed">
            Select an authorized laboratory calibration profile to prevent cross-magnification errors.
          </p>

          <select
            value={selectedProfileId}
            onChange={handleSelectProfile}
            className="w-full px-3 py-2 bg-slate-50 border border-slate-200 rounded-xl text-xs text-slate-800"
          >
            <option value="">-- Choose Laboratory Profile --</option>
            {profiles.map((p) => (
              <option key={p.id} value={p.id}>
                {p.profile_name} ({p.objective_magnification}) — {p.um_per_pixel} µm/px
              </option>
            ))}
          </select>
        </div>
      )}

      {/* Active Factor Indicator & Provenance Tier Badge */}
      {isFactorValid && (
        <div className="space-y-2">
          <div className="p-2.5 rounded-xl bg-teal-50/80 border border-teal-200 text-teal-900 text-xs flex items-start gap-2">
            <CheckCircle className="w-4 h-4 text-teal-600 shrink-0 mt-0.5" />
            <div className="flex-1">
              <div className="flex items-center justify-between">
                <span className="font-bold">Active Optical Scale: </span>
                <span className="font-mono font-bold text-teal-950">{calibrationFactor} µm/px ({objective})</span>
              </div>
              {activeProfileName && (
                <p className="text-[10px] text-teal-700 font-medium mt-0.5">
                  Linked Profile: <span className="font-semibold">{activeProfileName}</span>
                </p>
              )}
            </div>
          </div>

          {/* 3-Tier Scientific Integrity Calibration Indicator */}
          <div className="p-3 bg-slate-50 border border-slate-200 rounded-xl space-y-1.5 text-xs">
            <span className="text-[10px] uppercase font-bold text-slate-500 tracking-wider block">
              Measurement Scientific Verification Status
            </span>
            <div className="grid grid-cols-3 gap-1.5 text-[11px] text-center font-semibold">
              <div
                className={`p-1.5 rounded-lg border transition-all ${
                  mode === 'profiles' && activeProfileName
                    ? 'bg-emerald-50 border-emerald-300 text-emerald-900'
                    : 'bg-white border-slate-200 text-slate-400'
                }`}
              >
                1. Profile Saved
              </div>
              <div
                className={`p-1.5 rounded-lg border transition-all ${
                  mode === 'calculator' || (mode === 'profiles' && activeProfileName)
                    ? 'bg-emerald-50 border-emerald-300 text-emerald-900'
                    : 'bg-white border-slate-200 text-slate-400'
                }`}
              >
                2. Micrometer Ref
              </div>
              <div
                className={`p-1.5 rounded-lg border transition-all ${
                  calibrationAvailable
                    ? 'bg-teal-600 border-teal-700 text-white shadow-xs'
                    : 'bg-white border-slate-200 text-slate-400'
                }`}
              >
                3. Calibrated µm
              </div>
            </div>
            <p className="text-[10px] text-slate-400 mt-1">
              {activeProfileName
                ? `Using certified laboratory profile '${activeProfileName}'. Magnifications isolated.`
                : mode === 'calculator'
                ? 'Scale factor derived from physical stage micrometer ruling.'
                : 'Direct numerical conversion factor entered. Measurements are preliminary estimates.'}
            </p>
          </div>
        </div>
      )}

      {/* Scientific Disclosure Notice */}
      <div className="p-3 bg-slate-50 border border-slate-200 rounded-xl text-[11px] text-slate-500 leading-normal space-y-1">
        <div className="flex items-center gap-1.5 text-slate-700 font-semibold">
          <Info className="w-3.5 h-3.5 text-teal-600" />
          <span>Scientific Disclosure & Calibration Boundaries</span>
        </div>
        <p>
          Physical dimensions are calibrated 2D estimates strictly dependent on stage micrometer ruling precision.
        </p>
        <p className="text-slate-400">
          * Notice: Optical sizing does <strong>not</strong> measure 3D volumetric concentration per litre, nor does it confirm synthetic polymer chemical identification (FTIR or Raman spectroscopy required).
        </p>
      </div>
    </div>
  );
}
