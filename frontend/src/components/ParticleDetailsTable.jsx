import React, { useState, useMemo } from 'react';
import { Search, Filter, ArrowUpDown, ArrowUp, ArrowDown, Crosshair, Check, X, HelpCircle, ShieldCheck } from 'lucide-react';

export default function ParticleDetailsTable({
  detections = [],
  selectedId = null,
  onSelectDetection,
  calibrationAvailable = false,
  unit = 'px',
  reviewDecisions = {},
  onReviewDecision,
}) {
  const [search, setSearch] = useState('');
  const [classFilter, setClassFilter] = useState('all'); // 'all', 'Fragment', 'Fiber'
  const [reviewFilter, setReviewFilter] = useState('all'); // 'all', 'accepted', 'rejected', 'needs_review', 'unreviewed'
  const [sortField, setSortField] = useState('confidence');
  const [sortOrder, setSortOrder] = useState('desc'); // 'asc', 'desc'

  const handleSort = (field) => {
    if (sortField === field) {
      setSortOrder(sortOrder === 'asc' ? 'desc' : 'asc');
    } else {
      setSortField(field);
      setSortOrder('desc');
    }
  };

  // Review Summary Counts
  const reviewCounts = useMemo(() => {
    let accepted = 0;
    let rejected = 0;
    let needsReview = 0;
    let unreviewed = 0;

    detections.forEach((d) => {
      const status = reviewDecisions[String(d.id)]?.status || d.review_status || 'unreviewed';
      if (status === 'accepted') accepted++;
      else if (status === 'rejected') rejected++;
      else if (status === 'needs_review') needsReview++;
      else unreviewed++;
    });

    return { accepted, rejected, needsReview, unreviewed };
  }, [detections, reviewDecisions]);

  const filteredAndSorted = useMemo(() => {
    return detections
      .filter((det) => {
        // Class filter
        if (classFilter !== 'all') {
          if (!det.class_name.toLowerCase().includes(classFilter.toLowerCase())) {
            return false;
          }
        }
        // Review filter
        const revStatus = reviewDecisions[String(det.id)]?.status || det.review_status || 'unreviewed';
        if (reviewFilter !== 'all') {
          if (revStatus !== reviewFilter) return false;
        }
        // Search filter (id or class_name)
        if (search.trim()) {
          const query = search.toLowerCase();
          const matchesId = String(det.id).includes(query);
          const matchesClass = det.class_name.toLowerCase().includes(query);
          return matchesId || matchesClass;
        }
        return true;
      })
      .sort((a, b) => {
        let valA, valB;
        if (sortField === 'id') {
          valA = a.id;
          valB = b.id;
        } else if (sortField === 'confidence') {
          valA = a.confidence;
          valB = b.confidence;
        } else if (sortField === 'class_name') {
          valA = a.class_name;
          valB = b.class_name;
        } else if (sortField === 'area') {
          valA = a.area_px2;
          valB = b.area_px2;
        } else if (sortField === 'aspect_ratio') {
          valA = a.aspect_ratio;
          valB = b.aspect_ratio;
        } else {
          valA = a.id;
          valB = b.id;
        }

        if (valA < valB) return sortOrder === 'asc' ? -1 : 1;
        if (valA > valB) return sortOrder === 'asc' ? 1 : -1;
        return 0;
      });
  }, [detections, classFilter, reviewFilter, search, sortField, sortOrder, reviewDecisions]);

  const renderSortIcon = (field) => {
    if (sortField !== field) {
      return <ArrowUpDown className="w-3 h-3 text-slate-400 opacity-60 ml-1 inline" />;
    }
    return sortOrder === 'asc' ? (
      <ArrowUp className="w-3 h-3 text-sky-600 font-bold ml-1 inline" />
    ) : (
      <ArrowDown className="w-3 h-3 text-sky-600 font-bold ml-1 inline" />
    );
  };

  return (
    <div className="bg-white border border-slate-200 rounded-2xl p-5 shadow-sm space-y-4">
      {/* Header and Verification Summary */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3 pb-3 border-b border-slate-100">
        <div>
          <h3 className="text-sm font-bold text-slate-900 flex items-center gap-2">
            <span>Morphological Measurements & Human Verification</span>
            <span className="text-xs px-2 py-0.5 rounded-full bg-slate-100 text-slate-700 font-mono font-semibold">
              {filteredAndSorted.length} of {detections.length}
            </span>
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            Original AI bounding boxes are immutable. Reviewers can accept, reject, or flag detections for expert audit.
          </p>
        </div>

        {/* Verification Status Pill Counters */}
        <div className="flex items-center gap-1.5 text-xs font-semibold">
          <span className="px-2 py-1 rounded-lg bg-emerald-50 text-emerald-800 border border-emerald-200 flex items-center gap-1">
            <Check className="w-3 h-3 text-emerald-600" />
            <span>Accepted: {reviewCounts.accepted}</span>
          </span>
          <span className="px-2 py-1 rounded-lg bg-rose-50 text-rose-800 border border-rose-200 flex items-center gap-1">
            <X className="w-3 h-3 text-rose-600" />
            <span>Rejected: {reviewCounts.rejected}</span>
          </span>
          <span className="px-2 py-1 rounded-lg bg-amber-50 text-amber-800 border border-amber-200 flex items-center gap-1">
            <HelpCircle className="w-3 h-3 text-amber-600" />
            <span>Review: {reviewCounts.needsReview}</span>
          </span>
          <span className="px-2 py-1 rounded-lg bg-slate-100 text-slate-600">
            Pending: {reviewCounts.unreviewed}
          </span>
        </div>
      </div>

      {/* Filter Badges & Search */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        {/* Class Filter Buttons */}
        <div className="flex items-center gap-2">
          <div className="inline-flex rounded-lg border border-slate-200 p-0.5 bg-slate-50 text-xs">
            <button
              onClick={() => setClassFilter('all')}
              className={`px-2.5 py-1 rounded-md font-medium transition-colors ${
                classFilter === 'all'
                  ? 'bg-white shadow-xs text-slate-900 font-semibold'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              All Types
            </button>
            <button
              onClick={() => setClassFilter('Fragment')}
              className={`px-2.5 py-1 rounded-md font-medium transition-colors ${
                classFilter === 'Fragment'
                  ? 'bg-cyan-50 text-cyan-800 border border-cyan-200 font-semibold'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Fragments
            </button>
            <button
              onClick={() => setClassFilter('Fiber')}
              className={`px-2.5 py-1 rounded-md font-medium transition-colors ${
                classFilter === 'Fiber'
                  ? 'bg-fuchsia-50 text-fuchsia-800 border border-fuchsia-200 font-semibold'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Fibers
            </button>
          </div>

          {/* Review Filter Dropdown */}
          <select
            value={reviewFilter}
            onChange={(e) => setReviewFilter(e.target.value)}
            className="px-2 py-1 bg-slate-50 border border-slate-200 rounded-lg text-xs text-slate-700"
          >
            <option value="all">All Reviews</option>
            <option value="accepted">Accepted Only</option>
            <option value="rejected">Rejected Only</option>
            <option value="needs_review">Needs Review Only</option>
            <option value="unreviewed">Unreviewed Only</option>
          </select>
        </div>

        {/* Search Input */}
        <div className="relative">
          <Search className="w-3.5 h-3.5 absolute left-2.5 top-1/2 -translate-y-1/2 text-slate-400" />
          <input
            type="text"
            placeholder="Search ID/Class..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="pl-8 pr-3 py-1 bg-slate-50 border border-slate-200 rounded-lg text-xs text-slate-800 placeholder-slate-400 focus:outline-none focus:ring-1 focus:ring-sky-500 w-36 sm:w-44"
          />
        </div>
      </div>

      {/* Table Area */}
      <div className="overflow-x-auto max-h-[400px] overflow-y-auto rounded-xl border border-slate-100">
        <table className="w-full text-left text-xs">
          <thead className="bg-slate-50 text-slate-600 font-semibold sticky top-0 z-10 border-b border-slate-200">
            <tr>
              <th
                onClick={() => handleSort('id')}
                className="py-2.5 px-3 cursor-pointer hover:bg-slate-100 transition-colors w-14"
              >
                ID {renderSortIcon('id')}
              </th>
              <th
                onClick={() => handleSort('class_name')}
                className="py-2.5 px-3 cursor-pointer hover:bg-slate-100 transition-colors"
              >
                Class {renderSortIcon('class_name')}
              </th>
              <th
                onClick={() => handleSort('confidence')}
                className="py-2.5 px-3 cursor-pointer hover:bg-slate-100 transition-colors"
              >
                Confidence {renderSortIcon('confidence')}
              </th>
              <th className="py-2.5 px-3">
                Dimensions ({calibrationAvailable ? 'px / µm' : 'px'})
              </th>
              <th
                onClick={() => handleSort('area')}
                className="py-2.5 px-3 cursor-pointer hover:bg-slate-100 transition-colors"
              >
                Bounding Envelope Area {renderSortIcon('area')}
              </th>
              <th
                onClick={() => handleSort('aspect_ratio')}
                className="py-2.5 px-3 cursor-pointer hover:bg-slate-100 transition-colors"
              >
                Aspect Ratio {renderSortIcon('aspect_ratio')}
              </th>
              <th className="py-2.5 px-3 text-center">Review Decision</th>
              <th className="py-2.5 px-3 text-center">Focus</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {filteredAndSorted.length > 0 ? (
              filteredAndSorted.map((det) => {
                const isSelected = det.id === selectedId;
                const isFragment = det.class_id === 0 || det.class_name.toLowerCase().includes('fragment');
                const revData = reviewDecisions[String(det.id)];
                const status = revData?.status || det.review_status || 'unreviewed';

                return (
                  <tr
                    key={det.id}
                    onClick={() => onSelectDetection && onSelectDetection(det.id)}
                    className={`cursor-pointer transition-colors ${
                      isSelected
                        ? 'bg-amber-50/80 font-semibold text-slate-900 border-l-4 border-l-amber-500'
                        : 'hover:bg-slate-50/80 text-slate-700'
                    }`}
                  >
                    <td className="py-2.5 px-3 font-mono font-bold text-slate-800">
                      #{det.id}
                    </td>
                    <td className="py-2.5 px-3">
                      <span
                        className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-md font-semibold text-[11px] ${
                          isFragment
                            ? 'bg-cyan-50 text-cyan-800 border border-cyan-200'
                            : 'bg-fuchsia-50 text-fuchsia-800 border border-fuchsia-200'
                        }`}
                      >
                        <span
                          className={`w-1.5 h-1.5 rounded-full ${
                            isFragment ? 'bg-cyan-500' : 'bg-fuchsia-500'
                          }`}
                        />
                        {det.class_name}
                      </span>
                    </td>
                    <td className="py-2.5 px-3 font-mono">
                      {(det.confidence * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-3 font-mono">
                      <div>
                        {det.width_px} × {det.height_px} px
                      </div>
                      {det.calibrated_dimensions && (
                        <div className="text-[11px] text-teal-700 font-semibold">
                          {det.calibrated_dimensions.width_um} × {det.calibrated_dimensions.height_um} µm
                        </div>
                      )}
                    </td>
                    <td className="py-2.5 px-3 font-mono">
                      <div>{det.area_px2.toLocaleString()} px²</div>
                      {det.calibrated_dimensions && (
                        <div className="text-[11px] text-teal-700 font-semibold">
                          {det.calibrated_dimensions.area_um2.toLocaleString()} µm²
                        </div>
                      )}
                    </td>
                    <td className="py-2.5 px-3 font-mono">
                      {det.aspect_ratio.toFixed(2)}
                    </td>
                    
                    {/* Human Verification Action Buttons */}
                    <td className="py-2.5 px-3 text-center">
                      <div className="inline-flex items-center gap-1" onClick={(e) => e.stopPropagation()}>
                        <button
                          onClick={() => onReviewDecision && onReviewDecision(det.id, 'accepted')}
                          title="Accept (Verified particle)"
                          className={`p-1 rounded-md transition-colors ${
                            status === 'accepted'
                              ? 'bg-emerald-600 text-white font-bold'
                              : 'text-slate-400 hover:text-emerald-700 hover:bg-emerald-50'
                          }`}
                        >
                          <Check className="w-3.5 h-3.5" />
                        </button>
                        <button
                          onClick={() => onReviewDecision && onReviewDecision(det.id, 'rejected')}
                          title="Reject (False positive)"
                          className={`p-1 rounded-md transition-colors ${
                            status === 'rejected'
                              ? 'bg-rose-600 text-white font-bold'
                              : 'text-slate-400 hover:text-rose-700 hover:bg-rose-50'
                          }`}
                        >
                          <X className="w-3.5 h-3.5" />
                        </button>
                        <button
                          onClick={() => onReviewDecision && onReviewDecision(det.id, 'needs_review')}
                          title="Flag for second review"
                          className={`p-1 rounded-md transition-colors ${
                            status === 'needs_review'
                              ? 'bg-amber-500 text-white font-bold'
                              : 'text-slate-400 hover:text-amber-700 hover:bg-amber-50'
                          }`}
                        >
                          <HelpCircle className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </td>

                    <td className="py-2.5 px-3 text-center">
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          if (onSelectDetection) onSelectDetection(det.id);
                        }}
                        className={`p-1 rounded-md transition-colors ${
                          isSelected
                            ? 'bg-amber-100 text-amber-800 font-bold'
                            : 'text-slate-400 hover:text-sky-600 hover:bg-slate-100'
                        }`}
                        title="Highlight on canvas"
                      >
                        <Crosshair className="w-3.5 h-3.5" />
                      </button>
                    </td>
                  </tr>
                );
              })
            ) : (
              <tr>
                <td colSpan={8} className="py-8 text-center text-slate-400">
                  No particles match the current filter criteria.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
