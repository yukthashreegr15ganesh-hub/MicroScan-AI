import React, { useState, useRef, useEffect } from 'react';
import { ZoomIn, ZoomOut, Maximize2, RotateCcw, Eye, EyeOff, Tag, MousePointer, Info } from 'lucide-react';

export default function DetectionCanvas({
  imageUrl,
  imageWidth,
  imageHeight,
  detections = [],
  selectedId = null,
  onSelectDetection,
  showFragments = true,
  showFibers = true,
  showLabels = true,
  showBoxes = true,
  calibrationAvailable = false,
  unit = 'px',
}) {
  const containerRef = useRef(null);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isDragging, setIsDragging] = useState(false);
  const [dragStart, setDragStart] = useState({ x: 0, y: 0 });
  const [hoveredDetection, setHoveredDetection] = useState(null);

  // Reset zoom & pan when image changes
  useEffect(() => {
    resetView();
  }, [imageUrl]);

  const handleZoomIn = () => {
    setZoom((prev) => Math.min(prev * 1.25, 8.0));
  };

  const handleZoomOut = () => {
    setZoom((prev) => Math.max(prev / 1.25, 0.25));
  };

  const resetView = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  const fitToScreen = () => {
    if (!containerRef.current || !imageWidth || !imageHeight) return;
    const { clientWidth, clientHeight } = containerRef.current;
    const scaleX = clientWidth / imageWidth;
    const scaleY = clientHeight / imageHeight;
    const fitScale = Math.min(scaleX, scaleY, 1);
    setZoom(fitScale);
    setPan({ x: 0, y: 0 });
  };

  // Mouse wheel zoom
  const handleWheel = (e) => {
    e.preventDefault();
    const zoomFactor = e.deltaY < 0 ? 1.15 : 0.85;
    setZoom((prev) => Math.min(Math.max(prev * zoomFactor, 0.25), 8.0));
  };

  // Dragging / Panning handlers
  const handleMouseDown = (e) => {
    // Left-click pan
    if (e.button === 0) {
      setIsDragging(true);
      setDragStart({ x: e.clientX - pan.x, y: e.clientY - pan.y });
    }
  };

  const handleMouseMove = (e) => {
    if (isDragging) {
      setPan({
        x: e.clientX - dragStart.x,
        y: e.clientY - dragStart.y,
      });
    }
  };

  const handleMouseUp = () => {
    setIsDragging(false);
  };

  // Filter detections based on class toggles
  const filteredDetections = detections.filter((det) => {
    const isFragment = det.class_name.toLowerCase().includes('fragment') || det.class_id === 0;
    const isFiber = det.class_name.toLowerCase().includes('fiber') || det.class_id === 1;
    if (isFragment && !showFragments) return false;
    if (isFiber && !showFibers) return false;
    return true;
  });

  const selectedDetection = detections.find((d) => d.id === selectedId);

  return (
    <div className="relative w-full h-[540px] lg:h-[620px] bg-slate-900 rounded-2xl overflow-hidden border border-slate-700 shadow-inner flex flex-col select-none">
      {/* Top Floating Control Bar */}
      <div className="absolute top-3 left-3 right-3 z-20 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
        {/* Zoom & View Controls */}
        <div className="flex items-center gap-1.5 p-1.5 bg-slate-900/85 backdrop-blur-md rounded-xl border border-slate-700/80 shadow-lg pointer-events-auto">
          <button
            onClick={handleZoomIn}
            title="Zoom In"
            className="p-1.5 text-slate-300 hover:text-white hover:bg-slate-800 rounded-lg transition-colors"
          >
            <ZoomIn className="w-4 h-4" />
          </button>
          <button
            onClick={handleZoomOut}
            title="Zoom Out"
            className="p-1.5 text-slate-300 hover:text-white hover:bg-slate-800 rounded-lg transition-colors"
          >
            <ZoomOut className="w-4 h-4" />
          </button>
          <span className="px-2 text-xs font-mono font-semibold text-sky-400">
            {Math.round(zoom * 100)}%
          </span>
          <div className="h-4 w-px bg-slate-700 mx-0.5" />
          <button
            onClick={fitToScreen}
            title="Fit to Screen"
            className="p-1.5 text-slate-300 hover:text-white hover:bg-slate-800 rounded-lg transition-colors"
          >
            <Maximize2 className="w-4 h-4" />
          </button>
          <button
            onClick={resetView}
            title="Reset View (100%)"
            className="p-1.5 text-slate-300 hover:text-white hover:bg-slate-800 rounded-lg transition-colors"
          >
            <RotateCcw className="w-4 h-4" />
          </button>
        </div>

        {/* Legend & Count Badges */}
        <div className="flex items-center gap-2 p-1.5 bg-slate-900/85 backdrop-blur-md rounded-xl border border-slate-700/80 shadow-lg pointer-events-auto text-xs">
          <div className="flex items-center gap-1.5 px-2 py-0.5 rounded-md bg-cyan-950/80 border border-cyan-500/50 text-cyan-300 font-medium">
            <span className="w-2.5 h-2.5 rounded-sm bg-cyan-400 shadow-[0_0_8px_rgba(34,211,238,0.8)]" />
            <span>Fragment</span>
          </div>
          <div className="flex items-center gap-1.5 px-2 py-0.5 rounded-md bg-fuchsia-950/80 border border-fuchsia-500/50 text-fuchsia-300 font-medium">
            <span className="w-2.5 h-2.5 rounded-sm bg-fuchsia-400 shadow-[0_0_8px_rgba(232,121,249,0.8)]" />
            <span>Fiber</span>
          </div>
          <span className="text-slate-400 font-mono text-[11px] px-1.5">
            {filteredDetections.length} visible
          </span>
        </div>
      </div>

      {/* Main Interactive Canvas Area */}
      <div
        ref={containerRef}
        onWheel={handleWheel}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={handleMouseUp}
        className={`relative flex-1 w-full h-full overflow-hidden flex items-center justify-center ${
          isDragging ? 'cursor-grabbing' : 'cursor-grab'
        }`}
      >
        {imageUrl ? (
          <div
            style={{
              transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
              transformOrigin: 'center center',
              transition: isDragging ? 'none' : 'transform 0.08s ease-out',
            }}
            className="relative inline-block max-w-none"
          >
            {/* Base Microscopy Image */}
            <img
              src={imageUrl}
              alt="Microscopy Specimen"
              style={{
                width: imageWidth ? `${imageWidth}px` : 'auto',
                height: imageHeight ? `${imageHeight}px` : 'auto',
                maxWidth: 'none',
                display: 'block',
              }}
              className="pointer-events-none select-none"
              draggable={false}
            />

            {/* SVG Bounding Boxes Overlay */}
            {showBoxes && imageWidth && imageHeight && (
              <svg
                viewBox={`0 0 ${imageWidth} ${imageHeight}`}
                className="absolute inset-0 w-full h-full pointer-events-auto"
                style={{ width: `${imageWidth}px`, height: `${imageHeight}px` }}
              >
                <defs>
                  {/* Cyan Glow for Fragment */}
                  <filter id="cyanGlow" x="-20%" y="-20%" width="140%" height="140%">
                    <feDropShadow dx="0" dy="0" stdDeviation="4" floodColor="#00E5FF" floodOpacity="0.8" />
                  </filter>
                  {/* Magenta Glow for Fiber */}
                  <filter id="magentaGlow" x="-20%" y="-20%" width="140%" height="140%">
                    <feDropShadow dx="0" dy="0" stdDeviation="4" floodColor="#FF00FF" floodOpacity="0.8" />
                  </filter>
                  {/* Amber Glow for Selection */}
                  <filter id="selectionGlow" x="-30%" y="-30%" width="160%" height="160%">
                    <feDropShadow dx="0" dy="0" stdDeviation="8" floodColor="#FBBF24" floodOpacity="1.0" />
                  </filter>
                </defs>

                {filteredDetections.map((det) => {
                  const { x1, y1, x2, y2 } = det.bbox;
                  const boxWidth = Math.max(x2 - x1, 2);
                  const boxHeight = Math.max(y2 - y1, 2);
                  const isSelected = det.id === selectedId;
                  const isHovered = hoveredDetection?.id === det.id;
                  const isFragment = det.class_id === 0 || det.class_name.toLowerCase().includes('fragment');

                  // Style definitions
                  const strokeColor = isSelected
                    ? '#FBBF24'
                    : isFragment
                    ? '#00E5FF'
                    : '#FF00FF';

                  const fillColor = isSelected
                    ? 'rgba(251, 191, 36, 0.30)'
                    : isFragment
                    ? 'rgba(0, 229, 255, 0.16)'
                    : 'rgba(255, 0, 255, 0.16)';

                  const strokeWidth = isSelected ? 4 : isHovered ? 3 : 2;

                  return (
                    <g
                      key={det.id}
                      onClick={(e) => {
                        e.stopPropagation();
                        if (onSelectDetection) onSelectDetection(det.id);
                      }}
                      onMouseEnter={() => setHoveredDetection(det)}
                      onMouseLeave={() => setHoveredDetection(null)}
                      className="cursor-pointer transition-opacity duration-150"
                      style={{
                        opacity: selectedId === null || isSelected ? 1 : 0.65,
                      }}
                    >
                      {/* Bounding Rectangle */}
                      <rect
                        x={x1}
                        y={y1}
                        width={boxWidth}
                        height={boxHeight}
                        fill={fillColor}
                        stroke={strokeColor}
                        strokeWidth={strokeWidth}
                        rx={3}
                        filter={
                          isSelected
                            ? 'url(#selectionGlow)'
                            : isFragment
                            ? 'url(#cyanGlow)'
                            : 'url(#magentaGlow)'
                        }
                      />

                      {/* Text Label Badge */}
                      {showLabels && (
                        <g transform={`translate(${x1}, ${Math.max(y1 - 24, 0)})`}>
                          <rect
                            x={0}
                            y={0}
                            width={isFragment ? 110 : 96}
                            height={22}
                            fill={strokeColor}
                            rx={3}
                          />
                          <text
                            x={6}
                            y={15}
                            fill="#0B132B"
                            fontSize="12"
                            fontFamily="monospace"
                            fontWeight="bold"
                          >
                            {det.class_name} {(det.confidence * 100).toFixed(0)}%
                          </text>
                        </g>
                      )}
                    </g>
                  );
                })}
              </svg>
            )}
          </div>
        ) : (
          <div className="text-center text-slate-500">
            <p className="text-sm font-medium">No microscopy image loaded</p>
          </div>
        )}
      </div>

      {/* Bottom Floating Details Inspector (When particle is selected or hovered) */}
      {(selectedDetection || hoveredDetection) && (
        <div className="absolute bottom-3 left-3 right-3 z-20 pointer-events-none">
          <div className="mx-auto max-w-xl p-3 bg-slate-900/90 backdrop-blur-md rounded-xl border border-slate-700 shadow-2xl pointer-events-auto flex items-center justify-between text-xs text-slate-200">
            {(() => {
              const active = selectedDetection || hoveredDetection;
              const isFrag = active.class_id === 0 || active.class_name.toLowerCase().includes('fragment');
              return (
                <>
                  <div className="flex items-center gap-3">
                    <div
                      className={`w-3.5 h-3.5 rounded-full ${
                        isFrag ? 'bg-cyan-400 shadow-[0_0_8px_#00E5FF]' : 'bg-fuchsia-400 shadow-[0_0_8px_#FF00FF]'
                      }`}
                    />
                    <div>
                      <div className="flex items-center gap-2">
                        <span className="font-bold text-white text-sm">
                          Particle #{active.id} ({active.class_name})
                        </span>
                        <span className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 font-mono text-[11px]">
                          {(active.confidence * 100).toFixed(1)}% conf
                        </span>
                      </div>
                      <div className="text-[11px] text-slate-400 mt-0.5 flex items-center gap-3">
                        <span>
                          Box: {active.width_px} × {active.height_px} px ({active.area_px2.toLocaleString()} px²)
                        </span>
                        <span>Aspect: {active.aspect_ratio.toFixed(2)}</span>
                      </div>
                    </div>
                  </div>

                  {active.calibrated_dimensions ? (
                    <div className="text-right border-l border-slate-700 pl-3">
                      <span className="text-[10px] text-teal-400 font-semibold uppercase tracking-wider block">
                        Calibrated Size
                      </span>
                      <span className="text-xs font-mono font-bold text-white">
                        {active.calibrated_dimensions.width_um} × {active.calibrated_dimensions.height_um} µm
                      </span>
                      <span className="text-[10px] text-slate-400 block font-mono">
                        Area: {active.calibrated_dimensions.area_um2.toLocaleString()} µm²
                      </span>
                    </div>
                  ) : (
                    <div className="text-right border-l border-slate-700 pl-3 text-slate-400 text-[11px]">
                      <span className="text-[10px] text-slate-400 uppercase tracking-wider block">Scale</span>
                      <span>Uncalibrated (px)</span>
                    </div>
                  )}
                </>
              );
            })()}
          </div>
        </div>
      )}
    </div>
  );
}
