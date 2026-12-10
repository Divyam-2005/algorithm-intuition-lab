import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowDownRight,
  Move,
  PlusCircle,
  RefreshCw,
  RotateCcw,
  ScatterChart,
} from 'lucide-react';
import { reportLabMetrics } from '../challenges/challengeBus';
import {
  DataImportModal,
  SidebarDataImportBar,
  useLabImportModalState,
  type DataImportApplyPayload,
} from '../components/DataImportModal';
import { MatrixPastePopover } from '../components/MatrixPastePopover';
import { useSimulationLoop, type FpsTarget, type TelemetrySnapshot } from '../engine/simulationLoop';
import { getCanvasTheme } from '../utils/canvasTheme';
import {
  drawScientificGrid,
  screenToWorld,
  useHiDPICanvas,
  useSpacePanKey,
  useViewportPanZoom,
  worldToScreen,
  type Viewport2D,
} from '../utils/canvasViewport';
import { clamp, formatNum } from '../utils/safeMath';
import type { PcaPresetId } from '../utils/urlState';

export interface PcaLabProps {
  fpsTarget: FpsTarget;
  isPlaying: boolean;
  speed: number;
  stepSignal: number;
  resetSignal: number;
  preset: PcaPresetId;
  onPresetChange: (p: PcaPresetId) => void;
  showProjections: boolean;
  onShowProjectionsChange: (v: boolean) => void;
  onTelemetry: (t: TelemetrySnapshot) => void;
}

interface PcaPoint {
  x: number;
  y: number;
}

interface PcaStats {
  meanX: number;
  meanY: number;
  sxx: number;
  sxy: number;
  syy: number;
  lambda1: number;
  lambda2: number;
  pc1: [number, number];
  pc2: [number, number];
  varRatio1: number;
  varRatio2: number;
  reconMse: number;
}

const DEFAULT_VP: Viewport2D = { centerX: 0, centerY: 0, scale: 85 };

function gaussRand(): number {
  const u1 = Math.max(1e-7, Math.random());
  const u2 = Math.random();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function generatePcaData(preset: PcaPresetId, corrOverride?: number): PcaPoint[] {
  const pts: PcaPoint[] = [];
  const n = 56;
  const rho =
    corrOverride !== undefined
      ? corrOverride
      : preset === 'correlated'
      ? 0.88
      : preset === 'negative'
      ? -0.85
      : preset === 'isotropic'
      ? 0.05
      : 0.78;

  const angle = rho >= 0 ? 0.58 : -0.62;
  const sx = preset === 'isotropic' ? 1.15 : 1.75;
  const sy = preset === 'isotropic' ? 1.05 : 1.75 * Math.sqrt(Math.max(0.04, 1 - rho * rho)) * 0.65;
  const ca = Math.cos(angle);
  const sa = Math.sin(angle);

  for (let i = 0; i < n; i++) {
    const u = gaussRand() * sx;
    const v = gaussRand() * sy;
    pts.push({
      x: u * ca - v * sa,
      y: u * sa + v * ca,
    });
  }

  if (preset === 'outlier') {
    pts.push({ x: -2.4, y: 2.8 });
    pts.push({ x: 2.7, y: -2.5 });
  }
  return pts;
}

function computePca(pts: PcaPoint[]): PcaStats {
  const n = pts.length;
  if (n < 2) {
    return {
      meanX: pts[0]?.x ?? 0,
      meanY: pts[0]?.y ?? 0,
      sxx: 0,
      sxy: 0,
      syy: 0,
      lambda1: 0,
      lambda2: 0,
      pc1: [1, 0],
      pc2: [0, 1],
      varRatio1: 1,
      varRatio2: 0,
      reconMse: 0,
    };
  }

  let mx = 0;
  let my = 0;
  for (let i = 0; i < n; i++) {
    mx += pts[i]!.x;
    my += pts[i]!.y;
  }
  mx /= n;
  my /= n;

  let sxx = 0;
  let sxy = 0;
  let syy = 0;
  for (let i = 0; i < n; i++) {
    const dx = pts[i]!.x - mx;
    const dy = pts[i]!.y - my;
    sxx += dx * dx;
    sxy += dx * dy;
    syy += dy * dy;
  }
  const denom = Math.max(1, n - 1);
  sxx /= denom;
  sxy /= denom;
  syy /= denom;

  const tr = sxx + syy;
  const det = sxx * syy - sxy * sxy;
  const disc = Math.sqrt(Math.max(0, tr * tr - 4 * det));
  const lambda1 = Math.max(0, (tr + disc) * 0.5);
  const lambda2 = Math.max(0, (tr - disc) * 0.5);

  let vx = 1;
  let vy = 0;
  if (Math.abs(sxy) > 1e-8) {
    vx = lambda1 - syy;
    vy = sxy;
    const len = Math.hypot(vx, vy);
    if (len > 1e-8) {
      vx /= len;
      vy /= len;
    } else {
      vx = 1;
      vy = 0;
    }
  } else if (syy > sxx) {
    vx = 0;
    vy = 1;
  }
  const pc1: [number, number] = [vx, vy];
  const pc2: [number, number] = [-vy, vx];

  const totalVar = Math.max(1e-8, lambda1 + lambda2);
  const varRatio1 = lambda1 / totalVar;
  const varRatio2 = lambda2 / totalVar;

  // Reconstruction MSE when projecting onto 1D PC1
  let errSum = 0;
  for (let i = 0; i < n; i++) {
    const dx = pts[i]!.x - mx;
    const dy = pts[i]!.y - my;
    const proj2 = dx * pc2[0] + dy * pc2[1];
    errSum += proj2 * proj2;
  }

  return {
    meanX: mx,
    meanY: my,
    sxx,
    sxy,
    syy,
    lambda1,
    lambda2,
    pc1,
    pc2,
    varRatio1,
    varRatio2,
    reconMse: errSum / n,
  };
}

function drawArrow(
  ctx: CanvasRenderingContext2D,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  color: string,
  width = 2.8
) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  if (Math.hypot(dx, dy) < 2) return;
  const ang = Math.atan2(dy, dx);
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = width;
  ctx.lineCap = 'round';
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - 9 * Math.cos(ang - 0.38), y2 - 9 * Math.sin(ang - 0.38));
  ctx.lineTo(x2 - 9 * Math.cos(ang + 0.38), y2 - 9 * Math.sin(ang + 0.38));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

export const PcaLab: React.FC<PcaLabProps> = ({
  fpsTarget,
  isPlaying,
  speed,
  stepSignal,
  resetSignal,
  preset,
  onPresetChange,
  showProjections,
  onShowProjectionsChange,
  onTelemetry,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const size = useHiDPICanvas(canvasRef);
  const spaceDown = useSpacePanKey();
  const { viewportRef, version: vpVersion, resetView, zoomAt, panByPixels, bindTouchGestures } =
    useViewportPanZoom(DEFAULT_VP);

  const [toolMode, setToolMode] = useState<'edit' | 'pan'>('edit');
  const [corrSlider, setCorrSlider] = useState(0.85);
  const [showErrorSegs, setShowErrorSegs] = useState(true);

  const pointsRef = useRef<PcaPoint[]>(generatePcaData(preset));
  const [dataVer, setDataVer] = useState(1);
  const {
    importOpen,
    setImportOpen,
    droppedDataset,
    activeImportName,
    setActiveImportName,
    importedCount,
    setImportedCount,
  } = useLabImportModalState();
  const isImportedRef = useRef(false);

  const regenerate = useCallback(
    (p: PcaPresetId, corr?: number) => {
      isImportedRef.current = false;
      setActiveImportName(null);
      pointsRef.current = generatePcaData(p, corr);
      setDataVer((v) => v + 1);
    },
    [setActiveImportName]
  );

  const handleApplyImport = useCallback(
    (payload: DataImportApplyPayload) => {
      const pts = payload.points2D ?? [];
      if (pts.length < 3) return;
      isImportedRef.current = true;
      pointsRef.current = pts.map((pt) => ({ x: pt.x, y: pt.y }));
      setActiveImportName(payload.datasetName);
      setImportedCount(pts.length);
      setDataVer((v) => v + 1);
    },
    [setActiveImportName, setImportedCount]
  );

  const handleApplyPastedMatrix = useCallback(
    (pts: Array<{ x: number; y: number }>, label: string) => {
      if (pts.length < 2) return;
      isImportedRef.current = true;
      pointsRef.current = pts;
      setActiveImportName(label);
      setImportedCount(pts.length);
      setDataVer((v) => v + 1);
    },
    [setActiveImportName, setImportedCount]
  );

  useEffect(() => {
    if (isImportedRef.current) return;
    regenerate(preset);
    setCorrSlider(
      preset === 'correlated'
        ? 0.88
        : preset === 'negative'
        ? -0.85
        : preset === 'isotropic'
        ? 0.05
        : 0.78
    );
  }, [preset, regenerate]);

  const lastResetRef = useRef(resetSignal);
  useEffect(() => {
    if (resetSignal !== lastResetRef.current) {
      lastResetRef.current = resetSignal;
      regenerate(preset);
      resetView();
    }
  }, [resetSignal, preset, regenerate, resetView]);

  const pcaStats = useMemo(() => computePca(pointsRef.current), [dataVer]);

  useEffect(() => {
    reportLabMetrics(6, {
      varRatio1: pcaStats.varRatio1,
      varRatio2: pcaStats.varRatio2,
      reconMse: pcaStats.reconMse,
      lambda1: pcaStats.lambda1,
      pointCount: pointsRef.current.length,
    });
  }, [pcaStats]);

  const handleRender = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const { width, height, dpr } = size;
    const vp = viewportRef.current;
    const theme = getCanvasTheme();
    const pts = pointsRef.current;
    const st = computePca(pts);

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = theme.bg;
    ctx.fillRect(0, 0, width, height);

    drawScientificGrid(ctx, width, height, vp);

    const meanSp = worldToScreen(st.meanX, st.meanY, vp, width, height);

    // 1. PC1 1D Subspace Line
    const span = 24;
    const p1A = worldToScreen(
      st.meanX - st.pc1[0] * span,
      st.meanY - st.pc1[1] * span,
      vp,
      width,
      height
    );
    const p1B = worldToScreen(
      st.meanX + st.pc1[0] * span,
      st.meanY + st.pc1[1] * span,
      vp,
      width,
      height
    );
    ctx.save();
    ctx.strokeStyle = 'rgba(34, 211, 238, 0.38)';
    ctx.lineWidth = 1.6;
    ctx.setLineDash([7, 5]);
    ctx.beginPath();
    ctx.moveTo(p1A.sx, p1A.sy);
    ctx.lineTo(p1B.sx, p1B.sy);
    ctx.stroke();
    ctx.restore();

    // 2. Orthogonal projection drop-lines & reconstruction error segments
    if (showProjections) {
      for (let i = 0; i < pts.length; i++) {
        const pt = pts[i]!;
        const dx = pt.x - st.meanX;
        const dy = pt.y - st.meanY;
        const score1 = dx * st.pc1[0] + dy * st.pc1[1];
        const projX = st.meanX + score1 * st.pc1[0];
        const projY = st.meanY + score1 * st.pc1[1];

        const pSp = worldToScreen(pt.x, pt.y, vp, width, height);
        const qSp = worldToScreen(projX, projY, vp, width, height);

        if (showErrorSegs) {
          ctx.save();
          ctx.strokeStyle = 'rgba(251, 113, 133, 0.55)';
          ctx.lineWidth = 1.2;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(pSp.sx, pSp.sy);
          ctx.lineTo(qSp.sx, qSp.sy);
          ctx.stroke();
          ctx.restore();
        }

        // Projected 1D point on PC1 axis
        ctx.save();
        ctx.fillStyle = '#fbbf24';
        ctx.beginPath();
        ctx.arc(qSp.sx, qSp.sy, 3.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
    }

    // 3. Scatter data points (draggable)
    for (let i = 0; i < pts.length; i++) {
      const pt = pts[i]!;
      const sp = worldToScreen(pt.x, pt.y, vp, width, height);
      ctx.save();
      ctx.fillStyle = theme.curvePrimary;
      ctx.strokeStyle = theme.pointStroke;
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.arc(sp.sx, sp.sy, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    // 4. Principal Component Vectors (scaled by 2 * sqrt(lambda))
    const s1 = Math.max(0.35, Math.sqrt(st.lambda1) * 1.6);
    const s2 = Math.max(0.25, Math.sqrt(st.lambda2) * 1.6);
    const tip1 = worldToScreen(
      st.meanX + st.pc1[0] * s1,
      st.meanY + st.pc1[1] * s1,
      vp,
      width,
      height
    );
    const tip2 = worldToScreen(
      st.meanX + st.pc2[0] * s2,
      st.meanY + st.pc2[1] * s2,
      vp,
      width,
      height
    );

    drawArrow(ctx, meanSp.sx, meanSp.sy, tip1.sx, tip1.sy, theme.curvePrimary, 3.0);
    drawArrow(ctx, meanSp.sx, meanSp.sy, tip2.sx, tip2.sy, theme.curveQuaternary, 2.6);

    ctx.save();
    ctx.font = 'bold 11px ui-monospace, monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    ctx.fillStyle = theme.curvePrimary;
    ctx.fillText(`PC₁ (${(st.varRatio1 * 100).toFixed(1)}%)`, tip1.sx + 8, tip1.sy - 6);
    ctx.fillStyle = theme.curveQuaternary;
    ctx.fillText(`PC₂ (${(st.varRatio2 * 100).toFixed(1)}%)`, tip2.sx + 8, tip2.sy - 6);
    ctx.restore();

    // Sample Mean marker
    ctx.fillStyle = theme.textPrimary;
    ctx.strokeStyle = theme.pointStroke;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.arc(meanSp.sx, meanSp.sy, 5.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.restore();
  }, [size, viewportRef, vpVersion, showProjections, showErrorSegs]);

  const { stepOnce } = useSimulationLoop({
    fpsTarget,
    isPlaying,
    speed,
    fixedStepSec: 1 / 60,
    onRender: handleRender,
    onTelemetry,
    viewportRef: containerRef,
  });

  const lastStepSignalRef = useRef(stepSignal);
  useEffect(() => {
    if (stepSignal !== lastStepSignalRef.current) {
      lastStepSignalRef.current = stepSignal;
      stepOnce();
    }
  }, [stepSignal, stepOnce]);

  // Drag individual point, click to add point, or pan
  const dragRef = useRef<{ kind: 'none' | 'point' | 'pan'; idx: number }>({
    kind: 'none',
    idx: -1,
  });
  const lastMouseRef = useRef({ x: 0, y: 0 });

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const rect = e.currentTarget.getBoundingClientRect();
    zoomAt(
      e.clientX - rect.left,
      e.clientY - rect.top,
      size.width,
      size.height,
      e.deltaY < 0 ? 1.12 : 1 / 1.12
    );
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    lastMouseRef.current = { x: sx, y: sy };

    if (e.button === 1 || spaceDown || toolMode === 'pan') {
      dragRef.current = { kind: 'pan', idx: -1 };
      return;
    }

    const vp = viewportRef.current;
    const pts = pointsRef.current;
    let bestIdx = -1;
    let bestD = 15;
    for (let i = 0; i < pts.length; i++) {
      const sp = worldToScreen(pts[i]!.x, pts[i]!.y, vp, size.width, size.height);
      const d = Math.hypot(sx - sp.sx, sy - sp.sy);
      if (d < bestD) {
        bestD = d;
        bestIdx = i;
      }
    }

    if (bestIdx !== -1) {
      dragRef.current = { kind: 'point', idx: bestIdx };
      return;
    }

    // Add new point and drag it
    const { wx, wy } = screenToWorld(sx, sy, vp, size.width, size.height);
    pointsRef.current.push({ x: wx, y: wy });
    dragRef.current = { kind: 'point', idx: pointsRef.current.length - 1 };
    setDataVer((v) => v + 1);
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const dx = sx - lastMouseRef.current.x;
    const dy = sy - lastMouseRef.current.y;
    lastMouseRef.current = { x: sx, y: sy };

    if (dragRef.current.kind === 'point') {
      const pt = pointsRef.current[dragRef.current.idx];
      if (pt) {
        const { wx, wy } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
        pt.x = clamp(wx, -10, 10);
        pt.y = clamp(wy, -10, 10);
        setDataVer((v) => v + 1);
      }
    } else if (dragRef.current.kind === 'pan') {
      panByPixels(dx, dy);
    }
  };

  const handleMouseUp = () => {
    dragRef.current = { kind: 'none', idx: -1 };
  };

  return (
    <div className="flex flex-col lg:flex-row w-full h-full overflow-hidden bg-[#090D16]">
      {/* Left Sidebar */}
      <aside className="w-full lg:w-[360px] shrink-0 bg-[#111827] border-b lg:border-b-0 lg:border-r border-[#1F2937] flex flex-col max-h-[46vh] lg:max-h-full overflow-y-auto">
        <SidebarDataImportBar
          activeImportName={activeImportName}
          rowCount={importedCount}
          onOpenImport={() => setImportOpen(true)}
          onRestoreSynthetic={() => regenerate(preset, corrSlider)}
        />

        <div className="p-3.5 border-b border-[#1F2937] space-y-3">
          <div className="flex items-center justify-between gap-1.5">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
              <ScatterChart className="w-3.5 h-3.5 text-cyan-400" />
              PCA Scatter
            </span>
            <div className="flex items-center gap-1.5">
              <MatrixPastePopover mode="pca" onApplyPoints={handleApplyPastedMatrix} />
              <button
                type="button"
                onClick={() => regenerate(preset, corrSlider)}
                className="inline-flex items-center gap-1 text-[11px] text-cyan-400 hover:text-cyan-300"
              >
                <RefreshCw className="w-3 h-3" /> Resample
              </button>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            {([
              { id: 'correlated', label: 'Positive Corr' },
              { id: 'negative', label: 'Negative Skew' },
              { id: 'isotropic', label: 'Isotropic Cloud' },
              { id: 'outlier', label: 'Outlier Pull' },
            ] as Array<{ id: PcaPresetId; label: string }>).map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => onPresetChange(p.id)}
                className={`py-1.5 px-2 rounded-lg text-xs font-medium border ${
                  preset === p.id
                    ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/45'
                    : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-300">Correlation (ρ)</span>
              <span className="font-mono text-cyan-300 tabular-nums">{corrSlider.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={-0.96}
              max={0.96}
              step={0.02}
              value={corrSlider}
              onChange={(e) => {
                const v = Number(e.target.value);
                setCorrSlider(v);
                regenerate(preset, v);
              }}
              className="w-full"
            />
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              onClick={() => setToolMode('edit')}
              className={`inline-flex items-center justify-center gap-1.5 py-1.5 rounded-lg text-xs font-medium border ${
                toolMode === 'edit'
                  ? 'bg-cyan-500/20 text-cyan-200 border-cyan-400/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              <PlusCircle className="w-3.5 h-3.5" /> Add / Drag Pts
            </button>
            <button
              type="button"
              onClick={() => setToolMode('pan')}
              className={`inline-flex items-center justify-center gap-1.5 py-1.5 rounded-lg text-xs font-medium border ${
                toolMode === 'pan'
                  ? 'bg-slate-700/40 text-white border-slate-400/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              <Move className="w-3.5 h-3.5" /> Pan View
            </button>
          </div>
        </div>

        {/* Projection Overlays */}
        <div className="p-3.5 border-b border-[#1F2937] space-y-2">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
            <ArrowDownRight className="w-3.5 h-3.5 text-amber-400" />
            1D Subspace Projection
          </div>
          <div className="flex flex-col gap-2 text-xs">
            <label className="inline-flex items-center gap-2 text-slate-200 cursor-pointer">
              <input
                type="checkbox"
                checked={showProjections}
                onChange={(e) => onShowProjectionsChange(e.target.checked)}
                className="rounded border-slate-600 bg-slate-800 text-cyan-500"
              />
              Show Orthogonal Projections onto PC₁
            </label>
            <label className="inline-flex items-center gap-2 text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={showErrorSegs}
                disabled={!showProjections}
                onChange={(e) => setShowErrorSegs(e.target.checked)}
                className="rounded border-slate-600 bg-slate-800 text-rose-500"
              />
              Highlight Reconstruction Error Segments
            </label>
          </div>
        </div>

        {/* Variance Explained Bar & Covariance Matrix */}
        <div className="p-3.5 space-y-3">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            % Variance Explained
          </div>

          <div className="space-y-1.5">
            <div className="flex justify-between text-xs font-mono tabular-nums">
              <span className="text-cyan-300">PC₁: {(pcaStats.varRatio1 * 100).toFixed(1)}%</span>
              <span className="text-purple-300">PC₂: {(pcaStats.varRatio2 * 100).toFixed(1)}%</span>
            </div>
            <div className="w-full h-3.5 rounded-full overflow-hidden bg-[#090D16] border border-[#1F2937] flex">
              <div
                className="h-full bg-gradient-to-r from-cyan-500 to-sky-400 transition-all duration-150"
                style={{ width: `${(pcaStats.varRatio1 * 100).toFixed(1)}%` }}
              />
              <div
                className="h-full bg-gradient-to-r from-purple-500 to-fuchsia-400 transition-all duration-150"
                style={{ width: `${(pcaStats.varRatio2 * 100).toFixed(1)}%` }}
              />
            </div>
          </div>

          <div className="p-2.5 rounded-lg bg-[#0D1320] border border-[#1F2937] space-y-1.5">
            <div className="text-[10px] uppercase tracking-wider text-slate-400 font-semibold">
              Sample Covariance Matrix Σ
            </div>
            <div className="grid grid-cols-2 gap-1.5 font-mono text-xs text-center tabular-nums">
              <div className="p-1.5 rounded bg-[#090D16] text-cyan-200">
                {formatNum(pcaStats.sxx, 3)}
              </div>
              <div className="p-1.5 rounded bg-[#090D16] text-slate-300">
                {formatNum(pcaStats.sxy, 3)}
              </div>
              <div className="p-1.5 rounded bg-[#090D16] text-slate-300">
                {formatNum(pcaStats.sxy, 3)}
              </div>
              <div className="p-1.5 rounded bg-[#090D16] text-purple-200">
                {formatNum(pcaStats.syy, 3)}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-2 text-xs font-mono tabular-nums">
            <div className="p-2 rounded-lg bg-[#0D1320] border border-[#1F2937]">
              <div className="text-[10px] text-slate-400">λ₁ / λ₂</div>
              <div className="text-cyan-300 mt-0.5">
                {formatNum(pcaStats.lambda1, 2)} / {formatNum(pcaStats.lambda2, 2)}
              </div>
            </div>
            <div className="p-2 rounded-lg bg-[#0D1320] border border-[#1F2937]">
              <div className="text-[10px] text-slate-400">1D Recon MSE</div>
              <div className="text-rose-300 mt-0.5">{formatNum(pcaStats.reconMse, 3)}</div>
            </div>
          </div>
        </div>
      </aside>

      {/* Canvas Stage */}
      <div ref={containerRef} className="relative flex-1 h-full min-h-[340px] bg-[#090D16] overflow-hidden">
        <canvas
          ref={canvasRef}
          onWheel={handleWheel}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onMouseLeave={handleMouseUp}
          {...bindTouchGestures(size, {
            onStart: (sx, sy, hitRadius) => {
              if (toolMode === 'pan') return false;
              const vp = viewportRef.current;
              const pts = pointsRef.current;
              let bestIdx = -1;
              let bestD = hitRadius;
              for (let i = 0; i < pts.length; i++) {
                const sp = worldToScreen(pts[i]!.x, pts[i]!.y, vp, size.width, size.height);
                const d = Math.hypot(sx - sp.sx, sy - sp.sy);
                if (d < bestD) {
                  bestD = d;
                  bestIdx = i;
                }
              }
              if (bestIdx !== -1) {
                dragRef.current = { kind: 'point', idx: bestIdx };
                return true;
              }
              return false;
            },
            onMove: (sx, sy) => {
              if (dragRef.current.kind === 'point') {
                const pt = pointsRef.current[dragRef.current.idx];
                if (pt) {
                  const { wx, wy } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
                  pt.x = clamp(wx, -10, 10);
                  pt.y = clamp(wy, -10, 10);
                  setDataVer((v) => v + 1);
                }
              }
            },
            onEnd: () => {
              dragRef.current = { kind: 'none', idx: -1 };
            },
            onCancel: () => {
              dragRef.current = { kind: 'none', idx: -1 };
            },
          })}
          className={`w-full h-full block ${
            spaceDown || toolMode === 'pan' ? 'cursor-grab active:cursor-grabbing' : 'cursor-crosshair'
          }`}
        />

        <div className="absolute top-3 right-3 flex items-center gap-2">
          <button
            type="button"
            onClick={resetView}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#111827]/90 hover:bg-[#1E293B] border border-[#263246] text-xs text-slate-200 backdrop-blur-sm shadow-lg"
          >
            <RotateCcw className="w-3.5 h-3.5 text-cyan-400" />
            Reset View
          </button>
        </div>

        <div className="hidden sm:flex absolute bottom-3 right-3 px-2.5 py-1 rounded-md bg-[#111827]/80 border border-[#1F2937] text-[10px] text-slate-400 pointer-events-none">
          Drag any blue dot or click empty space to add &bull; Gold dots = 1D PC₁ projection
        </div>
      </div>

      <DataImportModal
        open={importOpen}
        onClose={() => setImportOpen(false)}
        labTitle="Principal Component Analysis (PCA)"
        schema="xy"
        initialDataset={droppedDataset}
        hasActiveImport={Boolean(activeImportName)}
        onRestoreSynthetic={() => regenerate(preset, corrSlider)}
        onApply={handleApplyImport}
      />
    </div>
  );
};
