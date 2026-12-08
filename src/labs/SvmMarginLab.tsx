import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Maximize2,
  Move,
  PlusCircle,
  RefreshCw,
  RotateCcw,
} from 'lucide-react';
import { reportLabMetrics } from '../challenges/challengeBus';
import {
  DataImportModal,
  SidebarDataImportBar,
  useLabImportModalState,
  type DataImportApplyPayload,
} from '../components/DataImportModal';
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
import type { SvmDatasetId, SvmKernelId } from '../utils/urlState';

export interface SvmMarginLabProps {
  fpsTarget: FpsTarget;
  isPlaying: boolean;
  speed: number;
  stepSignal: number;
  resetSignal: number;
  kernel: SvmKernelId;
  onKernelChange: (k: SvmKernelId) => void;
  costC: number;
  onCostCChange: (c: number) => void;
  gamma: number;
  onGammaChange: (g: number) => void;
  dataset: SvmDatasetId;
  onDatasetChange: (d: SvmDatasetId) => void;
  onTelemetry: (t: TelemetrySnapshot) => void;
}

interface SvmPoint {
  x: number;
  y: number;
  label: 0 | 1; // 0 -> -1, 1 -> +1
}

interface SvmSolution {
  alphas: Float64Array;
  bias: number;
  wx: number;
  wy: number;
  marginWidth: number;
  svCount: number;
  accuracy: number;
}

const DEFAULT_VP: Viewport2D = { centerX: 0, centerY: 0, scale: 95 };

function gaussRand(): number {
  const u1 = Math.max(1e-7, Math.random());
  const u2 = Math.random();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function generateSvmDataset(kind: SvmDatasetId): SvmPoint[] {
  const pts: SvmPoint[] = [];
  if (kind === 'separable') {
    for (let i = 0; i < 28; i++) {
      const lbl: 0 | 1 = i < 14 ? 0 : 1;
      const cx = lbl === 0 ? -1.35 : 1.35;
      const cy = lbl === 0 ? -0.75 : 0.85;
      pts.push({ x: cx + gaussRand() * 0.42, y: cy + gaussRand() * 0.48, label: lbl });
    }
  } else if (kind === 'overlap') {
    for (let i = 0; i < 36; i++) {
      const lbl: 0 | 1 = i < 18 ? 0 : 1;
      const cx = lbl === 0 ? -0.7 : 0.7;
      const cy = lbl === 0 ? -0.4 : 0.4;
      pts.push({ x: cx + gaussRand() * 0.65, y: cy + gaussRand() * 0.65, label: lbl });
    }
  } else {
    for (let i = 0; i < 40; i++) {
      const lbl: 0 | 1 = i < 20 ? 0 : 1;
      const t = ((i % 20) / 20) * Math.PI;
      const x = lbl === 0 ? Math.cos(t) - 0.5 : 1 - Math.cos(t) - 0.5;
      const y = lbl === 0 ? Math.sin(t) - 0.25 : 0.5 - Math.sin(t) - 0.25;
      pts.push({
        x: x * 1.45 + gaussRand() * 0.12,
        y: y * 1.45 + gaussRand() * 0.12,
        label: lbl,
      });
    }
  }
  return pts;
}

function evalSvmKernel(
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  kernel: SvmKernelId,
  gamma: number
): number {
  if (kernel === 'linear') return x1 * x2 + y1 * y2;
  const d2 = (x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2);
  return Math.exp(-gamma * d2);
}

/**
 * Simplified Platt SMO solver for 2D binary SVM in pure TypeScript.
 */
function solveSvmSMO(
  pts: SvmPoint[],
  kernel: SvmKernelId,
  C: number,
  gamma: number
): SvmSolution {
  const N = pts.length;
  const alphas = new Float64Array(N);
  if (N < 2) {
    return { alphas, bias: 0, wx: 1, wy: 0, marginWidth: Infinity, svCount: 0, accuracy: 1 };
  }

  const y = new Float64Array(N);
  for (let i = 0; i < N; i++) y[i] = pts[i]!.label === 1 ? 1 : -1;

  // Precompute kernel matrix
  const K = new Float64Array(N * N);
  for (let i = 0; i < N; i++) {
    for (let j = i; j < N; j++) {
      const kv = evalSvmKernel(pts[i]!.x, pts[i]!.y, pts[j]!.x, pts[j]!.y, kernel, gamma);
      K[i * N + j] = kv;
      K[j * N + i] = kv;
    }
  }

  let b = 0;
  const tol = 1e-3;
  let passes = 0;
  const maxPasses = 18;
  let iterGuard = 0;

  while (passes < maxPasses && iterGuard < 900) {
    iterGuard++;
    let numChanged = 0;
    for (let i = 0; i < N; i++) {
      let fi = b;
      for (let k = 0; k < N; k++) {
        fi += alphas[k]! * y[k]! * K[k * N + i]!;
      }
      const Ei = fi - y[i]!;
      if ((y[i]! * Ei < -tol && alphas[i]! < C) || (y[i]! * Ei > tol && alphas[i]! > 0)) {
        // Pick j != i deterministically/cyclicly with largest |Ei - Ej|
        const j = (i + 1 + (iterGuard % Math.max(1, N - 1))) % N;
        let fj = b;
        for (let k = 0; k < N; k++) {
          fj += alphas[k]! * y[k]! * K[k * N + j]!;
        }
        const Ej = fj - y[j]!;

        const aiOld = alphas[i]!;
        const ajOld = alphas[j]!;

        let L: number;
        let H: number;
        if (y[i]! !== y[j]!) {
          L = Math.max(0, ajOld - aiOld);
          H = Math.min(C, C + ajOld - aiOld);
        } else {
          L = Math.max(0, aiOld + ajOld - C);
          H = Math.min(C, aiOld + ajOld);
        }
        if (Math.abs(L - H) < 1e-8) continue;

        const eta = 2 * K[i * N + j]! - K[i * N + i]! - K[j * N + j]!;
        if (eta >= -1e-9) continue;

        let ajNew = ajOld - (y[j]! * (Ei - Ej)) / eta;
        ajNew = clamp(ajNew, L, H);
        if (Math.abs(ajNew - ajOld) < 1e-5) continue;

        const aiNew = aiOld + y[i]! * y[j]! * (ajOld - ajNew);
        const b1 =
          b -
          Ei -
          y[i]! * (aiNew - aiOld) * K[i * N + i]! -
          y[j]! * (ajNew - ajOld) * K[i * N + j]!;
        const b2 =
          b -
          Ej -
          y[i]! * (aiNew - aiOld) * K[i * N + j]! -
          y[j]! * (ajNew - ajOld) * K[j * N + j]!;

        if (aiNew > 0 && aiNew < C) b = b1;
        else if (ajNew > 0 && ajNew < C) b = b2;
        else b = 0.5 * (b1 + b2);

        alphas[i] = aiNew;
        alphas[j] = ajNew;
        numChanged++;
      }
    }
    if (numChanged === 0) passes++;
    else passes = 0;
  }

  let wx = 0;
  let wy = 0;
  let svCount = 0;
  for (let i = 0; i < N; i++) {
    if (alphas[i]! > 1e-3) svCount++;
    wx += alphas[i]! * y[i]! * pts[i]!.x;
    wy += alphas[i]! * y[i]! * pts[i]!.y;
  }

  const wNorm = Math.hypot(wx, wy);
  const marginWidth = kernel === 'linear' && wNorm > 1e-6 ? 2 / wNorm : NaN;

  let ok = 0;
  for (let i = 0; i < N; i++) {
    let f = b;
    for (let j = 0; j < N; j++) {
      if (alphas[j]! > 1e-6) {
        f += alphas[j]! * y[j]! * K[j * N + i]!;
      }
    }
    const pred: 0 | 1 = f >= 0 ? 1 : 0;
    if (pred === pts[i]!.label) ok++;
  }

  return {
    alphas,
    bias: b,
    wx,
    wy,
    marginWidth,
    svCount,
    accuracy: ok / N,
  };
}

export const SvmMarginLab: React.FC<SvmMarginLabProps> = ({
  fpsTarget,
  isPlaying,
  speed,
  stepSignal,
  resetSignal,
  kernel,
  onKernelChange,
  costC,
  onCostCChange,
  gamma,
  onGammaChange,
  dataset,
  onDatasetChange,
  onTelemetry,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenKeyRef = useRef<string>('');

  const size = useHiDPICanvas(canvasRef);
  const spaceDown = useSpacePanKey();
  const { viewportRef, version: vpVersion, resetView, zoomAt, panByPixels, bindTouchGestures } =
    useViewportPanZoom(DEFAULT_VP);

  const [toolMode, setToolMode] = useState<'drag' | 'add0' | 'add1' | 'pan'>('drag');
  const pointsRef = useRef<SvmPoint[]>(generateSvmDataset(dataset));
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

  const regenerate = useCallback(() => {
    isImportedRef.current = false;
    setActiveImportName(null);
    pointsRef.current = generateSvmDataset(dataset);
    offscreenKeyRef.current = '';
    setDataVer((v) => v + 1);
  }, [dataset, setActiveImportName]);

  const handleApplyImport = useCallback(
    (payload: DataImportApplyPayload) => {
      const raw = payload.points2D ?? [];
      if (raw.length < 3) return;
      const capped =
        raw.length > 200
          ? Array.from({ length: 200 }, (_, i) => raw[Math.floor((i * raw.length) / 200)]!)
          : raw;
      isImportedRef.current = true;
      pointsRef.current = capped.map((p) => ({ x: p.x, y: p.y, label: p.label }));
      offscreenKeyRef.current = '';
      setActiveImportName(payload.datasetName);
      setImportedCount(capped.length);
      setDataVer((v) => v + 1);
    },
    [setActiveImportName, setImportedCount]
  );

  useEffect(() => {
    if (isImportedRef.current) return;
    regenerate();
  }, [regenerate]);

  const lastResetRef = useRef(resetSignal);
  useEffect(() => {
    if (resetSignal !== lastResetRef.current) {
      lastResetRef.current = resetSignal;
      regenerate();
      resetView();
    }
  }, [resetSignal, regenerate, resetView]);

  const solution = useMemo(() => {
    offscreenKeyRef.current = '';
    return solveSvmSMO(pointsRef.current, kernel, costC, gamma);
  }, [kernel, costC, gamma, dataVer]);

  useEffect(() => {
    reportLabMetrics(9, {
      kernel,
      costC,
      gamma,
      accuracy: solution.accuracy,
      svCount: solution.svCount,
      marginWidth: Number.isFinite(solution.marginWidth) ? solution.marginWidth : 0,
    });
  }, [kernel, costC, gamma, solution.accuracy, solution.svCount, solution.marginWidth]);

  const evalDecision = useCallback(
    (x: number, y: number): number => {
      if (kernel === 'linear') {
        return solution.wx * x + solution.wy * y + solution.bias;
      }
      const pts = pointsRef.current;
      let f = solution.bias;
      for (let i = 0; i < pts.length; i++) {
        const a = solution.alphas[i]!;
        if (a <= 1e-5) continue;
        const yi = pts[i]!.label === 1 ? 1 : -1;
        f += a * yi * evalSvmKernel(pts[i]!.x, pts[i]!.y, x, y, 'rbf', gamma);
      }
      return f;
    },
    [kernel, solution, gamma]
  );

  const handleRender = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const { width, height, dpr } = size;
    const vp = viewportRef.current;
    const theme = getCanvasTheme();

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = theme.bg;
    ctx.fillRect(0, 0, width, height);

    const offKey = `${theme.mode}|${kernel}|${costC.toFixed(2)}|${gamma.toFixed(2)}|${dataVer}|${vp.centerX.toFixed(
      4
    )}|${vp.centerY.toFixed(4)}|${vp.scale.toFixed(2)}|${width}x${height}`;

    if (!offscreenRef.current) offscreenRef.current = document.createElement('canvas');
    const off = offscreenRef.current;
    if (off.width !== Math.floor(width * dpr) || off.height !== Math.floor(height * dpr)) {
      off.width = Math.floor(width * dpr);
      off.height = Math.floor(height * dpr);
      offscreenKeyRef.current = '';
    }

    if (offscreenKeyRef.current !== offKey) {
      offscreenKeyRef.current = offKey;
      const octx = off.getContext('2d');
      if (octx) {
        octx.setTransform(dpr, 0, 0, dpr, 0, 0);
        octx.clearRect(0, 0, width, height);

        const step = 6;
        const cols = Math.ceil(width / step);
        const rows = Math.ceil(height / step);
        const scores = new Float32Array((cols + 1) * (rows + 1));

        for (let r = 0; r <= rows; r++) {
          const wy = vp.centerY - (r * step - height * 0.5) / vp.scale;
          for (let c = 0; c <= cols; c++) {
            const wx = vp.centerX + (c * step - width * 0.5) / vp.scale;
            scores[r * (cols + 1) + c] = evalDecision(wx, wy);
          }
        }

        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            const f = scores[r * (cols + 1) + c]!;
            const inMargin = Math.abs(f) < 1;
            const alpha = inMargin ? 0.08 : 0.24;
            octx.fillStyle =
              f < 0
                ? `rgba(34, 211, 238, ${alpha})`
                : `rgba(251, 113, 133, ${alpha})`;
            octx.fillRect(c * step, r * step, step, step);
          }
        }

        if (kernel === 'rbf') {
          const drawContour = (level: number, color: string, lw: number, dashed: boolean) => {
            octx.save();
            octx.strokeStyle = color;
            octx.lineWidth = lw;
            if (dashed) octx.setLineDash([5, 4]);
            octx.beginPath();
            const interp = (a: number, b: number) => {
              const d = a - b;
              return Math.abs(d) < 1e-6 ? 0.5 : clamp(a / d, 0, 1);
            };
            for (let r = 0; r < rows; r++) {
              const sy = r * step;
              for (let c = 0; c < cols; c++) {
                const sx = c * step;
                const v0 = scores[r * (cols + 1) + c]! - level;
                const v1 = scores[r * (cols + 1) + c + 1]! - level;
                const v2 = scores[(r + 1) * (cols + 1) + c + 1]! - level;
                const v3 = scores[(r + 1) * (cols + 1) + c]! - level;
                const st = (v0 > 0 ? 8 : 0) | (v1 > 0 ? 4 : 0) | (v2 > 0 ? 2 : 0) | (v3 > 0 ? 1 : 0);
                if (st === 0 || st === 15) continue;
                const top = { x: sx + interp(v0, v1) * step, y: sy };
                const right = { x: sx + step, y: sy + interp(v1, v2) * step };
                const bottom = { x: sx + interp(v3, v2) * step, y: sy + step };
                const left = { x: sx, y: sy + interp(v0, v3) * step };
                const seg = (pA: { x: number; y: number }, pB: { x: number; y: number }) => {
                  octx.moveTo(pA.x, pA.y);
                  octx.lineTo(pB.x, pB.y);
                };
                switch (st) {
                  case 1:
                  case 14:
                    seg(left, bottom);
                    break;
                  case 2:
                  case 13:
                    seg(bottom, right);
                    break;
                  case 3:
                  case 12:
                    seg(left, right);
                    break;
                  case 4:
                  case 11:
                    seg(top, right);
                    break;
                  case 5:
                    seg(top, left);
                    seg(bottom, right);
                    break;
                  case 6:
                  case 9:
                    seg(top, bottom);
                    break;
                  case 7:
                  case 8:
                    seg(top, left);
                    break;
                  case 10:
                    seg(top, right);
                    seg(left, bottom);
                    break;
                }
              }
            }
            octx.stroke();
            octx.restore();
          };
          drawContour(0, theme.boundaryStroke, 2.4, false);
          drawContour(1, 'rgba(251, 113, 133, 0.65)', 1.4, true);
          drawContour(-1, 'rgba(34, 211, 238, 0.65)', 1.4, true);
        }
      }
    }

    ctx.drawImage(off, 0, 0, width, height);
    drawScientificGrid(ctx, width, height, vp);

    // Linear hyperplane + margin gutters + slack error lines
    if (kernel === 'linear' && Math.hypot(solution.wx, solution.wy) > 1e-6) {
      const { wx, wy, bias } = solution;
      const drawLine = (offset: number, color: string, lw: number, dashed: boolean) => {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = lw;
        if (dashed) ctx.setLineDash([6, 4]);
        ctx.beginPath();
        if (Math.abs(wy) >= Math.abs(wx)) {
          const xMin = vp.centerX - (width * 0.6) / vp.scale;
          const xMax = vp.centerX + (width * 0.6) / vp.scale;
          const y1 = (-wx * xMin - bias + offset) / wy;
          const y2 = (-wx * xMax - bias + offset) / wy;
          const p1 = worldToScreen(xMin, y1, vp, width, height);
          const p2 = worldToScreen(xMax, y2, vp, width, height);
          ctx.moveTo(p1.sx, p1.sy);
          ctx.lineTo(p2.sx, p2.sy);
        } else {
          const yMin = vp.centerY - (height * 0.6) / vp.scale;
          const yMax = vp.centerY + (height * 0.6) / vp.scale;
          const x1 = (-wy * yMin - bias + offset) / wx;
          const x2 = (-wy * yMax - bias + offset) / wx;
          const p1 = worldToScreen(x1, yMin, vp, width, height);
          const p2 = worldToScreen(x2, yMax, vp, width, height);
          ctx.moveTo(p1.sx, p1.sy);
          ctx.lineTo(p2.sx, p2.sy);
        }
        ctx.stroke();
        ctx.restore();
      };

      drawLine(0, theme.boundaryStroke, 2.4, false);
      drawLine(1, 'rgba(251, 113, 133, 0.75)', 1.5, true);
      drawLine(-1, 'rgba(34, 211, 238, 0.75)', 1.5, true);

      // Draw slack violation lines for points inside/past their margin
      const w2 = wx * wx + wy * wy;
      const pts = pointsRef.current;
      for (let i = 0; i < pts.length; i++) {
        const pt = pts[i]!;
        const ySigned = pt.label === 1 ? 1 : -1;
        const val = ySigned * (wx * pt.x + wy * pt.y + bias);
        if (val < 0.98) {
          // Project orthogonally onto target margin wx*x + wy*y + b = ySigned
          const diff = ySigned - (wx * pt.x + wy * pt.y + bias);
          const tx = pt.x + (diff * wx) / w2;
          const ty = pt.y + (diff * wy) / w2;
          const sp1 = worldToScreen(pt.x, pt.y, vp, width, height);
          const sp2 = worldToScreen(tx, ty, vp, width, height);
          ctx.save();
          ctx.strokeStyle = 'rgba(251, 191, 36, 0.7)';
          ctx.lineWidth = 1.4;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(sp1.sx, sp1.sy);
          ctx.lineTo(sp2.sx, sp2.sy);
          ctx.stroke();
          ctx.restore();
        }
      }
    }

    // Draw data points + ringed Support Vectors
    const pts = pointsRef.current;
    for (let i = 0; i < pts.length; i++) {
      const pt = pts[i]!;
      const sp = worldToScreen(pt.x, pt.y, vp, width, height);
      const isSV = (solution.alphas[i] ?? 0) > 1e-3;
      const col = pt.label === 0 ? theme.curvePrimary : theme.curveAccent;

      if (isSV) {
        ctx.save();
        ctx.strokeStyle = theme.curveTertiary;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(sp.sx, sp.sy, 9, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }

      ctx.save();
      ctx.fillStyle = col;
      ctx.strokeStyle = theme.pointStroke;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(sp.sx, sp.sy, 5.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    ctx.restore();
  }, [size, viewportRef, vpVersion, kernel, costC, gamma, dataVer, solution, evalDecision]);

  const { stepOnce } = useSimulationLoop({
    fpsTarget,
    isPlaying,
    speed,
    fixedStepSec: 1 / 60,
    onRender: handleRender,
    onTelemetry,
    viewportRef: containerRef,
  });

  const lastStepRef = useRef(stepSignal);
  useEffect(() => {
    if (stepSignal !== lastStepRef.current) {
      lastStepRef.current = stepSignal;
      stepOnce();
    }
  }, [stepSignal, stepOnce]);

  const dragRef = useRef<{ kind: 'none' | 'point' | 'pan'; idx: number }>({
    kind: 'none',
    idx: -1,
  });
  const lastMouseRef = useRef({ x: 0, y: 0 });

  return (
    <div className="flex flex-col lg:flex-row w-full h-full overflow-hidden bg-[#090D16]">
      <aside className="w-full lg:w-[360px] shrink-0 bg-[#111827] border-b lg:border-b-0 lg:border-r border-[#1F2937] flex flex-col max-h-[46vh] lg:max-h-full overflow-y-auto">
        <SidebarDataImportBar
          activeImportName={activeImportName}
          rowCount={importedCount}
          onOpenImport={() => setImportOpen(true)}
          onRestoreSynthetic={regenerate}
        />

        <div className="p-3.5 border-b border-[#1F2937] space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
              <Maximize2 className="w-3.5 h-3.5 text-cyan-400" />
              SVM Kernel &amp; Soft Margin
            </span>
            <button
              type="button"
              onClick={regenerate}
              className="inline-flex items-center gap-1 text-[11px] text-cyan-400 hover:text-cyan-300"
            >
              <RefreshCw className="w-3 h-3" /> New Data
            </button>
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              onClick={() => onKernelChange('linear')}
              className={`py-1.5 rounded-lg text-xs font-medium border ${
                kernel === 'linear'
                  ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              Linear Hyperplane
            </button>
            <button
              type="button"
              onClick={() => onKernelChange('rbf')}
              className={`py-1.5 rounded-lg text-xs font-medium border ${
                kernel === 'rbf'
                  ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              RBF Kernel
            </button>
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-300">Cost Penalty (C)</span>
              <span className="font-mono text-cyan-300 tabular-nums">{costC.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.05}
              max={20.0}
              step={0.05}
              value={costC}
              onChange={(e) => onCostCChange(Number(e.target.value))}
              className="w-full"
            />
          </div>

          {kernel === 'rbf' && (
            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-slate-300">RBF Gamma (γ)</span>
                <span className="font-mono text-cyan-300 tabular-nums">{gamma.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.1}
                max={6.0}
                step={0.05}
                value={gamma}
                onChange={(e) => onGammaChange(Number(e.target.value))}
                className="w-full"
              />
            </div>
          )}

          <div className="grid grid-cols-3 gap-1.5">
            {([
              { id: 'separable', label: 'Separable' },
              { id: 'overlap', label: 'Soft Overlap' },
              { id: 'moons', label: 'Two Moons' },
            ] as Array<{ id: SvmDatasetId; label: string }>).map((d) => (
              <button
                key={d.id}
                type="button"
                onClick={() => onDatasetChange(d.id)}
                className={`py-1 px-1.5 rounded-md text-[11px] font-medium border ${
                  dataset === d.id
                    ? 'bg-cyan-500/15 text-cyan-300 border-cyan-500/45'
                    : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                }`}
              >
                {d.label}
              </button>
            ))}
          </div>
        </div>

        {/* Interaction Tool */}
        <div className="p-3.5 border-b border-[#1F2937] space-y-2">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Canvas Interaction
          </div>
          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              onClick={() => setToolMode('drag')}
              className={`py-1.5 rounded-lg text-xs font-medium border ${
                toolMode === 'drag'
                  ? 'bg-cyan-500/20 text-cyan-200 border-cyan-400/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              Drag Points
            </button>
            <button
              type="button"
              onClick={() => setToolMode('pan')}
              className={`inline-flex items-center justify-center gap-1 py-1.5 rounded-lg text-xs font-medium border ${
                toolMode === 'pan'
                  ? 'bg-slate-700/40 text-white border-slate-400/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              <Move className="w-3 h-3" /> Pan View
            </button>
            <button
              type="button"
              onClick={() => setToolMode('add0')}
              className={`inline-flex items-center justify-center gap-1 py-1.5 rounded-lg text-xs font-medium border ${
                toolMode === 'add0'
                  ? 'bg-cyan-500/20 text-cyan-200 border-cyan-400/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              <PlusCircle className="w-3 h-3 text-cyan-400" /> Add Class 0
            </button>
            <button
              type="button"
              onClick={() => setToolMode('add1')}
              className={`inline-flex items-center justify-center gap-1 py-1.5 rounded-lg text-xs font-medium border ${
                toolMode === 'add1'
                  ? 'bg-rose-500/20 text-rose-200 border-rose-400/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              <PlusCircle className="w-3 h-3 text-rose-400" /> Add Class 1
            </button>
          </div>
        </div>

        {/* Margin Telemetry */}
        <div className="p-3.5 space-y-2">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Margin &amp; Support Telemetry
          </div>
          <div className="grid grid-cols-2 gap-2 font-mono text-xs tabular-nums">
            <div className="p-2.5 rounded-lg bg-[#0D1320] border border-[#1F2937]">
              <div className="text-[10px] text-slate-400">Margin Width (2/‖w‖)</div>
              <div className="text-base font-bold text-cyan-300 mt-0.5">
                {Number.isFinite(solution.marginWidth)
                  ? formatNum(solution.marginWidth, 3)
                  : 'Nonlinear'}
              </div>
            </div>
            <div className="p-2.5 rounded-lg bg-[#0D1320] border border-[#1F2937]">
              <div className="text-[10px] text-slate-400">Support Vectors</div>
              <div className="text-base font-bold text-amber-300 mt-0.5">
                {solution.svCount} / {pointsRef.current.length}
              </div>
            </div>
          </div>
          <div className="p-2.5 rounded-lg bg-[#0D1320] border border-[#1F2937] flex justify-between text-xs font-mono tabular-nums">
            <span className="text-slate-400">Train Accuracy</span>
            <span className="text-emerald-300 font-semibold">
              {(solution.accuracy * 100).toFixed(1)}%
            </span>
          </div>
          <p className="text-[11px] text-slate-400">
            Gold rings = Support Vectors &bull; Dashed amber = Slack violations (ξᵢ).
          </p>
        </div>
      </aside>

      <div ref={containerRef} className="relative flex-1 h-full min-h-[340px] bg-[#090D16] overflow-hidden">
        <canvas
          ref={canvasRef}
          onWheel={(e) => {
            e.preventDefault();
            const r = e.currentTarget.getBoundingClientRect();
            zoomAt(
              e.clientX - r.left,
              e.clientY - r.top,
              size.width,
              size.height,
              e.deltaY < 0 ? 1.12 : 1 / 1.12
            );
          }}
          onMouseDown={(e) => {
            const r = e.currentTarget.getBoundingClientRect();
            const sx = e.clientX - r.left;
            const sy = e.clientY - r.top;
            lastMouseRef.current = { x: sx, y: sy };
            if (e.button === 1 || spaceDown || toolMode === 'pan') {
              dragRef.current = { kind: 'pan', idx: -1 };
              return;
            }
            const vp = viewportRef.current;
            const pts = pointsRef.current;
            let best = -1;
            let bestD = 16;
            for (let i = 0; i < pts.length; i++) {
              const sp = worldToScreen(pts[i]!.x, pts[i]!.y, vp, size.width, size.height);
              const d = Math.hypot(sx - sp.sx, sy - sp.sy);
              if (d < bestD) {
                bestD = d;
                best = i;
              }
            }
            if (best !== -1 && (toolMode === 'drag' || toolMode === 'add0' || toolMode === 'add1')) {
              dragRef.current = { kind: 'point', idx: best };
              return;
            }
            if (toolMode === 'add0' || toolMode === 'add1') {
              const { wx, wy } = screenToWorld(sx, sy, vp, size.width, size.height);
              pts.push({ x: wx, y: wy, label: toolMode === 'add0' ? 0 : 1 });
              dragRef.current = { kind: 'point', idx: pts.length - 1 };
              setDataVer((v) => v + 1);
              return;
            }
            dragRef.current = { kind: 'pan', idx: -1 };
          }}
          onMouseMove={(e) => {
            const r = e.currentTarget.getBoundingClientRect();
            const sx = e.clientX - r.left;
            const sy = e.clientY - r.top;
            const dx = sx - lastMouseRef.current.x;
            const dy = sy - lastMouseRef.current.y;
            lastMouseRef.current = { x: sx, y: sy };
            if (dragRef.current.kind === 'point') {
              const pt = pointsRef.current[dragRef.current.idx];
              if (pt) {
                const { wx, wy } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
                pt.x = clamp(wx, -8, 8);
                pt.y = clamp(wy, -8, 8);
                setDataVer((v) => v + 1);
              }
            } else if (dragRef.current.kind === 'pan') {
              panByPixels(dx, dy);
            }
          }}
          onMouseUp={() => {
            dragRef.current = { kind: 'none', idx: -1 };
          }}
          onMouseLeave={() => {
            dragRef.current = { kind: 'none', idx: -1 };
          }}
          {...bindTouchGestures(size, {
            onStart: (sx, sy, hitRadius) => {
              if (toolMode === 'pan') return false;
              const vp = viewportRef.current;
              const pts = pointsRef.current;
              let best = -1;
              let bestD = hitRadius;
              for (let i = 0; i < pts.length; i++) {
                const sp = worldToScreen(pts[i]!.x, pts[i]!.y, vp, size.width, size.height);
                const d = Math.hypot(sx - sp.sx, sy - sp.sy);
                if (d < bestD) {
                  bestD = d;
                  best = i;
                }
              }
              if (best !== -1) {
                dragRef.current = { kind: 'point', idx: best };
                return true;
              }
              if (toolMode === 'add0' || toolMode === 'add1') {
                const { wx, wy } = screenToWorld(sx, sy, vp, size.width, size.height);
                pts.push({ x: wx, y: wy, label: toolMode === 'add0' ? 0 : 1 });
                dragRef.current = { kind: 'point', idx: pts.length - 1 };
                setDataVer((v) => v + 1);
                return true;
              }
              return false;
            },
            onMove: (sx, sy) => {
              if (dragRef.current.kind === 'point') {
                const pt = pointsRef.current[dragRef.current.idx];
                if (pt) {
                  const { wx, wy } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
                  pt.x = clamp(wx, -8, 8);
                  pt.y = clamp(wy, -8, 8);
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

        <div className="absolute top-3 right-3">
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
          Drag points to watch Support Vectors &amp; Margin adapt live
        </div>
      </div>

      <DataImportModal
        open={importOpen}
        onClose={() => setImportOpen(false)}
        labTitle="SVM Margin & Support Vectors"
        schema="xy_label"
        initialDataset={droppedDataset}
        hasActiveImport={Boolean(activeImportName)}
        onRestoreSynthetic={regenerate}
        onApply={handleApplyImport}
      />
    </div>
  );
};
