import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Move,
  PlusCircle,
  RefreshCw,
  RotateCcw,
  Sparkles,
  TrendingUp,
} from 'lucide-react';
import { reportLabMetrics } from '../challenges/challengeBus';
import {
  DataImportModal,
  SidebarDataImportBar,
  useLabImportModalState,
  type DataImportApplyPayload,
} from '../components/DataImportModal';
import { compileExpression } from '../engine/mathEngine';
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
import { clamp, clampMagnitude, formatNum, SAFE_LIMIT } from '../utils/safeMath';
import type { BvRegId, BvTargetId } from '../utils/urlState';

export interface BiasVarianceLabProps {
  fpsTarget: FpsTarget;
  isPlaying: boolean;
  speed: number;
  stepSignal: number;
  resetSignal: number;
  target: BvTargetId;
  onTargetChange: (t: BvTargetId) => void;
  customExpr: string;
  onCustomExprChange: (v: string) => void;
  degree: number;
  onDegreeChange: (d: number) => void;
  regType: BvRegId;
  onRegTypeChange: (r: BvRegId) => void;
  lambda: number;
  onLambdaChange: (l: number) => void;
  noise: number;
  onNoiseChange: (n: number) => void;
  bootstrap: boolean;
  onBootstrapChange: (b: boolean) => void;
  onTelemetry: (t: TelemetrySnapshot) => void;
}

interface SamplePt {
  x: number;
  y: number;
}

const DEFAULT_VP: Viewport2D = { centerX: 0, centerY: 0, scale: 110 };
const DOMAIN_HALF = 2.0;

function gaussRand(): number {
  const u1 = Math.max(1e-7, Math.random());
  const u2 = Math.random();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

/**
 * Evaluate Legendre polynomial basis P_k(u) on u = clamp(x / DOMAIN_HALF, -1.6, 1.6)
 * Using orthogonal polynomials prevents degree-15 Vandermonde ill-conditioning!
 */
function evalBasis(x: number, degree: number): Float64Array {
  const u = clamp(x / DOMAIN_HALF, -2.5, 2.5);
  const phi = new Float64Array(degree + 1);
  phi[0] = 1;
  if (degree >= 1) phi[1] = u;
  for (let k = 2; k <= degree; k++) {
    phi[k] = ((2 * k - 1) * u * phi[k - 1]! - (k - 1) * phi[k - 2]!) / k;
  }
  return phi;
}

function evalPoly(weights: Float64Array, x: number): number {
  const deg = weights.length - 1;
  const phi = evalBasis(x, deg);
  let sum = 0;
  for (let k = 0; k <= deg; k++) {
    sum += weights[k]! * phi[k]!;
  }
  return clampMagnitude(sum, 100);
}

function solveLinearSystem(A: Float64Array, b: Float64Array, n: number): Float64Array {
  const M = new Float64Array(n * n);
  M.set(A);
  const rhs = new Float64Array(b);

  for (let i = 0; i < n; i++) {
    // Partial pivot
    let maxRow = i;
    let maxVal = Math.abs(M[i * n + i]!);
    for (let r = i + 1; r < n; r++) {
      const v = Math.abs(M[r * n + i]!);
      if (v > maxVal) {
        maxVal = v;
        maxRow = r;
      }
    }
    if (maxRow !== i) {
      for (let c = i; c < n; c++) {
        const tmp = M[i * n + c]!;
        M[i * n + c] = M[maxRow * n + c]!;
        M[maxRow * n + c] = tmp;
      }
      const tr = rhs[i]!;
      rhs[i] = rhs[maxRow]!;
      rhs[maxRow] = tr;
    }

    const pivot = Math.abs(M[i * n + i]!) < 1e-8 ? 1e-8 : M[i * n + i]!;
    for (let r = i + 1; r < n; r++) {
      const factor = M[r * n + i]! / pivot;
      for (let c = i; c < n; c++) {
        M[r * n + c]! -= factor * M[i * n + c]!;
      }
      rhs[r]! -= factor * rhs[i]!;
    }
  }

  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let sum = rhs[i]!;
    for (let c = i + 1; c < n; c++) {
      sum -= M[i * n + c]! * x[c]!;
    }
    const diag = Math.abs(M[i * n + i]!) < 1e-8 ? 1e-8 : M[i * n + i]!;
    x[i] = clampMagnitude(sum / diag, SAFE_LIMIT);
  }
  return x;
}

function fitPolynomial(
  pts: SamplePt[],
  degree: number,
  regType: BvRegId,
  lambda: number
): Float64Array {
  const p = degree + 1;
  if (pts.length === 0) return new Float64Array(p);

  const N = pts.length;
  const X: Float64Array[] = pts.map((pt) => evalBasis(pt.x, degree));

  if (regType === 'ridge') {
    const xtx = new Float64Array(p * p);
    const xty = new Float64Array(p);
    for (let i = 0; i < N; i++) {
      const xi = X[i]!;
      const yi = pts[i]!.y;
      for (let r = 0; r < p; r++) {
        xty[r]! += xi[r]! * yi;
        for (let c = 0; c < p; c++) {
          xtx[r * p + c]! += xi[r]! * xi[c]!;
        }
      }
    }
    // Add Ridge penalty to non-intercept weights (with tiny numerical jitter on diagonal)
    xtx[0]! += 1e-6;
    for (let k = 1; k < p; k++) {
      xtx[k * p + k]! += lambda * N + 1e-6;
    }
    return solveLinearSystem(xtx, xty, p);
  }

  // Lasso via Coordinate Descent (soft thresholding)
  const w = new Float64Array(p);
  const colNorm = new Float64Array(p);
  for (let k = 0; k < p; k++) {
    let s = 0;
    for (let i = 0; i < N; i++) {
      const v = X[i]![k]!;
      s += v * v;
    }
    colNorm[k] = Math.max(1e-6, s);
  }

  const pred = new Float64Array(N);
  const softThresh = (z: number, thresh: number) => {
    if (z > thresh) return z - thresh;
    if (z < -thresh) return z + thresh;
    return 0;
  };

  for (let iter = 0; iter < 85; iter++) {
    for (let k = 0; k < p; k++) {
      let rho = 0;
      const wkOld = w[k]!;
      for (let i = 0; i < N; i++) {
        const xik = X[i]![k]!;
        const rNoK = pts[i]!.y - (pred[i]! - wkOld * xik);
        rho += xik * rNoK;
      }
      const wkNew =
        k === 0
          ? rho / colNorm[0]!
          : softThresh(rho, lambda * N * 0.45) / (colNorm[k]! + 1e-6);
      const clampedW = clampMagnitude(wkNew, 200);
      const delta = clampedW - wkOld;
      if (delta !== 0) {
        w[k] = clampedW;
        for (let i = 0; i < N; i++) {
          pred[i]! += delta * X[i]![k]!;
        }
      }
    }
  }
  return w;
}

function seededIndex(seed: number, mod: number): number {
  const x = Math.sin(seed * 12.9898 + 78.233) * 43758.5453;
  return Math.floor((x - Math.floor(x)) * mod);
}

export const BiasVarianceLab: React.FC<BiasVarianceLabProps> = ({
  fpsTarget,
  isPlaying,
  speed,
  stepSignal,
  resetSignal,
  target,
  onTargetChange,
  customExpr,
  onCustomExprChange,
  degree,
  onDegreeChange,
  regType,
  onRegTypeChange,
  lambda,
  onLambdaChange,
  noise,
  onNoiseChange,
  bootstrap,
  onBootstrapChange,
  onTelemetry,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const size = useHiDPICanvas(canvasRef);
  const spaceDown = useSpacePanKey();
  const { viewportRef, version: vpVersion, resetView, zoomAt, panByPixels, bindTouchGestures } =
    useViewportPanZoom(DEFAULT_VP);

  const [sampleCount, setSampleCount] = useState(18);
  const [toolMode, setToolMode] = useState<'add' | 'pan'>('add');

  const compiledCustom = useMemo(() => compileExpression(customExpr, false), [customExpr]);

  const evalTruth = useCallback(
    (x: number): number => {
      switch (target) {
        case 'sinusoid':
          return Math.sin(2.4 * x) + 0.25 * x;
        case 'step':
          return x >= 0.1 ? 0.9 : -0.9;
        case 'runge':
          return 1.7 / (1 + 5.5 * x * x) - 0.55;
        case 'custom': {
          if (compiledCustom.error) return NaN;
          return compiledCustom.evaluate({ x });
        }
      }
    },
    [target, compiledCustom]
  );

  const generateSamples = useCallback((): SamplePt[] => {
    const pts: SamplePt[] = [];
    for (let i = 0; i < sampleCount; i++) {
      const x = -1.85 + (i / Math.max(1, sampleCount - 1)) * 3.7 + (Math.random() - 0.5) * 0.12;
      const yTrue = evalTruth(x);
      const y = (Number.isFinite(yTrue) ? yTrue : 0) + gaussRand() * noise;
      pts.push({ x: clamp(x, -2.2, 2.2), y: clamp(y, -4, 4) });
    }
    return pts;
  }, [sampleCount, noise, evalTruth]);

  const samplesRef = useRef<SamplePt[]>(generateSamples());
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

  const resample = useCallback(() => {
    isImportedRef.current = false;
    setActiveImportName(null);
    samplesRef.current = generateSamples();
    setDataVer((v) => v + 1);
  }, [generateSamples, setActiveImportName]);

  const handleApplyImport = useCallback(
    (payload: DataImportApplyPayload) => {
      const pts = payload.points2D ?? [];
      if (pts.length < 3) return;
      isImportedRef.current = true;
      samplesRef.current = pts.map((p) => ({
        x: clamp(p.x, -2.3, 2.3),
        y: clamp(p.y, -4.5, 4.5),
      }));
      setActiveImportName(payload.datasetName);
      setImportedCount(samplesRef.current.length);
      setDataVer((v) => v + 1);
    },
    [setActiveImportName, setImportedCount]
  );

  useEffect(() => {
    if (isImportedRef.current) return;
    resample();
  }, [target, sampleCount, noise]);

  const lastResetRef = useRef(resetSignal);
  useEffect(() => {
    if (resetSignal !== lastResetRef.current) {
      lastResetRef.current = resetSignal;
      resample();
      resetView();
    }
  }, [resetSignal, resample, resetView]);

  // Fit primary model + 15 bootstrap models + Bias^2 / Variance / Total MSE metrics
  const fitBundle = useMemo(() => {
    const pts = samplesRef.current;
    const primaryW = fitPolynomial(pts, degree, regType, lambda);

    const B = 15;
    const bootWeights: Float64Array[] = [];
    if (pts.length >= 2) {
      for (let b = 0; b < B; b++) {
        const sub: SamplePt[] = [];
        for (let i = 0; i < pts.length; i++) {
          const idx = seededIndex(b * 97 + i * 13 + dataVer * 7, pts.length);
          sub.push(pts[idx]!);
        }
        bootWeights.push(fitPolynomial(sub, degree, regType, lambda));
      }
    }

    // Evaluate Bias^2, Variance, and Total MSE over dense grid [-1.85, 1.85]
    const evalN = 60;
    let bias2Sum = 0;
    let varSum = 0;
    let validGrid = 0;

    for (let g = 0; g < evalN; g++) {
      const gx = -1.85 + (g / (evalN - 1)) * 3.7;
      const yt = evalTruth(gx);
      if (!Number.isFinite(yt)) continue;
      validGrid++;

      if (bootWeights.length > 0) {
        const preds = bootWeights.map((bw) => evalPoly(bw, gx));
        const meanPred = preds.reduce((a, b) => a + b, 0) / preds.length;
        const b2 = (meanPred - yt) ** 2;
        const v = preds.reduce((acc, p) => acc + (p - meanPred) ** 2, 0) / preds.length;
        bias2Sum += b2;
        varSum += v;
      } else {
        const yp = evalPoly(primaryW, gx);
        bias2Sum += (yp - yt) ** 2;
      }
    }

    const bias2 = validGrid > 0 ? bias2Sum / validGrid : 0;
    const variance = validGrid > 0 ? varSum / validGrid : 0;
    const totalMse = bias2 + variance;

    // Training MSE
    let trainMse = 0;
    for (let i = 0; i < pts.length; i++) {
      const yp = evalPoly(primaryW, pts[i]!.x);
      trainMse += (yp - pts[i]!.y) ** 2;
    }
    trainMse = pts.length > 0 ? trainMse / pts.length : 0;

    return {
      primaryW,
      bootWeights,
      bias2,
      variance,
      totalMse,
      trainMse,
    };
  }, [degree, regType, lambda, dataVer, evalTruth]);

  useEffect(() => {
    reportLabMetrics(7, {
      degree,
      regType,
      lambda,
      bias2: fitBundle.bias2,
      variance: fitBundle.variance,
      trainMse: fitBundle.trainMse,
      totalMse: fitBundle.totalMse,
    });
  }, [degree, regType, lambda, fitBundle.bias2, fitBundle.variance, fitBundle.trainMse, fitBundle.totalMse]);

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

    drawScientificGrid(ctx, width, height, vp);

    const drawCurve = (
      fn: (x: number) => number,
      strokeStyle: string,
      lineWidth: number,
      dashed = false,
      glow = false
    ) => {
      ctx.save();
      ctx.strokeStyle = strokeStyle;
      ctx.lineWidth = lineWidth;
      if (dashed) ctx.setLineDash([6, 5]);
      if (glow && !theme.isLight) {
        ctx.shadowColor = strokeStyle;
        ctx.shadowBlur = 7;
      }
      ctx.beginPath();
      let pen = false;
      for (let sx = 0; sx <= width; sx += 2) {
        const { wx } = screenToWorld(sx, 0, vp, width, height);
        if (wx < -2.6 || wx > 2.6) {
          pen = false;
          continue;
        }
        const wy = fn(wx);
        if (!Number.isFinite(wy)) {
          pen = false;
          continue;
        }
        const sp = worldToScreen(wx, wy, vp, width, height);
        if (sp.sy < -height || sp.sy > height * 2) {
          pen = false;
          continue;
        }
        if (!pen) {
          ctx.moveTo(sp.sx, sp.sy);
          pen = true;
        } else {
          ctx.lineTo(sp.sx, sp.sy);
        }
      }
      ctx.stroke();
      ctx.restore();
    };

    // 1. Bootstrap Ensemble Fan-Out (15 faint resampled curves)
    if (bootstrap) {
      for (let b = 0; b < fitBundle.bootWeights.length; b++) {
        const bw = fitBundle.bootWeights[b]!;
        drawCurve((x) => evalPoly(bw, x), 'rgba(251, 191, 36, 0.24)', 1.25);
      }
    }

    // 2. Ground Truth Function (dashed emerald)
    drawCurve(evalTruth, theme.curveSecondary, 2.0, true, false);

    // 3. Fitted Polynomial Curve (solid glowing cyan)
    drawCurve((x) => evalPoly(fitBundle.primaryW, x), theme.curvePrimary, 2.6, false, true);

    // 4. Residual segments + Noisy Sample Points
    const pts = samplesRef.current;
    for (let i = 0; i < pts.length; i++) {
      const pt = pts[i]!;
      const sp = worldToScreen(pt.x, pt.y, vp, width, height);
      const predY = evalPoly(fitBundle.primaryW, pt.x);
      const predSp = worldToScreen(pt.x, predY, vp, width, height);

      ctx.save();
      ctx.strokeStyle = 'rgba(248, 113, 113, 0.35)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(sp.sx, sp.sy);
      ctx.lineTo(predSp.sx, predSp.sy);
      ctx.stroke();

      ctx.fillStyle = theme.bg;
      ctx.strokeStyle = theme.curvePrimary;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(sp.sx, sp.sy, 4.6, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    // Legend pill
    ctx.save();
    ctx.fillStyle = theme.panelOverlay;
    ctx.strokeStyle = theme.panelBorder;
    ctx.beginPath();
    ctx.roundRect(14, 14, bootstrap ? 345 : 225, 30, 8);
    ctx.fill();
    ctx.stroke();
    ctx.font = '11px ui-monospace, monospace';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = theme.curveSecondary;
    ctx.fillText('--- Truth', 24, 29);
    ctx.fillStyle = theme.curvePrimary;
    ctx.fillText(`─── Fit (deg ${degree})`, 104, 29);
    if (bootstrap) {
      ctx.fillStyle = theme.curveTertiary;
      ctx.fillText('─── 15x Bootstrap', 222, 29);
    }
    ctx.restore();

    ctx.restore();
  }, [size, viewportRef, vpVersion, bootstrap, fitBundle, evalTruth, degree]);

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

  // Pointer interactions (drag sample point, add point, or pan)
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
    const pts = samplesRef.current;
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

    const { wx, wy } = screenToWorld(sx, sy, vp, size.width, size.height);
    samplesRef.current.push({ x: clamp(wx, -2.3, 2.3), y: clamp(wy, -5, 5) });
    dragRef.current = { kind: 'point', idx: samplesRef.current.length - 1 };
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
      const pt = samplesRef.current[dragRef.current.idx];
      if (pt) {
        const { wx, wy } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
        pt.x = clamp(wx, -2.3, 2.3);
        pt.y = clamp(wy, -5, 5);
        setDataVer((v) => v + 1);
      }
    } else if (dragRef.current.kind === 'pan') {
      panByPixels(dx, dy);
    }
  };

  const handleMouseUp = () => {
    dragRef.current = { kind: 'none', idx: -1 };
  };

  const maxBar = Math.max(0.5, fitBundle.totalMse, 1.5);
  const pct = (v: number) => `${clamp((v / maxBar) * 100, 1, 100).toFixed(1)}%`;

  return (
    <div className="flex flex-col lg:flex-row w-full h-full overflow-hidden bg-[#090D16]">
      {/* Left Sidebar */}
      <aside className="w-full lg:w-[365px] shrink-0 bg-[#111827] border-b lg:border-b-0 lg:border-r border-[#1F2937] flex flex-col max-h-[46vh] lg:max-h-full overflow-y-auto">
        <SidebarDataImportBar
          activeImportName={activeImportName}
          rowCount={importedCount}
          onOpenImport={() => setImportOpen(true)}
          onRestoreSynthetic={resample}
        />

        {/* Ground Truth & Sampling */}
        <div className="p-3.5 border-b border-[#1F2937] space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
              <TrendingUp className="w-3.5 h-3.5 text-cyan-400" />
              Ground Truth Curve
            </span>
            <button
              type="button"
              onClick={resample}
              className="inline-flex items-center gap-1 text-[11px] text-cyan-400 hover:text-cyan-300"
            >
              <RefreshCw className="w-3 h-3" /> Resample
            </button>
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            {([
              { id: 'sinusoid', label: 'Sinusoid' },
              { id: 'step', label: 'Step Function' },
              { id: 'runge', label: 'Runge Curve' },
              { id: 'custom', label: 'Custom f(x)' },
            ] as Array<{ id: BvTargetId; label: string }>).map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => onTargetChange(t.id)}
                className={`py-1.5 px-2 rounded-lg text-xs font-medium border ${
                  target === t.id
                    ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/45'
                    : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>

          {target === 'custom' && (
            <div>
              <input
                type="text"
                value={customExpr}
                onChange={(e) => onCustomExprChange(e.target.value)}
                placeholder="sin(2.5 * x) + 0.3 * x^2"
                className="w-full px-2.5 py-1.5 rounded-lg bg-[#090D16] border border-[#263246] focus:border-cyan-500 focus:outline-none font-mono text-xs text-slate-100"
              />
              {compiledCustom.error && (
                <p className="text-[11px] text-rose-400 mt-1 font-mono">{compiledCustom.error}</p>
              )}
            </div>
          )}

          <div className="grid grid-cols-2 gap-2.5">
            <div>
              <div className="flex justify-between text-[11px] mb-1">
                <span className="text-slate-300">Samples (N)</span>
                <span className="font-mono text-cyan-300 tabular-nums">{sampleCount}</span>
              </div>
              <input
                type="range"
                min={6}
                max={40}
                step={1}
                value={sampleCount}
                onChange={(e) => setSampleCount(Number(e.target.value))}
                className="w-full"
              />
            </div>
            <div>
              <div className="flex justify-between text-[11px] mb-1">
                <span className="text-slate-300">Noise (σ)</span>
                <span className="font-mono text-cyan-300 tabular-nums">{noise.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={0.8}
                step={0.02}
                value={noise}
                onChange={(e) => onNoiseChange(Number(e.target.value))}
                className="w-full"
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-1.5 pt-0.5">
            <button
              type="button"
              onClick={() => setToolMode('add')}
              className={`inline-flex items-center justify-center gap-1.5 py-1.5 rounded-lg text-xs font-medium border ${
                toolMode === 'add'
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

        {/* Polynomial Complexity & Regularization */}
        <div className="p-3.5 border-b border-[#1F2937] space-y-3">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Model Complexity &amp; Regularization
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-300">Polynomial Degree</span>
              <span className="font-mono text-cyan-300 tabular-nums font-semibold">
                d = {degree}
              </span>
            </div>
            <input
              type="range"
              min={1}
              max={15}
              step={1}
              value={degree}
              onChange={(e) => onDegreeChange(Number(e.target.value))}
              className="w-full"
            />
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              onClick={() => onRegTypeChange('ridge')}
              className={`py-1.5 rounded-lg text-xs font-medium border ${
                regType === 'ridge'
                  ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              Ridge (L₂ Penalty)
            </button>
            <button
              type="button"
              onClick={() => onRegTypeChange('lasso')}
              className={`py-1.5 rounded-lg text-xs font-medium border ${
                regType === 'lasso'
                  ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              Lasso (L₁ Penalty)
            </button>
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-300">Penalty Strength (λ)</span>
              <span className="font-mono text-cyan-300 tabular-nums">{lambda.toFixed(3)}</span>
            </div>
            <input
              type="range"
              min={0}
              max={2.0}
              step={0.005}
              value={lambda}
              onChange={(e) => onLambdaChange(Number(e.target.value))}
              className="w-full"
            />
          </div>

          <label className="flex items-center justify-between p-2.5 rounded-lg bg-[#0D1320] border border-[#1F2937] cursor-pointer">
            <span className="inline-flex items-center gap-2 text-xs text-amber-200 font-medium">
              <Sparkles className="w-3.5 h-3.5 text-amber-400" />
              Bootstrap Ensemble (15 Models)
            </span>
            <input
              type="checkbox"
              checked={bootstrap}
              onChange={(e) => onBootstrapChange(e.target.checked)}
              className="rounded border-slate-600 bg-slate-800 text-amber-500"
            />
          </label>
        </div>

        {/* Bias^2 / Variance / Total MSE Breakdown Bars */}
        <div className="p-3.5 space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Bias² / Variance Decomposition
            </span>
            <span className="font-mono text-[11px] text-slate-400 tabular-nums">
              Train MSE {formatNum(fitBundle.trainMse, 3)}
            </span>
          </div>

          <div className="space-y-2.5 p-3 rounded-xl bg-[#0D1320] border border-[#1F2937]">
            <div>
              <div className="flex justify-between text-xs font-mono mb-1 tabular-nums">
                <span className="text-sky-300">Bias² (Underfitting)</span>
                <span className="text-slate-200">{formatNum(fitBundle.bias2, 4)}</span>
              </div>
              <div className="w-full h-2.5 rounded-full bg-[#090D16] overflow-hidden">
                <div
                  className="h-full bg-sky-400 transition-all duration-150"
                  style={{ width: pct(fitBundle.bias2) }}
                />
              </div>
            </div>

            <div>
              <div className="flex justify-between text-xs font-mono mb-1 tabular-nums">
                <span className="text-amber-300">Variance (Overfitting)</span>
                <span className="text-slate-200">{formatNum(fitBundle.variance, 4)}</span>
              </div>
              <div className="w-full h-2.5 rounded-full bg-[#090D16] overflow-hidden">
                <div
                  className="h-full bg-amber-400 transition-all duration-150"
                  style={{ width: pct(fitBundle.variance) }}
                />
              </div>
            </div>

            <div>
              <div className="flex justify-between text-xs font-mono mb-1 tabular-nums">
                <span className="text-rose-300 font-semibold">Total Expected MSE</span>
                <span className="text-white font-semibold">{formatNum(fitBundle.totalMse, 4)}</span>
              </div>
              <div className="w-full h-2.5 rounded-full bg-[#090D16] overflow-hidden">
                <div
                  className="h-full bg-gradient-to-r from-sky-400 via-amber-400 to-rose-400 transition-all duration-150"
                  style={{ width: pct(fitBundle.totalMse) }}
                />
              </div>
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
              const pts = samplesRef.current;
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
                const pt = samplesRef.current[dragRef.current.idx];
                if (pt) {
                  const { wx, wy } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
                  pt.x = clamp(wx, -2.3, 2.3);
                  pt.y = clamp(wy, -5, 5);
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
          Drag points or click to add &bull; High degree increases amber variance fan-out
        </div>
      </div>

      <DataImportModal
        open={importOpen}
        onClose={() => setImportOpen(false)}
        labTitle="Bias-Variance & Regularization"
        schema="target_xy"
        initialDataset={droppedDataset}
        hasActiveImport={Boolean(activeImportName)}
        onRestoreSynthetic={resample}
        onApply={handleApplyImport}
      />
    </div>
  );
};
