import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  Compass,
  FlipHorizontal,
  Grid,
  RotateCcw,
  Sliders,
} from 'lucide-react';
import { reportLabMetrics } from '../challenges/challengeBus';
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
import { clamp, formatNum, lerp } from '../utils/safeMath';

export interface LinearAlgebraProps {
  fpsTarget: FpsTarget;
  isPlaying: boolean;
  speed: number;
  stepSignal: number;
  resetSignal: number;
  matrix: [number, number, number, number]; // [a, b, c, d] -> [[a, b], [c, d]]
  onMatrixChange: (m: [number, number, number, number]) => void;
  onTelemetry: (t: TelemetrySnapshot) => void;
}

interface SpectralAnalysis {
  det: number;
  trace: number;
  discriminant: number;
  isComplex: boolean;
  realPart: number;
  imagPart: number;
  lambda1: number;
  lambda2: number;
  eigenvec1: [number, number] | null;
  eigenvec2: [number, number] | null;
  sigma1: number;
  sigma2: number;
  u1: [number, number];
  u2: [number, number];
  v1: [number, number];
  v2: [number, number];
}

const DEFAULT_VP: Viewport2D = { centerX: 0, centerY: 0, scale: 95 };

const MATRIX_PRESETS: Array<{ name: string; mat: [number, number, number, number] }> = [
  { name: 'Identity', mat: [1, 0, 0, 1] },
  { name: 'Shear X', mat: [1, 1.2, 0, 1] },
  { name: 'Rotate 45°', mat: [0.707, -0.707, 0.707, 0.707] },
  { name: 'Squeeze', mat: [2.0, 0, 0, 0.5] },
  { name: 'Reflection', mat: [0, 1, 1, 0] },
  { name: 'Singular', mat: [1.5, 1.0, 0.75, 0.5] },
  { name: 'Spiral', mat: [1.1, -0.8, 0.8, 1.1] },
];

function normalizeVec(x: number, y: number): [number, number] {
  const len = Math.hypot(x, y);
  if (len < 1e-9) return [1, 0];
  return [x / len, y / len];
}

function findEigenvector(a: number, b: number, c: number, d: number, lambda: number): [number, number] {
  // Solve (A - lambda I)v = 0
  const m00 = a - lambda;
  const m01 = b;
  const m10 = c;
  const m11 = d - lambda;
  const r1Norm = Math.hypot(m00, m01);
  const r2Norm = Math.hypot(m10, m11);
  if (r1Norm >= r2Norm && r1Norm > 1e-8) {
    return normalizeVec(-m01, m00);
  }
  if (r2Norm > 1e-8) {
    return normalizeVec(-m11, m10);
  }
  return [1, 0];
}

function analyzeMatrix(mat: [number, number, number, number]): SpectralAnalysis {
  const [a, b, c, d] = mat;
  const det = a * d - b * c;
  const trace = a + d;
  const disc = trace * trace - 4 * det;

  let isComplex = false;
  let realPart = trace * 0.5;
  let imagPart = 0;
  let lambda1 = 0;
  let lambda2 = 0;
  let eigenvec1: [number, number] | null = null;
  let eigenvec2: [number, number] | null = null;

  if (disc < -1e-7) {
    isComplex = true;
    imagPart = Math.sqrt(-disc) * 0.5;
  } else {
    const sq = Math.sqrt(Math.max(0, disc));
    lambda1 = (trace + sq) * 0.5;
    lambda2 = (trace - sq) * 0.5;
    eigenvec1 = findEigenvector(a, b, c, d, lambda1);
    eigenvec2 =
      Math.abs(lambda1 - lambda2) < 1e-6 && Math.abs(b) + Math.abs(c) < 1e-6
        ? [0, 1]
        : findEigenvector(a, b, c, d, lambda2);
  }

  // Exact 2x2 SVD via A^T A symmetric eigendecomposition
  const g00 = a * a + c * c;
  const g01 = a * b + c * d;
  const g11 = b * b + d * d;
  const gTrace = g00 + g11;
  const gDet = g00 * g11 - g01 * g01;
  const gDisc = Math.sqrt(Math.max(0, gTrace * gTrace - 4 * gDet));
  const e1 = Math.max(0, (gTrace + gDisc) * 0.5);
  const e2 = Math.max(0, (gTrace - gDisc) * 0.5);
  const sigma1 = Math.sqrt(e1);
  const sigma2 = Math.sqrt(e2);

  let v1: [number, number];
  if (Math.abs(g01) > 1e-8 || Math.abs(g00 - e1) > 1e-8) {
    v1 = normalizeVec(g01, e1 - g00);
    if (Math.hypot(g01, e1 - g00) < 1e-8) {
      v1 = normalizeVec(e1 - g11, g01);
    }
  } else {
    v1 = [1, 0];
  }
  const v2: [number, number] = [-v1[1], v1[0]];

  const av1x = a * v1[0] + b * v1[1];
  const av1y = c * v1[0] + d * v1[1];
  const u1 = sigma1 > 1e-7 ? normalizeVec(av1x, av1y) : [1, 0] as [number, number];

  const av2x = a * v2[0] + b * v2[1];
  const av2y = c * v2[0] + d * v2[1];
  const u2 =
    sigma2 > 1e-7
      ? normalizeVec(av2x, av2y)
      : ([-u1[1], u1[0]] as [number, number]);

  return {
    det,
    trace,
    discriminant: disc,
    isComplex,
    realPart,
    imagPart,
    lambda1,
    lambda2,
    eigenvec1,
    eigenvec2,
    sigma1,
    sigma2,
    u1,
    u2,
    v1,
    v2,
  };
}

function drawArrow(
  ctx: CanvasRenderingContext2D,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  color: string,
  width = 2.6,
  headSize = 9
) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len < 2) return;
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
  ctx.lineTo(x2 - headSize * Math.cos(ang - 0.38), y2 - headSize * Math.sin(ang - 0.38));
  ctx.lineTo(x2 - headSize * Math.cos(ang + 0.38), y2 - headSize * Math.sin(ang + 0.38));
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

export const LinearAlgebraLab: React.FC<LinearAlgebraProps> = ({
  fpsTarget,
  isPlaying,
  speed,
  stepSignal,
  resetSignal,
  matrix,
  onMatrixChange,
  onTelemetry,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const size = useHiDPICanvas(canvasRef);
  const spaceDown = useSpacePanKey();
  const { viewportRef, version: vpVersion, resetView, zoomAt, panByPixels, bindTouchGestures } =
    useViewportPanZoom(DEFAULT_VP);

  const [morphT, setMorphT] = useState(1.0);
  const [showWarpedGrid, setShowWarpedGrid] = useState(true);
  const [showEigen, setShowEigen] = useState(true);
  const [showSVD, setShowSVD] = useState(true);
  const [showDeterminantArea, setShowDeterminantArea] = useState(true);

  // Smoothly animated display matrix toward target matrix (or morphed by morphT)
  const targetMatRef = useRef<[number, number, number, number]>(matrix);
  targetMatRef.current = matrix;
  const displayMatRef = useRef<[number, number, number, number]>([...matrix]);
  const isDirectDragRef = useRef(false);
  const morphTRef = useRef(morphT);
  morphTRef.current = morphT;

  const lastResetRef = useRef(resetSignal);
  useEffect(() => {
    if (resetSignal !== lastResetRef.current) {
      lastResetRef.current = resetSignal;
      onMatrixChange([1.5, 0.5, -0.3, 1.2]);
      setMorphT(1.0);
      resetView();
    }
  }, [resetSignal, onMatrixChange, resetView]);

  const spectral = useMemo(() => {
    const m: [number, number, number, number] = [
      lerp(1, matrix[0], morphT),
      lerp(0, matrix[1], morphT),
      lerp(0, matrix[2], morphT),
      lerp(1, matrix[3], morphT),
    ];
    return analyzeMatrix(m);
  }, [matrix, morphT]);

  useEffect(() => {
    reportLabMetrics(3, {
      det: spectral.det,
      trace: spectral.trace,
      isComplex: spectral.isComplex,
      sigma1: spectral.sigma1,
      sigma2: spectral.sigma2,
      isSingular: Math.abs(spectral.det) <= 1e-4,
    });
  }, [spectral]);

  // Smooth interpolation step
  const handleFixedStep = useCallback((dt: number) => {
    const t = morphTRef.current;
    const goal: [number, number, number, number] = [
      lerp(1, targetMatRef.current[0], t),
      lerp(0, targetMatRef.current[1], t),
      lerp(0, targetMatRef.current[2], t),
      lerp(1, targetMatRef.current[3], t),
    ];

    if (isDirectDragRef.current) {
      displayMatRef.current = goal;
      return;
    }

    const alpha = 1 - Math.exp(-14 * dt);
    const cur = displayMatRef.current;
    displayMatRef.current = [
      lerp(cur[0], goal[0], alpha),
      lerp(cur[1], goal[1], alpha),
      lerp(cur[2], goal[2], alpha),
      lerp(cur[3], goal[3], alpha),
    ];
  }, []);

  const handleRender = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const { width, height, dpr } = size;
    const vp = viewportRef.current;
    const theme = getCanvasTheme();
    const [a, b, c, d] = displayMatRef.current;
    const spec = analyzeMatrix([a, b, c, d]);

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = theme.bg;
    ctx.fillRect(0, 0, width, height);

    drawScientificGrid(ctx, width, height, vp);

    const mapPt = (x: number, y: number) =>
      worldToScreen(a * x + b * y, c * x + d * y, vp, width, height);
    const origin = worldToScreen(0, 0, vp, width, height);

    // 1. Warped Transformation Grid Overlay
    if (showWarpedGrid) {
      ctx.save();
      ctx.lineWidth = 1;
      const gridRange = 8;
      // Lines parallel to transformed j-hat (constant x)
      ctx.strokeStyle = 'rgba(34, 211, 238, 0.14)';
      ctx.beginPath();
      for (let gx = -gridRange; gx <= gridRange; gx++) {
        const p1 = mapPt(gx, -gridRange);
        const p2 = mapPt(gx, gridRange);
        ctx.moveTo(p1.sx, p1.sy);
        ctx.lineTo(p2.sx, p2.sy);
      }
      ctx.stroke();

      // Lines parallel to transformed i-hat (constant y)
      ctx.strokeStyle = 'rgba(52, 211, 153, 0.14)';
      ctx.beginPath();
      for (let gy = -gridRange; gy <= gridRange; gy++) {
        const p1 = mapPt(-gridRange, gy);
        const p2 = mapPt(gridRange, gy);
        ctx.moveTo(p1.sx, p1.sy);
        ctx.lineTo(p2.sx, p2.sy);
      }
      ctx.stroke();
      ctx.restore();
    }

    // 2. Unit Parallelogram (Determinant area)
    if (showDeterminantArea) {
      const p00 = origin;
      const p10 = mapPt(1, 0);
      const p11 = mapPt(1, 1);
      const p01 = mapPt(0, 1);

      const isFlipped = spec.det < -1e-4;
      const isSingular = Math.abs(spec.det) <= 1e-4;

      ctx.save();
      ctx.beginPath();
      ctx.moveTo(p00.sx, p00.sy);
      ctx.lineTo(p10.sx, p10.sy);
      ctx.lineTo(p11.sx, p11.sy);
      ctx.lineTo(p01.sx, p01.sy);
      ctx.closePath();
      ctx.fillStyle = isSingular
        ? 'rgba(245, 158, 11, 0.25)'
        : isFlipped
        ? 'rgba(244, 63, 94, 0.22)'
        : 'rgba(34, 211, 238, 0.16)';
      ctx.fill();
      ctx.strokeStyle = isFlipped
        ? 'rgba(244, 63, 94, 0.7)'
        : 'rgba(34, 211, 238, 0.55)';
      ctx.lineWidth = 1.4;
      ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.restore();
    }

    // 3. Unit Circle -> SVD Ellipse (U Σ V^T)
    if (showSVD) {
      // Original unit circle (dashed)
      ctx.save();
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
      ctx.lineWidth = 1.3;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.arc(origin.sx, origin.sy, vp.scale, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);

      // Transformed ellipse A(cos θ, sin θ)
      ctx.strokeStyle = theme.curveQuaternary;
      ctx.lineWidth = 2.1;
      ctx.shadowColor = theme.curveQuaternary;
      ctx.shadowBlur = theme.isLight ? 0 : 7;
      ctx.beginPath();
      const N = 120;
      for (let i = 0; i <= N; i++) {
        const th = (i / N) * Math.PI * 2;
        const sp = mapPt(Math.cos(th), Math.sin(th));
        if (i === 0) ctx.moveTo(sp.sx, sp.sy);
        else ctx.lineTo(sp.sx, sp.sy);
      }
      ctx.stroke();
      ctx.shadowBlur = 0;

      // SVD principal semi-axes σ₁ u₁ and σ₂ u₂
      const s1Tip = worldToScreen(
        spec.sigma1 * spec.u1[0],
        spec.sigma1 * spec.u1[1],
        vp,
        width,
        height
      );
      const s2Tip = worldToScreen(
        spec.sigma2 * spec.u2[0],
        spec.sigma2 * spec.u2[1],
        vp,
        width,
        height
      );
      drawArrow(ctx, origin.sx, origin.sy, s1Tip.sx, s1Tip.sy, '#e879f9', 1.8, 7);
      drawArrow(ctx, origin.sx, origin.sy, s2Tip.sx, s2Tip.sy, '#a78bfa', 1.8, 7);

      ctx.font = 'bold 11px ui-monospace, monospace';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'alphabetic';
      ctx.fillStyle = theme.curveQuaternary;
      ctx.fillText(`σ₁=${spec.sigma1.toFixed(2)}`, s1Tip.sx + 6, s1Tip.sy - 4);
      if (spec.sigma2 > 0.05) {
        ctx.fillStyle = theme.curveQuaternary;
        ctx.fillText(`σ₂=${spec.sigma2.toFixed(2)}`, s2Tip.sx + 6, s2Tip.sy - 4);
      }
      ctx.restore();
    }

    // 4. Eigenvalue Span Lines & Eigenvectors
    if (showEigen && !spec.isComplex && spec.eigenvec1 && spec.eigenvec2) {
      const spanScale = 20;
      const drawEigen = (
        vec: [number, number],
        lambda: number,
        lineCol: string,
        vecCol: string,
        label: string
      ) => {
        const pNeg = worldToScreen(
          -vec[0] * spanScale,
          -vec[1] * spanScale,
          vp,
          width,
          height
        );
        const pPos = worldToScreen(
          vec[0] * spanScale,
          vec[1] * spanScale,
          vp,
          width,
          height
        );
        ctx.save();
        ctx.strokeStyle = lineCol;
        ctx.lineWidth = 1.2;
        ctx.setLineDash([6, 5]);
        ctx.beginPath();
        ctx.moveTo(pNeg.sx, pNeg.sy);
        ctx.lineTo(pPos.sx, pPos.sy);
        ctx.stroke();
        ctx.restore();

        const tip = worldToScreen(vec[0] * lambda, vec[1] * lambda, vp, width, height);
        drawArrow(ctx, origin.sx, origin.sy, tip.sx, tip.sy, vecCol, 2.2, 8);
        ctx.save();
        ctx.font = 'bold 11px ui-monospace, monospace';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'alphabetic';
        ctx.fillStyle = vecCol;
        ctx.fillText(`${label}=${lambda.toFixed(2)}`, tip.sx + 8, tip.sy + 4);
        ctx.restore();
      };

      drawEigen(spec.eigenvec1, spec.lambda1, 'rgba(217, 119, 6, 0.35)', theme.curveTertiary, 'λ₁');
      drawEigen(spec.eigenvec2, spec.lambda2, 'rgba(234, 88, 12, 0.35)', theme.curveAccent, 'λ₂');
    }

    // 5. Basis Vectors î (Cyan) and ĵ (Emerald) with draggable handles
    const iTip = worldToScreen(a, c, vp, width, height);
    const jTip = worldToScreen(b, d, vp, width, height);

    drawArrow(ctx, origin.sx, origin.sy, iTip.sx, iTip.sy, '#22d3ee', 3.2, 11);
    drawArrow(ctx, origin.sx, origin.sy, jTip.sx, jTip.sy, '#34d399', 3.2, 11);

    // Draggable handle halos
    for (const [tip, col, lbl] of [
      [iTip, '#22d3ee', `î (${a.toFixed(2)}, ${c.toFixed(2)})`],
      [jTip, '#34d399', `ĵ (${b.toFixed(2)}, ${d.toFixed(2)})`],
    ] as const) {
      ctx.save();
      ctx.fillStyle = '#090D16';
      ctx.strokeStyle = col;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(tip.sx, tip.sy, 6.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.font = 'bold 11px ui-monospace, monospace';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'alphabetic';
      ctx.fillStyle = col;
      ctx.fillText(lbl, tip.sx + 10, tip.sy - 8);
      ctx.restore();
    }

    ctx.restore();
  }, [size, viewportRef, vpVersion, showWarpedGrid, showDeterminantArea, showSVD, showEigen]);

  const { stepOnce } = useSimulationLoop({
    fpsTarget,
    isPlaying,
    speed,
    fixedStepSec: 1 / 60,
    onFixedStep: handleFixedStep,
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

  // Pointer dragging for î, ĵ, or Pan
  const dragModeRef = useRef<'none' | 'ihat' | 'jhat' | 'pan'>('none');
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

    if (e.button === 1 || spaceDown) {
      dragModeRef.current = 'pan';
      return;
    }

    const vp = viewportRef.current;
    const [a, b, c, d] = displayMatRef.current;
    const iTip = worldToScreen(a, c, vp, size.width, size.height);
    const jTip = worldToScreen(b, d, vp, size.width, size.height);

    if (Math.hypot(sx - iTip.sx, sy - iTip.sy) < 18) {
      dragModeRef.current = 'ihat';
      isDirectDragRef.current = true;
      setMorphT(1.0);
      return;
    }
    if (Math.hypot(sx - jTip.sx, sy - jTip.sy) < 18) {
      dragModeRef.current = 'jhat';
      isDirectDragRef.current = true;
      setMorphT(1.0);
      return;
    }
    dragModeRef.current = 'pan';
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const dx = sx - lastMouseRef.current.x;
    const dy = sy - lastMouseRef.current.y;
    lastMouseRef.current = { x: sx, y: sy };

    if (dragModeRef.current === 'ihat') {
      const { wx, wy } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
      const nx = Number(clamp(wx, -6, 6).toFixed(2));
      const ny = Number(clamp(wy, -6, 6).toFixed(2));
      onMatrixChange([nx, matrix[1], ny, matrix[3]]);
    } else if (dragModeRef.current === 'jhat') {
      const { wx, wy } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
      const nx = Number(clamp(wx, -6, 6).toFixed(2));
      const ny = Number(clamp(wy, -6, 6).toFixed(2));
      onMatrixChange([matrix[0], nx, matrix[2], ny]);
    } else if (dragModeRef.current === 'pan') {
      panByPixels(dx, dy);
    }
  };

  const handleMouseUp = () => {
    dragModeRef.current = 'none';
    isDirectDragRef.current = false;
  };

  const updateEntry = (idx: 0 | 1 | 2 | 3, val: number) => {
    if (!Number.isFinite(val)) return;
    const next: [number, number, number, number] = [...matrix] as [number, number, number, number];
    next[idx] = clamp(val, -6, 6);
    onMatrixChange(next);
  };

  const isSingular = Math.abs(spectral.det) <= 1e-4;
  const isFlipped = spectral.det < -1e-4;
  const condNum =
    spectral.sigma2 > 1e-6 ? spectral.sigma1 / spectral.sigma2 : Infinity;

  return (
    <div className="flex flex-col lg:flex-row w-full h-full overflow-hidden bg-[#090D16]">
      {/* Left Sidebar */}
      <aside className="w-full lg:w-[360px] shrink-0 bg-[#111827] border-b lg:border-b-0 lg:border-r border-[#1F2937] flex flex-col max-h-[46vh] lg:max-h-full overflow-y-auto">
        {/* Matrix Editor */}
        <div className="p-3.5 border-b border-[#1F2937] space-y-3">
          <div className="flex items-center justify-between gap-2">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Transformation Matrix A (2×2)
            </span>
            <MatrixPastePopover mode="2x2" onApply2x2={onMatrixChange} />
          </div>
          <div className="flex items-center justify-end">
            <span className="text-[10px] text-slate-400 font-mono">
              <span className="text-cyan-400">col₁=î</span> &bull;{' '}
              <span className="text-emerald-400">col₂=ĵ</span>
            </span>
          </div>

          <div className="flex items-center justify-center gap-2 p-3 rounded-xl bg-[#090D16] border border-[#1F2937]">
            <div className="w-2 h-24 border-l-2 border-t-2 border-b-2 border-slate-500 rounded-l" />
            <div className="grid grid-cols-2 gap-2.5">
              {([
                { idx: 0 as const, lbl: 'a (îₓ)', border: 'focus:border-cyan-400 border-cyan-500/35 text-cyan-200' },
                { idx: 1 as const, lbl: 'b (ĵₓ)', border: 'focus:border-emerald-400 border-emerald-500/35 text-emerald-200' },
                { idx: 2 as const, lbl: 'c (îᵧ)', border: 'focus:border-cyan-400 border-cyan-500/35 text-cyan-200' },
                { idx: 3 as const, lbl: 'd (ĵᵧ)', border: 'focus:border-emerald-400 border-emerald-500/35 text-emerald-200' },
              ]).map((cell) => (
                <div key={cell.idx} className="flex flex-col items-center">
                  <span className="text-[9px] text-slate-500 font-mono mb-0.5">{cell.lbl}</span>
                  <input
                    type="number"
                    step="0.1"
                    min={-6}
                    max={6}
                    value={matrix[cell.idx]}
                    onChange={(e) => updateEntry(cell.idx, Number(e.target.value))}
                    className={`w-20 px-2 py-1.5 rounded-lg bg-[#111827] border text-center font-mono text-sm focus:outline-none tabular-nums ${cell.border}`}
                  />
                </div>
              ))}
            </div>
            <div className="w-2 h-24 border-r-2 border-t-2 border-b-2 border-slate-500 rounded-r" />
          </div>

          {/* Smooth Morph Interpolation Slider */}
          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-300 inline-flex items-center gap-1">
                <Sliders className="w-3 h-3 text-cyan-400" /> Morph (I → A)
              </span>
              <span className="font-mono text-cyan-300 tabular-nums">{(morphT * 100).toFixed(0)}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={morphT}
              onChange={(e) => setMorphT(Number(e.target.value))}
              className="w-full"
            />
          </div>

          {/* Presets */}
          <div className="flex flex-wrap gap-1.5">
            {MATRIX_PRESETS.map((p) => (
              <button
                key={p.name}
                type="button"
                onClick={() => {
                  setMorphT(1.0);
                  onMatrixChange([...p.mat]);
                }}
                className="px-2 py-1 rounded-md bg-[#0D1320] hover:bg-[#192338] border border-[#1F2937] text-[11px] text-slate-300 transition-colors"
              >
                {p.name}
              </button>
            ))}
          </div>
        </div>

        {/* Geometric & Spectral Readouts */}
        <div className="p-3.5 border-b border-[#1F2937] space-y-2.5">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Spectral &amp; Geometric Properties
          </div>

          <div className="grid grid-cols-2 gap-2">
            <div className="p-2.5 rounded-lg bg-[#0D1320] border border-[#1F2937]">
              <div className="text-[10px] text-slate-400">Determinant det(A)</div>
              <div
                className={`font-mono text-sm font-semibold tabular-nums mt-0.5 ${
                  isSingular
                    ? 'text-amber-300'
                    : isFlipped
                    ? 'text-rose-400'
                    : 'text-cyan-300'
                }`}
              >
                {formatNum(spectral.det, 3)}
              </div>
            </div>
            <div className="p-2.5 rounded-lg bg-[#0D1320] border border-[#1F2937]">
              <div className="text-[10px] text-slate-400">Trace tr(A)</div>
              <div className="font-mono text-sm font-semibold text-slate-100 tabular-nums mt-0.5">
                {formatNum(spectral.trace, 3)}
              </div>
            </div>
          </div>

          {isFlipped && (
            <div className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg bg-rose-500/15 border border-rose-500/40 text-rose-300 text-xs">
              <FlipHorizontal className="w-4 h-4 shrink-0" />
              <span>Orientation Flipped (det &lt; 0)</span>
            </div>
          )}

          {isSingular && (
            <div className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg bg-amber-500/15 border border-amber-500/40 text-amber-300 text-xs">
              <AlertCircle className="w-4 h-4 shrink-0" />
              <span>Singular Matrix — Rank Collapse to 1D/0D</span>
            </div>
          )}

          {/* Eigenvalues */}
          <div className="p-2.5 rounded-lg bg-[#0D1320] border border-[#1F2937] space-y-1">
            <div className="text-[10px] uppercase tracking-wider text-slate-400 font-semibold">
              Eigenvalues (λ₁, λ₂)
            </div>
            {spectral.isComplex ? (
              <div className="space-y-1">
                <div className="font-mono text-xs text-violet-300 tabular-nums">
                  λ = {spectral.realPart.toFixed(2)} ± {spectral.imagPart.toFixed(2)}i
                </div>
                <div className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded bg-violet-500/15 border border-violet-500/35 text-violet-200 text-[11px]">
                  <Compass className="w-3 h-3" /> Complex Conjugate Eigenvalues
                </div>
              </div>
            ) : (
              <div className="font-mono text-xs text-amber-300 tabular-nums flex gap-4">
                <span>λ₁ = {formatNum(spectral.lambda1, 3)}</span>
                <span>λ₂ = {formatNum(spectral.lambda2, 3)}</span>
              </div>
            )}
          </div>

          {/* SVD */}
          <div className="p-2.5 rounded-lg bg-[#0D1320] border border-[#1F2937] space-y-1">
            <div className="text-[10px] uppercase tracking-wider text-slate-400 font-semibold">
              SVD Singular Values (U Σ Vᵀ)
            </div>
            <div className="font-mono text-xs text-fuchsia-300 tabular-nums flex justify-between">
              <span>σ₁ = {formatNum(spectral.sigma1, 3)}</span>
              <span>σ₂ = {formatNum(spectral.sigma2, 3)}</span>
              <span className="text-slate-400">
                κ = {Number.isFinite(condNum) ? formatNum(condNum, 2) : '∞'}
              </span>
            </div>
          </div>
        </div>

        {/* Visual Overlays */}
        <div className="p-3.5 space-y-2">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            <Grid className="w-3.5 h-3.5 text-cyan-400" />
            Geometric Overlays
          </div>
          <div className="grid grid-cols-2 gap-2 text-xs">
            <label className="inline-flex items-center gap-1.5 text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={showWarpedGrid}
                onChange={(e) => setShowWarpedGrid(e.target.checked)}
                className="rounded border-slate-600 bg-slate-800 text-cyan-500"
              />
              Warped Grid
            </label>
            <label className="inline-flex items-center gap-1.5 text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={showDeterminantArea}
                onChange={(e) => setShowDeterminantArea(e.target.checked)}
                className="rounded border-slate-600 bg-slate-800 text-cyan-500"
              />
              Det Area
            </label>
            <label className="inline-flex items-center gap-1.5 text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={showEigen}
                onChange={(e) => setShowEigen(e.target.checked)}
                className="rounded border-slate-600 bg-slate-800 text-cyan-500"
              />
              Eigenvectors
            </label>
            <label className="inline-flex items-center gap-1.5 text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={showSVD}
                onChange={(e) => setShowSVD(e.target.checked)}
                className="rounded border-slate-600 bg-slate-800 text-cyan-500"
              />
              SVD Ellipse
            </label>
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
              const vp = viewportRef.current;
              const [a, b, c, d] = displayMatRef.current;
              const iTip = worldToScreen(a, c, vp, size.width, size.height);
              const jTip = worldToScreen(b, d, vp, size.width, size.height);
              if (Math.hypot(sx - iTip.sx, sy - iTip.sy) < hitRadius) {
                dragModeRef.current = 'ihat';
                isDirectDragRef.current = true;
                setMorphT(1.0);
                return true;
              }
              if (Math.hypot(sx - jTip.sx, sy - jTip.sy) < hitRadius) {
                dragModeRef.current = 'jhat';
                isDirectDragRef.current = true;
                setMorphT(1.0);
                return true;
              }
              return false;
            },
            onMove: (sx, sy) => {
              const { wx, wy } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
              const nx = Number(clamp(wx, -6, 6).toFixed(2));
              const ny = Number(clamp(wy, -6, 6).toFixed(2));
              if (dragModeRef.current === 'ihat') {
                onMatrixChange([nx, matrix[1], ny, matrix[3]]);
              } else if (dragModeRef.current === 'jhat') {
                onMatrixChange([matrix[0], nx, matrix[2], ny]);
              }
            },
            onEnd: () => {
              dragModeRef.current = 'none';
              isDirectDragRef.current = false;
            },
            onCancel: () => {
              dragModeRef.current = 'none';
              isDirectDragRef.current = false;
            },
          })}
          className={`w-full h-full block ${
            spaceDown ? 'cursor-grab active:cursor-grabbing' : 'cursor-crosshair'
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
          Drag cyan î or emerald ĵ tips &bull; Scroll to zoom &bull; Drag background to pan
        </div>
      </div>
    </div>
  );
};
