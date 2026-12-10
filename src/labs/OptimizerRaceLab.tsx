import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Crosshair,
  Flag,
  RotateCcw,
  Sparkles,
  Trophy,
} from 'lucide-react';
import { reportLabMetrics } from '../challenges/challengeBus';
import { compileExpression, gradient2D } from '../engine/mathEngine';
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
import {
  clamp,
  clampMagnitude,
  clampVec2,
  formatNum,
  SAFE_EPS,
  SAFE_LIMIT,
} from '../utils/safeMath';
import type { SurfaceId } from '../utils/urlState';

export interface OptimizerRaceProps {
  fpsTarget: FpsTarget;
  isPlaying: boolean;
  speed: number;
  stepSignal: number;
  resetSignal: number;
  surface: SurfaceId;
  onSurfaceChange: (s: SurfaceId) => void;
  customExpr: string;
  onCustomExprChange: (v: string) => void;
  lr: number;
  onLrChange: (v: number) => void;
  beta: number;
  onBetaChange: (v: number) => void;
  noise: number;
  onNoiseChange: (v: number) => void;
  startX: number;
  startY: number;
  onStartChange: (x: number, y: number) => void;
  onTelemetry: (t: TelemetrySnapshot) => void;
}

type OptimizerId = 'sgd' | 'momentum' | 'nesterov' | 'adagrad' | 'rmsprop' | 'adam';

interface OptimizerConfig {
  id: OptimizerId;
  name: string;
  color: string;
}

const OPTIMIZERS: OptimizerConfig[] = [
  { id: 'sgd', name: 'Vanilla SGD', color: '#e2e8f0' },
  { id: 'momentum', name: 'Momentum', color: '#22d3ee' },
  { id: 'nesterov', name: 'Nesterov (NAG)', color: '#34d399' },
  { id: 'adagrad', name: 'AdaGrad', color: '#a78bfa' },
  { id: 'rmsprop', name: 'RMSprop', color: '#fbbf24' },
  { id: 'adam', name: 'Adam', color: '#fb7185' },
];

interface OptimizerState {
  id: OptimizerId;
  x: number;
  y: number;
  vx: number;
  vy: number;
  sx: number; // accumulated squared grad x
  sy: number; // accumulated squared grad y
  mx: number; // Adam 1st moment
  my: number;
  step: number;
  loss: number;
  gradX: number;
  gradY: number;
  status: 'running' | 'converged' | 'diverged';
  trail: Array<{ x: number; y: number }>;
  lossHistory: number[];
}

interface SurfaceDef {
  id: SurfaceId;
  label: string;
  formulaLabel: string;
  defaultStart: [number, number];
}

const SURFACES: SurfaceDef[] = [
  {
    id: 'rosenbrock',
    label: 'Rosenbrock Valley',
    formulaLabel: '0.25(1 - x)² + 4(y - x²)²',
    defaultStart: [-1.6, 1.8],
  },
  {
    id: 'saddle',
    label: 'Saddle Point',
    formulaLabel: 'x² - y² + 0.12(x⁴ + y⁴)',
    defaultStart: [-1.8, 0.08],
  },
  {
    id: 'himmelblau',
    label: "Himmelblau's Multi-Minima",
    formulaLabel: '0.02((x² + y - 11)² + (x + y² - 7)²)',
    defaultStart: [-0.2, -0.3],
  },
  {
    id: 'ravine',
    label: 'Ill-Conditioned Ravine',
    formulaLabel: '0.12x² + 4.5y²',
    defaultStart: [-2.8, 1.4],
  },
  {
    id: 'rastrigin',
    label: 'Rastrigin Non-Convex',
    formulaLabel: '1.6 + 0.22(x² + y²) - 0.8(cos(2.4x) + cos(2.4y))',
    defaultStart: [-2.1, 2.0],
  },
  {
    id: 'custom',
    label: 'Custom f(x, y)',
    formulaLabel: 'User / Tab 1 Expression',
    defaultStart: [-1.5, 1.5],
  },
];

const DEFAULT_VP: Viewport2D = { centerX: 0, centerY: 0, scale: 78 };

function createInitialStates(x0: number, y0: number, evalLoss: (x: number, y: number) => number): OptimizerState[] {
  const loss0 = evalLoss(x0, y0);
  return OPTIMIZERS.map((opt) => ({
    id: opt.id,
    x: x0,
    y: y0,
    vx: 0,
    vy: 0,
    sx: 0,
    sy: 0,
    mx: 0,
    my: 0,
    step: 0,
    loss: Number.isFinite(loss0) ? loss0 : 0,
    gradX: 0,
    gradY: 0,
    status: 'running',
    trail: [{ x: x0, y: y0 }],
    lossHistory: [Number.isFinite(loss0) ? loss0 : 0],
  }));
}

function heatMapColor(norm: number): [number, number, number] {
  const t = clamp(norm, 0, 1);
  // Dark abyss -> indigo -> teal -> amber
  if (t < 0.35) {
    const u = t / 0.35;
    return [Math.round(12 + u * 16), Math.round(18 + u * 35), Math.round(42 + u * 62)];
  }
  if (t < 0.7) {
    const u = (t - 0.35) / 0.35;
    return [Math.round(28 + u * 12), Math.round(53 + u * 90), Math.round(104 + u * 40)];
  }
  const u = (t - 0.7) / 0.3;
  return [Math.round(40 + u * 185), Math.round(143 + u * 10), Math.round(144 - u * 95)];
}

export const OptimizerRaceLab: React.FC<OptimizerRaceProps> = ({
  fpsTarget,
  isPlaying,
  speed,
  stepSignal,
  resetSignal,
  surface,
  onSurfaceChange,
  customExpr,
  onCustomExprChange,
  lr,
  onLrChange,
  beta,
  onBetaChange,
  noise,
  onNoiseChange,
  startX,
  startY,
  onStartChange,
  onTelemetry,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const sparkCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenKeyRef = useRef<string>('');

  const size = useHiDPICanvas(canvasRef);
  const spaceDown = useSpacePanKey();
  const { viewportRef, version: vpVersion, resetView, zoomAt, panByPixels, bindTouchGestures } =
    useViewportPanZoom(DEFAULT_VP);

  const [enabled, setEnabled] = useState<Record<OptimizerId, boolean>>({
    sgd: true,
    momentum: true,
    nesterov: true,
    adagrad: true,
    rmsprop: true,
    adam: true,
  });
  const [showGradVec, setShowGradVec] = useState(true);
  const [showVelVec, setShowVelVec] = useState(true);

  // Compiled custom expression
  const compiledCustom = useMemo(() => compileExpression(customExpr, false), [customExpr]);

  // Surface evaluator + analytical/numerical gradient
  const evaluateSurface = useCallback(
    (x: number, y: number): number => {
      switch (surface) {
        case 'rosenbrock':
          return 0.25 * (1 - x) * (1 - x) + 4 * (y - x * x) * (y - x * x);
        case 'saddle':
          return x * x - y * y + 0.12 * (x * x * x * x + y * y * y * y);
        case 'himmelblau': {
          const a = x * x + y - 11;
          const b = x + y * y - 7;
          return 0.02 * (a * a + b * b);
        }
        case 'ravine':
          return 0.12 * x * x + 4.5 * y * y;
        case 'rastrigin':
          return (
            1.6 +
            0.22 * (x * x + y * y) -
            0.8 * (Math.cos(2.4 * x) + Math.cos(2.4 * y))
          );
        case 'custom': {
          if (compiledCustom.error) return NaN;
          return compiledCustom.evaluate({ x, y });
        }
      }
    },
    [surface, compiledCustom]
  );

  const evaluateGradient = useCallback(
    (x: number, y: number): { gx: number; gy: number } => {
      switch (surface) {
        case 'rosenbrock': {
          const gx = -0.5 * (1 - x) - 16 * x * (y - x * x);
          const gy = 8 * (y - x * x);
          return { gx, gy };
        }
        case 'saddle': {
          const gx = 2 * x + 0.48 * x * x * x;
          const gy = -2 * y + 0.48 * y * y * y;
          return { gx, gy };
        }
        case 'himmelblau': {
          const a = x * x + y - 11;
          const b = x + y * y - 7;
          return {
            gx: 0.02 * (4 * x * a + 2 * b),
            gy: 0.02 * (2 * a + 4 * y * b),
          };
        }
        case 'ravine':
          return { gx: 0.24 * x, gy: 9.0 * y };
        case 'rastrigin':
          return {
            gx: 0.44 * x + 1.92 * Math.sin(2.4 * x),
            gy: 0.44 * y + 1.92 * Math.sin(2.4 * y),
          };
        case 'custom':
          return gradient2D(evaluateSurface, x, y, 1e-4);
      }
    },
    [surface, evaluateSurface]
  );

  const statesRef = useRef<OptimizerState[]>(
    createInitialStates(startX, startY, evaluateSurface)
  );
  const [leaderboard, setLeaderboard] = useState<OptimizerState[]>(statesRef.current);

  const resetRace = useCallback(
    (nx = startX, ny = startY) => {
      const fresh = createInitialStates(nx, ny, evaluateSurface);
      statesRef.current = fresh;
      setLeaderboard(fresh);
    },
    [startX, startY, evaluateSurface]
  );

  // Reset race when surface, custom expr, or start position changes
  useEffect(() => {
    offscreenKeyRef.current = '';
    resetRace(startX, startY);
  }, [surface, customExpr, startX, startY, resetRace]);

  const lastResetRef = useRef(resetSignal);
  useEffect(() => {
    if (resetSignal !== lastResetRef.current) {
      lastResetRef.current = resetSignal;
      resetRace(startX, startY);
    }
  }, [resetSignal, resetRace, startX, startY]);

  const hyperRef = useRef({ lr, beta, noise, enabled });
  hyperRef.current = { lr, beta, noise, enabled };

  // Fixed timestep optimizer progression (~15 steps per sim-second at 1x speed)
  const stepAccumRef = useRef(0);
  const lastUiSyncRef = useRef(0);

  const advanceOneOptimizerStep = useCallback(() => {
    const { lr: curLr, beta: curBeta, noise: curNoise, enabled: curEnabled } = hyperRef.current;
    const states = statesRef.current;

    // Shared mini-batch noise sample per step so race is fair
    const n1 = curNoise > 0 ? (Math.random() * 2 - 1) * curNoise * 2.5 : 0;
    const n2 = curNoise > 0 ? (Math.random() * 2 - 1) * curNoise * 2.5 : 0;

    for (let i = 0; i < states.length; i++) {
      const st = states[i]!;
      if (!curEnabled[st.id] || st.status !== 'running') continue;

      const rawGrad =
        st.id === 'nesterov'
          ? evaluateGradient(st.x + curBeta * st.vx, st.y + curBeta * st.vy)
          : evaluateGradient(st.x, st.y);

      if (!Number.isFinite(rawGrad.gx) || !Number.isFinite(rawGrad.gy)) {
        st.status = 'diverged';
        continue;
      }

      const gx = clampMagnitude(rawGrad.gx + n1, SAFE_LIMIT);
      const gy = clampMagnitude(rawGrad.gy + n2, SAFE_LIMIT);
      st.gradX = gx;
      st.gradY = gy;

      if (Math.hypot(rawGrad.gx, rawGrad.gy) > SAFE_LIMIT * 0.9) {
        st.status = 'diverged';
        continue;
      }

      let nextX = st.x;
      let nextY = st.y;

      switch (st.id) {
        case 'sgd': {
          st.vx = -curLr * gx;
          st.vy = -curLr * gy;
          nextX = st.x + st.vx;
          nextY = st.y + st.vy;
          break;
        }
        case 'momentum': {
          st.vx = curBeta * st.vx - curLr * gx;
          st.vy = curBeta * st.vy - curLr * gy;
          nextX = st.x + st.vx;
          nextY = st.y + st.vy;
          break;
        }
        case 'nesterov': {
          st.vx = curBeta * st.vx - curLr * gx;
          st.vy = curBeta * st.vy - curLr * gy;
          nextX = st.x + st.vx;
          nextY = st.y + st.vy;
          break;
        }
        case 'adagrad': {
          st.sx = clampMagnitude(st.sx + gx * gx, SAFE_LIMIT * SAFE_LIMIT);
          st.sy = clampMagnitude(st.sy + gy * gy, SAFE_LIMIT * SAFE_LIMIT);
          // Scale AdaGrad LR slightly higher so it remains competitive on 2D surfaces
          const effLr = curLr * 3.0;
          st.vx = -(effLr / (Math.sqrt(st.sx) + SAFE_EPS)) * gx;
          st.vy = -(effLr / (Math.sqrt(st.sy) + SAFE_EPS)) * gy;
          nextX = st.x + st.vx;
          nextY = st.y + st.vy;
          break;
        }
        case 'rmsprop': {
          const rho = 0.9;
          st.sx = rho * st.sx + (1 - rho) * gx * gx;
          st.sy = rho * st.sy + (1 - rho) * gy * gy;
          const effLr = curLr * 2.0;
          st.vx = -(effLr / (Math.sqrt(st.sx) + SAFE_EPS)) * gx;
          st.vy = -(effLr / (Math.sqrt(st.sy) + SAFE_EPS)) * gy;
          nextX = st.x + st.vx;
          nextY = st.y + st.vy;
          break;
        }
        case 'adam': {
          const b1 = curBeta;
          const b2 = 0.999;
          const t = st.step + 1;
          st.mx = b1 * st.mx + (1 - b1) * gx;
          st.my = b1 * st.my + (1 - b1) * gy;
          st.sx = b2 * st.sx + (1 - b2) * gx * gx;
          st.sy = b2 * st.sy + (1 - b2) * gy * gy;
          const mHatX = st.mx / Math.max(SAFE_EPS, 1 - Math.pow(b1, t));
          const mHatY = st.my / Math.max(SAFE_EPS, 1 - Math.pow(b1, t));
          const vHatX = st.sx / Math.max(SAFE_EPS, 1 - Math.pow(b2, t));
          const vHatY = st.sy / Math.max(SAFE_EPS, 1 - Math.pow(b2, t));
          const effLr = curLr * 2.4;
          st.vx = -(effLr / (Math.sqrt(Math.max(0, vHatX)) + SAFE_EPS)) * mHatX;
          st.vy = -(effLr / (Math.sqrt(Math.max(0, vHatY)) + SAFE_EPS)) * mHatY;
          nextX = st.x + st.vx;
          nextY = st.y + st.vy;
          break;
        }
      }

      // Numerical Divergence Guard
      const clamped = clampVec2(nextX, nextY, 45);
      if (clamped.diverged) {
        st.x = clamped.x;
        st.y = clamped.y;
        st.status = 'diverged';
        continue;
      }

      const nextLoss = evaluateSurface(clamped.x, clamped.y);
      if (!Number.isFinite(nextLoss) || Math.abs(nextLoss) > SAFE_LIMIT) {
        st.status = 'diverged';
        continue;
      }

      st.x = clamped.x;
      st.y = clamped.y;
      st.step += 1;
      st.loss = nextLoss;

      st.trail.push({ x: st.x, y: st.y });
      if (st.trail.length > 260) st.trail.shift();

      st.lossHistory.push(nextLoss);
      if (st.lossHistory.length > 180) st.lossHistory.shift();

      // Convergence check (only when noise is off and grad + step are tiny)
      if (
        curNoise === 0 &&
        Math.hypot(rawGrad.gx, rawGrad.gy) < 1e-3 &&
        Math.hypot(st.vx, st.vy) < 1e-4 &&
        st.step > 5
      ) {
        st.status = 'converged';
      }
    }
  }, [evaluateGradient, evaluateSurface]);

  const handleFixedStep = useCallback(
    (dt: number) => {
      stepAccumRef.current += dt * 18; // ~18 optimizer steps/sec at 1x speed
      let ran = false;
      while (stepAccumRef.current >= 1) {
        stepAccumRef.current -= 1;
        advanceOneOptimizerStep();
        ran = true;
      }
      if (ran) {
        const now = performance.now();
        if (now - lastUiSyncRef.current > 90) {
          lastUiSyncRef.current = now;
          setLeaderboard(statesRef.current.map((s) => ({ ...s })));
        }
      }
    },
    [advanceOneOptimizerStep]
  );

  // Render loss sparkline in sidebar
  useEffect(() => {
    const sc = sparkCanvasRef.current;
    if (!sc) return;
    const ctx = sc.getContext('2d');
    if (!ctx) return;
    const w = sc.width;
    const h = sc.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#090D16';
    ctx.fillRect(0, 0, w, h);

    // Find min/max across histories (using log1p of shifted loss)
    let minL = Infinity;
    let maxL = -Infinity;
    let maxLen = 2;
    for (const st of leaderboard) {
      if (!enabled[st.id]) continue;
      if (st.lossHistory.length > maxLen) maxLen = st.lossHistory.length;
      for (const lv of st.lossHistory) {
        if (Number.isFinite(lv)) {
          if (lv < minL) minL = lv;
          if (lv > maxL) maxL = lv;
        }
      }
    }
    if (!Number.isFinite(minL) || !Number.isFinite(maxL)) return;

    const mapY = (v: number) => {
      const shifted = Math.log1p(Math.max(0, v - minL));
      const maxShift = Math.max(1e-4, Math.log1p(Math.max(0, maxL - minL)));
      return h - 6 - (shifted / maxShift) * (h - 12);
    };

    for (const opt of OPTIMIZERS) {
      if (!enabled[opt.id]) continue;
      const st = leaderboard.find((s) => s.id === opt.id);
      if (!st || st.lossHistory.length < 2) continue;
      ctx.strokeStyle = opt.color;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      for (let i = 0; i < st.lossHistory.length; i++) {
        const px = 4 + (i / (maxLen - 1)) * (w - 8);
        const py = clamp(mapY(st.lossHistory[i]!), 4, h - 4);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }
  }, [leaderboard, enabled]);

  // Main Canvas Render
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

    // 1. Offscreen-cached contour heatmap
    const offKey = `${theme.mode}|${surface}|${surface === 'custom' ? customExpr : ''}|${vp.centerX.toFixed(4)}|${vp.centerY.toFixed(4)}|${vp.scale.toFixed(2)}|${width}x${height}`;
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

        const step = 4;
        const cols = Math.ceil(width / step);
        const rows = Math.ceil(height / step);
        const vals = new Float64Array(cols * rows);
        let minZ = Infinity;
        let maxZ = -Infinity;

        for (let r = 0; r < rows; r++) {
          const wy = vp.centerY - (r * step - height * 0.5) / vp.scale;
          for (let c = 0; c < cols; c++) {
            const wx = vp.centerX + (c * step - width * 0.5) / vp.scale;
            const z = evaluateSurface(wx, wy);
            vals[r * cols + c] = z;
            if (Number.isFinite(z)) {
              if (z < minZ) minZ = z;
              if (z > maxZ) maxZ = z;
            }
          }
        }

        const span = Math.max(1e-4, Math.log1p(Math.max(0, maxZ - minZ)));
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            const z = vals[r * cols + c]!;
            if (!Number.isFinite(z)) continue;
            const lnorm = clamp(Math.log1p(Math.max(0, z - minZ)) / span, 0, 1);
            const [cr, cg, cb] = heatMapColor(lnorm);
            const contourBand = Math.abs(lnorm * 18 - Math.round(lnorm * 18));
            const alpha = contourBand < 0.08 ? 0.88 : 0.62;
            octx.fillStyle = `rgba(${cr}, ${cg}, ${cb}, ${alpha})`;
            octx.fillRect(c * step, r * step, step, step);
          }
        }
      }
    }

    ctx.drawImage(off, 0, 0, width, height);
    drawScientificGrid(ctx, width, height, vp, { showAxes: true, showLabels: true });

    // 2. Starting point marker (draggable)
    const startSp = worldToScreen(startX, startY, vp, width, height);
    ctx.save();
    ctx.strokeStyle = theme.textPrimary;
    ctx.lineWidth = 1.8;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.arc(startSp.sx, startSp.sy, 11, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = theme.bg;
    ctx.beginPath();
    ctx.arc(startSp.sx, startSp.sy, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = theme.curvePrimary;
    ctx.stroke();
    ctx.font = 'bold 10px ui-monospace, monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    ctx.fillStyle = theme.textPrimary;
    ctx.fillText('START (x₀,y₀)', startSp.sx + 14, startSp.sy - 8);
    ctx.restore();

    // 3. Draw optimizer trails, vectors, and heads
    const states = statesRef.current;
    for (let i = 0; i < states.length; i++) {
      const st = states[i]!;
      const cfg = OPTIMIZERS[i]!;
      if (!enabled[st.id]) continue;
      const strokeCol = cfg.id === 'sgd' ? theme.textPrimary : cfg.color;

      if (st.trail.length >= 2) {
        ctx.save();
        ctx.strokeStyle = strokeCol;
        ctx.lineWidth = 2.1;
        ctx.lineJoin = 'round';
        ctx.lineCap = 'round';
        ctx.shadowColor = strokeCol;
        ctx.shadowBlur = theme.isLight ? 0 : 6;
        ctx.beginPath();
        for (let j = 0; j < st.trail.length; j++) {
          const p = worldToScreen(st.trail[j]!.x, st.trail[j]!.y, vp, width, height);
          if (j === 0) ctx.moveTo(p.sx, p.sy);
          else ctx.lineTo(p.sx, p.sy);
        }
        ctx.stroke();
        ctx.restore();
      }

      const head = worldToScreen(st.x, st.y, vp, width, height);

      // Negative gradient vector (-∇f)
      if (showGradVec && st.status === 'running') {
        const gMag = Math.hypot(st.gradX, st.gradY);
        if (gMag > 1e-4) {
          const scaleLen = Math.min(34, 8 + Math.log1p(gMag) * 10);
          const ang = Math.atan2(st.gradY, -st.gradX); // screen y inverted
          ctx.save();
          ctx.strokeStyle = 'rgba(248, 113, 113, 0.78)';
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.moveTo(head.sx, head.sy);
          ctx.lineTo(head.sx + Math.cos(ang) * scaleLen, head.sy + Math.sin(ang) * scaleLen);
          ctx.stroke();
          ctx.restore();
        }
      }

      // Velocity / Step vector
      if (showVelVec && st.status === 'running') {
        const vMag = Math.hypot(st.vx, st.vy);
        if (vMag > 1e-5) {
          const scaleLen = Math.min(40, Math.max(8, vMag * vp.scale * 2.5));
          const ang = Math.atan2(-st.vy, st.vx);
          ctx.save();
          ctx.strokeStyle = strokeCol;
          ctx.lineWidth = 1.6;
          ctx.beginPath();
          ctx.moveTo(head.sx, head.sy);
          ctx.lineTo(head.sx + Math.cos(ang) * scaleLen, head.sy + Math.sin(ang) * scaleLen);
          ctx.stroke();
          ctx.restore();
        }
      }

      // Head marker
      ctx.save();
      ctx.fillStyle = st.status === 'diverged' ? '#ef4444' : strokeCol;
      ctx.strokeStyle = theme.pointStroke;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(head.sx, head.sy, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    ctx.restore();
  }, [size, viewportRef, vpVersion, surface, customExpr, evaluateSurface, startX, startY, enabled, showGradVec, showVelVec]);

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

  // Single step button support
  const lastStepSignalRef = useRef(stepSignal);
  useEffect(() => {
    if (stepSignal !== lastStepSignalRef.current) {
      lastStepSignalRef.current = stepSignal;
      advanceOneOptimizerStep();
      setLeaderboard(statesRef.current.map((s) => ({ ...s })));
      stepOnce();
    }
  }, [stepSignal, advanceOneOptimizerStep, stepOnce]);

  // Mouse interactions (drag start point or pan/zoom)
  const dragModeRef = useRef<'none' | 'start' | 'pan'>('none');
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

    const startSp = worldToScreen(startX, startY, viewportRef.current, size.width, size.height);
    if (Math.hypot(sx - startSp.sx, sy - startSp.sy) < 18) {
      dragModeRef.current = 'start';
      return;
    }

    // Shift+click or double-click style quick relocate? Allow direct drag of start handle or pan
    dragModeRef.current = 'pan';
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const dx = sx - lastMouseRef.current.x;
    const dy = sy - lastMouseRef.current.y;
    lastMouseRef.current = { x: sx, y: sy };

    if (dragModeRef.current === 'start') {
      const { wx, wy } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
      onStartChange(Number(clamp(wx, -6, 6).toFixed(2)), Number(clamp(wy, -6, 6).toFixed(2)));
    } else if (dragModeRef.current === 'pan') {
      panByPixels(dx, dy);
    }
  };

  const handleMouseUp = () => {
    dragModeRef.current = 'none';
  };

  // Sorted leaderboard by loss (diverged at bottom)
  const sortedLeaderboard = useMemo(() => {
    return [...leaderboard].sort((a, b) => {
      if (a.status === 'diverged' && b.status !== 'diverged') return 1;
      if (b.status === 'diverged' && a.status !== 'diverged') return -1;
      return a.loss - b.loss;
    });
  }, [leaderboard]);

  const anyDiverged = leaderboard.some((s) => enabled[s.id] && s.status === 'diverged');

  useEffect(() => {
    const adam = leaderboard.find((s) => s.id === 'adam');
    const sgd = leaderboard.find((s) => s.id === 'sgd');
    reportLabMetrics(2, {
      surface,
      adamLoss: adam?.loss ?? 99,
      adamSteps: adam?.step ?? 0,
      sgdLoss: sgd?.loss ?? 99,
      sgdSteps: sgd?.step ?? 0,
      lr,
      anyDiverged,
    });
  }, [leaderboard, surface, lr, anyDiverged]);

  return (
    <div className="flex flex-col lg:flex-row w-full h-full overflow-hidden bg-[#090D16]">
      {/* Left Sidebar */}
      <aside className="w-full lg:w-[365px] shrink-0 bg-[#111827] border-b lg:border-b-0 lg:border-r border-[#1F2937] flex flex-col max-h-[46vh] lg:max-h-full overflow-y-auto">
        {/* Surface Selector */}
        <div className="p-3.5 border-b border-[#1F2937] space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Loss Landscape
            </span>
            <button
              type="button"
              onClick={() => resetRace(startX, startY)}
              className="inline-flex items-center gap-1 text-[11px] text-cyan-400 hover:text-cyan-300 font-medium"
            >
              <Flag className="w-3 h-3" /> Restart Race
            </button>
          </div>
          <div className="grid grid-cols-2 gap-1.5">
            {SURFACES.map((s) => (
              <button
                key={s.id}
                type="button"
                onClick={() => {
                  onSurfaceChange(s.id);
                  if (s.id !== 'custom') {
                    onStartChange(s.defaultStart[0], s.defaultStart[1]);
                  }
                }}
                className={`px-2.5 py-1.5 rounded-lg text-left text-xs font-medium border transition-colors ${
                  surface === s.id
                    ? 'bg-cyan-500/15 text-cyan-300 border-cyan-500/45'
                    : 'bg-[#0D1320] hover:bg-[#162033] text-slate-400 hover:text-slate-200 border-[#1F2937]'
                }`}
              >
                <div className="truncate">{s.label}</div>
              </button>
            ))}
          </div>

          {surface === 'custom' ? (
            <div>
              <label className="text-[11px] text-cyan-300 font-medium flex items-center gap-1 mb-1">
                <Sparkles className="w-3 h-3" /> Custom f(x, y)
              </label>
              <input
                type="text"
                value={customExpr}
                onChange={(e) => onCustomExprChange(e.target.value)}
                className="w-full px-2.5 py-1.5 rounded-lg bg-[#090D16] border border-[#263246] focus:border-cyan-500 focus:outline-none font-mono text-xs text-slate-100"
              />
              {compiledCustom.error && (
                <p className="text-[11px] text-rose-400 mt-1 font-mono">{compiledCustom.error}</p>
              )}
            </div>
          ) : (
            <div className="px-2.5 py-1.5 rounded-lg bg-[#090D16] border border-[#1F2937] font-mono text-[11px] text-slate-300 truncate">
              f(x,y) = {SURFACES.find((s) => s.id === surface)?.formulaLabel}
            </div>
          )}
        </div>

        {/* Hyperparameters */}
        <div className="p-3.5 border-b border-[#1F2937] space-y-3">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Hyperparameters &amp; Start
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-300">Learning Rate (α)</span>
              <span className="font-mono text-cyan-300 tabular-nums">{lr.toFixed(4)}</span>
            </div>
            <input
              type="range"
              min={0.001}
              max={0.25}
              step={0.001}
              value={lr}
              onChange={(e) => onLrChange(Number(e.target.value))}
              className="w-full"
            />
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-300">Momentum / β₁</span>
              <span className="font-mono text-cyan-300 tabular-nums">{beta.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0}
              max={0.98}
              step={0.01}
              value={beta}
              onChange={(e) => onBetaChange(Number(e.target.value))}
              className="w-full"
            />
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-300">Gradient Noise (σ)</span>
              <span className="font-mono text-cyan-300 tabular-nums">{noise.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0}
              max={1.0}
              step={0.02}
              value={noise}
              onChange={(e) => onNoiseChange(Number(e.target.value))}
              className="w-full"
            />
          </div>

          <div className="flex items-center justify-between text-xs pt-0.5">
            <label className="inline-flex items-center gap-1.5 text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={showGradVec}
                onChange={(e) => setShowGradVec(e.target.checked)}
                className="rounded border-slate-600 bg-slate-800 text-cyan-500"
              />
              -∇f Gradient
            </label>
            <label className="inline-flex items-center gap-1.5 text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={showVelVec}
                onChange={(e) => setShowVelVec(e.target.checked)}
                className="rounded border-slate-600 bg-slate-800 text-cyan-500"
              />
              Velocity Vector
            </label>
          </div>
          <div className="flex items-center gap-1.5 text-[11px] text-slate-400">
            <Crosshair className="w-3.5 h-3.5 text-sky-400" />
            <span>
              Start: <code className="text-slate-200">({startX.toFixed(2)}, {startY.toFixed(2)})</code> (drag on canvas)
            </span>
          </div>
        </div>

        {/* Loss vs Step Sparkline */}
        <div className="p-3.5 border-b border-[#1F2937] space-y-2">
          <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            <span>Loss vs. Step (Log Scale)</span>
            {anyDiverged && (
              <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-rose-500/20 border border-rose-500/40 text-rose-300 normal-case font-medium">
                <AlertTriangle className="w-3 h-3" /> Diverged (LR too high)
              </span>
            )}
          </div>
          <canvas
            ref={sparkCanvasRef}
            width={325}
            height={76}
            className="w-full h-[76px] rounded-lg border border-[#1F2937]"
          />
        </div>

        {/* Convergence Leaderboard */}
        <div className="p-3.5 space-y-2">
          <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            <Trophy className="w-3.5 h-3.5 text-amber-400" />
            Live Convergence Leaderboard
          </div>
          <div className="space-y-1.5">
            {sortedLeaderboard.map((st) => {
              const cfg = OPTIMIZERS.find((o) => o.id === st.id)!;
              const isOn = enabled[st.id];
              return (
                <div
                  key={st.id}
                  className={`flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg border text-xs ${
                    isOn
                      ? 'bg-[#0D1320] border-[#1F2937]'
                      : 'bg-[#0B101B] border-[#151C2B] opacity-50'
                  }`}
                >
                  <label className="inline-flex items-center gap-2 cursor-pointer min-w-0">
                    <input
                      type="checkbox"
                      checked={isOn}
                      onChange={(e) =>
                        setEnabled((prev) => ({ ...prev, [st.id]: e.target.checked }))
                      }
                      className="rounded border-slate-600 bg-slate-800 text-cyan-500"
                    />
                    <span
                      className="w-2.5 h-2.5 rounded-full shrink-0"
                      style={{ backgroundColor: cfg.color }}
                    />
                    <span className="font-medium text-slate-200 truncate">{cfg.name}</span>
                  </label>
                  <div className="flex items-center gap-2 shrink-0 font-mono text-[11px] tabular-nums">
                    {st.status === 'diverged' ? (
                      <span className="px-1.5 py-0.5 rounded bg-rose-500/20 text-rose-300 border border-rose-500/40 text-[10px]">
                        Diverged (LR too high)
                      </span>
                    ) : st.status === 'converged' ? (
                      <span className="px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 border border-emerald-500/40 text-[10px]">
                        Loss {formatNum(st.loss, 3)}
                      </span>
                    ) : (
                      <span className="text-slate-300">
                        L={formatNum(st.loss, 3)}
                      </span>
                    )}
                    <span className="text-slate-500 w-9 text-right">#{st.step}</span>
                  </div>
                </div>
              );
            })}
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
              const startSp = worldToScreen(startX, startY, viewportRef.current, size.width, size.height);
              if (Math.hypot(sx - startSp.sx, sy - startSp.sy) < hitRadius) {
                dragModeRef.current = 'start';
                return true;
              }
              return false;
            },
            onMove: (sx, sy) => {
              if (dragModeRef.current === 'start') {
                const { wx, wy } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
                onStartChange(Number(clamp(wx, -6, 6).toFixed(2)), Number(clamp(wy, -6, 6).toFixed(2)));
              }
            },
            onEnd: () => {
              dragModeRef.current = 'none';
            },
            onCancel: () => {
              dragModeRef.current = 'none';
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
          Drag white START circle to relocate &bull; Scroll to zoom &bull; Drag to pan
        </div>
      </div>
    </div>
  );
};
