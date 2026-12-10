import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  ArrowUpRight,
  BookOpen,
  Compass,
  Eye,
  Flame,
  Layers,
  Pause,
  Play,
  Plus,
  RotateCcw,
  Sliders,
  Sparkles,
  Trash2,
  Waves,
} from 'lucide-react';
import { reportLabMetrics } from '../challenges/challengeBus';
import {
  compileExpression,
  derivative1D,
  detectFreeParameters,
  simpsonIntegral,
  type CompiledExpression,
} from '../engine/mathEngine';
import { useSimulationLoop, type FpsTarget, type TelemetrySnapshot } from '../engine/simulationLoop';
import { getCanvasTheme } from '../utils/canvasTheme';
import { drawHudPill } from '../utils/canvasHud';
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
import type { GraphMode } from '../utils/urlState';
import {
  GRAPH_PRESETS,
  PRESET_CATEGORIES,
  type FourierWaveType,
  type GraphPreset,
} from './graph/graphPresets';

export interface GraphStudioProps {
  fpsTarget: FpsTarget;
  isPlaying: boolean;
  speed: number;
  stepSignal: number;
  resetSignal: number;
  mode: GraphMode;
  onModeChange: (m: GraphMode) => void;
  eq1: string;
  eq2: string;
  onEq1Change: (v: string) => void;
  onEq2Change: (v: string) => void;
  presetId: string;
  onPresetChange: (id: string) => void;
  params: Record<string, number>;
  onParamsChange: (p: Record<string, number>) => void;
  onTelemetry: (t: TelemetrySnapshot) => void;
  onSendToOptimizer: (expr: string) => void;
}

interface ParamMeta {
  min: number;
  max: number;
  oscillating: boolean;
  phase: number;
}

interface StreamParticle {
  x: number;
  y: number;
  age: number;
  maxAge: number;
  trail: Array<{ x: number; y: number }>;
  pinned?: boolean;
}

const DEFAULT_VP: Viewport2D = { centerX: 0, centerY: 0, scale: 56 };

function detectModeFromSyntax(raw: string, hasEq2: boolean): GraphMode | null {
  const s = raw.trim();
  if (!s) return null;
  if (/^r\s*=|\btheta\b/i.test(s)) return 'parametric';
  if (/^z\s*=|^f\s*\(\s*x\s*,\s*y\s*\)\s*=/i.test(s)) return 'surface3d';
  if (!hasEq2 && /\bt\b/.test(s) && !/\bx\b/.test(s)) return 'parametric';
  if (s.includes('=')) {
    const [lhs = ''] = s.split('=');
    const lTrim = lhs.trim();
    if (/^(y|f\s*\(\s*x\s*\))$/i.test(lTrim)) return 'explicit';
    // If both x and y appear in equation and LHS is not simple y/f(x)/z/r
    if (/\bx\b/.test(s) && /\by\b/.test(s)) return 'implicit';
  }
  return null;
}

function elevationColor(t: number): [number, number, number] {
  // Deep navy -> cyan -> emerald -> amber -> rose
  const c = clamp(t, 0, 1);
  if (c < 0.25) {
    const u = c / 0.25;
    return [Math.round(15 + u * 10), Math.round(23 + u * 80), Math.round(58 + u * 115)];
  }
  if (c < 0.5) {
    const u = (c - 0.25) / 0.25;
    return [Math.round(25 + u * 10), Math.round(103 + u * 95), Math.round(173 + u * 45)];
  }
  if (c < 0.75) {
    const u = (c - 0.5) / 0.25;
    return [Math.round(35 + u * 205), Math.round(198 - u * 25), Math.round(218 - u * 170)];
  }
  const u = (c - 0.75) / 0.25;
  return [Math.round(240 + u * 10), Math.round(173 - u * 105), Math.round(48 + u * 65)];
}

export const GraphStudioLab: React.FC<GraphStudioProps> = ({
  fpsTarget,
  isPlaying,
  speed,
  stepSignal,
  resetSignal,
  mode,
  onModeChange,
  eq1,
  eq2,
  onEq1Change,
  onEq2Change,
  presetId,
  onPresetChange,
  params,
  onParamsChange,
  onTelemetry,
  onSendToOptimizer,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenKeyRef = useRef<string>('');

  const size = useHiDPICanvas(canvasRef);
  const spaceDown = useSpacePanKey();
  const { viewportRef, version: vpVersion, resetView, zoomAt, panByPixels, bindTouchGestures } =
    useViewportPanZoom(DEFAULT_VP);

  // Additional equations & mode-specific state
  const [eq3, setEq3] = useState<string>('');
  const [showEq3, setShowEq3] = useState(false);
  const [autoDetect, setAutoDetect] = useState(true);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [activeCategory, setActiveCategory] = useState<string>('All');

  // Explicit mode overlays
  const [showTangent, setShowTangent] = useState(true);
  const [showIntegral, setShowIntegral] = useState(true);
  const [integralA, setIntegralA] = useState(-1.5);
  const [integralB, setIntegralB] = useState(1.5);

  // Parametric / Polar mode state
  const [isPolar, setIsPolar] = useState(false);
  const [tMin, setTMin] = useState(0);
  const [tMax, setTMax] = useState(Number((Math.PI * 2).toFixed(3)));
  const paramTProgressRef = useRef(0);

  // Surface 3D mode state
  const [surfaceView, setSurfaceView] = useState<'3d' | 'contour'>('3d');
  const [yaw, setYaw] = useState(0.68);
  const [pitch, setPitch] = useState(0.55);

  // Fourier mode state
  const [fourierType, setFourierType] = useState<FourierWaveType>('square');
  const [fourierN, setFourierN] = useState(9);
  const fourierPhaseRef = useRef(0);

  // Parameter metadata (bounds + auto-oscillate)
  const [paramMeta, setParamMeta] = useState<Record<string, ParamMeta>>({});
  const paramsRef = useRef(params);
  paramsRef.current = params;
  const paramMetaRef = useRef(paramMeta);
  paramMetaRef.current = paramMeta;

  // Hover & drag state
  const hoverScreenRef = useRef<{ sx: number; sy: number } | null>(null);
  const dragModeRef = useRef<
    'none' | 'pan' | 'boundA' | 'boundB' | 'rotate3d'
  >('none');
  const lastMouseRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 });

  // Streamline particles for vector field
  const particlesRef = useRef<StreamParticle[]>([]);

  // Compile expressions based on active mode
  const compiled = useMemo(() => {
    if (mode === 'explicit') {
      const c1 = compileExpression(eq1, false);
      const c2 = eq2.trim() ? compileExpression(eq2, false) : null;
      const c3 = showEq3 && eq3.trim() ? compileExpression(eq3, false) : null;
      return { list: [c1, c2, c3].filter((x): x is CompiledExpression => x !== null) };
    }
    if (mode === 'implicit') {
      return { list: [compileExpression(eq1, true)] };
    }
    if (mode === 'parametric') {
      if (isPolar) {
        return { list: [compileExpression(eq1, false)] };
      }
      const cx = compileExpression(eq1, false);
      const cy = compileExpression(eq2 || 'sin(t)', false);
      return { list: [cx, cy] };
    }
    if (mode === 'vectorfield') {
      const cp = compileExpression(eq1 || '-y', false);
      const cq = compileExpression(eq2 || 'x', false);
      return { list: [cp, cq] };
    }
    if (mode === 'surface3d') {
      return { list: [compileExpression(eq1, false)] };
    }
    // fourier
    if (fourierType === 'custom') {
      return { list: [compileExpression(eq1 || 'sin(n * x) / n', false)] };
    }
    return { list: [] as CompiledExpression[] };
  }, [mode, eq1, eq2, eq3, showEq3, isPolar, fourierType]);

  // Auto-detect free parameters
  const freeParams = useMemo(() => {
    const coordVars =
      mode === 'explicit'
        ? ['x']
        : mode === 'implicit' || mode === 'vectorfield' || mode === 'surface3d'
        ? ['x', 'y']
        : mode === 'parametric'
        ? isPolar
          ? ['theta']
          : ['t']
        : ['x', 'n'];
    return detectFreeParameters(compiled.list, coordVars);
  }, [compiled.list, mode, isPolar]);

  // Ensure every detected free parameter has an initial value and metadata
  useEffect(() => {
    let changedParams = false;
    const nextParams = { ...paramsRef.current };
    let changedMeta = false;
    const nextMeta = { ...paramMetaRef.current };

    for (const p of freeParams) {
      if (nextParams[p] === undefined || !Number.isFinite(nextParams[p])) {
        nextParams[p] = p === 'a' || p === 'b' || p === 'k' ? 1.5 : 1.0;
        changedParams = true;
      }
      if (!nextMeta[p]) {
        const val = nextParams[p]!;
        nextMeta[p] = {
          min: Math.min(-5, Math.floor(val - 4)),
          max: Math.max(5, Math.ceil(val + 4)),
          oscillating: false,
          phase: 0,
        };
        changedMeta = true;
      }
    }
    if (changedParams) onParamsChange(nextParams);
    if (changedMeta) setParamMeta(nextMeta);
  }, [freeParams, onParamsChange]);

  // Initialize vector field particles when entering vectorfield or resetting
  const initParticles = useCallback(() => {
    const vp = viewportRef.current;
    const halfW = (size.width * 0.5) / vp.scale;
    const halfH = (size.height * 0.5) / vp.scale;
    const arr: StreamParticle[] = [];
    for (let i = 0; i < 160; i++) {
      const x = vp.centerX + (Math.random() * 2 - 1) * halfW * 1.1;
      const y = vp.centerY + (Math.random() * 2 - 1) * halfH * 1.1;
      arr.push({
        x,
        y,
        age: Math.random() * 2.5,
        maxAge: 2.0 + Math.random() * 2.5,
        trail: [{ x, y }],
      });
    }
    particlesRef.current = arr;
  }, [size.width, size.height, viewportRef]);

  useEffect(() => {
    if (mode === 'vectorfield') {
      initParticles();
    }
  }, [mode, initParticles]);

  // Handle global reset signal
  const lastResetRef = useRef(resetSignal);
  useEffect(() => {
    if (resetSignal !== lastResetRef.current) {
      lastResetRef.current = resetSignal;
      paramTProgressRef.current = 0;
      fourierPhaseRef.current = 0;
      if (mode === 'vectorfield') initParticles();
      resetView();
    }
  }, [resetSignal, mode, initParticles, resetView]);

  const applyPreset = useCallback(
    (p: GraphPreset) => {
      onModeChange(p.mode);
      onEq1Change(p.eq1);
      onEq2Change(p.eq2 ?? '');
      setShowEq3(false);
      setEq3('');
      onPresetChange(p.id);
      if (p.params) {
        onParamsChange({ ...p.params });
        const meta: Record<string, ParamMeta> = {};
        for (const [k, v] of Object.entries(p.params)) {
          meta[k] = {
            min: Math.min(-5, Math.floor(v - 4)),
            max: Math.max(5, Math.ceil(v + 4)),
            oscillating: false,
            phase: 0,
          };
        }
        setParamMeta(meta);
      }
      if (p.mode === 'parametric') {
        const polar = Boolean(p.isPolar);
        setIsPolar(polar);
        setTMin(0);
        setTMax(
          p.id === 'butterfly-curve'
            ? Number((Math.PI * 12).toFixed(2))
            : Number((Math.PI * 2).toFixed(3))
        );
        paramTProgressRef.current = 0;
      }
      if (p.mode === 'fourier') {
        setFourierType(p.fourierType ?? 'square');
        setFourierN(p.fourierHarmonics ?? 9);
      }
      setDrawerOpen(false);
      offscreenKeyRef.current = '';
    },
    [onModeChange, onEq1Change, onEq2Change, onPresetChange, onParamsChange]
  );

  // Sync preset polar/tMax when loaded from URL
  useEffect(() => {
    const found = GRAPH_PRESETS.find((p) => p.id === presetId);
    if (found && found.mode === 'parametric') {
      setIsPolar(Boolean(found.isPolar));
      if (found.id === 'butterfly-curve') {
        setTMax(Number((Math.PI * 12).toFixed(2)));
      }
    }
  }, [presetId]);

  // Fixed timestep simulation update (parameter oscillation, parametric sweep, vector field particles, fourier)
  const lastOscUiSyncRef = useRef(0);
  const handleFixedStep = useCallback(
    (dt: number) => {
      // 1. Auto-oscillating parameters
      const meta = paramMetaRef.current;
      let anyOsc = false;
      const nextParams = { ...paramsRef.current };
      for (const key of Object.keys(meta)) {
        const m = meta[key];
        if (m && m.oscillating) {
          anyOsc = true;
          m.phase += dt * 1.4;
          const mid = (m.min + m.max) * 0.5;
          const amp = (m.max - m.min) * 0.5;
          nextParams[key] = Number((mid + amp * Math.sin(m.phase)).toFixed(3));
        }
      }
      if (anyOsc) {
        paramsRef.current = nextParams;
        const now = performance.now();
        if (now - lastOscUiSyncRef.current > 60) {
          lastOscUiSyncRef.current = now;
          onParamsChange(nextParams);
        }
      }

      // 2. Parametric cursor sweep
      if (mode === 'parametric') {
        paramTProgressRef.current = (paramTProgressRef.current + dt * 0.16) % 1;
      }

      // 3. Fourier epicycle sweep
      if (mode === 'fourier') {
        fourierPhaseRef.current = (fourierPhaseRef.current + dt * 1.35) % (Math.PI * 2);
      }

      // 4. Vector field streamline particles
      if (mode === 'vectorfield' && compiled.list.length >= 2) {
        const pFn = compiled.list[0]!;
        const qFn = compiled.list[1]!;
        const vp = viewportRef.current;
        const halfW = (size.width * 0.5) / vp.scale;
        const halfH = (size.height * 0.5) / vp.scale;
        const scopeBase = { ...paramsRef.current };

        const particles = particlesRef.current;
        for (let i = 0; i < particles.length; i++) {
          const pt = particles[i]!;
          pt.age += dt;
          // RK2 midpoint integration
          const k1x = pFn.evaluate({ ...scopeBase, x: pt.x, y: pt.y });
          const k1y = qFn.evaluate({ ...scopeBase, x: pt.x, y: pt.y });

          if (!Number.isFinite(k1x) || !Number.isFinite(k1y)) {
            if (!pt.pinned) {
              pt.x = vp.centerX + (Math.random() * 2 - 1) * halfW;
              pt.y = vp.centerY + (Math.random() * 2 - 1) * halfH;
              pt.age = 0;
              pt.trail = [{ x: pt.x, y: pt.y }];
            }
            continue;
          }

          const speedMag = Math.hypot(k1x, k1y);
          const stepScale = speedMag > 12 ? 12 / speedMag : 1;
          const vx1 = k1x * stepScale;
          const vy1 = k1y * stepScale;

          const mx = pt.x + 0.5 * dt * vx1;
          const my = pt.y + 0.5 * dt * vy1;
          const k2x = pFn.evaluate({ ...scopeBase, x: mx, y: my });
          const k2y = qFn.evaluate({ ...scopeBase, x: mx, y: my });

          if (Number.isFinite(k2x) && Number.isFinite(k2y)) {
            const m2 = Math.hypot(k2x, k2y);
            const s2 = m2 > 12 ? 12 / m2 : 1;
            pt.x += dt * k2x * s2;
            pt.y += dt * k2y * s2;
          } else {
            pt.x += dt * vx1;
            pt.y += dt * vy1;
          }

          pt.trail.push({ x: pt.x, y: pt.y });
          const maxTrail = pt.pinned ? 140 : 18;
          if (pt.trail.length > maxTrail) pt.trail.shift();

          const outOfBounds =
            Math.abs(pt.x - vp.centerX) > halfW * 1.45 ||
            Math.abs(pt.y - vp.centerY) > halfH * 1.45;

          if (!pt.pinned && (pt.age > pt.maxAge || outOfBounds)) {
            pt.x = vp.centerX + (Math.random() * 2 - 1) * halfW * 1.05;
            pt.y = vp.centerY + (Math.random() * 2 - 1) * halfH * 1.05;
            pt.age = 0;
            pt.trail = [{ x: pt.x, y: pt.y }];
          }
        }
      }
    },
    [mode, compiled.list, size.width, size.height, viewportRef, onParamsChange]
  );

  // Main Canvas Render Function
  const handleRender = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const { width, height, dpr } = size;
    const vp = viewportRef.current;
    const scopeBase = paramsRef.current;
    const theme = getCanvasTheme();
    const curveColors = [theme.curvePrimary, theme.curveSecondary, theme.curveTertiary];

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Clear backdrop
    ctx.fillStyle = theme.bg;
    ctx.fillRect(0, 0, width, height);

    if (mode !== 'surface3d' || surfaceView === 'contour') {
      drawScientificGrid(ctx, width, height, vp);
    }

    // ---------------------------------------------------------
    // MODE 1: EXPLICIT 2D CURVES
    // ---------------------------------------------------------
    if (mode === 'explicit') {
      const primary = compiled.list[0];
      const evalPrimary = (x: number) =>
        primary && !primary.error ? primary.evaluate({ ...scopeBase, x }) : NaN;

      // Shaded definite integral under primary curve
      if (showIntegral && primary && !primary.error) {
        const lo = Math.min(integralA, integralB);
        const hi = Math.max(integralA, integralB);
        const originY = worldToScreen(0, 0, vp, width, height).sy;
        const startSx = worldToScreen(lo, 0, vp, width, height).sx;
        const endSx = worldToScreen(hi, 0, vp, width, height).sx;
        const clampedStart = Math.max(0, startSx);
        const clampedEnd = Math.min(width, endSx);

        if (clampedEnd > clampedStart) {
          ctx.save();
          ctx.beginPath();
          let started = false;
          let lastSx = clampedStart;
          const stepPx = 2;
          for (let sx = clampedStart; sx <= clampedEnd; sx += stepPx) {
            const { wx } = screenToWorld(sx, 0, vp, width, height);
            const wy = evalPrimary(wx);
            if (!Number.isFinite(wy)) {
              if (started) {
                ctx.lineTo(lastSx, originY);
                ctx.closePath();
                started = false;
              }
              continue;
            }
            const { sy } = worldToScreen(wx, wy, vp, width, height);
            const safeSy = clamp(sy, -height * 2, height * 3);
            if (!started) {
              ctx.moveTo(sx, originY);
              ctx.lineTo(sx, safeSy);
              started = true;
            } else {
              ctx.lineTo(sx, safeSy);
            }
            lastSx = sx;
          }
          if (started) {
            ctx.lineTo(clampedEnd, originY);
            ctx.closePath();
          }
          const grad = ctx.createLinearGradient(0, 0, 0, height);
          grad.addColorStop(0, 'rgba(34, 211, 238, 0.25)');
          grad.addColorStop(1, 'rgba(34, 211, 238, 0.05)');
          ctx.fillStyle = grad;
          ctx.fill();
          ctx.restore();
        }

        // Draw draggable bound markers a and b
        for (const [label, bx] of [
          ['a', integralA],
          ['b', integralB],
        ] as const) {
          const { sx } = worldToScreen(bx, 0, vp, width, height);
          const by = evalPrimary(bx);
          const sy = Number.isFinite(by)
            ? worldToScreen(bx, by, vp, width, height).sy
            : originY;

          ctx.save();
          ctx.setLineDash([4, 4]);
          ctx.strokeStyle = 'rgba(245, 158, 11, 0.65)';
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          ctx.moveTo(sx, originY);
          ctx.lineTo(sx, clamp(sy, 12, height - 12));
          ctx.stroke();
          ctx.setLineDash([]);

          // Handle pill on x-axis
          ctx.fillStyle = theme.curveTertiary;
          ctx.beginPath();
          ctx.arc(sx, clamp(originY, 16, height - 16), 6, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = theme.pointStroke;
          ctx.lineWidth = 1.5;
          ctx.stroke();

          ctx.font = 'bold 11px ui-monospace, monospace';
          ctx.fillStyle = theme.curveTertiary;
          ctx.textAlign = 'center';
          ctx.fillText(
            `${label}=${bx.toFixed(2)}`,
            sx,
            clamp(originY, 16, height - 16) - 11
          );
          ctx.restore();
        }
      }

      // Plot curves with asymptote pen-up breaks
      compiled.list.forEach((expr, idx) => {
        if (expr.error) return;
        const color = curveColors[idx % curveColors.length]!;
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = idx === 0 ? 2.4 : 1.9;
        ctx.lineJoin = 'round';
        ctx.lineCap = 'round';
        ctx.shadowColor = color;
        ctx.shadowBlur = idx === 0 && !theme.isLight ? 8 : 0;

        ctx.beginPath();
        let penDown = false;
        let prevSy = 0;
        const stepPx = 1.5;
        for (let sx = 0; sx <= width; sx += stepPx) {
          const { wx } = screenToWorld(sx, 0, vp, width, height);
          const wy = expr.evaluate({ ...scopeBase, x: wx });
          if (!Number.isFinite(wy)) {
            penDown = false;
            continue;
          }
          const { sy } = worldToScreen(wx, wy, vp, width, height);
          // Break line on vertical asymptote jumps
          if (penDown && Math.abs(sy - prevSy) > height * 0.85) {
            penDown = false;
          }
          if (sy < -height * 3 || sy > height * 4) {
            penDown = false;
            continue;
          }
          if (!penDown) {
            ctx.moveTo(sx, sy);
            penDown = true;
          } else {
            ctx.lineTo(sx, sy);
          }
          prevSy = sy;
        }
        ctx.stroke();
        ctx.restore();
      });

      // Crosshair + Tangent + Normal Vector
      const hover = hoverScreenRef.current;
      if (hover && primary && !primary.error) {
        const { wx } = screenToWorld(hover.sx, hover.sy, vp, width, height);
        const wy = evalPrimary(wx);
        if (Number.isFinite(wy)) {
          const pt = worldToScreen(wx, wy, vp, width, height);
          const slope = derivative1D(evalPrimary, wx);

          // Crosshair lines
          ctx.save();
          ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
          ctx.setLineDash([3, 3]);
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(pt.sx, 0);
          ctx.lineTo(pt.sx, height);
          ctx.moveTo(0, pt.sy);
          ctx.lineTo(width, pt.sy);
          ctx.stroke();
          ctx.setLineDash([]);

          if (showTangent && Number.isFinite(slope)) {
            // Tangent line segment
            const dxW = 1.6;
            const t1 = worldToScreen(wx - dxW, wy - slope * dxW, vp, width, height);
            const t2 = worldToScreen(wx + dxW, wy + slope * dxW, vp, width, height);
            ctx.strokeStyle = '#fbbf24';
            ctx.lineWidth = 1.75;
            ctx.beginPath();
            ctx.moveTo(t1.sx, t1.sy);
            ctx.lineTo(t2.sx, t2.sy);
            ctx.stroke();

            // Unit Normal Vector (-f'(x), 1) normalized in world units
            const nLen = Math.hypot(-slope, 1);
            const nx = (-slope / nLen) * 1.1;
            const ny = (1 / nLen) * 1.1;
            const nTip = worldToScreen(wx + nx, wy + ny, vp, width, height);
            ctx.strokeStyle = '#c084fc';
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(pt.sx, pt.sy);
            ctx.lineTo(nTip.sx, nTip.sy);
            ctx.stroke();
            const ang = Math.atan2(nTip.sy - pt.sy, nTip.sx - pt.sx);
            ctx.fillStyle = '#c084fc';
            ctx.beginPath();
            ctx.moveTo(nTip.sx, nTip.sy);
            ctx.lineTo(nTip.sx - 8 * Math.cos(ang - 0.4), nTip.sy - 8 * Math.sin(ang - 0.4));
            ctx.lineTo(nTip.sx - 8 * Math.cos(ang + 0.4), nTip.sy - 8 * Math.sin(ang + 0.4));
            ctx.closePath();
            ctx.fill();
          }

          // Point dot
          ctx.fillStyle = '#22d3ee';
          ctx.beginPath();
          ctx.arc(pt.sx, pt.sy, 5, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = '#090D16';
          ctx.lineWidth = 1.5;
          ctx.stroke();

          // HUD readout pill
          const integralVal = showIntegral
            ? simpsonIntegral(evalPrimary, integralA, integralB)
            : NaN;
          const hudLines = [
            `x = ${formatNum(wx, 3)}   y = ${formatNum(wy, 3)}`,
            `f'(x) = ${formatNum(slope, 3)}`,
          ];
          if (showIntegral && Number.isFinite(integralVal)) {
            hudLines.push(`∫[a,b] = ${formatNum(integralVal, 4)}`);
          }
          ctx.font = '11px ui-monospace, monospace';
          ctx.textAlign = 'left';
          ctx.textBaseline = 'top';
          const maxLineW = hudLines.reduce(
            (acc, line) => Math.max(acc, ctx.measureText(line).width),
            0
          );
          const boxW = Math.ceil(maxLineW + 20);
          const boxH = 18 + hudLines.length * 16;
          const bx = clamp(pt.sx + 14, 10, Math.max(10, width - boxW - 10));
          const by = clamp(pt.sy - boxH - 12, 10, Math.max(10, height - boxH - 10));
          ctx.fillStyle = theme.panelOverlay;
          ctx.strokeStyle = theme.panelBorder;
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.roundRect(bx, by, boxW, boxH, 8);
          ctx.fill();
          ctx.stroke();
          hudLines.forEach((line, li) => {
            ctx.fillStyle =
              li === 1 ? theme.curveTertiary : li === 2 ? theme.curvePrimary : theme.textPrimary;
            ctx.fillText(line, bx + 10, by + 9 + li * 16);
          });

          ctx.restore();
        }
      }
    }

    // ---------------------------------------------------------
    // MODE 2: IMPLICIT RELATIONS (Marching Squares)
    // ---------------------------------------------------------
    if (mode === 'implicit') {
      const expr = compiled.list[0];
      if (expr && !expr.error) {
        const key = `${theme.mode}|${expr.source}|${JSON.stringify(scopeBase)}|${vp.centerX.toFixed(4)}|${vp.centerY.toFixed(4)}|${vp.scale.toFixed(2)}|${width}x${height}`;
        if (!offscreenRef.current) {
          offscreenRef.current = document.createElement('canvas');
        }
        const off = offscreenRef.current;
        if (off.width !== Math.floor(width * dpr) || off.height !== Math.floor(height * dpr)) {
          off.width = Math.floor(width * dpr);
          off.height = Math.floor(height * dpr);
          offscreenKeyRef.current = '';
        }
        if (offscreenKeyRef.current !== key) {
          offscreenKeyRef.current = key;
          const octx = off.getContext('2d');
          if (octx) {
            octx.setTransform(dpr, 0, 0, dpr, 0, 0);
            octx.clearRect(0, 0, width, height);

            const cellSize = 6;
            const cols = Math.ceil(width / cellSize);
            const rows = Math.ceil(height / cellSize);
            const grid = new Float64Array((cols + 1) * (rows + 1));

            for (let r = 0; r <= rows; r++) {
              const sy = r * cellSize;
              const wy = vp.centerY - (sy - height * 0.5) / vp.scale;
              for (let c = 0; c <= cols; c++) {
                const sx = c * cellSize;
                const wx = vp.centerX + (sx - width * 0.5) / vp.scale;
                grid[r * (cols + 1) + c] = expr.evaluate({ ...scopeBase, x: wx, y: wy });
              }
            }

            octx.strokeStyle = theme.curvePrimary;
            octx.lineWidth = 2.2;
            octx.lineCap = 'round';
            octx.shadowColor = theme.curvePrimary;
            octx.shadowBlur = theme.isLight ? 0 : 6;
            octx.beginPath();

            const interp = (v1: number, v2: number) => {
              const denom = v1 - v2;
              if (Math.abs(denom) < 1e-12) return 0.5;
              return clamp(v1 / denom, 0, 1);
            };

            for (let r = 0; r < rows; r++) {
              const sy = r * cellSize;
              for (let c = 0; c < cols; c++) {
                const sx = c * cellSize;
                const v0 = grid[r * (cols + 1) + c]!;
                const v1 = grid[r * (cols + 1) + c + 1]!;
                const v2 = grid[(r + 1) * (cols + 1) + c + 1]!;
                const v3 = grid[(r + 1) * (cols + 1) + c]!;

                if (
                  !Number.isFinite(v0) ||
                  !Number.isFinite(v1) ||
                  !Number.isFinite(v2) ||
                  !Number.isFinite(v3)
                ) {
                  continue;
                }
                // Guard extreme jumps across asymptotes
                if (
                  Math.max(Math.abs(v0), Math.abs(v1), Math.abs(v2), Math.abs(v3)) > 1e4 &&
                  Math.min(Math.abs(v0), Math.abs(v1), Math.abs(v2), Math.abs(v3)) > 100
                ) {
                  continue;
                }

                const b0 = v0 > 0 ? 8 : 0;
                const b1 = v1 > 0 ? 4 : 0;
                const b2 = v2 > 0 ? 2 : 0;
                const b3 = v3 > 0 ? 1 : 0;
                const state = b0 | b1 | b2 | b3;
                if (state === 0 || state === 15) continue;

                const top = { x: sx + interp(v0, v1) * cellSize, y: sy };
                const right = { x: sx + cellSize, y: sy + interp(v1, v2) * cellSize };
                const bottom = { x: sx + interp(v3, v2) * cellSize, y: sy + cellSize };
                const left = { x: sx, y: sy + interp(v0, v3) * cellSize };

                const seg = (pA: { x: number; y: number }, pB: { x: number; y: number }) => {
                  octx.moveTo(pA.x, pA.y);
                  octx.lineTo(pB.x, pB.y);
                };

                switch (state) {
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
          }
        }
        ctx.drawImage(off, 0, 0, width, height);
      }

      const hover = hoverScreenRef.current;
      if (hover && expr && !expr.error) {
        const { wx, wy } = screenToWorld(hover.sx, hover.sy, vp, width, height);
        const fval = expr.evaluate({ ...scopeBase, x: wx, y: wy });
        ctx.fillStyle = 'rgba(17, 24, 39, 0.9)';
        ctx.strokeStyle = 'rgba(34, 211, 238, 0.35)';
        ctx.beginPath();
        ctx.roundRect(14, height - 48, 290, 34, 8);
        ctx.fill();
        ctx.stroke();
        ctx.font = '11px ui-monospace, monospace';
        ctx.fillStyle = '#e2e8f0';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText(
          `(${formatNum(wx, 2)}, ${formatNum(wy, 2)})  F(x,y) = ${formatNum(fval, 4)}`,
          24,
          height - 31
        );
      }
    }

    // ---------------------------------------------------------
    // MODE 3: PARAMETRIC & POLAR CURVES
    // ---------------------------------------------------------
    if (mode === 'parametric') {
      const evalParam = (t: number): { x: number; y: number } => {
        if (isPolar) {
          const expr = compiled.list[0];
          if (!expr || expr.error) return { x: NaN, y: NaN };
          const r = expr.evaluate({ ...scopeBase, theta: t, t });
          if (!Number.isFinite(r)) return { x: NaN, y: NaN };
          return { x: r * Math.cos(t), y: r * Math.sin(t) };
        } else {
          const cx = compiled.list[0];
          const cy = compiled.list[1];
          if (!cx || !cy || cx.error || cy.error) return { x: NaN, y: NaN };
          return {
            x: cx.evaluate({ ...scopeBase, t }),
            y: cy.evaluate({ ...scopeBase, t }),
          };
        }
      };

      // Polar concentric rings guide
      if (isPolar) {
        const origin = worldToScreen(0, 0, vp, width, height);
        ctx.save();
        ctx.strokeStyle = 'rgba(34, 211, 238, 0.1)';
        ctx.lineWidth = 1;
        for (let r = 1; r <= 6; r++) {
          ctx.beginPath();
          ctx.arc(origin.sx, origin.sy, r * vp.scale, 0, Math.PI * 2);
          ctx.stroke();
        }
        ctx.restore();
      }

      const steps = 650;
      const span = Math.max(1e-4, tMax - tMin);
      ctx.save();
      ctx.strokeStyle = theme.curvePrimary;
      ctx.lineWidth = 2.3;
      ctx.shadowColor = theme.curvePrimary;
      ctx.shadowBlur = theme.isLight ? 0 : 6;
      ctx.beginPath();
      let pen = false;
      for (let i = 0; i <= steps; i++) {
        const t = tMin + (i / steps) * span;
        const p = evalParam(t);
        if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) {
          pen = false;
          continue;
        }
        const sp = worldToScreen(p.x, p.y, vp, width, height);
        if (!pen) {
          ctx.moveTo(sp.sx, sp.sy);
          pen = true;
        } else {
          ctx.lineTo(sp.sx, sp.sy);
        }
      }
      ctx.stroke();
      ctx.restore();

      // Animated particle with velocity & normal acceleration vectors
      const curT = tMin + paramTProgressRef.current * span;
      const p0 = evalParam(curT);
      if (Number.isFinite(p0.x) && Number.isFinite(p0.y)) {
        const h = 1e-3;
        const pPlus = evalParam(curT + h);
        const pMinus = evalParam(curT - h);
        const sp0 = worldToScreen(p0.x, p0.y, vp, width, height);

        if (
          Number.isFinite(pPlus.x) &&
          Number.isFinite(pPlus.y) &&
          Number.isFinite(pMinus.x) &&
          Number.isFinite(pMinus.y)
        ) {
          const vx = (pPlus.x - pMinus.x) / (2 * h);
          const vy = (pPlus.y - pMinus.y) / (2 * h);
          const ax = (pPlus.x - 2 * p0.x + pMinus.x) / (h * h);
          const ay = (pPlus.y - 2 * p0.y + pMinus.y) / (h * h);

          const vMag = Math.hypot(vx, vy);
          const vScale = vMag > 1e-5 ? Math.min(1.4, Math.max(0.5, 1.2 / vMag)) : 0;

          // Velocity vector (emerald)
          if (vMag > 1e-5) {
            const vTip = worldToScreen(
              p0.x + vx * vScale,
              p0.y + vy * vScale,
              vp,
              width,
              height
            );
            ctx.strokeStyle = '#34d399';
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.moveTo(sp0.sx, sp0.sy);
            ctx.lineTo(vTip.sx, vTip.sy);
            ctx.stroke();
          }

          // Curvature/Acceleration vector (amber)
          const aMag = Math.hypot(ax, ay);
          if (aMag > 1e-5) {
            const aScale = Math.min(1.1, 0.9 / aMag);
            const aTip = worldToScreen(
              p0.x + ax * aScale,
              p0.y + ay * aScale,
              vp,
              width,
              height
            );
            ctx.strokeStyle = '#f59e0b';
            ctx.lineWidth = 1.8;
            ctx.beginPath();
            ctx.moveTo(sp0.sx, sp0.sy);
            ctx.lineTo(aTip.sx, aTip.sy);
            ctx.stroke();
          }
        }

        // Particle glow
        ctx.fillStyle = '#fff';
        ctx.shadowColor = '#22d3ee';
        ctx.shadowBlur = 12;
        ctx.beginPath();
        ctx.arc(sp0.sx, sp0.sy, 5.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.shadowBlur = 0;

        // Readout
        drawHudPill(ctx, {
          x: 14,
          y: height - 46,
          height: 32,
          canvasWidth: width,
          font: '11px ui-monospace, monospace',
          border: theme.isLight ? 'rgba(2, 132, 199, 0.35)' : 'rgba(34, 211, 238, 0.35)',
          text: `${isPolar ? 'θ' : 't'} = ${formatNum(curT, 2)}   (${formatNum(p0.x, 2)}, ${formatNum(p0.y, 2)})`,
        });
      }
    }

    // ---------------------------------------------------------
    // MODE 4: 2D VECTOR FIELDS & ODE PHASE PORTRAITS
    // ---------------------------------------------------------
    if (mode === 'vectorfield') {
      const pFn = compiled.list[0];
      const qFn = compiled.list[1];
      if (pFn && qFn && !pFn.error && !qFn.error) {
        // Draw arrow grid
        const spacing = 42;
        for (let sy = spacing * 0.5; sy < height; sy += spacing) {
          for (let sx = spacing * 0.5; sx < width; sx += spacing) {
            const { wx, wy } = screenToWorld(sx, sy, vp, width, height);
            const vx = pFn.evaluate({ ...scopeBase, x: wx, y: wy });
            const vy = qFn.evaluate({ ...scopeBase, x: wx, y: wy });
            if (!Number.isFinite(vx) || !Number.isFinite(vy)) continue;
            const mag = Math.hypot(vx, vy);
            if (mag < 1e-6) continue;

            const angle = Math.atan2(-vy, vx);
            const len = clamp(Math.log1p(mag) * 7, 8, 22);
            const heat = clamp(mag / 4, 0, 1);
            ctx.strokeStyle = `rgba(${Math.round(56 + heat * 180)}, ${Math.round(
              189 - heat * 40
            )}, ${Math.round(248 - heat * 180)}, 0.45)`;
            ctx.lineWidth = 1.25;
            const ex = sx + Math.cos(angle) * len;
            const ey = sy + Math.sin(angle) * len;
            ctx.beginPath();
            ctx.moveTo(sx, sy);
            ctx.lineTo(ex, ey);
            ctx.lineTo(ex - 4.5 * Math.cos(angle - 0.5), ey - 4.5 * Math.sin(angle - 0.5));
            ctx.moveTo(ex, ey);
            ctx.lineTo(ex - 4.5 * Math.cos(angle + 0.5), ey - 4.5 * Math.sin(angle + 0.5));
            ctx.stroke();
          }
        }

        // Draw flowing streamline particles
        const particles = particlesRef.current;
        for (let i = 0; i < particles.length; i++) {
          const pt = particles[i]!;
          if (pt.trail.length < 2) continue;
          ctx.beginPath();
          for (let j = 0; j < pt.trail.length; j++) {
            const tp = pt.trail[j]!;
            const sp = worldToScreen(tp.x, tp.y, vp, width, height);
            if (j === 0) ctx.moveTo(sp.sx, sp.sy);
            else ctx.lineTo(sp.sx, sp.sy);
          }
          ctx.strokeStyle = pt.pinned
            ? 'rgba(251, 191, 36, 0.85)'
            : 'rgba(34, 211, 238, 0.55)';
          ctx.lineWidth = pt.pinned ? 2.2 : 1.4;
          ctx.stroke();

          const head = worldToScreen(pt.x, pt.y, vp, width, height);
          ctx.fillStyle = pt.pinned ? '#fcd34d' : '#a5f3fc';
          ctx.beginPath();
          ctx.arc(head.sx, head.sy, pt.pinned ? 3.5 : 2, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }

    // ---------------------------------------------------------
    // MODE 5: 2.5D/3D SURFACE & CONTOUR EXPLORER
    // ---------------------------------------------------------
    if (mode === 'surface3d') {
      const expr = compiled.list[0];
      if (expr && !expr.error) {
        if (surfaceView === 'contour') {
          const key = `${theme.mode}|c|${expr.source}|${JSON.stringify(scopeBase)}|${vp.centerX.toFixed(4)}|${vp.centerY.toFixed(4)}|${vp.scale.toFixed(2)}|${width}x${height}`;
          if (!offscreenRef.current) offscreenRef.current = document.createElement('canvas');
          const off = offscreenRef.current;
          if (off.width !== Math.floor(width * dpr) || off.height !== Math.floor(height * dpr)) {
            off.width = Math.floor(width * dpr);
            off.height = Math.floor(height * dpr);
            offscreenKeyRef.current = '';
          }
          if (offscreenKeyRef.current !== key) {
            offscreenKeyRef.current = key;
            const octx = off.getContext('2d');
            if (octx) {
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
                  const z = expr.evaluate({ ...scopeBase, x: wx, y: wy });
                  vals[r * cols + c] = z;
                  if (Number.isFinite(z)) {
                    if (z < minZ) minZ = z;
                    if (z > maxZ) maxZ = z;
                  }
                }
              }

              const range = Math.max(1e-6, maxZ - minZ);
              octx.setTransform(dpr, 0, 0, dpr, 0, 0);
              octx.clearRect(0, 0, width, height);

              for (let r = 0; r < rows; r++) {
                for (let c = 0; c < cols; c++) {
                  const z = vals[r * cols + c]!;
                  if (!Number.isFinite(z)) continue;
                  const norm = Math.pow(clamp((z - minZ) / range, 0, 1), 0.7);
                  const [cr, cg, cb] = elevationColor(norm);
                  // Highlight contour bands
                  const band = Math.abs(((z - minZ) / range) * 14 - Math.round(((z - minZ) / range) * 14));
                  const alpha = band < 0.08 ? 0.72 : 0.45;
                  octx.fillStyle = `rgba(${cr}, ${cg}, ${cb}, ${alpha})`;
                  octx.fillRect(c * step, r * step, step, step);
                }
              }
            }
          }
          ctx.drawImage(off, 0, 0, width, height);
          drawScientificGrid(ctx, width, height, vp);
        } else {
          // 3D Rotatable Wireframe + Elevation Surface
          const range = 3.2;
          const N = 34;
          const cosY = Math.cos(yaw);
          const sinY = Math.sin(yaw);
          const cosP = Math.cos(pitch);
          const sinP = Math.sin(pitch);
          const camDist = 11;
          const fov = Math.min(width, height) * 1.15;

          const zGrid = new Float64Array((N + 1) * (N + 1));
          let minZ = Infinity;
          let maxZ = -Infinity;
          for (let i = 0; i <= N; i++) {
            const x = -range + (i / N) * (2 * range);
            for (let j = 0; j <= N; j++) {
              const y = -range + (j / N) * (2 * range);
              const z = expr.evaluate({ ...scopeBase, x, y });
              zGrid[i * (N + 1) + j] = z;
              if (Number.isFinite(z)) {
                if (z < minZ) minZ = z;
                if (z > maxZ) maxZ = z;
              }
            }
          }
          const zSpan = Math.max(1e-4, maxZ - minZ);
          const zScale = zSpan > 8 ? 3.5 / zSpan : zSpan < 0.5 ? 1.5 : 0.65;
          const zMid = Number.isFinite(minZ) && Number.isFinite(maxZ) ? (minZ + maxZ) * 0.5 : 0;

          const project = (x: number, y: number, z: number) => {
            const zAdj = clamp((z - zMid) * zScale, -3.5, 3.5);
            // Rotate around Z (yaw), then tilt (pitch)
            const x1 = x * cosY - y * sinY;
            const y1 = x * sinY + y * cosY;
            const y2 = y1 * cosP - zAdj * sinP;
            const z2 = y1 * sinP + zAdj * cosP;
            const depth = camDist - y2;
            const persp = fov / Math.max(depth, 1.5);
            return {
              sx: width * 0.5 + x1 * persp,
              sy: height * 0.54 - z2 * persp,
              depth,
            };
          };

          // Build quads sorted back-to-front (painter's algorithm)
          interface Quad {
            pts: Array<{ sx: number; sy: number }>;
            depth: number;
            normZ: number;
          }
          const quads: Quad[] = [];
          for (let i = 0; i < N; i++) {
            const x0 = -range + (i / N) * (2 * range);
            const x1 = -range + ((i + 1) / N) * (2 * range);
            for (let j = 0; j < N; j++) {
              const y0 = -range + (j / N) * (2 * range);
              const y1 = -range + ((j + 1) / N) * (2 * range);
              const z00 = zGrid[i * (N + 1) + j]!;
              const z10 = zGrid[(i + 1) * (N + 1) + j]!;
              const z11 = zGrid[(i + 1) * (N + 1) + j + 1]!;
              const z01 = zGrid[i * (N + 1) + j + 1]!;
              if (
                !Number.isFinite(z00) ||
                !Number.isFinite(z10) ||
                !Number.isFinite(z11) ||
                !Number.isFinite(z01)
              ) {
                continue;
              }
              const p00 = project(x0, y0, z00);
              const p10 = project(x1, y0, z10);
              const p11 = project(x1, y1, z11);
              const p01 = project(x0, y1, z01);
              const avgDepth = (p00.depth + p10.depth + p11.depth + p01.depth) * 0.25;
              const avgZ = (z00 + z10 + z11 + z01) * 0.25;
              quads.push({
                pts: [p00, p10, p11, p01],
                depth: avgDepth,
                normZ: clamp((avgZ - minZ) / zSpan, 0, 1),
              });
            }
          }
          quads.sort((a, b) => b.depth - a.depth);

          for (let q = 0; q < quads.length; q++) {
            const quad = quads[q]!;
            const [cr, cg, cb] = elevationColor(quad.normZ);
            ctx.fillStyle = `rgba(${cr}, ${cg}, ${cb}, 0.72)`;
            ctx.strokeStyle = `rgba(${Math.min(255, cr + 35)}, ${Math.min(
              255,
              cg + 35
            )}, ${Math.min(255, cb + 35)}, 0.48)`;
            ctx.lineWidth = 0.7;
            ctx.beginPath();
            ctx.moveTo(quad.pts[0]!.sx, quad.pts[0]!.sy);
            ctx.lineTo(quad.pts[1]!.sx, quad.pts[1]!.sy);
            ctx.lineTo(quad.pts[2]!.sx, quad.pts[2]!.sy);
            ctx.lineTo(quad.pts[3]!.sx, quad.pts[3]!.sy);
            ctx.closePath();
            ctx.fill();
            ctx.stroke();
          }

          // 3D Axis triad
          const o3 = project(0, 0, zMid);
          const axX = project(range * 1.15, 0, zMid);
          const axY = project(0, range * 1.15, zMid);
          ctx.lineWidth = 1.6;
          ctx.strokeStyle = '#f87171';
          ctx.beginPath();
          ctx.moveTo(o3.sx, o3.sy);
          ctx.lineTo(axX.sx, axX.sy);
          ctx.stroke();
          ctx.strokeStyle = '#34d399';
          ctx.beginPath();
          ctx.moveTo(o3.sx, o3.sy);
          ctx.lineTo(axY.sx, axY.sy);
          ctx.stroke();

          ctx.save();
          ctx.font = '11px ui-monospace, monospace';
          ctx.textAlign = 'left';
          ctx.textBaseline = 'middle';
          ctx.fillStyle = '#fca5a5';
          ctx.fillText('x', axX.sx + 6, axX.sy);
          ctx.fillStyle = '#6ee7b7';
          ctx.fillText('y', axY.sx + 6, axY.sy);
          ctx.restore();

          drawHudPill(ctx, {
            x: 14,
            y: height - 42,
            height: 28,
            canvasWidth: width,
            font: '11px ui-monospace, monospace',
            color: theme.textSecondary,
            text: 'Drag canvas to rotate 3D surface',
          });
        }
      }
    }

    // ---------------------------------------------------------
    // MODE 6: FOURIER SERIES & EPICYCLE SYNTHESIZER
    // ---------------------------------------------------------
    if (mode === 'fourier') {
      const origin = worldToScreen(-2.4, 0, vp, width, height);
      const radiusScale = vp.scale * 1.15;
      const customExpr = compiled.list[0];

      // Compute harmonic coefficients (amplitude & frequency multiplier)
      const harmonics: Array<{ n: number; amp: number; isCos?: boolean }> = [];
      for (let k = 0; k < fourierN; k++) {
        if (fourierType === 'square') {
          const n = 2 * k + 1;
          harmonics.push({ n, amp: 4 / (Math.PI * n) });
        } else if (fourierType === 'sawtooth') {
          const n = k + 1;
          const sign = n % 2 === 0 ? -1 : 1;
          harmonics.push({ n, amp: (2 * sign) / (Math.PI * n) });
        } else if (fourierType === 'triangle') {
          const n = 2 * k + 1;
          const sign = k % 2 === 0 ? 1 : -1;
          harmonics.push({ n, amp: (8 * sign) / (Math.PI * Math.PI * n * n) });
        } else if (fourierType === 'rectified') {
          const n = k + 1;
          harmonics.push({ n, amp: 1.5 / (n * n) });
        } else {
          // Custom
          const n = k + 1;
          harmonics.push({ n, amp: 1 });
        }
      }

      // Draw rotating epicycles on the left (except custom generic expr)
      const phase = fourierPhaseRef.current;
      let cx = origin.sx;
      let cy = origin.sy;

      if (fourierType !== 'custom') {
        for (let i = 0; i < harmonics.length; i++) {
          const h = harmonics[i]!;
          const prevX = cx;
          const prevY = cy;
          const rPx = Math.abs(h.amp) * radiusScale;
          const angle = h.n * phase + (h.amp < 0 ? Math.PI : 0);

          ctx.strokeStyle = 'rgba(148, 163, 184, 0.2)';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.arc(prevX, prevY, rPx, 0, Math.PI * 2);
          ctx.stroke();

          cx += rPx * Math.cos(angle);
          cy -= rPx * Math.sin(angle);

          ctx.strokeStyle = 'rgba(34, 211, 238, 0.7)';
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.moveTo(prevX, prevY);
          ctx.lineTo(cx, cy);
          ctx.stroke();
        }
      }

      // Draw synthesized wave across the viewport
      const waveStartX = fourierType !== 'custom' ? origin.sx + radiusScale * 1.9 : 0;
      ctx.save();
      ctx.strokeStyle = theme.curvePrimary;
      ctx.lineWidth = 2.4;
      ctx.shadowColor = theme.curvePrimary;
      ctx.shadowBlur = theme.isLight ? 0 : 7;
      ctx.beginPath();

      const evalFourier = (x: number) => {
        if (fourierType === 'custom') {
          if (!customExpr || customExpr.error) return NaN;
          let sum = 0;
          for (let k = 1; k <= fourierN; k++) {
            const term = customExpr.evaluate({ ...scopeBase, n: k, x: x - phase });
            if (Number.isFinite(term)) sum += term;
          }
          return sum;
        }
        let sum = 0;
        for (let i = 0; i < harmonics.length; i++) {
          const h = harmonics[i]!;
          sum += h.amp * Math.sin(h.n * x);
        }
        return sum;
      };

      let pen = false;
      for (let sx = waveStartX; sx <= width; sx += 1.5) {
        const xVal =
          fourierType !== 'custom'
            ? phase - ((sx - waveStartX) / vp.scale)
            : screenToWorld(sx, 0, vp, width, height).wx;
        const wy = evalFourier(xVal);
        if (!Number.isFinite(wy)) {
          pen = false;
          continue;
        }
        const sy =
          fourierType !== 'custom'
            ? origin.sy - wy * radiusScale
            : worldToScreen(0, wy, vp, width, height).sy;
        if (!pen) {
          ctx.moveTo(sx, sy);
          pen = true;
        } else {
          ctx.lineTo(sx, sy);
        }
      }
      ctx.stroke();
      ctx.restore();

      // Connector line from epicycle tip to waveform start
      if (fourierType !== 'custom') {
        const y0 = evalFourier(phase);
        const targetY = origin.sy - y0 * radiusScale;
        ctx.save();
        ctx.setLineDash([4, 4]);
        ctx.strokeStyle = 'rgba(251, 191, 36, 0.8)';
        ctx.lineWidth = 1.4;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(waveStartX, targetY);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = '#fbbf24';
        ctx.beginPath();
        ctx.arc(waveStartX, targetY, 4.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
    }

    ctx.restore();
  }, [
    size,
    viewportRef,
    vpVersion,
    mode,
    surfaceView,
    compiled.list,
    showIntegral,
    integralA,
    integralB,
    showTangent,
    isPolar,
    tMin,
    tMax,
    yaw,
    pitch,
    fourierType,
    fourierN,
  ]);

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

  // Single-step button trigger
  const lastStepSignalRef = useRef(stepSignal);
  useEffect(() => {
    if (stepSignal !== lastStepSignalRef.current) {
      lastStepSignalRef.current = stepSignal;
      stepOnce();
    }
  }, [stepSignal, stepOnce]);

  // Pointer interactions (Pan, Zoom, Bound handles, 3D rotate, Vector field spawn)
  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const rect = e.currentTarget.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const factor = e.deltaY < 0 ? 1.12 : 1 / 1.12;
    zoomAt(sx, sy, size.width, size.height, factor);
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    lastMouseRef.current = { x: sx, y: sy };

    // Middle click or Space+Left -> Pan
    if (e.button === 1 || spaceDown) {
      dragModeRef.current = 'pan';
      return;
    }

    if (mode === 'surface3d' && surfaceView === '3d') {
      dragModeRef.current = 'rotate3d';
      return;
    }

    if (mode === 'explicit' && showIntegral) {
      const vp = viewportRef.current;
      const originY = clamp(
        worldToScreen(0, 0, vp, size.width, size.height).sy,
        16,
        size.height - 16
      );
      const ax = worldToScreen(integralA, 0, vp, size.width, size.height).sx;
      const bx = worldToScreen(integralB, 0, vp, size.width, size.height).sx;
      if (Math.hypot(sx - ax, sy - originY) < 16) {
        dragModeRef.current = 'boundA';
        return;
      }
      if (Math.hypot(sx - bx, sy - originY) < 16) {
        dragModeRef.current = 'boundB';
        return;
      }
    }

    if (mode === 'vectorfield' && e.button === 0 && !spaceDown) {
      const { wx, wy } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
      particlesRef.current.push({
        x: wx,
        y: wy,
        age: 0,
        maxAge: 20,
        trail: [{ x: wx, y: wy }],
        pinned: true,
      });
      if (particlesRef.current.length > 210) {
        particlesRef.current.shift();
      }
    }

    dragModeRef.current = 'pan';
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    hoverScreenRef.current = { sx, sy };

    const dx = sx - lastMouseRef.current.x;
    const dy = sy - lastMouseRef.current.y;
    lastMouseRef.current = { x: sx, y: sy };

    if (dragModeRef.current === 'pan') {
      panByPixels(dx, dy);
    } else if (dragModeRef.current === 'rotate3d') {
      setYaw((y) => y + dx * 0.008);
      setPitch((p) => clamp(p + dy * 0.008, -1.45, 1.45));
    } else if (dragModeRef.current === 'boundA') {
      const { wx } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
      setIntegralA(Number(wx.toFixed(2)));
    } else if (dragModeRef.current === 'boundB') {
      const { wx } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
      setIntegralB(Number(wx.toFixed(2)));
    }
  };

  const handleMouseUp = () => {
    dragModeRef.current = 'none';
  };

  const handleEq1Input = (val: string) => {
    onEq1Change(val);
    onPresetChange('custom');
    if (autoDetect) {
      const detected = detectModeFromSyntax(val, Boolean(eq2.trim()));
      if (detected && detected !== mode) {
        onModeChange(detected);
        if (detected === 'parametric') {
          setIsPolar(/^r\s*=|\btheta\b/i.test(val));
        }
      }
    }
  };

  // Compute live integral readout for sidebar
  const liveIntegral = useMemo(() => {
    if (mode !== 'explicit' || !showIntegral) return null;
    const primary = compiled.list[0];
    if (!primary || primary.error) return null;
    const val = simpsonIntegral(
      (x) => primary.evaluate({ ...params, x }),
      integralA,
      integralB
    );
    return Number.isFinite(val) ? val : null;
  }, [mode, showIntegral, compiled.list, params, integralA, integralB]);

  useEffect(() => {
    reportLabMetrics(1, {
      mode,
      integral: liveIntegral ?? 0,
      integralSpan: Math.abs(integralB - integralA),
      paramCount: freeParams.length,
      fourierN,
    });
  }, [mode, liveIntegral, integralA, integralB, freeParams.length, fourierN]);

  const modeTabs: Array<{ id: GraphMode; label: string; icon: React.ReactNode }> = [
    { id: 'explicit', label: 'Explicit y=f(x)', icon: <Activity className="w-3.5 h-3.5" /> },
    { id: 'implicit', label: 'Implicit F=0', icon: <Layers className="w-3.5 h-3.5" /> },
    { id: 'parametric', label: 'Param / Polar', icon: <Compass className="w-3.5 h-3.5" /> },
    { id: 'vectorfield', label: 'Vector / ODE', icon: <Flame className="w-3.5 h-3.5" /> },
    { id: 'surface3d', label: '3D & Contour', icon: <Eye className="w-3.5 h-3.5" /> },
    { id: 'fourier', label: 'Fourier', icon: <Waves className="w-3.5 h-3.5" /> },
  ];

  const filteredPresets = useMemo(() => {
    if (activeCategory === 'All') return GRAPH_PRESETS;
    return GRAPH_PRESETS.filter((p) => p.category === activeCategory);
  }, [activeCategory]);

  // Build expression string for sending f(x,y) to Tab 2 Optimizer Race
  const handleSendToOpt = () => {
    let raw = eq1.trim().replace(/^z\s*=|^f\s*\(\s*x\s*,\s*y\s*\)\s*=/i, '').trim();
    // Substitute any active free parameter values so Tab 2 gets a clean f(x,y)
    for (const [k, v] of Object.entries(params)) {
      if (k !== 'x' && k !== 'y') {
        raw = raw.replace(new RegExp(`\\b${k}\\b`, 'g'), `(${v})`);
      }
    }
    onSendToOptimizer(raw);
  };

  return (
    <div className="flex flex-col lg:flex-row w-full h-full overflow-hidden bg-[#090D16]">
      {/* Left Control Sidebar */}
      <aside className="w-full lg:w-[355px] xl:w-[375px] shrink-0 bg-[#111827] border-b lg:border-b-0 lg:border-r border-[#1F2937] flex flex-col max-h-[46vh] lg:max-h-full overflow-y-auto">
        {/* Preset Drawer Trigger + Auto-Detect */}
        <div className="p-3.5 border-b border-[#1F2937] flex items-center justify-between gap-2">
          <button
            type="button"
            onClick={() => setDrawerOpen((o) => !o)}
            className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-medium border transition-colors ${
              drawerOpen
                ? 'bg-cyan-500/20 text-cyan-300 border-cyan-500/40'
                : 'bg-[#151E2E] hover:bg-[#1E293B] text-slate-200 border-[#263246]'
            }`}
          >
            <BookOpen className="w-3.5 h-3.5 text-cyan-400" />
            Knowledge Presets
          </button>

          <label className="inline-flex items-center gap-1.5 text-[11px] text-slate-400 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={autoDetect}
              onChange={(e) => setAutoDetect(e.target.checked)}
              className="rounded border-slate-600 bg-slate-800 text-cyan-500 focus:ring-0"
            />
            Auto-Detect Mode
          </label>
        </div>

        {/* Collapsible Knowledge Preset Drawer */}
        {drawerOpen && (
          <div className="p-3 border-b border-[#1F2937] bg-[#0D1320] space-y-2.5">
            <div className="flex flex-wrap gap-1">
              {['All', ...PRESET_CATEGORIES].map((cat) => (
                <button
                  key={cat}
                  type="button"
                  onClick={() => setActiveCategory(cat)}
                  className={`px-2 py-0.5 rounded text-[10px] font-medium transition-colors ${
                    activeCategory === cat
                      ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40'
                      : 'bg-[#151E2E] text-slate-400 hover:text-slate-200 border border-transparent'
                  }`}
                >
                  {cat}
                </button>
              ))}
            </div>
            <div className="max-h-56 overflow-y-auto space-y-1.5 pr-1">
              {filteredPresets.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => applyPreset(p)}
                  className={`w-full text-left p-2 rounded-lg border transition-colors ${
                    presetId === p.id
                      ? 'bg-cyan-500/15 border-cyan-500/40'
                      : 'bg-[#111827] hover:bg-[#172033] border-[#1F2937]'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-medium text-slate-100">{p.title}</span>
                    <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-cyan-300 font-mono">
                      {p.mode}
                    </span>
                  </div>
                  <p className="text-[11px] text-slate-400 mt-0.5">{p.subtitle}</p>
                </button>
              ))}
            </div>
          </div>
        )}

        {/* 6 Adaptive Rendering Modes */}
        <div className="p-3.5 border-b border-[#1F2937]">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 mb-2">
            Rendering Mode
          </div>
          <div className="grid grid-cols-2 gap-1.5">
            {modeTabs.map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => {
                  onModeChange(m.id);
                  offscreenKeyRef.current = '';
                }}
                className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium border transition-all ${
                  mode === m.id
                    ? 'bg-cyan-500/15 text-cyan-300 border-cyan-500/45 shadow-sm'
                    : 'bg-[#0D1320] hover:bg-[#162033] text-slate-400 hover:text-slate-200 border-[#1F2937]'
                }`}
              >
                {m.icon}
                <span className="truncate">{m.label}</span>
              </button>
            ))}
          </div>
        </div>

        {/* Equation Inputs */}
        <div className="p-3.5 border-b border-[#1F2937] space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              {mode === 'vectorfield'
                ? 'Vector Field (P(x,y), Q(x,y))'
                : mode === 'parametric'
                ? isPolar
                  ? 'Polar Curve r = f(theta)'
                  : 'Parametric (x(t), y(t))'
                : mode === 'fourier'
                ? 'Fourier Synthesizer'
                : 'Equation Input'}
            </span>
            {mode === 'explicit' && !showEq3 && (
              <button
                type="button"
                onClick={() => setShowEq3(true)}
                className="inline-flex items-center gap-1 text-[11px] text-cyan-400 hover:text-cyan-300"
              >
                <Plus className="w-3 h-3" /> Add f₃
              </button>
            )}
          </div>

          {mode !== 'fourier' || fourierType === 'custom' ? (
            <div className="space-y-2">
              <div className="relative">
                <span className="absolute left-2.5 top-2.5 w-2 h-2 rounded-full bg-cyan-400" />
                <input
                  type="text"
                  value={eq1}
                  onChange={(e) => handleEq1Input(e.target.value)}
                  placeholder={
                    mode === 'surface3d'
                      ? 'z = sin(x) * cos(y)'
                      : mode === 'implicit'
                      ? 'x^2 + y^2 = 9'
                      : 'y = sin(x)'
                  }
                  className="w-full pl-6 pr-2.5 py-1.5 rounded-lg bg-[#090D16] border border-[#263246] focus:border-cyan-500 focus:outline-none font-mono text-xs text-slate-100"
                />
                {compiled.list[0]?.error && (
                  <p className="text-[11px] text-rose-400 mt-1 font-mono">
                    {compiled.list[0].error}
                  </p>
                )}
              </div>

              {(mode === 'explicit' ||
                (mode === 'parametric' && !isPolar) ||
                mode === 'vectorfield') && (
                <div className="relative">
                  <span className="absolute left-2.5 top-2.5 w-2 h-2 rounded-full bg-emerald-400" />
                  <input
                    type="text"
                    value={eq2}
                    onChange={(e) => onEq2Change(e.target.value)}
                    placeholder={
                      mode === 'vectorfield'
                        ? 'Q(x, y) = ...'
                        : mode === 'parametric'
                        ? 'y(t) = ...'
                        : 'Optional 2nd curve y = ...'
                    }
                    className="w-full pl-6 pr-2.5 py-1.5 rounded-lg bg-[#090D16] border border-[#263246] focus:border-emerald-500 focus:outline-none font-mono text-xs text-slate-100"
                  />
                  {compiled.list[1]?.error && (
                    <p className="text-[11px] text-rose-400 mt-1 font-mono">
                      {compiled.list[1].error}
                    </p>
                  )}
                </div>
              )}

              {mode === 'explicit' && showEq3 && (
                <div className="relative flex items-center gap-1.5">
                  <span className="absolute left-2.5 top-2.5 w-2 h-2 rounded-full bg-amber-400" />
                  <input
                    type="text"
                    value={eq3}
                    onChange={(e) => setEq3(e.target.value)}
                    placeholder="Optional 3rd curve y = ..."
                    className="w-full pl-6 pr-2.5 py-1.5 rounded-lg bg-[#090D16] border border-[#263246] focus:border-amber-500 focus:outline-none font-mono text-xs text-slate-100"
                  />
                  <button
                    type="button"
                    onClick={() => {
                      setShowEq3(false);
                      setEq3('');
                    }}
                    className="p-1.5 text-slate-400 hover:text-rose-400"
                    title="Remove 3rd curve"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              )}
            </div>
          ) : null}

          {/* Mode-Specific Controls */}
          {mode === 'explicit' && (
            <div className="pt-1 space-y-2">
              <div className="flex items-center justify-between gap-2 text-xs">
                <label className="inline-flex items-center gap-1.5 text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showTangent}
                    onChange={(e) => setShowTangent(e.target.checked)}
                    className="rounded border-slate-600 bg-slate-800 text-cyan-500"
                  />
                  Tangent &amp; Normal
                </label>
                <label className="inline-flex items-center gap-1.5 text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showIntegral}
                    onChange={(e) => setShowIntegral(e.target.checked)}
                    className="rounded border-slate-600 bg-slate-800 text-cyan-500"
                  />
                  Definite Integral
                </label>
              </div>
              {showIntegral && (
                <div className="p-2 rounded-lg bg-[#090D16] border border-[#1F2937] space-y-1.5">
                  <div className="flex items-center justify-between text-[11px] font-mono">
                    <span className="text-amber-300">
                      Bounds [a={integralA.toFixed(2)}, b={integralB.toFixed(2)}]
                    </span>
                    <span className="text-cyan-300 font-semibold tabular-nums">
                      ∫ = {liveIntegral !== null ? formatNum(liveIntegral, 4) : '—'}
                    </span>
                  </div>
                  <p className="text-[10px] text-slate-400">
                    Drag amber handles on the x-axis to adjust [a, b].
                  </p>
                </div>
              )}
            </div>
          )}

          {mode === 'parametric' && (
            <div className="pt-1 space-y-2">
              <div className="flex gap-1.5">
                <button
                  type="button"
                  onClick={() => setIsPolar(false)}
                  className={`flex-1 py-1 rounded text-xs font-medium border ${
                    !isPolar
                      ? 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40'
                      : 'bg-[#090D16] text-slate-400 border-[#1F2937]'
                  }`}
                >
                  Parametric (x(t), y(t))
                </button>
                <button
                  type="button"
                  onClick={() => setIsPolar(true)}
                  className={`flex-1 py-1 rounded text-xs font-medium border ${
                    isPolar
                      ? 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40'
                      : 'bg-[#090D16] text-slate-400 border-[#1F2937]'
                  }`}
                >
                  Polar r = f(θ)
                </button>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <label className="text-[11px] text-slate-400">
                  {isPolar ? 'θ min' : 't min'}
                  <input
                    type="number"
                    step="0.5"
                    value={tMin}
                    onChange={(e) => setTMin(Number(e.target.value) || 0)}
                    className="mt-0.5 w-full px-2 py-1 rounded bg-[#090D16] border border-[#263246] font-mono text-xs text-slate-200"
                  />
                </label>
                <label className="text-[11px] text-slate-400">
                  {isPolar ? 'θ max' : 't max'}
                  <input
                    type="number"
                    step="0.5"
                    value={tMax}
                    onChange={(e) => setTMax(Math.max(tMin + 0.1, Number(e.target.value) || 6.28))}
                    className="mt-0.5 w-full px-2 py-1 rounded bg-[#090D16] border border-[#263246] font-mono text-xs text-slate-200"
                  />
                </label>
              </div>
            </div>
          )}

          {mode === 'vectorfield' && (
            <div className="flex items-center justify-between pt-1">
              <span className="text-[11px] text-slate-400">
                Click canvas to spawn pinned orbit
              </span>
              <button
                type="button"
                onClick={initParticles}
                className="text-[11px] text-cyan-400 hover:text-cyan-300 font-medium"
              >
                Reseed Flow
              </button>
            </div>
          )}

          {mode === 'surface3d' && (
            <div className="pt-1 space-y-2">
              <div className="flex gap-1.5">
                <button
                  type="button"
                  onClick={() => setSurfaceView('3d')}
                  className={`flex-1 py-1 rounded text-xs font-medium border ${
                    surfaceView === '3d'
                      ? 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40'
                      : 'bg-[#090D16] text-slate-400 border-[#1F2937]'
                  }`}
                >
                  3D Surface
                </button>
                <button
                  type="button"
                  onClick={() => setSurfaceView('contour')}
                  className={`flex-1 py-1 rounded text-xs font-medium border ${
                    surfaceView === 'contour'
                      ? 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40'
                      : 'bg-[#090D16] text-slate-400 border-[#1F2937]'
                  }`}
                >
                  2D Contour
                </button>
              </div>
              <button
                type="button"
                onClick={handleSendToOpt}
                disabled={Boolean(compiled.list[0]?.error)}
                className="w-full inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-gradient-to-r from-cyan-500/25 to-emerald-500/25 hover:from-cyan-500/35 hover:to-emerald-500/35 border border-cyan-400/45 text-cyan-200 text-xs font-semibold transition-all disabled:opacity-40"
              >
                <Sparkles className="w-3.5 h-3.5" />
                Send f(x,y) to Optimizer Race
                <ArrowUpRight className="w-3.5 h-3.5" />
              </button>
            </div>
          )}

          {mode === 'fourier' && (
            <div className="space-y-2.5 pt-1">
              <div className="grid grid-cols-3 gap-1">
                {(['square', 'sawtooth', 'triangle', 'rectified', 'custom'] as FourierWaveType[]).map(
                  (ft) => (
                    <button
                      key={ft}
                      type="button"
                      onClick={() => setFourierType(ft)}
                      className={`py-1 px-1.5 rounded text-[11px] capitalize font-medium border ${
                        fourierType === ft
                          ? 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40'
                          : 'bg-[#090D16] text-slate-400 border-[#1F2937]'
                      }`}
                    >
                      {ft}
                    </button>
                  )
                )}
              </div>
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-300">Harmonics (N)</span>
                  <span className="font-mono text-cyan-300 tabular-nums">{fourierN}</span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={50}
                  step={1}
                  value={fourierN}
                  onChange={(e) => setFourierN(Number(e.target.value))}
                  className="w-full"
                />
              </div>
            </div>
          )}
        </div>

        {/* Auto-Detected Free Parameters */}
        <div className="p-3.5 space-y-3">
          <div className="flex items-center justify-between">
            <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              <Sliders className="w-3.5 h-3.5 text-cyan-400" />
              Detected Parameters ({freeParams.length})
            </span>
          </div>

          {freeParams.length === 0 ? (
            <p className="text-xs text-slate-500">
              Add letters like <code className="text-cyan-300">a</code>,{' '}
              <code className="text-cyan-300">w</code>, or{' '}
              <code className="text-cyan-300">k</code> to spawn live sliders automatically.
            </p>
          ) : (
            <div className="space-y-2.5">
              {freeParams.map((p) => {
                const val = params[p] ?? 1;
                const meta = paramMeta[p] ?? {
                  min: -5,
                  max: 5,
                  oscillating: false,
                  phase: 0,
                };
                return (
                  <div
                    key={p}
                    className="p-2.5 rounded-lg bg-[#0D1320] border border-[#1F2937] space-y-1.5"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-xs font-semibold text-cyan-300">
                        {p} = <span className="tabular-nums text-slate-100">{val.toFixed(2)}</span>
                      </span>
                      <button
                        type="button"
                        onClick={() =>
                          setParamMeta((prev) => ({
                            ...prev,
                            [p]: { ...meta, oscillating: !meta.oscillating },
                          }))
                        }
                        className={`inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-medium border ${
                          meta.oscillating
                            ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40'
                            : 'bg-[#111827] text-slate-400 border-[#263246]'
                        }`}
                        title="Auto-oscillate parameter"
                      >
                        {meta.oscillating ? (
                          <>
                            <Pause className="w-2.5 h-2.5" /> Osc
                          </>
                        ) : (
                          <>
                            <Play className="w-2.5 h-2.5" /> Osc
                          </>
                        )}
                      </button>
                    </div>
                    <input
                      type="range"
                      min={meta.min}
                      max={meta.max}
                      step={(meta.max - meta.min) / 200}
                      value={clamp(val, meta.min, meta.max)}
                      onChange={(e) => {
                        const v = Number(e.target.value);
                        onParamsChange({ ...params, [p]: v });
                      }}
                      className="w-full"
                    />
                    <div className="flex items-center justify-between gap-2 text-[10px] text-slate-500 font-mono">
                      <input
                        type="number"
                        value={meta.min}
                        onChange={(e) => {
                          const nv = Number(e.target.value);
                          if (Number.isFinite(nv) && nv < meta.max) {
                            setParamMeta((prev) => ({ ...prev, [p]: { ...meta, min: nv } }));
                          }
                        }}
                        className="w-14 px-1 py-0.5 rounded bg-[#090D16] border border-[#1F2937] text-slate-300"
                      />
                      <span>bounds</span>
                      <input
                        type="number"
                        value={meta.max}
                        onChange={(e) => {
                          const nv = Number(e.target.value);
                          if (Number.isFinite(nv) && nv > meta.min) {
                            setParamMeta((prev) => ({ ...prev, [p]: { ...meta, max: nv } }));
                          }
                        }}
                        className="w-14 px-1 py-0.5 rounded bg-[#090D16] border border-[#1F2937] text-slate-300 text-right"
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </aside>

      {/* Main Canvas Stage */}
      <div ref={containerRef} className="relative flex-1 h-full min-h-[340px] bg-[#090D16] overflow-hidden">
        <canvas
          ref={canvasRef}
          onWheel={handleWheel}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onMouseLeave={() => {
            dragModeRef.current = 'none';
            hoverScreenRef.current = null;
          }}
          {...bindTouchGestures(size, {
            onStart: (sx, sy, hitRadius) => {
              lastMouseRef.current = { x: sx, y: sy };
              if (mode === 'surface3d' && surfaceView === '3d') {
                dragModeRef.current = 'rotate3d';
                return true;
              }
              if (mode === 'explicit' && showIntegral) {
                const vp = viewportRef.current;
                const originY = clamp(
                  worldToScreen(0, 0, vp, size.width, size.height).sy,
                  16,
                  size.height - 16
                );
                const ax = worldToScreen(integralA, 0, vp, size.width, size.height).sx;
                const bx = worldToScreen(integralB, 0, vp, size.width, size.height).sx;
                if (Math.hypot(sx - ax, sy - originY) < hitRadius) {
                  dragModeRef.current = 'boundA';
                  return true;
                }
                if (Math.hypot(sx - bx, sy - originY) < hitRadius) {
                  dragModeRef.current = 'boundB';
                  return true;
                }
              }
              return false;
            },
            onMove: (sx, sy) => {
              const dx = sx - lastMouseRef.current.x;
              const dy = sy - lastMouseRef.current.y;
              lastMouseRef.current = { x: sx, y: sy };
              if (dragModeRef.current === 'rotate3d') {
                setYaw((y) => y + dx * 0.008);
                setPitch((p) => clamp(p + dy * 0.008, -1.45, 1.45));
              } else if (dragModeRef.current === 'boundA') {
                const { wx } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
                setIntegralA(Number(wx.toFixed(2)));
              } else if (dragModeRef.current === 'boundB') {
                const { wx } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
                setIntegralB(Number(wx.toFixed(2)));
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

        {/* Top-Right Canvas Controls */}
        <div className="absolute top-3 right-3 flex items-center gap-2">
          <button
            type="button"
            onClick={() => {
              resetView();
              setYaw(0.68);
              setPitch(0.55);
            }}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#111827]/90 hover:bg-[#1E293B] border border-[#263246] text-xs text-slate-200 backdrop-blur-sm shadow-lg"
          >
            <RotateCcw className="w-3.5 h-3.5 text-cyan-400" />
            Reset View
          </button>
        </div>

        {/* Bottom-Right Zoom Hint */}
        <div className="hidden sm:flex absolute bottom-3 right-3 px-2.5 py-1 rounded-md bg-[#111827]/80 border border-[#1F2937] text-[10px] text-slate-400 pointer-events-none">
          Scroll to zoom &bull; Drag or Space+Drag to pan
        </div>
      </div>
    </div>
  );
};
