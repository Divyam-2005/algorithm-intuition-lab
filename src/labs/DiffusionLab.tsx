import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { RefreshCw, RotateCcw, Wand2 } from 'lucide-react';
import { reportLabMetrics } from '../challenges/challengeBus';
import { IntuitionCard } from '../components/IntuitionCard';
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
import { clamp, clampMagnitude } from '../utils/safeMath';
import type { DiffTargetId } from '../utils/urlState';

export interface DiffusionLabProps {
  fpsTarget: FpsTarget;
  isPlaying: boolean;
  speed: number;
  stepSignal: number;
  resetSignal: number;
  target: DiffTargetId;
  onTargetChange: (t: DiffTargetId) => void;
  stepT: number;
  onStepTChange: (t: number) => void;
  onTelemetry: (t: TelemetrySnapshot) => void;
}

const T_MAX = 50;
const DEFAULT_VP: Viewport2D = { centerX: 0, centerY: 0, scale: 95 };

function gaussRand(): number {
  const u1 = Math.max(1e-7, Math.random());
  const u2 = Math.random();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function generateTargetManifold(kind: DiffTargetId): Array<{ x: number; y: number }> {
  const pts: Array<{ x: number; y: number }> = [];
  const M = 72;
  if (kind === 'spiral') {
    for (let i = 0; i < M; i++) {
      const r = 0.25 + (i / M) * 1.95;
      const th = (i / M) * Math.PI * 3.5;
      pts.push({ x: r * Math.cos(th), y: r * Math.sin(th) });
    }
  } else if (kind === 'moons') {
    for (let i = 0; i < M; i++) {
      const cls = i < M / 2 ? 0 : 1;
      const th = ((i % (M / 2)) / (M / 2)) * Math.PI;
      const x = cls === 0 ? Math.cos(th) - 0.5 : 1 - Math.cos(th) - 0.5;
      const y = cls === 0 ? Math.sin(th) - 0.25 : 0.5 - Math.sin(th) - 0.25;
      pts.push({ x: x * 1.35, y: y * 1.35 });
    }
  } else if (kind === 'ring') {
    for (let i = 0; i < M; i++) {
      const th = (i / M) * Math.PI * 2;
      const r = i % 2 === 0 ? 1.7 : 0.75;
      pts.push({ x: r * Math.cos(th), y: r * Math.sin(th) });
    }
  } else {
    // 4x4 Grid
    for (let r = 0; r < 4; r++) {
      for (let c = 0; c < 4; c++) {
        const cx = -1.5 + c * 1.0;
        const cy = -1.5 + r * 1.0;
        for (let k = 0; k < 4; k++) {
          pts.push({ x: cx + (Math.random() - 0.5) * 0.14, y: cy + (Math.random() - 0.5) * 0.14 });
        }
      }
    }
  }
  return pts;
}

function alphaBar(t: number): number {
  const s = clamp(t / T_MAX, 0, 1);
  // Cosine schedule
  const c = Math.cos(((s + 0.008) / 1.008) * Math.PI * 0.5);
  return clamp(c * c, 0.004, 0.996);
}

/**
 * Exact analytical Gaussian-Mixture score field ∇_x log p_t(x)
 */
function computeScore(
  x: number,
  y: number,
  targets: Array<{ x: number; y: number }>,
  t: number
): { sx: number; sy: number } {
  const ab = alphaBar(t);
  const sqrtAb = Math.sqrt(ab);
  const varT = Math.max(0.012, 1 - ab);
  const inv2Var = 1 / (2 * varT);

  let maxLogW = -Infinity;
  const logW = new Float64Array(targets.length);
  for (let i = 0; i < targets.length; i++) {
    const mx = sqrtAb * targets[i]!.x;
    const my = sqrtAb * targets[i]!.y;
    const lw = -((x - mx) * (x - mx) + (y - my) * (y - my)) * inv2Var;
    logW[i] = lw;
    if (lw > maxLogW) maxLogW = lw;
  }

  let sumW = 0;
  let numX = 0;
  let numY = 0;
  for (let i = 0; i < targets.length; i++) {
    const w = Math.exp(clamp(logW[i]! - maxLogW, -50, 0));
    const mx = sqrtAb * targets[i]!.x;
    const my = sqrtAb * targets[i]!.y;
    sumW += w;
    numX += w * ((mx - x) / varT);
    numY += w * ((my - y) / varT);
  }
  sumW = Math.max(1e-12, sumW);
  return {
    sx: clampMagnitude(numX / sumW, 30),
    sy: clampMagnitude(numY / sumW, 30),
  };
}

export const DiffusionLab: React.FC<DiffusionLabProps> = ({
  fpsTarget,
  isPlaying,
  speed,
  stepSignal,
  resetSignal,
  target,
  onTargetChange,
  stepT,
  onStepTChange,
  onTelemetry,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const size = useHiDPICanvas(canvasRef);
  const spaceDown = useSpacePanKey();
  const { viewportRef, version: vpVersion, resetView, zoomAt, panByPixels, bindTouchGestures } =
    useViewportPanZoom(DEFAULT_VP);

  const [direction, setDirection] = useState<'reverse' | 'forward'>('reverse');
  const [showScoreField, setShowScoreField] = useState(true);

  const targets = useMemo(() => generateTargetManifold(target), [target]);
  const particlesRef = useRef<Array<{ x: number; y: number; noiseX: number; noiseY: number }>>([]);
  const tFloatRef = useRef(stepT);

  const initParticles = useCallback(
    (dir: 'reverse' | 'forward') => {
      const N = 130;
      const arr: Array<{ x: number; y: number; noiseX: number; noiseY: number }> = [];
      for (let i = 0; i < N; i++) {
        const nx = gaussRand();
        const ny = gaussRand();
        const tgt = targets[i % targets.length]!;
        if (dir === 'reverse') {
          arr.push({ x: nx, y: ny, noiseX: nx, noiseY: ny });
        } else {
          arr.push({ x: tgt.x, y: tgt.y, noiseX: nx, noiseY: ny });
        }
      }
      particlesRef.current = arr;
      tFloatRef.current = dir === 'reverse' ? T_MAX : 0;
      onStepTChange(Math.round(tFloatRef.current));
    },
    [targets, onStepTChange]
  );

  useEffect(() => {
    initParticles(direction);
  }, [target, direction]);

  const lastResetRef = useRef(resetSignal);
  useEffect(() => {
    if (resetSignal !== lastResetRef.current) {
      lastResetRef.current = resetSignal;
      initParticles(direction);
      resetView();
    }
  }, [resetSignal, direction, initParticles, resetView]);

  // Sync manual scrubber jumps
  const handleScrubT = (nextT: number) => {
    tFloatRef.current = nextT;
    onStepTChange(nextT);
    const ab = alphaBar(nextT);
    const sqrtAb = Math.sqrt(ab);
    const sqrt1m = Math.sqrt(1 - ab);
    const pts = particlesRef.current;
    for (let i = 0; i < pts.length; i++) {
      const tgt = targets[i % targets.length]!;
      pts[i]!.x = sqrtAb * tgt.x + sqrt1m * pts[i]!.noiseX;
      pts[i]!.y = sqrtAb * tgt.y + sqrt1m * pts[i]!.noiseY;
    }
  };

  const lastUiSyncRef = useRef(0);
  const stepDiffusion = useCallback(
    (dt: number) => {
      const pts = particlesRef.current;
      if (direction === 'reverse') {
        if (tFloatRef.current <= 0.05) {
          // Loop gently after brief pause or hold at t=0
          return;
        }
        const prevT = tFloatRef.current;
        const nextT = Math.max(0, prevT - dt * 10);
        const dtStep = (prevT - nextT) / T_MAX;
        tFloatRef.current = nextT;

        // Probability-flow ODE / Reverse SDE integration along score field
        for (let i = 0; i < pts.length; i++) {
          const p = pts[i]!;
          const sc = computeScore(p.x, p.y, targets, prevT);
          // dx = (-0.5 * beta * x - 0.5 * beta * score) * (-dt)
          const beta = 2.6 * (0.2 + prevT / T_MAX);
          p.x += (0.5 * beta * p.x + 0.85 * beta * sc.sx) * dtStep;
          p.y += (0.5 * beta * p.y + 0.85 * beta * sc.sy) * dtStep;
          p.x = clamp(p.x, -6, 6);
          p.y = clamp(p.y, -6, 6);
        }
      } else {
        if (tFloatRef.current >= T_MAX - 0.05) return;
        const nextT = Math.min(T_MAX, tFloatRef.current + dt * 10);
        tFloatRef.current = nextT;
        const ab = alphaBar(nextT);
        const sqrtAb = Math.sqrt(ab);
        const sqrt1m = Math.sqrt(1 - ab);
        for (let i = 0; i < pts.length; i++) {
          const tgt = targets[i % targets.length]!;
          pts[i]!.x = sqrtAb * tgt.x + sqrt1m * pts[i]!.noiseX;
          pts[i]!.y = sqrtAb * tgt.y + sqrt1m * pts[i]!.noiseY;
        }
      }

      const now = performance.now();
      if (now - lastUiSyncRef.current > 80) {
        lastUiSyncRef.current = now;
        onStepTChange(Math.round(tFloatRef.current));
      }
    },
    [direction, targets, onStepTChange]
  );

  const handleRender = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const { width, height, dpr } = size;
    const vp = viewportRef.current;
    const curT = tFloatRef.current;
    const theme = getCanvasTheme();

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = theme.bg;
    ctx.fillRect(0, 0, width, height);

    drawScientificGrid(ctx, width, height, vp);

    // 1. Score Vector Field ∇_x log p_t(x)
    if (showScoreField) {
      const spacing = 44;
      for (let sy = spacing * 0.5; sy < height; sy += spacing) {
        for (let sx = spacing * 0.5; sx < width; sx += spacing) {
          const { wx, wy } = screenToWorld(sx, sy, vp, width, height);
          const sc = computeScore(wx, wy, targets, curT);
          const mag = Math.hypot(sc.sx, sc.sy);
          if (mag < 1e-4) continue;
          const ang = Math.atan2(-sc.sy, sc.sx);
          const len = clamp(Math.log1p(mag) * 8, 7, 20);
          ctx.strokeStyle = 'rgba(56, 189, 248, 0.36)';
          ctx.lineWidth = 1.2;
          const ex = sx + Math.cos(ang) * len;
          const ey = sy + Math.sin(ang) * len;
          ctx.beginPath();
          ctx.moveTo(sx, sy);
          ctx.lineTo(ex, ey);
          ctx.lineTo(ex - 4 * Math.cos(ang - 0.5), ey - 4 * Math.sin(ang - 0.5));
          ctx.moveTo(ex, ey);
          ctx.lineTo(ex - 4 * Math.cos(ang + 0.5), ey - 4 * Math.sin(ang + 0.5));
          ctx.stroke();
        }
      }
    }

    // 2. Faint Target Manifold Reference
    for (let i = 0; i < targets.length; i++) {
      const sp = worldToScreen(targets[i]!.x, targets[i]!.y, vp, width, height);
      ctx.fillStyle = 'rgba(52, 211, 153, 0.22)';
      ctx.beginPath();
      ctx.arc(sp.sx, sp.sy, 3, 0, Math.PI * 2);
      ctx.fill();
    }

    // 3. Diffusing / Denoising Particles
    const pts = particlesRef.current;
    const progress = 1 - curT / T_MAX;
    for (let i = 0; i < pts.length; i++) {
      const sp = worldToScreen(pts[i]!.x, pts[i]!.y, vp, width, height);
      ctx.save();
      ctx.fillStyle =
        progress > 0.7
          ? theme.curvePrimary
          : progress > 0.3
            ? theme.curveQuaternary
            : theme.curveAccent;
      ctx.shadowColor = ctx.fillStyle;
      ctx.shadowBlur = theme.isLight ? 0 : 6;
      ctx.beginPath();
      ctx.arc(sp.sx, sp.sy, 4.2, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    ctx.restore();
  }, [size, viewportRef, vpVersion, showScoreField, targets]);

  const { stepOnce } = useSimulationLoop({
    fpsTarget,
    isPlaying,
    speed,
    fixedStepSec: 1 / 60,
    onFixedStep: stepDiffusion,
    onRender: handleRender,
    onTelemetry,
    viewportRef: containerRef,
  });

  const lastStepRef = useRef(stepSignal);
  useEffect(() => {
    if (stepSignal !== lastStepRef.current) {
      lastStepRef.current = stepSignal;
      stepDiffusion(0.15);
      onStepTChange(Math.round(tFloatRef.current));
      stepOnce();
    }
  }, [stepSignal, stepDiffusion, onStepTChange, stepOnce]);

  const dragRef = useRef(false);
  const lastMouseRef = useRef({ x: 0, y: 0 });
  const ab = alphaBar(stepT);

  useEffect(() => {
    reportLabMetrics(19, {
      target,
      direction,
      stepT,
      signalLevel: Math.sqrt(ab),
      noiseLevel: Math.sqrt(1 - ab),
    });
  }, [target, direction, stepT, ab]);

  return (
    <div className="flex flex-col lg:flex-row w-full h-full overflow-hidden bg-[#090D16]">
      <aside className="w-full lg:w-[360px] shrink-0 bg-[#111827] border-b lg:border-b-0 lg:border-r border-[#1F2937] flex flex-col max-h-[46vh] lg:max-h-full overflow-y-auto">
        <IntuitionCard
          bullets={[
            'In Reverse Denoising, pure Gaussian noise particles at t=50 follow the blue Score Vector Field ∇log p(x) back to the target shape.',
            'Switch to Forward Noising to watch crisp target data diffuse into isotropic Gaussian noise.',
            'Scrub the timestep slider t manually to inspect how the score field smooths out at high noise.',
          ]}
        />

        <div className="p-3.5 border-b border-[#1F2937] space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
              <Wand2 className="w-3.5 h-3.5 text-cyan-400" />
              Target Distribution p₀(x)
            </span>
            <button
              type="button"
              onClick={() => initParticles(direction)}
              className="inline-flex items-center gap-1 text-[11px] text-cyan-400 hover:text-cyan-300"
            >
              <RefreshCw className="w-3 h-3" /> Respawn
            </button>
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            {([
              { id: 'spiral', label: 'Spiral' },
              { id: 'moons', label: 'Two Moons' },
              { id: 'ring', label: 'Concentric Ring' },
              { id: 'grid', label: '4×4 Grid' },
            ] as Array<{ id: DiffTargetId; label: string }>).map((d) => (
              <button
                key={d.id}
                type="button"
                onClick={() => onTargetChange(d.id)}
                className={`py-1.5 rounded-lg text-xs font-medium border ${
                  target === d.id
                    ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                    : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                }`}
              >
                {d.label}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-2 gap-1.5 pt-1">
            <button
              type="button"
              onClick={() => setDirection('reverse')}
              className={`py-1.5 rounded-lg text-xs font-medium border ${
                direction === 'reverse'
                  ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              Reverse (x_T → x₀)
            </button>
            <button
              type="button"
              onClick={() => setDirection('forward')}
              className={`py-1.5 rounded-lg text-xs font-medium border ${
                direction === 'forward'
                  ? 'bg-rose-500/20 text-rose-200 border-rose-500/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              Forward (x₀ → x_T)
            </button>
          </div>
        </div>

        <div className="p-3.5 space-y-3">
          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-300">Diffusion Timestep (t)</span>
              <span className="font-mono text-cyan-300 tabular-nums">
                t = {stepT} / {T_MAX}
              </span>
            </div>
            <input
              type="range"
              min={0}
              max={T_MAX}
              step={1}
              value={stepT}
              onChange={(e) => handleScrubT(Number(e.target.value))}
              className="w-full"
            />
          </div>

          <label className="inline-flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={showScoreField}
              onChange={(e) => setShowScoreField(e.target.checked)}
              className="rounded border-slate-600 bg-slate-800 text-cyan-500"
            />
            Show Score Field ∇ₓ log pₜ(x)
          </label>

          <div className="p-2.5 rounded-lg bg-[#0D1320] border border-[#1F2937] font-mono text-xs space-y-1 tabular-nums">
            <div className="flex justify-between">
              <span className="text-slate-400">Signal (√ᾱₜ)</span>
              <span className="text-emerald-300">{Math.sqrt(ab).toFixed(3)}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Noise (√(1-ᾱₜ))</span>
              <span className="text-rose-300">{Math.sqrt(1 - ab).toFixed(3)}</span>
            </div>
          </div>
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
            dragRef.current = true;
            lastMouseRef.current = { x: e.clientX, y: e.clientY };
          }}
          onMouseMove={(e) => {
            if (dragRef.current) {
              panByPixels(e.clientX - lastMouseRef.current.x, e.clientY - lastMouseRef.current.y);
              lastMouseRef.current = { x: e.clientX, y: e.clientY };
            }
          }}
          onMouseUp={() => {
            dragRef.current = false;
          }}
          onMouseLeave={() => {
            dragRef.current = false;
          }}
          {...bindTouchGestures(size)}
          className={`w-full h-full block ${
            spaceDown ? 'cursor-grab active:cursor-grabbing' : 'cursor-grab'
          }`}
        />

        <div className="absolute top-3 right-3">
          <button
            type="button"
            onClick={() => {
              initParticles(direction);
              resetView();
            }}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#111827]/90 hover:bg-[#1E293B] border border-[#263246] text-xs text-slate-200 backdrop-blur-sm shadow-lg"
          >
            <RotateCcw className="w-3.5 h-3.5 text-cyan-400" />
            Reset View
          </button>
        </div>
      </div>
    </div>
  );
};
