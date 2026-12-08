import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { RotateCcw, Sigma } from 'lucide-react';
import { reportLabMetrics } from '../challenges/challengeBus';
import { IntuitionCard } from '../components/IntuitionCard';
import { simpsonIntegral } from '../engine/mathEngine';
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
import type { IntegMethodId, TaylorFnId } from '../utils/urlState';

export interface TaylorRiemannLabProps {
  fpsTarget: FpsTarget;
  isPlaying: boolean;
  speed: number;
  stepSignal: number;
  resetSignal: number;
  fnId: TaylorFnId;
  onFnChange: (f: TaylorFnId) => void;
  center: number;
  onCenterChange: (x0: number) => void;
  degree: number;
  onDegreeChange: (n: number) => void;
  integMethod: IntegMethodId;
  onIntegMethodChange: (m: IntegMethodId) => void;
  panels: number;
  onPanelsChange: (n: number) => void;
  onTelemetry: (t: TelemetrySnapshot) => void;
}

const DEFAULT_VP: Viewport2D = { centerX: 0, centerY: 0.5, scale: 85 };

function evalTrueFn(fnId: TaylorFnId, x: number): number {
  if (fnId === 'exp') return Math.exp(clamp(x, -12, 12));
  if (fnId === 'sin') return Math.sin(x);
  if (fnId === 'cos') return Math.cos(x);
  if (fnId === 'ln1p') return x <= -1 ? NaN : Math.log(1 + x);
  // 1 / (1 - x)
  return Math.abs(1 - x) < 1e-4 ? NaN : 1 / (1 - x);
}

/**
 * Exact k-th derivative / k! coefficient at expansion center x0.
 */
function taylorCoeff(fnId: TaylorFnId, x0: number, k: number): number {
  if (fnId === 'exp') {
    let fact = 1;
    for (let i = 2; i <= k; i++) fact *= i;
    return Math.exp(clamp(x0, -10, 10)) / fact;
  }
  if (fnId === 'sin' || fnId === 'cos') {
    let fact = 1;
    for (let i = 2; i <= k; i++) fact *= i;
    const mod = k % 4;
    let deriv = 0;
    if (fnId === 'sin') {
      deriv = mod === 0 ? Math.sin(x0) : mod === 1 ? Math.cos(x0) : mod === 2 ? -Math.sin(x0) : -Math.cos(x0);
    } else {
      deriv = mod === 0 ? Math.cos(x0) : mod === 1 ? -Math.sin(x0) : mod === 2 ? -Math.cos(x0) : Math.sin(x0);
    }
    return deriv / fact;
  }
  if (fnId === 'ln1p') {
    if (x0 <= -1) return NaN;
    if (k === 0) return Math.log(1 + x0);
    const sign = k % 2 === 1 ? 1 : -1;
    return sign / (k * Math.pow(1 + x0, k));
  }
  // 1 / (1 - x) -> coeff_k = 1 / (1 - x0)^(k+1)
  if (Math.abs(1 - x0) < 1e-3) return NaN;
  return 1 / Math.pow(1 - x0, k + 1);
}

function convergenceRadius(fnId: TaylorFnId, x0: number): number {
  if (fnId === 'ln1p') return x0 <= -1 ? 0 : Math.abs(x0 + 1);
  if (fnId === 'inv1m') return Math.abs(1 - x0);
  return Infinity;
}

export const TaylorRiemannLab: React.FC<TaylorRiemannLabProps> = ({
  fpsTarget,
  isPlaying,
  speed,
  stepSignal,
  resetSignal,
  fnId,
  onFnChange,
  center,
  onCenterChange,
  degree,
  onDegreeChange,
  integMethod,
  onIntegMethodChange,
  panels,
  onPanelsChange,
  onTelemetry,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const size = useHiDPICanvas(canvasRef);
  const spaceDown = useSpacePanKey();
  const { viewportRef, version: vpVersion, resetView, zoomAt, panByPixels, bindTouchGestures } =
    useViewportPanZoom(DEFAULT_VP);

  const [showRiemann, setShowRiemann] = useState(true);
  const [boundA, setBoundA] = useState(-0.5);
  const [boundB, setBoundB] = useState(1.8);

  const lastResetRef = useRef(resetSignal);
  useEffect(() => {
    if (resetSignal !== lastResetRef.current) {
      lastResetRef.current = resetSignal;
      onCenterChange(0);
      setBoundA(-0.5);
      setBoundB(1.8);
      resetView();
    }
  }, [resetSignal, onCenterChange, resetView]);

  const coeffs = useMemo(() => {
    const arr: number[] = [];
    for (let k = 0; k <= degree; k++) {
      arr.push(taylorCoeff(fnId, center, k));
    }
    return arr;
  }, [fnId, center, degree]);

  const evalTaylor = useCallback(
    (x: number) => {
      const dx = x - center;
      let sum = 0;
      let pow = 1;
      for (let k = 0; k < coeffs.length; k++) {
        const c = coeffs[k]!;
        if (!Number.isFinite(c)) return NaN;
        sum += c * pow;
        pow *= dx;
      }
      return Number.isFinite(sum) ? sum : NaN;
    },
    [coeffs, center]
  );

  // Numerical Integration Metrics
  const integStats = useMemo(() => {
    const lo = Math.min(boundA, boundB);
    const hi = Math.max(boundA, boundB);
    const n = integMethod === 'simpson' && panels % 2 === 1 ? panels + 1 : panels;
    const h = (hi - lo) / n;
    let approx = 0;

    if (integMethod === 'left') {
      for (let i = 0; i < n; i++) {
        approx += evalTrueFn(fnId, lo + i * h) * h;
      }
    } else if (integMethod === 'midpoint') {
      for (let i = 0; i < n; i++) {
        approx += evalTrueFn(fnId, lo + (i + 0.5) * h) * h;
      }
    } else if (integMethod === 'trapezoid') {
      for (let i = 0; i < n; i++) {
        const y0 = evalTrueFn(fnId, lo + i * h);
        const y1 = evalTrueFn(fnId, lo + (i + 1) * h);
        approx += 0.5 * (y0 + y1) * h;
      }
    } else {
      approx = simpsonIntegral((x) => evalTrueFn(fnId, x), lo, hi, n);
    }

    const exact = simpsonIntegral((x) => evalTrueFn(fnId, x), lo, hi, 240);
    const err = Number.isFinite(approx) && Number.isFinite(exact) ? Math.abs(approx - exact) : NaN;
    return { approx, exact, err };
  }, [fnId, boundA, boundB, integMethod, panels]);

  useEffect(() => {
    const rad = convergenceRadius(fnId, center);
    reportLabMetrics(14, {
      fnId,
      degree,
      center,
      panels,
      integMethod,
      absError: Number.isFinite(integStats.err) ? integStats.err : 99,
      radius: rad,
    });
  }, [fnId, degree, center, panels, integMethod, integStats.err]);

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
    const originY = worldToScreen(0, 0, vp, width, height).sy;

    // 1. Radius of convergence shaded band
    const radius = convergenceRadius(fnId, center);
    if (Number.isFinite(radius) && radius > 0) {
      const sL = worldToScreen(center - radius, 0, vp, width, height).sx;
      const sR = worldToScreen(center + radius, 0, vp, width, height).sx;
      ctx.save();
      ctx.fillStyle = 'rgba(52, 211, 153, 0.07)';
      ctx.fillRect(sL, 0, sR - sL, height);
      ctx.strokeStyle = 'rgba(52, 211, 153, 0.35)';
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(sL, 0);
      ctx.lineTo(sL, height);
      ctx.moveTo(sR, 0);
      ctx.lineTo(sR, height);
      ctx.stroke();
      ctx.restore();
    }

    // 2. Riemann / Trapezoid / Simpson integration bars
    if (showRiemann) {
      const lo = Math.min(boundA, boundB);
      const hi = Math.max(boundA, boundB);
      const n = integMethod === 'simpson' && panels % 2 === 1 ? panels + 1 : panels;
      const h = (hi - lo) / n;

      ctx.save();
      for (let i = 0; i < n; i++) {
        const x0 = lo + i * h;
        const x1 = x0 + h;
        const sx0 = worldToScreen(x0, 0, vp, width, height).sx;
        const sx1 = worldToScreen(x1, 0, vp, width, height).sx;

        if (integMethod === 'left' || integMethod === 'midpoint') {
          const sampleX = integMethod === 'left' ? x0 : x0 + h * 0.5;
          const wy = evalTrueFn(fnId, sampleX);
          if (!Number.isFinite(wy)) continue;
          const sy = worldToScreen(sampleX, wy, vp, width, height).sy;
          ctx.fillStyle = 'rgba(251, 191, 36, 0.18)';
          ctx.strokeStyle = 'rgba(251, 191, 36, 0.6)';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.rect(sx0, Math.min(originY, sy), sx1 - sx0, Math.abs(originY - sy));
          ctx.fill();
          ctx.stroke();
        } else {
          const y0 = evalTrueFn(fnId, x0);
          const y1 = evalTrueFn(fnId, x1);
          if (!Number.isFinite(y0) || !Number.isFinite(y1)) continue;
          const sy0 = worldToScreen(x0, y0, vp, width, height).sy;
          const sy1 = worldToScreen(x1, y1, vp, width, height).sy;
          ctx.fillStyle =
            integMethod === 'simpson'
              ? 'rgba(167, 139, 250, 0.2)'
              : 'rgba(251, 191, 36, 0.18)';
          ctx.strokeStyle =
            integMethod === 'simpson'
              ? 'rgba(167, 139, 250, 0.65)'
              : 'rgba(251, 191, 36, 0.6)';
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.moveTo(sx0, originY);
          ctx.lineTo(sx0, sy0);
          if (integMethod === 'simpson') {
            const xm = (x0 + x1) * 0.5;
            const ym = evalTrueFn(fnId, xm);
            const sym = Number.isFinite(ym)
              ? worldToScreen(xm, ym, vp, width, height).sy
              : (sy0 + sy1) * 0.5;
            ctx.quadraticCurveTo((sx0 + sx1) * 0.5, 2 * sym - 0.5 * (sy0 + sy1), sx1, sy1);
          } else {
            ctx.lineTo(sx1, sy1);
          }
          ctx.lineTo(sx1, originY);
          ctx.closePath();
          ctx.fill();
          ctx.stroke();
        }
      }
      ctx.restore();
    }

    // 3. Plot Ground Truth (Emerald dashed) & Taylor Approximation (Cyan solid)
    const drawCurve = (fn: (x: number) => number, col: string, lw: number, dashed: boolean) => {
      ctx.save();
      ctx.strokeStyle = col;
      ctx.lineWidth = lw;
      if (dashed) ctx.setLineDash([6, 4]);
      ctx.beginPath();
      let pen = false;
      let prevSy = 0;
      for (let sx = 0; sx <= width; sx += 2) {
        const { wx } = screenToWorld(sx, 0, vp, width, height);
        const wy = fn(wx);
        if (!Number.isFinite(wy)) {
          pen = false;
          continue;
        }
        const sy = worldToScreen(wx, wy, vp, width, height).sy;
        if (pen && Math.abs(sy - prevSy) > height * 0.85) pen = false;
        if (sy < -height * 2 || sy > height * 3) {
          pen = false;
          continue;
        }
        if (!pen) {
          ctx.moveTo(sx, sy);
          pen = true;
        } else {
          ctx.lineTo(sx, sy);
        }
        prevSy = sy;
      }
      ctx.stroke();
      ctx.restore();
    };

    drawCurve((x) => evalTrueFn(fnId, x), theme.curveSecondary, 2.2, true);
    drawCurve(evalTaylor, theme.curvePrimary, 2.5, false);

    // 4. Draggable expansion center x0 & integration bounds a, b
    const yAxisPos = clamp(originY, 18, height - 18);
    const drawHandle = (wx: number, col: string, label: string, yOff: number) => {
      const sp = worldToScreen(wx, 0, vp, width, height);
      ctx.save();
      ctx.fillStyle = col;
      ctx.strokeStyle = '#090D16';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(sp.sx, yAxisPos, 6.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.font = 'bold 11px ui-monospace, monospace';
      ctx.fillStyle = col;
      ctx.textAlign = 'center';
      ctx.fillText(label, sp.sx, yAxisPos + yOff);
      ctx.restore();
    };

    if (showRiemann) {
      drawHandle(boundA, '#fbbf24', `a=${boundA.toFixed(2)}`, -12);
      drawHandle(boundB, '#fbbf24', `b=${boundB.toFixed(2)}`, -12);
    }
    drawHandle(center, '#22d3ee', `x₀=${center.toFixed(2)}`, 18);

    ctx.restore();
  }, [size, viewportRef, vpVersion, fnId, center, evalTaylor, showRiemann, boundA, boundB, integMethod, panels]);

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

  const dragRef = useRef<'none' | 'x0' | 'a' | 'b' | 'pan'>('none');
  const lastMouseRef = useRef({ x: 0, y: 0 });
  const rad = convergenceRadius(fnId, center);

  return (
    <div className="flex flex-col lg:flex-row w-full h-full overflow-hidden bg-[#090D16]">
      <aside className="w-full lg:w-[360px] shrink-0 bg-[#111827] border-b lg:border-b-0 lg:border-r border-[#1F2937] flex flex-col max-h-[46vh] lg:max-h-full overflow-y-auto">
        <IntuitionCard
          bullets={[
            'Drag the cyan x₀ handle along the x-axis to move the Taylor expansion center.',
            'Increase Taylor Degree N to watch the cyan polynomial hug the dashed emerald truth curve.',
            'For ln(1+x) or 1/(1-x), the shaded emerald band marks the exact Radius of Convergence.',
          ]}
        />

        <div className="p-3.5 border-b border-[#1F2937] space-y-3">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
            <Sigma className="w-3.5 h-3.5 text-cyan-400" />
            Target Function &amp; Taylor Series
          </div>

          <div className="grid grid-cols-3 gap-1.5">
            {([
              { id: 'exp', label: 'eˣ' },
              { id: 'sin', label: 'sin(x)' },
              { id: 'cos', label: 'cos(x)' },
              { id: 'ln1p', label: 'ln(1+x)' },
              { id: 'inv1m', label: '1/(1-x)' },
            ] as Array<{ id: TaylorFnId; label: string }>).map((f) => (
              <button
                key={f.id}
                type="button"
                onClick={() => onFnChange(f.id)}
                className={`py-1.5 rounded-lg text-xs font-mono font-medium border ${
                  fnId === f.id
                    ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                    : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                }`}
              >
                {f.label}
              </button>
            ))}
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-300">Taylor Degree (N)</span>
              <span className="font-mono text-cyan-300 tabular-nums">N = {degree}</span>
            </div>
            <input
              type="range"
              min={0}
              max={15}
              step={1}
              value={degree}
              onChange={(e) => onDegreeChange(Number(e.target.value))}
              className="w-full"
            />
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-300">Expansion Center (x₀)</span>
              <span className="font-mono text-cyan-300 tabular-nums">{center.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={fnId === 'ln1p' ? -0.85 : -2.5}
              max={fnId === 'inv1m' ? 0.85 : 2.5}
              step={0.05}
              value={center}
              onChange={(e) => onCenterChange(Number(e.target.value))}
              className="w-full"
            />
          </div>

          <div className="p-2 rounded-lg bg-[#0D1320] border border-[#1F2937] flex justify-between text-xs font-mono">
            <span className="text-slate-400">Convergence Radius R</span>
            <span className="text-emerald-300 font-semibold">
              {Number.isFinite(rad) ? rad.toFixed(2) : '∞'}
            </span>
          </div>
        </div>

        <div className="p-3.5 space-y-3">
          <label className="flex items-center justify-between text-xs font-semibold uppercase tracking-wider text-slate-400 cursor-pointer">
            <span>Numerical Integration Bars</span>
            <input
              type="checkbox"
              checked={showRiemann}
              onChange={(e) => setShowRiemann(e.target.checked)}
              className="rounded border-slate-600 bg-slate-800 text-amber-500"
            />
          </label>

          {showRiemann && (
            <>
              <div className="grid grid-cols-2 gap-1.5">
                {([
                  { id: 'left', label: 'Left Riemann' },
                  { id: 'midpoint', label: 'Midpoint' },
                  { id: 'trapezoid', label: 'Trapezoidal' },
                  { id: 'simpson', label: "Simpson's" },
                ] as Array<{ id: IntegMethodId; label: string }>).map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => onIntegMethodChange(m.id)}
                    className={`py-1 px-2 rounded-md text-[11px] font-medium border ${
                      integMethod === m.id
                        ? 'bg-amber-500/20 text-amber-200 border-amber-500/45'
                        : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-300">Subintervals (n)</span>
                  <span className="font-mono text-amber-300 tabular-nums">{panels}</span>
                </div>
                <input
                  type="range"
                  min={4}
                  max={100}
                  step={2}
                  value={panels}
                  onChange={(e) => onPanelsChange(Number(e.target.value))}
                  className="w-full"
                />
              </div>

              <div className="p-2.5 rounded-lg bg-[#0D1320] border border-[#1F2937] space-y-1 font-mono text-xs tabular-nums">
                <div className="flex justify-between">
                  <span className="text-slate-400">Approx ∫</span>
                  <span className="text-amber-300">{formatNum(integStats.approx, 5)}</span>
                </div>
                <div className="flex justify-between">
                  <span className="text-slate-400">Exact ∫</span>
                  <span className="text-emerald-300">{formatNum(integStats.exact, 5)}</span>
                </div>
                <div className="flex justify-between border-t border-[#1F2937] pt-1">
                  <span className="text-slate-400">Abs Error</span>
                  <span className="text-rose-300">{formatNum(integStats.err, 5)}</span>
                </div>
              </div>
            </>
          )}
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
            if (e.button === 1 || spaceDown) {
              dragRef.current = 'pan';
              return;
            }
            const vp = viewportRef.current;
            const yPos = clamp(worldToScreen(0, 0, vp, size.width, size.height).sy, 18, size.height - 18);
            const sx0 = worldToScreen(center, 0, vp, size.width, size.height).sx;
            if (Math.hypot(sx - sx0, sy - yPos) < 18) {
              dragRef.current = 'x0';
              return;
            }
            if (showRiemann) {
              const sxa = worldToScreen(boundA, 0, vp, size.width, size.height).sx;
              const sxb = worldToScreen(boundB, 0, vp, size.width, size.height).sx;
              if (Math.hypot(sx - sxa, sy - yPos) < 18) {
                dragRef.current = 'a';
                return;
              }
              if (Math.hypot(sx - sxb, sy - yPos) < 18) {
                dragRef.current = 'b';
                return;
              }
            }
            dragRef.current = 'pan';
          }}
          onMouseMove={(e) => {
            const r = e.currentTarget.getBoundingClientRect();
            const sx = e.clientX - r.left;
            const sy = e.clientY - r.top;
            const dx = sx - lastMouseRef.current.x;
            const dy = sy - lastMouseRef.current.y;
            lastMouseRef.current = { x: sx, y: sy };

            if (dragRef.current === 'x0') {
              const { wx } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
              onCenterChange(Number(clamp(wx, fnId === 'ln1p' ? -0.85 : -3, fnId === 'inv1m' ? 0.85 : 3).toFixed(2)));
            } else if (dragRef.current === 'a') {
              const { wx } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
              setBoundA(Number(clamp(wx, -6, 6).toFixed(2)));
            } else if (dragRef.current === 'b') {
              const { wx } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
              setBoundB(Number(clamp(wx, -6, 6).toFixed(2)));
            } else if (dragRef.current === 'pan') {
              panByPixels(dx, dy);
            }
          }}
          onMouseUp={() => {
            dragRef.current = 'none';
          }}
          onMouseLeave={() => {
            dragRef.current = 'none';
          }}
          {...bindTouchGestures(size, {
            onStart: (sx, sy, hitRadius) => {
              const vp = viewportRef.current;
              const yPos = clamp(worldToScreen(0, 0, vp, size.width, size.height).sy, 18, size.height - 18);
              const sx0 = worldToScreen(center, 0, vp, size.width, size.height).sx;
              if (Math.hypot(sx - sx0, sy - yPos) < hitRadius) {
                dragRef.current = 'x0';
                return true;
              }
              if (showRiemann) {
                const sxa = worldToScreen(boundA, 0, vp, size.width, size.height).sx;
                const sxb = worldToScreen(boundB, 0, vp, size.width, size.height).sx;
                if (Math.hypot(sx - sxa, sy - yPos) < hitRadius) {
                  dragRef.current = 'a';
                  return true;
                }
                if (Math.hypot(sx - sxb, sy - yPos) < hitRadius) {
                  dragRef.current = 'b';
                  return true;
                }
              }
              return false;
            },
            onMove: (sx, sy) => {
              const { wx } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
              if (dragRef.current === 'x0') {
                onCenterChange(Number(clamp(wx, fnId === 'ln1p' ? -0.85 : -3, fnId === 'inv1m' ? 0.85 : 3).toFixed(2)));
              } else if (dragRef.current === 'a') {
                setBoundA(Number(clamp(wx, -6, 6).toFixed(2)));
              } else if (dragRef.current === 'b') {
                setBoundB(Number(clamp(wx, -6, 6).toFixed(2)));
              }
            },
            onEnd: () => {
              dragRef.current = 'none';
            },
            onCancel: () => {
              dragRef.current = 'none';
            },
          })}
          className={`w-full h-full block ${
            spaceDown ? 'cursor-grab active:cursor-grabbing' : 'cursor-crosshair'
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
      </div>
    </div>
  );
};
