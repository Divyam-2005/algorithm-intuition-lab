import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Compass, RotateCcw } from 'lucide-react';
import { reportLabMetrics } from '../challenges/challengeBus';
import { IntuitionCard } from '../components/IntuitionCard';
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
import type { ComplexMapId } from '../utils/urlState';

export interface ComplexConformalLabProps {
  fpsTarget: FpsTarget;
  isPlaying: boolean;
  speed: number;
  stepSignal: number;
  resetSignal: number;
  mapId: ComplexMapId;
  onMapChange: (m: ComplexMapId) => void;
  zx: number;
  zy: number;
  onZChange: (x: number, y: number) => void;
  onTelemetry: (t: TelemetrySnapshot) => void;
}

const DEFAULT_VP: Viewport2D = { centerX: 0, centerY: 0, scale: 68 };

function evalComplexMap(
  x: number,
  y: number,
  mapId: ComplexMapId,
  joukK = 0.85
): { u: number; v: number } {
  if (mapId === 'z2') {
    return { u: x * x - y * y, v: 2 * x * y };
  }
  if (mapId === 'z3') {
    return {
      u: x * x * x - 3 * x * y * y,
      v: 3 * x * x * y - y * y * y,
    };
  }
  if (mapId === 'sqrt') {
    const r = Math.hypot(x, y);
    const th = Math.atan2(y, x);
    const sr = Math.sqrt(r);
    return { u: sr * Math.cos(th * 0.5), v: sr * Math.sin(th * 0.5) };
  }
  if (mapId === 'exp') {
    const ex = Math.exp(clamp(x, -6, 6));
    return { u: ex * Math.cos(y), v: ex * Math.sin(y) };
  }
  const r2 = x * x + y * y;
  if (r2 < 1e-4) return { u: NaN, v: NaN };
  if (mapId === 'inv') {
    return { u: x / r2, v: -y / r2 };
  }
  // Joukowsky: w = z + k^2 / z
  const k2 = joukK * joukK;
  return { u: x + (k2 * x) / r2, v: y - (k2 * y) / r2 };
}

export const ComplexConformalLab: React.FC<ComplexConformalLabProps> = ({
  fpsTarget,
  isPlaying,
  speed,
  stepSignal,
  resetSignal,
  mapId,
  onMapChange,
  zx,
  zy,
  onZChange,
  onTelemetry,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const size = useHiDPICanvas(canvasRef);
  const spaceDown = useSpacePanKey();
  const { viewportRef, version: vpVersion, resetView, zoomAt, panByPixels, bindTouchGestures } =
    useViewportPanZoom(DEFAULT_VP);

  const [showGridWarp, setShowGridWarp] = useState(true);

  const lastResetRef = useRef(resetSignal);
  useEffect(() => {
    if (resetSignal !== lastResetRef.current) {
      lastResetRef.current = resetSignal;
      onZChange(1.1, 0.7);
      resetView();
    }
  }, [resetSignal, onZChange, resetView]);

  const zPolar = useMemo(() => {
    const r = Math.hypot(zx, zy);
    const theta = Math.atan2(zy, zx);
    const w = evalComplexMap(zx, zy, mapId);
    const wr = Number.isFinite(w.u) && Number.isFinite(w.v) ? Math.hypot(w.u, w.v) : NaN;
    const wTheta = Number.isFinite(w.u) && Number.isFinite(w.v) ? Math.atan2(w.v, w.u) : NaN;
    return { r, theta, u: w.u, v: w.v, wr, wTheta };
  }, [zx, zy, mapId]);

  useEffect(() => {
    reportLabMetrics(13, {
      mapId,
      zMod: zPolar.r,
      zArgDeg: (zPolar.theta * 180) / Math.PI,
      wMod: Number.isFinite(zPolar.wr) ? zPolar.wr : 0,
      wArgDeg: Number.isFinite(zPolar.wTheta) ? (zPolar.wTheta * 180) / Math.PI : 0,
    });
  }, [mapId, zPolar]);

  const handleRender = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const { width, height, dpr } = size;
    const halfW = Math.floor(width * 0.5);
    const vp = viewportRef.current;
    const theme = getCanvasTheme();

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = theme.bg;
    ctx.fillRect(0, 0, width, height);

    const drawArrow = (
      x1: number,
      y1: number,
      x2: number,
      y2: number,
      color: string,
      lw = 2.6
    ) => {
      const len = Math.hypot(x2 - x1, y2 - y1);
      if (len < 2) return;
      const ang = Math.atan2(y2 - y1, x2 - x1);
      ctx.save();
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = lw;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(x2, y2);
      ctx.lineTo(x2 - 9 * Math.cos(ang - 0.36), y2 - 9 * Math.sin(ang - 0.36));
      ctx.lineTo(x2 - 9 * Math.cos(ang + 0.36), y2 - 9 * Math.sin(ang + 0.36));
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    };

    // =========================================================
    // LEFT HALF: z-plane
    // =========================================================
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, halfW, height);
    ctx.clip();

    drawScientificGrid(ctx, halfW, height, vp);

    if (showGridWarp) {
      if (mapId === 'joukowsky') {
        // Off-center circle passing through (0.85, 0) -> Airfoil
        const cx = -0.15;
        const cy = 0.18;
        const rad = Math.hypot(0.85 - cx, 0 - cy);
        ctx.strokeStyle = 'rgba(34, 211, 238, 0.7)';
        ctx.lineWidth = 2;
        ctx.beginPath();
        for (let i = 0; i <= 120; i++) {
          const th = (i / 120) * Math.PI * 2;
          const sp = worldToScreen(cx + rad * Math.cos(th), cy + rad * Math.sin(th), vp, halfW, height);
          if (i === 0) ctx.moveTo(sp.sx, sp.sy);
          else ctx.lineTo(sp.sx, sp.sy);
        }
        ctx.stroke();
      } else {
        // Conformal Cartesian Grid lines in [-2, 2]
        const vals = [-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2];
        for (const xv of vals) {
          ctx.strokeStyle = 'rgba(34, 211, 238, 0.28)';
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          const p1 = worldToScreen(xv, -2, vp, halfW, height);
          const p2 = worldToScreen(xv, 2, vp, halfW, height);
          ctx.moveTo(p1.sx, p1.sy);
          ctx.lineTo(p2.sx, p2.sy);
          ctx.stroke();
        }
        for (const yv of vals) {
          ctx.strokeStyle = 'rgba(52, 211, 153, 0.28)';
          ctx.lineWidth = 1.2;
          ctx.beginPath();
          const p1 = worldToScreen(-2, yv, vp, halfW, height);
          const p2 = worldToScreen(2, yv, vp, halfW, height);
          ctx.moveTo(p1.sx, p1.sy);
          ctx.lineTo(p2.sx, p2.sy);
          ctx.stroke();
        }
      }
    }

    // Unit circle guide
    const oZ = worldToScreen(0, 0, vp, halfW, height);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.28)';
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.arc(oZ.sx, oZ.sy, vp.scale, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    // Draggable vector z
    const zSp = worldToScreen(zx, zy, vp, halfW, height);
    drawArrow(oZ.sx, oZ.sy, zSp.sx, zSp.sy, theme.curvePrimary, 2.8);
    ctx.fillStyle = theme.bg;
    ctx.strokeStyle = theme.curvePrimary;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.arc(zSp.sx, zSp.sy, 6.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.save();
    ctx.font = 'bold 11px ui-monospace, monospace';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    ctx.fillStyle = theme.curvePrimary;
    const zLabel = `z = ${zx.toFixed(2)} ${zy >= 0 ? '+' : '-'} ${Math.abs(zy).toFixed(2)}i`;
    ctx.fillText(
      zLabel,
      clamp(zSp.sx + 10, 12, Math.max(12, halfW - 140)),
      clamp(zSp.sy - 8, 48, height - 14)
    );
    ctx.restore();

    drawHudPill(ctx, {
      x: 12,
      y: 12,
      text: 'z-plane (Input)',
      font: 'bold 11px ui-monospace, monospace',
      color: theme.curvePrimary,
      canvasWidth: halfW,
    });
    ctx.restore();

    // =========================================================
    // RIGHT HALF: w = f(z) plane
    // =========================================================
    ctx.save();
    ctx.translate(halfW, 0);
    const rightW = width - halfW;
    ctx.beginPath();
    ctx.rect(0, 0, rightW, height);
    ctx.clip();

    drawScientificGrid(ctx, rightW, height, vp);

    if (showGridWarp) {
      const drawWarpedCurve = (
        pts: Array<{ x: number; y: number }>,
        color: string,
        lw = 1.3
      ) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = lw;
        ctx.beginPath();
        let pen = false;
        let prevSx = 0;
        let prevSy = 0;
        for (const p of pts) {
          const w = evalComplexMap(p.x, p.y, mapId);
          if (!Number.isFinite(w.u) || !Number.isFinite(w.v)) {
            pen = false;
            continue;
          }
          const sp = worldToScreen(w.u, w.v, vp, rightW, height);
          if (pen && Math.hypot(sp.sx - prevSx, sp.sy - prevSy) > rightW * 0.5) {
            pen = false;
          }
          if (!pen) {
            ctx.moveTo(sp.sx, sp.sy);
            pen = true;
          } else {
            ctx.lineTo(sp.sx, sp.sy);
          }
          prevSx = sp.sx;
          prevSy = sp.sy;
        }
        ctx.stroke();
      };

      if (mapId === 'joukowsky') {
        const cx = -0.15;
        const cy = 0.18;
        const rad = Math.hypot(0.85 - cx, 0 - cy);
        const circlePts: Array<{ x: number; y: number }> = [];
        for (let i = 0; i <= 180; i++) {
          const th = (i / 180) * Math.PI * 2;
          circlePts.push({ x: cx + rad * Math.cos(th), y: cy + rad * Math.sin(th) });
        }
        drawWarpedCurve(circlePts, '#22d3ee', 2.4);
      } else {
        const vals = [-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2];
        const steps = 70;
        for (const xv of vals) {
          const line: Array<{ x: number; y: number }> = [];
          for (let i = 0; i <= steps; i++) line.push({ x: xv, y: -2 + (i / steps) * 4 });
          drawWarpedCurve(line, 'rgba(34, 211, 238, 0.45)', 1.3);
        }
        for (const yv of vals) {
          const line: Array<{ x: number; y: number }> = [];
          for (let i = 0; i <= steps; i++) line.push({ x: -2 + (i / steps) * 4, y: yv });
          drawWarpedCurve(line, 'rgba(52, 211, 153, 0.45)', 1.3);
        }
      }
    }

    // Transformed vector w = f(z)
    const oW = worldToScreen(0, 0, vp, rightW, height);
    if (Number.isFinite(zPolar.u) && Number.isFinite(zPolar.v)) {
      const wSp = worldToScreen(zPolar.u, zPolar.v, vp, rightW, height);
      drawArrow(oW.sx, oW.sy, wSp.sx, wSp.sy, theme.curveTertiary, 2.8);
      ctx.save();
      ctx.font = 'bold 11px ui-monospace, monospace';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'alphabetic';
      ctx.fillStyle = theme.curveTertiary;
      ctx.fillText(
        `w = ${formatNum(zPolar.u, 2)} ${zPolar.v >= 0 ? '+' : '-'} ${formatNum(Math.abs(zPolar.v), 2)}i`,
        clamp(wSp.sx + 10, 12, Math.max(12, rightW - 150)),
        clamp(wSp.sy - 8, 48, height - 16)
      );
      ctx.restore();
    }

    drawHudPill(ctx, {
      x: 12,
      y: 12,
      text: 'w = f(z) (Output)',
      font: 'bold 11px ui-monospace, monospace',
      color: theme.curveTertiary,
      canvasWidth: rightW,
    });
    ctx.restore();

    // Divider line
    ctx.strokeStyle = theme.panelBorder;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(halfW, 0);
    ctx.lineTo(halfW, height);
    ctx.stroke();

    ctx.restore();
  }, [size, viewportRef, vpVersion, mapId, zx, zy, showGridWarp, zPolar]);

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

  const dragRef = useRef<'none' | 'zvec' | 'pan'>('none');
  const lastMouseRef = useRef({ x: 0, y: 0 });

  return (
    <div className="flex flex-col lg:flex-row w-full h-full overflow-hidden bg-[#090D16]">
      <aside className="w-full lg:w-[360px] shrink-0 bg-[#111827] border-b lg:border-b-0 lg:border-r border-[#1F2937] flex flex-col max-h-[46vh] lg:max-h-full overflow-y-auto">
        <IntuitionCard
          bullets={[
            'Drag the cyan vector z = r·e^(iθ) in the left z-plane to see how w = f(z) transforms on the right.',
            'Conformal maps preserve angles between intersecting cyan and emerald grid curves.',
            'Try Joukowsky Airfoil to see how a simple off-center circle maps into an aerodynamic wing cross-section.',
          ]}
        />

        <div className="p-3.5 border-b border-[#1F2937] space-y-2.5">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
            <Compass className="w-3.5 h-3.5 text-cyan-400" />
            Conformal Transformation w = f(z)
          </div>
          <div className="grid grid-cols-2 gap-1.5">
            {([
              { id: 'z2', label: 'w = z²' },
              { id: 'z3', label: 'w = z³' },
              { id: 'sqrt', label: 'w = √z' },
              { id: 'exp', label: 'w = e^z' },
              { id: 'inv', label: 'w = 1/z' },
              { id: 'joukowsky', label: 'Joukowsky Airfoil' },
            ] as Array<{ id: ComplexMapId; label: string }>).map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => onMapChange(m.id)}
                className={`py-1.5 px-2 rounded-lg text-xs font-medium border ${
                  mapId === m.id
                    ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                    : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>

          <label className="inline-flex items-center gap-2 text-xs text-slate-300 cursor-pointer pt-1">
            <input
              type="checkbox"
              checked={showGridWarp}
              onChange={(e) => setShowGridWarp(e.target.checked)}
              className="rounded border-slate-600 bg-slate-800 text-cyan-500"
            />
            Show Conformal Grid Warp
          </label>
        </div>

        <div className="p-3.5 space-y-2.5">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Euler Form &amp; Polar Coordinates
          </div>
          <div className="p-3 rounded-xl bg-[#0D1320] border border-[#1F2937] space-y-1.5 font-mono text-xs tabular-nums">
            <div className="text-cyan-300">
              z = {zPolar.r.toFixed(2)} · e^({zPolar.theta.toFixed(2)}i)
            </div>
            <div className="text-slate-400 text-[11px]">
              Re(z)={zx.toFixed(2)}, Im(z)={zy.toFixed(2)}
            </div>
            <div className="border-t border-[#1F2937] pt-1.5 text-amber-300">
              w = {formatNum(zPolar.wr, 2)} · e^({formatNum(zPolar.wTheta, 2)}i)
            </div>
            <div className="text-slate-400 text-[11px]">
              Re(w)={formatNum(zPolar.u, 2)}, Im(w)={formatNum(zPolar.v, 2)}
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
            const halfW = Math.floor(size.width * 0.5);
            const sx = e.clientX - r.left;
            const localX = sx > halfW ? sx - halfW : sx;
            zoomAt(
              localX,
              e.clientY - r.top,
              halfW,
              size.height,
              e.deltaY < 0 ? 1.12 : 1 / 1.12
            );
          }}
          onMouseDown={(e) => {
            const r = e.currentTarget.getBoundingClientRect();
            const sx = e.clientX - r.left;
            const sy = e.clientY - r.top;
            lastMouseRef.current = { x: sx, y: sy };
            const halfW = Math.floor(size.width * 0.5);

            if (e.button === 1 || spaceDown) {
              dragRef.current = 'pan';
              return;
            }
            if (sx <= halfW) {
              const zSp = worldToScreen(zx, zy, viewportRef.current, halfW, size.height);
              if (Math.hypot(sx - zSp.sx, sy - zSp.sy) < 20) {
                dragRef.current = 'zvec';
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

            if (dragRef.current === 'zvec') {
              const halfW = Math.floor(size.width * 0.5);
              const { wx, wy } = screenToWorld(sx, sy, viewportRef.current, halfW, size.height);
              onZChange(Number(clamp(wx, -3, 3).toFixed(2)), Number(clamp(wy, -3, 3).toFixed(2)));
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
          {...bindTouchGestures(
            { width: Math.max(1, Math.floor(size.width * 0.5)), height: size.height },
            {
              onStart: (sx, sy, hitRadius) => {
                const halfW = Math.floor(size.width * 0.5);
                if (sx <= halfW) {
                  const zSp = worldToScreen(zx, zy, viewportRef.current, halfW, size.height);
                  if (Math.hypot(sx - zSp.sx, sy - zSp.sy) < hitRadius) {
                    dragRef.current = 'zvec';
                    return true;
                  }
                }
                return false;
              },
              onMove: (sx, sy) => {
                if (dragRef.current === 'zvec') {
                  const halfW = Math.floor(size.width * 0.5);
                  const { wx, wy } = screenToWorld(sx, sy, viewportRef.current, halfW, size.height);
                  onZChange(Number(clamp(wx, -3, 3).toFixed(2)), Number(clamp(wy, -3, 3).toFixed(2)));
                }
              },
              onEnd: () => {
                dragRef.current = 'none';
              },
              onCancel: () => {
                dragRef.current = 'none';
              },
            }
          )}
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
