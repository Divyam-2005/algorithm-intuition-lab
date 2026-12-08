import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Cpu,
  RefreshCw,
  RotateCcw,
} from 'lucide-react';
import { reportLabMetrics } from '../challenges/challengeBus';
import { useSimulationLoop, type FpsTarget, type TelemetrySnapshot } from '../engine/simulationLoop';
import { getCanvasTheme } from '../utils/canvasTheme';
import {
  useHiDPICanvas,
  useSpacePanKey,
  useViewportPanZoom,
  worldToScreen,
  type Viewport2D,
} from '../utils/canvasViewport';
import { clamp, clampMagnitude, formatNum, SAFE_LIMIT } from '../utils/safeMath';
import type { BpActId } from '../utils/urlState';

export interface BackpropLabProps {
  fpsTarget: FpsTarget;
  isPlaying: boolean;
  speed: number;
  stepSignal: number;
  resetSignal: number;
  layers: number;
  onLayersChange: (l: number) => void;
  activation: BpActId;
  onActivationChange: (a: BpActId) => void;
  initScale: number;
  onInitScaleChange: (s: number) => void;
  onTelemetry: (t: TelemetrySnapshot) => void;
}

interface LayerWeights {
  inDim: number;
  outDim: number;
  w: Float64Array; // [outDim * inDim]
  b: Float64Array; // [outDim]
}

interface FlowSnapshot {
  layerSizes: number[];
  activations: number[][];
  edgeGrads: number[][];
  layerGradNorms: number[];
  loss: number;
  status: 'healthy' | 'vanishing' | 'exploding';
}

const DEFAULT_VP: Viewport2D = { centerX: 0, centerY: 0, scale: 85 };

function gaussRand(): number {
  const u1 = Math.max(1e-7, Math.random());
  const u2 = Math.random();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function actVal(z: number, act: BpActId): number {
  const c = clamp(z, -25, 25);
  if (act === 'relu') return c > 0 ? c : 0;
  if (act === 'leaky_relu') return c > 0 ? c : 0.1 * c;
  if (act === 'sigmoid') return 1 / (1 + Math.exp(-c));
  return Math.tanh(c);
}

function actGrad(z: number, a: number, act: BpActId): number {
  if (act === 'relu') return z > 0 ? 1 : 0;
  if (act === 'leaky_relu') return z > 0 ? 1 : 0.1;
  if (act === 'sigmoid') return a * (1 - a);
  return 1 - a * a;
}

function buildNetworkWeights(numLayers: number, initScale: number): LayerWeights[] {
  const sizes: number[] = [2];
  for (let i = 1; i < numLayers - 1; i++) sizes.push(4);
  sizes.push(1);

  const net: LayerWeights[] = [];
  for (let l = 0; l < sizes.length - 1; l++) {
    const inDim = sizes[l]!;
    const outDim = sizes[l + 1]!;
    const std = initScale * Math.sqrt(2 / (inDim + outDim));
    const w = new Float64Array(outDim * inDim);
    const b = new Float64Array(outDim);
    for (let i = 0; i < w.length; i++) w[i] = gaussRand() * std;
    net.push({ inDim, outDim, w, b });
  }
  return net;
}

function runForwardBackward(
  net: LayerWeights[],
  act: BpActId,
  x0: number,
  x1: number,
  yTarget: number
): FlowSnapshot {
  const layerSizes = [net[0]!.inDim, ...net.map((l) => l.outDim)];
  const activations: number[][] = [[x0, x1]];
  const preActs: number[][] = [[x0, x1]];

  let cur = [x0, x1];
  for (let l = 0; l < net.length; l++) {
    const lw = net[l]!;
    const zArr: number[] = [];
    const aArr: number[] = [];
    const isLast = l === net.length - 1;
    for (let o = 0; o < lw.outDim; o++) {
      let z = lw.b[o]!;
      for (let i = 0; i < lw.inDim; i++) {
        z += lw.w[o * lw.inDim + i]! * cur[i]!;
      }
      z = clampMagnitude(z, 60);
      zArr.push(z);
      aArr.push(isLast ? 1 / (1 + Math.exp(-clamp(z, -25, 25))) : actVal(z, act));
    }
    preActs.push(zArr);
    activations.push(aArr);
    cur = aArr;
  }

  const pred = cur[0]!;
  const loss = -(yTarget * Math.log(Math.max(1e-7, pred)) + (1 - yTarget) * Math.log(Math.max(1e-7, 1 - pred)));

  // Backward pass
  let delta = [pred - yTarget];
  const edgeGrads: number[][] = new Array(net.length);
  const layerGradNorms: number[] = new Array(net.length);

  for (let l = net.length - 1; l >= 0; l--) {
    const lw = net[l]!;
    const prevA = activations[l]!;
    const prevZ = preActs[l]!;
    const grads: number[] = new Array(lw.outDim * lw.inDim);
    let sqSum = 0;

    for (let o = 0; o < lw.outDim; o++) {
      for (let i = 0; i < lw.inDim; i++) {
        const g = clampMagnitude(delta[o]! * prevA[i]!, SAFE_LIMIT);
        grads[o * lw.inDim + i] = g;
        sqSum += g * g;
      }
    }
    edgeGrads[l] = grads;
    layerGradNorms[l] = Math.sqrt(sqSum);

    if (l > 0) {
      const nextDelta = new Array<number>(lw.inDim).fill(0);
      for (let i = 0; i < lw.inDim; i++) {
        let s = 0;
        for (let o = 0; o < lw.outDim; o++) {
          s += lw.w[o * lw.inDim + i]! * delta[o]!;
        }
        nextDelta[i] = clampMagnitude(s * actGrad(prevZ[i]!, prevA[i]!, act), SAFE_LIMIT);
      }
      delta = nextDelta;
    }
  }

  const firstGrad = layerGradNorms[0] ?? 0;
  const maxGrad = Math.max(...layerGradNorms);
  const status: FlowSnapshot['status'] =
    maxGrad > 12 ? 'exploding' : firstGrad < 0.008 ? 'vanishing' : 'healthy';

  return {
    layerSizes,
    activations,
    edgeGrads,
    layerGradNorms,
    loss,
    status,
  };
}

export const BackpropLab: React.FC<BackpropLabProps> = ({
  fpsTarget,
  isPlaying,
  speed,
  stepSignal,
  resetSignal,
  layers,
  onLayersChange,
  activation,
  onActivationChange,
  initScale,
  onInitScaleChange,
  onTelemetry,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const size = useHiDPICanvas(canvasRef);
  const spaceDown = useSpacePanKey();
  const { viewportRef, version: vpVersion, resetView, zoomAt, panByPixels, bindTouchGestures } =
    useViewportPanZoom(DEFAULT_VP);

  const [seedTick, setSeedTick] = useState(1);
  const netRef = useRef<LayerWeights[]>(buildNetworkWeights(layers, initScale));

  useEffect(() => {
    netRef.current = buildNetworkWeights(layers, initScale);
  }, [layers, initScale, seedTick]);

  const lastResetRef = useRef(resetSignal);
  useEffect(() => {
    if (resetSignal !== lastResetRef.current) {
      lastResetRef.current = resetSignal;
      setSeedTick((t) => t + 1);
      resetView();
    }
  }, [resetSignal, resetView]);

  const flowSnap = useMemo(
    () => runForwardBackward(netRef.current, activation, 0.85, -0.65, 1),
    [layers, activation, initScale, seedTick]
  );

  useEffect(() => {
    reportLabMetrics(11, {
      layers,
      activation,
      initScale,
      gradNorm1: flowSnap.layerGradNorms[0] ?? 0,
      maxGradNorm: Math.max(...flowSnap.layerGradNorms),
      status: flowSnap.status,
      loss: flowSnap.loss,
    });
  }, [layers, activation, initScale, flowSnap]);

  // Pulse phase [0..2): [0..1) = Forward cyan pulse, [1..2) = Backward rose/amber gradient pulse
  const pulseRef = useRef(0);
  const handleFixedStep = useCallback((dt: number) => {
    pulseRef.current = (pulseRef.current + dt * 0.75) % 2;
  }, []);

  const handleRender = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const { width, height, dpr } = size;
    const vp = viewportRef.current;
    const theme = getCanvasTheme();
    const net = netRef.current;
    const snap = flowSnap;
    const phase = pulseRef.current;
    const isForward = phase < 1;
    const prog = isForward ? phase : phase - 1; // 0..1

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = theme.bg;
    ctx.fillRect(0, 0, width, height);

    // Compute world coordinates for every neuron
    const L = snap.layerSizes.length;
    const xSpan = Math.max(4.5, (L - 1) * 1.9);
    const nodePos: Array<Array<{ wx: number; wy: number }>> = [];
    for (let l = 0; l < L; l++) {
      const count = snap.layerSizes[l]!;
      const wx = -xSpan * 0.5 + (l / Math.max(1, L - 1)) * xSpan;
      const col: Array<{ wx: number; wy: number }> = [];
      for (let i = 0; i < count; i++) {
        const wy = ((count - 1) * 0.5 - i) * 1.15;
        col.push({ wx, wy });
      }
      nodePos.push(col);
    }

    // Draw edges + animated pulses
    const numEdges = net.length;
    for (let l = 0; l < numEdges; l++) {
      const lw = net[l]!;
      const grads = snap.edgeGrads[l]!;
      const fromCol = nodePos[l]!;
      const toCol = nodePos[l + 1]!;

      for (let o = 0; o < lw.outDim; o++) {
        for (let i = 0; i < lw.inDim; i++) {
          const wVal = lw.w[o * lw.inDim + i]!;
          const gVal = Math.abs(grads[o * lw.inDim + i]!);
          const pA = worldToScreen(fromCol[i]!.wx, fromCol[i]!.wy, vp, width, height);
          const pB = worldToScreen(toCol[o]!.wx, toCol[o]!.wy, vp, width, height);

          ctx.save();
          if (isForward) {
            const alpha = clamp(0.16 + Math.abs(wVal) * 0.28, 0.12, 0.72);
            ctx.strokeStyle =
              wVal >= 0
                ? `rgba(34, 211, 238, ${alpha.toFixed(2)})`
                : `rgba(148, 163, 184, ${alpha.toFixed(2)})`;
            ctx.lineWidth = clamp(1 + Math.abs(wVal) * 0.8, 1, 3.2);
          } else {
            const alpha = clamp(0.14 + Math.log1p(gVal * 8) * 0.35, 0.12, 0.9);
            ctx.strokeStyle = `rgba(251, 113, 133, ${alpha.toFixed(2)})`;
            ctx.lineWidth = clamp(1 + Math.log1p(gVal * 6) * 1.1, 1, 4.0);
          }
          ctx.beginPath();
          ctx.moveTo(pA.sx, pA.sy);
          ctx.lineTo(pB.sx, pB.sy);
          ctx.stroke();

          // Pulse particle along active layer wave
          const layerStart = isForward ? l / numEdges : (numEdges - 1 - l) / numEdges;
          const layerEnd = layerStart + 1 / numEdges;
          if (prog >= layerStart && prog <= layerEnd) {
            const localT = (prog - layerStart) * numEdges;
            const t = isForward ? localT : 1 - localT;
            const px = pA.sx + (pB.sx - pA.sx) * t;
            const py = pA.sy + (pB.sy - pA.sy) * t;
            ctx.fillStyle = isForward ? '#67e8f9' : '#fda4af';
            ctx.shadowColor = isForward ? '#22d3ee' : '#fb7185';
            ctx.shadowBlur = 8;
            ctx.beginPath();
            ctx.arc(px, py, isForward ? 3.0 : clamp(2.5 + Math.log1p(gVal * 5), 2.2, 5.2), 0, Math.PI * 2);
            ctx.fill();
          }
          ctx.restore();
        }
      }
    }

    // Draw neurons
    for (let l = 0; l < L; l++) {
      const col = nodePos[l]!;
      const acts = snap.activations[l]!;
      for (let i = 0; i < col.length; i++) {
        const sp = worldToScreen(col[i]!.wx, col[i]!.wy, vp, width, height);
        const aVal = acts[i]!;
        const rPx = clamp(vp.scale * 0.24, 13, 24);
        ctx.save();
        ctx.fillStyle = theme.surface;
        ctx.strokeStyle = l === 0 ? theme.curveSecondary : l === L - 1 ? theme.curveTertiary : theme.curvePrimary;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.arc(sp.sx, sp.sy, rPx, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        ctx.font = 'bold 10px ui-monospace, monospace';
        ctx.fillStyle = theme.textPrimary;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(aVal.toFixed(2), sp.sx, sp.sy);
        ctx.restore();
      }

      // Layer label below
      const bot = worldToScreen(col[col.length - 1]!.wx, col[col.length - 1]!.wy - 0.72, vp, width, height);
      ctx.font = '11px ui-monospace, monospace';
      ctx.fillStyle = theme.textMuted;
      ctx.textAlign = 'center';
      const lbl = l === 0 ? 'Input' : l === L - 1 ? 'Output' : `Hidden ${l}`;
      ctx.fillText(lbl, bot.sx, bot.sy);
    }

    // Phase banner
    ctx.save();
    ctx.fillStyle = theme.panelOverlay;
    ctx.strokeStyle = isForward ? 'rgba(34, 211, 238, 0.45)' : 'rgba(251, 113, 133, 0.45)';
    ctx.beginPath();
    ctx.roundRect(14, 14, 265, 30, 8);
    ctx.fill();
    ctx.stroke();
    ctx.font = 'bold 11px ui-monospace, monospace';
    ctx.fillStyle = isForward ? '#67e8f9' : '#fda4af';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(
      isForward ? '→ Forward Pass (Activations)' : '← Backward Pass (∂L/∂W Gradients)',
      24,
      29
    );
    ctx.restore();

    ctx.restore();
  }, [size, viewportRef, vpVersion, flowSnap]);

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

  const lastStepRef = useRef(stepSignal);
  useEffect(() => {
    if (stepSignal !== lastStepRef.current) {
      lastStepRef.current = stepSignal;
      pulseRef.current = (pulseRef.current + 0.15) % 2;
      stepOnce();
    }
  }, [stepSignal, stepOnce]);

  const dragRef = useRef<'none' | 'pan'>('none');
  const lastMouseRef = useRef({ x: 0, y: 0 });
  const maxNorm = Math.max(1e-4, ...flowSnap.layerGradNorms);

  return (
    <div className="flex flex-col lg:flex-row w-full h-full overflow-hidden bg-[#090D16]">
      <aside className="w-full lg:w-[360px] shrink-0 bg-[#111827] border-b lg:border-b-0 lg:border-r border-[#1F2937] flex flex-col max-h-[46vh] lg:max-h-full overflow-y-auto">
        <div className="p-3.5 border-b border-[#1F2937] space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
              <Cpu className="w-3.5 h-3.5 text-cyan-400" />
              Network Depth &amp; Activation
            </span>
            <button
              type="button"
              onClick={() => setSeedTick((t) => t + 1)}
              className="inline-flex items-center gap-1 text-[11px] text-cyan-400 hover:text-cyan-300"
            >
              <RefreshCw className="w-3 h-3" /> Re-init
            </button>
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-300">Total Layers</span>
              <span className="font-mono text-cyan-300 tabular-nums">{layers} Layers</span>
            </div>
            <input
              type="range"
              min={2}
              max={6}
              step={1}
              value={layers}
              onChange={(e) => onLayersChange(Number(e.target.value))}
              className="w-full"
            />
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            {([
              { id: 'relu', label: 'ReLU' },
              { id: 'leaky_relu', label: 'LeakyReLU' },
              { id: 'tanh', label: 'Tanh' },
              { id: 'sigmoid', label: 'Sigmoid' },
            ] as Array<{ id: BpActId; label: string }>).map((a) => (
              <button
                key={a.id}
                type="button"
                onClick={() => onActivationChange(a.id)}
                className={`py-1.5 rounded-lg text-xs font-medium border ${
                  activation === a.id
                    ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                    : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                }`}
              >
                {a.label}
              </button>
            ))}
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-300">Weight Init Scale (σ)</span>
              <span className="font-mono text-cyan-300 tabular-nums">{initScale.toFixed(2)}×</span>
            </div>
            <input
              type="range"
              min={0.2}
              max={3.0}
              step={0.05}
              value={initScale}
              onChange={(e) => onInitScaleChange(Number(e.target.value))}
              className="w-full"
            />
            <div className="flex gap-1.5 mt-2">
              <button
                type="button"
                onClick={() => {
                  onActivationChange('sigmoid');
                  onInitScaleChange(0.35);
                }}
                className="flex-1 py-1 rounded bg-[#0D1320] hover:bg-[#182236] border border-[#1F2937] text-[10px] text-amber-300"
              >
                Demo Vanishing
              </button>
              <button
                type="button"
                onClick={() => {
                  onActivationChange('relu');
                  onInitScaleChange(2.8);
                }}
                className="flex-1 py-1 rounded bg-[#0D1320] hover:bg-[#182236] border border-[#1F2937] text-[10px] text-rose-300"
              >
                Demo Exploding
              </button>
            </div>
          </div>
        </div>

        {/* Gradient Magnitude Bar Chart */}
        <div className="p-3.5 space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Gradient Norm ‖∂L/∂Wˡ‖₂
            </span>
            <span className="font-mono text-[11px] text-slate-400 tabular-nums">
              Loss {formatNum(flowSnap.loss, 3)}
            </span>
          </div>

          {flowSnap.status === 'vanishing' && (
            <div className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg bg-amber-500/15 border border-amber-500/40 text-amber-200 text-xs">
              <AlertTriangle className="w-4 h-4 shrink-0 text-amber-400" />
              <span>Vanishing Gradient in early layers</span>
            </div>
          )}
          {flowSnap.status === 'exploding' && (
            <div className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg bg-rose-500/15 border border-rose-500/40 text-rose-200 text-xs">
              <AlertTriangle className="w-4 h-4 shrink-0 text-rose-400" />
              <span>Exploding Gradient magnitude!</span>
            </div>
          )}

          <div className="space-y-2 p-3 rounded-xl bg-[#0D1320] border border-[#1F2937]">
            {flowSnap.layerGradNorms.map((gn, idx) => {
              const barPct = clamp(
                (Math.log1p(gn * 20) / Math.log1p(maxNorm * 20)) * 100,
                3,
                100
              );
              return (
                <div key={idx}>
                  <div className="flex justify-between text-[11px] font-mono mb-0.5 tabular-nums">
                    <span className="text-slate-300">
                      Layer {idx + 1} → {idx + 2}
                    </span>
                    <span className="text-rose-300">{formatNum(gn, 4)}</span>
                  </div>
                  <div className="w-full h-2.5 rounded-full bg-[#090D16] overflow-hidden">
                    <div
                      className="h-full bg-gradient-to-r from-rose-500 to-amber-400 transition-all duration-150"
                      style={{ width: `${barPct.toFixed(1)}%` }}
                    />
                  </div>
                </div>
              );
            })}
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
            lastMouseRef.current = { x: e.clientX, y: e.clientY };
            dragRef.current = 'pan';
          }}
          onMouseMove={(e) => {
            if (dragRef.current === 'pan') {
              panByPixels(e.clientX - lastMouseRef.current.x, e.clientY - lastMouseRef.current.y);
              lastMouseRef.current = { x: e.clientX, y: e.clientY };
            }
          }}
          onMouseUp={() => {
            dragRef.current = 'none';
          }}
          onMouseLeave={() => {
            dragRef.current = 'none';
          }}
          {...bindTouchGestures(size)}
          className={`w-full h-full block ${
            spaceDown ? 'cursor-grab active:cursor-grabbing' : 'cursor-grab'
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
