import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Brush, Eraser, Eye, Move, RotateCcw, Trash2 } from 'lucide-react';
import { reportLabMetrics } from '../challenges/challengeBus';
import { IntuitionCard } from '../components/IntuitionCard';
import { useSimulationLoop, type FpsTarget, type TelemetrySnapshot } from '../engine/simulationLoop';
import { getCanvasTheme } from '../utils/canvasTheme';
import {
  screenToWorld,
  useHiDPICanvas,
  useSpacePanKey,
  useViewportPanZoom,
  worldToScreen,
  type Viewport2D,
} from '../utils/canvasViewport';
import { clamp, formatNum } from '../utils/safeMath';
import type { CnnKernelId, CnnPoolId, CnnPresetId } from '../utils/urlState';

export interface CnnFilterLabProps {
  fpsTarget: FpsTarget;
  isPlaying: boolean;
  speed: number;
  stepSignal: number;
  resetSignal: number;
  kernelId: CnnKernelId;
  onKernelIdChange: (k: CnnKernelId) => void;
  presetId: CnnPresetId;
  onPresetIdChange: (p: CnnPresetId) => void;
  stride: number;
  onStrideChange: (s: number) => void;
  padding: number;
  onPaddingChange: (p: number) => void;
  useRelu: boolean;
  onUseReluChange: (r: boolean) => void;
  poolMode: CnnPoolId;
  onPoolModeChange: (p: CnnPoolId) => void;
  onTelemetry: (t: TelemetrySnapshot) => void;
}

const IMG_SIZE = 16;
const DEFAULT_VP: Viewport2D = { centerX: 0, centerY: 0, scale: 22 };

const KERNEL_PRESETS: Record<Exclude<CnnKernelId, 'custom'>, number[]> = {
  sobel_x: [-1, 0, 1, -2, 0, 2, -1, 0, 1],
  sobel_y: [-1, -2, -1, 0, 0, 0, 1, 2, 1],
  laplacian: [0, 1, 0, 1, -4, 1, 0, 1, 0],
  sharpen: [0, -1, 0, -1, 5, -1, 0, -1, 0],
  blur: [0.0625, 0.125, 0.0625, 0.125, 0.25, 0.125, 0.0625, 0.125, 0.0625],
};

function createImagePreset(preset: CnnPresetId): Float32Array {
  const img = new Float32Array(IMG_SIZE * IMG_SIZE);
  const set = (r: number, c: number, v = 1) => {
    if (r >= 0 && r < IMG_SIZE && c >= 0 && c < IMG_SIZE) img[r * IMG_SIZE + c] = v;
  };
  if (preset === 'digit7') {
    for (let c = 3; c <= 12; c++) {
      set(3, c);
      set(4, c);
    }
    for (let r = 5; r <= 13; r++) {
      const c = Math.round(12 - (r - 4) * 0.65);
      set(r, c);
      set(r, c - 1);
    }
  } else if (preset === 'cross') {
    for (let i = 2; i < 14; i++) {
      set(i, i);
      set(i, 15 - i);
      set(i, clamp(i + 1, 0, 15), 0.6);
    }
  } else if (preset === 'diag') {
    for (let r = 0; r < 16; r++) {
      for (let c = 0; c < 16; c++) {
        if (r + c >= 14 && r + c <= 17) img[r * 16 + c] = 1;
      }
    }
  } else if (preset === 'circle') {
    for (let r = 0; r < 16; r++) {
      for (let c = 0; c < 16; c++) {
        const d = Math.hypot(r - 7.5, c - 7.5);
        if (d >= 4.2 && d <= 6.2) img[r * 16 + c] = 1;
      }
    }
  } else {
    for (let r = 0; r < 16; r++) {
      for (let c = 0; c < 16; c++) {
        img[r * 16 + c] = ((Math.floor(r / 3) + Math.floor(c / 3)) % 2 === 0 ? 1 : 0);
      }
    }
  }
  return img;
}

export const CnnFilterLab: React.FC<CnnFilterLabProps> = ({
  fpsTarget,
  isPlaying,
  speed,
  stepSignal,
  resetSignal,
  kernelId,
  onKernelIdChange,
  presetId,
  onPresetIdChange,
  stride,
  onStrideChange,
  padding,
  onPaddingChange,
  useRelu,
  onUseReluChange,
  poolMode,
  onPoolModeChange,
  onTelemetry,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const size = useHiDPICanvas(canvasRef);
  const spaceDown = useSpacePanKey();
  const { viewportRef, version: vpVersion, resetView, zoomAt, panByPixels, bindTouchGestures } =
    useViewportPanZoom(DEFAULT_VP, 6, 80);

  const [brushMode, setBrushMode] = useState<'paint' | 'erase' | 'pan'>('paint');
  const [customWeights, setCustomWeights] = useState<number[]>(KERNEL_PRESETS.sobel_x);
  const pixelsRef = useRef<Float32Array>(createImagePreset(presetId));
  const [imgVer, setImgVer] = useState(1);
  const scanIdxRef = useRef(0);

  const activeWeights = useMemo(
    () => (kernelId === 'custom' ? customWeights : KERNEL_PRESETS[kernelId]),
    [kernelId, customWeights]
  );

  useEffect(() => {
    if (kernelId !== 'custom') {
      setCustomWeights([...KERNEL_PRESETS[kernelId]]);
    }
  }, [kernelId]);

  useEffect(() => {
    pixelsRef.current = createImagePreset(presetId);
    scanIdxRef.current = 0;
    setImgVer((v) => v + 1);
  }, [presetId]);

  const lastResetRef = useRef(resetSignal);
  useEffect(() => {
    if (resetSignal !== lastResetRef.current) {
      lastResetRef.current = resetSignal;
      pixelsRef.current = createImagePreset(presetId);
      scanIdxRef.current = 0;
      setImgVer((v) => v + 1);
      resetView();
    }
  }, [resetSignal, presetId, resetView]);

  // Compute Padded Input, Feature Map, and Pooled Output
  const convResult = useMemo(() => {
    const P = padding;
    const S = stride;
    const padSize = IMG_SIZE + 2 * P;
    const padded = new Float32Array(padSize * padSize);
    const src = pixelsRef.current;

    for (let r = 0; r < IMG_SIZE; r++) {
      for (let c = 0; c < IMG_SIZE; c++) {
        padded[(r + P) * padSize + (c + P)] = src[r * IMG_SIZE + c]!;
      }
    }

    const outSize = Math.max(1, Math.floor((IMG_SIZE + 2 * P - 3) / S) + 1);
    const fmap = new Float32Array(outSize * outSize);
    let minVal = Infinity;
    let maxVal = -Infinity;

    for (let or = 0; or < outSize; or++) {
      for (let oc = 0; oc < outSize; oc++) {
        const ir0 = or * S;
        const ic0 = oc * S;
        let acc = 0;
        for (let kr = 0; kr < 3; kr++) {
          for (let kc = 0; kc < 3; kc++) {
            acc += padded[(ir0 + kr) * padSize + (ic0 + kc)]! * activeWeights[kr * 3 + kc]!;
          }
        }
        if (useRelu) acc = Math.max(0, acc);
        fmap[or * outSize + oc] = acc;
        if (acc < minVal) minVal = acc;
        if (acc > maxVal) maxVal = acc;
      }
    }

    // 2x2 Pooling
    const poolSize = poolMode === 'none' ? outSize : Math.max(1, Math.floor(outSize / 2));
    const pooled = new Float32Array(poolSize * poolSize);
    if (poolMode === 'none') {
      pooled.set(fmap);
    } else {
      for (let pr = 0; pr < poolSize; pr++) {
        for (let pc = 0; pc < poolSize; pc++) {
          let agg = poolMode === 'max' ? -Infinity : 0;
          for (let dr = 0; dr < 2; dr++) {
            for (let dc = 0; dc < 2; dc++) {
              const v = fmap[(pr * 2 + dr) * outSize + (pc * 2 + dc)]!;
              agg = poolMode === 'max' ? Math.max(agg, v) : agg + v * 0.25;
            }
          }
          pooled[pr * poolSize + pc] = agg;
        }
      }
    }

    return { padSize, padded, outSize, fmap, poolSize, pooled, minVal, maxVal };
  }, [padding, stride, activeWeights, useRelu, poolMode, imgVer]);

  useEffect(() => {
    reportLabMetrics(17, {
      kernelId,
      stride,
      padding,
      useRelu,
      poolMode,
      outSize: convResult.outSize,
      poolSize: convResult.poolSize,
      maxFeatureVal: Number.isFinite(convResult.maxVal) ? convResult.maxVal : 0,
    });
  }, [kernelId, stride, padding, useRelu, poolMode, convResult.outSize, convResult.poolSize, convResult.maxVal]);

  const accumRef = useRef(0);
  const handleFixedStep = useCallback(
    (dt: number) => {
      const total = convResult.outSize * convResult.outSize;
      accumRef.current += dt * 14;
      if (accumRef.current >= 1) {
        const steps = Math.floor(accumRef.current);
        accumRef.current -= steps;
        scanIdxRef.current = (scanIdxRef.current + steps) % Math.max(1, total);
      }
    },
    [convResult.outSize]
  );

  const handleRender = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const { width, height, dpr } = size;
    const vp = viewportRef.current;
    const theme = getCanvasTheme();
    const { padSize, padded, outSize, fmap, poolSize, pooled, minVal, maxVal } = convResult;
    const scanIdx = scanIdxRef.current % (outSize * outSize);
    const curOr = Math.floor(scanIdx / outSize);
    const curOc = scanIdx % outSize;

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = theme.bg;
    ctx.fillRect(0, 0, width, height);

    const drawGridMatrix = (
      mat: Float32Array,
      dim: number,
      originWx: number,
      originWy: number,
      cellW: number,
      title: string,
      colorize: (v: number) => string,
      padHighlight?: number
    ) => {
      const topSp = worldToScreen(originWx, originWy, vp, width, height);
      ctx.font = 'bold 11px ui-monospace, monospace';
      ctx.fillStyle = theme.textPrimary;
      ctx.textAlign = 'left';
      ctx.fillText(title, topSp.sx, topSp.sy - 10);

      for (let r = 0; r < dim; r++) {
        for (let c = 0; c < dim; c++) {
          const sp = worldToScreen(originWx + c * cellW, originWy - r * cellW, vp, width, height);
          const pxSize = cellW * vp.scale;
          const v = mat[r * dim + c]!;
          ctx.fillStyle = colorize(v);
          ctx.fillRect(sp.sx, sp.sy, pxSize - 0.5, pxSize - 0.5);

          if (
            padHighlight !== undefined &&
            (r < padHighlight || r >= dim - padHighlight || c < padHighlight || c >= dim - padHighlight)
          ) {
            ctx.strokeStyle = 'rgba(148, 163, 184, 0.32)';
          } else {
            ctx.strokeStyle = theme.isLight ? 'rgba(148, 163, 184, 0.55)' : 'rgba(30, 41, 59, 0.7)';
          }
          ctx.lineWidth = 0.8;
          ctx.strokeRect(sp.sx, sp.sy, pxSize - 0.5, pxSize - 0.5);
        }
      }
    };

    const absMax = Math.max(1e-4, Math.abs(minVal), Math.abs(maxVal));
    const mapFeatureColor = (v: number) => {
      if (v >= 0) {
        const t = clamp(v / absMax, 0, 1);
        return theme.isLight
          ? `rgba(2, 132, 199, ${(0.08 + t * 0.92).toFixed(2)})`
          : `rgba(34, 211, 238, ${(0.08 + t * 0.92).toFixed(2)})`;
      }
      const t = clamp(-v / absMax, 0, 1);
      return theme.isLight
        ? `rgba(220, 38, 38, ${(0.08 + t * 0.92).toFixed(2)})`
        : `rgba(251, 113, 133, ${(0.08 + t * 0.92).toFixed(2)})`;
    };

    // Layout 3 grids in world space centered nicely
    const inWx = -22;
    const inWy = 9;
    drawGridMatrix(
      padded,
      padSize,
      inWx,
      inWy,
      1,
      `Input (${IMG_SIZE}×${IMG_SIZE}, Pad=${padding})`,
      (v) =>
        theme.isLight
          ? `rgba(15, 23, 42, ${(0.06 + clamp(v, 0, 1) * 0.88).toFixed(2)})`
          : `rgba(241, 245, 249, ${(0.06 + clamp(v, 0, 1) * 0.9).toFixed(2)})`,
      padding
    );

    const fWx = -1;
    const fWy = 9;
    drawGridMatrix(
      fmap,
      outSize,
      fWx,
      fWy,
      1,
      `Feature Map (${outSize}×${outSize})`,
      mapFeatureColor
    );

    const pWx = 16;
    const pWy = 9;
    if (poolMode !== 'none') {
      drawGridMatrix(
        pooled,
        poolSize,
        pWx,
        pWy,
        1.5,
        `${poolMode === 'max' ? 'Max' : 'Avg'} Pool (${poolSize}×${poolSize})`,
        mapFeatureColor
      );
    }

    // Sliding 3x3 Kernel Window highlight on Input + target cell on Feature Map
    const winStart = worldToScreen(inWx + curOc * stride, inWy - curOr * stride, vp, width, height);
    const winPx = 3 * vp.scale;
    ctx.strokeStyle = '#22d3ee';
    ctx.lineWidth = 2.4;
    ctx.strokeRect(winStart.sx, winStart.sy, winPx, winPx);

    const outCell = worldToScreen(fWx + curOc, fWy - curOr, vp, width, height);
    ctx.strokeStyle = '#fbbf24';
    ctx.lineWidth = 2.4;
    ctx.strokeRect(outCell.sx, outCell.sy, vp.scale, vp.scale);

    // Connector line from sliding window to output cell
    ctx.save();
    ctx.strokeStyle = 'rgba(251, 191, 36, 0.5)';
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(winStart.sx + winPx, winStart.sy + winPx * 0.5);
    ctx.lineTo(outCell.sx, outCell.sy + vp.scale * 0.5);
    ctx.stroke();
    ctx.restore();

    // Live dot product readout at bottom
    const dotVal = fmap[curOr * outSize + curOc]!;
    ctx.fillStyle = theme.panelOverlay;
    ctx.strokeStyle = theme.panelBorder;
    ctx.beginPath();
    ctx.roundRect(14, height - 42, 320, 28, 7);
    ctx.fill();
    ctx.stroke();
    ctx.font = '11px ui-monospace, monospace';
    ctx.fillStyle = theme.curveTertiary;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillText(
      `Window (${curOr}, ${curOc}) → Conv Output = ${formatNum(dotVal, 3)}`,
      24,
      height - 28
    );

    ctx.restore();
  }, [size, viewportRef, vpVersion, convResult, padding, stride, poolMode]);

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
      const total = convResult.outSize * convResult.outSize;
      scanIdxRef.current = (scanIdxRef.current + 1) % Math.max(1, total);
      stepOnce();
    }
  }, [stepSignal, convResult.outSize, stepOnce]);

  const dragRef = useRef<'none' | 'paint' | 'pan'>('none');
  const lastMouseRef = useRef({ x: 0, y: 0 });

  const paintPixelAt = (sx: number, sy: number) => {
    if (brushMode === 'pan') return;
    const { wx, wy } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
    const inWx = -22 + padding;
    const inWy = 9 - padding;
    const c = Math.floor(wx - inWx);
    const r = Math.floor(inWy - wy);
    if (r < 0 || r >= IMG_SIZE || c < 0 || c >= IMG_SIZE) return;
    const val = brushMode === 'paint' ? 1 : 0;
    if (pixelsRef.current[r * IMG_SIZE + c] !== val) {
      pixelsRef.current[r * IMG_SIZE + c] = val;
      setImgVer((v) => v + 1);
    }
  };

  return (
    <div className="flex flex-col lg:flex-row w-full h-full overflow-hidden bg-[#090D16]">
      <aside className="w-full lg:w-[365px] shrink-0 bg-[#111827] border-b lg:border-b-0 lg:border-r border-[#1F2937] flex flex-col max-h-[46vh] lg:max-h-full overflow-y-auto">
        <IntuitionCard
          bullets={[
            'Paint directly on the left 16×16 Input Grid or choose a shape preset like Digit 7.',
            'Watch the cyan 3×3 kernel window slide across the input to compute each Feature Map pixel.',
            'Try Sobel X vs. Laplacian Edge vs. Gaussian Blur and see how ReLU + Max Pooling compress spatial dimensions.',
          ]}
        />

        {/* Input Canvas Tools */}
        <div className="p-3.5 border-b border-[#1F2937] space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
              <Eye className="w-3.5 h-3.5 text-cyan-400" />
              Input Image (16×16)
            </span>
            <button
              type="button"
              onClick={() => {
                pixelsRef.current.fill(0);
                setImgVer((v) => v + 1);
              }}
              className="inline-flex items-center gap-1 text-[11px] text-rose-400 hover:text-rose-300"
            >
              <Trash2 className="w-3 h-3" /> Clear
            </button>
          </div>

          <div className="grid grid-cols-3 gap-1.5">
            {([
              { id: 'digit7', label: "Digit '7'" },
              { id: 'cross', label: 'Cross X' },
              { id: 'diag', label: 'Diagonal' },
              { id: 'circle', label: 'Circle' },
              { id: 'checker', label: 'Checker' },
            ] as Array<{ id: CnnPresetId; label: string }>).map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => onPresetIdChange(p.id)}
                className={`py-1 rounded-md text-[11px] font-medium border ${
                  presetId === p.id
                    ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                    : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-3 gap-1.5">
            <button
              type="button"
              onClick={() => setBrushMode('paint')}
              className={`inline-flex items-center justify-center gap-1 py-1.5 rounded-lg text-xs font-medium border ${
                brushMode === 'paint'
                  ? 'bg-cyan-500/20 text-cyan-200 border-cyan-400/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              <Brush className="w-3 h-3" /> Paint
            </button>
            <button
              type="button"
              onClick={() => setBrushMode('erase')}
              className={`inline-flex items-center justify-center gap-1 py-1.5 rounded-lg text-xs font-medium border ${
                brushMode === 'erase'
                  ? 'bg-rose-500/20 text-rose-200 border-rose-400/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              <Eraser className="w-3 h-3" /> Erase
            </button>
            <button
              type="button"
              onClick={() => setBrushMode('pan')}
              className={`inline-flex items-center justify-center gap-1 py-1.5 rounded-lg text-xs font-medium border ${
                brushMode === 'pan'
                  ? 'bg-slate-700/40 text-white border-slate-400/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              <Move className="w-3 h-3" /> Pan
            </button>
          </div>
        </div>

        {/* Convolution Kernel */}
        <div className="p-3.5 border-b border-[#1F2937] space-y-2.5">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            3×3 Convolution Kernel
          </div>

          <div className="grid grid-cols-3 gap-1.5">
            {([
              { id: 'sobel_x', label: 'Sobel X' },
              { id: 'sobel_y', label: 'Sobel Y' },
              { id: 'laplacian', label: 'Laplacian' },
              { id: 'sharpen', label: 'Sharpen' },
              { id: 'blur', label: 'Blur' },
              { id: 'custom', label: 'Custom' },
            ] as Array<{ id: CnnKernelId; label: string }>).map((k) => (
              <button
                key={k.id}
                type="button"
                onClick={() => onKernelIdChange(k.id)}
                className={`py-1 rounded-md text-[11px] font-medium border ${
                  kernelId === k.id
                    ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                    : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                }`}
              >
                {k.label}
              </button>
            ))}
          </div>

          {/* Editable 3x3 Matrix */}
          <div className="grid grid-cols-3 gap-1.5 p-2 rounded-lg bg-[#090D16] border border-[#1F2937]">
            {activeWeights.map((w, idx) => (
              <input
                key={idx}
                type="number"
                step="0.25"
                value={Number(w.toFixed(3))}
                onChange={(e) => {
                  const nv = Number(e.target.value);
                  if (!Number.isFinite(nv)) return;
                  const next = [...activeWeights];
                  next[idx] = clamp(nv, -10, 10);
                  setCustomWeights(next);
                  if (kernelId !== 'custom') onKernelIdChange('custom');
                }}
                className="w-full px-1 py-1 rounded bg-[#111827] border border-[#263246] text-center font-mono text-xs text-cyan-200"
              />
            ))}
          </div>
        </div>

        {/* Stride, Padding, ReLU, Pooling & Tensor Shape Math */}
        <div className="p-3.5 space-y-2.5">
          <div className="grid grid-cols-2 gap-2.5">
            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-slate-300">Stride (S)</span>
                <span className="font-mono text-cyan-300">{stride}</span>
              </div>
              <input
                type="range"
                min={1}
                max={3}
                step={1}
                value={stride}
                onChange={(e) => onStrideChange(Number(e.target.value))}
                className="w-full"
              />
            </div>
            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-slate-300">Padding (P)</span>
                <span className="font-mono text-cyan-300">{padding}</span>
              </div>
              <input
                type="range"
                min={0}
                max={2}
                step={1}
                value={padding}
                onChange={(e) => onPaddingChange(Number(e.target.value))}
                className="w-full"
              />
            </div>
          </div>

          <div className="flex items-center justify-between gap-2 text-xs">
            <label className="inline-flex items-center gap-1.5 text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={useRelu}
                onChange={(e) => onUseReluChange(e.target.checked)}
                className="rounded border-slate-600 bg-slate-800 text-cyan-500"
              />
              ReLU Activation
            </label>
            <div className="flex gap-1">
              {(['none', 'max', 'avg'] as CnnPoolId[]).map((pm) => (
                <button
                  key={pm}
                  type="button"
                  onClick={() => onPoolModeChange(pm)}
                  className={`px-2 py-0.5 rounded text-[11px] capitalize border ${
                    poolMode === pm
                      ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/45'
                      : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                  }`}
                >
                  {pm}
                </button>
              ))}
            </div>
          </div>

          <div className="p-2.5 rounded-lg bg-[#0D1320] border border-[#1F2937] font-mono text-[11px] space-y-1">
            <div className="text-slate-400">
              O = ⌊({IMG_SIZE} + 2·{padding} - 3) / {stride}⌋ + 1 ={' '}
              <span className="text-cyan-300 font-semibold">{convResult.outSize}</span>
            </div>
            <div className="text-slate-300">
              Output Tensor:{' '}
              <span className="text-emerald-300 font-semibold">
                {convResult.poolSize} × {convResult.poolSize} × 1
              </span>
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
            const r = e.currentTarget.getBoundingClientRect();
            const sx = e.clientX - r.left;
            const sy = e.clientY - r.top;
            lastMouseRef.current = { x: sx, y: sy };
            if (e.button === 1 || spaceDown || brushMode === 'pan') {
              dragRef.current = 'pan';
              return;
            }
            dragRef.current = 'paint';
            paintPixelAt(sx, sy);
          }}
          onMouseMove={(e) => {
            const r = e.currentTarget.getBoundingClientRect();
            const sx = e.clientX - r.left;
            const sy = e.clientY - r.top;
            const dx = sx - lastMouseRef.current.x;
            const dy = sy - lastMouseRef.current.y;
            lastMouseRef.current = { x: sx, y: sy };
            if (dragRef.current === 'pan') panByPixels(dx, dy);
            else if (dragRef.current === 'paint') paintPixelAt(sx, sy);
          }}
          onMouseUp={() => {
            dragRef.current = 'none';
          }}
          onMouseLeave={() => {
            dragRef.current = 'none';
          }}
          {...bindTouchGestures(size, {
            onStart: (sx, sy) => {
              if (brushMode === 'pan') return false;
              dragRef.current = 'paint';
              paintPixelAt(sx, sy);
              return true;
            },
            onMove: (sx, sy) => {
              if (dragRef.current === 'paint') paintPixelAt(sx, sy);
            },
            onEnd: () => {
              dragRef.current = 'none';
            },
            onCancel: () => {
              dragRef.current = 'none';
            },
          })}
          className={`w-full h-full block ${
            spaceDown || brushMode === 'pan' ? 'cursor-grab active:cursor-grabbing' : 'cursor-crosshair'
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
