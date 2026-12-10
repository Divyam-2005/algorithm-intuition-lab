import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { RotateCcw, Sparkles } from 'lucide-react';
import { reportLabMetrics } from '../challenges/challengeBus';
import { IntuitionCard } from '../components/IntuitionCard';
import { useSimulationLoop, type FpsTarget, type TelemetrySnapshot } from '../engine/simulationLoop';
import { getCanvasTheme } from '../utils/canvasTheme';
import { useHiDPICanvas } from '../utils/canvasViewport';
import { clamp } from '../utils/safeMath';

export interface AttentionLabProps {
  fpsTarget: FpsTarget;
  isPlaying: boolean;
  speed: number;
  stepSignal: number;
  resetSignal: number;
  text: string;
  onTextChange: (t: string) => void;
  causalMask: boolean;
  onCausalMaskChange: (c: boolean) => void;
  head: number;
  onHeadChange: (h: number) => void;
  temperature: number;
  onTemperatureChange: (t: number) => void;
  onTelemetry: (t: TelemetrySnapshot) => void;
}

const SENTENCE_PRESETS = [
  "The animal didn't cross the street because it was too tired",
  "The animal didn't cross the street because it was too wide",
  'The trophy would not fit in the suitcase because it was too big',
  'Attention is all you need for sequence modeling',
];

const NOUNS_ANIMATE = new Set(['animal', 'dog', 'cat', 'person', 'user', 'model', 'agent']);
const NOUNS_PLACE = new Set(['street', 'road', 'city', 'suitcase', 'box', 'sequence', 'room']);
const ADJ_ANIMATE = new Set(['tired', 'hungry', 'sleepy', 'happy', 'fast']);
const ADJ_OBJECT = new Set(['wide', 'narrow', 'big', 'small', 'heavy', 'long']);
const VERBS = new Set(['cross', "didn't", 'was', 'is', 'fit', 'need', 'model']);
const PRONOUNS = new Set(['it', 'they', 'he', 'she', 'that', 'which']);

function tokenHashVec(tok: string): [number, number, number, number] {
  const lower = tok.toLowerCase().replace(/[^a-z0-9']/g, '');
  let h1 = 0;
  let h2 = 0;
  for (let i = 0; i < lower.length; i++) {
    const ch = lower.charCodeAt(i);
    h1 = (h1 * 31 + ch) % 997;
    h2 = (h2 * 17 + ch * (i + 1)) % 991;
  }
  return [
    Math.sin(h1 * 0.1),
    Math.cos(h2 * 0.1),
    Math.sin((h1 + h2) * 0.05),
    Math.cos((h1 - h2) * 0.05),
  ];
}

function computeAttentionMatrix(
  tokens: string[],
  head: number,
  causalMask: boolean,
  temperature: number
): number[][] {
  const n = tokens.length;
  if (n === 0) return [];
  const lower = tokens.map((t) => t.toLowerCase().replace(/[^a-z0-9']/g, ''));
  const hasTired = lower.some((w) => ADJ_ANIMATE.has(w));
  const hasWide = lower.some((w) => ADJ_OBJECT.has(w));

  const matrix: number[][] = [];
  const invTemp = 1 / Math.max(0.15, temperature);

  for (let i = 0; i < n; i++) {
    const logits = new Array<number>(n).fill(-1e9);
    const wi = lower[i]!;
    const vi = tokenHashVec(wi);

    for (let j = 0; j < n; j++) {
      if (causalMask && j > i) {
        logits[j] = -1e9;
        continue;
      }
      const wj = lower[j]!;
      const vj = tokenHashVec(wj);
      // Base Q·K / sqrt(dk) similarity
      let score =
        (vi[0] * vj[0] + vi[1] * vj[1] + vi[2] * vj[2] + vi[3] * vj[3]) * 0.65;

      if (head === 1) {
        // Coreference & Semantic Head
        if (PRONOUNS.has(wi)) {
          if (hasTired && NOUNS_ANIMATE.has(wj)) score += 3.2;
          else if (hasWide && NOUNS_PLACE.has(wj)) score += 3.2;
          else if (NOUNS_ANIMATE.has(wj) || NOUNS_PLACE.has(wj)) score += 2.0;
          if (wj === 'trophy' && lower.includes('big')) score += 2.8;
        }
        if (ADJ_ANIMATE.has(wi) && NOUNS_ANIMATE.has(wj)) score += 2.4;
        if (ADJ_OBJECT.has(wi) && (NOUNS_PLACE.has(wj) || wj === 'trophy')) score += 2.4;
        if (i === j) score += 0.6;
      } else if (head === 2) {
        // Local Syntax / Neighbor Head
        const dist = Math.abs(i - j);
        score += dist === 1 ? 2.8 : dist === 2 ? 1.4 : dist === 0 ? 1.0 : -0.4 * dist;
      } else if (head === 3) {
        // Predicate / Verb-Object Head
        if (VERBS.has(wj)) score += 2.0;
        if (VERBS.has(wi) && (NOUNS_ANIMATE.has(wj) || NOUNS_PLACE.has(wj))) score += 2.2;
        if (i === j) score += 0.8;
      } else {
        // Head 4: BOS / Global Anchor + Self
        if (j === 0) score += 2.3;
        if (i === j) score += 1.4;
      }

      logits[j] = score * invTemp;
    }

    // Numerically stable softmax
    let maxL = -Infinity;
    for (let j = 0; j < n; j++) {
      if (logits[j]! > maxL) maxL = logits[j]!;
    }
    const exps = new Array<number>(n).fill(0);
    let sumExp = 0;
    for (let j = 0; j < n; j++) {
      if (logits[j]! < -1e6) continue;
      const e = Math.exp(clamp(logits[j]! - maxL, -40, 40));
      exps[j] = e;
      sumExp += e;
    }
    sumExp = Math.max(1e-9, sumExp);
    matrix.push(exps.map((e) => e / sumExp));
  }

  return matrix;
}

export const AttentionLab: React.FC<AttentionLabProps> = ({
  fpsTarget,
  isPlaying,
  speed,
  stepSignal,
  resetSignal,
  text,
  onTextChange,
  causalMask,
  onCausalMaskChange,
  head,
  onHeadChange,
  temperature,
  onTemperatureChange,
  onTelemetry,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const size = useHiDPICanvas(canvasRef);

  const tokens = useMemo(
    () =>
      text
        .trim()
        .split(/\s+/)
        .filter(Boolean)
        .slice(0, 14),
    [text]
  );

  const [selectedIdx, setSelectedIdx] = useState<number>(() => {
    const idx = tokens.findIndex((t) => PRONOUNS.has(t.toLowerCase()));
    return idx >= 0 ? idx : Math.min(3, Math.max(0, tokens.length - 1));
  });

  useEffect(() => {
    const itIdx = tokens.findIndex((t) => PRONOUNS.has(t.toLowerCase()));
    if (itIdx >= 0) setSelectedIdx(itIdx);
    else setSelectedIdx((prev) => clamp(prev, 0, Math.max(0, tokens.length - 1)));
  }, [tokens]);

  const lastResetRef = useRef(resetSignal);
  useEffect(() => {
    if (resetSignal !== lastResetRef.current) {
      lastResetRef.current = resetSignal;
      onTemperatureChange(1.0);
      onHeadChange(1);
    }
  }, [resetSignal, onTemperatureChange, onHeadChange]);

  const attn = useMemo(
    () => computeAttentionMatrix(tokens, head, causalMask, temperature),
    [tokens, head, causalMask, temperature]
  );

  useEffect(() => {
    const row = attn[clamp(selectedIdx, 0, Math.max(0, attn.length - 1))] ?? [];
    let maxWeight = 0;
    let entropy = 0;
    for (let i = 0; i < row.length; i++) {
      const w = row[i]!;
      if (w > maxWeight) maxWeight = w;
      if (w > 1e-8) entropy -= w * Math.log(w);
    }
    reportLabMetrics(18, {
      head,
      causalMask,
      temperature,
      maxWeight,
      entropy,
      selectedToken: tokens[selectedIdx] ?? '',
    });
  }, [attn, selectedIdx, head, causalMask, temperature, tokens]);

  const pulseRef = useRef(0);
  const handleFixedStep = useCallback((dt: number) => {
    pulseRef.current = (pulseRef.current + dt * 1.4) % (Math.PI * 2);
  }, []);

  const handleRender = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const { width, height, dpr } = size;
    const theme = getCanvasTheme();
    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = theme.bg;
    ctx.fillRect(0, 0, width, height);

    const n = tokens.length;
    if (n === 0) {
      ctx.restore();
      return;
    }

    const topH = Math.floor(height * 0.38);
    const botH = height - topH;

    // =========================================================
    // TOP: TOKEN STRIP + GLOWING ATTENTION ARCS
    // =========================================================
    const padX = 28;
    const tokAreaW = Math.max(100, width - padX * 2);
    const stepX = tokAreaW / n;
    const tokenY = topH - 36;
    const activeQ = clamp(selectedIdx, 0, n - 1);
    const weights = attn[activeQ] ?? [];

    // Curved attention arcs from activeQ to all keys j
    for (let j = 0; j < n; j++) {
      const w = weights[j] ?? 0;
      if (w < 0.02) continue;
      const x1 = padX + (activeQ + 0.5) * stepX;
      const x2 = padX + (j + 0.5) * stepX;
      const arcH = Math.min(topH - 54, 28 + Math.abs(j - activeQ) * 18);
      const cpX = (x1 + x2) * 0.5;
      const cpY = tokenY - arcH * 1.35;

      ctx.save();
      const pulse = 0.85 + 0.15 * Math.sin(pulseRef.current);
      ctx.strokeStyle = theme.isLight
        ? `rgba(2, 132, 199, ${clamp(w * 1.4 * pulse, 0.15, 0.98).toFixed(2)})`
        : `rgba(34, 211, 238, ${clamp(w * 1.4 * pulse, 0.1, 0.98).toFixed(2)})`;
      ctx.lineWidth = clamp(1 + w * 7, 1, 7.5);
      ctx.shadowColor = theme.curvePrimary;
      ctx.shadowBlur = w > 0.25 && !theme.isLight ? 10 : 0;
      ctx.beginPath();
      ctx.moveTo(x1, tokenY - 14);
      ctx.quadraticCurveTo(cpX, cpY, x2, tokenY - 14);
      ctx.stroke();
      ctx.restore();
    }

    // Token pills
    ctx.font = 'bold 11px ui-monospace, monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (let j = 0; j < n; j++) {
      const cx = padX + (j + 0.5) * stepX;
      const w = weights[j] ?? 0;
      const isQ = j === activeQ;
      const pillW = Math.min(stepX - 6, Math.max(36, tokens[j]!.length * 7.5 + 14));

      ctx.save();
      ctx.fillStyle = isQ
        ? 'rgba(217, 119, 6, 0.22)'
        : theme.isLight
          ? `rgba(2, 132, 199, ${(0.06 + w * 0.42).toFixed(2)})`
          : `rgba(34, 211, 238, ${(0.06 + w * 0.45).toFixed(2)})`;
      ctx.strokeStyle = isQ ? theme.curveTertiary : w > 0.2 ? theme.curvePrimary : theme.panelBorder;
      ctx.lineWidth = isQ ? 2 : 1.2;
      ctx.beginPath();
      ctx.roundRect(cx - pillW * 0.5, tokenY - 13, pillW, 26, 6);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = isQ ? theme.curveTertiary : theme.textPrimary;
      ctx.fillText(tokens[j]!, cx, tokenY);

      if (w >= 0.04) {
        ctx.font = '10px ui-monospace, monospace';
        ctx.fillStyle = theme.curvePrimary;
        ctx.fillText(`${(w * 100).toFixed(0)}%`, cx, tokenY + 20);
        ctx.font = 'bold 11px ui-monospace, monospace';
      }
      ctx.restore();
    }

    // Divider
    ctx.strokeStyle = theme.panelBorder;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(0, topH);
    ctx.lineTo(width, topH);
    ctx.stroke();

    // =========================================================
    // BOTTOM: N x N ATTENTION MATRIX HEATMAP
    // =========================================================
    const matSize = Math.max(100, Math.min(width - 170, botH - 70));
    const matX = (width - matSize) * 0.5 + 24;
    const matY = topH + 34;
    const cellS = matSize / n;

    ctx.font = '10px ui-monospace, monospace';
    for (let r = 0; r < n; r++) {
      // Row label (Query)
      ctx.save();
      ctx.fillStyle = r === activeQ ? theme.curveTertiary : theme.textMuted;
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText(tokens[r]!, matX - 8, matY + (r + 0.5) * cellS);
      ctx.restore();

      for (let c = 0; c < n; c++) {
        const val = attn[r]?.[c] ?? 0;
        const masked = causalMask && c > r;
        const cx = matX + c * cellS;
        const cy = matY + r * cellS;

        ctx.fillStyle = masked
          ? theme.surfaceAlt
          : theme.isLight
            ? `rgba(2, 132, 199, ${clamp(val * 1.15, 0.05, 0.96).toFixed(2)})`
            : `rgba(34, 211, 238, ${clamp(val * 1.15, 0.04, 0.96).toFixed(2)})`;
        ctx.fillRect(cx, cy, cellS - 1, cellS - 1);

        if (r === activeQ) {
          ctx.strokeStyle = 'rgba(251, 191, 36, 0.55)';
          ctx.lineWidth = 1;
          ctx.strokeRect(cx, cy, cellS - 1, cellS - 1);
        }
      }

      // Column label (Key)
      ctx.save();
      ctx.translate(matX + (r + 0.5) * cellS, matY - 6);
      ctx.rotate(-0.45);
      ctx.fillStyle = theme.textMuted;
      ctx.textAlign = 'left';
      ctx.fillText(tokens[r]!, 0, 0);
      ctx.restore();
    }

    ctx.restore();
  }, [size, tokens, attn, selectedIdx, causalMask]);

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
      stepOnce();
    }
  }, [stepSignal, stepOnce]);

  const handleCanvasInteract = (clientX: number, clientY: number, rect: DOMRect) => {
    const sx = clientX - rect.left;
    const sy = clientY - rect.top;
    const n = tokens.length;
    if (n === 0) return;

    const topH = Math.floor(size.height * 0.38);
    if (sy < topH) {
      const padX = 28;
      const tokAreaW = Math.max(100, size.width - padX * 2);
      const idx = Math.floor(((sx - padX) / tokAreaW) * n);
      if (idx >= 0 && idx < n) setSelectedIdx(idx);
    } else {
      const botH = size.height - topH;
      const matSize = Math.max(100, Math.min(size.width - 170, botH - 70));
      const matY = topH + 34;
      const row = Math.floor(((sy - matY) / matSize) * n);
      if (row >= 0 && row < n) setSelectedIdx(row);
    }
  };

  return (
    <div className="flex flex-col lg:flex-row w-full h-full overflow-hidden bg-[#090D16]">
      <aside className="w-full lg:w-[360px] shrink-0 bg-[#111827] border-b lg:border-b-0 lg:border-r border-[#1F2937] flex flex-col max-h-[46vh] lg:max-h-full overflow-y-auto">
        <IntuitionCard
          bullets={[
            'Click any token pill (like "it") or matrix row to inspect its Query attention weights across all Keys.',
            'Compare "...too tired" vs. "...too wide" in Head 1 to see how context flips pronoun coreference.',
            'Toggle Causal Mask (GPT) to hide future tokens, or adjust Temperature τ to sharpen/flatten softmax.',
          ]}
        />

        <div className="p-3.5 border-b border-[#1F2937] space-y-2.5">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
            <Sparkles className="w-3.5 h-3.5 text-cyan-400" />
            Input Sequence (Max 14 Tokens)
          </div>
          <textarea
            rows={2}
            value={text}
            onChange={(e) => onTextChange(e.target.value)}
            className="w-full px-2.5 py-1.5 rounded-lg bg-[#090D16] border border-[#263246] focus:border-cyan-500 focus:outline-none text-xs text-slate-100 resize-none"
          />
          <div className="space-y-1">
            {SENTENCE_PRESETS.map((s, idx) => (
              <button
                key={idx}
                type="button"
                onClick={() => onTextChange(s)}
                className={`w-full text-left px-2.5 py-1.5 rounded-lg text-[11px] border transition-colors ${
                  text === s
                    ? 'bg-cyan-500/15 text-cyan-200 border-cyan-500/45'
                    : 'bg-[#0D1320] text-slate-400 hover:text-slate-200 border-[#1F2937]'
                }`}
              >
                {s}
              </button>
            ))}
          </div>
        </div>

        <div className="p-3.5 space-y-3">
          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              onClick={() => onCausalMaskChange(false)}
              className={`py-1.5 rounded-lg text-xs font-medium border ${
                !causalMask
                  ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              Bidirectional (BERT)
            </button>
            <button
              type="button"
              onClick={() => onCausalMaskChange(true)}
              className={`py-1.5 rounded-lg text-xs font-medium border ${
                causalMask
                  ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              Causal Mask (GPT)
            </button>
          </div>

          <div>
            <div className="text-[11px] text-slate-400 mb-1.5">Attention Head</div>
            <div className="grid grid-cols-4 gap-1.5">
              {[1, 2, 3, 4].map((h) => (
                <button
                  key={h}
                  type="button"
                  onClick={() => onHeadChange(h)}
                  className={`py-1.5 rounded-lg text-xs font-mono font-medium border ${
                    head === h
                      ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                      : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                  }`}
                >
                  H{h}
                </button>
              ))}
            </div>
            <p className="text-[10px] text-slate-500 mt-1">
              {head === 1
                ? 'H1: Coreference & Semantic Resolution'
                : head === 2
                ? 'H2: Local Syntax / Neighbor Window'
                : head === 3
                ? 'H3: Verb-Object & Predicate Links'
                : 'H4: Global BOS Anchor & Identity'}
            </p>
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-300">Softmax Temperature (τ)</span>
              <span className="font-mono text-cyan-300 tabular-nums">{temperature.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.2}
              max={3.0}
              step={0.05}
              value={temperature}
              onChange={(e) => onTemperatureChange(Number(e.target.value))}
              className="w-full"
            />
          </div>
        </div>
      </aside>

      <div ref={containerRef} className="relative flex-1 h-full min-h-[340px] bg-[#090D16] overflow-hidden">
        <canvas
          ref={canvasRef}
          onMouseMove={(e) =>
            handleCanvasInteract(e.clientX, e.clientY, e.currentTarget.getBoundingClientRect())
          }
          onMouseDown={(e) =>
            handleCanvasInteract(e.clientX, e.clientY, e.currentTarget.getBoundingClientRect())
          }
          onTouchStart={(e) => {
            if (e.touches.length === 1) {
              const t = e.touches[0]!;
              handleCanvasInteract(t.clientX, t.clientY, e.currentTarget.getBoundingClientRect());
            }
          }}
          className="w-full h-full block cursor-pointer"
        />

        <div className="absolute top-3 right-3">
          <button
            type="button"
            onClick={() => {
              onTemperatureChange(1.0);
              onHeadChange(1);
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
