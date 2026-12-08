import React, { useCallback, useEffect, useMemo, useRef } from 'react';
import { BarChart2, RotateCcw } from 'lucide-react';
import { reportLabMetrics } from '../challenges/challengeBus';
import { IntuitionCard } from '../components/IntuitionCard';
import { useSimulationLoop, type FpsTarget, type TelemetrySnapshot } from '../engine/simulationLoop';
import { getCanvasTheme } from '../utils/canvasTheme';
import { useHiDPICanvas } from '../utils/canvasViewport';
import { clamp, formatNum } from '../utils/safeMath';

export interface RocMetricsLabProps {
  fpsTarget: FpsTarget;
  isPlaying: boolean;
  speed: number;
  stepSignal: number;
  resetSignal: number;
  threshold: number;
  onThresholdChange: (t: number) => void;
  separation: number;
  onSeparationChange: (s: number) => void;
  posRatio: number; // 0.50 down to 0.01 (99/1 imbalance)
  onPosRatioChange: (r: number) => void;
  onTelemetry: (t: TelemetrySnapshot) => void;
}

function normalPdf(x: number, mu: number): number {
  const z = x - mu;
  return (1 / Math.sqrt(2 * Math.PI)) * Math.exp(-0.5 * z * z);
}

function erf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y =
    1 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t +
      0.254829592) *
      t) *
      Math.exp(-ax * ax);
  return sign * y;
}

function normalCdf(x: number, mu: number): number {
  return 0.5 * (1 + erf((x - mu) / Math.SQRT2));
}

export const RocMetricsLab: React.FC<RocMetricsLabProps> = ({
  fpsTarget,
  isPlaying,
  speed,
  stepSignal,
  resetSignal,
  threshold,
  onThresholdChange,
  separation,
  onSeparationChange,
  posRatio,
  onPosRatioChange,
  onTelemetry,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const size = useHiDPICanvas(canvasRef);

  const lastResetRef = useRef(resetSignal);
  useEffect(() => {
    if (resetSignal !== lastResetRef.current) {
      lastResetRef.current = resetSignal;
      onThresholdChange(0);
      onSeparationChange(1.8);
      onPosRatioChange(0.5);
    }
  }, [resetSignal, onThresholdChange, onSeparationChange, onPosRatioChange]);

  const mu0 = -separation * 0.5;
  const mu1 = separation * 0.5;

  const evalMetricsAt = useCallback(
    (tau: number) => {
      const tpr = 1 - normalCdf(tau, mu1); // Recall
      const fpr = 1 - normalCdf(tau, mu0);
      const tnr = 1 - fpr;
      const fnr = 1 - tpr;
      const pPos = posRatio;
      const pNeg = 1 - posRatio;

      const tp = pPos * tpr;
      const fp = pNeg * fpr;
      const fn = pPos * fnr;
      const tn = pNeg * tnr;

      const precision = tp + fp > 1e-8 ? tp / (tp + fp) : 1;
      const recall = tpr;
      const f1 = precision + recall > 1e-8 ? (2 * precision * recall) / (precision + recall) : 0;
      const acc = tp + tn;
      return { tpr, fpr, precision, recall, f1, acc, tp, fp, fn, tn };
    },
    [mu0, mu1, posRatio]
  );

  const currentMetrics = useMemo(() => evalMetricsAt(threshold), [evalMetricsAt, threshold]);

  const curves = useMemo(() => {
    const rocPts: Array<{ fpr: number; tpr: number; tau: number }> = [];
    const prPts: Array<{ recall: number; precision: number; tau: number }> = [];
    const N = 160;
    for (let i = 0; i <= N; i++) {
      const tau = 5 - (i / N) * 10; // sweep high -> low so FPR/Recall go 0 -> 1
      const m = evalMetricsAt(tau);
      rocPts.push({ fpr: m.fpr, tpr: m.tpr, tau });
      prPts.push({ recall: m.recall, precision: m.precision, tau });
    }
    // Trapezoidal AUC-ROC and PR-AUC
    let rocAuc = 0;
    let prAuc = 0;
    for (let i = 1; i < rocPts.length; i++) {
      rocAuc +=
        0.5 *
        (rocPts[i]!.tpr + rocPts[i - 1]!.tpr) *
        Math.abs(rocPts[i]!.fpr - rocPts[i - 1]!.fpr);
      prAuc +=
        0.5 *
        (prPts[i]!.precision + prPts[i - 1]!.precision) *
        Math.abs(prPts[i]!.recall - prPts[i - 1]!.recall);
    }
    return { rocPts, prPts, rocAuc, prAuc };
  }, [evalMetricsAt]);

  useEffect(() => {
    reportLabMetrics(15, {
      threshold,
      separation,
      posRatio,
      tpr: currentMetrics.tpr,
      fpr: currentMetrics.fpr,
      precision: currentMetrics.precision,
      recall: currentMetrics.recall,
      f1: currentMetrics.f1,
      rocAuc: curves.rocAuc,
      prAuc: curves.prAuc,
    });
  }, [threshold, separation, posRatio, currentMetrics, curves.rocAuc, curves.prAuc]);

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

    const topH = Math.floor(height * 0.44);
    const botH = height - topH;
    const halfW = Math.floor(width * 0.5);

    // =========================================================
    // PANEL 1 (TOP): Class 0 & 1 Score Distributions + Threshold τ
    // =========================================================
    const padL = 42;
    const padR = 24;
    const padT = 26;
    const padB = 28;
    const plotW = Math.max(40, width - padL - padR);
    const plotH = Math.max(40, topH - padT - padB);
    const xMin = -4.5;
    const xMax = 4.5;
    const maxDensity = 0.44 * Math.max(posRatio, 1 - posRatio) + 0.05;

    const toSx = (x: number) => padL + ((x - xMin) / (xMax - xMin)) * plotW;
    const toSy = (y: number) => padT + plotH - (y / maxDensity) * plotH;
    const baseSy = padT + plotH;

    // Baseline
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(padL, baseSy);
    ctx.lineTo(padL + plotW, baseSy);
    ctx.stroke();

    // Shade FP (Class 0 right of τ) and TP (Class 1 right of τ)
    const tauSx = clamp(toSx(threshold), padL, padL + plotW);

    // Shade FP
    ctx.beginPath();
    ctx.moveTo(tauSx, baseSy);
    for (let sx = tauSx; sx <= padL + plotW; sx += 2) {
      const x = xMin + ((sx - padL) / plotW) * (xMax - xMin);
      const y = (1 - posRatio) * normalPdf(x, mu0);
      ctx.lineTo(sx, toSy(y));
    }
    ctx.lineTo(padL + plotW, baseSy);
    ctx.closePath();
    ctx.fillStyle = 'rgba(251, 191, 36, 0.25)';
    ctx.fill();

    // Shade TP
    ctx.beginPath();
    ctx.moveTo(tauSx, baseSy);
    for (let sx = tauSx; sx <= padL + plotW; sx += 2) {
      const x = xMin + ((sx - padL) / plotW) * (xMax - xMin);
      const y = posRatio * normalPdf(x, mu1);
      ctx.lineTo(sx, toSy(y));
    }
    ctx.lineTo(padL + plotW, baseSy);
    ctx.closePath();
    ctx.fillStyle = 'rgba(52, 211, 153, 0.25)';
    ctx.fill();

    // Draw Class 0 & Class 1 PDF curves
    const drawDistCurve = (mu: number, weight: number, col: string) => {
      ctx.save();
      ctx.strokeStyle = col;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      for (let sx = padL; sx <= padL + plotW; sx += 2) {
        const x = xMin + ((sx - padL) / plotW) * (xMax - xMin);
        const y = weight * normalPdf(x, mu);
        const sy = toSy(y);
        if (sx === padL) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      }
      ctx.stroke();
      ctx.restore();
    };
    drawDistCurve(mu0, 1 - posRatio, theme.curvePrimary);
    drawDistCurve(mu1, posRatio, theme.curveAccent);

    // Draggable Threshold Line τ
    ctx.save();
    ctx.strokeStyle = theme.curveTertiary;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.moveTo(tauSx, padT);
    ctx.lineTo(tauSx, baseSy);
    ctx.stroke();

    ctx.fillStyle = theme.curveTertiary;
    ctx.beginPath();
    ctx.arc(tauSx, padT + 6, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.font = 'bold 11px ui-monospace, monospace';
    ctx.fillStyle = theme.curveTertiary;
    ctx.textAlign = 'center';
    ctx.fillText(`τ = ${threshold.toFixed(2)}`, clamp(tauSx, padL + 36, padL + plotW - 36), padT - 6);
    ctx.restore();

    // Panel Divider
    ctx.strokeStyle = theme.panelBorder;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(0, topH);
    ctx.lineTo(width, topH);
    ctx.moveTo(halfW, topH);
    ctx.lineTo(halfW, height);
    ctx.stroke();

    // Helper for ROC & PR square-ish plots
    const drawMetricPlot = (
      ox: number,
      oy: number,
      pw: number,
      ph: number,
      title: string,
      xLabel: string,
      yLabel: string,
      pts: Array<{ x: number; y: number }>,
      curPt: { x: number; y: number },
      curveCol: string,
      baselineFn: (x: number) => number
    ) => {
      const mL = 46;
      const mR = 20;
      const mT = 30;
      const mB = 34;
      const boxS = Math.max(60, Math.min(pw - mL - mR, ph - mT - mB));
      const bx = ox + (pw - boxS) * 0.5 + 8;
      const by = oy + mT;

      ctx.save();
      ctx.strokeStyle = theme.panelBorder;
      ctx.fillStyle = theme.surfaceAlt;
      ctx.fillRect(bx, by, boxS, boxS);
      ctx.strokeRect(bx, by, boxS, boxS);

      // Baseline
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.45)';
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(bx, by + boxS - baselineFn(0) * boxS);
      ctx.lineTo(bx + boxS, by + boxS - baselineFn(1) * boxS);
      ctx.stroke();
      ctx.setLineDash([]);

      // Curve
      ctx.strokeStyle = curveCol;
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      pts.forEach((p, idx) => {
        const sx = bx + clamp(p.x, 0, 1) * boxS;
        const sy = by + boxS - clamp(p.y, 0, 1) * boxS;
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();

      // Current operating point
      const cx = bx + clamp(curPt.x, 0, 1) * boxS;
      const cy = by + boxS - clamp(curPt.y, 0, 1) * boxS;
      ctx.fillStyle = theme.curveTertiary;
      ctx.strokeStyle = theme.pointStroke;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(cx, cy, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      ctx.font = 'bold 11px ui-monospace, monospace';
      ctx.fillStyle = theme.textPrimary;
      ctx.textAlign = 'center';
      ctx.fillText(title, bx + boxS * 0.5, by - 10);

      ctx.font = '10px ui-monospace, monospace';
      ctx.fillStyle = theme.textMuted;
      ctx.fillText(xLabel, bx + boxS * 0.5, by + boxS + 18);
      ctx.save();
      ctx.translate(bx - 16, by + boxS * 0.5);
      ctx.rotate(-Math.PI * 0.5);
      ctx.fillText(yLabel, 0, 0);
      ctx.restore();

      ctx.restore();
    };

    // PANEL 2 (BOTTOM-LEFT): ROC Curve
    drawMetricPlot(
      0,
      topH,
      halfW,
      botH,
      `ROC Curve (AUC = ${curves.rocAuc.toFixed(3)})`,
      'False Positive Rate (FPR)',
      'True Positive Rate',
      curves.rocPts.map((p) => ({ x: p.fpr, y: p.tpr })),
      { x: currentMetrics.fpr, y: currentMetrics.tpr },
      '#22d3ee',
      (x) => x
    );

    // PANEL 3 (BOTTOM-RIGHT): Precision-Recall Curve
    drawMetricPlot(
      halfW,
      topH,
      width - halfW,
      botH,
      `PR Curve (AUC = ${curves.prAuc.toFixed(3)})`,
      'Recall (TPR)',
      'Precision',
      curves.prPts.map((p) => ({ x: p.recall, y: p.precision })),
      { x: currentMetrics.recall, y: currentMetrics.precision },
      '#34d399',
      () => posRatio
    );

    ctx.restore();
  }, [size, threshold, mu0, mu1, posRatio, curves, currentMetrics]);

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

  const draggingThreshRef = useRef(false);

  const updateThreshFromClientX = (clientX: number, rect: DOMRect) => {
    const sx = clientX - rect.left;
    const padL = 42;
    const padR = 24;
    const plotW = Math.max(40, size.width - padL - padR);
    const norm = clamp((sx - padL) / plotW, 0, 1);
    onThresholdChange(Number((-4.5 + norm * 9.0).toFixed(2)));
  };

  const scaleN = 1000;
  const tpCount = Math.round(currentMetrics.tp * scaleN);
  const fpCount = Math.round(currentMetrics.fp * scaleN);
  const fnCount = Math.round(currentMetrics.fn * scaleN);
  const tnCount = Math.max(0, scaleN - tpCount - fpCount - fnCount);

  return (
    <div className="flex flex-col lg:flex-row w-full h-full overflow-hidden bg-[#090D16]">
      <aside className="w-full lg:w-[360px] shrink-0 bg-[#111827] border-b lg:border-b-0 lg:border-r border-[#1F2937] flex flex-col max-h-[46vh] lg:max-h-full overflow-y-auto">
        <IntuitionCard
          bullets={[
            'Drag the amber threshold τ in the top distribution panel to trade off False Positives vs. False Negatives.',
            'Watch the amber dot glide along both the ROC Curve and Precision-Recall Curve simultaneously.',
            'Slide Class Balance toward 99/1 to see why ROC-AUC stays optimistic while PR-AUC reveals precision collapse.',
          ]}
        />

        <div className="p-3.5 border-b border-[#1F2937] space-y-3">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
            <BarChart2 className="w-3.5 h-3.5 text-cyan-400" />
            Threshold &amp; Distribution Controls
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-amber-300">Decision Threshold (τ)</span>
              <span className="font-mono text-amber-200 tabular-nums">{threshold.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={-4}
              max={4}
              step={0.05}
              value={threshold}
              onChange={(e) => onThresholdChange(Number(e.target.value))}
              className="w-full"
            />
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-300">Class Separation (d&apos;)</span>
              <span className="font-mono text-cyan-300 tabular-nums">{separation.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.2}
              max={4.0}
              step={0.05}
              value={separation}
              onChange={(e) => onSeparationChange(Number(e.target.value))}
              className="w-full"
            />
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-300">Positive Class Balance</span>
              <span className="font-mono text-rose-300 tabular-nums">
                {(posRatio * 100).toFixed(0)}% / {(100 - posRatio * 100).toFixed(0)}%
              </span>
            </div>
            <input
              type="range"
              min={0.01}
              max={0.5}
              step={0.01}
              value={posRatio}
              onChange={(e) => onPosRatioChange(Number(e.target.value))}
              className="w-full"
            />
          </div>
        </div>

        {/* Live Confusion Matrix */}
        <div className="p-3.5 border-b border-[#1F2937] space-y-2">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Confusion Matrix (N = 1,000)
          </div>
          <div className="grid grid-cols-2 gap-1.5 font-mono text-xs tabular-nums">
            <div className="p-2 rounded-lg bg-emerald-500/15 border border-emerald-500/35">
              <div className="text-[10px] text-emerald-300">TP (Hit)</div>
              <div className="text-sm font-bold text-white">{tpCount}</div>
            </div>
            <div className="p-2 rounded-lg bg-amber-500/15 border border-amber-500/35">
              <div className="text-[10px] text-amber-300">FP (False Alarm)</div>
              <div className="text-sm font-bold text-white">{fpCount}</div>
            </div>
            <div className="p-2 rounded-lg bg-rose-500/15 border border-rose-500/35">
              <div className="text-[10px] text-rose-300">FN (Miss)</div>
              <div className="text-sm font-bold text-white">{fnCount}</div>
            </div>
            <div className="p-2 rounded-lg bg-cyan-500/15 border border-cyan-500/35">
              <div className="text-[10px] text-cyan-300">TN (Correct Rej)</div>
              <div className="text-sm font-bold text-white">{tnCount}</div>
            </div>
          </div>
        </div>

        {/* Classification Metrics */}
        <div className="p-3.5 space-y-2 font-mono text-xs tabular-nums">
          <div className="flex justify-between p-2 rounded-lg bg-[#0D1320] border border-[#1F2937]">
            <span className="text-slate-400">Precision / Recall</span>
            <span className="text-cyan-300 font-semibold">
              {formatNum(currentMetrics.precision, 3)} / {formatNum(currentMetrics.recall, 3)}
            </span>
          </div>
          <div className="flex justify-between p-2 rounded-lg bg-[#0D1320] border border-[#1F2937]">
            <span className="text-slate-400">F1 Score / Accuracy</span>
            <span className="text-emerald-300 font-semibold">
              {formatNum(currentMetrics.f1, 3)} / {(currentMetrics.acc * 100).toFixed(1)}%
            </span>
          </div>
        </div>
      </aside>

      <div ref={containerRef} className="relative flex-1 h-full min-h-[340px] bg-[#090D16] overflow-hidden">
        <canvas
          ref={canvasRef}
          onMouseDown={(e) => {
            const r = e.currentTarget.getBoundingClientRect();
            if (e.clientY - r.top <= size.height * 0.48) {
              draggingThreshRef.current = true;
              updateThreshFromClientX(e.clientX, r);
            }
          }}
          onMouseMove={(e) => {
            if (draggingThreshRef.current) {
              updateThreshFromClientX(e.clientX, e.currentTarget.getBoundingClientRect());
            }
          }}
          onMouseUp={() => {
            draggingThreshRef.current = false;
          }}
          onMouseLeave={() => {
            draggingThreshRef.current = false;
          }}
          className="w-full h-full block cursor-ew-resize"
        />

        <div className="absolute top-3 right-3">
          <button
            type="button"
            onClick={() => {
              onThresholdChange(0);
              onSeparationChange(1.8);
              onPosRatioChange(0.5);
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
