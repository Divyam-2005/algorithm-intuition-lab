import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  BarChart3,
  Dice5,
  RotateCcw,
  Sparkles,
} from 'lucide-react';
import { reportLabMetrics } from '../challenges/challengeBus';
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
import type { CltPopId, DistId, ProbModeId } from '../utils/urlState';

export interface ProbabilityLabProps {
  fpsTarget: FpsTarget;
  isPlaying: boolean;
  speed: number;
  stepSignal: number;
  resetSignal: number;
  mode: ProbModeId;
  onModeChange: (m: ProbModeId) => void;
  dist: DistId;
  onDistChange: (d: DistId) => void;
  paramA: number;
  onParamAChange: (v: number) => void;
  paramB: number;
  onParamBChange: (v: number) => void;
  boundA: number;
  onBoundAChange: (v: number) => void;
  boundB: number;
  onBoundBChange: (v: number) => void;
  cltPop: CltPopId;
  onCltPopChange: (p: CltPopId) => void;
  cltSampleSize: number;
  onCltSampleSizeChange: (n: number) => void;
  onTelemetry: (t: TelemetrySnapshot) => void;
}

const DEFAULT_VP: Viewport2D = { centerX: 0.5, centerY: 0.25, scale: 95 };

function logGamma(z: number): number {
  const g = 7;
  const p = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028,
    771.32342877765313, -176.61502916214059, 12.507343278686905,
    -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
  ];
  if (z < 0.5) {
    return Math.log(Math.PI) - Math.log(Math.sin(Math.PI * z)) - logGamma(1 - z);
  }
  z -= 1;
  let x = p[0]!;
  for (let i = 1; i < g + 2; i++) x += p[i]! / (z + i);
  const t = z + g + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

function logFactorial(n: number): number {
  if (n <= 1) return 0;
  return logGamma(n + 1);
}

function evalDistributionPdf(dist: DistId, x: number, a: number, b: number): number {
  if (dist === 'normal') {
    const mu = a;
    const sigma = Math.max(0.1, b);
    const z = (x - mu) / sigma;
    return (1 / (sigma * Math.sqrt(2 * Math.PI))) * Math.exp(-0.5 * z * z);
  }
  if (dist === 'exponential') {
    const lam = Math.max(0.1, b);
    if (x < 0) return 0;
    return lam * Math.exp(-lam * x);
  }
  if (dist === 'beta') {
    const alpha = Math.max(0.2, a);
    const beta = Math.max(0.2, b);
    if (x <= 0 || x >= 1) return 0;
    const logB = logGamma(alpha) + logGamma(beta) - logGamma(alpha + beta);
    return Math.exp((alpha - 1) * Math.log(x) + (beta - 1) * Math.log(1 - x) - logB);
  }
  if (dist === 'chisq') {
    const k = Math.max(1, Math.round(b));
    if (x <= 0) return 0;
    const halfK = k * 0.5;
    const logVal =
      (halfK - 1) * Math.log(x) -
      x * 0.5 -
      halfK * Math.log(2) -
      logGamma(halfK);
    return Math.exp(logVal);
  }
  if (dist === 'binomial') {
    const n = clamp(Math.round(a), 1, 30);
    const p = clamp(b, 0.05, 0.95);
    const k = Math.round(x);
    if (k < 0 || k > n) return 0;
    const logC = logFactorial(n) - logFactorial(k) - logFactorial(n - k);
    return Math.exp(logC + k * Math.log(p) + (n - k) * Math.log(1 - p));
  }
  // poisson
  const lam = Math.max(0.2, b);
  const k = Math.round(x);
  if (k < 0 || k > 40) return 0;
  return Math.exp(k * Math.log(lam) - lam - logFactorial(k));
}

function samplePopulation(pop: CltPopId): number {
  if (pop === 'uniform') {
    return Math.random() * 4 - 2; // [-2, 2], mean 0, var = 16/12 = 1.333
  }
  if (pop === 'skewed') {
    // Shifted exponential(1) - 1 -> mean 0, std 1
    return -Math.log(Math.max(1e-7, 1 - Math.random())) - 1;
  }
  // bimodal: mixture of N(-1.2, 0.45^2) and N(1.2, 0.45^2) -> mean 0
  const u1 = Math.max(1e-7, Math.random());
  const u2 = Math.random();
  const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  return (Math.random() < 0.5 ? -1.2 : 1.2) + z * 0.45;
}

function getPopStats(pop: CltPopId): { mean: number; std: number } {
  if (pop === 'uniform') return { mean: 0, std: Math.sqrt(16 / 12) };
  if (pop === 'skewed') return { mean: 0, std: 1 };
  return { mean: 0, std: Math.sqrt(1.2 * 1.2 + 0.45 * 0.45) };
}

export const ProbabilityLab: React.FC<ProbabilityLabProps> = ({
  fpsTarget,
  isPlaying,
  speed,
  stepSignal,
  resetSignal,
  mode,
  onModeChange,
  dist,
  onDistChange,
  paramA,
  onParamAChange,
  paramB,
  onParamBChange,
  boundA,
  onBoundAChange,
  boundB,
  onBoundBChange,
  cltPop,
  onCltPopChange,
  cltSampleSize,
  onCltSampleSizeChange,
  onTelemetry,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const size = useHiDPICanvas(canvasRef);
  const spaceDown = useSpacePanKey();
  const { viewportRef, version: vpVersion, resetView, zoomAt, panByPixels, setViewport, bindTouchGestures } =
    useViewportPanZoom(DEFAULT_VP);

  const [showCdf, setShowCdf] = useState(true);

  // Bayes state
  const [priorMean, setPriorMean] = useState(-1.2);
  const [priorStd, setPriorStd] = useState(0.9);
  const [dataMean, setDataMean] = useState(1.1);
  const [dataCount, setDataCount] = useState(6);

  // CLT histogram bins on [-3.5, 3.5]
  const CLT_BINS = 42;
  const CLT_MIN = -3.5;
  const CLT_MAX = 3.5;
  const cltBinsRef = useRef<Float64Array>(new Float64Array(CLT_BINS));
  const cltTotalRef = useRef(0);
  const [cltTotalUi, setCltTotalUi] = useState(0);

  const resetClt = useCallback(() => {
    cltBinsRef.current.fill(0);
    cltTotalRef.current = 0;
    setCltTotalUi(0);
  }, []);

  useEffect(() => {
    resetClt();
  }, [cltPop, cltSampleSize, resetClt]);

  useEffect(() => {
    if (mode === 'pdf') {
      if (dist === 'binomial' || dist === 'poisson') {
        setViewport({ centerX: 5, centerY: 0.15, scale: 45 });
      } else if (dist === 'beta') {
        setViewport({ centerX: 0.5, centerY: 1.0, scale: 240 });
      } else if (dist === 'chisq') {
        setViewport({ centerX: 4.5, centerY: 0.15, scale: 55 });
      } else {
        setViewport({ centerX: 0.5, centerY: 0.25, scale: 95 });
      }
    } else if (mode === 'bayes') {
      setViewport({ centerX: 0, centerY: 0.45, scale: 110 });
    } else {
      setViewport({ centerX: 0, centerY: 0.45, scale: 105 });
    }
  }, [mode, dist, setViewport]);

  const lastResetRef = useRef(resetSignal);
  useEffect(() => {
    if (resetSignal !== lastResetRef.current) {
      lastResetRef.current = resetSignal;
      resetClt();
      resetView();
    }
  }, [resetSignal, resetClt, resetView]);

  // Preset reasonable parameters when switching distribution
  const handleDistSwitch = (d: DistId) => {
    onDistChange(d);
    if (d === 'normal') {
      onParamAChange(0);
      onParamBChange(1);
      onBoundAChange(-1);
      onBoundBChange(1.5);
    } else if (d === 'binomial') {
      onParamAChange(12);
      onParamBChange(0.5);
      onBoundAChange(4);
      onBoundBChange(8);
    } else if (d === 'poisson') {
      onParamAChange(1);
      onParamBChange(5);
      onBoundAChange(3);
      onBoundBChange(7);
    } else if (d === 'exponential') {
      onParamAChange(0);
      onParamBChange(1.2);
      onBoundAChange(0.2);
      onBoundBChange(2.0);
    } else if (d === 'beta') {
      onParamAChange(2.5);
      onParamBChange(5.0);
      onBoundAChange(0.15);
      onBoundBChange(0.55);
    } else if (d === 'chisq') {
      onParamAChange(0);
      onParamBChange(4);
      onBoundAChange(1.5);
      onBoundBChange(6.5);
    }
  };

  // CLT fixed-timestep sampling
  const cltAccumRef = useRef(0);
  const lastUiRef = useRef(0);
  const drawCltBatch = useCallback(
    (count: number) => {
      for (let s = 0; s < count; s++) {
        let sum = 0;
        for (let i = 0; i < cltSampleSize; i++) {
          sum += samplePopulation(cltPop);
        }
        const mean = sum / cltSampleSize;
        const idx = Math.floor(((mean - CLT_MIN) / (CLT_MAX - CLT_MIN)) * CLT_BINS);
        if (idx >= 0 && idx < CLT_BINS) {
          cltBinsRef.current[idx]! += 1;
        }
        cltTotalRef.current += 1;
      }
    },
    [cltPop, cltSampleSize]
  );

  const handleFixedStep = useCallback(
    (dt: number) => {
      if (mode !== 'clt') return;
      cltAccumRef.current += dt * 45;
      if (cltAccumRef.current >= 1) {
        const batch = Math.min(25, Math.floor(cltAccumRef.current));
        cltAccumRef.current -= batch;
        drawCltBatch(batch);
        const now = performance.now();
        if (now - lastUiRef.current > 120) {
          lastUiRef.current = now;
          setCltTotalUi(cltTotalRef.current);
        }
      }
    },
    [mode, drawCltBatch]
  );

  // Probability integral P(a <= X <= b) for PDF mode
  const integralProb = useMemo(() => {
    const lo = Math.min(boundA, boundB);
    const hi = Math.max(boundA, boundB);
    if (dist === 'binomial' || dist === 'poisson') {
      let s = 0;
      const kMin = Math.ceil(lo - 1e-6);
      const kMax = Math.floor(hi + 1e-6);
      for (let k = kMin; k <= kMax; k++) {
        s += evalDistributionPdf(dist, k, paramA, paramB);
      }
      return clamp(s, 0, 1);
    }
    const steps = 160;
    const h = (hi - lo) / steps;
    if (h <= 0) return 0;
    let sum = 0;
    for (let i = 0; i <= steps; i++) {
      const x = lo + i * h;
      const y = evalDistributionPdf(dist, x, paramA, paramB);
      const w = i === 0 || i === steps ? 1 : i % 2 === 1 ? 4 : 2;
      sum += w * y;
    }
    return clamp((h / 3) * sum, 0, 1);
  }, [dist, paramA, paramB, boundA, boundB]);

  // Bayes analytical conjugate posterior (Normal prior + Normal likelihood with known sigma=1)
  const bayesParams = useMemo(() => {
    const var0 = priorStd * priorStd;
    const varLik = 1.0 / Math.max(1, dataCount);
    const postVar = 1 / (1 / var0 + 1 / varLik);
    const postMean = postVar * (priorMean / var0 + dataMean / varLik);
    const postStd = Math.sqrt(postVar);
    return { postMean, postStd, likStd: Math.sqrt(varLik) };
  }, [priorMean, priorStd, dataMean, dataCount]);

  useEffect(() => {
    reportLabMetrics(10, {
      mode,
      dist,
      integralProb,
      postMean: bayesParams.postMean,
      postStd: bayesParams.postStd,
      cltSampleSize,
      cltDraws: cltTotalUi,
    });
  }, [mode, dist, integralProb, bayesParams.postMean, bayesParams.postStd, cltSampleSize, cltTotalUi]);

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

    // ---------------------------------------------------------
    // SUB-MODE 1: PDF & CDF EXPLORER
    // ---------------------------------------------------------
    if (mode === 'pdf') {
      const lo = Math.min(boundA, boundB);
      const hi = Math.max(boundA, boundB);
      const isDiscrete = dist === 'binomial' || dist === 'poisson';

      if (isDiscrete) {
        const maxK = dist === 'binomial' ? clamp(Math.round(paramA), 1, 30) : 25;
        for (let k = 0; k <= maxK; k++) {
          const pk = evalDistributionPdf(dist, k, paramA, paramB);
          const inRange = k >= lo - 1e-4 && k <= hi + 1e-4;
          const spTop = worldToScreen(k, pk, vp, width, height);
          const barW = Math.max(8, vp.scale * 0.55);
          ctx.fillStyle = inRange ? 'rgba(34, 211, 238, 0.55)' : 'rgba(148, 163, 184, 0.2)';
          ctx.strokeStyle = inRange ? '#22d3ee' : '#64748b';
          ctx.lineWidth = 1.4;
          ctx.beginPath();
          ctx.rect(spTop.sx - barW * 0.5, spTop.sy, barW, originY - spTop.sy);
          ctx.fill();
          ctx.stroke();
        }
      } else {
        // Shaded integral area
        const sLo = Math.max(0, worldToScreen(lo, 0, vp, width, height).sx);
        const sHi = Math.min(width, worldToScreen(hi, 0, vp, width, height).sx);
        if (sHi > sLo) {
          ctx.save();
          ctx.beginPath();
          ctx.moveTo(sLo, originY);
          for (let sx = sLo; sx <= sHi; sx += 2) {
            const { wx } = screenToWorld(sx, 0, vp, width, height);
            const wy = evalDistributionPdf(dist, wx, paramA, paramB);
            const sp = worldToScreen(wx, wy, vp, width, height);
            ctx.lineTo(sx, sp.sy);
          }
          ctx.lineTo(sHi, originY);
          ctx.closePath();
          ctx.fillStyle = 'rgba(34, 211, 238, 0.24)';
          ctx.fill();
          ctx.restore();
        }

        // PDF Curve
        ctx.save();
        ctx.strokeStyle = '#22d3ee';
        ctx.lineWidth = 2.4;
        ctx.shadowColor = '#22d3ee';
        ctx.shadowBlur = 7;
        ctx.beginPath();
        let pen = false;
        for (let sx = 0; sx <= width; sx += 2) {
          const { wx } = screenToWorld(sx, 0, vp, width, height);
          const wy = evalDistributionPdf(dist, wx, paramA, paramB);
          if (!Number.isFinite(wy)) {
            pen = false;
            continue;
          }
          const sp = worldToScreen(wx, wy, vp, width, height);
          if (!pen) {
            ctx.moveTo(sp.sx, sp.sy);
            pen = true;
          } else {
            ctx.lineTo(sp.sx, sp.sy);
          }
        }
        ctx.stroke();
        ctx.restore();

        // Optional CDF Overlay
        if (showCdf) {
          ctx.save();
          ctx.strokeStyle = '#fbbf24';
          ctx.lineWidth = 1.6;
          ctx.setLineDash([5, 4]);
          ctx.beginPath();
          let cdf = 0;
          let prevWx = screenToWorld(0, 0, vp, width, height).wx;
          for (let sx = 0; sx <= width; sx += 3) {
            const { wx } = screenToWorld(sx, 0, vp, width, height);
            const dx = Math.max(0, wx - prevWx);
            cdf = clamp(cdf + evalDistributionPdf(dist, wx, paramA, paramB) * dx, 0, 1);
            prevWx = wx;
            const sp = worldToScreen(wx, cdf * 0.5, vp, width, height);
            if (sx === 0) ctx.moveTo(sp.sx, sp.sy);
            else ctx.lineTo(sp.sx, sp.sy);
          }
          ctx.stroke();
          ctx.restore();
        }
      }

      // Draggable bound handles a, b
      for (const [lbl, bx] of [
        ['a', boundA],
        ['b', boundB],
      ] as const) {
        const sp = worldToScreen(bx, 0, vp, width, height);
        const yMarker = clamp(originY, 18, height - 18);
        ctx.save();
        ctx.strokeStyle = 'rgba(245, 158, 11, 0.7)';
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(sp.sx, yMarker);
        ctx.lineTo(sp.sx, 16);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = '#f59e0b';
        ctx.beginPath();
        ctx.arc(sp.sx, yMarker, 6.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.font = 'bold 11px ui-monospace, monospace';
        ctx.fillStyle = '#fcd34d';
        ctx.textAlign = 'center';
        ctx.fillText(`${lbl}=${bx.toFixed(2)}`, sp.sx, yMarker - 12);
        ctx.restore();
      }
    }

    // ---------------------------------------------------------
    // SUB-MODE 2: BAYES' THEOREM (PRIOR x LIKELIHOOD -> POSTERIOR)
    // ---------------------------------------------------------
    if (mode === 'bayes') {
      const drawNormal = (
        mu: number,
        sd: number,
        color: string,
        lw: number,
        dashed: boolean,
        fillAlpha = 0
      ) => {
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = lw;
        if (dashed) ctx.setLineDash([5, 4]);
        ctx.beginPath();
        for (let sx = 0; sx <= width; sx += 2) {
          const { wx } = screenToWorld(sx, 0, vp, width, height);
          const y = evalDistributionPdf('normal', wx, mu, sd);
          const sp = worldToScreen(wx, y, vp, width, height);
          if (sx === 0) ctx.moveTo(sp.sx, sp.sy);
          else ctx.lineTo(sp.sx, sp.sy);
        }
        ctx.stroke();
        if (fillAlpha > 0) {
          ctx.lineTo(width, originY);
          ctx.lineTo(0, originY);
          ctx.closePath();
          ctx.fillStyle = `rgba(52, 211, 153, ${fillAlpha})`;
          ctx.fill();
        }
        ctx.restore();
      };

      drawNormal(priorMean, priorStd, theme.curvePrimary, 2.0, true, 0);
      drawNormal(dataMean, bayesParams.likStd, theme.curveTertiary, 2.0, true, 0);
      drawNormal(bayesParams.postMean, bayesParams.postStd, theme.curveSecondary, 2.8, false, 0.22);
    }

    // ---------------------------------------------------------
    // SUB-MODE 3: CENTRAL LIMIT THEOREM (CLT) RACE
    // ---------------------------------------------------------
    if (mode === 'clt') {
      const bins = cltBinsRef.current;
      const total = Math.max(1, cltTotalRef.current);
      const binW = (CLT_MAX - CLT_MIN) / CLT_BINS;

      // Histogram bars normalized to probability density
      for (let i = 0; i < CLT_BINS; i++) {
        const density = bins[i]! / (total * binW);
        const x0 = CLT_MIN + i * binW;
        const x1 = x0 + binW;
        const sp0 = worldToScreen(x0, density, vp, width, height);
        const sp1 = worldToScreen(x1, 0, vp, width, height);
        const barH = Math.max(0, originY - sp0.sy);
        ctx.fillStyle = 'rgba(34, 211, 238, 0.42)';
        ctx.strokeStyle = 'rgba(103, 232, 249, 0.7)';
        ctx.lineWidth = 1;
        ctx.fillRect(sp0.sx, sp0.sy, Math.max(1, sp1.sx - sp0.sx - 1), barH);
        ctx.strokeRect(sp0.sx, sp0.sy, Math.max(1, sp1.sx - sp0.sx - 1), barH);
      }

      // Theoretical CLT Normal curve N(mu, sigma^2 / n)
      const popStats = getPopStats(cltPop);
      const cltStd = popStats.std / Math.sqrt(Math.max(1, cltSampleSize));
      ctx.save();
      ctx.strokeStyle = theme.curveTertiary;
      ctx.lineWidth = 2.4;
      ctx.shadowColor = theme.curveTertiary;
      ctx.shadowBlur = theme.isLight ? 0 : 7;
      ctx.beginPath();
      for (let sx = 0; sx <= width; sx += 2) {
        const { wx } = screenToWorld(sx, 0, vp, width, height);
        const wy = evalDistributionPdf('normal', wx, popStats.mean, cltStd);
        const sp = worldToScreen(wx, wy, vp, width, height);
        if (sx === 0) ctx.moveTo(sp.sx, sp.sy);
        else ctx.lineTo(sp.sx, sp.sy);
      }
      ctx.stroke();
      ctx.restore();
    }

    ctx.restore();
  }, [
    size,
    viewportRef,
    vpVersion,
    mode,
    dist,
    paramA,
    paramB,
    boundA,
    boundB,
    showCdf,
    priorMean,
    priorStd,
    dataMean,
    bayesParams,
    cltPop,
    cltSampleSize,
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

  const lastStepRef = useRef(stepSignal);
  useEffect(() => {
    if (stepSignal !== lastStepRef.current) {
      lastStepRef.current = stepSignal;
      if (mode === 'clt') {
        drawCltBatch(25);
        setCltTotalUi(cltTotalRef.current);
      }
      stepOnce();
    }
  }, [stepSignal, mode, drawCltBatch, stepOnce]);

  const dragRef = useRef<'none' | 'boundA' | 'boundB' | 'pan'>('none');
  const lastMouseRef = useRef({ x: 0, y: 0 });

  return (
    <div className="flex flex-col lg:flex-row w-full h-full overflow-hidden bg-[#090D16]">
      <aside className="w-full lg:w-[360px] shrink-0 bg-[#111827] border-b lg:border-b-0 lg:border-r border-[#1F2937] flex flex-col max-h-[46vh] lg:max-h-full overflow-y-auto">
        {/* Sub-mode tabs */}
        <div className="p-3.5 border-b border-[#1F2937] space-y-2.5">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
            <Dice5 className="w-3.5 h-3.5 text-cyan-400" />
            Probability Lab Mode
          </div>
          <div className="grid grid-cols-3 gap-1.5">
            {([
              { id: 'pdf', label: 'PDF / CDF' },
              { id: 'bayes', label: "Bayes' Rule" },
              { id: 'clt', label: 'CLT Race' },
            ] as Array<{ id: ProbModeId; label: string }>).map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => onModeChange(m.id)}
                className={`py-1.5 rounded-lg text-xs font-medium border ${
                  mode === m.id
                    ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                    : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>
        </div>

        {/* Mode 1: PDF / CDF Controls */}
        {mode === 'pdf' && (
          <div className="p-3.5 space-y-3">
            <div className="grid grid-cols-3 gap-1.5">
              {([
                { id: 'normal', label: 'Normal' },
                { id: 'binomial', label: 'Binomial' },
                { id: 'poisson', label: 'Poisson' },
                { id: 'exponential', label: 'Expon' },
                { id: 'beta', label: 'Beta' },
                { id: 'chisq', label: 'Chi-Sq' },
              ] as Array<{ id: DistId; label: string }>).map((d) => (
                <button
                  key={d.id}
                  type="button"
                  onClick={() => handleDistSwitch(d.id)}
                  className={`py-1 rounded-md text-[11px] font-medium border ${
                    dist === d.id
                      ? 'bg-cyan-500/15 text-cyan-300 border-cyan-500/45'
                      : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                  }`}
                >
                  {d.label}
                </button>
              ))}
            </div>

            {(dist === 'normal' || dist === 'binomial' || dist === 'beta') && (
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-300">
                    {dist === 'normal' ? 'Mean (μ)' : dist === 'binomial' ? 'Trials (n)' : 'Alpha (α)'}
                  </span>
                  <span className="font-mono text-cyan-300 tabular-nums">
                    {dist === 'binomial' ? Math.round(paramA) : paramA.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={dist === 'normal' ? -4 : dist === 'binomial' ? 2 : 0.2}
                  max={dist === 'normal' ? 4 : dist === 'binomial' ? 30 : 10}
                  step={dist === 'binomial' ? 1 : 0.1}
                  value={paramA}
                  onChange={(e) => onParamAChange(Number(e.target.value))}
                  className="w-full"
                />
              </div>
            )}

            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-slate-300">
                  {dist === 'normal'
                    ? 'Std Dev (σ)'
                    : dist === 'binomial'
                    ? 'Prob (p)'
                    : dist === 'beta'
                    ? 'Beta (β)'
                    : dist === 'chisq'
                    ? 'Degrees of Freedom (k)'
                    : 'Rate (λ)'}
                </span>
                <span className="font-mono text-cyan-300 tabular-nums">
                  {dist === 'chisq' ? Math.round(paramB) : paramB.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={dist === 'binomial' ? 0.05 : dist === 'chisq' ? 1 : 0.2}
                max={dist === 'binomial' ? 0.95 : dist === 'chisq' ? 16 : 10}
                step={dist === 'chisq' ? 1 : dist === 'binomial' ? 0.02 : 0.1}
                value={paramB}
                onChange={(e) => onParamBChange(Number(e.target.value))}
                className="w-full"
              />
            </div>

            <label className="inline-flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
              <input
                type="checkbox"
                checked={showCdf}
                onChange={(e) => setShowCdf(e.target.checked)}
                className="rounded border-slate-600 bg-slate-800 text-amber-500"
              />
              Overlay CDF F(x) (scaled 0.5×)
            </label>

            <div className="p-3 rounded-xl bg-[#0D1320] border border-[#1F2937] space-y-1">
              <div className="flex justify-between text-xs font-mono tabular-nums">
                <span className="text-amber-300">
                  Interval [{Math.min(boundA, boundB).toFixed(2)}, {Math.max(boundA, boundB).toFixed(2)}]
                </span>
                <span className="text-cyan-300 font-bold">
                  P = {(integralProb * 100).toFixed(2)}%
                </span>
              </div>
              <p className="text-[10px] text-slate-400">
                Drag amber handles on the x-axis to integrate probability mass.
              </p>
            </div>
          </div>
        )}

        {/* Mode 2: Bayes' Theorem Controls */}
        {mode === 'bayes' && (
          <div className="p-3.5 space-y-3">
            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-cyan-300">Prior Mean (μ₀)</span>
                <span className="font-mono text-slate-200 tabular-nums">{priorMean.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={-3}
                max={3}
                step={0.1}
                value={priorMean}
                onChange={(e) => setPriorMean(Number(e.target.value))}
                className="w-full"
              />
            </div>
            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-cyan-300">Prior Uncertainty (σ₀)</span>
                <span className="font-mono text-slate-200 tabular-nums">{priorStd.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.2}
                max={2.5}
                step={0.05}
                value={priorStd}
                onChange={(e) => setPriorStd(Number(e.target.value))}
                className="w-full"
              />
            </div>
            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-amber-300">Observed Sample Mean (x̄)</span>
                <span className="font-mono text-slate-200 tabular-nums">{dataMean.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={-3}
                max={3}
                step={0.1}
                value={dataMean}
                onChange={(e) => setDataMean(Number(e.target.value))}
                className="w-full"
              />
            </div>
            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-amber-300">Observations (N)</span>
                <span className="font-mono text-slate-200 tabular-nums">{dataCount}</span>
              </div>
              <input
                type="range"
                min={1}
                max={30}
                step={1}
                value={dataCount}
                onChange={(e) => setDataCount(Number(e.target.value))}
                className="w-full"
              />
            </div>
            <div className="p-2.5 rounded-lg bg-[#0D1320] border border-[#1F2937] space-y-1 text-xs font-mono tabular-nums">
              <div className="text-emerald-300 font-semibold">
                Posterior μₙ = {formatNum(bayesParams.postMean, 3)}, σₙ ={' '}
                {formatNum(bayesParams.postStd, 3)}
              </div>
              <div className="text-[10px] text-slate-400">
                Cyan = Prior &bull; Amber = Likelihood &bull; Emerald = Posterior
              </div>
            </div>
          </div>
        )}

        {/* Mode 3: CLT Controls */}
        {mode === 'clt' && (
          <div className="p-3.5 space-y-3">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
              <BarChart3 className="w-3.5 h-3.5 text-cyan-400" />
              Population Distribution
            </div>
            <div className="grid grid-cols-3 gap-1.5">
              {([
                { id: 'uniform', label: 'Uniform' },
                { id: 'skewed', label: 'Skewed' },
                { id: 'bimodal', label: 'Bimodal' },
              ] as Array<{ id: CltPopId; label: string }>).map((p) => (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => onCltPopChange(p.id)}
                  className={`py-1.5 rounded-lg text-xs font-medium border ${
                    cltPop === p.id
                      ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/45'
                      : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                  }`}
                >
                  {p.label}
                </button>
              ))}
            </div>

            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-slate-300">Sample Size per Mean (n)</span>
                <span className="font-mono text-cyan-300 tabular-nums">{cltSampleSize}</span>
              </div>
              <input
                type="range"
                min={1}
                max={50}
                step={1}
                value={cltSampleSize}
                onChange={(e) => onCltSampleSizeChange(Number(e.target.value))}
                className="w-full"
              />
            </div>

            <div className="p-2.5 rounded-lg bg-[#0D1320] border border-[#1F2937] flex items-center justify-between text-xs font-mono tabular-nums">
              <span className="text-slate-400">Sample Means Drawn</span>
              <span className="text-cyan-300 font-semibold">{cltTotalUi.toLocaleString()}</span>
            </div>

            <button
              type="button"
              onClick={resetClt}
              className="w-full inline-flex items-center justify-center gap-1.5 py-1.5 rounded-lg bg-[#0D1320] hover:bg-[#192338] border border-[#263246] text-xs text-slate-200"
            >
              <Sparkles className="w-3.5 h-3.5 text-amber-400" />
              Clear &amp; Restart Sampling
            </button>
          </div>
        )}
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
            if (mode === 'pdf') {
              const vp = viewportRef.current;
              const yM = clamp(worldToScreen(0, 0, vp, size.width, size.height).sy, 18, size.height - 18);
              const ax = worldToScreen(boundA, 0, vp, size.width, size.height).sx;
              const bx = worldToScreen(boundB, 0, vp, size.width, size.height).sx;
              if (Math.hypot(sx - ax, sy - yM) < 18) {
                dragRef.current = 'boundA';
                return;
              }
              if (Math.hypot(sx - bx, sy - yM) < 18) {
                dragRef.current = 'boundB';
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
            if (dragRef.current === 'boundA') {
              const { wx } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
              onBoundAChange(Number(clamp(wx, -10, 20).toFixed(2)));
            } else if (dragRef.current === 'boundB') {
              const { wx } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
              onBoundBChange(Number(clamp(wx, -10, 20).toFixed(2)));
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
              if (mode === 'pdf') {
                const vp = viewportRef.current;
                const yM = clamp(worldToScreen(0, 0, vp, size.width, size.height).sy, 18, size.height - 18);
                const ax = worldToScreen(boundA, 0, vp, size.width, size.height).sx;
                const bx = worldToScreen(boundB, 0, vp, size.width, size.height).sx;
                if (Math.hypot(sx - ax, sy - yM) < hitRadius) {
                  dragRef.current = 'boundA';
                  return true;
                }
                if (Math.hypot(sx - bx, sy - yM) < hitRadius) {
                  dragRef.current = 'boundB';
                  return true;
                }
              }
              return false;
            },
            onMove: (sx, sy) => {
              if (dragRef.current === 'boundA') {
                const { wx } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
                onBoundAChange(Number(clamp(wx, -10, 20).toFixed(2)));
              } else if (dragRef.current === 'boundB') {
                const { wx } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
                onBoundBChange(Number(clamp(wx, -10, 20).toFixed(2)));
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
