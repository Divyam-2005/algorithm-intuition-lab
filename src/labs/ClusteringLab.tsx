import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Layers,
  Move,
  PlusCircle,
  RefreshCw,
  RotateCcw,
  StepForward,
  Zap,
} from 'lucide-react';
import { reportLabMetrics } from '../challenges/challengeBus';
import {
  DataImportModal,
  SidebarDataImportBar,
  useLabImportModalState,
  type DataImportApplyPayload,
} from '../components/DataImportModal';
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
import type { CluAlgoId, CluPresetId } from '../utils/urlState';

export interface ClusteringLabProps {
  fpsTarget: FpsTarget;
  isPlaying: boolean;
  speed: number;
  stepSignal: number;
  resetSignal: number;
  algo: CluAlgoId;
  onAlgoChange: (a: CluAlgoId) => void;
  k: number;
  onKChange: (k: number) => void;
  preset: CluPresetId;
  onPresetChange: (p: CluPresetId) => void;
  onTelemetry: (t: TelemetrySnapshot) => void;
}

interface ClusterPoint {
  x: number;
  y: number;
  assign: number;
  resp: number[]; // soft GMM responsibilities
}

interface GmmComponent {
  mx: number;
  my: number;
  sxx: number;
  sxy: number;
  syy: number;
  pi: number;
}

const CLUSTER_COLORS: Array<[number, number, number]> = [
  [34, 211, 238], // cyan
  [251, 113, 133], // rose
  [52, 211, 153], // emerald
  [251, 191, 36], // amber
  [167, 139, 250], // violet
  [56, 189, 248], // sky
  [244, 114, 182], // pink
];

const CLUSTER_HEX = CLUSTER_COLORS.map(([r, g, b]) => `rgb(${r},${g},${b})`);
const DEFAULT_VP: Viewport2D = { centerX: 0, centerY: 0, scale: 82 };

function gaussRand(): number {
  const u1 = Math.max(1e-7, Math.random());
  const u2 = Math.random();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function generateClusterPreset(preset: CluPresetId): Array<{ x: number; y: number }> {
  const pts: Array<{ x: number; y: number }> = [];
  if (preset === 'blobs') {
    const centers = [
      [-1.9, 1.3],
      [1.8, 1.5],
      [0.1, -1.7],
    ];
    for (let i = 0; i < 135; i++) {
      const c = centers[i % centers.length]!;
      pts.push({ x: c[0]! + gaussRand() * 0.45, y: c[1]! + gaussRand() * 0.45 });
    }
  } else if (preset === 'anisotropic') {
    const specs = [
      { cx: -1.5, cy: 1.0, sx: 1.1, sy: 0.22, ang: 0.6 },
      { cx: 1.4, cy: 0.8, sx: 1.0, sy: 0.25, ang: -0.75 },
      { cx: 0.0, cy: -1.6, sx: 1.3, sy: 0.24, ang: 0.12 },
    ];
    for (let i = 0; i < 150; i++) {
      const s = specs[i % specs.length]!;
      const u = gaussRand() * s.sx;
      const v = gaussRand() * s.sy;
      const ca = Math.cos(s.ang);
      const sa = Math.sin(s.ang);
      pts.push({ x: s.cx + u * ca - v * sa, y: s.cy + u * sa + v * ca });
    }
  } else if (preset === 'rings') {
    // Unequal variance clusters
    const specs = [
      { cx: -1.8, cy: -0.2, sd: 0.28, n: 45 },
      { cx: 1.4, cy: 1.2, sd: 0.95, n: 65 },
      { cx: 0.7, cy: -1.6, sd: 0.42, n: 40 },
    ];
    for (const s of specs) {
      for (let i = 0; i < s.n; i++) {
        pts.push({ x: s.cx + gaussRand() * s.sd, y: s.cy + gaussRand() * s.sd });
      }
    }
  } else {
    // Overlapping clusters
    const centers = [
      [-0.85, 0.55],
      [0.85, 0.55],
      [0.0, -0.75],
    ];
    for (let i = 0; i < 150; i++) {
      const c = centers[i % centers.length]!;
      pts.push({ x: c[0]! + gaussRand() * 0.78, y: c[1]! + gaussRand() * 0.78 });
    }
  }
  return pts;
}

function initComponents(rawPts: Array<{ x: number; y: number }>, k: number): GmmComponent[] {
  const comps: GmmComponent[] = [];
  for (let c = 0; c < k; c++) {
    let mx = Math.cos((c / k) * Math.PI * 2) * 1.4;
    let my = Math.sin((c / k) * Math.PI * 2) * 1.4;
    if (rawPts.length > 0) {
      const pick = rawPts[Math.floor(((c + 0.5) / k) * rawPts.length) % rawPts.length]!;
      mx = pick.x + (Math.random() - 0.5) * 0.3;
      my = pick.y + (Math.random() - 0.5) * 0.3;
    }
    comps.push({
      mx,
      my,
      sxx: 0.65,
      sxy: 0,
      syy: 0.65,
      pi: 1 / k,
    });
  }
  return comps;
}

function gaussianPdf2D(x: number, y: number, c: GmmComponent): number {
  const sxx = Math.max(1e-3, c.sxx);
  const syy = Math.max(1e-3, c.syy);
  const maxCov = Math.sqrt(sxx * syy) * 0.96;
  const sxy = clamp(c.sxy, -maxCov, maxCov);
  const det = Math.max(1e-5, sxx * syy - sxy * sxy);
  const dx = x - c.mx;
  const dy = y - c.my;
  const inv00 = syy / det;
  const inv01 = -sxy / det;
  const inv11 = sxx / det;
  const quad = dx * dx * inv00 + 2 * dx * dy * inv01 + dy * dy * inv11;
  return (1 / (2 * Math.PI * Math.sqrt(det))) * Math.exp(-0.5 * clamp(quad, 0, 80));
}

function computeElbowCurve(pts: ClusterPoint[]): number[] {
  if (pts.length === 0) return [0, 0, 0, 0, 0, 0, 0];
  const inertias: number[] = [];
  for (let k = 1; k <= 7; k++) {
    // Quick deterministic k-means++ style seed + 12 Lloyd iterations
    const centroids: Array<{ x: number; y: number }> = [];
    for (let c = 0; c < k; c++) {
      const p = pts[Math.floor((c / k) * pts.length) % pts.length]!;
      centroids.push({ x: p.x, y: p.y });
    }
    const assign = new Int32Array(pts.length);
    for (let it = 0; it < 12; it++) {
      for (let i = 0; i < pts.length; i++) {
        let best = 0;
        let bestD = Infinity;
        for (let c = 0; c < k; c++) {
          const d = (pts[i]!.x - centroids[c]!.x) ** 2 + (pts[i]!.y - centroids[c]!.y) ** 2;
          if (d < bestD) {
            bestD = d;
            best = c;
          }
        }
        assign[i] = best;
      }
      const sx = new Float64Array(k);
      const sy = new Float64Array(k);
      const cnt = new Int32Array(k);
      for (let i = 0; i < pts.length; i++) {
        const a = assign[i]!;
        sx[a]! += pts[i]!.x;
        sy[a]! += pts[i]!.y;
        cnt[a]! += 1;
      }
      for (let c = 0; c < k; c++) {
        if (cnt[c]! > 0) {
          centroids[c]!.x = sx[c]! / cnt[c]!;
          centroids[c]!.y = sy[c]! / cnt[c]!;
        }
      }
    }
    let inertia = 0;
    for (let i = 0; i < pts.length; i++) {
      const c = centroids[assign[i]!]!;
      inertia += (pts[i]!.x - c.x) ** 2 + (pts[i]!.y - c.y) ** 2;
    }
    inertias.push(inertia);
  }
  return inertias;
}

export const ClusteringLab: React.FC<ClusteringLabProps> = ({
  fpsTarget,
  isPlaying,
  speed,
  stepSignal,
  resetSignal,
  algo,
  onAlgoChange,
  k,
  onKChange,
  preset,
  onPresetChange,
  onTelemetry,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const elbowCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenKeyRef = useRef<string>('');

  const size = useHiDPICanvas(canvasRef);
  const spaceDown = useSpacePanKey();
  const { viewportRef, version: vpVersion, resetView, zoomAt, panByPixels, bindTouchGestures } =
    useViewportPanZoom(DEFAULT_VP);

  const [toolMode, setToolMode] = useState<'add' | 'pan'>('add');
  const [autoConverging, setAutoConverging] = useState(false);

  const pointsRef = useRef<ClusterPoint[]>([]);
  const compsRef = useRef<GmmComponent[]>([]);
  const phaseRef = useRef<'E' | 'M'>('E');
  const iterRef = useRef(0);
  const modelVersionRef = useRef(1);

  const [stats, setStats] = useState<{
    iter: number;
    nextPhase: 'E' | 'M';
    metric: number;
    converged: boolean;
    dataVer: number;
  }>({
    iter: 0,
    nextPhase: 'E',
    metric: 0,
    converged: false,
    dataVer: 1,
  });

  // Compute E-step (assign points or compute responsibilities)
  const runEStep = useCallback((curAlgo: CluAlgoId, curK: number): number => {
    const pts = pointsRef.current;
    const comps = compsRef.current;
    if (pts.length === 0 || comps.length === 0) return 0;

    if (curAlgo === 'kmeans') {
      let inertia = 0;
      for (let i = 0; i < pts.length; i++) {
        const p = pts[i]!;
        let best = 0;
        let bestD = Infinity;
        for (let c = 0; c < curK; c++) {
          const cmp = comps[c]!;
          const d = (p.x - cmp.mx) ** 2 + (p.y - cmp.my) ** 2;
          if (d < bestD) {
            bestD = d;
            best = c;
          }
        }
        p.assign = best;
        p.resp = Array.from({ length: curK }, (_, idx) => (idx === best ? 1 : 0));
        inertia += bestD;
      }
      phaseRef.current = 'M';
      modelVersionRef.current += 1;
      return inertia;
    }

    // GMM E-step
    let logLik = 0;
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i]!;
      const numer = new Array<number>(curK);
      let sum = 0;
      for (let c = 0; c < curK; c++) {
        const cmp = comps[c]!;
        const v = Math.max(1e-12, cmp.pi * gaussianPdf2D(p.x, p.y, cmp));
        numer[c] = v;
        sum += v;
      }
      logLik += Math.log(Math.max(1e-12, sum));
      let best = 0;
      let bestR = -1;
      for (let c = 0; c < curK; c++) {
        const r = numer[c]! / sum;
        numer[c] = r;
        if (r > bestR) {
          bestR = r;
          best = c;
        }
      }
      p.resp = numer;
      p.assign = best;
    }
    phaseRef.current = 'M';
    modelVersionRef.current += 1;
    return logLik;
  }, []);

  // Compute M-step (update centroids or GMM parameters)
  const runMStep = useCallback((curAlgo: CluAlgoId, curK: number): { delta: number; metric: number } => {
    const pts = pointsRef.current;
    const comps = compsRef.current;
    if (pts.length === 0 || comps.length === 0) return { delta: 0, metric: 0 };

    let maxShift = 0;

    if (curAlgo === 'kmeans') {
      const sx = new Float64Array(curK);
      const sy = new Float64Array(curK);
      const cnt = new Int32Array(curK);
      for (let i = 0; i < pts.length; i++) {
        const p = pts[i]!;
        const a = clamp(p.assign, 0, curK - 1);
        sx[a]! += p.x;
        sy[a]! += p.y;
        cnt[a]! += 1;
      }
      for (let c = 0; c < curK; c++) {
        if (cnt[c]! > 0) {
          const nx = sx[c]! / cnt[c]!;
          const ny = sy[c]! / cnt[c]!;
          maxShift = Math.max(maxShift, Math.hypot(nx - comps[c]!.mx, ny - comps[c]!.my));
          comps[c]!.mx = nx;
          comps[c]!.my = ny;
        }
      }
      let inertia = 0;
      for (let i = 0; i < pts.length; i++) {
        const p = pts[i]!;
        const cmp = comps[clamp(p.assign, 0, curK - 1)]!;
        inertia += (p.x - cmp.mx) ** 2 + (p.y - cmp.my) ** 2;
      }
      iterRef.current += 1;
      phaseRef.current = 'E';
      modelVersionRef.current += 1;
      offscreenKeyRef.current = '';
      return { delta: maxShift, metric: inertia };
    }

    // GMM M-step
    const N = pts.length;
    for (let c = 0; c < curK; c++) {
      let nk = 0;
      let sumX = 0;
      let sumY = 0;
      for (let i = 0; i < N; i++) {
        const r = pts[i]!.resp[c] ?? 0;
        nk += r;
        sumX += r * pts[i]!.x;
        sumY += r * pts[i]!.y;
      }
      if (nk < 1e-4) continue;
      const nmx = sumX / nk;
      const nmy = sumY / nk;
      maxShift = Math.max(maxShift, Math.hypot(nmx - comps[c]!.mx, nmy - comps[c]!.my));

      let sxx = 0;
      let sxy = 0;
      let syy = 0;
      for (let i = 0; i < N; i++) {
        const r = pts[i]!.resp[c] ?? 0;
        const dx = pts[i]!.x - nmx;
        const dy = pts[i]!.y - nmy;
        sxx += r * dx * dx;
        sxy += r * dx * dy;
        syy += r * dy * dy;
      }
      comps[c] = {
        mx: nmx,
        my: nmy,
        sxx: sxx / nk + 0.015, // positive-definite covariance floor
        sxy: sxy / nk,
        syy: syy / nk + 0.015,
        pi: Math.max(0.02, nk / N),
      };
    }

    let logLik = 0;
    for (let i = 0; i < N; i++) {
      let sum = 0;
      for (let c = 0; c < curK; c++) {
        sum += comps[c]!.pi * gaussianPdf2D(pts[i]!.x, pts[i]!.y, comps[c]!);
      }
      logLik += Math.log(Math.max(1e-12, sum));
    }

    iterRef.current += 1;
    phaseRef.current = 'E';
    modelVersionRef.current += 1;
    return { delta: maxShift, metric: logLik };
  }, []);

  const {
    importOpen,
    setImportOpen,
    droppedDataset,
    activeImportName,
    setActiveImportName,
    importedCount,
    setImportedCount,
  } = useLabImportModalState();
  const isImportedRef = useRef(false);

  const resetClustering = useCallback(
    (regeneratePoints: boolean) => {
      if (regeneratePoints) {
        isImportedRef.current = false;
        setActiveImportName(null);
      }
      const raw = regeneratePoints
        ? generateClusterPreset(preset)
        : pointsRef.current.map((p) => ({ x: p.x, y: p.y }));
      pointsRef.current = raw.map((p) => ({
        x: p.x,
        y: p.y,
        assign: 0,
        resp: Array.from({ length: k }, () => 1 / k),
      }));
      compsRef.current = initComponents(raw, k);
      iterRef.current = 0;
      phaseRef.current = 'E';
      const m = runEStep(algo, k);
      offscreenKeyRef.current = '';
      setStats((prev) => ({
        iter: 0,
        nextPhase: 'M',
        metric: m,
        converged: false,
        dataVer: regeneratePoints ? prev.dataVer + 1 : prev.dataVer,
      }));
    },
    [preset, k, algo, runEStep, setActiveImportName]
  );

  const handleApplyImport = useCallback(
    (payload: DataImportApplyPayload) => {
      const raw = payload.points2D ?? [];
      if (raw.length < 3) return;
      isImportedRef.current = true;
      const simplePts = raw.map((p) => ({ x: p.x, y: p.y }));
      pointsRef.current = simplePts.map((p) => ({
        x: p.x,
        y: p.y,
        assign: 0,
        resp: Array.from({ length: k }, () => 1 / k),
      }));
      compsRef.current = initComponents(simplePts, k);
      iterRef.current = 0;
      phaseRef.current = 'E';
      const m = runEStep(algo, k);
      offscreenKeyRef.current = '';
      setActiveImportName(payload.datasetName);
      setImportedCount(simplePts.length);
      setStats((prev) => ({
        iter: 0,
        nextPhase: 'M',
        metric: m,
        converged: false,
        dataVer: prev.dataVer + 1,
      }));
    },
    [k, algo, runEStep, setActiveImportName, setImportedCount]
  );

  useEffect(() => {
    if (isImportedRef.current) return;
    resetClustering(true);
  }, [preset]);

  useEffect(() => {
    resetClustering(false);
  }, [k, algo]);

  const lastResetRef = useRef(resetSignal);
  useEffect(() => {
    if (resetSignal !== lastResetRef.current) {
      lastResetRef.current = resetSignal;
      setAutoConverging(false);
      resetClustering(false);
    }
  }, [resetSignal, resetClustering]);

  const handleStepE = useCallback(() => {
    const m = runEStep(algo, k);
    setStats((prev) => ({
      ...prev,
      nextPhase: 'M',
      metric: m,
    }));
  }, [algo, k, runEStep]);

  const handleStepM = useCallback(() => {
    const { delta, metric } = runMStep(algo, k);
    setStats((prev) => ({
      ...prev,
      iter: iterRef.current,
      nextPhase: 'E',
      metric,
      converged: delta < 1e-4 && iterRef.current > 2,
    }));
  }, [algo, k, runMStep]);

  // Fixed timestep EM / Lloyd progression
  const stepAccumRef = useRef(0);
  const handleFixedStep = useCallback(
    (dt: number) => {
      if (!autoConverging) return;
      stepAccumRef.current += dt * 4.5;
      if (stepAccumRef.current >= 1) {
        stepAccumRef.current = 0;
        if (phaseRef.current === 'E') {
          handleStepE();
        } else {
          const { delta, metric } = runMStep(algo, k);
          const conv = delta < 1e-4 && iterRef.current > 2;
          if (conv) setAutoConverging(false);
          setStats((prev) => ({
            ...prev,
            iter: iterRef.current,
            nextPhase: 'E',
            metric,
            converged: conv,
          }));
        }
      }
    },
    [autoConverging, handleStepE, runMStep, algo, k]
  );

  useEffect(() => {
    reportLabMetrics(5, {
      algo,
      k,
      iter: stats.iter,
      metric: stats.metric,
      converged: stats.converged,
      pointCount: pointsRef.current.length,
    });
  }, [algo, k, stats.iter, stats.metric, stats.converged, stats.dataVer]);

  // Elbow plot computation
  const elbowInertias = useMemo(
    () => computeElbowCurve(pointsRef.current),
    [stats.dataVer]
  );

  useEffect(() => {
    const ec = elbowCanvasRef.current;
    if (!ec) return;
    const ctx = ec.getContext('2d');
    if (!ctx) return;
    const w = ec.width;
    const h = ec.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#090D16';
    ctx.fillRect(0, 0, w, h);

    const maxV = Math.max(1e-4, ...elbowInertias);
    const padX = 22;
    const padY = 14;
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 2;
    ctx.beginPath();
    elbowInertias.forEach((val, idx) => {
      const px = padX + (idx / 6) * (w - padX * 2);
      const py = h - padY - (val / maxV) * (h - padY * 2);
      if (idx === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    });
    ctx.stroke();

    elbowInertias.forEach((val, idx) => {
      const px = padX + (idx / 6) * (w - padX * 2);
      const py = h - padY - (val / maxV) * (h - padY * 2);
      const isActiveK = idx + 1 === k;
      ctx.fillStyle = isActiveK ? '#fbbf24' : '#22d3ee';
      ctx.beginPath();
      ctx.arc(px, py, isActiveK ? 4.5 : 2.8, 0, Math.PI * 2);
      ctx.fill();

      ctx.font = '10px ui-monospace, monospace';
      ctx.fillStyle = isActiveK ? '#fcd34d' : '#64748b';
      ctx.textAlign = 'center';
      ctx.fillText(`K=${idx + 1}`, px, h - 2);
    });
  }, [elbowInertias, k]);

  // Main Canvas Render
  const handleRender = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const { width, height, dpr } = size;
    const vp = viewportRef.current;
    const theme = getCanvasTheme();
    const comps = compsRef.current;
    const pts = pointsRef.current;

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = theme.bg;
    ctx.fillRect(0, 0, width, height);

    // Offscreen-cached Voronoi partition (K-Means)
    if (algo === 'kmeans' && comps.length > 0) {
      const compSig = comps.map((c) => `${c.mx.toFixed(3)},${c.my.toFixed(3)}`).join(';');
      const offKey = `${theme.mode}|vor|${k}|${compSig}|${vp.centerX.toFixed(4)}|${vp.centerY.toFixed(4)}|${vp.scale.toFixed(2)}|${width}x${height}`;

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

          const step = 6;
          const cols = Math.ceil(width / step);
          const rows = Math.ceil(height / step);
          const owners = new Int8Array(cols * rows);

          for (let r = 0; r < rows; r++) {
            const wy = vp.centerY - (r * step - height * 0.5) / vp.scale;
            for (let c = 0; c < cols; c++) {
              const wx = vp.centerX + (c * step - width * 0.5) / vp.scale;
              let best = 0;
              let bestD = Infinity;
              for (let m = 0; m < comps.length; m++) {
                const cmp = comps[m]!;
                const d = (wx - cmp.mx) ** 2 + (wy - cmp.my) ** 2;
                if (d < bestD) {
                  bestD = d;
                  best = m;
                }
              }
              owners[r * cols + c] = best;
              const [cr, cg, cb] = CLUSTER_COLORS[best % CLUSTER_COLORS.length]!;
              octx.fillStyle = `rgba(${cr}, ${cg}, ${cb}, 0.14)`;
              octx.fillRect(c * step, r * step, step, step);
            }
          }

          // Crisp Voronoi boundary pixels
          octx.fillStyle = theme.isLight ? 'rgba(15, 23, 42, 0.35)' : 'rgba(226, 232, 240, 0.35)';
          for (let r = 0; r < rows - 1; r++) {
            for (let c = 0; c < cols - 1; c++) {
              const cur = owners[r * cols + c]!;
              if (cur !== owners[r * cols + c + 1] || cur !== owners[(r + 1) * cols + c]) {
                octx.fillRect(c * step, r * step, 2, 2);
              }
            }
          }
        }
      }
      ctx.drawImage(off, 0, 0, width, height);
    }

    drawScientificGrid(ctx, width, height, vp);

    // GMM 1-sigma and 2-sigma covariance ellipses
    if (algo === 'gmm') {
      for (let c = 0; c < comps.length; c++) {
        const cmp = comps[c]!;
        const [cr, cg, cb] = CLUSTER_COLORS[c % CLUSTER_COLORS.length]!;
        const center = worldToScreen(cmp.mx, cmp.my, vp, width, height);

        // 2x2 symmetric eigendecomposition
        const tr = cmp.sxx + cmp.syy;
        const det = Math.max(1e-6, cmp.sxx * cmp.syy - cmp.sxy * cmp.sxy);
        const disc = Math.sqrt(Math.max(0, tr * tr - 4 * det));
        const l1 = Math.max(1e-4, (tr + disc) * 0.5);
        const l2 = Math.max(1e-4, (tr - disc) * 0.5);
        const angle = 0.5 * Math.atan2(2 * cmp.sxy, cmp.sxx - cmp.syy);

        for (const sigmaMult of [2, 1]) {
          const rx = Math.sqrt(l1) * sigmaMult * vp.scale;
          const ry = Math.sqrt(l2) * sigmaMult * vp.scale;
          ctx.save();
          ctx.translate(center.sx, center.sy);
          ctx.rotate(-angle); // screen Y inverted
          ctx.beginPath();
          ctx.ellipse(0, 0, rx, ry, 0, 0, Math.PI * 2);
          ctx.fillStyle = `rgba(${cr}, ${cg}, ${cb}, ${sigmaMult === 1 ? 0.16 : 0.08})`;
          ctx.fill();
          ctx.strokeStyle = `rgba(${cr}, ${cg}, ${cb}, ${sigmaMult === 1 ? 0.8 : 0.42})`;
          ctx.lineWidth = sigmaMult === 1 ? 1.8 : 1.2;
          if (sigmaMult === 2) ctx.setLineDash([4, 4]);
          ctx.stroke();
          ctx.restore();
        }
      }
    }

    // Draw data points
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i]!;
      const sp = worldToScreen(p.x, p.y, vp, width, height);
      let fillCol = CLUSTER_HEX[p.assign % CLUSTER_HEX.length]!;
      if (algo === 'gmm' && p.resp.length === comps.length) {
        let rr = 0;
        let gg = 0;
        let bb = 0;
        for (let c = 0; c < comps.length; c++) {
          const w = p.resp[c] ?? 0;
          const [cr, cg, cb] = CLUSTER_COLORS[c % CLUSTER_COLORS.length]!;
          rr += w * cr;
          gg += w * cg;
          bb += w * cb;
        }
        fillCol = `rgb(${Math.round(rr)}, ${Math.round(gg)}, ${Math.round(bb)})`;
      }

      ctx.save();
      ctx.fillStyle = fillCol;
      ctx.strokeStyle = theme.pointStroke;
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc(sp.sx, sp.sy, 4.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    // Draw draggable centroids / component means
    for (let c = 0; c < comps.length; c++) {
      const cmp = comps[c]!;
      const sp = worldToScreen(cmp.mx, cmp.my, vp, width, height);
      const col = CLUSTER_HEX[c % CLUSTER_HEX.length]!;
      ctx.save();
      ctx.fillStyle = theme.bg;
      ctx.strokeStyle = col;
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      ctx.arc(sp.sx, sp.sy, 8.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Cross inside centroid
      ctx.strokeStyle = theme.textPrimary;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.moveTo(sp.sx - 4, sp.sy);
      ctx.lineTo(sp.sx + 4, sp.sy);
      ctx.moveTo(sp.sx, sp.sy - 4);
      ctx.lineTo(sp.sx, sp.sy + 4);
      ctx.stroke();
      ctx.restore();
    }

    ctx.restore();
  }, [size, viewportRef, vpVersion, algo, k]);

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

  const lastStepSignalRef = useRef(stepSignal);
  useEffect(() => {
    if (stepSignal !== lastStepSignalRef.current) {
      lastStepSignalRef.current = stepSignal;
      if (phaseRef.current === 'E') handleStepE();
      else handleStepM();
      stepOnce();
    }
  }, [stepSignal, handleStepE, handleStepM, stepOnce]);

  // Pointer interactions: drag centroid or place point or pan
  const dragTargetRef = useRef<{ kind: 'none' | 'centroid' | 'pan'; idx: number }>({
    kind: 'none',
    idx: -1,
  });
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
      dragTargetRef.current = { kind: 'pan', idx: -1 };
      return;
    }

    const vp = viewportRef.current;
    for (let c = 0; c < compsRef.current.length; c++) {
      const cmp = compsRef.current[c]!;
      const sp = worldToScreen(cmp.mx, cmp.my, vp, size.width, size.height);
      if (Math.hypot(sx - sp.sx, sy - sp.sy) < 16) {
        dragTargetRef.current = { kind: 'centroid', idx: c };
        return;
      }
    }

    if (toolMode === 'add') {
      const { wx, wy } = screenToWorld(sx, sy, vp, size.width, size.height);
      pointsRef.current.push({
        x: wx,
        y: wy,
        assign: 0,
        resp: Array.from({ length: k }, () => 1 / k),
      });
      const m = runEStep(algo, k);
      setStats((prev) => ({ ...prev, metric: m, dataVer: prev.dataVer + 1 }));
      dragTargetRef.current = { kind: 'none', idx: -1 };
      return;
    }

    dragTargetRef.current = { kind: 'pan', idx: -1 };
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const dx = sx - lastMouseRef.current.x;
    const dy = sy - lastMouseRef.current.y;
    lastMouseRef.current = { x: sx, y: sy };

    if (dragTargetRef.current.kind === 'centroid') {
      const cmp = compsRef.current[dragTargetRef.current.idx];
      if (cmp) {
        const { wx, wy } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
        cmp.mx = wx;
        cmp.my = wy;
        offscreenKeyRef.current = '';
        const m = runEStep(algo, k);
        setStats((prev) => ({ ...prev, metric: m }));
      }
    } else if (dragTargetRef.current.kind === 'pan') {
      panByPixels(dx, dy);
    }
  };

  const handleMouseUp = () => {
    dragTargetRef.current = { kind: 'none', idx: -1 };
  };

  return (
    <div className="flex flex-col lg:flex-row w-full h-full overflow-hidden bg-[#090D16]">
      {/* Left Sidebar */}
      <aside className="w-full lg:w-[360px] shrink-0 bg-[#111827] border-b lg:border-b-0 lg:border-r border-[#1F2937] flex flex-col max-h-[46vh] lg:max-h-full overflow-y-auto">
        <SidebarDataImportBar
          activeImportName={activeImportName}
          rowCount={importedCount}
          onOpenImport={() => setImportOpen(true)}
          onRestoreSynthetic={() => resetClustering(true)}
        />

        {/* Algorithm & K */}
        <div className="p-3.5 border-b border-[#1F2937] space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
              <Layers className="w-3.5 h-3.5 text-cyan-400" />
              Clustering Algorithm
            </span>
            <button
              type="button"
              onClick={() => {
                setAutoConverging(false);
                resetClustering(true);
              }}
              className="inline-flex items-center gap-1 text-[11px] text-cyan-400 hover:text-cyan-300"
            >
              <RefreshCw className="w-3 h-3" /> New Data
            </button>
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              onClick={() => onAlgoChange('kmeans')}
              className={`py-1.5 rounded-lg text-xs font-medium border ${
                algo === 'kmeans'
                  ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              K-Means (Voronoi)
            </button>
            <button
              type="button"
              onClick={() => onAlgoChange('gmm')}
              className={`py-1.5 rounded-lg text-xs font-medium border ${
                algo === 'gmm'
                  ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              GMM (Soft EM)
            </button>
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-300">Clusters (K)</span>
              <span className="font-mono text-cyan-300 tabular-nums">{k}</span>
            </div>
            <input
              type="range"
              min={2}
              max={7}
              step={1}
              value={k}
              onChange={(e) => onKChange(Number(e.target.value))}
              className="w-full"
            />
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            {([
              { id: 'blobs', label: 'Multi-Blob' },
              { id: 'anisotropic', label: 'Anisotropic' },
              { id: 'rings', label: 'Unequal Var' },
              { id: 'overlap', label: 'Overlapping' },
            ] as Array<{ id: CluPresetId; label: string }>).map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => onPresetChange(p.id)}
                className={`py-1 px-2 rounded-md text-[11px] font-medium border ${
                  preset === p.id
                    ? 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40'
                    : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-2 gap-1.5 pt-1">
            <button
              type="button"
              onClick={() => setToolMode('add')}
              className={`inline-flex items-center justify-center gap-1.5 py-1.5 rounded-lg text-xs font-medium border ${
                toolMode === 'add'
                  ? 'bg-emerald-500/20 text-emerald-200 border-emerald-500/45'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              <PlusCircle className="w-3.5 h-3.5" /> Add Points
            </button>
            <button
              type="button"
              onClick={() => setToolMode('pan')}
              className={`inline-flex items-center justify-center gap-1.5 py-1.5 rounded-lg text-xs font-medium border ${
                toolMode === 'pan'
                  ? 'bg-slate-700/40 text-white border-slate-400/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              <Move className="w-3.5 h-3.5" /> Pan View
            </button>
          </div>
        </div>

        {/* EM / Lloyd Step Controls */}
        <div className="p-3.5 border-b border-[#1F2937] space-y-2.5">
          <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            <span>EM / Lloyd Iteration Controls</span>
            <span className="font-mono text-cyan-300 tabular-nums">Iter {stats.iter}</span>
          </div>

          <div className="grid grid-cols-2 gap-2">
            <button
              type="button"
              onClick={handleStepE}
              className={`inline-flex items-center justify-center gap-1.5 py-1.5 px-2.5 rounded-lg text-xs font-medium border transition-colors ${
                stats.nextPhase === 'E'
                  ? 'bg-cyan-500/20 text-cyan-200 border-cyan-400/50'
                  : 'bg-[#0D1320] text-slate-300 border-[#1F2937] hover:bg-[#172033]'
              }`}
            >
              <StepForward className="w-3.5 h-3.5" /> Step E-Phase
            </button>
            <button
              type="button"
              onClick={handleStepM}
              className={`inline-flex items-center justify-center gap-1.5 py-1.5 px-2.5 rounded-lg text-xs font-medium border transition-colors ${
                stats.nextPhase === 'M'
                  ? 'bg-emerald-500/20 text-emerald-200 border-emerald-400/50'
                  : 'bg-[#0D1320] text-slate-300 border-[#1F2937] hover:bg-[#172033]'
              }`}
            >
              <StepForward className="w-3.5 h-3.5" /> Step M-Phase
            </button>
          </div>

          <div className="flex gap-2">
            <button
              type="button"
              onClick={() => setAutoConverging((a) => !a)}
              className={`flex-1 inline-flex items-center justify-center gap-1.5 py-1.5 rounded-lg text-xs font-semibold border transition-colors ${
                autoConverging
                  ? 'bg-amber-500/20 text-amber-200 border-amber-400/50'
                  : 'bg-cyan-500/15 hover:bg-cyan-500/25 text-cyan-200 border-cyan-500/40'
              }`}
            >
              <Zap className="w-3.5 h-3.5" />
              {autoConverging ? 'Pause Auto-Converge' : 'Auto-Converge'}
            </button>
            <button
              type="button"
              onClick={() => {
                setAutoConverging(false);
                resetClustering(false);
              }}
              className="px-3 py-1.5 rounded-lg bg-[#0D1320] hover:bg-[#192338] border border-[#1F2937] text-xs text-slate-300"
            >
              Reseed
            </button>
          </div>

          <div className="p-2.5 rounded-lg bg-[#0D1320] border border-[#1F2937] flex items-center justify-between text-xs">
            <span className="text-slate-400">
              {algo === 'kmeans' ? 'Total Inertia (SSE)' : 'Log-Likelihood'}
            </span>
            <span className="font-mono font-semibold text-cyan-300 tabular-nums">
              {formatNum(stats.metric, 2)}
            </span>
          </div>
          {stats.converged && (
            <div className="px-2.5 py-1 rounded-md bg-emerald-500/15 border border-emerald-500/35 text-emerald-300 text-[11px] font-medium text-center">
              Converged at iteration {stats.iter}
            </div>
          )}
        </div>

        {/* Elbow Plot */}
        <div className="p-3.5 space-y-2">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Inertia Elbow Curve (K = 1…7)
          </div>
          <canvas
            ref={elbowCanvasRef}
            width={325}
            height={110}
            className="w-full h-[110px] rounded-lg border border-[#1F2937]"
          />
          {algo === 'gmm' && (
            <p className="text-[11px] text-slate-400">
              Solid ellipse = <span className="text-slate-200">1σ</span> covariance &bull; Dashed ={' '}
              <span className="text-slate-200">2σ</span> covariance.
            </p>
          )}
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
              const vp = viewportRef.current;
              for (let c = 0; c < compsRef.current.length; c++) {
                const cmp = compsRef.current[c]!;
                const sp = worldToScreen(cmp.mx, cmp.my, vp, size.width, size.height);
                if (Math.hypot(sx - sp.sx, sy - sp.sy) < hitRadius) {
                  dragTargetRef.current = { kind: 'centroid', idx: c };
                  return true;
                }
              }
              return false;
            },
            onMove: (sx, sy) => {
              if (dragTargetRef.current.kind === 'centroid') {
                const cmp = compsRef.current[dragTargetRef.current.idx];
                if (cmp) {
                  const { wx, wy } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
                  cmp.mx = wx;
                  cmp.my = wy;
                  offscreenKeyRef.current = '';
                  const m = runEStep(algo, k);
                  setStats((prev) => ({ ...prev, metric: m }));
                }
              }
            },
            onEnd: () => {
              dragTargetRef.current = { kind: 'none', idx: -1 };
            },
            onCancel: () => {
              dragTargetRef.current = { kind: 'none', idx: -1 };
            },
          })}
          className={`w-full h-full block ${
            spaceDown || toolMode === 'pan' ? 'cursor-grab active:cursor-grabbing' : 'cursor-crosshair'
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
          Drag crosshair centroids &bull; Click to add points &bull; Space+Drag to pan
        </div>
      </div>

      <DataImportModal
        open={importOpen}
        onClose={() => setImportOpen(false)}
        labTitle="Clustering (K-Means & GMM)"
        schema="xy"
        initialDataset={droppedDataset}
        hasActiveImport={Boolean(activeImportName)}
        onRestoreSynthetic={() => resetClustering(true)}
        onApply={handleApplyImport}
      />
    </div>
  );
};
