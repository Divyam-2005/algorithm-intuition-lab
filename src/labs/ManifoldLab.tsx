import React, { useCallback, useEffect, useRef, useState } from 'react';
import { RefreshCw, RotateCcw, Sparkles } from 'lucide-react';
import { reportLabMetrics } from '../challenges/challengeBus';
import {
  DataImportModal,
  SidebarDataImportBar,
  useLabImportModalState,
  type DataImportApplyPayload,
} from '../components/DataImportModal';
import { IntuitionCard } from '../components/IntuitionCard';
import { useSimulationLoop, type FpsTarget, type TelemetrySnapshot } from '../engine/simulationLoop';
import { getCanvasTheme } from '../utils/canvasTheme';
import { useHiDPICanvas, useSpacePanKey, useViewportPanZoom, type Viewport2D } from '../utils/canvasViewport';
import { clamp, clampMagnitude } from '../utils/safeMath';
import type { ManifoldDatasetId } from '../utils/urlState';

export interface ManifoldLabProps {
  fpsTarget: FpsTarget;
  isPlaying: boolean;
  speed: number;
  stepSignal: number;
  resetSignal: number;
  dataset: ManifoldDatasetId;
  onDatasetChange: (d: ManifoldDatasetId) => void;
  perplexity: number;
  onPerplexityChange: (p: number) => void;
  nNeighbors: number;
  onNNeighborsChange: (n: number) => void;
  onTelemetry: (t: TelemetrySnapshot) => void;
}

interface HighDimPoint {
  features: number[];
  color: string;
}

const DEFAULT_VP: Viewport2D = { centerX: 0, centerY: 0, scale: 1 };
const MANIFOLD_PALETTE = [
  '#22d3ee',
  '#fb7185',
  '#34d399',
  '#fbbf24',
  '#a78bfa',
  '#38bdf8',
  '#f472b6',
  '#4ade80',
];

function hslColor(t: number): string {
  const hue = Math.round(185 + clamp(t, 0, 1) * 165);
  return `hsl(${hue % 360}, 85%, 62%)`;
}

function generateManifold(kind: ManifoldDatasetId): HighDimPoint[] {
  const pts: HighDimPoint[] = [];
  const N = 96;

  if (kind === 'swiss') {
    for (let i = 0; i < N; i++) {
      const t = 1.5 * Math.PI * (1 + (2 * i) / N);
      const y = (Math.random() - 0.5) * 4.0;
      pts.push({
        features: [(t * Math.cos(t)) / 5, y / 2, (t * Math.sin(t)) / 5],
        color: hslColor(i / N),
      });
    }
  } else if (kind === 'rings') {
    for (let i = 0; i < N; i++) {
      const ring = i < N / 3 ? 0 : i < (2 * N) / 3 ? 1 : 2;
      const r = ring === 0 ? 0.55 : ring === 1 ? 1.3 : 2.1;
      const th = (i / (N / 3)) * Math.PI * 2 + Math.random() * 0.15;
      pts.push({
        features: [
          r * Math.cos(th),
          r * Math.sin(th),
          (ring - 1) * 0.25 + (Math.random() - 0.5) * 0.12,
        ],
        color: ring === 0 ? '#22d3ee' : ring === 1 ? '#fbbf24' : '#fb7185',
      });
    }
  } else if (kind === 'moons') {
    for (let i = 0; i < N; i++) {
      const cls = i < N / 2 ? 0 : 1;
      const idx = i % (N / 2);
      const t = (idx / (N / 2)) * Math.PI;
      const x = cls === 0 ? Math.cos(t) - 0.5 : 1 - Math.cos(t) - 0.5;
      const y = cls === 0 ? Math.sin(t) - 0.25 : 0.5 - Math.sin(t) - 0.25;
      pts.push({
        features: [
          x * 1.4 + (Math.random() - 0.5) * 0.15,
          y * 1.4 + (Math.random() - 0.5) * 0.15,
          (Math.random() - 0.5) * 0.35,
        ],
        color: cls === 0 ? '#22d3ee' : '#fb7185',
      });
    }
  } else {
    // 3-Cluster Star
    const centers = [
      [1.8, 0.2, 0.4, '#22d3ee'],
      [-1.3, 1.4, -0.5, '#34d399'],
      [-0.6, -1.6, 0.7, '#fb7185'],
    ] as const;
    for (let i = 0; i < N; i++) {
      const c = centers[i % 3]!;
      pts.push({
        features: [
          c[0] + (Math.random() - 0.5) * 0.65,
          c[1] + (Math.random() - 0.5) * 0.65,
          c[2] + (Math.random() - 0.5) * 0.65,
        ],
        color: c[3],
      });
    }
  }
  return pts;
}

function computePca2D(pts: HighDimPoint[]): Array<{ x: number; y: number }> {
  const N = pts.length;
  if (N === 0) return [];
  const dim = pts[0]!.features.length;
  const mean = new Array<number>(dim).fill(0);
  for (const p of pts) {
    for (let d = 0; d < dim; d++) mean[d]! += p.features[d] ?? 0;
  }
  for (let d = 0; d < dim; d++) mean[d]! /= N;

  // dim x dim covariance
  const C: number[][] = Array.from({ length: dim }, () => new Array<number>(dim).fill(0));
  for (const p of pts) {
    for (let r = 0; r < dim; r++) {
      const vr = (p.features[r] ?? 0) - mean[r]!;
      for (let c = r; c < dim; c++) {
        const vc = (p.features[c] ?? 0) - mean[c]!;
        C[r]![c]! += vr * vc;
      }
    }
  }
  for (let r = 0; r < dim; r++) {
    for (let c = 0; c < r; c++) C[r]![c] = C[c]![r]!;
  }

  const powerVec = (mat: number[][], orth?: number[]) => {
    let v = Array.from({ length: dim }, (_, i) => ((i % 3) + 1) * 0.35);
    for (let it = 0; it < 28; it++) {
      const nv = new Array<number>(dim).fill(0);
      for (let r = 0; r < dim; r++) {
        let sum = 0;
        for (let c = 0; c < dim; c++) sum += mat[r]![c]! * v[c]!;
        nv[r] = sum;
      }
      if (orth) {
        let dot = 0;
        for (let r = 0; r < dim; r++) dot += nv[r]! * orth[r]!;
        for (let r = 0; r < dim; r++) nv[r]! -= dot * orth[r]!;
      }
      let lenSq = 0;
      for (let r = 0; r < dim; r++) lenSq += nv[r]! * nv[r]!;
      const len = Math.sqrt(lenSq) || 1;
      v = nv.map((val) => val / len);
    }
    return v;
  };

  const pc1 = powerVec(C);
  const pc2 = powerVec(C, pc1);

  return pts.map((p) => {
    let x = 0;
    let y = 0;
    for (let d = 0; d < dim; d++) {
      const delta = (p.features[d] ?? 0) - mean[d]!;
      x += delta * pc1[d]!;
      y += delta * pc2[d]!;
    }
    return { x, y };
  });
}

function buildPairwiseSqDists(pts: HighDimPoint[]): Float64Array {
  const N = pts.length;
  const D = new Float64Array(N * N);
  const dim = pts[0]?.features.length ?? 0;
  for (let i = 0; i < N; i++) {
    const fi = pts[i]!.features;
    for (let j = i + 1; j < N; j++) {
      const fj = pts[j]!.features;
      let d2 = 0;
      for (let d = 0; d < dim; d++) {
        const diff = (fi[d] ?? 0) - (fj[d] ?? 0);
        d2 += diff * diff;
      }
      D[i * N + j] = d2;
      D[j * N + i] = d2;
    }
  }
  return D;
}

function computeTsneP(D: Float64Array, N: number, perplexity: number): Float64Array {
  const P = new Float64Array(N * N);
  const targetH = Math.log(perplexity);

  for (let i = 0; i < N; i++) {
    let betaMin = -Infinity;
    let betaMax = Infinity;
    let beta = 1.0;

    for (let bs = 0; bs < 20; bs++) {
      let sumP = 0;
      let sumDP = 0;
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        const d2 = D[i * N + j]!;
        const p = Math.exp(-beta * d2);
        sumP += p;
        sumDP += d2 * p;
      }
      sumP = Math.max(1e-12, sumP);
      const H = Math.log(sumP) + (beta * sumDP) / sumP;
      const diff = H - targetH;
      if (Math.abs(diff) < 1e-4) break;
      if (diff > 0) {
        betaMin = beta;
        beta = Number.isFinite(betaMax) ? (beta + betaMax) * 0.5 : beta * 2;
      } else {
        betaMax = beta;
        beta = Number.isFinite(betaMin) ? (beta + betaMin) * 0.5 : beta * 0.5;
      }
    }

    let rowSum = 0;
    for (let j = 0; j < N; j++) {
      if (i === j) continue;
      const val = Math.exp(-beta * D[i * N + j]!);
      P[i * N + j] = val;
      rowSum += val;
    }
    rowSum = Math.max(1e-12, rowSum);
    for (let j = 0; j < N; j++) {
      P[i * N + j]! /= rowSum;
    }
  }

  // Symmetrize
  const Psym = new Float64Array(N * N);
  for (let i = 0; i < N; i++) {
    for (let j = i + 1; j < N; j++) {
      const val = Math.max(1e-12, (P[i * N + j]! + P[j * N + i]!) / (2 * N));
      Psym[i * N + j] = val;
      Psym[j * N + i] = val;
    }
  }
  return Psym;
}

function computeUmapEdges(
  D: Float64Array,
  N: number,
  k: number
): Array<{ i: number; j: number; w: number }> {
  const weights = new Float64Array(N * N);
  for (let i = 0; i < N; i++) {
    const neigh: Array<{ j: number; d: number }> = [];
    for (let j = 0; j < N; j++) {
      if (i !== j) neigh.push({ j, d: Math.sqrt(D[i * N + j]!) });
    }
    neigh.sort((a, b) => a.d - b.d);
    const rho = neigh[0]?.d ?? 0;
    const kth = neigh[Math.min(k - 1, neigh.length - 1)]?.d ?? 1;
    const sigma = Math.max(1e-3, (kth - rho) * 0.55);

    for (let m = 0; m < Math.min(k, neigh.length); m++) {
      const nb = neigh[m]!;
      const w = Math.exp(-Math.max(0, nb.d - rho) / sigma);
      weights[i * N + nb.j] = w;
    }
  }

  const edges: Array<{ i: number; j: number; w: number }> = [];
  for (let i = 0; i < N; i++) {
    for (let j = i + 1; j < N; j++) {
      const a = weights[i * N + j]!;
      const b = weights[j * N + i]!;
      const w = a + b - a * b;
      if (w > 1e-3) edges.push({ i, j, w });
    }
  }
  return edges;
}

export const ManifoldLab: React.FC<ManifoldLabProps> = ({
  fpsTarget,
  isPlaying,
  speed,
  stepSignal,
  resetSignal,
  dataset,
  onDatasetChange,
  perplexity,
  onPerplexityChange,
  nNeighbors,
  onNNeighborsChange,
  onTelemetry,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const size = useHiDPICanvas(canvasRef);
  const spaceDown = useSpacePanKey();
  const { viewportRef, version: vpVersion, resetView, zoomAt, panByPixels, bindTouchGestures } =
    useViewportPanZoom(DEFAULT_VP, 0.4, 5.0);

  const highDimRef = useRef<HighDimPoint[]>([]);
  const pcaPtsRef = useRef<Array<{ x: number; y: number }>>([]);
  const distSqRef = useRef<Float64Array>(new Float64Array(0));
  const tsnePRef = useRef<Float64Array>(new Float64Array(0));
  const umapEdgesRef = useRef<Array<{ i: number; j: number; w: number }>>([]);

  const tsneYRef = useRef<Float64Array>(new Float64Array(0));
  const tsneVelRef = useRef<Float64Array>(new Float64Array(0));
  const umapYRef = useRef<Float64Array>(new Float64Array(0));
  const stepCountRef = useRef(0);
  const [stepUi, setStepUi] = useState(0);
  const importedHighDimRef = useRef<HighDimPoint[] | null>(null);
  const [featureDimUi, setFeatureDimUi] = useState(3);
  const {
    importOpen,
    setImportOpen,
    droppedDataset,
    activeImportName,
    setActiveImportName,
    importedCount,
    setImportedCount,
  } = useLabImportModalState();

  const initEmbeddings = useCallback(
    (regenData: boolean, clearImport = false) => {
      if (clearImport) {
        importedHighDimRef.current = null;
        setActiveImportName(null);
        setImportedCount(0);
      }
      if (regenData || highDimRef.current.length === 0) {
        const pts = importedHighDimRef.current ?? generateManifold(dataset);
        highDimRef.current = pts;
        setFeatureDimUi(pts[0]?.features.length ?? 3);
        pcaPtsRef.current = computePca2D(pts);
        distSqRef.current = buildPairwiseSqDists(pts);
      }
      const pts = highDimRef.current;
      const N = pts.length;
      const safePerp = Math.min(perplexity, Math.max(2, Math.floor((N - 1) / 3)));
      const safeK = Math.min(nNeighbors, Math.max(2, N - 1));
      tsnePRef.current = computeTsneP(distSqRef.current, N, safePerp);
      umapEdgesRef.current = computeUmapEdges(distSqRef.current, N, safeK);

      const tY = new Float64Array(N * 2);
      const uY = new Float64Array(N * 2);
      for (let i = 0; i < N; i++) {
        // Seed near small Gaussian around PCA to converge cleanly & deterministically
        const px = pcaPtsRef.current[i]!.x * 0.15;
        const py = pcaPtsRef.current[i]!.y * 0.15;
        tY[i * 2] = px + (Math.random() - 0.5) * 0.25;
        tY[i * 2 + 1] = py + (Math.random() - 0.5) * 0.25;
        uY[i * 2] = px * 2 + (Math.random() - 0.5) * 0.35;
        uY[i * 2 + 1] = py * 2 + (Math.random() - 0.5) * 0.35;
      }
      tsneYRef.current = tY;
      tsneVelRef.current = new Float64Array(N * 2);
      umapYRef.current = uY;
      stepCountRef.current = 0;
      setStepUi(0);
    },
    [dataset, perplexity, nNeighbors, setActiveImportName, setImportedCount]
  );

  const handleApplyImport = useCallback(
    (payload: DataImportApplyPayload) => {
      const man = payload.manifold;
      if (!man || man.vectors.length < 4) return;
      const distinct = Array.from(new Set(man.labels));
      const labelToIdx = new Map(distinct.map((l, idx) => [l, idx]));
      const pts: HighDimPoint[] = man.vectors.map((vec, i) => {
        const clsIdx = labelToIdx.get(man.labels[i]!) ?? 0;
        const color =
          distinct.length <= 1
            ? hslColor(i / man.vectors.length)
            : MANIFOLD_PALETTE[clsIdx % MANIFOLD_PALETTE.length]!;
        return { features: vec, color };
      });
      importedHighDimRef.current = pts;
      setActiveImportName(`${payload.datasetName} (${man.featureNames.length}D)`);
      setImportedCount(pts.length);
      initEmbeddings(true, false);
    },
    [initEmbeddings, setActiveImportName, setImportedCount]
  );

  useEffect(() => {
    if (importedHighDimRef.current) return;
    initEmbeddings(true, false);
  }, [dataset]);

  useEffect(() => {
    initEmbeddings(false);
  }, [perplexity, nNeighbors]);

  const lastResetRef = useRef(resetSignal);
  useEffect(() => {
    if (resetSignal !== lastResetRef.current) {
      lastResetRef.current = resetSignal;
      initEmbeddings(false);
      resetView();
    }
  }, [resetSignal, initEmbeddings, resetView]);

  const advanceManifoldStep = useCallback(() => {
    const N = highDimRef.current.length;
    if (N === 0 || stepCountRef.current >= 450) return;
    stepCountRef.current += 1;

    // 1. t-SNE Gradient Step
    const tY = tsneYRef.current;
    const tV = tsneVelRef.current;
    const P = tsnePRef.current;
    const Q = new Float64Array(N * N);
    let sumQ = 0;
    for (let i = 0; i < N; i++) {
      for (let j = i + 1; j < N; j++) {
        const dx = tY[i * 2]! - tY[j * 2]!;
        const dy = tY[i * 2 + 1]! - tY[j * 2 + 1]!;
        const q = 1 / (1 + dx * dx + dy * dy);
        Q[i * N + j] = q;
        Q[j * N + i] = q;
        sumQ += 2 * q;
      }
    }
    sumQ = Math.max(1e-12, sumQ);
    const exag = stepCountRef.current < 45 ? 3.0 : 1.0;
    const mom = stepCountRef.current < 50 ? 0.5 : 0.78;
    const lr = 16.0;

    for (let i = 0; i < N; i++) {
      let gx = 0;
      let gy = 0;
      for (let j = 0; j < N; j++) {
        if (i === j) continue;
        const qij = Q[i * N + j]! / sumQ;
        const mult = (exag * P[i * N + j]! - qij) * Q[i * N + j]!;
        gx += 4 * mult * (tY[i * 2]! - tY[j * 2]!);
        gy += 4 * mult * (tY[i * 2 + 1]! - tY[j * 2 + 1]!);
      }
      tV[i * 2] = mom * tV[i * 2]! - lr * clampMagnitude(gx, 5);
      tV[i * 2 + 1] = mom * tV[i * 2 + 1]! - lr * clampMagnitude(gy, 5);
      tY[i * 2] = clamp(tY[i * 2]! + tV[i * 2]! * 0.08, -25, 25);
      tY[i * 2 + 1] = clamp(tY[i * 2 + 1]! + tV[i * 2 + 1]! * 0.08, -25, 25);
    }

    // 2. UMAP Force-Directed Simplicial Step
    const uY = umapYRef.current;
    const edges = umapEdgesRef.current;
    const alpha = Math.max(0.05, 0.55 * (1 - stepCountRef.current / 480));
    const aParam = 1.6;
    const bParam = 0.9;

    for (let e = 0; e < edges.length; e++) {
      const { i, j, w } = edges[e]!;
      const dx = uY[i * 2]! - uY[j * 2]!;
      const dy = uY[i * 2 + 1]! - uY[j * 2 + 1]!;
      const d2 = dx * dx + dy * dy + 1e-4;
      const gradCoef = (-2 * aParam * bParam * Math.pow(d2, bParam - 1)) / (1 + aParam * Math.pow(d2, bParam));
      const fx = clamp(gradCoef * dx * w * alpha, -0.4, 0.4);
      const fy = clamp(gradCoef * dy * w * alpha, -0.4, 0.4);
      uY[i * 2]! += fx;
      uY[i * 2 + 1]! += fy;
      uY[j * 2]! -= fx;
      uY[j * 2 + 1]! -= fy;

      // Negative samples (repulsion)
      for (let neg = 0; neg < 2; neg++) {
        const k = Math.floor(Math.random() * N);
        if (k === i) continue;
        const rdx = uY[i * 2]! - uY[k * 2]!;
        const rdy = uY[i * 2 + 1]! - uY[k * 2 + 1]!;
        const rd2 = rdx * rdx + rdy * rdy + 1e-4;
        const rep = (2 * bParam) / ((0.01 + rd2) * (1 + aParam * Math.pow(rd2, bParam)));
        uY[i * 2]! += clamp(rep * rdx * alpha * 0.4, -0.3, 0.3);
        uY[i * 2 + 1]! += clamp(rep * rdy * alpha * 0.4, -0.3, 0.3);
      }
    }
  }, []);

  const accumRef = useRef(0);
  const lastUiRef = useRef(0);
  const handleFixedStep = useCallback(
    (dt: number) => {
      accumRef.current += dt * 32;
      let stepped = false;
      while (accumRef.current >= 1) {
        accumRef.current -= 1;
        advanceManifoldStep();
        stepped = true;
      }
      if (stepped) {
        const now = performance.now();
        if (now - lastUiRef.current > 120) {
          lastUiRef.current = now;
          setStepUi(stepCountRef.current);
        }
      }
    },
    [advanceManifoldStep]
  );

  const handleRender = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const { width, height, dpr } = size;
    const vp = viewportRef.current;
    const pts = highDimRef.current;
    const N = pts.length;
    const colW = Math.floor(width / 3);
    const theme = getCanvasTheme();

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = theme.bg;
    ctx.fillRect(0, 0, width, height);

    const drawScatterPanel = (
      ox: number,
      pw: number,
      title: string,
      badgeCol: string,
      coords: Array<{ x: number; y: number }>
    ) => {
      ctx.save();
      ctx.beginPath();
      ctx.rect(ox, 0, pw, height);
      ctx.clip();

      // Auto-normalize coordinates to fit panel cleanly + apply user zoom
      let minX = Infinity;
      let maxX = -Infinity;
      let minY = Infinity;
      let maxY = -Infinity;
      for (const c of coords) {
        if (c.x < minX) minX = c.x;
        if (c.x > maxX) maxX = c.x;
        if (c.y < minY) minY = c.y;
        if (c.y > maxY) maxY = c.y;
      }
      const cx = (minX + maxX) * 0.5;
      const cy = (minY + maxY) * 0.5;
      const span = Math.max(1e-3, maxX - minX, maxY - minY);
      const baseScale = (Math.min(pw, height) * 0.68) / span;

      // Subtle crosshair
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.1)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(ox + pw * 0.5, 0);
      ctx.lineTo(ox + pw * 0.5, height);
      ctx.moveTo(ox, height * 0.5);
      ctx.lineTo(ox + pw, height * 0.5);
      ctx.stroke();

      for (let i = 0; i < coords.length; i++) {
        const pt = coords[i]!;
        const sx = ox + pw * 0.5 + (pt.x - cx - vp.centerX) * baseScale * vp.scale;
        const sy = height * 0.5 - (pt.y - cy - vp.centerY) * baseScale * vp.scale;
        ctx.fillStyle = pts[i]!.color;
        ctx.strokeStyle = theme.pointStroke;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(sx, sy, 4.3, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }

      ctx.fillStyle = theme.panelOverlay;
      ctx.strokeStyle = theme.panelBorder;
      ctx.beginPath();
      ctx.roundRect(ox + 10, 12, pw - 20, 28, 7);
      ctx.fill();
      ctx.stroke();
      ctx.font = 'bold 11px ui-monospace, monospace';
      ctx.fillStyle = badgeCol;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(title, ox + pw * 0.5, 26);

      ctx.restore();
    };

    const tsneCoords: Array<{ x: number; y: number }> = [];
    const umapCoords: Array<{ x: number; y: number }> = [];
    for (let i = 0; i < N; i++) {
      tsneCoords.push({ x: tsneYRef.current[i * 2] ?? 0, y: tsneYRef.current[i * 2 + 1] ?? 0 });
      umapCoords.push({ x: umapYRef.current[i * 2] ?? 0, y: umapYRef.current[i * 2 + 1] ?? 0 });
    }

    drawScatterPanel(0, colW, 'PCA (Linear)', theme.textMuted, pcaPtsRef.current);
    drawScatterPanel(colW, colW, `t-SNE (Perp=${perplexity})`, theme.curvePrimary, tsneCoords);
    drawScatterPanel(colW * 2, width - colW * 2, `UMAP (k=${nNeighbors})`, theme.curveSecondary, umapCoords);

    // Column dividers
    ctx.strokeStyle = theme.panelBorder;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(colW, 0);
    ctx.lineTo(colW, height);
    ctx.moveTo(colW * 2, 0);
    ctx.lineTo(colW * 2, height);
    ctx.stroke();

    ctx.restore();
  }, [size, viewportRef, vpVersion, perplexity, nNeighbors]);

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
    reportLabMetrics(16, {
      dataset,
      perplexity,
      nNeighbors,
      step: stepUi,
    });
  }, [dataset, perplexity, nNeighbors, stepUi]);
  useEffect(() => {
    if (stepSignal !== lastStepRef.current) {
      lastStepRef.current = stepSignal;
      advanceManifoldStep();
      setStepUi(stepCountRef.current);
      stepOnce();
    }
  }, [stepSignal, advanceManifoldStep, stepOnce]);

  const dragRef = useRef(false);
  const lastMouseRef = useRef({ x: 0, y: 0 });

  return (
    <div className="flex flex-col lg:flex-row w-full h-full overflow-hidden bg-[#090D16]">
      <aside className="w-full lg:w-[350px] shrink-0 bg-[#111827] border-b lg:border-b-0 lg:border-r border-[#1F2937] flex flex-col max-h-[46vh] lg:max-h-full overflow-y-auto">
        <SidebarDataImportBar
          activeImportName={activeImportName}
          rowCount={importedCount}
          onOpenImport={() => setImportOpen(true)}
          onRestoreSynthetic={() => initEmbeddings(true, true)}
        />

        <IntuitionCard
          bullets={[
            'Compare how linear PCA squashes the Swiss Roll or Concentric Rings while t-SNE & UMAP unwrap them.',
            'Adjust Perplexity in t-SNE to balance local neighborhood detail vs. global cluster structure.',
            'Adjust UMAP n_neighbors to control how tightly local manifold edges preserve global topology.',
          ]}
        />

        <div className="p-3.5 border-b border-[#1F2937] space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
              <Sparkles className="w-3.5 h-3.5 text-cyan-400" />
              Nonlinear Manifold Dataset
            </span>
            <button
              type="button"
              onClick={() => initEmbeddings(true)}
              className="inline-flex items-center gap-1 text-[11px] text-cyan-400 hover:text-cyan-300"
            >
              <RefreshCw className="w-3 h-3" /> Restart Race
            </button>
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            {([
              { id: 'swiss', label: 'Swiss Roll (3D)' },
              { id: 'rings', label: 'Concentric Rings' },
              { id: 'moons', label: 'Two Moons' },
              { id: 'star', label: '3-Cluster Star' },
            ] as Array<{ id: ManifoldDatasetId; label: string }>).map((d) => (
              <button
                key={d.id}
                type="button"
                onClick={() => onDatasetChange(d.id)}
                className={`py-1.5 px-2 rounded-lg text-xs font-medium border ${
                  dataset === d.id
                    ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                    : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                }`}
              >
                {d.label}
              </button>
            ))}
          </div>
        </div>

        <div className="p-3.5 space-y-3">
          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-cyan-300">t-SNE Perplexity</span>
              <span className="font-mono text-slate-200 tabular-nums">{perplexity}</span>
            </div>
            <input
              type="range"
              min={5}
              max={50}
              step={1}
              value={perplexity}
              onChange={(e) => onPerplexityChange(Number(e.target.value))}
              className="w-full"
            />
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-emerald-300">UMAP n_neighbors</span>
              <span className="font-mono text-slate-200 tabular-nums">{nNeighbors}</span>
            </div>
            <input
              type="range"
              min={3}
              max={30}
              step={1}
              value={nNeighbors}
              onChange={(e) => onNNeighborsChange(Number(e.target.value))}
              className="w-full"
            />
          </div>

          <div className="p-2.5 rounded-lg bg-[#0D1320] border border-[#1F2937] flex justify-between text-xs font-mono tabular-nums">
            <span className="text-slate-400">Step ({featureDimUi}D &rarr; 2D)</span>
            <span className="text-cyan-300 font-semibold">{stepUi} / 450</span>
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
              const dx = (e.clientX - lastMouseRef.current.x) * 0.005;
              const dy = (e.clientY - lastMouseRef.current.y) * 0.005;
              panByPixels(dx, dy);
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
            onClick={resetView}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#111827]/90 hover:bg-[#1E293B] border border-[#263246] text-xs text-slate-200 backdrop-blur-sm shadow-lg"
          >
            <RotateCcw className="w-3.5 h-3.5 text-cyan-400" />
            Reset View
          </button>
        </div>
      </div>

      <DataImportModal
        open={importOpen}
        onClose={() => setImportOpen(false)}
        labTitle="t-SNE vs. UMAP Manifolds"
        schema="manifold"
        initialDataset={droppedDataset}
        hasActiveImport={Boolean(activeImportName)}
        onRestoreSynthetic={() => initEmbeddings(true, true)}
        onApply={handleApplyImport}
      />
    </div>
  );
};
