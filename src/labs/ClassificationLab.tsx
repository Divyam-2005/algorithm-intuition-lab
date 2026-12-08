import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Brain,
  Brush,
  Move,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Trash2,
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
import { clamp, clampMagnitude, SAFE_LIMIT } from '../utils/safeMath';
import type {
  ClsActId,
  ClsDatasetId,
  ClsKernelId,
  ClsMetricId,
  ClsModelId,
} from '../utils/urlState';

export interface ClassificationLabProps {
  fpsTarget: FpsTarget;
  isPlaying: boolean;
  speed: number;
  stepSignal: number;
  resetSignal: number;
  dataset: ClsDatasetId;
  onDatasetChange: (d: ClsDatasetId) => void;
  noise: number;
  onNoiseChange: (n: number) => void;
  model: ClsModelId;
  onModelChange: (m: ClsModelId) => void;
  knnK: number;
  onKnnKChange: (k: number) => void;
  knnMetric: ClsMetricId;
  onKnnMetricChange: (m: ClsMetricId) => void;
  kernelType: ClsKernelId;
  onKernelTypeChange: (k: ClsKernelId) => void;
  gamma: number;
  onGammaChange: (g: number) => void;
  hiddenUnits: number;
  onHiddenUnitsChange: (h: number) => void;
  activation: ClsActId;
  onActivationChange: (a: ClsActId) => void;
  lr: number;
  onLrChange: (lr: number) => void;
  l2: number;
  onL2Change: (l2: number) => void;
  onTelemetry: (t: TelemetrySnapshot) => void;
}

interface DataPoint {
  x: number;
  y: number;
  label: 0 | 1;
  isVal: boolean;
}

interface MlpNetwork {
  hidden: number;
  w1: Float64Array; // [hidden * 2]
  b1: Float64Array; // [hidden]
  w2: Float64Array; // [hidden]
  b2: number;
  epoch: number;
  diverged: boolean;
  version: number;
}

interface KernelModel {
  alphas: Float64Array; // signed dual weights for training points
  bias: number;
  epoch: number;
  version: number;
}

interface AccSnapshot {
  trainAcc: number;
  valAcc: number;
  epoch: number;
  diverged: boolean;
  history: Array<{ train: number; val: number }>;
}

const DEFAULT_VP: Viewport2D = { centerX: 0, centerY: 0, scale: 95 };

function gaussRand(): number {
  const u1 = Math.max(1e-7, Math.random());
  const u2 = Math.random();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function generateDataset(kind: ClsDatasetId, noise: number): DataPoint[] {
  const pts: DataPoint[] = [];
  const total = 150;

  for (let i = 0; i < total; i++) {
    const label: 0 | 1 = i < total / 2 ? 0 : 1;
    const isVal = i % 5 === 0; // Stratified 20% validation split
    let x = 0;
    let y = 0;

    if (kind === 'moons') {
      const idx = i % (total / 2);
      const t = (idx / (total / 2)) * Math.PI;
      if (label === 0) {
        x = Math.cos(t) - 0.5;
        y = Math.sin(t) - 0.25;
      } else {
        x = 1 - Math.cos(t) - 0.5;
        y = 0.5 - Math.sin(t) - 0.25;
      }
      x *= 1.45;
      y *= 1.45;
    } else if (kind === 'circles') {
      const angle = Math.random() * Math.PI * 2;
      const r = label === 0 ? 0.65 + (Math.random() - 0.5) * 0.22 : 1.75 + (Math.random() - 0.5) * 0.28;
      x = r * Math.cos(angle);
      y = r * Math.sin(angle);
    } else if (kind === 'xor') {
      const quad = i % 4;
      const sx = quad === 0 || quad === 3 ? 1 : -1;
      const sy = quad === 0 || quad === 1 ? 1 : -1;
      const lbl: 0 | 1 = sx * sy > 0 ? 1 : 0;
      x = sx * (0.4 + Math.random() * 1.45);
      y = sy * (0.4 + Math.random() * 1.45);
      pts.push({
        x: x + gaussRand() * noise * 0.55,
        y: y + gaussRand() * noise * 0.55,
        label: lbl,
        isVal,
      });
      continue;
    } else if (kind === 'spiral') {
      const idx = i % (total / 2);
      const r = (idx / (total / 2)) * 2.1 + 0.15;
      const theta = (idx / (total / 2)) * Math.PI * 2.6 + (label === 1 ? Math.PI : 0);
      x = r * Math.cos(theta);
      y = r * Math.sin(theta);
    } else {
      // Linear + intentional outliers
      const u = (Math.random() - 0.5) * 3.6;
      const v = (Math.random() - 0.5) * 1.6 + (label === 1 ? 1.05 : -1.05);
      x = u * 0.85 - v * 0.45;
      y = u * 0.45 + v * 0.85;
      if (i % 29 === 0) {
        // Flip an outlier so high-k / low-regularization models reveal overfitting
        pts.push({
          x: x + gaussRand() * noise * 0.5,
          y: y + gaussRand() * noise * 0.5,
          label: label === 0 ? 1 : 0,
          isVal: false,
        });
        continue;
      }
    }

    pts.push({
      x: x + gaussRand() * noise * 0.65,
      y: y + gaussRand() * noise * 0.65,
      label,
      isVal,
    });
  }
  return pts;
}

function createMlp(hidden: number): MlpNetwork {
  const w1 = new Float64Array(hidden * 2);
  const b1 = new Float64Array(hidden);
  const w2 = new Float64Array(hidden);
  const scale1 = Math.sqrt(2 / 2);
  const scale2 = Math.sqrt(2 / Math.max(1, hidden));
  for (let i = 0; i < w1.length; i++) w1[i] = gaussRand() * scale1;
  for (let i = 0; i < b1.length; i++) b1[i] = (Math.random() - 0.5) * 0.2;
  for (let i = 0; i < w2.length; i++) w2[i] = gaussRand() * scale2;
  return {
    hidden,
    w1,
    b1,
    w2,
    b2: 0,
    epoch: 0,
    diverged: false,
    version: 1,
  };
}

function actFn(z: number, kind: ClsActId): number {
  if (kind === 'relu') return z > 0 ? z : 0;
  if (kind === 'sigmoid') return 1 / (1 + Math.exp(-clamp(z, -40, 40)));
  return Math.tanh(clamp(z, -20, 20));
}

function actDeriv(z: number, a: number, kind: ClsActId): number {
  if (kind === 'relu') return z > 0 ? 1 : 0;
  if (kind === 'sigmoid') return a * (1 - a);
  return 1 - a * a;
}

function evalKernel(
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  kind: ClsKernelId,
  gamma: number
): number {
  if (kind === 'linear') return x1 * x2 + y1 * y2;
  if (kind === 'poly') return Math.pow(1 + 0.45 * (x1 * x2 + y1 * y2), 3);
  const d2 = (x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2);
  return Math.exp(-gamma * d2);
}

export const ClassificationLab: React.FC<ClassificationLabProps> = ({
  fpsTarget,
  isPlaying,
  speed,
  stepSignal,
  resetSignal,
  dataset,
  onDatasetChange,
  noise,
  onNoiseChange,
  model,
  onModelChange,
  knnK,
  onKnnKChange,
  knnMetric,
  onKnnMetricChange,
  kernelType,
  onKernelTypeChange,
  gamma,
  onGammaChange,
  hiddenUnits,
  onHiddenUnitsChange,
  activation,
  onActivationChange,
  lr,
  onLrChange,
  l2,
  onL2Change,
  onTelemetry,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const accCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenKeyRef = useRef<string>('');

  const size = useHiDPICanvas(canvasRef);
  const spaceDown = useSpacePanKey();
  const { viewportRef, version: vpVersion, resetView, zoomAt, panByPixels, bindTouchGestures } =
    useViewportPanZoom(DEFAULT_VP);

  const [brushMode, setBrushMode] = useState<'0' | '1' | 'pan'>('0');
  const pointsRef = useRef<DataPoint[]>(generateDataset(dataset, noise));
  const [dataVersion, setDataVersion] = useState(1);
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

  const mlpRef = useRef<MlpNetwork>(createMlp(hiddenUnits));
  const kernelRef = useRef<KernelModel>({
    alphas: new Float64Array(pointsRef.current.length),
    bias: 0,
    epoch: 0,
    version: 1,
  });

  const [metrics, setMetrics] = useState<AccSnapshot>({
    trainAcc: 0.5,
    valAcc: 0.5,
    epoch: 0,
    diverged: false,
    history: [],
  });

  const configRef = useRef({
    model,
    knnK,
    knnMetric,
    kernelType,
    gamma,
    hiddenUnits,
    activation,
    lr,
    l2,
  });
  configRef.current = {
    model,
    knnK,
    knnMetric,
    kernelType,
    gamma,
    hiddenUnits,
    activation,
    lr,
    l2,
  };

  // Regenerate dataset when preset or noise changes
  const regeneratePoints = useCallback(() => {
    isImportedRef.current = false;
    setActiveImportName(null);
    const pts = generateDataset(dataset, noise);
    pointsRef.current = pts;
    mlpRef.current = createMlp(configRef.current.hiddenUnits);
    kernelRef.current = {
      alphas: new Float64Array(pts.length),
      bias: 0,
      epoch: 0,
      version: kernelRef.current.version + 1,
    };
    offscreenKeyRef.current = '';
    setDataVersion((v) => v + 1);
  }, [dataset, noise, setActiveImportName]);

  useEffect(() => {
    if (isImportedRef.current) return;
    regeneratePoints();
  }, [regeneratePoints]);

  const handleApplyImport = useCallback(
    (payload: DataImportApplyPayload) => {
      const raw = payload.points2D ?? [];
      const capped =
        raw.length > 400
          ? Array.from({ length: 400 }, (_, i) => raw[Math.floor((i * raw.length) / 400)]!)
          : raw;
      const pts: DataPoint[] = capped.map((p, idx) => ({
        x: p.x,
        y: p.y,
        label: p.label,
        isVal: idx % 5 === 0,
      }));
      isImportedRef.current = true;
      pointsRef.current = pts;
      mlpRef.current = createMlp(configRef.current.hiddenUnits);
      kernelRef.current = {
        alphas: new Float64Array(pts.length),
        bias: 0,
        epoch: 0,
        version: kernelRef.current.version + 1,
      };
      offscreenKeyRef.current = '';
      setActiveImportName(payload.datasetName);
      setImportedCount(pts.length);
      setDataVersion((v) => v + 1);
    },
    [setActiveImportName, setImportedCount]
  );

  // Reset MLP when hiddenUnits changes
  useEffect(() => {
    mlpRef.current = createMlp(hiddenUnits);
    offscreenKeyRef.current = '';
  }, [hiddenUnits, activation]);

  // Reset kernel alphas when kernel params change
  useEffect(() => {
    kernelRef.current = {
      alphas: new Float64Array(pointsRef.current.length),
      bias: 0,
      epoch: 0,
      version: kernelRef.current.version + 1,
    };
    offscreenKeyRef.current = '';
  }, [kernelType, gamma]);

  // Global reset signal
  const lastResetRef = useRef(resetSignal);
  useEffect(() => {
    if (resetSignal !== lastResetRef.current) {
      lastResetRef.current = resetSignal;
      mlpRef.current = createMlp(configRef.current.hiddenUnits);
      kernelRef.current = {
        alphas: new Float64Array(pointsRef.current.length),
        bias: 0,
        epoch: 0,
        version: kernelRef.current.version + 1,
      };
      offscreenKeyRef.current = '';
      setMetrics((m) => ({ ...m, epoch: 0, diverged: false, history: [] }));
    }
  }, [resetSignal]);

  // Unified prediction function P(y=1 | x, y)
  const predictProb = useCallback((x: number, y: number): number => {
    const cfg = configRef.current;
    const pts = pointsRef.current;

    if (cfg.model === 'knn') {
      const trainPts = pts.filter((p) => !p.isVal);
      if (trainPts.length === 0) return 0.5;
      const k = Math.min(cfg.knnK, trainPts.length);
      const dists = trainPts.map((p) => ({
        d:
          cfg.knnMetric === 'euclidean'
            ? Math.hypot(x - p.x, y - p.y)
            : Math.abs(x - p.x) + Math.abs(y - p.y),
        label: p.label,
      }));
      dists.sort((a, b) => a.d - b.d);
      let c1 = 0;
      for (let i = 0; i < k; i++) c1 += dists[i]!.label;
      return c1 / k;
    }

    if (cfg.model === 'kernel') {
      const km = kernelRef.current;
      let score = km.bias;
      const n = Math.min(pts.length, km.alphas.length);
      for (let i = 0; i < n; i++) {
        const a = km.alphas[i]!;
        if (Math.abs(a) < 1e-6) continue;
        const p = pts[i]!;
        score += a * evalKernel(p.x, p.y, x, y, cfg.kernelType, cfg.gamma);
      }
      return 1 / (1 + Math.exp(-clamp(score, -25, 25)));
    }

    // MLP forward pass
    const net = mlpRef.current;
    let out = net.b2;
    for (let h = 0; h < net.hidden; h++) {
      const z = net.w1[h * 2]! * x + net.w1[h * 2 + 1]! * y + net.b1[h]!;
      const a = actFn(z, cfg.activation);
      out += net.w2[h]! * a;
    }
    return 1 / (1 + Math.exp(-clamp(out, -30, 30)));
  }, []);

  const computeAccuracies = useCallback((): { trainAcc: number; valAcc: number } => {
    const pts = pointsRef.current;
    let trOk = 0;
    let trTot = 0;
    let vaOk = 0;
    let vaTot = 0;
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i]!;
      const pred: 0 | 1 = predictProb(p.x, p.y) >= 0.5 ? 1 : 0;
      if (p.isVal) {
        vaTot++;
        if (pred === p.label) vaOk++;
      } else {
        trTot++;
        if (pred === p.label) trOk++;
      }
    }
    return {
      trainAcc: trTot > 0 ? trOk / trTot : 0,
      valAcc: vaTot > 0 ? vaOk / vaTot : trTot > 0 ? trOk / trTot : 0,
    };
  }, [predictProb]);

  // Recompute accuracy immediately for non-iterative / parameter changes
  useEffect(() => {
    const { trainAcc, valAcc } = computeAccuracies();
    setMetrics((prev) => ({
      trainAcc,
      valAcc,
      epoch:
        model === 'mlp'
          ? mlpRef.current.epoch
          : model === 'kernel'
          ? kernelRef.current.epoch
          : 0,
      diverged: model === 'mlp' ? mlpRef.current.diverged : false,
      history: model === 'knn' ? [] : prev.history,
    }));
    offscreenKeyRef.current = '';
  }, [model, knnK, knnMetric, kernelType, gamma, dataVersion, computeAccuracies]);

  // One training epoch step for MLP or Dual Kernel Classifier
  const stepTraining = useCallback(() => {
    const cfg = configRef.current;
    const pts = pointsRef.current;
    const trainIndices: number[] = [];
    for (let i = 0; i < pts.length; i++) {
      if (!pts[i]!.isVal) trainIndices.push(i);
    }
    if (trainIndices.length === 0) return false;

    if (cfg.model === 'mlp') {
      const net = mlpRef.current;
      if (net.diverged) return false;

      const H = net.hidden;
      const dw1 = new Float64Array(H * 2);
      const db1 = new Float64Array(H);
      const dw2 = new Float64Array(H);
      let db2 = 0;

      const hiddenZ = new Float64Array(H);
      const hiddenA = new Float64Array(H);
      const nTr = trainIndices.length;

      for (let idx = 0; idx < nTr; idx++) {
        const p = pts[trainIndices[idx]!]!;
        let out = net.b2;
        for (let h = 0; h < H; h++) {
          const z = net.w1[h * 2]! * p.x + net.w1[h * 2 + 1]! * p.y + net.b1[h]!;
          const a = actFn(z, cfg.activation);
          hiddenZ[h] = z;
          hiddenA[h] = a;
          out += net.w2[h]! * a;
        }
        const prob = 1 / (1 + Math.exp(-clamp(out, -30, 30)));
        const dz2 = prob - p.label; // BCE + sigmoid gradient
        db2 += dz2;
        for (let h = 0; h < H; h++) {
          dw2[h]! += dz2 * hiddenA[h]!;
          const da = dz2 * net.w2[h]!;
          const dz1 = da * actDeriv(hiddenZ[h]!, hiddenA[h]!, cfg.activation);
          db1[h]! += dz1;
          dw1[h * 2]! += dz1 * p.x;
          dw1[h * 2 + 1]! += dz1 * p.y;
        }
      }

      const invN = 1 / nTr;
      const stepLr = cfg.lr;
      const reg = cfg.l2;

      // Update & divergence check
      const nextB2 = net.b2 - stepLr * (db2 * invN);
      if (!Number.isFinite(nextB2) || Math.abs(nextB2) > SAFE_LIMIT) {
        net.diverged = true;
        return true;
      }
      net.b2 = clampMagnitude(nextB2, SAFE_LIMIT);

      for (let h = 0; h < H; h++) {
        const nw2 = net.w2[h]! - stepLr * (dw2[h]! * invN + reg * net.w2[h]!);
        const nb1 = net.b1[h]! - stepLr * (db1[h]! * invN);
        const nw10 = net.w1[h * 2]! - stepLr * (dw1[h * 2]! * invN + reg * net.w1[h * 2]!);
        const nw11 = net.w1[h * 2 + 1]! - stepLr * (dw1[h * 2 + 1]! * invN + reg * net.w1[h * 2 + 1]!);

        if (
          !Number.isFinite(nw2) ||
          !Number.isFinite(nb1) ||
          !Number.isFinite(nw10) ||
          !Number.isFinite(nw11) ||
          Math.abs(nw2) > 400 ||
          Math.abs(nw10) > 400 ||
          Math.abs(nw11) > 400
        ) {
          net.diverged = true;
          return true;
        }
        net.w2[h] = clampMagnitude(nw2, SAFE_LIMIT);
        net.b1[h] = clampMagnitude(nb1, SAFE_LIMIT);
        net.w1[h * 2] = clampMagnitude(nw10, SAFE_LIMIT);
        net.w1[h * 2 + 1] = clampMagnitude(nw11, SAFE_LIMIT);
      }

      net.epoch += 1;
      net.version += 1;
      return true;
    }

    if (cfg.model === 'kernel') {
      const km = kernelRef.current;
      if (km.alphas.length !== pts.length) {
        km.alphas = new Float64Array(pts.length);
      }
      if (km.epoch >= 120) return false;
      const stepEta = 0.06;
      const regC = 0.015;
      for (let t = 0; t < trainIndices.length; t++) {
        const i = trainIndices[t]!;
        const pi = pts[i]!;
        const ySigned = pi.label === 1 ? 1 : -1;
        let f = km.bias;
        for (let t2 = 0; t2 < trainIndices.length; t2++) {
          const j = trainIndices[t2]!;
          const a = km.alphas[j]!;
          if (Math.abs(a) < 1e-6) continue;
          const pj = pts[j]!;
          f += a * evalKernel(pj.x, pj.y, pi.x, pi.y, cfg.kernelType, cfg.gamma);
        }
        // Soft-margin hinge loss gradient in dual space
        if (ySigned * f < 1.0) {
          km.alphas[i] = clamp(km.alphas[i]! + stepEta * ySigned, -6, 6);
          km.bias = clamp(km.bias + stepEta * 0.25 * ySigned, -6, 6);
        } else {
          km.alphas[i] = km.alphas[i]! * (1 - regC * stepEta);
        }
      }
      km.epoch += 1;
      km.version += 1;
      return true;
    }

    return false;
  }, []);

  const stepAccumRef = useRef(0);
  const lastUiSyncRef = useRef(0);

  const handleFixedStep = useCallback(
    (dt: number) => {
      const cfg = configRef.current;
      if (cfg.model === 'knn') return;
      const rate = cfg.model === 'mlp' ? 40 : 25;
      stepAccumRef.current += dt * rate;
      let changed = false;
      while (stepAccumRef.current >= 1) {
        stepAccumRef.current -= 1;
        if (stepTraining()) changed = true;
      }

      if (changed) {
        const now = performance.now();
        if (now - lastUiSyncRef.current > 100) {
          lastUiSyncRef.current = now;
          const { trainAcc, valAcc } = computeAccuracies();
          const ep = cfg.model === 'mlp' ? mlpRef.current.epoch : kernelRef.current.epoch;
          const div = cfg.model === 'mlp' ? mlpRef.current.diverged : false;
          setMetrics((prev) => {
            const nextHist = [...prev.history, { train: trainAcc, val: valAcc }];
            if (nextHist.length > 140) nextHist.shift();
            return {
              trainAcc,
              valAcc,
              epoch: ep,
              diverged: div,
              history: nextHist,
            };
          });
        }
      }
    },
    [stepTraining, computeAccuracies]
  );

  useEffect(() => {
    reportLabMetrics(4, {
      model,
      dataset,
      trainAcc: metrics.trainAcc,
      valAcc: metrics.valAcc,
      overfittingGap: metrics.trainAcc - metrics.valAcc,
      epoch: metrics.epoch,
      diverged: metrics.diverged,
    });
  }, [model, dataset, metrics.trainAcc, metrics.valAcc, metrics.epoch, metrics.diverged]);

  // Render accuracy history sparkline
  useEffect(() => {
    const sc = accCanvasRef.current;
    if (!sc) return;
    const ctx = sc.getContext('2d');
    if (!ctx) return;
    const w = sc.width;
    const h = sc.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#090D16';
    ctx.fillRect(0, 0, w, h);

    // 50% and 100% guides
    ctx.strokeStyle = 'rgba(148,163,184,0.12)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h * 0.5);
    ctx.lineTo(w, h * 0.5);
    ctx.stroke();

    const hist = metrics.history;
    if (hist.length < 2) return;

    const drawLine = (key: 'train' | 'val', color: string) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.7;
      ctx.beginPath();
      for (let i = 0; i < hist.length; i++) {
        const px = 4 + (i / (hist.length - 1)) * (w - 8);
        const py = h - 4 - hist[i]![key] * (h - 8);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    };

    drawLine('train', '#22d3ee');
    drawLine('val', '#fbbf24');
  }, [metrics.history]);

  // Main Canvas Render with Offscreen Probability Heatmap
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

    const modelVer =
      model === 'mlp'
        ? `m${mlpRef.current.version}`
        : model === 'kernel'
        ? `k${kernelRef.current.version}`
        : `knn${knnK}${knnMetric}`;
    const offKey = `${theme.mode}|${model}|${modelVer}|${dataVersion}|${vp.centerX.toFixed(4)}|${vp.centerY.toFixed(4)}|${vp.scale.toFixed(2)}|${width}x${height}`;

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
        const probs = new Float32Array((cols + 1) * (rows + 1));

        for (let r = 0; r <= rows; r++) {
          const wy = vp.centerY - (r * step - height * 0.5) / vp.scale;
          for (let c = 0; c <= cols; c++) {
            const wx = vp.centerX + (c * step - width * 0.5) / vp.scale;
            probs[r * (cols + 1) + c] = predictProb(wx, wy);
          }
        }

        // Fill probability heatmap
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            const p = probs[r * (cols + 1) + c]!;
            if (!Number.isFinite(p)) continue;
            const conf = Math.abs(p - 0.5) * 2; // 0..1
            const alpha = 0.08 + conf * 0.34;
            if (p < 0.5) {
              octx.fillStyle = `rgba(34, 211, 238, ${alpha.toFixed(3)})`;
            } else {
              octx.fillStyle = `rgba(251, 113, 133, ${alpha.toFixed(3)})`;
            }
            octx.fillRect(c * step, r * step, step, step);
          }
        }

        // Crisp P = 0.5 decision contour via Marching Squares
        octx.strokeStyle = theme.boundaryStroke;
        octx.lineWidth = 2;
        octx.beginPath();
        const interp = (a: number, b: number) => {
          const d = a - b;
          return Math.abs(d) < 1e-6 ? 0.5 : clamp(a / d, 0, 1);
        };
        for (let r = 0; r < rows; r++) {
          const sy = r * step;
          for (let c = 0; c < cols; c++) {
            const sx = c * step;
            const v0 = probs[r * (cols + 1) + c]! - 0.5;
            const v1 = probs[r * (cols + 1) + c + 1]! - 0.5;
            const v2 = probs[(r + 1) * (cols + 1) + c + 1]! - 0.5;
            const v3 = probs[(r + 1) * (cols + 1) + c]! - 0.5;
            const state = (v0 > 0 ? 8 : 0) | (v1 > 0 ? 4 : 0) | (v2 > 0 ? 2 : 0) | (v3 > 0 ? 1 : 0);
            if (state === 0 || state === 15) continue;

            const top = { x: sx + interp(v0, v1) * step, y: sy };
            const right = { x: sx + step, y: sy + interp(v1, v2) * step };
            const bottom = { x: sx + interp(v3, v2) * step, y: sy + step };
            const left = { x: sx, y: sy + interp(v0, v3) * step };
            const seg = (a: { x: number; y: number }, b: { x: number; y: number }) => {
              octx.moveTo(a.x, a.y);
              octx.lineTo(b.x, b.y);
            };
            switch (state) {
              case 1:
              case 14:
                seg(left, bottom);
                break;
              case 2:
              case 13:
                seg(bottom, right);
                break;
              case 3:
              case 12:
                seg(left, right);
                break;
              case 4:
              case 11:
                seg(top, right);
                break;
              case 5:
                seg(top, left);
                seg(bottom, right);
                break;
              case 6:
              case 9:
                seg(top, bottom);
                break;
              case 7:
              case 8:
                seg(top, left);
                break;
              case 10:
                seg(top, right);
                seg(left, bottom);
                break;
            }
          }
        }
        octx.stroke();
      }
    }

    ctx.drawImage(off, 0, 0, width, height);
    drawScientificGrid(ctx, width, height, vp);

    // Draw training (solid) and validation (hollow ring) points
    const pts = pointsRef.current;
    const km = kernelRef.current;
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i]!;
      const sp = worldToScreen(p.x, p.y, vp, width, height);
      const col = p.label === 0 ? theme.curvePrimary : theme.curveAccent;

      // Support vector ring for kernel classifier
      if (model === 'kernel' && !p.isVal && Math.abs(km.alphas[i] ?? 0) > 0.2) {
        ctx.save();
        ctx.strokeStyle = '#fbbf24';
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.arc(sp.sx, sp.sy, 8.5, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }

      ctx.save();
      if (p.isVal) {
        ctx.fillStyle = theme.bg;
        ctx.strokeStyle = col;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        ctx.arc(sp.sx, sp.sy, 5, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      } else {
        ctx.fillStyle = col;
        ctx.strokeStyle = theme.pointStroke;
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.arc(sp.sx, sp.sy, 4.8, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      }
      ctx.restore();
    }

    ctx.restore();
  }, [size, viewportRef, vpVersion, model, knnK, knnMetric, dataVersion, predictProb]);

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
      stepTraining();
      const { trainAcc, valAcc } = computeAccuracies();
      setMetrics((prev) => ({
        trainAcc,
        valAcc,
        epoch: model === 'mlp' ? mlpRef.current.epoch : kernelRef.current.epoch,
        diverged: model === 'mlp' ? mlpRef.current.diverged : false,
        history: [...prev.history, { train: trainAcc, val: valAcc }].slice(-140),
      }));
      stepOnce();
    }
  }, [stepSignal, stepTraining, computeAccuracies, model, stepOnce]);

  // Painting & Pan/Zoom Interactions
  const dragModeRef = useRef<'none' | 'paint' | 'pan'>('none');
  const lastMouseRef = useRef({ x: 0, y: 0 });
  const lastPaintPosRef = useRef<{ x: number; y: number }>({ x: -999, y: -999 });

  const paintPointAt = (sx: number, sy: number) => {
    if (brushMode === 'pan') return;
    if (Math.hypot(sx - lastPaintPosRef.current.x, sy - lastPaintPosRef.current.y) < 14) {
      return;
    }
    lastPaintPosRef.current = { x: sx, y: sy };
    const { wx, wy } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
    const label: 0 | 1 = brushMode === '0' ? 0 : 1;
    const isVal = pointsRef.current.length % 5 === 0;
    pointsRef.current.push({ x: wx, y: wy, label, isVal });
    if (kernelRef.current.alphas.length < pointsRef.current.length) {
      const nextA = new Float64Array(pointsRef.current.length);
      nextA.set(kernelRef.current.alphas);
      kernelRef.current.alphas = nextA;
    }
    offscreenKeyRef.current = '';
    setDataVersion((v) => v + 1);
  };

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

    if (e.button === 1 || spaceDown || brushMode === 'pan') {
      dragModeRef.current = 'pan';
      return;
    }
    dragModeRef.current = 'paint';
    lastPaintPosRef.current = { x: -999, y: -999 };
    paintPointAt(sx, sy);
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const sx = e.clientX - rect.left;
    const sy = e.clientY - rect.top;
    const dx = sx - lastMouseRef.current.x;
    const dy = sy - lastMouseRef.current.y;
    lastMouseRef.current = { x: sx, y: sy };

    if (dragModeRef.current === 'pan') {
      panByPixels(dx, dy);
    } else if (dragModeRef.current === 'paint') {
      paintPointAt(sx, sy);
    }
  };

  const handleMouseUp = () => {
    dragModeRef.current = 'none';
  };

  const overfittingGap = metrics.trainAcc - metrics.valAcc;
  const isOverfitting = overfittingGap > 0.15;

  return (
    <div className="flex flex-col lg:flex-row w-full h-full overflow-hidden bg-[#090D16]">
      {/* Left Sidebar */}
      <aside className="w-full lg:w-[365px] shrink-0 bg-[#111827] border-b lg:border-b-0 lg:border-r border-[#1F2937] flex flex-col max-h-[46vh] lg:max-h-full overflow-y-auto">
        <SidebarDataImportBar
          activeImportName={activeImportName}
          rowCount={importedCount}
          onOpenImport={() => setImportOpen(true)}
          onRestoreSynthetic={regeneratePoints}
        />

        {/* Dataset & Painter */}
        <div className="p-3.5 border-b border-[#1F2937] space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Dataset &amp; Painter (80% Train / 20% Val)
            </span>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={regeneratePoints}
                className="p-1 rounded bg-[#0D1320] hover:bg-[#192338] border border-[#1F2937] text-cyan-300"
                title="Regenerate dataset"
              >
                <RefreshCw className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() => {
                  pointsRef.current = [];
                  kernelRef.current = { alphas: new Float64Array(0), bias: 0, epoch: 0, version: kernelRef.current.version + 1 };
                  offscreenKeyRef.current = '';
                  setDataVersion((v) => v + 1);
                }}
                className="p-1 rounded bg-[#0D1320] hover:bg-rose-500/20 border border-[#1F2937] text-slate-400 hover:text-rose-300"
                title="Clear all points"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>

          <div className="grid grid-cols-3 gap-1.5">
            {([
              { id: 'moons', label: 'Two Moons' },
              { id: 'circles', label: 'Circles' },
              { id: 'xor', label: 'XOR' },
              { id: 'spiral', label: 'Spiral' },
              { id: 'linear', label: 'Linear+Out' },
            ] as Array<{ id: ClsDatasetId; label: string }>).map((d) => (
              <button
                key={d.id}
                type="button"
                onClick={() => onDatasetChange(d.id)}
                className={`px-2 py-1 rounded-md text-[11px] font-medium border ${
                  dataset === d.id
                    ? 'bg-cyan-500/15 text-cyan-300 border-cyan-500/45'
                    : 'bg-[#0D1320] text-slate-400 hover:text-slate-200 border-[#1F2937]'
                }`}
              >
                {d.label}
              </button>
            ))}
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-300">Dataset Noise</span>
              <span className="font-mono text-cyan-300 tabular-nums">{noise.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0}
              max={0.6}
              step={0.02}
              value={noise}
              onChange={(e) => onNoiseChange(Number(e.target.value))}
              className="w-full"
            />
          </div>

          {/* Paint Brush Selector */}
          <div className="grid grid-cols-3 gap-1.5 pt-0.5">
            <button
              type="button"
              onClick={() => setBrushMode('0')}
              className={`inline-flex items-center justify-center gap-1.5 py-1.5 rounded-lg text-xs font-medium border ${
                brushMode === '0'
                  ? 'bg-cyan-500/20 text-cyan-200 border-cyan-400/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              <Brush className="w-3 h-3 text-cyan-400" /> Class 0
            </button>
            <button
              type="button"
              onClick={() => setBrushMode('1')}
              className={`inline-flex items-center justify-center gap-1.5 py-1.5 rounded-lg text-xs font-medium border ${
                brushMode === '1'
                  ? 'bg-rose-500/20 text-rose-200 border-rose-400/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              <Brush className="w-3 h-3 text-rose-400" /> Class 1
            </button>
            <button
              type="button"
              onClick={() => setBrushMode('pan')}
              className={`inline-flex items-center justify-center gap-1.5 py-1.5 rounded-lg text-xs font-medium border ${
                brushMode === 'pan'
                  ? 'bg-slate-700/40 text-white border-slate-400/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              <Move className="w-3 h-3" /> Pan
            </button>
          </div>
        </div>

        {/* Classifier Model Selector & Hyperparams */}
        <div className="p-3.5 border-b border-[#1F2937] space-y-3">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
            <Brain className="w-3.5 h-3.5 text-cyan-400" />
            Classifier Architecture
          </div>

          <div className="grid grid-cols-3 gap-1.5">
            {([
              { id: 'knn', label: 'k-NN' },
              { id: 'kernel', label: 'Kernel SVM' },
              { id: 'mlp', label: '2-Layer MLP' },
            ] as Array<{ id: ClsModelId; label: string }>).map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => onModelChange(m.id)}
                className={`py-1.5 rounded-lg text-xs font-medium border ${
                  model === m.id
                    ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                    : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>

          {model === 'knn' && (
            <div className="space-y-2.5">
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-300">Neighbors (k)</span>
                  <span className="font-mono text-cyan-300 tabular-nums">{knnK}</span>
                </div>
                <input
                  type="range"
                  min={1}
                  max={25}
                  step={1}
                  value={knnK}
                  onChange={(e) => onKnnKChange(Number(e.target.value))}
                  className="w-full"
                />
              </div>
              <div className="flex gap-1.5">
                {(['euclidean', 'manhattan'] as ClsMetricId[]).map((met) => (
                  <button
                    key={met}
                    type="button"
                    onClick={() => onKnnMetricChange(met)}
                    className={`flex-1 py-1 rounded text-xs capitalize border ${
                      knnMetric === met
                        ? 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40'
                        : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                    }`}
                  >
                    {met}
                  </button>
                ))}
              </div>
            </div>
          )}

          {model === 'kernel' && (
            <div className="space-y-2.5">
              <div className="flex gap-1.5">
                {(['linear', 'poly', 'rbf'] as ClsKernelId[]).map((k) => (
                  <button
                    key={k}
                    type="button"
                    onClick={() => onKernelTypeChange(k)}
                    className={`flex-1 py-1 rounded text-xs uppercase font-medium border ${
                      kernelType === k
                        ? 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40'
                        : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                    }`}
                  >
                    {k}
                  </button>
                ))}
              </div>
              {kernelType === 'rbf' && (
                <div>
                  <div className="flex justify-between text-xs mb-1">
                    <span className="text-slate-300">RBF Gamma (γ)</span>
                    <span className="font-mono text-cyan-300 tabular-nums">{gamma.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    min={0.1}
                    max={8.0}
                    step={0.1}
                    value={gamma}
                    onChange={(e) => onGammaChange(Number(e.target.value))}
                    className="w-full"
                  />
                </div>
              )}
              <p className="text-[11px] text-slate-400">
                Gold rings highlight active support points.
              </p>
            </div>
          )}

          {model === 'mlp' && (
            <div className="space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <div className="flex gap-1 flex-1">
                  {(['tanh', 'relu', 'sigmoid'] as ClsActId[]).map((a) => (
                    <button
                      key={a}
                      type="button"
                      onClick={() => onActivationChange(a)}
                      className={`flex-1 py-1 rounded text-[11px] capitalize border ${
                        activation === a
                          ? 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40'
                          : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                      }`}
                    >
                      {a}
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  onClick={() => {
                    mlpRef.current = createMlp(hiddenUnits);
                    offscreenKeyRef.current = '';
                    setMetrics((m) => ({ ...m, epoch: 0, diverged: false, history: [] }));
                  }}
                  className="px-2 py-1 rounded bg-[#0D1320] hover:bg-[#192338] border border-[#263246] text-[11px] text-cyan-300"
                >
                  Re-init
                </button>
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-300">Hidden Neurons</span>
                  <span className="font-mono text-cyan-300 tabular-nums">{hiddenUnits}</span>
                </div>
                <input
                  type="range"
                  min={2}
                  max={16}
                  step={1}
                  value={hiddenUnits}
                  onChange={(e) => onHiddenUnitsChange(Number(e.target.value))}
                  className="w-full"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-300">Learning Rate (α)</span>
                  <span className="font-mono text-cyan-300 tabular-nums">{lr.toFixed(3)}</span>
                </div>
                <input
                  type="range"
                  min={0.005}
                  max={0.8}
                  step={0.005}
                  value={lr}
                  onChange={(e) => onLrChange(Number(e.target.value))}
                  className="w-full"
                />
              </div>

              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-300">L₂ Weight Decay (λ)</span>
                  <span className="font-mono text-cyan-300 tabular-nums">{l2.toFixed(4)}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={0.1}
                  step={0.001}
                  value={l2}
                  onChange={(e) => onL2Change(Number(e.target.value))}
                  className="w-full"
                />
              </div>
            </div>
          )}
        </div>

        {/* Accuracy Telemetry & Overfitting Alert */}
        <div className="p-3.5 space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Train vs. Validation Accuracy
            </span>
            {model !== 'knn' && (
              <span className="font-mono text-[11px] text-slate-400 tabular-nums">
                Epoch {metrics.epoch}
              </span>
            )}
          </div>

          <div className="grid grid-cols-2 gap-2">
            <div className="p-2 rounded-lg bg-[#0D1320] border border-[#1F2937]">
              <div className="text-[10px] text-cyan-400">Train Acc (Solid)</div>
              <div className="font-mono text-base font-bold text-slate-100 tabular-nums">
                {(metrics.trainAcc * 100).toFixed(1)}%
              </div>
            </div>
            <div className="p-2 rounded-lg bg-[#0D1320] border border-[#1F2937]">
              <div className="text-[10px] text-amber-400">Val Acc (Hollow)</div>
              <div className="font-mono text-base font-bold text-slate-100 tabular-nums">
                {(metrics.valAcc * 100).toFixed(1)}%
              </div>
            </div>
          </div>

          {metrics.diverged && (
            <div className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg bg-rose-500/20 border border-rose-500/45 text-rose-300 text-xs font-medium">
              <AlertTriangle className="w-4 h-4 shrink-0" />
              <span>Diverged (LR too high) — Lower α &amp; Re-init</span>
            </div>
          )}

          {isOverfitting && (
            <div className="flex items-center gap-2 px-2.5 py-1.5 rounded-lg bg-amber-500/20 border border-amber-500/45 text-amber-200 text-xs font-medium">
              <Sparkles className="w-4 h-4 shrink-0 text-amber-400" />
              <span>
                Overfitting Alert: Train exceeds Val by {(overfittingGap * 100).toFixed(1)}%
              </span>
            </div>
          )}

          <canvas
            ref={accCanvasRef}
            width={325}
            height={72}
            className="w-full h-[72px] rounded-lg border border-[#1F2937]"
          />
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
            onStart: (sx, sy) => {
              if (brushMode === 'pan') return false;
              dragModeRef.current = 'paint';
              lastPaintPosRef.current = { x: -999, y: -999 };
              paintPointAt(sx, sy);
              return true;
            },
            onMove: (sx, sy) => {
              if (dragModeRef.current === 'paint') paintPointAt(sx, sy);
            },
            onEnd: () => {
              dragModeRef.current = 'none';
            },
            onCancel: () => {
              dragModeRef.current = 'none';
            },
          })}
          className={`w-full h-full block ${
            spaceDown || brushMode === 'pan' ? 'cursor-grab active:cursor-grabbing' : 'cursor-crosshair'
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
          Click/drag to paint points &bull; Hollow rings = 20% Validation &bull; Space+Drag to pan
        </div>
      </div>

      <DataImportModal
        open={importOpen}
        onClose={() => setImportOpen(false)}
        labTitle="ML Classification & Kernels"
        schema="xy_label"
        initialDataset={droppedDataset}
        hasActiveImport={Boolean(activeImportName)}
        onRestoreSynthetic={regeneratePoints}
        onApply={handleApplyImport}
      />
    </div>
  );
};
