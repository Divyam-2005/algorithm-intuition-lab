import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Brush,
  GitBranch,
  Move,
  RefreshCw,
  RotateCcw,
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
import { clamp } from '../utils/safeMath';
import type { TreeDatasetId, TreeModeId } from '../utils/urlState';

export interface TreesEnsemblesLabProps {
  fpsTarget: FpsTarget;
  isPlaying: boolean;
  speed: number;
  stepSignal: number;
  resetSignal: number;
  mode: TreeModeId;
  onModeChange: (m: TreeModeId) => void;
  maxDepth: number;
  onMaxDepthChange: (d: number) => void;
  treeCount: number;
  onTreeCountChange: (c: number) => void;
  dataset: TreeDatasetId;
  onDatasetChange: (d: TreeDatasetId) => void;
  onTelemetry: (t: TelemetrySnapshot) => void;
}

interface TreePoint {
  x: number;
  y: number;
  label: 0 | 1;
}

interface TreeNode {
  isLeaf: boolean;
  value: number; // probability [0,1] or residual leaf value
  feature?: 0 | 1; // 0 = x, 1 = y
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
}

interface SplitLine {
  feature: 0 | 1;
  threshold: number;
  minOther: number;
  maxOther: number;
  depth: number;
}

const DEFAULT_VP: Viewport2D = { centerX: 0, centerY: 0, scale: 95 };

function gaussRand(): number {
  const u1 = Math.max(1e-7, Math.random());
  const u2 = Math.random();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function generateTreeDataset(kind: TreeDatasetId): TreePoint[] {
  const pts: TreePoint[] = [];
  if (kind === 'xor') {
    for (let i = 0; i < 120; i++) {
      const q = i % 4;
      const sx = q === 0 || q === 3 ? 1 : -1;
      const sy = q === 0 || q === 1 ? 1 : -1;
      pts.push({
        x: sx * (0.3 + Math.random() * 1.65) + gaussRand() * 0.12,
        y: sy * (0.3 + Math.random() * 1.65) + gaussRand() * 0.12,
        label: sx * sy > 0 ? 1 : 0,
      });
    }
  } else if (kind === 'moons') {
    for (let i = 0; i < 120; i++) {
      const lbl: 0 | 1 = i < 60 ? 0 : 1;
      const t = ((i % 60) / 60) * Math.PI;
      const x = lbl === 0 ? Math.cos(t) - 0.5 : 1 - Math.cos(t) - 0.5;
      const y = lbl === 0 ? Math.sin(t) - 0.25 : 0.5 - Math.sin(t) - 0.25;
      pts.push({
        x: x * 1.45 + gaussRand() * 0.14,
        y: y * 1.45 + gaussRand() * 0.14,
        label: lbl,
      });
    }
  } else if (kind === 'checker') {
    for (let i = 0; i < 140; i++) {
      const x = (Math.random() - 0.5) * 4.2;
      const y = (Math.random() - 0.5) * 4.2;
      const cx = Math.floor((x + 2.1) / 1.4);
      const cy = Math.floor((y + 2.1) / 1.4);
      pts.push({ x, y, label: (cx + cy) % 2 === 0 ? 0 : 1 });
    }
  } else {
    for (let i = 0; i < 120; i++) {
      const lbl: 0 | 1 = i < 60 ? 0 : 1;
      const cx = lbl === 0 ? -1.1 : 1.1;
      const cy = lbl === 0 ? -0.7 : 0.8;
      pts.push({
        x: cx + gaussRand() * 0.68,
        y: cy + gaussRand() * 0.68,
        label: lbl,
      });
    }
  }
  return pts;
}

function giniImpurity(p1: number): number {
  return 2 * p1 * (1 - p1);
}

function entropyImpurity(p1: number): number {
  if (p1 <= 1e-9 || p1 >= 1 - 1e-9) return 0;
  return -(p1 * Math.log2(p1) + (1 - p1) * Math.log2(1 - p1));
}

function buildClassificationTree(
  pts: TreePoint[],
  depth: number,
  maxDepth: number,
  criterion: 'gini' | 'entropy',
  featureSubsample = false
): TreeNode {
  const n = pts.length;
  if (n === 0) return { isLeaf: true, value: 0.5 };
  let sum1 = 0;
  for (let i = 0; i < n; i++) sum1 += pts[i]!.label;
  const p1 = sum1 / n;

  if (depth >= maxDepth || n < 4 || p1 === 0 || p1 === 1) {
    return { isLeaf: true, value: p1 };
  }

  const impFn = criterion === 'gini' ? giniImpurity : entropyImpurity;
  const baseImp = impFn(p1);
  let bestGain = 1e-6;
  let bestFeat: 0 | 1 = 0;
  let bestThresh = 0;

  const feats: Array<0 | 1> = featureSubsample
    ? [Math.random() < 0.5 ? 0 : 1]
    : [0, 1];

  for (const feat of feats) {
    const sorted = [...pts].sort((a, b) => (feat === 0 ? a.x - b.x : a.y - b.y));
    let left1 = 0;
    for (let i = 0; i < n - 1; i++) {
      left1 += sorted[i]!.label;
      const v0 = feat === 0 ? sorted[i]!.x : sorted[i]!.y;
      const v1 = feat === 0 ? sorted[i + 1]!.x : sorted[i + 1]!.y;
      if (Math.abs(v1 - v0) < 1e-7) continue;

      const nL = i + 1;
      const nR = n - nL;
      const pL = left1 / nL;
      const pR = (sum1 - left1) / nR;
      const gain = baseImp - (nL / n) * impFn(pL) - (nR / n) * impFn(pR);
      if (gain > bestGain) {
        bestGain = gain;
        bestFeat = feat;
        bestThresh = (v0 + v1) * 0.5;
      }
    }
  }

  if (bestGain <= 1e-6) {
    return { isLeaf: true, value: p1 };
  }

  const leftPts = pts.filter((p) => (bestFeat === 0 ? p.x <= bestThresh : p.y <= bestThresh));
  const rightPts = pts.filter((p) => (bestFeat === 0 ? p.x > bestThresh : p.y > bestThresh));

  return {
    isLeaf: false,
    value: p1,
    feature: bestFeat,
    threshold: bestThresh,
    left: buildClassificationTree(leftPts, depth + 1, maxDepth, criterion, featureSubsample),
    right: buildClassificationTree(rightPts, depth + 1, maxDepth, criterion, featureSubsample),
  };
}

function buildRegressionTree(
  pts: Array<{ x: number; y: number; target: number }>,
  depth: number,
  maxDepth: number
): TreeNode {
  const n = pts.length;
  if (n === 0) return { isLeaf: true, value: 0 };
  let sum = 0;
  for (let i = 0; i < n; i++) sum += pts[i]!.target;
  const mean = sum / n;

  if (depth >= maxDepth || n < 4) {
    return { isLeaf: true, value: mean };
  }

  let bestScore = -Infinity;
  let bestFeat: 0 | 1 = 0;
  let bestThresh = 0;

  for (const feat of [0, 1] as const) {
    const sorted = [...pts].sort((a, b) => (feat === 0 ? a.x - b.x : a.y - b.y));
    let sumL = 0;
    for (let i = 0; i < n - 1; i++) {
      sumL += sorted[i]!.target;
      const v0 = feat === 0 ? sorted[i]!.x : sorted[i]!.y;
      const v1 = feat === 0 ? sorted[i + 1]!.x : sorted[i + 1]!.y;
      if (Math.abs(v1 - v0) < 1e-7) continue;

      const nL = i + 1;
      const nR = n - nL;
      const sumR = sum - sumL;
      // Variance reduction proxy: (sumL^2)/nL + (sumR^2)/nR
      const score = (sumL * sumL) / nL + (sumR * sumR) / nR;
      if (score > bestScore) {
        bestScore = score;
        bestFeat = feat;
        bestThresh = (v0 + v1) * 0.5;
      }
    }
  }

  if (!Number.isFinite(bestScore)) {
    return { isLeaf: true, value: mean };
  }

  const leftPts = pts.filter((p) => (bestFeat === 0 ? p.x <= bestThresh : p.y <= bestThresh));
  const rightPts = pts.filter((p) => (bestFeat === 0 ? p.x > bestThresh : p.y > bestThresh));
  if (leftPts.length === 0 || rightPts.length === 0) {
    return { isLeaf: true, value: mean };
  }

  return {
    isLeaf: false,
    value: mean,
    feature: bestFeat,
    threshold: bestThresh,
    left: buildRegressionTree(leftPts, depth + 1, maxDepth),
    right: buildRegressionTree(rightPts, depth + 1, maxDepth),
  };
}

function evalTree(node: TreeNode, x: number, y: number): number {
  let cur: TreeNode | undefined = node;
  while (cur && !cur.isLeaf) {
    const val: number = cur.feature === 0 ? x : y;
    cur = val <= (cur.threshold ?? 0) ? cur.left : cur.right;
  }
  return cur ? cur.value : 0.5;
}

function collectSplits(
  node: TreeNode,
  minX: number,
  maxX: number,
  minY: number,
  maxY: number,
  depth: number,
  out: SplitLine[]
) {
  if (node.isLeaf || node.feature === undefined || node.threshold === undefined) return;
  if (node.feature === 0) {
    out.push({
      feature: 0,
      threshold: node.threshold,
      minOther: minY,
      maxOther: maxY,
      depth,
    });
    if (node.left) collectSplits(node.left, minX, node.threshold, minY, maxY, depth + 1, out);
    if (node.right) collectSplits(node.right, node.threshold, maxX, minY, maxY, depth + 1, out);
  } else {
    out.push({
      feature: 1,
      threshold: node.threshold,
      minOther: minX,
      maxOther: maxX,
      depth,
    });
    if (node.left) collectSplits(node.left, minX, maxX, minY, node.threshold, depth + 1, out);
    if (node.right) collectSplits(node.right, minX, maxX, node.threshold, maxY, depth + 1, out);
  }
}

function countNodes(node: TreeNode | undefined): number {
  if (!node) return 0;
  if (node.isLeaf) return 1;
  return 1 + countNodes(node.left) + countNodes(node.right);
}

export const TreesEnsemblesLab: React.FC<TreesEnsemblesLabProps> = ({
  fpsTarget,
  isPlaying,
  speed,
  stepSignal,
  resetSignal,
  mode,
  onModeChange,
  maxDepth,
  onMaxDepthChange,
  treeCount,
  onTreeCountChange,
  dataset,
  onDatasetChange,
  onTelemetry,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const offscreenRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenKeyRef = useRef<string>('');

  const size = useHiDPICanvas(canvasRef);
  const spaceDown = useSpacePanKey();
  const { viewportRef, version: vpVersion, resetView, zoomAt, panByPixels, bindTouchGestures } =
    useViewportPanZoom(DEFAULT_VP);

  const [criterion, setCriterion] = useState<'gini' | 'entropy'>('gini');
  const [brushMode, setBrushMode] = useState<'0' | '1' | 'pan'>('0');
  const pointsRef = useRef<TreePoint[]>(generateTreeDataset(dataset));
  const [dataVer, setDataVer] = useState(1);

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

  const regenerate = useCallback(() => {
    isImportedRef.current = false;
    setActiveImportName(null);
    pointsRef.current = generateTreeDataset(dataset);
    offscreenKeyRef.current = '';
    setDataVer((v) => v + 1);
  }, [dataset, setActiveImportName]);

  const handleApplyImport = useCallback(
    (payload: DataImportApplyPayload) => {
      const raw = payload.points2D ?? [];
      if (raw.length < 3) return;
      isImportedRef.current = true;
      pointsRef.current = raw.map((p) => ({ x: p.x, y: p.y, label: p.label }));
      offscreenKeyRef.current = '';
      setActiveImportName(payload.datasetName);
      setImportedCount(raw.length);
      setDataVer((v) => v + 1);
    },
    [setActiveImportName, setImportedCount]
  );

  useEffect(() => {
    if (isImportedRef.current) return;
    regenerate();
  }, [regenerate]);

  const lastResetRef = useRef(resetSignal);
  useEffect(() => {
    if (resetSignal !== lastResetRef.current) {
      lastResetRef.current = resetSignal;
      regenerate();
      resetView();
    }
  }, [resetSignal, regenerate, resetView]);

  // Build Single Tree / Random Forest / Gradient Boosting models
  const ensemble = useMemo(() => {
    const pts = pointsRef.current;
    offscreenKeyRef.current = '';
    if (pts.length === 0) {
      return {
        trees: [] as TreeNode[],
        baseLogit: 0,
        lr: 0.4,
        splits: [] as SplitLine[],
        nodeCount: 0,
        accuracy: 0,
        rootGini: 0,
        rootEntropy: 0,
      };
    }

    let c1 = 0;
    for (const p of pts) c1 += p.label;
    const p1 = c1 / pts.length;
    const rootGini = giniImpurity(p1);
    const rootEntropy = entropyImpurity(p1);

    let trees: TreeNode[] = [];
    let baseLogit = 0;
    const boostLr = 0.4;

    if (mode === 'single') {
      trees = [buildClassificationTree(pts, 0, maxDepth, criterion, false)];
    } else if (mode === 'forest') {
      for (let t = 0; t < treeCount; t++) {
        // Bootstrap sample
        const boot: TreePoint[] = [];
        for (let i = 0; i < pts.length; i++) {
          const idx = Math.floor(
            ((Math.sin(t * 71.3 + i * 19.7 + dataVer * 11) * 43758.5453) % 1 + 1) % 1 * pts.length
          );
          boot.push(pts[idx]!);
        }
        trees.push(buildClassificationTree(boot, 0, maxDepth, criterion, true));
      }
    } else {
      // Gradient Boosting (binary log-loss)
      const pSafe = clamp(p1, 0.02, 0.98);
      baseLogit = Math.log(pSafe / (1 - pSafe));
      const logits = new Float64Array(pts.length).fill(baseLogit);
      const boostDepth = Math.min(maxDepth, 4);

      for (let m = 0; m < treeCount; m++) {
        const resPts = pts.map((pt, idx) => {
          const prob = 1 / (1 + Math.exp(-clamp(logits[idx]!, -15, 15)));
          return { x: pt.x, y: pt.y, target: pt.label - prob };
        });
        const weakTree = buildRegressionTree(resPts, 0, boostDepth);
        trees.push(weakTree);
        for (let idx = 0; idx < pts.length; idx++) {
          logits[idx]! += boostLr * evalTree(weakTree, pts[idx]!.x, pts[idx]!.y);
        }
      }
    }

    const predict = (x: number, y: number): number => {
      if (mode === 'single') return evalTree(trees[0]!, x, y);
      if (mode === 'forest') {
        let s = 0;
        for (const tr of trees) s += evalTree(tr, x, y);
        return s / Math.max(1, trees.length);
      }
      let f = baseLogit;
      for (const tr of trees) f += boostLr * evalTree(tr, x, y);
      return 1 / (1 + Math.exp(-clamp(f, -15, 15)));
    };

    let ok = 0;
    for (const pt of pts) {
      const pred = predict(pt.x, pt.y) >= 0.5 ? 1 : 0;
      if (pred === pt.label) ok++;
    }

    const splits: SplitLine[] = [];
    if (mode === 'single' && trees[0]) {
      collectSplits(trees[0], -12, 12, -12, 12, 0, splits);
    }

    const nodeCount = trees.reduce((acc, t) => acc + countNodes(t), 0);

    return {
      trees,
      baseLogit,
      lr: boostLr,
      splits,
      nodeCount,
      accuracy: ok / pts.length,
      rootGini,
      rootEntropy,
    };
  }, [mode, maxDepth, treeCount, criterion, dataVer]);

  useEffect(() => {
    reportLabMetrics(8, {
      mode,
      dataset,
      maxDepth,
      treeCount,
      accuracy: ensemble.accuracy,
      nodeCount: ensemble.nodeCount,
      rootGini: ensemble.rootGini,
    });
  }, [mode, dataset, maxDepth, treeCount, ensemble.accuracy, ensemble.nodeCount, ensemble.rootGini]);

  const predictProb = useCallback(
    (x: number, y: number): number => {
      if (ensemble.trees.length === 0) return 0.5;
      if (mode === 'single') return evalTree(ensemble.trees[0]!, x, y);
      if (mode === 'forest') {
        let s = 0;
        for (const tr of ensemble.trees) s += evalTree(tr, x, y);
        return s / ensemble.trees.length;
      }
      let f = ensemble.baseLogit;
      for (const tr of ensemble.trees) f += ensemble.lr * evalTree(tr, x, y);
      return 1 / (1 + Math.exp(-clamp(f, -15, 15)));
    },
    [ensemble, mode]
  );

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

    const offKey = `${theme.mode}|${mode}|${maxDepth}|${treeCount}|${criterion}|${dataVer}|${vp.centerX.toFixed(
      4
    )}|${vp.centerY.toFixed(4)}|${vp.scale.toFixed(2)}|${width}x${height}`;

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
        for (let r = 0; r < rows; r++) {
          const wy = vp.centerY - (r * step - height * 0.5) / vp.scale;
          for (let c = 0; c < cols; c++) {
            const wx = vp.centerX + (c * step - width * 0.5) / vp.scale;
            const p = predictProb(wx, wy);
            const conf = Math.abs(p - 0.5) * 2;
            const alpha = 0.08 + conf * 0.34;
            octx.fillStyle =
              p < 0.5
                ? `rgba(34, 211, 238, ${alpha.toFixed(3)})`
                : `rgba(251, 113, 133, ${alpha.toFixed(3)})`;
            octx.fillRect(c * step, r * step, step, step);
          }
        }
      }
    }

    ctx.drawImage(off, 0, 0, width, height);
    drawScientificGrid(ctx, width, height, vp);

    // Axis-aligned decision boundary split lines for Single Decision Tree
    if (mode === 'single') {
      for (const sp of ensemble.splits) {
        ctx.save();
        const op = Math.max(0.25, 0.85 - sp.depth * 0.1);
        ctx.strokeStyle = theme.isLight
          ? `rgba(15, 23, 42, ${op})`
          : `rgba(248, 250, 252, ${op})`;
        ctx.lineWidth = Math.max(1, 2.2 - sp.depth * 0.25);
        if (sp.depth > 0) ctx.setLineDash([4, 3]);
        ctx.beginPath();
        if (sp.feature === 0) {
          const p1 = worldToScreen(sp.threshold, sp.minOther, vp, width, height);
          const p2 = worldToScreen(sp.threshold, sp.maxOther, vp, width, height);
          ctx.moveTo(p1.sx, p1.sy);
          ctx.lineTo(p2.sx, p2.sy);
        } else {
          const p1 = worldToScreen(sp.minOther, sp.threshold, vp, width, height);
          const p2 = worldToScreen(sp.maxOther, sp.threshold, vp, width, height);
          ctx.moveTo(p1.sx, p1.sy);
          ctx.lineTo(p2.sx, p2.sy);
        }
        ctx.stroke();
        ctx.restore();
      }
    }

    // Draw points
    const pts = pointsRef.current;
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i]!;
      const sp = worldToScreen(p.x, p.y, vp, width, height);
      ctx.save();
      ctx.fillStyle = p.label === 0 ? theme.curvePrimary : theme.curveAccent;
      ctx.strokeStyle = theme.pointStroke;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.arc(sp.sx, sp.sy, 4.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }

    ctx.restore();
  }, [size, viewportRef, vpVersion, mode, maxDepth, treeCount, criterion, dataVer, predictProb, ensemble.splits]);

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

  const dragRef = useRef<'none' | 'paint' | 'pan'>('none');
  const lastMouseRef = useRef({ x: 0, y: 0 });
  const lastPaintRef = useRef({ x: -999, y: -999 });

  const paintAt = (sx: number, sy: number) => {
    if (brushMode === 'pan') return;
    if (Math.hypot(sx - lastPaintRef.current.x, sy - lastPaintRef.current.y) < 14) return;
    lastPaintRef.current = { x: sx, y: sy };
    const { wx, wy } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
    pointsRef.current.push({ x: wx, y: wy, label: brushMode === '0' ? 0 : 1 });
    offscreenKeyRef.current = '';
    setDataVer((v) => v + 1);
  };

  return (
    <div className="flex flex-col lg:flex-row w-full h-full overflow-hidden bg-[#090D16]">
      <aside className="w-full lg:w-[360px] shrink-0 bg-[#111827] border-b lg:border-b-0 lg:border-r border-[#1F2937] flex flex-col max-h-[46vh] lg:max-h-full overflow-y-auto">
        <SidebarDataImportBar
          activeImportName={activeImportName}
          rowCount={importedCount}
          onOpenImport={() => setImportOpen(true)}
          onRestoreSynthetic={regenerate}
        />

        {/* Mode Switcher */}
        <div className="p-3.5 border-b border-[#1F2937] space-y-2.5">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
            <GitBranch className="w-3.5 h-3.5 text-cyan-400" />
            Tree &amp; Ensemble Architecture
          </div>

          <div className="grid grid-cols-3 gap-1.5">
            {([
              { id: 'single', label: 'Decision Tree' },
              { id: 'forest', label: 'Random Forest' },
              { id: 'boosting', label: 'Grad Boosting' },
            ] as Array<{ id: TreeModeId; label: string }>).map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => onModeChange(m.id)}
                className={`py-1.5 px-1.5 rounded-lg text-[11px] font-medium border ${
                  mode === m.id
                    ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                    : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-300">Max Depth</span>
              <span className="font-mono text-cyan-300 tabular-nums">{maxDepth}</span>
            </div>
            <input
              type="range"
              min={1}
              max={8}
              step={1}
              value={maxDepth}
              onChange={(e) => onMaxDepthChange(Number(e.target.value))}
              className="w-full"
            />
          </div>

          {mode !== 'single' && (
            <div>
              <div className="flex justify-between text-xs mb-1">
                <span className="text-slate-300">
                  {mode === 'forest' ? 'Trees (Bagging)' : 'Boosting Stages'}
                </span>
                <span className="font-mono text-cyan-300 tabular-nums">{treeCount}</span>
              </div>
              <input
                type="range"
                min={3}
                max={25}
                step={1}
                value={treeCount}
                onChange={(e) => onTreeCountChange(Number(e.target.value))}
                className="w-full"
              />
            </div>
          )}

          {mode !== 'boosting' && (
            <div className="flex gap-1.5">
              {(['gini', 'entropy'] as const).map((cr) => (
                <button
                  key={cr}
                  type="button"
                  onClick={() => setCriterion(cr)}
                  className={`flex-1 py-1 rounded text-xs capitalize border ${
                    criterion === cr
                      ? 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40'
                      : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                  }`}
                >
                  {cr} Impurity
                </button>
              ))}
            </div>
          )}
        </div>

        {/* Dataset & Painter */}
        <div className="p-3.5 border-b border-[#1F2937] space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Dataset &amp; Painter
            </span>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={regenerate}
                className="p-1 rounded bg-[#0D1320] hover:bg-[#192338] border border-[#1F2937] text-cyan-300"
                title="Regenerate"
              >
                <RefreshCw className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() => {
                  pointsRef.current = [];
                  offscreenKeyRef.current = '';
                  setDataVer((v) => v + 1);
                }}
                className="p-1 rounded bg-[#0D1320] hover:bg-rose-500/20 border border-[#1F2937] text-slate-400 hover:text-rose-300"
                title="Clear"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            {([
              { id: 'xor', label: 'XOR Quadrants' },
              { id: 'moons', label: 'Two Moons' },
              { id: 'checker', label: 'Checkerboard' },
              { id: 'blobs', label: 'Linear Blobs' },
            ] as Array<{ id: TreeDatasetId; label: string }>).map((d) => (
              <button
                key={d.id}
                type="button"
                onClick={() => onDatasetChange(d.id)}
                className={`py-1 px-2 rounded-md text-xs font-medium border ${
                  dataset === d.id
                    ? 'bg-cyan-500/15 text-cyan-300 border-cyan-500/45'
                    : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                }`}
              >
                {d.label}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-3 gap-1.5">
            <button
              type="button"
              onClick={() => setBrushMode('0')}
              className={`inline-flex items-center justify-center gap-1 py-1.5 rounded-lg text-xs font-medium border ${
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
              className={`inline-flex items-center justify-center gap-1 py-1.5 rounded-lg text-xs font-medium border ${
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

        {/* Impurity & Telemetry */}
        <div className="p-3.5 space-y-2">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            Impurity &amp; Accuracy Telemetry
          </div>
          <div className="grid grid-cols-2 gap-2 font-mono text-xs tabular-nums">
            <div className="p-2.5 rounded-lg bg-[#0D1320] border border-[#1F2937]">
              <div className="text-[10px] text-slate-400">Train Accuracy</div>
              <div className="text-base font-bold text-emerald-300 mt-0.5">
                {(ensemble.accuracy * 100).toFixed(1)}%
              </div>
            </div>
            <div className="p-2.5 rounded-lg bg-[#0D1320] border border-[#1F2937]">
              <div className="text-[10px] text-slate-400">Total Nodes</div>
              <div className="text-base font-bold text-cyan-300 mt-0.5">{ensemble.nodeCount}</div>
            </div>
            <div className="p-2.5 rounded-lg bg-[#0D1320] border border-[#1F2937]">
              <div className="text-[10px] text-slate-400">Root Gini</div>
              <div className="text-slate-200 mt-0.5">{ensemble.rootGini.toFixed(3)}</div>
            </div>
            <div className="p-2.5 rounded-lg bg-[#0D1320] border border-[#1F2937]">
              <div className="text-[10px] text-slate-400">Root Entropy</div>
              <div className="text-slate-200 mt-0.5">{ensemble.rootEntropy.toFixed(3)}</div>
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
            lastPaintRef.current = { x: -999, y: -999 };
            paintAt(sx, sy);
          }}
          onMouseMove={(e) => {
            const r = e.currentTarget.getBoundingClientRect();
            const sx = e.clientX - r.left;
            const sy = e.clientY - r.top;
            const dx = sx - lastMouseRef.current.x;
            const dy = sy - lastMouseRef.current.y;
            lastMouseRef.current = { x: sx, y: sy };
            if (dragRef.current === 'pan') panByPixels(dx, dy);
            else if (dragRef.current === 'paint') paintAt(sx, sy);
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
              lastPaintRef.current = { x: -999, y: -999 };
              paintAt(sx, sy);
              return true;
            },
            onMove: (sx, sy) => {
              if (dragRef.current === 'paint') paintAt(sx, sy);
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

        <div className="hidden sm:flex absolute bottom-3 right-3 px-2.5 py-1 rounded-md bg-[#111827]/80 border border-[#1F2937] text-[10px] text-slate-400 pointer-events-none">
          Click/drag to paint points &bull; Axis-aligned splits update live
        </div>
      </div>

      <DataImportModal
        open={importOpen}
        onClose={() => setImportOpen(false)}
        labTitle="Trees, Random Forest & Boosting"
        schema="xy_label"
        initialDataset={droppedDataset}
        hasActiveImport={Boolean(activeImportName)}
        onRestoreSynthetic={regenerate}
        onApply={handleApplyImport}
      />
    </div>
  );
};
