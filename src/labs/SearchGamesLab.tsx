import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Compass,
  Eraser,
  Flag,
  GitFork,
  Grid,
  Move,
  Mountain,
  Play,
  RefreshCw,
  RotateCcw,
  Scissors,
  Square,
} from 'lucide-react';
import { reportLabMetrics } from '../challenges/challengeBus';
import { useSimulationLoop, type FpsTarget, type TelemetrySnapshot } from '../engine/simulationLoop';
import { getCanvasTheme } from '../utils/canvasTheme';
import {
  useHiDPICanvas,
  useSpacePanKey,
  useViewportPanZoom,
  worldToScreen,
  screenToWorld,
  type Viewport2D,
} from '../utils/canvasViewport';
import { clamp } from '../utils/safeMath';
import type {
  GameAlgoId,
  GridAlgoId,
  GridHeuristicId,
  SearchModeId,
} from '../utils/urlState';

export interface SearchGamesLabProps {
  fpsTarget: FpsTarget;
  isPlaying: boolean;
  speed: number;
  stepSignal: number;
  resetSignal: number;
  searchMode: SearchModeId;
  onSearchModeChange: (m: SearchModeId) => void;
  gridAlgo: GridAlgoId;
  onGridAlgoChange: (a: GridAlgoId) => void;
  gridHeuristic: GridHeuristicId;
  onGridHeuristicChange: (h: GridHeuristicId) => void;
  gameAlgo: GameAlgoId;
  onGameAlgoChange: (a: GameAlgoId) => void;
  onTelemetry: (t: TelemetrySnapshot) => void;
}

const COLS = 24;
const ROWS = 16;
const DEFAULT_VP: Viewport2D = { centerX: 0, centerY: 0, scale: 36 };

type CellType = 0 | 1 | 2; // 0=empty, 1=wall, 2=weight(5)
type GridBrush = 'wall' | 'weight' | 'erase' | 'start' | 'goal' | 'pan';

interface GridStepFrame {
  visited: Set<string>;
  frontier: Set<string>;
  path: string[];
  current: string | null;
  cost: number;
  done: boolean;
}

function keyOf(r: number, c: number): string {
  return `${r},${c}`;
}

function createInitialGrid(): CellType[][] {
  const g: CellType[][] = Array.from({ length: ROWS }, () =>
    Array.from({ length: COLS }, () => 0 as CellType)
  );
  // Add an interesting wall + weighted terrain obstacle course
  for (let r = 2; r < 12; r++) g[r]![8] = 1;
  for (let r = 4; r < 14; r++) g[r]![15] = 1;
  g[7]![8] = 0;
  g[5]![15] = 0;
  for (let r = 3; r < 11; r++) {
    for (let c = 10; c < 13; c++) {
      g[r]![c] = 2;
    }
  }
  return g;
}

function computeGridSearchFrames(
  grid: CellType[][],
  start: [number, number],
  goal: [number, number],
  algo: GridAlgoId,
  heuristic: GridHeuristicId
): GridStepFrame[] {
  const frames: GridStepFrame[] = [];
  const startKey = keyOf(start[0], start[1]);
  const goalKey = keyOf(goal[0], goal[1]);

  const hFn = (r: number, c: number) => {
    const dr = Math.abs(r - goal[0]);
    const dc = Math.abs(c - goal[1]);
    return heuristic === 'manhattan' ? dr + dc : Math.hypot(dr, dc);
  };

  const visited = new Set<string>();
  const frontierSet = new Set<string>([startKey]);
  const parent = new Map<string, string>();
  const gScore = new Map<string, number>([[startKey, 0]]);

  interface QItem {
    r: number;
    c: number;
    g: number;
    f: number;
  }
  const queue: QItem[] = [{ r: start[0], c: start[1], g: 0, f: hFn(start[0], start[1]) }];

  const dirs = [
    [-1, 0],
    [0, 1],
    [1, 0],
    [0, -1],
  ];

  const buildPath = (endKey: string): string[] => {
    const path: string[] = [];
    let cur: string | undefined = endKey;
    while (cur) {
      path.push(cur);
      if (cur === startKey) break;
      cur = parent.get(cur);
    }
    return path.reverse();
  };

  let guard = 0;
  while (queue.length > 0 && guard < 1200) {
    guard++;
    let item: QItem;
    if (algo === 'bfs') {
      item = queue.shift()!;
    } else if (algo === 'dfs') {
      item = queue.pop()!;
    } else {
      // Priority pop (lowest f)
      let bestIdx = 0;
      for (let i = 1; i < queue.length; i++) {
        if (queue[i]!.f < queue[bestIdx]!.f) bestIdx = i;
      }
      item = queue.splice(bestIdx, 1)[0]!;
    }

    const k = keyOf(item.r, item.c);
    frontierSet.delete(k);
    if (visited.has(k)) continue;
    visited.add(k);

    if (k === goalKey) {
      const path = buildPath(goalKey);
      frames.push({
        visited: new Set(visited),
        frontier: new Set(frontierSet),
        path,
        current: k,
        cost: gScore.get(goalKey) ?? 0,
        done: true,
      });
      return frames;
    }

    for (const [dr, dc] of dirs) {
      const nr = item.r + dr!;
      const nc = item.c + dc!;
      if (nr < 0 || nr >= ROWS || nc < 0 || nc >= COLS) continue;
      const cell = grid[nr]![nc]!;
      if (cell === 1) continue; // wall
      const nk = keyOf(nr, nc);
      if (visited.has(nk)) continue;

      const stepCost = cell === 2 ? 5 : 1;
      const ng = item.g + stepCost;
      const prevG = gScore.get(nk);

      if (algo === 'bfs' || algo === 'dfs') {
        if (!frontierSet.has(nk)) {
          parent.set(nk, k);
          gScore.set(nk, ng);
          frontierSet.add(nk);
          queue.push({ r: nr, c: nc, g: ng, f: ng });
        }
      } else if (prevG === undefined || ng < prevG) {
        parent.set(nk, k);
        gScore.set(nk, ng);
        const h = hFn(nr, nc);
        const f =
          algo === 'ucs' ? ng : algo === 'greedy' ? h : ng + h;
        frontierSet.add(nk);
        queue.push({ r: nr, c: nc, g: ng, f });
      }
    }

    frames.push({
      visited: new Set(visited),
      frontier: new Set(frontierSet),
      path: [],
      current: k,
      cost: item.g,
      done: false,
    });
  }

  frames.push({
    visited: new Set(visited),
    frontier: new Set(frontierSet),
    path: [],
    current: null,
    cost: 0,
    done: true,
  });
  return frames;
}

// --- Game Tree (Depth 3 binary tree: 15 nodes, indices 0..14, leaves 7..14) ---
interface GameTreeStep {
  activeNode: number;
  values: Array<number | null>;
  alphas: number[];
  betas: number[];
  pruned: boolean[];
  evaluatedCount: number;
  prunedCount: number;
}

function buildGameTreeSteps(leaves: number[], algo: GameAlgoId): GameTreeStep[] {
  const steps: GameTreeStep[] = [];
  const values: Array<number | null> = new Array(15).fill(null);
  for (let i = 0; i < 8; i++) values[7 + i] = leaves[i]!;
  const alphas = new Array<number>(15).fill(-Infinity);
  const betas = new Array<number>(15).fill(Infinity);
  const pruned = new Array<boolean>(15).fill(false);
  let evaluatedCount = 0;
  let prunedCount = 0;

  const snap = (activeNode: number) => {
    steps.push({
      activeNode,
      values: [...values],
      alphas: [...alphas],
      betas: [...betas],
      pruned: [...pruned],
      evaluatedCount,
      prunedCount,
    });
  };

  const markSubtreePruned = (idx: number) => {
    if (idx >= 15) return;
    pruned[idx] = true;
    prunedCount++;
    markSubtreePruned(idx * 2 + 1);
    markSubtreePruned(idx * 2 + 2);
  };

  const dfs = (idx: number, depth: number, isMax: boolean, a: number, b: number): number => {
    alphas[idx] = a;
    betas[idx] = b;
    evaluatedCount++;
    snap(idx);

    if (depth === 3) {
      return values[idx]!;
    }

    const left = idx * 2 + 1;
    const right = idx * 2 + 2;

    if (isMax) {
      let best = -Infinity;
      const vL = dfs(left, depth + 1, false, a, b);
      best = Math.max(best, vL);
      values[idx] = best;
      if (algo === 'alphabeta') a = Math.max(a, best);
      alphas[idx] = a;
      snap(idx);

      if (algo === 'alphabeta' && b <= a) {
        markSubtreePruned(right);
        snap(idx);
        return best;
      }

      const vR = dfs(right, depth + 1, false, a, b);
      best = Math.max(best, vR);
      values[idx] = best;
      if (algo === 'alphabeta') a = Math.max(a, best);
      alphas[idx] = a;
      snap(idx);
      return best;
    } else {
      let best = Infinity;
      const vL = dfs(left, depth + 1, true, a, b);
      best = Math.min(best, vL);
      values[idx] = best;
      if (algo === 'alphabeta') b = Math.min(b, best);
      betas[idx] = b;
      snap(idx);

      if (algo === 'alphabeta' && b <= a) {
        markSubtreePruned(right);
        snap(idx);
        return best;
      }

      const vR = dfs(right, depth + 1, true, a, b);
      best = Math.min(best, vR);
      values[idx] = best;
      if (algo === 'alphabeta') b = Math.min(b, best);
      betas[idx] = b;
      snap(idx);
      return best;
    }
  };

  dfs(0, 0, true, -Infinity, Infinity);
  return steps;
}

export const SearchGamesLab: React.FC<SearchGamesLabProps> = ({
  fpsTarget,
  isPlaying,
  speed,
  stepSignal,
  resetSignal,
  searchMode,
  onSearchModeChange,
  gridAlgo,
  onGridAlgoChange,
  gridHeuristic,
  onGridHeuristicChange,
  gameAlgo,
  onGameAlgoChange,
  onTelemetry,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const size = useHiDPICanvas(canvasRef);
  const spaceDown = useSpacePanKey();
  const { viewportRef, version: vpVersion, resetView, zoomAt, panByPixels, bindTouchGestures } =
    useViewportPanZoom(DEFAULT_VP);

  // Grid state
  const [grid, setGrid] = useState<CellType[][]>(createInitialGrid);
  const [startCell, setStartCell] = useState<[number, number]>([8, 2]);
  const [goalCell, setGoalCell] = useState<[number, number]>([8, 21]);
  const [brush, setBrush] = useState<GridBrush>('wall');
  const [gridStepIdx, setGridStepIdx] = useState(0);

  // Game tree state
  const [leaves, setLeaves] = useState<number[]>([3, 5, 6, 9, 1, 2, 0, -1]);
  const [treeStepIdx, setTreeStepIdx] = useState(0);

  const gridFrames = useMemo(
    () => computeGridSearchFrames(grid, startCell, goalCell, gridAlgo, gridHeuristic),
    [grid, startCell, goalCell, gridAlgo, gridHeuristic]
  );

  const gameSteps = useMemo(() => buildGameTreeSteps(leaves, gameAlgo), [leaves, gameAlgo]);

  useEffect(() => {
    setGridStepIdx(0);
  }, [grid, startCell, goalCell, gridAlgo, gridHeuristic]);

  useEffect(() => {
    setTreeStepIdx(0);
  }, [leaves, gameAlgo]);

  const lastResetRef = useRef(resetSignal);
  useEffect(() => {
    if (resetSignal !== lastResetRef.current) {
      lastResetRef.current = resetSignal;
      setGridStepIdx(0);
      setTreeStepIdx(0);
      resetView();
    }
  }, [resetSignal, resetView]);

  // Fixed-timestep playback of search frames
  const accumRef = useRef(0);
  const handleFixedStep = useCallback(
    (dt: number) => {
      if (searchMode === 'grid') {
        accumRef.current += dt * 36;
        if (accumRef.current >= 1) {
          const adv = Math.floor(accumRef.current);
          accumRef.current -= adv;
          setGridStepIdx((idx) => Math.min(gridFrames.length - 1, idx + adv));
        }
      } else {
        accumRef.current += dt * 3.5;
        if (accumRef.current >= 1) {
          accumRef.current -= 1;
          setTreeStepIdx((idx) => Math.min(gameSteps.length - 1, idx + 1));
        }
      }
    },
    [searchMode, gridFrames.length, gameSteps.length]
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

    if (searchMode === 'grid') {
      const frame = gridFrames[clamp(gridStepIdx, 0, gridFrames.length - 1)]!;
      const cellSize = vp.scale * 0.85;
      const halfW = (COLS * 0.85) * 0.5;
      const halfH = (ROWS * 0.85) * 0.5;

      for (let r = 0; r < ROWS; r++) {
        for (let c = 0; c < COLS; c++) {
          const wx = -halfW + c * 0.85;
          const wy = halfH - r * 0.85;
          const sp = worldToScreen(wx, wy, vp, width, height);
          const k = keyOf(r, c);
          const cell = grid[r]![c]!;

          let fill = theme.surfaceAlt;
          if (cell === 1) fill = theme.isLight ? '#475569' : '#334155';
          else if (cell === 2) fill = theme.isLight ? '#fef3c7' : '#78350f';
          else if (frame.visited.has(k)) fill = theme.isLight ? 'rgba(2, 132, 199, 0.22)' : 'rgba(56, 189, 248, 0.24)';
          if (frame.frontier.has(k) && cell !== 1) fill = theme.isLight ? 'rgba(124, 58, 237, 0.4)' : 'rgba(167, 139, 250, 0.5)';
          if (frame.path.includes(k)) fill = theme.curveSecondary;
          if (r === startCell[0] && c === startCell[1]) fill = theme.curvePrimary;
          if (r === goalCell[0] && c === goalCell[1]) fill = theme.curveAccent;

          ctx.fillStyle = fill;
          ctx.strokeStyle = theme.panelBorder;
          ctx.lineWidth = 1;
          ctx.fillRect(sp.sx, sp.sy, cellSize - 1, cellSize - 1);
          ctx.strokeRect(sp.sx, sp.sy, cellSize - 1, cellSize - 1);

          if (cell === 2 && r !== startCell[0] && r !== goalCell[0]) {
            ctx.font = 'bold 10px ui-monospace, monospace';
            ctx.fillStyle = 'rgba(253, 230, 138, 0.85)';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText('5', sp.sx + cellSize * 0.5, sp.sy + cellSize * 0.5);
          }
        }
      }

      // Start/Goal labels
      const sSp = worldToScreen(-halfW + startCell[1] * 0.85, halfH - startCell[0] * 0.85, vp, width, height);
      const gSp = worldToScreen(-halfW + goalCell[1] * 0.85, halfH - goalCell[0] * 0.85, vp, width, height);
      ctx.font = 'bold 11px ui-monospace, monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = '#090D16';
      ctx.fillText('S', sSp.sx + cellSize * 0.5, sSp.sy + cellSize * 0.5);
      ctx.fillText('G', gSp.sx + cellSize * 0.5, gSp.sy + cellSize * 0.5);
    } else {
      // Adversarial Game Tree
      const step = gameSteps[clamp(treeStepIdx, 0, gameSteps.length - 1)]!;
      const levelY = [4.2, 1.5, -1.2, -3.9];
      const nodeWorld: Array<{ wx: number; wy: number }> = new Array(15);

      for (let i = 0; i < 15; i++) {
        const depth = Math.floor(Math.log2(i + 1));
        const levelStart = Math.pow(2, depth) - 1;
        const posInLevel = i - levelStart;
        const count = Math.pow(2, depth);
        const span = 16.5;
        const wx = ((posInLevel + 0.5) / count - 0.5) * span;
        nodeWorld[i] = { wx, wy: levelY[depth]! };
      }

      // Draw edges
      for (let i = 0; i < 7; i++) {
        const p = worldToScreen(nodeWorld[i]!.wx, nodeWorld[i]!.wy, vp, width, height);
        for (const child of [i * 2 + 1, i * 2 + 2]) {
          const c = worldToScreen(nodeWorld[child]!.wx, nodeWorld[child]!.wy, vp, width, height);
          const isPruned = step.pruned[child]!;
          ctx.save();
          ctx.strokeStyle = isPruned ? 'rgba(244, 63, 94, 0.35)' : 'rgba(148, 163, 184, 0.55)';
          ctx.lineWidth = isPruned ? 1.5 : 2.2;
          if (isPruned) ctx.setLineDash([4, 4]);
          ctx.beginPath();
          ctx.moveTo(p.sx, p.sy);
          ctx.lineTo(c.sx, c.sy);
          ctx.stroke();

          if (isPruned) {
            const mx = (p.sx + c.sx) * 0.5;
            const my = (p.sy + c.sy) * 0.5;
            ctx.strokeStyle = '#f43f5e';
            ctx.lineWidth = 2.2;
            ctx.setLineDash([]);
            ctx.beginPath();
            ctx.moveTo(mx - 6, my - 6);
            ctx.lineTo(mx + 6, my + 6);
            ctx.moveTo(mx + 6, my - 6);
            ctx.lineTo(mx - 6, my + 6);
            ctx.stroke();
          }
          ctx.restore();
        }
      }

      // Draw nodes
      for (let i = 0; i < 15; i++) {
        const depth = Math.floor(Math.log2(i + 1));
        const isMax = depth % 2 === 0;
        const isLeaf = depth === 3;
        const sp = worldToScreen(nodeWorld[i]!.wx, nodeWorld[i]!.wy, vp, width, height);
        const isActive = step.activeNode === i;
        const isPruned = step.pruned[i]!;
        const val = step.values[i];

        ctx.save();
        const rad = isLeaf ? 17 : 21;
        ctx.fillStyle = isPruned
          ? theme.isLight ? '#fee2e2' : '#1f1218'
          : isActive
            ? theme.isLight ? '#e0f2fe' : '#164e63'
            : theme.surface;
        ctx.strokeStyle = isPruned
          ? theme.curveAccent
          : isActive
          ? theme.curvePrimary
          : isLeaf
          ? theme.textMuted
          : isMax
          ? theme.curveSecondary
          : theme.curveTertiary;
        ctx.lineWidth = isActive ? 3 : 2;
        ctx.beginPath();
        ctx.arc(sp.sx, sp.sy, rad, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();

        ctx.font = 'bold 12px ui-monospace, monospace';
        ctx.fillStyle = isPruned ? theme.curveAccent : theme.textPrimary;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(val !== null ? String(val) : '?', sp.sx, sp.sy);

        if (!isLeaf && !isPruned && gameAlgo === 'alphabeta') {
          const aStr = step.alphas[i] === -Infinity ? '-∞' : String(step.alphas[i]);
          const bStr = step.betas[i] === Infinity ? '+∞' : String(step.betas[i]);
          ctx.font = '10px ui-monospace, monospace';
          ctx.fillStyle = '#94a3b8';
          ctx.fillText(`α:${aStr} β:${bStr}`, sp.sx, sp.sy - rad - 9);
        }
        ctx.restore();
      }
    }

    ctx.restore();
  }, [size, viewportRef, vpVersion, searchMode, grid, gridFrames, gridStepIdx, startCell, goalCell, gameSteps, treeStepIdx, gameAlgo]);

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
      if (searchMode === 'grid') {
        setGridStepIdx((i) => Math.min(gridFrames.length - 1, i + 1));
      } else {
        setTreeStepIdx((i) => Math.min(gameSteps.length - 1, i + 1));
      }
      stepOnce();
    }
  }, [stepSignal, searchMode, gridFrames.length, gameSteps.length, stepOnce]);

  // Grid cell painting
  const dragRef = useRef<'none' | 'paint' | 'pan'>('none');
  const lastMouseRef = useRef({ x: 0, y: 0 });

  const applyBrushAt = (sx: number, sy: number) => {
    if (searchMode !== 'grid' || brush === 'pan') return;
    const { wx, wy } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
    const halfW = (COLS * 0.85) * 0.5;
    const halfH = (ROWS * 0.85) * 0.5;
    const c = Math.floor((wx + halfW) / 0.85);
    const r = Math.floor((halfH - wy) / 0.85);
    if (r < 0 || r >= ROWS || c < 0 || c >= COLS) return;

    if (brush === 'start') {
      setStartCell([r, c]);
      return;
    }
    if (brush === 'goal') {
      setGoalCell([r, c]);
      return;
    }
    const targetVal: CellType = brush === 'wall' ? 1 : brush === 'weight' ? 2 : 0;
    setGrid((prev) => {
      if (prev[r]![c] === targetVal) return prev;
      const copy = prev.map((row) => [...row]);
      copy[r]![c] = targetVal;
      return copy;
    });
  };

  const curGridFrame = gridFrames[clamp(gridStepIdx, 0, gridFrames.length - 1)]!;
  const curTreeStep = gameSteps[clamp(treeStepIdx, 0, gameSteps.length - 1)]!;

  useEffect(() => {
    reportLabMetrics(12, {
      searchMode,
      gridAlgo,
      visitedCount: curGridFrame.visited.size,
      pathCost: curGridFrame.cost,
      pathFound: curGridFrame.path.length > 0,
      gameAlgo,
      prunedCount: curTreeStep.prunedCount,
      evaluatedCount: curTreeStep.evaluatedCount,
    });
  }, [
    searchMode,
    gridAlgo,
    curGridFrame.visited.size,
    curGridFrame.cost,
    curGridFrame.path.length,
    gameAlgo,
    curTreeStep.prunedCount,
    curTreeStep.evaluatedCount,
  ]);

  return (
    <div className="flex flex-col lg:flex-row w-full h-full overflow-hidden bg-[#090D16]">
      <aside className="w-full lg:w-[360px] shrink-0 bg-[#111827] border-b lg:border-b-0 lg:border-r border-[#1F2937] flex flex-col max-h-[46vh] lg:max-h-full overflow-y-auto">
        {/* Sub-mode switcher */}
        <div className="p-3.5 border-b border-[#1F2937] space-y-2.5">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
            <Compass className="w-3.5 h-3.5 text-cyan-400" />
            Search &amp; Decision Mode
          </div>
          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              onClick={() => onSearchModeChange('grid')}
              className={`inline-flex items-center justify-center gap-1.5 py-1.5 rounded-lg text-xs font-medium border ${
                searchMode === 'grid'
                  ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              <Grid className="w-3.5 h-3.5" /> Grid Pathfinding
            </button>
            <button
              type="button"
              onClick={() => onSearchModeChange('gametree')}
              className={`inline-flex items-center justify-center gap-1.5 py-1.5 rounded-lg text-xs font-medium border ${
                searchMode === 'gametree'
                  ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              <GitFork className="w-3.5 h-3.5" /> Game Trees
            </button>
          </div>
        </div>

        {searchMode === 'grid' ? (
          <div className="p-3.5 space-y-3">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              Pathfinding Algorithm
            </div>
            <div className="grid grid-cols-3 gap-1.5">
              {([
                { id: 'bfs', label: 'BFS' },
                { id: 'dfs', label: 'DFS' },
                { id: 'ucs', label: 'UCS' },
                { id: 'greedy', label: 'Greedy' },
                { id: 'astar', label: 'A*' },
              ] as Array<{ id: GridAlgoId; label: string }>).map((a) => (
                <button
                  key={a.id}
                  type="button"
                  onClick={() => onGridAlgoChange(a.id)}
                  className={`py-1.5 rounded-lg text-xs font-medium border ${
                    gridAlgo === a.id
                      ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                      : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                  }`}
                >
                  {a.label}
                </button>
              ))}
            </div>

            {(gridAlgo === 'astar' || gridAlgo === 'greedy') && (
              <div className="flex gap-1.5">
                {(['manhattan', 'euclidean'] as GridHeuristicId[]).map((h) => (
                  <button
                    key={h}
                    type="button"
                    onClick={() => onGridHeuristicChange(h)}
                    className={`flex-1 py-1 rounded text-xs capitalize border ${
                      gridHeuristic === h
                        ? 'bg-cyan-500/15 text-cyan-300 border-cyan-500/40'
                        : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                    }`}
                  >
                    {h}
                  </button>
                ))}
              </div>
            )}

            <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 pt-1">
              Terrain &amp; Marker Brushes
            </div>
            <div className="grid grid-cols-3 gap-1.5">
              {([
                { id: 'wall', label: 'Wall', icon: <Square className="w-3 h-3" /> },
                { id: 'weight', label: 'Cost 5', icon: <Mountain className="w-3 h-3 text-amber-400" /> },
                { id: 'erase', label: 'Erase', icon: <Eraser className="w-3 h-3" /> },
                { id: 'start', label: 'Start', icon: <Play className="w-3 h-3 text-cyan-400" /> },
                { id: 'goal', label: 'Goal', icon: <Flag className="w-3 h-3 text-rose-400" /> },
                { id: 'pan', label: 'Pan', icon: <Move className="w-3 h-3" /> },
              ] as Array<{ id: GridBrush; label: string; icon: React.ReactNode }>).map((b) => (
                <button
                  key={b.id}
                  type="button"
                  onClick={() => setBrush(b.id)}
                  className={`inline-flex items-center justify-center gap-1 py-1.5 rounded-lg text-[11px] font-medium border ${
                    brush === b.id
                      ? 'bg-cyan-500/20 text-cyan-200 border-cyan-400/50'
                      : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                  }`}
                >
                  {b.icon} {b.label}
                </button>
              ))}
            </div>

            <div className="flex gap-1.5">
              <button
                type="button"
                onClick={() => setGridStepIdx(0)}
                className="flex-1 py-1.5 rounded-lg bg-[#0D1320] hover:bg-[#192338] border border-[#263246] text-xs text-cyan-300"
              >
                Replay Search
              </button>
              <button
                type="button"
                onClick={() =>
                  setGrid(
                    Array.from({ length: ROWS }, () =>
                      Array.from({ length: COLS }, () => 0 as CellType)
                    )
                  )
                }
                className="px-3 py-1.5 rounded-lg bg-[#0D1320] hover:bg-rose-500/15 border border-[#263246] text-xs text-slate-300"
              >
                Clear Grid
              </button>
            </div>

            <div className="grid grid-cols-3 gap-1.5 font-mono text-xs tabular-nums pt-1">
              <div className="p-2 rounded-lg bg-[#0D1320] border border-[#1F2937]">
                <div className="text-[10px] text-slate-400">Visited</div>
                <div className="text-cyan-300 font-bold">{curGridFrame.visited.size}</div>
              </div>
              <div className="p-2 rounded-lg bg-[#0D1320] border border-[#1F2937]">
                <div className="text-[10px] text-slate-400">Path Len</div>
                <div className="text-emerald-300 font-bold">
                  {curGridFrame.path.length > 0 ? curGridFrame.path.length - 1 : '—'}
                </div>
              </div>
              <div className="p-2 rounded-lg bg-[#0D1320] border border-[#1F2937]">
                <div className="text-[10px] text-slate-400">Cost</div>
                <div className="text-amber-300 font-bold">
                  {curGridFrame.path.length > 0 ? curGridFrame.cost : '—'}
                </div>
              </div>
            </div>
          </div>
        ) : (
          <div className="p-3.5 space-y-3">
            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                onClick={() => onGameAlgoChange('minimax')}
                className={`py-1.5 rounded-lg text-xs font-medium border ${
                  gameAlgo === 'minimax'
                    ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                    : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                }`}
              >
                Minimax
              </button>
              <button
                type="button"
                onClick={() => onGameAlgoChange('alphabeta')}
                className={`inline-flex items-center justify-center gap-1 py-1.5 rounded-lg text-xs font-medium border ${
                  gameAlgo === 'alphabeta'
                    ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                    : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
                }`}
              >
                <Scissors className="w-3.5 h-3.5" /> Alpha-Beta
              </button>
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                <span>Editable Leaf Utilities</span>
                <button
                  type="button"
                  onClick={() =>
                    setLeaves(
                      Array.from({ length: 8 }, () => Math.floor(Math.random() * 19) - 5)
                    )
                  }
                  className="inline-flex items-center gap-1 text-cyan-400 hover:text-cyan-300 normal-case font-normal"
                >
                  <RefreshCw className="w-3 h-3" /> Randomize
                </button>
              </div>
              <div className="grid grid-cols-4 gap-1.5">
                {leaves.map((val, idx) => (
                  <input
                    key={idx}
                    type="number"
                    value={val}
                    onChange={(e) => {
                      const nv = Number(e.target.value);
                      if (Number.isFinite(nv)) {
                        setLeaves((prev) => prev.map((v, i) => (i === idx ? clamp(nv, -99, 99) : v)));
                      }
                    }}
                    className="w-full px-1.5 py-1 rounded bg-[#090D16] border border-[#263246] text-center font-mono text-xs text-slate-100"
                  />
                ))}
              </div>
            </div>

            <button
              type="button"
              onClick={() => setTreeStepIdx(0)}
              className="w-full py-1.5 rounded-lg bg-[#0D1320] hover:bg-[#192338] border border-[#263246] text-xs text-cyan-300"
            >
              Replay Tree Traversal
            </button>

            <div className="grid grid-cols-2 gap-2 font-mono text-xs tabular-nums">
              <div className="p-2.5 rounded-lg bg-[#0D1320] border border-[#1F2937]">
                <div className="text-[10px] text-slate-400">Nodes Evaluated</div>
                <div className="text-base font-bold text-cyan-300">{curTreeStep.evaluatedCount}</div>
              </div>
              <div className="p-2.5 rounded-lg bg-[#0D1320] border border-[#1F2937]">
                <div className="text-[10px] text-slate-400">Nodes Pruned</div>
                <div className="text-base font-bold text-rose-300">{curTreeStep.prunedCount}</div>
              </div>
            </div>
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
            if (e.button === 1 || spaceDown || searchMode === 'gametree' || brush === 'pan') {
              dragRef.current = 'pan';
              return;
            }
            dragRef.current = 'paint';
            applyBrushAt(sx, sy);
          }}
          onMouseMove={(e) => {
            const r = e.currentTarget.getBoundingClientRect();
            const sx = e.clientX - r.left;
            const sy = e.clientY - r.top;
            const dx = sx - lastMouseRef.current.x;
            const dy = sy - lastMouseRef.current.y;
            lastMouseRef.current = { x: sx, y: sy };
            if (dragRef.current === 'pan') panByPixels(dx, dy);
            else if (dragRef.current === 'paint') applyBrushAt(sx, sy);
          }}
          onMouseUp={() => {
            dragRef.current = 'none';
          }}
          onMouseLeave={() => {
            dragRef.current = 'none';
          }}
          {...bindTouchGestures(size, {
            onStart: (sx, sy) => {
              if (searchMode === 'gametree' || brush === 'pan') return false;
              dragRef.current = 'paint';
              applyBrushAt(sx, sy);
              return true;
            },
            onMove: (sx, sy) => {
              if (dragRef.current === 'paint') applyBrushAt(sx, sy);
            },
            onEnd: () => {
              dragRef.current = 'none';
            },
            onCancel: () => {
              dragRef.current = 'none';
            },
          })}
          className={`w-full h-full block ${
            spaceDown || searchMode === 'gametree' || brush === 'pan'
              ? 'cursor-grab active:cursor-grabbing'
              : 'cursor-crosshair'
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
