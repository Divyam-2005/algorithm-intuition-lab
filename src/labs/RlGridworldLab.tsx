import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertOctagon,
  Bot,
  Eraser,
  Flag,
  Move,
  Play,
  RotateCcw,
  Square,
} from 'lucide-react';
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
import type { RlAlgoId } from '../utils/urlState';

export interface RlGridworldLabProps {
  fpsTarget: FpsTarget;
  isPlaying: boolean;
  speed: number;
  stepSignal: number;
  resetSignal: number;
  algo: RlAlgoId;
  onAlgoChange: (a: RlAlgoId) => void;
  alpha: number;
  onAlphaChange: (a: number) => void;
  gamma: number;
  onGammaChange: (g: number) => void;
  epsilon: number;
  onEpsilonChange: (e: number) => void;
  slip: number;
  onSlipChange: (s: number) => void;
  onTelemetry: (t: TelemetrySnapshot) => void;
}

const COLS = 8;
const ROWS = 6;
const DEFAULT_VP: Viewport2D = { centerX: 0, centerY: 0, scale: 56 };

type CellKind = 'empty' | 'wall' | 'goal' | 'hazard';
type RlBrush = 'wall' | 'goal' | 'hazard' | 'empty' | 'start' | 'pan';

// Actions: 0=Up, 1=Right, 2=Down, 3=Left
const DIRS: Array<[number, number]> = [
  [-1, 0],
  [0, 1],
  [1, 0],
  [0, -1],
];

function createDefaultGrid(): CellKind[][] {
  const g: CellKind[][] = Array.from({ length: ROWS }, () =>
    Array.from({ length: COLS }, () => 'empty' as CellKind)
  );
  g[0]![7] = 'goal';
  g[1]![7] = 'hazard';
  g[2]![3] = 'wall';
  g[3]![3] = 'wall';
  g[1]![2] = 'wall';
  g[4]![5] = 'hazard';
  g[3]![5] = 'wall';
  return g;
}

function qValColor(q: number): string {
  const t = clamp(q / 10, -1, 1);
  if (t > 0.02) {
    return `rgba(16, 185, 129, ${(0.14 + t * 0.65).toFixed(2)})`;
  }
  if (t < -0.02) {
    return `rgba(244, 63, 94, ${(0.14 + -t * 0.65).toFixed(2)})`;
  }
  return 'rgba(15, 23, 42, 0.75)';
}

export const RlGridworldLab: React.FC<RlGridworldLabProps> = ({
  fpsTarget,
  isPlaying,
  speed,
  stepSignal,
  resetSignal,
  algo,
  onAlgoChange,
  alpha,
  onAlphaChange,
  gamma,
  onGammaChange,
  epsilon,
  onEpsilonChange,
  slip,
  onSlipChange,
  onTelemetry,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const size = useHiDPICanvas(canvasRef);
  const spaceDown = useSpacePanKey();
  const { viewportRef, version: vpVersion, resetView, zoomAt, panByPixels, bindTouchGestures } =
    useViewportPanZoom(DEFAULT_VP, 24, 140);

  const [grid, setGrid] = useState<CellKind[][]>(createDefaultGrid);
  const [startCell, setStartCell] = useState<[number, number]>([5, 0]);
  const [brush, setBrush] = useState<RlBrush>('wall');
  const [stepPenalty, setStepPenalty] = useState(-0.08);
  const [showPolicy, setShowPolicy] = useState(true);

  // Q-table: [ROWS * COLS * 4]
  const qTableRef = useRef<Float64Array>(new Float64Array(ROWS * COLS * 4));
  const agentRef = useRef<{ r: number; c: number; epReturn: number }>({
    r: startCell[0],
    c: startCell[1],
    epReturn: 0,
  });
  const statsRef = useRef({ episodes: 0, lastReturn: 0, steps: 0 });
  const [statsUi, setStatsUi] = useState({ episodes: 0, lastReturn: 0, steps: 0 });

  const resetQ = useCallback(() => {
    qTableRef.current.fill(0);
    agentRef.current = { r: startCell[0], c: startCell[1], epReturn: 0 };
    statsRef.current = { episodes: 0, lastReturn: 0, steps: 0 };
    setStatsUi({ episodes: 0, lastReturn: 0, steps: 0 });
  }, [startCell]);

  const lastResetRef = useRef(resetSignal);
  useEffect(() => {
    if (resetSignal !== lastResetRef.current) {
      lastResetRef.current = resetSignal;
      resetQ();
      resetView();
    }
  }, [resetSignal, resetQ, resetView]);

  const paramsRef = useRef({ grid, startCell, algo, alpha, gamma, epsilon, slip, stepPenalty });
  paramsRef.current = { grid, startCell, algo, alpha, gamma, epsilon, slip, stepPenalty };

  const transition = useCallback(
    (r: number, c: number, action: number): { nr: number; nc: number; reward: number; terminal: boolean } => {
      const { grid: g, stepPenalty: sp, slip: sl } = paramsRef.current;
      // Apply stochastic slip perpendicular to chosen action
      let actualA = action;
      const roll = Math.random();
      if (roll < sl * 0.5) actualA = (action + 1) % 4;
      else if (roll < sl) actualA = (action + 3) % 4;

      const [dr, dc] = DIRS[actualA]!;
      let nr = r + dr;
      let nc = c + dc;
      if (nr < 0 || nr >= ROWS || nc < 0 || nc >= COLS || g[nr]![nc] === 'wall') {
        nr = r;
        nc = c;
      }
      const kind = g[nr]![nc]!;
      if (kind === 'goal') return { nr, nc, reward: 10, terminal: true };
      if (kind === 'hazard') return { nr, nc, reward: -10, terminal: true };
      return { nr, nc, reward: sp, terminal: false };
    },
    []
  );

  const stepRl = useCallback(() => {
    const { grid: g, startCell: sc, algo: curAlgo, alpha: a, gamma: gm, epsilon: eps, slip: sl, stepPenalty: sp } =
      paramsRef.current;
    const Q = qTableRef.current;

    if (curAlgo === 'value_iter') {
      // Full Bellman optimality sweep across all states
      const nextQ = new Float64Array(Q.length);
      for (let r = 0; r < ROWS; r++) {
        for (let c = 0; c < COLS; c++) {
          const kind = g[r]![c]!;
          if (kind === 'wall' || kind === 'goal' || kind === 'hazard') continue;
          for (let act = 0; act < 4; act++) {
            const outcomes = [
              { dir: act, prob: 1 - sl },
              { dir: (act + 1) % 4, prob: sl * 0.5 },
              { dir: (act + 3) % 4, prob: sl * 0.5 },
            ];
            let val = 0;
            for (const o of outcomes) {
              const [dr, dc] = DIRS[o.dir]!;
              let nr = r + dr;
              let nc = c + dc;
              if (nr < 0 || nr >= ROWS || nc < 0 || nc >= COLS || g[nr]![nc] === 'wall') {
                nr = r;
                nc = c;
              }
              const nk = g[nr]![nc]!;
              if (nk === 'goal') {
                val += o.prob * 10;
              } else if (nk === 'hazard') {
                val += o.prob * -10;
              } else {
                const nIdx = (nr * COLS + nc) * 4;
                const maxNext = Math.max(Q[nIdx]!, Q[nIdx + 1]!, Q[nIdx + 2]!, Q[nIdx + 3]!);
                val += o.prob * (sp + gm * maxNext);
              }
            }
            nextQ[(r * COLS + c) * 4 + act] = val;
          }
        }
      }
      qTableRef.current.set(nextQ);
      statsRef.current.episodes += 1;
      statsRef.current.steps += 1;
      return;
    }

    // Q-Learning single agent step
    const ag = agentRef.current;
    const sIdx = (ag.r * COLS + ag.c) * 4;

    // Epsilon-greedy action selection
    let act = 0;
    if (Math.random() < eps) {
      act = Math.floor(Math.random() * 4);
    } else {
      let bestVal = -Infinity;
      const ties: number[] = [];
      for (let i = 0; i < 4; i++) {
        const v = Q[sIdx + i]!;
        if (v > bestVal + 1e-6) {
          bestVal = v;
          ties.length = 0;
          ties.push(i);
        } else if (Math.abs(v - bestVal) <= 1e-6) {
          ties.push(i);
        }
      }
      act = ties[Math.floor(Math.random() * ties.length)] ?? 0;
    }

    const { nr, nc, reward, terminal } = transition(ag.r, ag.c, act);
    const nIdx = (nr * COLS + nc) * 4;
    const maxNextQ = terminal ? 0 : Math.max(Q[nIdx]!, Q[nIdx + 1]!, Q[nIdx + 2]!, Q[nIdx + 3]!);

    const tdTarget = reward + gm * maxNextQ;
    Q[sIdx + act] = clamp(Q[sIdx + act]! + a * (tdTarget - Q[sIdx + act]!), -50, 50);

    ag.epReturn += reward;
    statsRef.current.steps += 1;

    if (terminal || statsRef.current.steps % 120 === 0) {
      statsRef.current.episodes += 1;
      statsRef.current.lastReturn = ag.epReturn;
      ag.r = sc[0];
      ag.c = sc[1];
      ag.epReturn = 0;
    } else {
      ag.r = nr;
      ag.c = nc;
    }
  }, [transition]);

  const accumRef = useRef(0);
  const lastUiRef = useRef(0);
  const handleFixedStep = useCallback(
    (dt: number) => {
      const rate = algo === 'value_iter' ? 8 : 28;
      accumRef.current += dt * rate;
      let stepped = false;
      while (accumRef.current >= 1) {
        accumRef.current -= 1;
        stepRl();
        stepped = true;
      }
      if (stepped) {
        const now = performance.now();
        if (now - lastUiRef.current > 110) {
          lastUiRef.current = now;
          setStatsUi({ ...statsRef.current });
        }
      }
    },
    [algo, stepRl]
  );

  useEffect(() => {
    const Q = qTableRef.current;
    let goalCount = 0;
    let hazardCount = 0;
    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        if (grid[r]![c] === 'goal') goalCount++;
        if (grid[r]![c] === 'hazard') hazardCount++;
      }
    }
    // Check if greedy policy from startCell reaches a goal within 32 steps
    let cr = startCell[0];
    let cc = startCell[1];
    let reaches = false;
    const seen = new Set<string>();
    for (let s = 0; s < 32; s++) {
      const k = `${cr},${cc}`;
      if (seen.has(k)) break;
      seen.add(k);
      if (grid[cr]![cc] === 'goal') {
        reaches = true;
        break;
      }
      if (grid[cr]![cc] === 'hazard' || grid[cr]![cc] === 'wall') break;
      const idx = (cr * COLS + cc) * 4;
      let bestA = 0;
      let bestQ = -Infinity;
      for (let a = 0; a < 4; a++) {
        if (Q[idx + a]! > bestQ) {
          bestQ = Q[idx + a]!;
          bestA = a;
        }
      }
      if (Math.abs(bestQ) < 1e-6) break;
      const [dr, dc] = DIRS[bestA]!;
      const nr = cr + dr;
      const nc = cc + dc;
      if (nr < 0 || nr >= ROWS || nc < 0 || nc >= COLS || grid[nr]![nc] === 'wall') break;
      cr = nr;
      cc = nc;
      if (grid[cr]![cc] === 'goal') {
        reaches = true;
        break;
      }
    }

    reportLabMetrics(20, {
      algo,
      episodes: statsUi.episodes,
      lastReturn: statsUi.lastReturn,
      slip,
      gamma,
      goalCount,
      hazardCount,
      policyReachesGoal: reaches,
    });
  }, [algo, statsUi.episodes, statsUi.lastReturn, slip, gamma, grid, startCell]);

  const handleRender = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const { width, height, dpr } = size;
    const vp = viewportRef.current;
    const theme = getCanvasTheme();
    const Q = qTableRef.current;

    ctx.save();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = theme.bg;
    ctx.fillRect(0, 0, width, height);

    const cellPx = vp.scale;
    const halfW = COLS * 0.5;
    const halfH = ROWS * 0.5;

    for (let r = 0; r < ROWS; r++) {
      for (let c = 0; c < COLS; c++) {
        const sp = worldToScreen(-halfW + c, halfH - r, vp, width, height);
        const kind = grid[r]![c]!;

        if (kind === 'wall') {
          ctx.fillStyle = '#334155';
          ctx.fillRect(sp.sx, sp.sy, cellPx - 1, cellPx - 1);
        } else if (kind === 'goal') {
          ctx.fillStyle = 'rgba(16, 185, 129, 0.35)';
          ctx.fillRect(sp.sx, sp.sy, cellPx - 1, cellPx - 1);
          ctx.save();
          ctx.font = 'bold 13px ui-monospace, monospace';
          ctx.fillStyle = '#34d399';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText('+10', sp.sx + cellPx * 0.5, sp.sy + cellPx * 0.5);
          ctx.restore();
        } else if (kind === 'hazard') {
          ctx.fillStyle = 'rgba(244, 63, 94, 0.35)';
          ctx.fillRect(sp.sx, sp.sy, cellPx - 1, cellPx - 1);
          ctx.save();
          ctx.font = 'bold 13px ui-monospace, monospace';
          ctx.fillStyle = '#fb7185';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText('-10', sp.sx + cellPx * 0.5, sp.sy + cellPx * 0.5);
          ctx.restore();
        } else {
          // Draw 4 Q-value directional triangles (Up=0, Right=1, Down=2, Left=3)
          const idx = (r * COLS + c) * 4;
          const cx = sp.sx + cellPx * 0.5;
          const cy = sp.sy + cellPx * 0.5;
          const x0 = sp.sx;
          const y0 = sp.sy;
          const x1 = sp.sx + cellPx - 1;
          const y1 = sp.sy + cellPx - 1;

          const tris: Array<[number, number, number, number]> = [
            [x0, y0, x1, y0], // Up
            [x1, y0, x1, y1], // Right
            [x1, y1, x0, y1], // Down
            [x0, y1, x0, y0], // Left
          ];

          let bestAct = 0;
          let bestQ = -Infinity;
          for (let a = 0; a < 4; a++) {
            const qv = Q[idx + a]!;
            if (qv > bestQ) {
              bestQ = qv;
              bestAct = a;
            }
            const t = tris[a]!;
            ctx.fillStyle = qValColor(qv);
            ctx.beginPath();
            ctx.moveTo(cx, cy);
            ctx.lineTo(t[0], t[1]);
            ctx.lineTo(t[2], t[3]);
            ctx.closePath();
            ctx.fill();
          }

          // Optimal policy arrow
          if (showPolicy && Math.abs(bestQ) > 1e-4) {
            const [dr, dc] = DIRS[bestAct]!;
            const ang = Math.atan2(dr, dc);
            const len = cellPx * 0.24;
            const ex = cx + Math.cos(ang) * len;
            const ey = cy + Math.sin(ang) * len;
            ctx.strokeStyle = theme.isLight ? 'rgba(15, 23, 42, 0.85)' : 'rgba(248, 250, 252, 0.85)';
            ctx.lineWidth = 1.8;
            ctx.beginPath();
            ctx.moveTo(cx - Math.cos(ang) * len * 0.6, cy - Math.sin(ang) * len * 0.6);
            ctx.lineTo(ex, ey);
            ctx.lineTo(ex - 5 * Math.cos(ang - 0.5), ey - 5 * Math.sin(ang - 0.5));
            ctx.moveTo(ex, ey);
            ctx.lineTo(ex - 5 * Math.cos(ang + 0.5), ey - 5 * Math.sin(ang + 0.5));
            ctx.stroke();
          }
        }

        ctx.strokeStyle = '#1E293B';
        ctx.lineWidth = 1;
        ctx.strokeRect(sp.sx, sp.sy, cellPx - 1, cellPx - 1);
      }
    }

    // Start marker
    const sSp = worldToScreen(-halfW + startCell[1], halfH - startCell[0], vp, width, height);
    ctx.save();
    ctx.font = 'bold 10px ui-monospace, monospace';
    ctx.fillStyle = '#38bdf8';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'alphabetic';
    ctx.fillText('S', sSp.sx + 4, sSp.sy + 12);
    ctx.restore();

    // Animated Agent (in Q-Learning mode)
    if (algo === 'qlearning') {
      const ag = agentRef.current;
      const aSp = worldToScreen(-halfW + ag.c + 0.5, halfH - ag.r - 0.5, vp, width, height);
      ctx.save();
      ctx.fillStyle = '#22d3ee';
      ctx.shadowColor = '#22d3ee';
      ctx.shadowBlur = 12;
      ctx.beginPath();
      ctx.arc(aSp.sx, aSp.sy, cellPx * 0.22, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#090D16';
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.restore();
    }

    ctx.restore();
  }, [size, viewportRef, vpVersion, grid, startCell, algo, showPolicy]);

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
      stepRl();
      setStatsUi({ ...statsRef.current });
      stepOnce();
    }
  }, [stepSignal, stepRl, stepOnce]);

  const dragRef = useRef<'none' | 'paint' | 'pan'>('none');
  const lastMouseRef = useRef({ x: 0, y: 0 });

  const paintCellAt = (sx: number, sy: number) => {
    if (brush === 'pan') return;
    const { wx, wy } = screenToWorld(sx, sy, viewportRef.current, size.width, size.height);
    const c = Math.floor(wx + COLS * 0.5);
    const r = Math.floor(ROWS * 0.5 - wy);
    if (r < 0 || r >= ROWS || c < 0 || c >= COLS) return;

    if (brush === 'start') {
      setStartCell([r, c]);
      agentRef.current = { r, c, epReturn: 0 };
      return;
    }
    setGrid((prev) => {
      if (prev[r]![c] === brush) return prev;
      const copy = prev.map((row) => [...row]);
      copy[r]![c] = brush;
      return copy;
    });
  };

  return (
    <div className="flex flex-col lg:flex-row w-full h-full overflow-hidden bg-[#090D16]">
      <aside className="w-full lg:w-[360px] shrink-0 bg-[#111827] border-b lg:border-b-0 lg:border-r border-[#1F2937] flex flex-col max-h-[46vh] lg:max-h-full overflow-y-auto">
        <IntuitionCard
          bullets={[
            'Each cell splits into 4 Q-value triangles (N, E, S, W): emerald = high reward, rose = hazard.',
            'Watch the cyan agent explore via ε-greedy Q-Learning or switch to Value Iteration for instant Bellman sweeps.',
            'Paint walls, +10 Goals, or -10 Hazards, and increase Slip % to see how optimal policies avoid risky cliffs.',
          ]}
        />

        <div className="p-3.5 border-b border-[#1F2937] space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
              <Bot className="w-3.5 h-3.5 text-cyan-400" />
              MDP Solver
            </span>
            <button
              type="button"
              onClick={resetQ}
              className="text-[11px] text-cyan-400 hover:text-cyan-300 font-medium"
            >
              Reset Q-Table
            </button>
          </div>

          <div className="grid grid-cols-2 gap-1.5">
            <button
              type="button"
              onClick={() => onAlgoChange('qlearning')}
              className={`py-1.5 rounded-lg text-xs font-medium border ${
                algo === 'qlearning'
                  ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              Q-Learning
            </button>
            <button
              type="button"
              onClick={() => onAlgoChange('value_iter')}
              className={`py-1.5 rounded-lg text-xs font-medium border ${
                algo === 'value_iter'
                  ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50'
                  : 'bg-[#0D1320] text-slate-400 border-[#1F2937]'
              }`}
            >
              Value Iteration
            </button>
          </div>

          <div className="grid grid-cols-3 gap-1.5 pt-1">
            {([
              { id: 'wall', label: 'Wall', icon: <Square className="w-3 h-3" /> },
              { id: 'goal', label: '+10 Goal', icon: <Flag className="w-3 h-3 text-emerald-400" /> },
              { id: 'hazard', label: '-10 Pit', icon: <AlertOctagon className="w-3 h-3 text-rose-400" /> },
              { id: 'empty', label: 'Empty', icon: <Eraser className="w-3 h-3" /> },
              { id: 'start', label: 'Start', icon: <Play className="w-3 h-3 text-cyan-400" /> },
              { id: 'pan', label: 'Pan', icon: <Move className="w-3 h-3" /> },
            ] as Array<{ id: RlBrush; label: string; icon: React.ReactNode }>).map((b) => (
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
        </div>

        <div className="p-3.5 border-b border-[#1F2937] space-y-2.5">
          {algo === 'qlearning' && (
            <>
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-300">Learning Rate (α)</span>
                  <span className="font-mono text-cyan-300 tabular-nums">{alpha.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0.05}
                  max={1.0}
                  step={0.05}
                  value={alpha}
                  onChange={(e) => onAlphaChange(Number(e.target.value))}
                  className="w-full"
                />
              </div>
              <div>
                <div className="flex justify-between text-xs mb-1">
                  <span className="text-slate-300">Exploration (ε)</span>
                  <span className="font-mono text-cyan-300 tabular-nums">{epsilon.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1.0}
                  step={0.02}
                  value={epsilon}
                  onChange={(e) => onEpsilonChange(Number(e.target.value))}
                  className="w-full"
                />
              </div>
            </>
          )}

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-300">Discount Factor (γ)</span>
              <span className="font-mono text-cyan-300 tabular-nums">{gamma.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.5}
              max={0.99}
              step={0.01}
              value={gamma}
              onChange={(e) => onGammaChange(Number(e.target.value))}
              className="w-full"
            />
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-300">Stochastic Slip</span>
              <span className="font-mono text-amber-300 tabular-nums">{(slip * 100).toFixed(0)}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={0.4}
              step={0.02}
              value={slip}
              onChange={(e) => onSlipChange(Number(e.target.value))}
              className="w-full"
            />
          </div>

          <div>
            <div className="flex justify-between text-xs mb-1">
              <span className="text-slate-300">Living Step Penalty</span>
              <span className="font-mono text-rose-300 tabular-nums">{stepPenalty.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={-1.0}
              max={-0.01}
              step={0.02}
              value={stepPenalty}
              onChange={(e) => setStepPenalty(Number(e.target.value))}
              className="w-full"
            />
          </div>

          <label className="inline-flex items-center gap-2 text-xs text-slate-300 cursor-pointer">
            <input
              type="checkbox"
              checked={showPolicy}
              onChange={(e) => setShowPolicy(e.target.checked)}
              className="rounded border-slate-600 bg-slate-800 text-cyan-500"
            />
            Show Optimal Policy Arrows (π*)
          </label>
        </div>

        <div className="p-3.5 grid grid-cols-2 gap-2 font-mono text-xs tabular-nums">
          <div className="p-2.5 rounded-lg bg-[#0D1320] border border-[#1F2937]">
            <div className="text-[10px] text-slate-400">
              {algo === 'qlearning' ? 'Episodes' : 'Sweeps'}
            </div>
            <div className="text-base font-bold text-cyan-300">{statsUi.episodes}</div>
          </div>
          <div className="p-2.5 rounded-lg bg-[#0D1320] border border-[#1F2937]">
            <div className="text-[10px] text-slate-400">Last Return</div>
            <div className="text-base font-bold text-emerald-300">
              {formatNum(statsUi.lastReturn, 2)}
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
            if (e.button === 1 || spaceDown || brush === 'pan') {
              dragRef.current = 'pan';
              return;
            }
            dragRef.current = 'paint';
            paintCellAt(sx, sy);
          }}
          onMouseMove={(e) => {
            const r = e.currentTarget.getBoundingClientRect();
            const sx = e.clientX - r.left;
            const sy = e.clientY - r.top;
            const dx = sx - lastMouseRef.current.x;
            const dy = sy - lastMouseRef.current.y;
            lastMouseRef.current = { x: sx, y: sy };
            if (dragRef.current === 'pan') panByPixels(dx, dy);
            else if (dragRef.current === 'paint') paintCellAt(sx, sy);
          }}
          onMouseUp={() => {
            dragRef.current = 'none';
          }}
          onMouseLeave={() => {
            dragRef.current = 'none';
          }}
          {...bindTouchGestures(size, {
            onStart: (sx, sy) => {
              if (brush === 'pan') return false;
              dragRef.current = 'paint';
              paintCellAt(sx, sy);
              return true;
            },
            onMove: (sx, sy) => {
              if (dragRef.current === 'paint') paintCellAt(sx, sy);
            },
            onEnd: () => {
              dragRef.current = 'none';
            },
            onCancel: () => {
              dragRef.current = 'none';
            },
          })}
          className={`w-full h-full block ${
            spaceDown || brush === 'pan' ? 'cursor-grab active:cursor-grabbing' : 'cursor-crosshair'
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
