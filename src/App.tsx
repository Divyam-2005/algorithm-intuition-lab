import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Activity,
  Box,
  Check,
  ChevronDown,
  Compass,
  Cpu,
  Dice5,
  Flame,
  Gauge,
  GitBranch,
  Layers,
  Maximize2,
  Pause,
  Play,
  RotateCcw,
  ScatterChart,
  Share2,
  SkipForward,
  Sparkles,
  TrendingUp,
} from 'lucide-react';
import { ErrorBoundary } from './components/ErrorBoundary';
import type { FpsTarget, TelemetrySnapshot } from './engine/simulationLoop';
import { BackpropLab } from './labs/BackpropLab';
import { BiasVarianceLab } from './labs/BiasVarianceLab';
import { ClassificationLab } from './labs/ClassificationLab';
import { ClusteringLab } from './labs/ClusteringLab';
import { GraphStudioLab } from './labs/GraphStudioLab';
import { LinearAlgebraLab } from './labs/LinearAlgebraLab';
import { OptimizerRaceLab } from './labs/OptimizerRaceLab';
import { PcaLab } from './labs/PcaLab';
import { ProbabilityLab } from './labs/ProbabilityLab';
import { SearchGamesLab } from './labs/SearchGamesLab';
import { SvmMarginLab } from './labs/SvmMarginLab';
import { TreesEnsemblesLab } from './labs/TreesEnsemblesLab';
import {
  DEFAULT_SHAREABLE_STATE,
  decodeUrlState,
  encodeUrlState,
  type ShareableLabState,
  type TabId,
} from './utils/urlState';

interface TabDef {
  id: TabId;
  shortLabel: string;
  title: string;
  icon: React.ReactNode;
}

interface CategoryGroup {
  id: string;
  label: string;
  tabs: TabDef[];
}

const CATEGORIES: CategoryGroup[] = [
  {
    id: 'math',
    label: 'Math & Optimization',
    tabs: [
      {
        id: 'graph',
        shortLabel: '1. Equation Studio',
        title: 'Universal Equation & Multi-Mode Graph Studio',
        icon: <Activity className="w-3.5 h-3.5" />,
      },
      {
        id: 'optimizer',
        shortLabel: '2. Optimizer Race',
        title: '2D Optimization & Gradient Descent Race',
        icon: <Flame className="w-3.5 h-3.5" />,
      },
      {
        id: 'linalg',
        shortLabel: '3. Linear Algebra',
        title: 'Linear Algebra, Matrix & Eigen-Space Lab',
        icon: <Box className="w-3.5 h-3.5" />,
      },
    ],
  },
  {
    id: 'core-ml',
    label: 'Core Machine Learning',
    tabs: [
      {
        id: 'classification',
        shortLabel: '4. Classification',
        title: 'ML Classification, Kernels & Overfitting Sandbox',
        icon: <Sparkles className="w-3.5 h-3.5" />,
      },
      {
        id: 'clustering',
        shortLabel: '5. Clustering',
        title: 'Clustering Lab (K-Means & Gaussian Mixture Models)',
        icon: <Layers className="w-3.5 h-3.5" />,
      },
      {
        id: 'pca',
        shortLabel: '6. PCA',
        title: 'Dimensionality Reduction (PCA & Variance Projection)',
        icon: <ScatterChart className="w-3.5 h-3.5" />,
      },
      {
        id: 'biasvar',
        shortLabel: '7. Bias-Variance',
        title: 'Bias-Variance Tradeoff & Regularization Lab',
        icon: <TrendingUp className="w-3.5 h-3.5" />,
      },
    ],
  },
  {
    id: 'trees-dl',
    label: 'Trees, Margins & Deep Learning',
    tabs: [
      {
        id: 'trees',
        shortLabel: '8. Trees & Ensembles',
        title: 'Decision Trees, Random Forest & Gradient Boosting',
        icon: <GitBranch className="w-3.5 h-3.5" />,
      },
      {
        id: 'svm',
        shortLabel: '9. SVM Margin Lab',
        title: 'Support Vector Machines & Margin Lab',
        icon: <Maximize2 className="w-3.5 h-3.5" />,
      },
      {
        id: 'backprop',
        shortLabel: '11. Backprop & Gradient Flow',
        title: 'Backpropagation & Gradient Flow Visualizer',
        icon: <Cpu className="w-3.5 h-3.5" />,
      },
    ],
  },
  {
    id: 'prob-ai',
    label: 'Probability & AI Search',
    tabs: [
      {
        id: 'probability',
        shortLabel: '10. Probability, Bayes & CLT',
        title: "Probability Distributions, Bayes' Rule & CLT",
        icon: <Dice5 className="w-3.5 h-3.5" />,
      },
      {
        id: 'search',
        shortLabel: '12. AI Search & Game Trees',
        title: 'Grid Pathfinding & Adversarial Game Trees',
        icon: <Compass className="w-3.5 h-3.5" />,
      },
    ],
  },
];

const ALL_TABS: TabDef[] = CATEGORIES.flatMap((c) => c.tabs);

function getInitialLabState(): ShareableLabState {
  if (typeof window === 'undefined') return DEFAULT_SHAREABLE_STATE;
  const decoded = decodeUrlState(window.location.search);
  return {
    ...DEFAULT_SHAREABLE_STATE,
    ...decoded,
    gParams: decoded.gParams ?? DEFAULT_SHAREABLE_STATE.gParams,
    mat: decoded.mat ?? DEFAULT_SHAREABLE_STATE.mat,
  };
}

export const App: React.FC = () => {
  const [labState, setLabState] = useState<ShareableLabState>(getInitialLabState);
  const [isPlaying, setIsPlaying] = useState(true);
  const [stepSignal, setStepSignal] = useState(0);
  const [resetSignal, setResetSignal] = useState(0);
  const [copiedLink, setCopiedLink] = useState(false);
  const [openMenu, setOpenMenu] = useState<string | null>(null);
  const navRef = useRef<HTMLElement | null>(null);

  const [telemetry, setTelemetry] = useState<TelemetrySnapshot>({
    fps: 144,
    frameTimeMs: 1.4,
    viewportWidth: 1024,
    viewportHeight: 680,
    dpr: 1,
  });

  useEffect(() => {
    const active = ALL_TABS.find((t) => t.id === labState.tab);
    document.title = active
      ? `${active.title} — Algorithm Intuition Lab`
      : 'Algorithm Intuition Lab';
  }, [labState.tab]);

  useEffect(() => {
    const onPointerDown = (e: MouseEvent) => {
      if (navRef.current && !navRef.current.contains(e.target as Node)) {
        setOpenMenu(null);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpenMenu(null);
    };
    window.addEventListener('mousedown', onPointerDown);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('mousedown', onPointerDown);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, []);

  const handleCopyShareLink = async () => {
    const shareUrl = encodeUrlState(labState);
    try {
      window.history.replaceState(null, '', shareUrl);
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(shareUrl);
      }
    } catch {
      // Fallback: URL is already updated in address bar
    }
    setCopiedLink(true);
    window.setTimeout(() => setCopiedLink(false), 2000);
  };

  const handleSendToOptimizer = useCallback((expr: string) => {
    setLabState((prev) => ({
      ...prev,
      tab: 'optimizer',
      optSurface: 'custom',
      optCustomExpr: expr,
    }));
  }, []);

  const handleResetActiveLab = useCallback(() => {
    setResetSignal((s) => s + 1);
    setLabState((prev) => {
      switch (prev.tab) {
        case 'graph':
          return {
            ...prev,
            gMode: DEFAULT_SHAREABLE_STATE.gMode,
            gEq: DEFAULT_SHAREABLE_STATE.gEq,
            gEq2: DEFAULT_SHAREABLE_STATE.gEq2,
            gPreset: DEFAULT_SHAREABLE_STATE.gPreset,
            gParams: { ...DEFAULT_SHAREABLE_STATE.gParams },
          };
        case 'optimizer':
          return {
            ...prev,
            optSurface: DEFAULT_SHAREABLE_STATE.optSurface,
            optLr: DEFAULT_SHAREABLE_STATE.optLr,
            optBeta: DEFAULT_SHAREABLE_STATE.optBeta,
            optNoise: DEFAULT_SHAREABLE_STATE.optNoise,
            optX0: DEFAULT_SHAREABLE_STATE.optX0,
            optY0: DEFAULT_SHAREABLE_STATE.optY0,
          };
        case 'linalg':
          return { ...prev, mat: [...DEFAULT_SHAREABLE_STATE.mat] };
        case 'classification':
          return {
            ...prev,
            clsDataset: DEFAULT_SHAREABLE_STATE.clsDataset,
            clsNoise: DEFAULT_SHAREABLE_STATE.clsNoise,
            clsModel: DEFAULT_SHAREABLE_STATE.clsModel,
            clsK: DEFAULT_SHAREABLE_STATE.clsK,
            clsMetric: DEFAULT_SHAREABLE_STATE.clsMetric,
            clsKernel: DEFAULT_SHAREABLE_STATE.clsKernel,
            clsGamma: DEFAULT_SHAREABLE_STATE.clsGamma,
            clsHidden: DEFAULT_SHAREABLE_STATE.clsHidden,
            clsAct: DEFAULT_SHAREABLE_STATE.clsAct,
            clsLr: DEFAULT_SHAREABLE_STATE.clsLr,
            clsL2: DEFAULT_SHAREABLE_STATE.clsL2,
          };
        case 'clustering':
          return {
            ...prev,
            cluAlgo: DEFAULT_SHAREABLE_STATE.cluAlgo,
            cluK: DEFAULT_SHAREABLE_STATE.cluK,
            cluPreset: DEFAULT_SHAREABLE_STATE.cluPreset,
          };
        case 'pca':
          return {
            ...prev,
            pcaPreset: DEFAULT_SHAREABLE_STATE.pcaPreset,
            pcaShowProj: DEFAULT_SHAREABLE_STATE.pcaShowProj,
          };
        case 'biasvar':
          return {
            ...prev,
            bvTarget: DEFAULT_SHAREABLE_STATE.bvTarget,
            bvCustomExpr: DEFAULT_SHAREABLE_STATE.bvCustomExpr,
            bvDegree: DEFAULT_SHAREABLE_STATE.bvDegree,
            bvRegType: DEFAULT_SHAREABLE_STATE.bvRegType,
            bvLambda: DEFAULT_SHAREABLE_STATE.bvLambda,
            bvNoise: DEFAULT_SHAREABLE_STATE.bvNoise,
            bvBootstrap: DEFAULT_SHAREABLE_STATE.bvBootstrap,
          };
        case 'trees':
          return {
            ...prev,
            treeMode: DEFAULT_SHAREABLE_STATE.treeMode,
            treeDepth: DEFAULT_SHAREABLE_STATE.treeDepth,
            treeCount: DEFAULT_SHAREABLE_STATE.treeCount,
            treeDataset: DEFAULT_SHAREABLE_STATE.treeDataset,
          };
        case 'svm':
          return {
            ...prev,
            svmKernel: DEFAULT_SHAREABLE_STATE.svmKernel,
            svmC: DEFAULT_SHAREABLE_STATE.svmC,
            svmGamma: DEFAULT_SHAREABLE_STATE.svmGamma,
            svmDataset: DEFAULT_SHAREABLE_STATE.svmDataset,
          };
        case 'probability':
          return {
            ...prev,
            probMode: DEFAULT_SHAREABLE_STATE.probMode,
            probDist: DEFAULT_SHAREABLE_STATE.probDist,
            probParamA: DEFAULT_SHAREABLE_STATE.probParamA,
            probParamB: DEFAULT_SHAREABLE_STATE.probParamB,
            probBoundA: DEFAULT_SHAREABLE_STATE.probBoundA,
            probBoundB: DEFAULT_SHAREABLE_STATE.probBoundB,
            cltPop: DEFAULT_SHAREABLE_STATE.cltPop,
            cltSampleSize: DEFAULT_SHAREABLE_STATE.cltSampleSize,
          };
        case 'backprop':
          return {
            ...prev,
            bpLayers: DEFAULT_SHAREABLE_STATE.bpLayers,
            bpAct: DEFAULT_SHAREABLE_STATE.bpAct,
            bpInitScale: DEFAULT_SHAREABLE_STATE.bpInitScale,
          };
        case 'search':
          return {
            ...prev,
            searchMode: DEFAULT_SHAREABLE_STATE.searchMode,
            gridAlgo: DEFAULT_SHAREABLE_STATE.gridAlgo,
            gridHeuristic: DEFAULT_SHAREABLE_STATE.gridHeuristic,
            gameAlgo: DEFAULT_SHAREABLE_STATE.gameAlgo,
          };
      }
    });
  }, []);

  const activeTabMeta = ALL_TABS.find((t) => t.id === labState.tab)!;

  return (
    <ErrorBoundary scopeName="Algorithm Intuition Lab" onReset={handleResetActiveLab}>
      <div className="flex flex-col h-screen w-screen bg-[#090D16] text-slate-100 overflow-hidden">
        {/* Top Studio Control Header */}
        <header className="shrink-0 bg-[#111827] border-b border-[#1F2937] px-3 py-2 flex flex-col gap-2 z-30">
          {/* Row 1: Brand + Playback + FPS Target + Telemetry + Share */}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <div className="w-7 h-7 rounded-lg bg-gradient-to-br from-cyan-500/30 to-emerald-500/30 border border-cyan-400/40 flex items-center justify-center shadow-inner">
                <Activity className="w-4 h-4 text-cyan-300" />
              </div>
              <div className="flex items-center gap-2">
                <h1 className="text-sm font-bold tracking-tight text-white">
                  Algorithm Intuition Lab
                </h1>
                <span className="hidden sm:inline-flex items-center px-1.5 py-0.5 rounded bg-cyan-500/15 border border-cyan-500/30 text-[10px] font-mono text-cyan-300">
                  12 Labs &bull; 144Hz+
                </span>
              </div>
            </div>

            {/* Playback & Speed Controls */}
            <div className="flex flex-wrap items-center gap-1.5 sm:gap-2">
              <div className="flex items-center bg-[#090D16] border border-[#1F2937] rounded-lg p-0.5">
                <button
                  type="button"
                  onClick={() => setIsPlaying((p) => !p)}
                  className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-xs font-medium transition-colors ${
                    isPlaying
                      ? 'bg-cyan-500/20 text-cyan-300'
                      : 'bg-emerald-500/20 text-emerald-300'
                  }`}
                  title={isPlaying ? 'Pause simulation' : 'Play simulation'}
                >
                  {isPlaying ? (
                    <>
                      <Pause className="w-3.5 h-3.5" />
                      <span className="hidden md:inline">Pause</span>
                    </>
                  ) : (
                    <>
                      <Play className="w-3.5 h-3.5" />
                      <span className="hidden md:inline">Play</span>
                    </>
                  )}
                </button>
                <button
                  type="button"
                  onClick={() => setStepSignal((s) => s + 1)}
                  className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-xs text-slate-300 hover:bg-[#151E2E] transition-colors"
                  title="Single Step"
                >
                  <SkipForward className="w-3.5 h-3.5" />
                  <span className="hidden xl:inline">Step</span>
                </button>
                <button
                  type="button"
                  onClick={() => setResetSignal((s) => s + 1)}
                  className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-xs text-slate-300 hover:bg-[#151E2E] transition-colors"
                  title="Reset Simulation"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  <span className="hidden xl:inline">Reset</span>
                </button>
              </div>

              {/* Speed Slider */}
              <div className="hidden sm:flex items-center gap-2 px-2.5 py-1 rounded-lg bg-[#090D16] border border-[#1F2937]">
                <span className="text-[11px] text-slate-400">Speed</span>
                <input
                  type="range"
                  min={0.25}
                  max={4.0}
                  step={0.25}
                  value={labState.speed}
                  onChange={(e) =>
                    setLabState((prev) => ({ ...prev, speed: Number(e.target.value) }))
                  }
                  className="w-16"
                />
                <span className="text-[11px] font-mono text-cyan-300 tabular-nums w-9 text-right">
                  {labState.speed.toFixed(2)}x
                </span>
              </div>

              {/* Refresh Rate / FPS Target Selector */}
              <div className="flex items-center gap-1.5 px-2 py-1 rounded-lg bg-[#090D16] border border-[#1F2937]">
                <Gauge className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
                <select
                  value={labState.fps}
                  onChange={(e) =>
                    setLabState((prev) => ({ ...prev, fps: e.target.value as FpsTarget }))
                  }
                  aria-label="Refresh Rate Target"
                  className="bg-transparent text-xs text-slate-200 focus:outline-none cursor-pointer"
                >
                  <option value="auto" className="bg-[#111827]">
                    Auto (Native Hz)
                  </option>
                  <option value="60" className="bg-[#111827]">
                    60 FPS
                  </option>
                  <option value="120" className="bg-[#111827]">
                    120 FPS
                  </option>
                  <option value="144" className="bg-[#111827]">
                    144 FPS
                  </option>
                  <option value="uncapped" className="bg-[#111827]">
                    Uncapped
                  </option>
                </select>
              </div>

              {/* Live Telemetry Pill */}
              <div className="hidden md:flex items-center gap-2 px-2.5 py-1 rounded-lg bg-[#090D16] border border-[#1F2937] font-mono text-[11px] tabular-nums">
                <span className="inline-flex items-center gap-1 text-emerald-400 font-semibold">
                  <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" />
                  {telemetry.fps} FPS
                </span>
                <span className="text-slate-600">|</span>
                <span className="text-cyan-300">{telemetry.frameTimeMs.toFixed(2)} ms</span>
                <span className="text-slate-600">|</span>
                <span className="text-slate-400">
                  {telemetry.viewportWidth}&times;{telemetry.viewportHeight}
                </span>
              </div>

              {/* Shareable Link Button */}
              <button
                type="button"
                onClick={handleCopyShareLink}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium border transition-colors ${
                  copiedLink
                    ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40'
                    : 'bg-cyan-500/15 hover:bg-cyan-500/25 text-cyan-200 border-cyan-500/40'
                }`}
              >
                {copiedLink ? (
                  <>
                    <Check className="w-3.5 h-3.5" />
                    <span>Link Copied</span>
                  </>
                ) : (
                  <>
                    <Share2 className="w-3.5 h-3.5" />
                    <span className="hidden sm:inline">Copy Shareable Link</span>
                    <span className="sm:hidden">Share</span>
                  </>
                )}
              </button>
            </div>
          </div>

          {/* Row 2: 4 Compact Category Dropdown Menus + Active Lab Badge */}
          <nav ref={navRef} className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5">
              {CATEGORIES.map((cat) => {
                const isGroupActive = cat.tabs.some((t) => t.id === labState.tab);
                const isOpen = openMenu === cat.id;
                return (
                  <div key={cat.id} className="relative">
                    <button
                      type="button"
                      onClick={() => setOpenMenu(isOpen ? null : cat.id)}
                      className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border transition-all ${
                        isGroupActive
                          ? 'bg-cyan-500/20 text-cyan-200 border-cyan-500/50 shadow-sm'
                          : 'bg-[#0D1320] hover:bg-[#172033] text-slate-300 border-[#1F2937]'
                      }`}
                    >
                      <span>{cat.label}</span>
                      <ChevronDown
                        className={`w-3.5 h-3.5 transition-transform ${
                          isOpen ? 'rotate-180' : ''
                        }`}
                      />
                    </button>

                    {isOpen && (
                      <div className="absolute left-0 mt-1.5 w-60 rounded-xl bg-[#111827] border border-[#263246] shadow-2xl p-1.5 z-50 space-y-0.5">
                        {cat.tabs.map((t) => {
                          const active = labState.tab === t.id;
                          return (
                            <button
                              key={t.id}
                              type="button"
                              onClick={() => {
                                setLabState((prev) => ({ ...prev, tab: t.id }));
                                setOpenMenu(null);
                              }}
                              className={`w-full flex items-center gap-2 px-2.5 py-2 rounded-lg text-xs font-medium text-left transition-colors ${
                                active
                                  ? 'bg-cyan-500/20 text-cyan-200 border border-cyan-500/40'
                                  : 'text-slate-300 hover:bg-[#192338] border border-transparent'
                              }`}
                            >
                              <span className={active ? 'text-cyan-300' : 'text-slate-400'}>
                                {t.icon}
                              </span>
                              <span className="truncate">{t.shortLabel}</span>
                            </button>
                          );
                        })}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>

            {/* Active Lab Badge */}
            <div className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-[#090D16] border border-[#1F2937] text-xs text-cyan-300 font-medium">
              {activeTabMeta.icon}
              <span>{activeTabMeta.shortLabel}</span>
            </div>
          </nav>
        </header>

        {/* Active Lab Viewport */}
        <main className="flex-1 min-h-0 overflow-hidden">
          <ErrorBoundary
            key={labState.tab}
            scopeName={activeTabMeta.title}
            onReset={handleResetActiveLab}
          >
            {labState.tab === 'graph' && (
              <GraphStudioLab
                fpsTarget={labState.fps}
                isPlaying={isPlaying}
                speed={labState.speed}
                stepSignal={stepSignal}
                resetSignal={resetSignal}
                mode={labState.gMode}
                onModeChange={(gMode) => setLabState((prev) => ({ ...prev, gMode }))}
                eq1={labState.gEq}
                eq2={labState.gEq2}
                onEq1Change={(gEq) => setLabState((prev) => ({ ...prev, gEq }))}
                onEq2Change={(gEq2) => setLabState((prev) => ({ ...prev, gEq2 }))}
                presetId={labState.gPreset}
                onPresetChange={(gPreset) => setLabState((prev) => ({ ...prev, gPreset }))}
                params={labState.gParams}
                onParamsChange={(gParams) => setLabState((prev) => ({ ...prev, gParams }))}
                onTelemetry={setTelemetry}
                onSendToOptimizer={handleSendToOptimizer}
              />
            )}

            {labState.tab === 'optimizer' && (
              <OptimizerRaceLab
                fpsTarget={labState.fps}
                isPlaying={isPlaying}
                speed={labState.speed}
                stepSignal={stepSignal}
                resetSignal={resetSignal}
                surface={labState.optSurface}
                onSurfaceChange={(optSurface) =>
                  setLabState((prev) => ({ ...prev, optSurface }))
                }
                customExpr={labState.optCustomExpr}
                onCustomExprChange={(optCustomExpr) =>
                  setLabState((prev) => ({ ...prev, optCustomExpr }))
                }
                lr={labState.optLr}
                onLrChange={(optLr) => setLabState((prev) => ({ ...prev, optLr }))}
                beta={labState.optBeta}
                onBetaChange={(optBeta) => setLabState((prev) => ({ ...prev, optBeta }))}
                noise={labState.optNoise}
                onNoiseChange={(optNoise) => setLabState((prev) => ({ ...prev, optNoise }))}
                startX={labState.optX0}
                startY={labState.optY0}
                onStartChange={(optX0, optY0) =>
                  setLabState((prev) => ({ ...prev, optX0, optY0 }))
                }
                onTelemetry={setTelemetry}
              />
            )}

            {labState.tab === 'linalg' && (
              <LinearAlgebraLab
                fpsTarget={labState.fps}
                isPlaying={isPlaying}
                speed={labState.speed}
                stepSignal={stepSignal}
                resetSignal={resetSignal}
                matrix={labState.mat}
                onMatrixChange={(mat) => setLabState((prev) => ({ ...prev, mat }))}
                onTelemetry={setTelemetry}
              />
            )}

            {labState.tab === 'classification' && (
              <ClassificationLab
                fpsTarget={labState.fps}
                isPlaying={isPlaying}
                speed={labState.speed}
                stepSignal={stepSignal}
                resetSignal={resetSignal}
                dataset={labState.clsDataset}
                onDatasetChange={(clsDataset) =>
                  setLabState((prev) => ({ ...prev, clsDataset }))
                }
                noise={labState.clsNoise}
                onNoiseChange={(clsNoise) => setLabState((prev) => ({ ...prev, clsNoise }))}
                model={labState.clsModel}
                onModelChange={(clsModel) => setLabState((prev) => ({ ...prev, clsModel }))}
                knnK={labState.clsK}
                onKnnKChange={(clsK) => setLabState((prev) => ({ ...prev, clsK }))}
                knnMetric={labState.clsMetric}
                onKnnMetricChange={(clsMetric) =>
                  setLabState((prev) => ({ ...prev, clsMetric }))
                }
                kernelType={labState.clsKernel}
                onKernelTypeChange={(clsKernel) =>
                  setLabState((prev) => ({ ...prev, clsKernel }))
                }
                gamma={labState.clsGamma}
                onGammaChange={(clsGamma) => setLabState((prev) => ({ ...prev, clsGamma }))}
                hiddenUnits={labState.clsHidden}
                onHiddenUnitsChange={(clsHidden) =>
                  setLabState((prev) => ({ ...prev, clsHidden }))
                }
                activation={labState.clsAct}
                onActivationChange={(clsAct) => setLabState((prev) => ({ ...prev, clsAct }))}
                lr={labState.clsLr}
                onLrChange={(clsLr) => setLabState((prev) => ({ ...prev, clsLr }))}
                l2={labState.clsL2}
                onL2Change={(clsL2) => setLabState((prev) => ({ ...prev, clsL2 }))}
                onTelemetry={setTelemetry}
              />
            )}

            {labState.tab === 'clustering' && (
              <ClusteringLab
                fpsTarget={labState.fps}
                isPlaying={isPlaying}
                speed={labState.speed}
                stepSignal={stepSignal}
                resetSignal={resetSignal}
                algo={labState.cluAlgo}
                onAlgoChange={(cluAlgo) => setLabState((prev) => ({ ...prev, cluAlgo }))}
                k={labState.cluK}
                onKChange={(cluK) => setLabState((prev) => ({ ...prev, cluK }))}
                preset={labState.cluPreset}
                onPresetChange={(cluPreset) => setLabState((prev) => ({ ...prev, cluPreset }))}
                onTelemetry={setTelemetry}
              />
            )}

            {labState.tab === 'pca' && (
              <PcaLab
                fpsTarget={labState.fps}
                isPlaying={isPlaying}
                speed={labState.speed}
                stepSignal={stepSignal}
                resetSignal={resetSignal}
                preset={labState.pcaPreset}
                onPresetChange={(pcaPreset) => setLabState((prev) => ({ ...prev, pcaPreset }))}
                showProjections={labState.pcaShowProj}
                onShowProjectionsChange={(pcaShowProj) =>
                  setLabState((prev) => ({ ...prev, pcaShowProj }))
                }
                onTelemetry={setTelemetry}
              />
            )}

            {labState.tab === 'biasvar' && (
              <BiasVarianceLab
                fpsTarget={labState.fps}
                isPlaying={isPlaying}
                speed={labState.speed}
                stepSignal={stepSignal}
                resetSignal={resetSignal}
                target={labState.bvTarget}
                onTargetChange={(bvTarget) => setLabState((prev) => ({ ...prev, bvTarget }))}
                customExpr={labState.bvCustomExpr}
                onCustomExprChange={(bvCustomExpr) =>
                  setLabState((prev) => ({ ...prev, bvCustomExpr }))
                }
                degree={labState.bvDegree}
                onDegreeChange={(bvDegree) => setLabState((prev) => ({ ...prev, bvDegree }))}
                regType={labState.bvRegType}
                onRegTypeChange={(bvRegType) =>
                  setLabState((prev) => ({ ...prev, bvRegType }))
                }
                lambda={labState.bvLambda}
                onLambdaChange={(bvLambda) => setLabState((prev) => ({ ...prev, bvLambda }))}
                noise={labState.bvNoise}
                onNoiseChange={(bvNoise) => setLabState((prev) => ({ ...prev, bvNoise }))}
                bootstrap={labState.bvBootstrap}
                onBootstrapChange={(bvBootstrap) =>
                  setLabState((prev) => ({ ...prev, bvBootstrap }))
                }
                onTelemetry={setTelemetry}
              />
            )}

            {labState.tab === 'trees' && (
              <TreesEnsemblesLab
                fpsTarget={labState.fps}
                isPlaying={isPlaying}
                speed={labState.speed}
                stepSignal={stepSignal}
                resetSignal={resetSignal}
                mode={labState.treeMode}
                onModeChange={(treeMode) => setLabState((prev) => ({ ...prev, treeMode }))}
                maxDepth={labState.treeDepth}
                onMaxDepthChange={(treeDepth) => setLabState((prev) => ({ ...prev, treeDepth }))}
                treeCount={labState.treeCount}
                onTreeCountChange={(treeCount) => setLabState((prev) => ({ ...prev, treeCount }))}
                dataset={labState.treeDataset}
                onDatasetChange={(treeDataset) =>
                  setLabState((prev) => ({ ...prev, treeDataset }))
                }
                onTelemetry={setTelemetry}
              />
            )}

            {labState.tab === 'svm' && (
              <SvmMarginLab
                fpsTarget={labState.fps}
                isPlaying={isPlaying}
                speed={labState.speed}
                stepSignal={stepSignal}
                resetSignal={resetSignal}
                kernel={labState.svmKernel}
                onKernelChange={(svmKernel) => setLabState((prev) => ({ ...prev, svmKernel }))}
                costC={labState.svmC}
                onCostCChange={(svmC) => setLabState((prev) => ({ ...prev, svmC }))}
                gamma={labState.svmGamma}
                onGammaChange={(svmGamma) => setLabState((prev) => ({ ...prev, svmGamma }))}
                dataset={labState.svmDataset}
                onDatasetChange={(svmDataset) =>
                  setLabState((prev) => ({ ...prev, svmDataset }))
                }
                onTelemetry={setTelemetry}
              />
            )}

            {labState.tab === 'probability' && (
              <ProbabilityLab
                fpsTarget={labState.fps}
                isPlaying={isPlaying}
                speed={labState.speed}
                stepSignal={stepSignal}
                resetSignal={resetSignal}
                mode={labState.probMode}
                onModeChange={(probMode) => setLabState((prev) => ({ ...prev, probMode }))}
                dist={labState.probDist}
                onDistChange={(probDist) => setLabState((prev) => ({ ...prev, probDist }))}
                paramA={labState.probParamA}
                onParamAChange={(probParamA) =>
                  setLabState((prev) => ({ ...prev, probParamA }))
                }
                paramB={labState.probParamB}
                onParamBChange={(probParamB) =>
                  setLabState((prev) => ({ ...prev, probParamB }))
                }
                boundA={labState.probBoundA}
                onBoundAChange={(probBoundA) =>
                  setLabState((prev) => ({ ...prev, probBoundA }))
                }
                boundB={labState.probBoundB}
                onBoundBChange={(probBoundB) =>
                  setLabState((prev) => ({ ...prev, probBoundB }))
                }
                cltPop={labState.cltPop}
                onCltPopChange={(cltPop) => setLabState((prev) => ({ ...prev, cltPop }))}
                cltSampleSize={labState.cltSampleSize}
                onCltSampleSizeChange={(cltSampleSize) =>
                  setLabState((prev) => ({ ...prev, cltSampleSize }))
                }
                onTelemetry={setTelemetry}
              />
            )}

            {labState.tab === 'backprop' && (
              <BackpropLab
                fpsTarget={labState.fps}
                isPlaying={isPlaying}
                speed={labState.speed}
                stepSignal={stepSignal}
                resetSignal={resetSignal}
                layers={labState.bpLayers}
                onLayersChange={(bpLayers) => setLabState((prev) => ({ ...prev, bpLayers }))}
                activation={labState.bpAct}
                onActivationChange={(bpAct) => setLabState((prev) => ({ ...prev, bpAct }))}
                initScale={labState.bpInitScale}
                onInitScaleChange={(bpInitScale) =>
                  setLabState((prev) => ({ ...prev, bpInitScale }))
                }
                onTelemetry={setTelemetry}
              />
            )}

            {labState.tab === 'search' && (
              <SearchGamesLab
                fpsTarget={labState.fps}
                isPlaying={isPlaying}
                speed={labState.speed}
                stepSignal={stepSignal}
                resetSignal={resetSignal}
                searchMode={labState.searchMode}
                onSearchModeChange={(searchMode) =>
                  setLabState((prev) => ({ ...prev, searchMode }))
                }
                gridAlgo={labState.gridAlgo}
                onGridAlgoChange={(gridAlgo) => setLabState((prev) => ({ ...prev, gridAlgo }))}
                gridHeuristic={labState.gridHeuristic}
                onGridHeuristicChange={(gridHeuristic) =>
                  setLabState((prev) => ({ ...prev, gridHeuristic }))
                }
                gameAlgo={labState.gameAlgo}
                onGameAlgoChange={(gameAlgo) => setLabState((prev) => ({ ...prev, gameAlgo }))}
                onTelemetry={setTelemetry}
              />
            )}
          </ErrorBoundary>
        </main>
      </div>
    </ErrorBoundary>
  );
};

export default App;
