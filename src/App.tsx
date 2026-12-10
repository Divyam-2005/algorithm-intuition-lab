import React, { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  BarChart2,
  BookMarked,
  BookOpen,
  Bot,
  Box,
  Camera,
  Check,
  ChevronDown,
  Code2,
  Compass,
  Cpu,
  Dice5,
  Download,
  Eye,
  Flame,
  Gauge,
  GitBranch,
  Layers,
  Maximize2,
  Minimize2,
  Moon,
  Network,
  Pause,
  Play,
  RotateCcw,
  ScatterChart,
  Search,
  Share2,
  Sigma,
  SkipForward,
  Sliders,
  Sparkles,
  Sun,
  TrendingUp,
  Upload,
  Wand2,
  Wifi,
  X,
} from 'lucide-react';
import { Analytics } from '@vercel/analytics/react';
import { CanvasExportMenu, exportActiveCanvasPng } from './components/CanvasExportMenu';
import { CommandPalette, type CommandLabItem } from './components/CommandPalette';
import { PythonCodeModal } from './components/PythonCodeModal';
import { DATA_DROP_EVENT, setPendingDroppedDataset } from './components/DataImportModal';
import { ErrorBoundary } from './components/ErrorBoundary';
import { PinnedChallengePill } from './components/PinnedChallengePill';
import { StudyHandbookModal } from './components/StudyHandbookModal';
import { TheoryDrawer, type TheoryDrawerMode } from './components/TheoryDrawer';
import { useTheme } from './context/ThemeContext';
import { parseDataText } from './utils/dataImporter';
import { markLabVisited } from './challenges/challengeBus';
import { TAB_ID_TO_LAB_NUM } from './challenges/types';
import type { FpsTarget, TelemetrySnapshot } from './engine/simulationLoop';
import {
  DEFAULT_SHAREABLE_STATE,
  decodeUrlState,
  encodeUrlState,
  type ShareableLabState,
  type TabId,
} from './utils/urlState';

// Lazy-loaded labs for fast initial load & clean code-splitting
const GraphStudioLab = lazy(() =>
  import('./labs/GraphStudioLab').then((m) => ({ default: m.GraphStudioLab }))
);
const OptimizerRaceLab = lazy(() =>
  import('./labs/OptimizerRaceLab').then((m) => ({ default: m.OptimizerRaceLab }))
);
const LinearAlgebraLab = lazy(() =>
  import('./labs/LinearAlgebraLab').then((m) => ({ default: m.LinearAlgebraLab }))
);
const ClassificationLab = lazy(() =>
  import('./labs/ClassificationLab').then((m) => ({ default: m.ClassificationLab }))
);
const ClusteringLab = lazy(() =>
  import('./labs/ClusteringLab').then((m) => ({ default: m.ClusteringLab }))
);
const PcaLab = lazy(() =>
  import('./labs/PcaLab').then((m) => ({ default: m.PcaLab }))
);
const BiasVarianceLab = lazy(() =>
  import('./labs/BiasVarianceLab').then((m) => ({ default: m.BiasVarianceLab }))
);
const TreesEnsemblesLab = lazy(() =>
  import('./labs/TreesEnsemblesLab').then((m) => ({ default: m.TreesEnsemblesLab }))
);
const SvmMarginLab = lazy(() =>
  import('./labs/SvmMarginLab').then((m) => ({ default: m.SvmMarginLab }))
);
const ProbabilityLab = lazy(() =>
  import('./labs/ProbabilityLab').then((m) => ({ default: m.ProbabilityLab }))
);
const BackpropLab = lazy(() =>
  import('./labs/BackpropLab').then((m) => ({ default: m.BackpropLab }))
);
const SearchGamesLab = lazy(() =>
  import('./labs/SearchGamesLab').then((m) => ({ default: m.SearchGamesLab }))
);
const ComplexConformalLab = lazy(() =>
  import('./labs/ComplexConformalLab').then((m) => ({ default: m.ComplexConformalLab }))
);
const TaylorRiemannLab = lazy(() =>
  import('./labs/TaylorRiemannLab').then((m) => ({ default: m.TaylorRiemannLab }))
);
const RocMetricsLab = lazy(() =>
  import('./labs/RocMetricsLab').then((m) => ({ default: m.RocMetricsLab }))
);
const ManifoldLab = lazy(() =>
  import('./labs/ManifoldLab').then((m) => ({ default: m.ManifoldLab }))
);
const CnnFilterLab = lazy(() =>
  import('./labs/CnnFilterLab').then((m) => ({ default: m.CnnFilterLab }))
);
const AttentionLab = lazy(() =>
  import('./labs/AttentionLab').then((m) => ({ default: m.AttentionLab }))
);
const DiffusionLab = lazy(() =>
  import('./labs/DiffusionLab').then((m) => ({ default: m.DiffusionLab }))
);
const RlGridworldLab = lazy(() =>
  import('./labs/RlGridworldLab').then((m) => ({ default: m.RlGridworldLab }))
);

interface TabDef {
  id: TabId;
  shortLabel: string;
  title: string;
  keywords: string;
  icon: React.ReactNode;
}

interface CategoryGroup {
  id: string;
  label: string;
  tabs: TabDef[];
}

const CATEGORIES: CategoryGroup[] = [
  {
    id: 'calc-signals',
    label: 'Calculus & Signals',
    tabs: [
      {
        id: 'graph',
        shortLabel: '1. Equation Studio',
        title: 'Universal Equation & Multi-Mode Graph Studio',
        keywords: 'graph equation implicit parametric polar vector field ode 3d contour fourier',
        icon: <Activity className="w-3.5 h-3.5" />,
      },
      {
        id: 'complex',
        shortLabel: '13. Complex & Conformal Maps',
        title: 'Complex Plane, Euler Formula & Conformal Maps',
        keywords: 'complex euler conformal joukowsky airfoil z^2 exp 1/z sqrt',
        icon: <Compass className="w-3.5 h-3.5" />,
      },
      {
        id: 'taylor',
        shortLabel: '14. Taylor & Riemann Series',
        title: 'Taylor Series Approximation & Riemann Integration',
        keywords: 'taylor series maclaurin radius convergence riemann trapezoidal simpson integral',
        icon: <Sigma className="w-3.5 h-3.5" />,
      },
    ],
  },
  {
    id: 'linalg',
    label: 'Linear Algebra',
    tabs: [
      {
        id: 'linalg',
        shortLabel: '3. Linear Algebra',
        title: 'Linear Algebra, Matrix & Eigen-Space Lab',
        keywords: 'matrix determinant eigenvalues eigenvectors svd singular value basis',
        icon: <Box className="w-3.5 h-3.5" />,
      },
      {
        id: 'pca',
        shortLabel: '6. PCA',
        title: 'Dimensionality Reduction (PCA & Variance Projection)',
        keywords: 'pca principal component covariance variance projection orthogonal',
        icon: <ScatterChart className="w-3.5 h-3.5" />,
      },
    ],
  },
  {
    id: 'prob-metrics',
    label: 'Probability & Metrics',
    tabs: [
      {
        id: 'probability',
        shortLabel: '10. Probability, Bayes & CLT',
        title: "Probability Distributions, Bayes' Rule & CLT",
        keywords: 'probability pdf cdf normal binomial poisson beta chi-squared bayes posterior clt',
        icon: <Dice5 className="w-3.5 h-3.5" />,
      },
      {
        id: 'roc',
        shortLabel: '15. ROC-AUC & Threshold Metrics',
        title: 'ROC Curve, Precision-Recall & Confusion Matrix',
        keywords: 'roc auc precision recall f1 threshold confusion matrix imbalance',
        icon: <BarChart2 className="w-3.5 h-3.5" />,
      },
    ],
  },
  {
    id: 'core-ml',
    label: 'Core Machine Learning',
    tabs: [
      {
        id: 'optimizer',
        shortLabel: '2. Optimizer Race',
        title: '2D Optimization & Gradient Descent Race',
        keywords: 'sgd momentum nesterov adagrad rmsprop adam rosenbrock saddle loss',
        icon: <Flame className="w-3.5 h-3.5" />,
      },
      {
        id: 'classification',
        shortLabel: '4. Classification & Kernels',
        title: 'ML Classification, Kernels & Overfitting Sandbox',
        keywords: 'knn kernel rbf mlp neural network overfitting validation decision boundary',
        icon: <Sparkles className="w-3.5 h-3.5" />,
      },
      {
        id: 'clustering',
        shortLabel: '5. Clustering (K-Means/GMM)',
        title: 'Clustering Lab (K-Means & Gaussian Mixture Models)',
        keywords: 'kmeans voronoi gmm expectation maximization em elbow covariance',
        icon: <Layers className="w-3.5 h-3.5" />,
      },
      {
        id: 'biasvar',
        shortLabel: '7. Bias-Variance',
        title: 'Bias-Variance Tradeoff & Regularization Lab',
        keywords: 'bias variance ridge lasso l1 l2 polynomial bootstrap overfitting underfitting',
        icon: <TrendingUp className="w-3.5 h-3.5" />,
      },
      {
        id: 'trees',
        shortLabel: '8. Trees & Ensembles',
        title: 'Decision Trees, Random Forest & Gradient Boosting',
        keywords: 'decision tree gini entropy random forest bagging gradient boosting',
        icon: <GitBranch className="w-3.5 h-3.5" />,
      },
      {
        id: 'svm',
        shortLabel: '9. SVM Margin Lab',
        title: 'Support Vector Machines & Margin Lab',
        keywords: 'svm support vector hyperplane margin slack rbf kernel',
        icon: <Maximize2 className="w-3.5 h-3.5" />,
      },
      {
        id: 'manifold',
        shortLabel: '16. t-SNE vs. UMAP Manifolds',
        title: 't-SNE vs. UMAP Nonlinear Manifold Unwrapping',
        keywords: 'tsne umap manifold swiss roll perplexity neighbors dimensionality reduction',
        icon: <Network className="w-3.5 h-3.5" />,
      },
    ],
  },
  {
    id: 'dl-genai-ai',
    label: 'Deep Learning, GenAI & AI',
    tabs: [
      {
        id: 'backprop',
        shortLabel: '11. Backprop & Gradient Flow',
        title: 'Backpropagation & Gradient Flow Visualizer',
        keywords: 'backprop vanishing exploding gradient relu sigmoid tanh neural network',
        icon: <Cpu className="w-3.5 h-3.5" />,
      },
      {
        id: 'cnn',
        shortLabel: '17. CNN Filter Studio',
        title: 'CNN Convolution Kernels & Feature Maps',
        keywords: 'cnn convolution filter kernel edge detection pooling receptive field',
        icon: <Eye className="w-3.5 h-3.5" />,
      },
      {
        id: 'attention',
        shortLabel: '18. Transformer Self-Attention',
        title: 'Transformer Query-Key-Value Self-Attention',
        keywords: 'transformer attention qkv softmax multi-head causal mask llm',
        icon: <Sparkles className="w-3.5 h-3.5" />,
      },
      {
        id: 'diffusion',
        shortLabel: '19. Diffusion Generative Lab',
        title: 'Diffusion Forward Noising & Reverse Denoising',
        keywords: 'diffusion generative score matching denoising ddpm noise schedule',
        icon: <Wand2 className="w-3.5 h-3.5" />,
      },
      {
        id: 'search',
        shortLabel: '12. AI Search & Game Trees',
        title: 'Grid Pathfinding & Adversarial Game Trees',
        keywords: 'bfs dfs ucs greedy astar pathfinding minimax alpha beta pruning',
        icon: <Compass className="w-3.5 h-3.5" />,
      },
      {
        id: 'rl',
        shortLabel: '20. RL & Q-Learning Gridworld',
        title: 'Reinforcement Learning & Q-Learning Gridworld',
        keywords: 'rl q-learning mdp bellman reward policy epsilon greedy',
        icon: <Bot className="w-3.5 h-3.5" />,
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

const LabLoadingFallback: React.FC = () => (
  <div className="w-full h-full flex items-center justify-center bg-[#090D16] text-slate-400 text-xs font-mono">
    <div className="flex items-center gap-2.5 px-4 py-2.5 rounded-xl bg-[#111827] border border-[#1F2937]">
      <span className="w-2 h-2 rounded-full bg-cyan-400 animate-ping" />
      Loading visualization engine...
    </div>
  </div>
);

interface BeforeInstallPromptEvent extends Event {
  prompt: () => Promise<void>;
  userChoice: Promise<{ outcome: 'accepted' | 'dismissed' }>;
}

const DATA_IMPORT_TABS = new Set<TabId>([
  'classification',
  'clustering',
  'pca',
  'biasvar',
  'trees',
  'svm',
  'roc',
  'manifold',
]);

export const App: React.FC = () => {
  const [labState, setLabState] = useState<ShareableLabState>(getInitialLabState);
  const [isPlaying, setIsPlaying] = useState(true);
  const [stepSignal, setStepSignal] = useState(0);
  const [resetSignal, setResetSignal] = useState(0);
  const [copiedLink, setCopiedLink] = useState(false);
  const { theme, isLight, toggleTheme, zenMode, setZenMode, toggleZenMode } = useTheme();
  const [zenPngSaved, setZenPngSaved] = useState(false);
  const [fileDropOverlay, setFileDropOverlay] = useState(false);
  const [dropError, setDropError] = useState<string | null>(null);
  const [openMenu, setOpenMenu] = useState<string | null>(null);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [handbookOpen, setHandbookOpen] = useState(false);
  const [drawerMode, setDrawerMode] = useState<TheoryDrawerMode>('lesson');
  const [pinnedTracker, setPinnedTracker] = useState(false);
  const [mobileControlsOpen, setMobileControlsOpen] = useState(false);
  const [installPrompt, setInstallPrompt] = useState<BeforeInstallPromptEvent | null>(() => {
    if (typeof window === 'undefined') return null;
    return (
      (window as Window & { __deferredInstallPrompt?: BeforeInstallPromptEvent | null })
        .__deferredInstallPrompt ?? null
    );
  });
  const [installDismissed, setInstallDismissed] = useState(false);
  const [pythonOpen, setPythonOpen] = useState(false);
  const pwaSwSupported =
    typeof navigator !== 'undefined' && 'serviceWorker' in navigator;
  const navRef = useRef<HTMLElement | null>(null);
  const dragDepthRef = useRef(0);

  useEffect(() => {
    setLabState((prev) => (prev.theme === theme ? prev : { ...prev, theme }));
  }, [theme]);

  useEffect(() => {
    document.documentElement.setAttribute(
      'data-mobile-controls',
      mobileControlsOpen ? 'open' : 'closed'
    );
  }, [mobileControlsOpen]);

  useEffect(() => {
    if (labState.theory) setMobileControlsOpen(false);
  }, [labState.theory]);

  useEffect(() => {
    const win = window as Window & { __deferredInstallPrompt?: BeforeInstallPromptEvent | null };
    if (win.__deferredInstallPrompt) {
      setInstallPrompt(win.__deferredInstallPrompt);
    }
    const onBeforeInstall = (e: Event) => {
      e.preventDefault();
      win.__deferredInstallPrompt = e as BeforeInstallPromptEvent;
      setInstallPrompt(e as BeforeInstallPromptEvent);
    };
    const onBufferedInstall = () => {
      if (win.__deferredInstallPrompt) {
        setInstallPrompt(win.__deferredInstallPrompt);
      }
    };
    const onInstalled = () => {
      win.__deferredInstallPrompt = null;
      setInstallPrompt(null);
    };
    window.addEventListener('beforeinstallprompt', onBeforeInstall);
    window.addEventListener('pwa-install-available', onBufferedInstall);
    window.addEventListener('appinstalled', onInstalled);
    return () => {
      window.removeEventListener('beforeinstallprompt', onBeforeInstall);
      window.removeEventListener('pwa-install-available', onBufferedInstall);
      window.removeEventListener('appinstalled', onInstalled);
    };
  }, []);

  const handleInstallPwa = async () => {
    if (!installPrompt) return;
    try {
      await installPrompt.prompt();
      const choice = await installPrompt.userChoice;
      if (choice.outcome === 'accepted') {
        (window as Window & { __deferredInstallPrompt?: BeforeInstallPromptEvent | null }).__deferredInstallPrompt = null;
        setInstallPrompt(null);
      }
    } catch {
      // Ignore user/browser prompt cancellations
    }
  };

  useEffect(() => {
    const hasFiles = (e: DragEvent) =>
      Boolean(e.dataTransfer?.types && Array.from(e.dataTransfer.types).includes('Files'));

    const onDragEnter = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      dragDepthRef.current += 1;
      setFileDropOverlay(true);
    };
    const onDragOver = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      if (e.dataTransfer) e.dataTransfer.dropEffect = 'copy';
    };
    const onDragLeave = (e: DragEvent) => {
      if (!hasFiles(e)) return;
      dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
      if (dragDepthRef.current === 0) setFileDropOverlay(false);
    };
    const onDrop = async (e: DragEvent) => {
      if (!hasFiles(e)) return;
      e.preventDefault();
      dragDepthRef.current = 0;
      setFileDropOverlay(false);

      const file = e.dataTransfer?.files?.[0];
      if (!file) return;
      if (file.size > 6 * 1024 * 1024) {
        setDropError('Dropped file exceeds 6 MB client-side safety limit.');
        window.setTimeout(() => setDropError(null), 4000);
        return;
      }
      try {
        const text = await file.text();
        const parsed = parseDataText(text, file.name);
        if (DATA_IMPORT_TABS.has(labState.tab)) {
          window.dispatchEvent(new CustomEvent(DATA_DROP_EVENT, { detail: parsed }));
        } else {
          setPendingDroppedDataset(parsed);
          setLabState((prev) => ({ ...prev, tab: 'classification' }));
        }
      } catch (err) {
        setDropError(err instanceof Error ? err.message : 'Unable to parse dropped dataset.');
        window.setTimeout(() => setDropError(null), 4000);
      }
    };

    window.addEventListener('dragenter', onDragEnter);
    window.addEventListener('dragover', onDragOver);
    window.addEventListener('dragleave', onDragLeave);
    window.addEventListener('drop', onDrop);
    return () => {
      window.removeEventListener('dragenter', onDragEnter);
      window.removeEventListener('dragover', onDragOver);
      window.removeEventListener('dragleave', onDragLeave);
      window.removeEventListener('drop', onDrop);
    };
  }, [labState.tab]);

  const [telemetry, setTelemetry] = useState<TelemetrySnapshot>({
    fps: 144,
    frameTimeMs: 1.4,
    viewportWidth: 1024,
    viewportHeight: 680,
    dpr: 1,
  });

  const commandItems: CommandLabItem[] = useMemo(
    () =>
      CATEGORIES.flatMap((cat) =>
        cat.tabs.map((t) => ({
          id: t.id,
          shortLabel: t.shortLabel,
          title: t.title,
          category: cat.label,
          keywords: t.keywords,
          icon: t.icon,
        }))
      ),
    []
  );

  useEffect(() => {
    const active = ALL_TABS.find((t) => t.id === labState.tab);
    document.title = active
      ? `${active.title} — Algorithm Intuition Lab`
      : 'Algorithm Intuition Lab';
    markLabVisited(TAB_ID_TO_LAB_NUM[labState.tab]);
  }, [labState.tab]);

  useEffect(() => {
    const onPointerDown = (e: MouseEvent) => {
      if (navRef.current && !navRef.current.contains(e.target as Node)) {
        setOpenMenu(null);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen((p) => !p);
        setOpenMenu(null);
        return;
      }
      if (e.key === 'Escape') {
        setOpenMenu(null);
        if (!paletteOpen && !handbookOpen && zenMode) {
          setZenMode(false);
        }
        return;
      }
      if (!e.ctrlKey && !e.metaKey && !e.altKey && e.key.toLowerCase() === 'f') {
        const target = e.target as HTMLElement | null;
        const tag = target?.tagName;
        if (
          tag === 'INPUT' ||
          tag === 'TEXTAREA' ||
          tag === 'SELECT' ||
          target?.isContentEditable
        ) {
          return;
        }
        if (!paletteOpen && !handbookOpen) {
          e.preventDefault();
          toggleZenMode();
        }
      }
    };
    window.addEventListener('mousedown', onPointerDown);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('mousedown', onPointerDown);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [paletteOpen, handbookOpen, zenMode, toggleZenMode, setZenMode]);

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
        case 'complex':
          return {
            ...prev,
            cpxMap: DEFAULT_SHAREABLE_STATE.cpxMap,
            cpxZx: DEFAULT_SHAREABLE_STATE.cpxZx,
            cpxZy: DEFAULT_SHAREABLE_STATE.cpxZy,
          };
        case 'taylor':
          return {
            ...prev,
            tayFn: DEFAULT_SHAREABLE_STATE.tayFn,
            tayCenter: DEFAULT_SHAREABLE_STATE.tayCenter,
            tayDeg: DEFAULT_SHAREABLE_STATE.tayDeg,
            tayMethod: DEFAULT_SHAREABLE_STATE.tayMethod,
            tayPanels: DEFAULT_SHAREABLE_STATE.tayPanels,
          };
        case 'roc':
          return {
            ...prev,
            rocThresh: DEFAULT_SHAREABLE_STATE.rocThresh,
            rocSep: DEFAULT_SHAREABLE_STATE.rocSep,
            rocImbal: DEFAULT_SHAREABLE_STATE.rocImbal,
          };
        case 'manifold':
          return {
            ...prev,
            manDataset: DEFAULT_SHAREABLE_STATE.manDataset,
            manPerp: DEFAULT_SHAREABLE_STATE.manPerp,
            manNeighbors: DEFAULT_SHAREABLE_STATE.manNeighbors,
          };
        case 'cnn':
          return {
            ...prev,
            cnnKernel: DEFAULT_SHAREABLE_STATE.cnnKernel,
            cnnPreset: DEFAULT_SHAREABLE_STATE.cnnPreset,
            cnnStride: DEFAULT_SHAREABLE_STATE.cnnStride,
            cnnPadding: DEFAULT_SHAREABLE_STATE.cnnPadding,
            cnnRelu: DEFAULT_SHAREABLE_STATE.cnnRelu,
            cnnPool: DEFAULT_SHAREABLE_STATE.cnnPool,
          };
        case 'attention':
          return {
            ...prev,
            attText: DEFAULT_SHAREABLE_STATE.attText,
            attCausal: DEFAULT_SHAREABLE_STATE.attCausal,
            attHead: DEFAULT_SHAREABLE_STATE.attHead,
            attTemp: DEFAULT_SHAREABLE_STATE.attTemp,
          };
        case 'diffusion':
          return {
            ...prev,
            diffTarget: DEFAULT_SHAREABLE_STATE.diffTarget,
            diffStep: DEFAULT_SHAREABLE_STATE.diffStep,
          };
        case 'rl':
          return {
            ...prev,
            rlAlgo: DEFAULT_SHAREABLE_STATE.rlAlgo,
            rlAlpha: DEFAULT_SHAREABLE_STATE.rlAlpha,
            rlGamma: DEFAULT_SHAREABLE_STATE.rlGamma,
            rlEpsilon: DEFAULT_SHAREABLE_STATE.rlEpsilon,
            rlSlip: DEFAULT_SHAREABLE_STATE.rlSlip,
          };
        default:
          return prev;
      }
    });
  }, []);

  const activeTabMeta = ALL_TABS.find((t) => t.id === labState.tab)!;
  const activeLabNumber = Number(activeTabMeta.shortLabel.split('.')[0] ?? '1') || 1;

  return (
    <ErrorBoundary scopeName="Algorithm Intuition Lab" onReset={handleResetActiveLab}>
      <div className="flex flex-col h-screen w-screen bg-[#090D16] text-slate-100 overflow-hidden">
        {/* Top Studio Control Header */}
        {!zenMode && (
        <header className="shrink-0 bg-[#111827] border-b border-[#1F2937] px-3 py-2 z-30">
          {/* Compact Single-Row Mobile Header (< 768px) */}
          <div className="flex md:hidden items-center justify-between gap-2">
            <button
              type="button"
              onClick={() => setPaletteOpen(true)}
              className="flex items-center gap-2 min-w-0 text-left"
              title="Open Labs Drawer & Search"
            >
              <div className="w-7 h-7 rounded-lg bg-gradient-to-br from-cyan-500/30 to-emerald-500/30 border border-cyan-400/40 flex items-center justify-center shrink-0">
                <Activity className="w-4 h-4 text-cyan-300" />
              </div>
              <div className="min-w-0">
                <div className="text-xs font-bold text-white leading-tight truncate">
                  AlgoLab
                </div>
                <div className="text-[10px] text-cyan-300 truncate">
                  {activeTabMeta.shortLabel}
                </div>
              </div>
            </button>

            <div className="flex items-center gap-1.5 shrink-0">
              <button
                type="button"
                onClick={() => setPaletteOpen(true)}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-[#090D16] border border-[#263246] text-xs font-medium text-slate-200"
                title="Search & Switch Labs"
              >
                <Search className="w-3.5 h-3.5 text-cyan-400" />
                <span>Labs</span>
              </button>

              <button
                type="button"
                onClick={() => setPythonOpen(true)}
                className="inline-flex items-center gap-1 px-2 py-1.5 rounded-lg bg-[#090D16] border border-[#1F2937] text-xs font-medium text-amber-300 hover:border-amber-500/40"
                title="Export to Python"
              >
                <Code2 className="w-3.5 h-3.5" />
              </button>

              {installPrompt && !installDismissed && (
                <button
                  type="button"
                  onClick={handleInstallPwa}
                  className="inline-flex items-center gap-1 px-2 py-1.5 rounded-lg bg-emerald-500/20 border border-emerald-500/40 text-xs font-medium text-emerald-200"
                  title="Install Offline App"
                >
                  <Download className="w-3.5 h-3.5" />
                </button>
              )}

              <button
                type="button"
                onClick={() =>
                  setLabState((prev) => ({ ...prev, theory: !prev.theory }))
                }
                className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border text-xs font-medium ${
                  labState.theory
                    ? 'bg-amber-500/20 text-amber-200 border-amber-500/50'
                    : 'bg-[#090D16] text-slate-200 border-[#263246]'
                }`}
                title="Theory & Math"
              >
                <BookOpen className="w-3.5 h-3.5 text-amber-400" />
                <span>Theory</span>
              </button>

              <button
                type="button"
                onClick={handleCopyShareLink}
                className={`inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg border text-xs font-medium ${
                  copiedLink
                    ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40'
                    : 'bg-cyan-500/15 text-cyan-200 border-cyan-500/40'
                }`}
                title="Share Link"
              >
                {copiedLink ? (
                  <Check className="w-3.5 h-3.5" />
                ) : (
                  <Share2 className="w-3.5 h-3.5" />
                )}
                <span>{copiedLink ? 'Copied' : 'Share'}</span>
              </button>
            </div>
          </div>

          {/* Desktop Studio Header (>= 768px) */}
          <div className="hidden md:flex flex-col gap-2">
          {/* Row 1: Brand + Search + Playback + FPS Target + Telemetry + Share */}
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
                  20 Labs &bull; 144Hz+
                </span>
              </div>
            </div>

            {/* Playback & Controls */}
            <div className="flex flex-wrap items-center gap-1.5 sm:gap-2">
              <button
                type="button"
                onClick={() => setPaletteOpen(true)}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-[#090D16] hover:bg-[#151E2E] border border-[#263246] text-xs text-slate-300 transition-colors"
                title="Search all 20 labs (Ctrl + K)"
              >
                <Search className="w-3.5 h-3.5 text-cyan-400" />
                <span className="hidden md:inline">Search</span>
                <kbd className="hidden lg:inline px-1 py-0.2 rounded bg-[#111827] border border-[#263246] text-[10px] font-mono text-slate-400">
                  Ctrl+K
                </kbd>
              </button>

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
                <button
                  type="button"
                  onClick={toggleZenMode}
                  className="inline-flex items-center gap-1 px-2 py-1 rounded-md text-xs text-slate-300 hover:bg-[#151E2E] transition-colors"
                  title="Expand to Zen Presentation Mode (F)"
                >
                  <Maximize2 className="w-3.5 h-3.5 text-cyan-400" />
                  <span className="hidden xl:inline">Zen</span>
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
                  <option value="30" className="bg-[#111827]">
                    30 FPS (Eco)
                  </option>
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
                  <span
                    className={`w-1.5 h-1.5 rounded-full ${
                      telemetry.fps === 0 ? 'bg-slate-500' : 'bg-emerald-400 animate-pulse'
                    }`}
                  />
                  {telemetry.fps === 0 ? 'IDLE' : `${telemetry.fps} FPS`}
                </span>
                <span className="text-slate-600">|</span>
                <span className="text-cyan-300">{telemetry.frameTimeMs.toFixed(2)} ms</span>
                <span className="text-slate-600">|</span>
                <span className="text-slate-400">
                  {telemetry.viewportWidth}&times;{telemetry.viewportHeight}
                </span>
              </div>

              {/* Study Handbook Button */}
              <button
                type="button"
                onClick={() => setHandbookOpen(true)}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#090D16] hover:bg-[#151E2E] text-slate-200 border border-[#263246] text-xs font-medium transition-colors"
                title="Open 20-Chapter Study Handbook"
              >
                <BookMarked className="w-3.5 h-3.5 text-cyan-400" />
                <span className="hidden sm:inline">Handbook</span>
              </button>

              {/* Theory & Math Toggle Button */}
              <button
                type="button"
                onClick={() =>
                  setLabState((prev) => ({ ...prev, theory: !prev.theory }))
                }
                className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium border transition-colors ${
                  labState.theory
                    ? 'bg-amber-500/20 text-amber-200 border-amber-500/50'
                    : 'bg-[#090D16] hover:bg-[#151E2E] text-slate-200 border-[#263246]'
                }`}
                title="Toggle Theory & KaTeX Math Drawer"
              >
                <BookOpen className="w-3.5 h-3.5 text-amber-400" />
                <span className="hidden sm:inline">Theory &amp; Math</span>
              </button>

              {/* Theme Toggle Button */}
              <button
                type="button"
                onClick={toggleTheme}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#090D16] hover:bg-[#151E2E] text-slate-200 border border-[#263246] text-xs font-medium transition-colors"
                title={
                  isLight
                    ? 'Switch to Dark Studio Theme'
                    : 'Switch to Light Paper Theme (Projector & Print)'
                }
                aria-label="Toggle Dark Studio / Light Paper theme"
              >
                {isLight ? (
                  <Moon className="w-3.5 h-3.5 text-cyan-400" />
                ) : (
                  <Sun className="w-3.5 h-3.5 text-amber-400" />
                )}
                <span className="hidden xl:inline">{isLight ? 'Dark' : 'Paper'}</span>
              </button>

              {/* Canvas Export Dropdown (PNG Snapshot + 5s/10s WebM Clip) */}
              <CanvasExportMenu labTitle={activeTabMeta.title} />

              {/* Export to Python Code Sync */}
              <button
                type="button"
                onClick={() => setPythonOpen(true)}
                className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-amber-500/15 hover:bg-amber-500/25 border border-amber-500/40 text-xs font-medium text-amber-200 transition-colors"
                title="View & download live-synced Python code for the current lab"
              >
                <Code2 className="w-3.5 h-3.5 text-amber-300" />
                <span className="hidden lg:inline">Python</span>
              </button>

              {/* Install Offline App Button or Cross-Browser Offline Ready Pill */}
              {installPrompt && !installDismissed ? (
                <div className="inline-flex items-center rounded-lg bg-emerald-500/15 border border-emerald-500/40 text-xs text-emerald-200 overflow-hidden">
                  <button
                    type="button"
                    onClick={handleInstallPwa}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1.5 hover:bg-emerald-500/20 font-medium transition-colors"
                    title="Install Algorithm Intuition Lab as an offline desktop/mobile app"
                  >
                    <Download className="w-3.5 h-3.5 text-emerald-300" />
                    <span className="hidden lg:inline">Install Offline App</span>
                    <span className="lg:hidden">Install</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setInstallDismissed(true)}
                    className="px-1.5 py-1.5 hover:bg-emerald-500/25 text-emerald-300/80 hover:text-emerald-100 border-l border-emerald-500/30"
                    title="Dismiss install prompt"
                    aria-label="Dismiss install prompt"
                  >
                    <X className="w-3 h-3" />
                  </button>
                </div>
              ) : (
                !installDismissed &&
                pwaSwSupported && (
                  <div
                    className="inline-flex items-center rounded-lg bg-emerald-500/10 border border-emerald-500/30 text-xs text-emerald-300 overflow-hidden"
                    title="Offline cache active — install via Browser Menu → Install / Add to Desktop"
                  >
                    <span className="inline-flex items-center gap-1.5 px-2 py-1.5 font-medium">
                      <Wifi className="w-3.5 h-3.5 text-emerald-400" />
                      <span className="hidden xl:inline">Offline Ready</span>
                    </span>
                    <button
                      type="button"
                      onClick={() => setInstallDismissed(true)}
                      className="px-1.5 py-1.5 hover:bg-emerald-500/20 text-emerald-300/70 hover:text-emerald-100 border-l border-emerald-500/25"
                      title="Dismiss offline badge"
                      aria-label="Dismiss offline badge"
                    >
                      <X className="w-3 h-3" />
                    </button>
                  </div>
                )
              )}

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

          {/* Row 2: 5 Category Dropdown Menus + Active Lab Badge */}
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
                      className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium border transition-all ${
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
                      <div className="absolute left-0 mt-1.5 w-64 rounded-xl bg-[#111827] border border-[#263246] shadow-2xl p-1.5 z-50 space-y-0.5 max-h-[65vh] overflow-y-auto">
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
          </div>
        </header>
        )}

        {/* Active Lab Viewport + Dockable Theory Drawer */}
        <div className="flex-1 min-h-0 flex overflow-hidden">
          <main className="relative flex-1 min-w-0 min-h-0 overflow-hidden">
          {!zenMode && (
            <button
              type="button"
              onClick={toggleZenMode}
              className="hidden lg:inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#111827]/90 hover:bg-[#1E293B] border border-[#263246] text-xs text-slate-200 backdrop-blur-sm shadow-lg absolute top-3 right-[120px] z-20 transition-colors"
              title="Expand Canvas to Zen Mode (F)"
            >
              <Maximize2 className="w-3.5 h-3.5 text-cyan-400" />
              <span>Zen</span>
            </button>
          )}
          <ErrorBoundary
            key={labState.tab}
            scopeName={activeTabMeta.title}
            onReset={handleResetActiveLab}
          >
            <Suspense fallback={<LabLoadingFallback />}>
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

              {labState.tab === 'complex' && (
                <ComplexConformalLab
                  fpsTarget={labState.fps}
                  isPlaying={isPlaying}
                  speed={labState.speed}
                  stepSignal={stepSignal}
                  resetSignal={resetSignal}
                  mapId={labState.cpxMap}
                  onMapChange={(cpxMap) => setLabState((prev) => ({ ...prev, cpxMap }))}
                  zx={labState.cpxZx}
                  zy={labState.cpxZy}
                  onZChange={(cpxZx, cpxZy) => setLabState((prev) => ({ ...prev, cpxZx, cpxZy }))}
                  onTelemetry={setTelemetry}
                />
              )}

              {labState.tab === 'taylor' && (
                <TaylorRiemannLab
                  fpsTarget={labState.fps}
                  isPlaying={isPlaying}
                  speed={labState.speed}
                  stepSignal={stepSignal}
                  resetSignal={resetSignal}
                  fnId={labState.tayFn}
                  onFnChange={(tayFn) => setLabState((prev) => ({ ...prev, tayFn }))}
                  center={labState.tayCenter}
                  onCenterChange={(tayCenter) => setLabState((prev) => ({ ...prev, tayCenter }))}
                  degree={labState.tayDeg}
                  onDegreeChange={(tayDeg) => setLabState((prev) => ({ ...prev, tayDeg }))}
                  integMethod={labState.tayMethod}
                  onIntegMethodChange={(tayMethod) =>
                    setLabState((prev) => ({ ...prev, tayMethod }))
                  }
                  panels={labState.tayPanels}
                  onPanelsChange={(tayPanels) => setLabState((prev) => ({ ...prev, tayPanels }))}
                  onTelemetry={setTelemetry}
                />
              )}

              {labState.tab === 'roc' && (
                <RocMetricsLab
                  fpsTarget={labState.fps}
                  isPlaying={isPlaying}
                  speed={labState.speed}
                  stepSignal={stepSignal}
                  resetSignal={resetSignal}
                  threshold={labState.rocThresh}
                  onThresholdChange={(rocThresh) => setLabState((prev) => ({ ...prev, rocThresh }))}
                  separation={labState.rocSep}
                  onSeparationChange={(rocSep) => setLabState((prev) => ({ ...prev, rocSep }))}
                  posRatio={labState.rocImbal}
                  onPosRatioChange={(rocImbal) => setLabState((prev) => ({ ...prev, rocImbal }))}
                  onTelemetry={setTelemetry}
                />
              )}

              {labState.tab === 'manifold' && (
                <ManifoldLab
                  fpsTarget={labState.fps}
                  isPlaying={isPlaying}
                  speed={labState.speed}
                  stepSignal={stepSignal}
                  resetSignal={resetSignal}
                  dataset={labState.manDataset}
                  onDatasetChange={(manDataset) => setLabState((prev) => ({ ...prev, manDataset }))}
                  perplexity={labState.manPerp}
                  onPerplexityChange={(manPerp) => setLabState((prev) => ({ ...prev, manPerp }))}
                  nNeighbors={labState.manNeighbors}
                  onNNeighborsChange={(manNeighbors) =>
                    setLabState((prev) => ({ ...prev, manNeighbors }))
                  }
                  onTelemetry={setTelemetry}
                />
              )}

              {labState.tab === 'cnn' && (
                <CnnFilterLab
                  fpsTarget={labState.fps}
                  isPlaying={isPlaying}
                  speed={labState.speed}
                  stepSignal={stepSignal}
                  resetSignal={resetSignal}
                  kernelId={labState.cnnKernel}
                  onKernelIdChange={(cnnKernel) => setLabState((prev) => ({ ...prev, cnnKernel }))}
                  presetId={labState.cnnPreset}
                  onPresetIdChange={(cnnPreset) => setLabState((prev) => ({ ...prev, cnnPreset }))}
                  stride={labState.cnnStride}
                  onStrideChange={(cnnStride) => setLabState((prev) => ({ ...prev, cnnStride }))}
                  padding={labState.cnnPadding}
                  onPaddingChange={(cnnPadding) => setLabState((prev) => ({ ...prev, cnnPadding }))}
                  useRelu={labState.cnnRelu}
                  onUseReluChange={(cnnRelu) => setLabState((prev) => ({ ...prev, cnnRelu }))}
                  poolMode={labState.cnnPool}
                  onPoolModeChange={(cnnPool) => setLabState((prev) => ({ ...prev, cnnPool }))}
                  onTelemetry={setTelemetry}
                />
              )}

              {labState.tab === 'attention' && (
                <AttentionLab
                  fpsTarget={labState.fps}
                  isPlaying={isPlaying}
                  speed={labState.speed}
                  stepSignal={stepSignal}
                  resetSignal={resetSignal}
                  text={labState.attText}
                  onTextChange={(attText) => setLabState((prev) => ({ ...prev, attText }))}
                  causalMask={labState.attCausal}
                  onCausalMaskChange={(attCausal) => setLabState((prev) => ({ ...prev, attCausal }))}
                  head={labState.attHead}
                  onHeadChange={(attHead) => setLabState((prev) => ({ ...prev, attHead }))}
                  temperature={labState.attTemp}
                  onTemperatureChange={(attTemp) => setLabState((prev) => ({ ...prev, attTemp }))}
                  onTelemetry={setTelemetry}
                />
              )}

              {labState.tab === 'diffusion' && (
                <DiffusionLab
                  fpsTarget={labState.fps}
                  isPlaying={isPlaying}
                  speed={labState.speed}
                  stepSignal={stepSignal}
                  resetSignal={resetSignal}
                  target={labState.diffTarget}
                  onTargetChange={(diffTarget) => setLabState((prev) => ({ ...prev, diffTarget }))}
                  stepT={labState.diffStep}
                  onStepTChange={(diffStep) => setLabState((prev) => ({ ...prev, diffStep }))}
                  onTelemetry={setTelemetry}
                />
              )}

              {labState.tab === 'rl' && (
                <RlGridworldLab
                  fpsTarget={labState.fps}
                  isPlaying={isPlaying}
                  speed={labState.speed}
                  stepSignal={stepSignal}
                  resetSignal={resetSignal}
                  algo={labState.rlAlgo}
                  onAlgoChange={(rlAlgo) => setLabState((prev) => ({ ...prev, rlAlgo }))}
                  alpha={labState.rlAlpha}
                  onAlphaChange={(rlAlpha) => setLabState((prev) => ({ ...prev, rlAlpha }))}
                  gamma={labState.rlGamma}
                  onGammaChange={(rlGamma) => setLabState((prev) => ({ ...prev, rlGamma }))}
                  epsilon={labState.rlEpsilon}
                  onEpsilonChange={(rlEpsilon) => setLabState((prev) => ({ ...prev, rlEpsilon }))}
                  slip={labState.rlSlip}
                  onSlipChange={(rlSlip) => setLabState((prev) => ({ ...prev, rlSlip }))}
                  onTelemetry={setTelemetry}
                />
              )}
            </Suspense>
          </ErrorBoundary>
          <PinnedChallengePill
            activeTab={labState.tab}
            visible={pinnedTracker && !labState.theory && !zenMode}
            onOpenVerify={() => {
              setDrawerMode('verify');
              setLabState((prev) => ({ ...prev, theory: true }));
            }}
            onUnpin={() => setPinnedTracker(false)}
          />

          {/* Mobile Collapsible Bottom Sheet Backdrop & Pill (< 768px) */}
          {!zenMode && mobileControlsOpen && (
            <div
              className="md:hidden fixed inset-0 z-[44] bg-black/50 backdrop-blur-[1px]"
              onClick={() => setMobileControlsOpen(false)}
            />
          )}
          {!zenMode && !labState.theory && (
            <div className="md:hidden fixed bottom-3 left-3 z-[47] flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => setMobileControlsOpen((o) => !o)}
                className={`inline-flex items-center gap-1.5 px-3 py-2 rounded-full border text-xs font-semibold shadow-xl backdrop-blur-md transition-colors ${
                  mobileControlsOpen
                    ? 'bg-cyan-500 text-slate-950 border-cyan-300'
                    : 'bg-[#111827]/95 text-slate-100 border-[#263246]'
                }`}
              >
                {mobileControlsOpen ? (
                  <>
                    <X className="w-3.5 h-3.5" />
                    <span>Close Controls</span>
                  </>
                ) : (
                  <>
                    <Sliders className="w-3.5 h-3.5 text-cyan-400" />
                    <span>Controls</span>
                  </>
                )}
              </button>

              <button
                type="button"
                onClick={() => setIsPlaying((p) => !p)}
                className="inline-flex items-center justify-center p-2 rounded-full bg-[#111827]/95 border border-[#263246] text-slate-100 shadow-xl backdrop-blur-md"
                title={isPlaying ? 'Pause simulation' : 'Play simulation'}
                aria-label={isPlaying ? 'Pause' : 'Play'}
              >
                {isPlaying ? (
                  <Pause className="w-3.5 h-3.5 text-cyan-400" />
                ) : (
                  <Play className="w-3.5 h-3.5 text-emerald-400" />
                )}
              </button>
            </div>
          )}
          </main>

          <TheoryDrawer
            open={labState.theory && !zenMode}
            activeTab={labState.tab}
            drawerMode={drawerMode}
            onDrawerModeChange={setDrawerMode}
            pinnedTracker={pinnedTracker}
            onTogglePinTracker={() => setPinnedTracker((p) => !p)}
            onClose={() => setLabState((prev) => ({ ...prev, theory: false }))}
            onTryInCanvas={() => setIsPlaying(true)}
          />
        </div>

        {/* Zen / Presentation Mode Floating Control Bar */}
        {zenMode && (
          <div className="fixed bottom-4 left-1/2 -translate-x-1/2 z-50 flex flex-wrap items-center justify-center gap-1.5 px-3 py-1.5 rounded-2xl bg-[#111827]/90 border border-[#263246] backdrop-blur-md shadow-2xl">
            <button
              type="button"
              onClick={() => setIsPlaying((p) => !p)}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-xs font-medium transition-colors ${
                isPlaying
                  ? 'bg-cyan-500/20 text-cyan-300'
                  : 'bg-emerald-500/20 text-emerald-300'
              }`}
              title={isPlaying ? 'Pause simulation' : 'Play simulation'}
            >
              {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
              <span>{isPlaying ? 'Pause' : 'Play'}</span>
            </button>

            <button
              type="button"
              onClick={() => setStepSignal((s) => s + 1)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-xs font-medium text-slate-200 hover:bg-[#192338] transition-colors"
              title="Single Step"
            >
              <SkipForward className="w-3.5 h-3.5" />
              <span>Step</span>
            </button>

            <button
              type="button"
              onClick={() => window.dispatchEvent(new CustomEvent('ail:reset-view'))}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-xs font-medium text-slate-200 hover:bg-[#192338] transition-colors"
              title="Reset Canvas Viewport"
            >
              <RotateCcw className="w-3.5 h-3.5 text-cyan-400" />
              <span>Reset View</span>
            </button>

            <button
              type="button"
              onClick={() => {
                if (exportActiveCanvasPng(activeTabMeta.title)) {
                  setZenPngSaved(true);
                  window.setTimeout(() => setZenPngSaved(false), 1600);
                }
              }}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-xs font-medium transition-colors ${
                zenPngSaved
                  ? 'bg-emerald-500/20 text-emerald-300'
                  : 'text-slate-200 hover:bg-[#192338]'
              }`}
              title="Export High-Res PNG Snapshot"
            >
              {zenPngSaved ? (
                <Check className="w-3.5 h-3.5 text-emerald-400" />
              ) : (
                <Camera className="w-3.5 h-3.5 text-cyan-400" />
              )}
              <span>{zenPngSaved ? 'Saved' : 'Export PNG'}</span>
            </button>

            <div className="w-px h-5 bg-[#263246] mx-0.5" />

            <button
              type="button"
              onClick={() => setZenMode(false)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl bg-rose-500/15 hover:bg-rose-500/25 text-rose-200 border border-rose-500/35 text-xs font-medium transition-colors"
              title="Exit Zen Mode (F or Esc)"
            >
              <Minimize2 className="w-3.5 h-3.5" />
              <span>Exit Zen</span>
              <kbd className="hidden sm:inline px-1 py-0.2 rounded bg-[#090D16] border border-[#263246] text-[10px] font-mono text-slate-400">
                F / Esc
              </kbd>
            </button>
          </div>
        )}

        <CommandPalette
          open={paletteOpen}
          onClose={() => setPaletteOpen(false)}
          items={commandItems}
          activeTab={labState.tab}
          onSelect={(tab, openTheory) =>
            setLabState((prev) => ({
              ...prev,
              tab,
              theory: openTheory ? true : prev.theory,
            }))
          }
        />

        <StudyHandbookModal
          open={handbookOpen}
          onClose={() => setHandbookOpen(false)}
          activeTab={labState.tab}
          onOpenLabWithTheory={(tab, mode = 'lesson') => {
            setDrawerMode(mode);
            setLabState((prev) => ({ ...prev, tab, theory: true }));
          }}
        />

        <PythonCodeModal
          open={pythonOpen}
          onClose={() => setPythonOpen(false)}
          labId={activeLabNumber}
          labTitle={activeTabMeta.title}
        />

        <Analytics />

        {/* Global Drag-Over Dropzone Highlight */}
        {fileDropOverlay && (
          <div className="fixed inset-0 z-50 pointer-events-none flex items-center justify-center bg-[#090D16]/80 backdrop-blur-sm p-6">
            <div className="max-w-md w-full rounded-2xl border-2 border-dashed border-cyan-400 bg-[#0F1623]/95 p-8 text-center shadow-2xl space-y-3">
              <div className="w-12 h-12 rounded-2xl bg-cyan-500/20 border border-cyan-400/50 flex items-center justify-center text-cyan-300 mx-auto">
                <Upload className="w-6 h-6" />
              </div>
              <div className="text-base font-semibold text-slate-100">
                Drop CSV, TSV, or JSON Dataset
              </div>
              <p className="text-xs text-slate-400">
                {DATA_IMPORT_TABS.has(labState.tab)
                  ? `Will open Column Mapper in ${activeTabMeta.title}`
                  : 'Will auto-open in ML Classification & Kernels for column mapping'}
              </p>
            </div>
          </div>
        )}

        {dropError && (
          <div className="fixed top-4 right-4 z-50 px-3.5 py-2 rounded-xl bg-rose-500/20 border border-rose-500/50 text-xs text-rose-200 shadow-xl backdrop-blur-md">
            {dropError}
          </div>
        )}
      </div>
    </ErrorBoundary>
  );
};

export default App;
