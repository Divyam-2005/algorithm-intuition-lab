import { clamp } from '../utils/safeMath';
import type { ThemeMode } from '../utils/canvasTheme';
import type { FpsTarget } from '../engine/simulationLoop';

export type TabId =
  | 'graph'
  | 'optimizer'
  | 'linalg'
  | 'classification'
  | 'clustering'
  | 'pca'
  | 'biasvar'
  | 'trees'
  | 'svm'
  | 'probability'
  | 'backprop'
  | 'search'
  | 'complex'
  | 'taylor'
  | 'roc'
  | 'manifold'
  | 'cnn'
  | 'attention'
  | 'diffusion'
  | 'rl';

export type GraphMode =
  | 'explicit'
  | 'implicit'
  | 'parametric'
  | 'vectorfield'
  | 'surface3d'
  | 'fourier';

export type SurfaceId =
  | 'rosenbrock'
  | 'saddle'
  | 'himmelblau'
  | 'ravine'
  | 'rastrigin'
  | 'custom';

export type ClsDatasetId = 'moons' | 'circles' | 'xor' | 'spiral' | 'linear';
export type ClsModelId = 'knn' | 'kernel' | 'mlp';
export type ClsMetricId = 'euclidean' | 'manhattan';
export type ClsKernelId = 'linear' | 'poly' | 'rbf';
export type ClsActId = 'tanh' | 'relu' | 'sigmoid';

export type CluAlgoId = 'kmeans' | 'gmm';
export type CluPresetId = 'blobs' | 'anisotropic' | 'rings' | 'overlap';

export type PcaPresetId = 'correlated' | 'negative' | 'isotropic' | 'outlier';

export type BvTargetId = 'sinusoid' | 'step' | 'runge' | 'custom';
export type BvRegId = 'ridge' | 'lasso';

// Tab 8: Trees & Ensembles
export type TreeModeId = 'single' | 'forest' | 'boosting';
export type TreeDatasetId = 'xor' | 'moons' | 'checker' | 'blobs';

// Tab 9: SVM Margin Lab
export type SvmKernelId = 'linear' | 'rbf';
export type SvmDatasetId = 'separable' | 'overlap' | 'moons';

// Tab 10: Probability, Bayes & CLT
export type ProbModeId = 'pdf' | 'bayes' | 'clt';
export type DistId = 'normal' | 'binomial' | 'poisson' | 'exponential' | 'beta' | 'chisq';
export type CltPopId = 'uniform' | 'skewed' | 'bimodal';

// Tab 11: Backprop & Gradient Flow
export type BpActId = 'relu' | 'leaky_relu' | 'tanh' | 'sigmoid';

// Tab 12: AI Search & Game Trees
export type SearchModeId = 'grid' | 'gametree';
export type GridAlgoId = 'bfs' | 'dfs' | 'ucs' | 'greedy' | 'astar';
export type GridHeuristicId = 'manhattan' | 'euclidean';
export type GameAlgoId = 'minimax' | 'alphabeta';

// Tab 13: Complex & Conformal Maps
export type ComplexMapId = 'z2' | 'z3' | 'sqrt' | 'exp' | 'inv' | 'joukowsky';

// Tab 14: Taylor & Riemann Series
export type TaylorFnId = 'exp' | 'sin' | 'cos' | 'ln1p' | 'inv1m';
export type IntegMethodId = 'left' | 'midpoint' | 'trapezoid' | 'simpson';

// Tab 16: t-SNE vs. UMAP Manifolds
export type ManifoldDatasetId = 'swiss' | 'rings' | 'moons' | 'star';

// Tab 17: CNN Filter Studio
export type CnnKernelId = 'sobel_x' | 'sobel_y' | 'laplacian' | 'sharpen' | 'blur' | 'custom';
export type CnnPoolId = 'none' | 'max' | 'avg';
export type CnnPresetId = 'digit7' | 'cross' | 'diag' | 'circle' | 'checker';

// Tab 19: Diffusion Generative Lab
export type DiffTargetId = 'spiral' | 'moons' | 'ring' | 'grid';

// Tab 20: RL & Q-Learning Gridworld
export type RlAlgoId = 'qlearning' | 'value_iter';

export interface ShareableLabState {
  tab: TabId;
  fps: FpsTarget;
  speed: number;
  theory: boolean;
  theme: ThemeMode;
  // Tab 1
  gMode: GraphMode;
  gEq: string;
  gEq2: string;
  gPreset: string;
  gParams: Record<string, number>;
  // Tab 2
  optSurface: SurfaceId;
  optCustomExpr: string;
  optLr: number;
  optBeta: number;
  optNoise: number;
  optX0: number;
  optY0: number;
  // Tab 3
  mat: [number, number, number, number];
  // Tab 4
  clsDataset: ClsDatasetId;
  clsNoise: number;
  clsModel: ClsModelId;
  clsK: number;
  clsMetric: ClsMetricId;
  clsKernel: ClsKernelId;
  clsGamma: number;
  clsHidden: number;
  clsAct: ClsActId;
  clsLr: number;
  clsL2: number;
  // Tab 5
  cluAlgo: CluAlgoId;
  cluK: number;
  cluPreset: CluPresetId;
  // Tab 6
  pcaPreset: PcaPresetId;
  pcaShowProj: boolean;
  // Tab 7
  bvTarget: BvTargetId;
  bvCustomExpr: string;
  bvDegree: number;
  bvRegType: BvRegId;
  bvLambda: number;
  bvNoise: number;
  bvBootstrap: boolean;
  // Tab 8
  treeMode: TreeModeId;
  treeDepth: number;
  treeCount: number;
  treeDataset: TreeDatasetId;
  // Tab 9
  svmKernel: SvmKernelId;
  svmC: number;
  svmGamma: number;
  svmDataset: SvmDatasetId;
  // Tab 10
  probMode: ProbModeId;
  probDist: DistId;
  probParamA: number;
  probParamB: number;
  probBoundA: number;
  probBoundB: number;
  cltPop: CltPopId;
  cltSampleSize: number;
  // Tab 11
  bpLayers: number;
  bpAct: BpActId;
  bpInitScale: number;
  // Tab 12
  searchMode: SearchModeId;
  gridAlgo: GridAlgoId;
  gridHeuristic: GridHeuristicId;
  gameAlgo: GameAlgoId;
  // Tab 13
  cpxMap: ComplexMapId;
  cpxZx: number;
  cpxZy: number;
  // Tab 14
  tayFn: TaylorFnId;
  tayCenter: number;
  tayDeg: number;
  tayMethod: IntegMethodId;
  tayPanels: number;
  // Tab 15
  rocThresh: number;
  rocSep: number;
  rocImbal: number;
  // Tab 16
  manDataset: ManifoldDatasetId;
  manPerp: number;
  manNeighbors: number;
  // Tab 17
  cnnKernel: CnnKernelId;
  cnnPreset: CnnPresetId;
  cnnStride: number;
  cnnPadding: number;
  cnnRelu: boolean;
  cnnPool: CnnPoolId;
  // Tab 18
  attText: string;
  attCausal: boolean;
  attHead: number;
  attTemp: number;
  // Tab 19
  diffTarget: DiffTargetId;
  diffStep: number;
  // Tab 20
  rlAlgo: RlAlgoId;
  rlAlpha: number;
  rlGamma: number;
  rlEpsilon: number;
  rlSlip: number;
}

const VALID_TABS: readonly TabId[] = [
  'graph',
  'optimizer',
  'linalg',
  'classification',
  'clustering',
  'pca',
  'biasvar',
  'trees',
  'svm',
  'probability',
  'backprop',
  'search',
  'complex',
  'taylor',
  'roc',
  'manifold',
  'cnn',
  'attention',
  'diffusion',
  'rl',
];

const VALID_FPS: readonly FpsTarget[] = ['30', 'auto', '60', '120', '144', 'uncapped'];
const VALID_THEMES: readonly ThemeMode[] = ['dark', 'light'];
const VALID_GRAPH_MODES: readonly GraphMode[] = [
  'explicit',
  'implicit',
  'parametric',
  'vectorfield',
  'surface3d',
  'fourier',
];
const VALID_SURFACES: readonly SurfaceId[] = [
  'rosenbrock',
  'saddle',
  'himmelblau',
  'ravine',
  'rastrigin',
  'custom',
];
const VALID_CLS_DATASETS: readonly ClsDatasetId[] = ['moons', 'circles', 'xor', 'spiral', 'linear'];
const VALID_CLS_MODELS: readonly ClsModelId[] = ['knn', 'kernel', 'mlp'];
const VALID_CLS_METRICS: readonly ClsMetricId[] = ['euclidean', 'manhattan'];
const VALID_CLS_KERNELS: readonly ClsKernelId[] = ['linear', 'poly', 'rbf'];
const VALID_CLS_ACTS: readonly ClsActId[] = ['tanh', 'relu', 'sigmoid'];
const VALID_CLU_ALGOS: readonly CluAlgoId[] = ['kmeans', 'gmm'];
const VALID_CLU_PRESETS: readonly CluPresetId[] = ['blobs', 'anisotropic', 'rings', 'overlap'];
const VALID_PCA_PRESETS: readonly PcaPresetId[] = ['correlated', 'negative', 'isotropic', 'outlier'];
const VALID_BV_TARGETS: readonly BvTargetId[] = ['sinusoid', 'step', 'runge', 'custom'];
const VALID_BV_REGS: readonly BvRegId[] = ['ridge', 'lasso'];

const VALID_TREE_MODES: readonly TreeModeId[] = ['single', 'forest', 'boosting'];
const VALID_TREE_DATASETS: readonly TreeDatasetId[] = ['xor', 'moons', 'checker', 'blobs'];
const VALID_SVM_KERNELS: readonly SvmKernelId[] = ['linear', 'rbf'];
const VALID_SVM_DATASETS: readonly SvmDatasetId[] = ['separable', 'overlap', 'moons'];
const VALID_PROB_MODES: readonly ProbModeId[] = ['pdf', 'bayes', 'clt'];
const VALID_DISTS: readonly DistId[] = ['normal', 'binomial', 'poisson', 'exponential', 'beta', 'chisq'];
const VALID_CLT_POPS: readonly CltPopId[] = ['uniform', 'skewed', 'bimodal'];
const VALID_BP_ACTS: readonly BpActId[] = ['relu', 'leaky_relu', 'tanh', 'sigmoid'];
const VALID_SEARCH_MODES: readonly SearchModeId[] = ['grid', 'gametree'];
const VALID_GRID_ALGOS: readonly GridAlgoId[] = ['bfs', 'dfs', 'ucs', 'greedy', 'astar'];
const VALID_GRID_HEURISTICS: readonly GridHeuristicId[] = ['manhattan', 'euclidean'];
const VALID_GAME_ALGOS: readonly GameAlgoId[] = ['minimax', 'alphabeta'];
const VALID_CPX_MAPS: readonly ComplexMapId[] = ['z2', 'z3', 'sqrt', 'exp', 'inv', 'joukowsky'];
const VALID_TAY_FNS: readonly TaylorFnId[] = ['exp', 'sin', 'cos', 'ln1p', 'inv1m'];
const VALID_INTEG_METHODS: readonly IntegMethodId[] = ['left', 'midpoint', 'trapezoid', 'simpson'];
const VALID_MAN_DATASETS: readonly ManifoldDatasetId[] = ['swiss', 'rings', 'moons', 'star'];
const VALID_CNN_KERNELS: readonly CnnKernelId[] = ['sobel_x', 'sobel_y', 'laplacian', 'sharpen', 'blur', 'custom'];
const VALID_CNN_POOLS: readonly CnnPoolId[] = ['none', 'max', 'avg'];
const VALID_CNN_PRESETS: readonly CnnPresetId[] = ['digit7', 'cross', 'diag', 'circle', 'checker'];
const VALID_DIFF_TARGETS: readonly DiffTargetId[] = ['spiral', 'moons', 'ring', 'grid'];
const VALID_RL_ALGOS: readonly RlAlgoId[] = ['qlearning', 'value_iter'];

export const DEFAULT_SHAREABLE_STATE: ShareableLabState = {
  tab: 'graph',
  fps: 'auto',
  speed: 1.0,
  theory: false,
  theme: 'dark',
  gMode: 'explicit',
  gEq: 'y = a * exp(-b * abs(x)) * cos(w * x + phi)',
  gEq2: 'y = a * exp(-b * abs(x))',
  gPreset: 'damped-wave',
  gParams: { a: 2.4, b: 0.25, w: 3.0, phi: 0 },
  optSurface: 'rosenbrock',
  optCustomExpr: '0.5 * (x^2 - y)^2 + 0.1 * (1 - x)^2',
  optLr: 0.015,
  optBeta: 0.9,
  optNoise: 0,
  optX0: -1.6,
  optY0: 1.8,
  mat: [1.5, 0.5, -0.3, 1.2],
  clsDataset: 'moons',
  clsNoise: 0.16,
  clsModel: 'mlp',
  clsK: 5,
  clsMetric: 'euclidean',
  clsKernel: 'rbf',
  clsGamma: 1.4,
  clsHidden: 8,
  clsAct: 'tanh',
  clsLr: 0.08,
  clsL2: 0.002,
  cluAlgo: 'gmm',
  cluK: 3,
  cluPreset: 'anisotropic',
  pcaPreset: 'correlated',
  pcaShowProj: true,
  bvTarget: 'sinusoid',
  bvCustomExpr: 'sin(2.5 * x) + 0.3 * x^2',
  bvDegree: 7,
  bvRegType: 'ridge',
  bvLambda: 0.02,
  bvNoise: 0.22,
  bvBootstrap: true,
  treeMode: 'single',
  treeDepth: 3,
  treeCount: 9,
  treeDataset: 'xor',
  svmKernel: 'linear',
  svmC: 2.0,
  svmGamma: 1.2,
  svmDataset: 'separable',
  probMode: 'pdf',
  probDist: 'normal',
  probParamA: 0.0,
  probParamB: 1.0,
  probBoundA: -1.0,
  probBoundB: 1.5,
  cltPop: 'skewed',
  cltSampleSize: 20,
  bpLayers: 4,
  bpAct: 'sigmoid',
  bpInitScale: 1.0,
  searchMode: 'grid',
  gridAlgo: 'astar',
  gridHeuristic: 'manhattan',
  gameAlgo: 'alphabeta',
  cpxMap: 'z2',
  cpxZx: 1.1,
  cpxZy: 0.7,
  tayFn: 'sin',
  tayCenter: 0.0,
  tayDeg: 5,
  tayMethod: 'midpoint',
  tayPanels: 12,
  rocThresh: 0.0,
  rocSep: 1.8,
  rocImbal: 0.5,
  manDataset: 'swiss',
  manPerp: 15,
  manNeighbors: 10,
  cnnKernel: 'sobel_x',
  cnnPreset: 'digit7',
  cnnStride: 1,
  cnnPadding: 1,
  cnnRelu: true,
  cnnPool: 'max',
  attText: "The animal didn't cross the street because it was too tired",
  attCausal: false,
  attHead: 1,
  attTemp: 1.0,
  diffTarget: 'spiral',
  diffStep: 18,
  rlAlgo: 'qlearning',
  rlAlpha: 0.2,
  rlGamma: 0.92,
  rlEpsilon: 0.25,
  rlSlip: 0.1,
};

function sanitizeStr(val: string | null, fallback: string, maxLen = 180): string {
  if (!val) return fallback;
  const trimmed = val.trim();
  if (!trimmed || trimmed.length > maxLen) return fallback;
  return trimmed;
}

function parseBoundedNum(
  val: string | null,
  fallback: number,
  min: number,
  max: number
): number {
  if (val === null || val === '') return fallback;
  const parsed = Number(val);
  if (!Number.isFinite(parsed)) return fallback;
  return clamp(parsed, min, max);
}

function pickEnum<T extends string>(val: string | null, valid: readonly T[]): T | undefined {
  if (val && (valid as readonly string[]).includes(val)) {
    return val as T;
  }
  return undefined;
}

export function decodeUrlState(search: string): Partial<ShareableLabState> {
  try {
    const params = new URLSearchParams(search);
    if ([...params.keys()].length === 0) return {};

    const out: Partial<ShareableLabState> = {};

    const tab = pickEnum(params.get('tab'), VALID_TABS);
    if (tab) out.tab = tab;

    const fps = pickEnum(params.get('fps'), VALID_FPS);
    if (fps) out.fps = fps;

    const theme = pickEnum(params.get('theme'), VALID_THEMES);
    if (theme) out.theme = theme;

    if (params.has('spd')) {
      out.speed = parseBoundedNum(params.get('spd'), DEFAULT_SHAREABLE_STATE.speed, 0.25, 4.0);
    }

    // Tab 1
    const gMode = pickEnum(params.get('gm'), VALID_GRAPH_MODES);
    if (gMode) out.gMode = gMode;
    if (params.has('geq')) out.gEq = sanitizeStr(params.get('geq'), DEFAULT_SHAREABLE_STATE.gEq);
    if (params.has('geq2')) out.gEq2 = sanitizeStr(params.get('geq2'), '');
    if (params.has('gpst')) out.gPreset = sanitizeStr(params.get('gpst'), 'custom', 64);
    if (params.has('gpar')) {
      try {
        const raw = JSON.parse(params.get('gpar') ?? '{}');
        if (raw && typeof raw === 'object' && !Array.isArray(raw)) {
          const clean: Record<string, number> = {};
          let count = 0;
          for (const [k, v] of Object.entries(raw)) {
            if (count >= 12) break;
            if (/^[a-zA-Z_]\w{0,15}$/.test(k) && typeof v === 'number' && Number.isFinite(v)) {
              clean[k] = clamp(v, -100, 100);
              count++;
            }
          }
          out.gParams = clean;
        }
      } catch {
        // Ignore malformed parameter JSON
      }
    }

    // Tab 2
    const optSurface = pickEnum(params.get('osurf'), VALID_SURFACES);
    if (optSurface) out.optSurface = optSurface;
    if (params.has('oexpr')) {
      out.optCustomExpr = sanitizeStr(params.get('oexpr'), DEFAULT_SHAREABLE_STATE.optCustomExpr);
    }
    if (params.has('olr')) out.optLr = parseBoundedNum(params.get('olr'), DEFAULT_SHAREABLE_STATE.optLr, 0.0005, 0.5);
    if (params.has('obeta')) out.optBeta = parseBoundedNum(params.get('obeta'), DEFAULT_SHAREABLE_STATE.optBeta, 0, 0.99);
    if (params.has('onoise')) out.optNoise = parseBoundedNum(params.get('onoise'), DEFAULT_SHAREABLE_STATE.optNoise, 0, 1.0);
    if (params.has('ox0')) out.optX0 = parseBoundedNum(params.get('ox0'), DEFAULT_SHAREABLE_STATE.optX0, -6, 6);
    if (params.has('oy0')) out.optY0 = parseBoundedNum(params.get('oy0'), DEFAULT_SHAREABLE_STATE.optY0, -6, 6);

    // Tab 3
    if (params.has('mat')) {
      const parts = (params.get('mat') ?? '').split(',').map((s) => Number(s));
      if (parts.length === 4 && parts.every((n) => Number.isFinite(n))) {
        out.mat = [
          clamp(parts[0]!, -6, 6),
          clamp(parts[1]!, -6, 6),
          clamp(parts[2]!, -6, 6),
          clamp(parts[3]!, -6, 6),
        ];
      }
    }

    // Tab 4
    const clsDs = pickEnum(params.get('cds'), VALID_CLS_DATASETS);
    if (clsDs) out.clsDataset = clsDs;
    if (params.has('cns')) out.clsNoise = parseBoundedNum(params.get('cns'), DEFAULT_SHAREABLE_STATE.clsNoise, 0, 0.6);
    const clsMod = pickEnum(params.get('cmod'), VALID_CLS_MODELS);
    if (clsMod) out.clsModel = clsMod;
    if (params.has('ck')) out.clsK = Math.round(parseBoundedNum(params.get('ck'), DEFAULT_SHAREABLE_STATE.clsK, 1, 25));
    const clsMet = pickEnum(params.get('cmet'), VALID_CLS_METRICS);
    if (clsMet) out.clsMetric = clsMet;
    const clsKern = pickEnum(params.get('ckern'), VALID_CLS_KERNELS);
    if (clsKern) out.clsKernel = clsKern;
    if (params.has('cgam')) out.clsGamma = parseBoundedNum(params.get('cgam'), DEFAULT_SHAREABLE_STATE.clsGamma, 0.1, 8.0);
    if (params.has('chid')) out.clsHidden = Math.round(parseBoundedNum(params.get('chid'), DEFAULT_SHAREABLE_STATE.clsHidden, 2, 16));
    const clsAct = pickEnum(params.get('cact'), VALID_CLS_ACTS);
    if (clsAct) out.clsAct = clsAct;
    if (params.has('clr')) out.clsLr = parseBoundedNum(params.get('clr'), DEFAULT_SHAREABLE_STATE.clsLr, 0.005, 0.8);
    if (params.has('cl2')) out.clsL2 = parseBoundedNum(params.get('cl2'), DEFAULT_SHAREABLE_STATE.clsL2, 0, 0.1);

    // Tab 5
    const cluAlgo = pickEnum(params.get('ka'), VALID_CLU_ALGOS);
    if (cluAlgo) out.cluAlgo = cluAlgo;
    if (params.has('kk')) out.cluK = Math.round(parseBoundedNum(params.get('kk'), DEFAULT_SHAREABLE_STATE.cluK, 2, 7));
    const cluPreset = pickEnum(params.get('kp'), VALID_CLU_PRESETS);
    if (cluPreset) out.cluPreset = cluPreset;

    // Tab 6
    const pcaPreset = pickEnum(params.get('pp'), VALID_PCA_PRESETS);
    if (pcaPreset) out.pcaPreset = pcaPreset;
    if (params.has('pproj')) out.pcaShowProj = params.get('pproj') !== '0';

    // Tab 7
    const bvTarget = pickEnum(params.get('bt'), VALID_BV_TARGETS);
    if (bvTarget) out.bvTarget = bvTarget;
    if (params.has('bexpr')) out.bvCustomExpr = sanitizeStr(params.get('bexpr'), DEFAULT_SHAREABLE_STATE.bvCustomExpr);
    if (params.has('bdeg')) out.bvDegree = Math.round(parseBoundedNum(params.get('bdeg'), DEFAULT_SHAREABLE_STATE.bvDegree, 1, 15));
    const bvReg = pickEnum(params.get('breg'), VALID_BV_REGS);
    if (bvReg) out.bvRegType = bvReg;
    if (params.has('blam')) out.bvLambda = parseBoundedNum(params.get('blam'), DEFAULT_SHAREABLE_STATE.bvLambda, 0, 2.0);
    if (params.has('bns')) out.bvNoise = parseBoundedNum(params.get('bns'), DEFAULT_SHAREABLE_STATE.bvNoise, 0, 0.8);
    if (params.has('bboot')) out.bvBootstrap = params.get('bboot') === '1';

    // Tab 8
    const tm = pickEnum(params.get('tm'), VALID_TREE_MODES);
    if (tm) out.treeMode = tm;
    if (params.has('td')) out.treeDepth = Math.round(parseBoundedNum(params.get('td'), DEFAULT_SHAREABLE_STATE.treeDepth, 1, 8));
    if (params.has('tc')) out.treeCount = Math.round(parseBoundedNum(params.get('tc'), DEFAULT_SHAREABLE_STATE.treeCount, 3, 25));
    const tds = pickEnum(params.get('tds'), VALID_TREE_DATASETS);
    if (tds) out.treeDataset = tds;

    // Tab 9
    const sk = pickEnum(params.get('sk'), VALID_SVM_KERNELS);
    if (sk) out.svmKernel = sk;
    if (params.has('sc')) out.svmC = parseBoundedNum(params.get('sc'), DEFAULT_SHAREABLE_STATE.svmC, 0.05, 20.0);
    if (params.has('sg')) out.svmGamma = parseBoundedNum(params.get('sg'), DEFAULT_SHAREABLE_STATE.svmGamma, 0.1, 6.0);
    const sds = pickEnum(params.get('sds'), VALID_SVM_DATASETS);
    if (sds) out.svmDataset = sds;

    // Tab 10
    const pm = pickEnum(params.get('pm'), VALID_PROB_MODES);
    if (pm) out.probMode = pm;
    const pdist = pickEnum(params.get('pdist'), VALID_DISTS);
    if (pdist) out.probDist = pdist;
    if (params.has('ppa')) out.probParamA = parseBoundedNum(params.get('ppa'), DEFAULT_SHAREABLE_STATE.probParamA, -5, 20);
    if (params.has('ppb')) out.probParamB = parseBoundedNum(params.get('ppb'), DEFAULT_SHAREABLE_STATE.probParamB, 0.1, 20);
    if (params.has('pba')) out.probBoundA = parseBoundedNum(params.get('pba'), DEFAULT_SHAREABLE_STATE.probBoundA, -10, 20);
    if (params.has('pbb')) out.probBoundB = parseBoundedNum(params.get('pbb'), DEFAULT_SHAREABLE_STATE.probBoundB, -10, 20);
    const cpop = pickEnum(params.get('cpop'), VALID_CLT_POPS);
    if (cpop) out.cltPop = cpop;
    if (params.has('csz')) out.cltSampleSize = Math.round(parseBoundedNum(params.get('csz'), DEFAULT_SHAREABLE_STATE.cltSampleSize, 1, 50));

    // Tab 11
    if (params.has('bpl')) out.bpLayers = Math.round(parseBoundedNum(params.get('bpl'), DEFAULT_SHAREABLE_STATE.bpLayers, 2, 6));
    const bpa = pickEnum(params.get('bpa'), VALID_BP_ACTS);
    if (bpa) out.bpAct = bpa;
    if (params.has('bps')) out.bpInitScale = parseBoundedNum(params.get('bps'), DEFAULT_SHAREABLE_STATE.bpInitScale, 0.2, 3.0);

    // Tab 12
    const sm = pickEnum(params.get('sm'), VALID_SEARCH_MODES);
    if (sm) out.searchMode = sm;
    const ga = pickEnum(params.get('ga'), VALID_GRID_ALGOS);
    if (ga) out.gridAlgo = ga;
    const gh = pickEnum(params.get('gh'), VALID_GRID_HEURISTICS);
    if (gh) out.gridHeuristic = gh;
    const gma = pickEnum(params.get('gma'), VALID_GAME_ALGOS);
    if (gma) out.gameAlgo = gma;

    // Tab 13
    const cpxM = pickEnum(params.get('cm'), VALID_CPX_MAPS);
    if (cpxM) out.cpxMap = cpxM;
    if (params.has('czx')) out.cpxZx = parseBoundedNum(params.get('czx'), DEFAULT_SHAREABLE_STATE.cpxZx, -3, 3);
    if (params.has('czy')) out.cpxZy = parseBoundedNum(params.get('czy'), DEFAULT_SHAREABLE_STATE.cpxZy, -3, 3);

    // Tab 14
    const tf = pickEnum(params.get('tf'), VALID_TAY_FNS);
    if (tf) out.tayFn = tf;
    if (params.has('tx0')) out.tayCenter = parseBoundedNum(params.get('tx0'), DEFAULT_SHAREABLE_STATE.tayCenter, -3, 3);
    if (params.has('tdg')) out.tayDeg = Math.round(parseBoundedNum(params.get('tdg'), DEFAULT_SHAREABLE_STATE.tayDeg, 0, 15));
    const tm2 = pickEnum(params.get('tmt'), VALID_INTEG_METHODS);
    if (tm2) out.tayMethod = tm2;
    if (params.has('tpn')) out.tayPanels = Math.round(parseBoundedNum(params.get('tpn'), DEFAULT_SHAREABLE_STATE.tayPanels, 4, 100));

    // Tab 15
    if (params.has('rth')) out.rocThresh = parseBoundedNum(params.get('rth'), DEFAULT_SHAREABLE_STATE.rocThresh, -4, 4);
    if (params.has('rsep')) out.rocSep = parseBoundedNum(params.get('rsep'), DEFAULT_SHAREABLE_STATE.rocSep, 0.2, 4.0);
    if (params.has('rimb')) out.rocImbal = parseBoundedNum(params.get('rimb'), DEFAULT_SHAREABLE_STATE.rocImbal, 0.01, 0.5);

    // Tab 16
    const mds = pickEnum(params.get('mds'), VALID_MAN_DATASETS);
    if (mds) out.manDataset = mds;
    if (params.has('mprp')) out.manPerp = Math.round(parseBoundedNum(params.get('mprp'), DEFAULT_SHAREABLE_STATE.manPerp, 5, 50));
    if (params.has('mnn')) out.manNeighbors = Math.round(parseBoundedNum(params.get('mnn'), DEFAULT_SHAREABLE_STATE.manNeighbors, 3, 30));

    // Tab 17
    const ck = pickEnum(params.get('cnk'), VALID_CNN_KERNELS);
    if (ck) out.cnnKernel = ck;
    const cp = pickEnum(params.get('cnp'), VALID_CNN_PRESETS);
    if (cp) out.cnnPreset = cp;
    if (params.has('cns2')) out.cnnStride = Math.round(parseBoundedNum(params.get('cns2'), DEFAULT_SHAREABLE_STATE.cnnStride, 1, 3));
    if (params.has('cnpd')) out.cnnPadding = Math.round(parseBoundedNum(params.get('cnpd'), DEFAULT_SHAREABLE_STATE.cnnPadding, 0, 2));
    if (params.has('cnr')) out.cnnRelu = params.get('cnr') !== '0';
    const cpl = pickEnum(params.get('cnpl'), VALID_CNN_POOLS);
    if (cpl) out.cnnPool = cpl;

    // Tab 18
    if (params.has('atxt')) out.attText = sanitizeStr(params.get('atxt'), DEFAULT_SHAREABLE_STATE.attText, 140);
    if (params.has('acau')) out.attCausal = params.get('acau') === '1';
    if (params.has('ahd')) out.attHead = Math.round(parseBoundedNum(params.get('ahd'), DEFAULT_SHAREABLE_STATE.attHead, 1, 4));
    if (params.has('atmp')) out.attTemp = parseBoundedNum(params.get('atmp'), DEFAULT_SHAREABLE_STATE.attTemp, 0.2, 3.0);

    // Tab 19
    const dt = pickEnum(params.get('dft'), VALID_DIFF_TARGETS);
    if (dt) out.diffTarget = dt;
    if (params.has('dfs')) out.diffStep = Math.round(parseBoundedNum(params.get('dfs'), DEFAULT_SHAREABLE_STATE.diffStep, 0, 50));

    // Tab 20
    const rla = pickEnum(params.get('rla'), VALID_RL_ALGOS);
    if (rla) out.rlAlgo = rla;
    if (params.has('rlal')) out.rlAlpha = parseBoundedNum(params.get('rlal'), DEFAULT_SHAREABLE_STATE.rlAlpha, 0.05, 1.0);
    if (params.has('rlg')) out.rlGamma = parseBoundedNum(params.get('rlg'), DEFAULT_SHAREABLE_STATE.rlGamma, 0.5, 0.99);
    if (params.has('rle')) out.rlEpsilon = parseBoundedNum(params.get('rle'), DEFAULT_SHAREABLE_STATE.rlEpsilon, 0, 1.0);
    if (params.has('rls')) out.rlSlip = parseBoundedNum(params.get('rls'), DEFAULT_SHAREABLE_STATE.rlSlip, 0, 0.4);
    if (params.has('theory')) out.theory = params.get('theory') === '1';

    return out;
  } catch {
    return {};
  }
}

export function encodeUrlState(state: ShareableLabState): string {
  const params = new URLSearchParams();
  params.set('tab', state.tab);
  params.set('fps', state.fps);
  params.set('spd', state.speed.toFixed(2));
  if (state.theory) params.set('theory', '1');
  if (state.theme === 'light') params.set('theme', 'light');

  if (state.tab === 'graph') {
    params.set('gm', state.gMode);
    params.set('geq', state.gEq);
    if (state.gEq2) params.set('geq2', state.gEq2);
    params.set('gpst', state.gPreset);
    if (Object.keys(state.gParams).length > 0) {
      params.set('gpar', JSON.stringify(state.gParams));
    }
  } else if (state.tab === 'optimizer') {
    params.set('osurf', state.optSurface);
    if (state.optSurface === 'custom') {
      params.set('oexpr', state.optCustomExpr);
    }
    params.set('olr', String(Number(state.optLr.toFixed(4))));
    params.set('obeta', String(Number(state.optBeta.toFixed(3))));
    params.set('onoise', String(Number(state.optNoise.toFixed(3))));
    params.set('ox0', String(Number(state.optX0.toFixed(3))));
    params.set('oy0', String(Number(state.optY0.toFixed(3))));
  } else if (state.tab === 'linalg') {
    params.set('mat', state.mat.map((v) => Number(v.toFixed(3))).join(','));
  } else if (state.tab === 'classification') {
    params.set('cds', state.clsDataset);
    params.set('cns', state.clsNoise.toFixed(2));
    params.set('cmod', state.clsModel);
    params.set('ck', String(state.clsK));
    params.set('cmet', state.clsMetric);
    params.set('ckern', state.clsKernel);
    params.set('cgam', state.clsGamma.toFixed(2));
    params.set('chid', String(state.clsHidden));
    params.set('cact', state.clsAct);
    params.set('clr', state.clsLr.toFixed(3));
    params.set('cl2', state.clsL2.toFixed(4));
  } else if (state.tab === 'clustering') {
    params.set('ka', state.cluAlgo);
    params.set('kk', String(state.cluK));
    params.set('kp', state.cluPreset);
  } else if (state.tab === 'pca') {
    params.set('pp', state.pcaPreset);
    params.set('pproj', state.pcaShowProj ? '1' : '0');
  } else if (state.tab === 'biasvar') {
    params.set('bt', state.bvTarget);
    if (state.bvTarget === 'custom') {
      params.set('bexpr', state.bvCustomExpr);
    }
    params.set('bdeg', String(state.bvDegree));
    params.set('breg', state.bvRegType);
    params.set('blam', state.bvLambda.toFixed(3));
    params.set('bns', state.bvNoise.toFixed(2));
    params.set('bboot', state.bvBootstrap ? '1' : '0');
  } else if (state.tab === 'trees') {
    params.set('tm', state.treeMode);
    params.set('td', String(state.treeDepth));
    params.set('tc', String(state.treeCount));
    params.set('tds', state.treeDataset);
  } else if (state.tab === 'svm') {
    params.set('sk', state.svmKernel);
    params.set('sc', state.svmC.toFixed(2));
    params.set('sg', state.svmGamma.toFixed(2));
    params.set('sds', state.svmDataset);
  } else if (state.tab === 'probability') {
    params.set('pm', state.probMode);
    params.set('pdist', state.probDist);
    params.set('ppa', state.probParamA.toFixed(2));
    params.set('ppb', state.probParamB.toFixed(2));
    params.set('pba', state.probBoundA.toFixed(2));
    params.set('pbb', state.probBoundB.toFixed(2));
    params.set('cpop', state.cltPop);
    params.set('csz', String(state.cltSampleSize));
  } else if (state.tab === 'backprop') {
    params.set('bpl', String(state.bpLayers));
    params.set('bpa', state.bpAct);
    params.set('bps', state.bpInitScale.toFixed(2));
  } else if (state.tab === 'search') {
    params.set('sm', state.searchMode);
    params.set('ga', state.gridAlgo);
    params.set('gh', state.gridHeuristic);
    params.set('gma', state.gameAlgo);
  } else if (state.tab === 'complex') {
    params.set('cm', state.cpxMap);
    params.set('czx', state.cpxZx.toFixed(2));
    params.set('czy', state.cpxZy.toFixed(2));
  } else if (state.tab === 'taylor') {
    params.set('tf', state.tayFn);
    params.set('tx0', state.tayCenter.toFixed(2));
    params.set('tdg', String(state.tayDeg));
    params.set('tmt', state.tayMethod);
    params.set('tpn', String(state.tayPanels));
  } else if (state.tab === 'roc') {
    params.set('rth', state.rocThresh.toFixed(2));
    params.set('rsep', state.rocSep.toFixed(2));
    params.set('rimb', state.rocImbal.toFixed(2));
  } else if (state.tab === 'manifold') {
    params.set('mds', state.manDataset);
    params.set('mprp', String(state.manPerp));
    params.set('mnn', String(state.manNeighbors));
  } else if (state.tab === 'cnn') {
    params.set('cnk', state.cnnKernel);
    params.set('cnp', state.cnnPreset);
    params.set('cns2', String(state.cnnStride));
    params.set('cnpd', String(state.cnnPadding));
    params.set('cnr', state.cnnRelu ? '1' : '0');
    params.set('cnpl', state.cnnPool);
  } else if (state.tab === 'attention') {
    params.set('atxt', state.attText);
    params.set('acau', state.attCausal ? '1' : '0');
    params.set('ahd', String(state.attHead));
    params.set('atmp', state.attTemp.toFixed(2));
  } else if (state.tab === 'diffusion') {
    params.set('dft', state.diffTarget);
    params.set('dfs', String(state.diffStep));
  } else if (state.tab === 'rl') {
    params.set('rla', state.rlAlgo);
    params.set('rlal', state.rlAlpha.toFixed(2));
    params.set('rlg', state.rlGamma.toFixed(2));
    params.set('rle', state.rlEpsilon.toFixed(2));
    params.set('rls', state.rlSlip.toFixed(2));
  }

  const url = new URL(window.location.href);
  url.search = params.toString();
  return url.toString();
}
