import type { TabId } from '../utils/urlState';

export type MetricValue = number | boolean | string;
export type LabMetrics = Record<string, MetricValue>;

export interface ChallengeEvalResult {
  passed: boolean;
  /** Progress from 0 to 100 */
  progress: number;
  currentReadout: string;
}

export interface LabChallenge {
  id: string;
  labId: number;
  title: string;
  difficulty: 'Beginner' | 'Intermediate' | 'Advanced';
  objective: string;
  hint: string;
  targetLabel: string;
  evaluate: (metrics: LabMetrics) => ChallengeEvalResult;
}

export interface LearningPath {
  id: string;
  title: string;
  badge: string;
  description: string;
  estimatedMinutes: number;
  labIds: number[];
}

export const TAB_ID_TO_LAB_NUM: Record<TabId, number> = {
  graph: 1,
  optimizer: 2,
  linalg: 3,
  classification: 4,
  clustering: 5,
  pca: 6,
  biasvar: 7,
  trees: 8,
  svm: 9,
  probability: 10,
  backprop: 11,
  search: 12,
  complex: 13,
  taylor: 14,
  roc: 15,
  manifold: 16,
  cnn: 17,
  attention: 18,
  diffusion: 19,
  rl: 20,
};

export const LAB_NUM_TO_TAB_ID: Record<number, TabId> = {
  1: 'graph',
  2: 'optimizer',
  3: 'linalg',
  4: 'classification',
  5: 'clustering',
  6: 'pca',
  7: 'biasvar',
  8: 'trees',
  9: 'svm',
  10: 'probability',
  11: 'backprop',
  12: 'search',
  13: 'complex',
  14: 'taylor',
  15: 'roc',
  16: 'manifold',
  17: 'cnn',
  18: 'attention',
  19: 'diffusion',
  20: 'rl',
};
