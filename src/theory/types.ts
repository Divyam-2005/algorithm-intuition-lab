import type { TabId } from '../utils/urlState';

export interface TheorySymbol {
  symbol: string;
  meaning: string;
}

export interface TheoryFormulation {
  heading: string;
  latex: string;
  explanation: string;
  symbols: TheorySymbol[];
}

export interface TheoryAlgorithm {
  steps: string[];
  timeComplexity: string;
  spaceComplexity: string;
  assumptions: string[];
}

export interface TheoryExperiment {
  prompt: string;
  expectedObservation: string;
  actionLabel?: string;
}

export interface TheoryPitfall {
  title: string;
  detail: string;
}

export interface LabTheory {
  id: TabId;
  title: string;
  category: string;
  subtitle: string;
  intuition: string[];
  formulations: TheoryFormulation[];
  algorithm: TheoryAlgorithm;
  experiments: TheoryExperiment[];
  pitfalls: TheoryPitfall[];
}
