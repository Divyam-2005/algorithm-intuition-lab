import type { GraphMode } from '../../utils/urlState';

export type PresetCategory =
  | 'Calculus'
  | 'ML Activations & Losses'
  | 'Differential Equations'
  | 'Probability'
  | 'Physics & Fractals';

export type FourierWaveType = 'square' | 'sawtooth' | 'triangle' | 'rectified' | 'custom';

export interface GraphPreset {
  id: string;
  category: PresetCategory;
  title: string;
  subtitle: string;
  mode: GraphMode;
  eq1: string;
  eq2?: string;
  isPolar?: boolean;
  fourierType?: FourierWaveType;
  fourierHarmonics?: number;
  params?: Record<string, number>;
}

export const GRAPH_PRESETS: GraphPreset[] = [
  // Calculus
  {
    id: 'damped-wave',
    category: 'Calculus',
    title: 'Damped Cosine Envelope',
    subtitle: 'Explicit curve with live tangent & integral bounds',
    mode: 'explicit',
    eq1: 'y = a * exp(-b * abs(x)) * cos(w * x + phi)',
    eq2: 'y = a * exp(-b * abs(x))',
    params: { a: 2.4, b: 0.25, w: 3.0, phi: 0 },
  },
  {
    id: 'rational-asymptote',
    category: 'Calculus',
    title: 'Asymptotes & Singularities',
    subtitle: 'Clean NaN pen-up breaks on tan(x) & 1/(x^2 - a)',
    mode: 'explicit',
    eq1: 'y = x / (x^2 - a)',
    eq2: 'y = 0.5 * tan(x)',
    params: { a: 2.25 },
  },
  {
    id: 'cassini-oval',
    category: 'Calculus',
    title: 'Cassini Oval (Implicit)',
    subtitle: 'Marching Squares implicit contour F(x,y) = 0',
    mode: 'implicit',
    eq1: '(x^2 + y^2)^2 - 2 * a^2 * (x^2 - y^2) = b^4 - a^4',
    params: { a: 1.8, b: 1.85 },
  },
  {
    id: 'hyperbolic-conic',
    category: 'Calculus',
    title: 'Rotated Conic Section',
    subtitle: 'Implicit quadratic curve with parameter sweep',
    mode: 'implicit',
    eq1: 'x^2 + k * x * y + y^2 = r^2',
    params: { k: 1.2, r: 2.5 },
  },

  // ML Activations & Losses
  {
    id: 'ml-activations',
    category: 'ML Activations & Losses',
    title: 'Sigmoid vs. Softplus vs. Tanh',
    subtitle: 'Compare smooth neural activation gradients',
    mode: 'explicit',
    eq1: 'y = sigmoid(k * x)',
    eq2: 'y = softplus(x) * 0.5',
    params: { k: 2.0 },
  },
  {
    id: 'huber-vs-mse',
    category: 'ML Activations & Losses',
    title: 'Smooth L1 / Loss Landscape 3D',
    subtitle: 'Non-convex multi-basin surface sendable to Tab 2',
    mode: 'surface3d',
    eq1: 'z = 0.5 * (x^2 - y)^2 + 0.1 * (1 - x)^2',
    params: {},
  },
  {
    id: 'gaussian-saddle',
    category: 'ML Activations & Losses',
    title: 'Mexican Hat & Saddle Surface',
    subtitle: '3D surface + contour lines for optimization intuition',
    mode: 'surface3d',
    eq1: 'z = (x^2 - y^2) * exp(-0.2 * (x^2 + y^2)) + a * sin(x) * cos(y)',
    params: { a: 0.35 },
  },

  // Differential Equations
  {
    id: 'pendulum-phase',
    category: 'Differential Equations',
    title: 'Damped Pendulum Phase Portrait',
    subtitle: 'dx/dt = y, dy/dt = -g*sin(x) - b*y',
    mode: 'vectorfield',
    eq1: 'y',
    eq2: '-g * sin(x) - b * y',
    params: { g: 2.2, b: 0.35 },
  },
  {
    id: 'lotka-volterra',
    category: 'Differential Equations',
    title: 'Lotka-Volterra Predator-Prey',
    subtitle: 'Cyclic nonlinear ecosystem orbits in Q1',
    mode: 'vectorfield',
    eq1: 'a * x - b * x * y',
    eq2: 'd * x * y - g * y',
    params: { a: 1.4, b: 0.9, d: 0.7, g: 1.1 },
  },
  {
    id: 'curl-vortex',
    category: 'Differential Equations',
    title: 'Spiral Sink & Limit Cycle',
    subtitle: 'Hopf bifurcation vector field — click to spawn!',
    mode: 'vectorfield',
    eq1: 'mu * x - y - x * (x^2 + y^2)',
    eq2: 'x + mu * y - y * (x^2 + y^2)',
    params: { mu: 1.5 },
  },

  // Probability
  {
    id: 'gaussian-bell',
    category: 'Probability',
    title: 'Normal PDF & CDF (erf)',
    subtitle: 'Gaussian density and cumulative integral',
    mode: 'explicit',
    eq1: 'y = (1 / (s * sqrt(2 * pi))) * exp(-0.5 * ((x - mu) / s)^2)',
    eq2: 'y = 0.5 * (1 + erf((x - mu) / (s * sqrt(2))))',
    params: { mu: 0, s: 0.8 },
  },
  {
    id: 'bivariate-gaussian',
    category: 'Probability',
    title: 'Bivariate Gaussian 3D Surface',
    subtitle: 'Correlated 2D probability density function',
    mode: 'surface3d',
    eq1: 'z = 2.5 * exp(-(x^2 - 2*rho*x*y + y^2) / (2*(1 - rho^2 + 0.05)))',
    params: { rho: 0.55 },
  },

  // Physics & Fractals
  {
    id: 'butterfly-curve',
    category: 'Physics & Fractals',
    title: 'Temple Fay Butterfly Curve',
    subtitle: 'Polar harmonic trajectory with velocity vector',
    mode: 'parametric',
    isPolar: true,
    eq1: 'r = exp(cos(theta)) - 2 * cos(4 * theta) + sin(theta / 12)^5',
    params: {},
  },
  {
    id: 'lissajous-param',
    category: 'Physics & Fractals',
    title: 'Harmonic Lissajous Orbit',
    subtitle: 'Coupled parametric oscillators x(t), y(t)',
    mode: 'parametric',
    isPolar: false,
    eq1: 'a * sin(wx * t + delta)',
    eq2: 'b * sin(wy * t)',
    params: { a: 3.0, b: 2.5, wx: 3, wy: 2, delta: 1.05 },
  },
  {
    id: 'rose-polar',
    category: 'Physics & Fractals',
    title: 'Polar Rose Harmonics',
    subtitle: 'r = a * cos(k * theta) symmetry explorer',
    mode: 'parametric',
    isPolar: true,
    eq1: 'r = a * cos(k * theta)',
    params: { a: 3.2, k: 5 },
  },
  {
    id: 'fourier-square',
    category: 'Physics & Fractals',
    title: 'Fourier Square Wave (Gibbs)',
    subtitle: 'Epicycle phasors & N-harmonic synthesis',
    mode: 'fourier',
    fourierType: 'square',
    fourierHarmonics: 9,
    eq1: '4 / (pi * n) * sin(n * x)',
    params: { a: 1.0 },
  },
  {
    id: 'fourier-sawtooth',
    category: 'Physics & Fractals',
    title: 'Fourier Sawtooth Synthesizer',
    subtitle: 'All-harmonic linear ramp reconstruction',
    mode: 'fourier',
    fourierType: 'sawtooth',
    fourierHarmonics: 12,
    eq1: '2 / (pi * n) * sin(n * x)',
    params: { a: 1.0 },
  },
];

export const PRESET_CATEGORIES: PresetCategory[] = [
  'Calculus',
  'ML Activations & Losses',
  'Differential Equations',
  'Probability',
  'Physics & Fractals',
];
