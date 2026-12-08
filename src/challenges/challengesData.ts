import { clamp } from '../utils/safeMath';
import type { LabChallenge, LabMetrics, LearningPath } from './types';

function num(m: LabMetrics, key: string, fallback = 0): number {
  const v = m[key];
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

function str(m: LabMetrics, key: string, fallback = ''): string {
  const v = m[key];
  return typeof v === 'string' ? v : fallback;
}

function bool(m: LabMetrics, key: string, fallback = false): boolean {
  const v = m[key];
  return typeof v === 'boolean' ? v : fallback;
}

export const LAB_CHALLENGES: LabChallenge[] = [
  // =========================================================================
  // LAB 1: Equation Studio
  // =========================================================================
  {
    id: 'c1_integral_bounds',
    labId: 1,
    title: 'Calibrate Definite Integral Area',
    difficulty: 'Beginner',
    objective: 'In Explicit y=f(x) mode, drag the amber bounds [a, b] so the shaded area is at least 3.50 with |b - a| ≥ 2.5.',
    hint: 'Grab the amber handles along the x-axis (or widen [a, b] on a curve with positive amplitude a ≥ 2.4).',
    targetLabel: '∫ ≥ 3.50 & span ≥ 2.50',
    evaluate: (m) => {
      const mode = str(m, 'mode', 'explicit');
      const integ = num(m, 'integral', 0);
      const span = num(m, 'integralSpan', 0);
      const ok = mode === 'explicit' && integ >= 3.5 && span >= 2.5;
      const p1 = clamp((integ / 3.5) * 50, 0, 50);
      const p2 = clamp((span / 2.5) * 50, 0, 50);
      return {
        passed: ok,
        progress: ok ? 100 : Math.round(mode === 'explicit' ? p1 + p2 : 0),
        currentReadout: `${mode}: ∫=${integ.toFixed(2)}, span=${span.toFixed(2)}`,
      };
    },
  },
  {
    id: 'c1_fourier_gibbs',
    labId: 1,
    title: 'High-Harmonic Fourier Synthesis',
    difficulty: 'Intermediate',
    objective: 'Switch to Fourier mode and synthesize a waveform using at least 25 harmonics.',
    hint: 'Click the "Fourier" rendering mode button and slide Harmonics (N) up to ≥ 25.',
    targetLabel: 'Fourier N ≥ 25',
    evaluate: (m) => {
      const mode = str(m, 'mode', 'explicit');
      const n = num(m, 'fourierN', 1);
      const ok = mode === 'fourier' && n >= 25;
      return {
        passed: ok,
        progress: mode === 'fourier' ? clamp(Math.round((n / 25) * 100), 0, 100) : 0,
        currentReadout: `Mode=${mode}, N=${n}`,
      };
    },
  },

  // =========================================================================
  // LAB 2: Optimizer Race
  // =========================================================================
  {
    id: 'c2_adam_ravine',
    labId: 2,
    title: 'Tame the Ravine with Adam',
    difficulty: 'Intermediate',
    objective: 'On the Ravine or Saddle surface, tune α so Adam converges to Loss < 0.02 in ≤ 40 steps while Vanilla SGD still has Loss > 0.05.',
    hint: 'Select "Ill-Conditioned Ravine", set Learning Rate α around 0.04–0.08, and click Restart Race.',
    targetLabel: 'Adam L<0.02 (≤40 steps), SGD L>0.05',
    evaluate: (m) => {
      const adamL = num(m, 'adamLoss', 99);
      const adamS = num(m, 'adamSteps', 0);
      const sgdL = num(m, 'sgdLoss', 0);
      const ok = adamS > 0 && adamS <= 40 && adamL < 0.02 && sgdL > 0.05;
      const prog = adamS === 0 ? 0 : clamp(Math.round(((1 - Math.min(1, adamL)) * 70) + (sgdL > 0.05 ? 30 : 0)), 0, 100);
      return {
        passed: ok,
        progress: ok ? 100 : prog,
        currentReadout: `Adam L=${adamL.toFixed(3)} (#${adamS}), SGD L=${sgdL.toFixed(3)}`,
      };
    },
  },
  {
    id: 'c2_rosenbrock_valley',
    labId: 2,
    title: 'Navigate Rosenbrock Banana Valley',
    difficulty: 'Advanced',
    objective: 'On Rosenbrock Valley, guide Adam or Momentum to Loss < 0.05 without triggering divergence.',
    hint: 'Try α ≈ 0.015–0.025 and Momentum β₁ ≈ 0.90 on Rosenbrock Valley.',
    targetLabel: 'Rosenbrock L < 0.05 (stable)',
    evaluate: (m) => {
      const surf = str(m, 'surface', 'rosenbrock');
      const adamL = num(m, 'adamLoss', 99);
      const div = bool(m, 'anyDiverged', false);
      const ok = surf === 'rosenbrock' && !div && adamL < 0.05;
      return {
        passed: ok,
        progress: surf === 'rosenbrock' ? clamp(Math.round((1 - Math.min(1, adamL / 4)) * 100), 0, 100) : 0,
        currentReadout: `${surf}: Adam L=${adamL.toFixed(3)}${div ? ' (Diverged!)' : ''}`,
      };
    },
  },

  // =========================================================================
  // LAB 3: Linear Algebra
  // =========================================================================
  {
    id: 'c3_orientation_flip',
    labId: 3,
    title: 'Flip Orientation & Scale Area',
    difficulty: 'Beginner',
    objective: 'Drag basis vectors î and ĵ (or edit A) so det(A) is strictly between -3.5 and -1.5.',
    hint: 'Cross î clockwise past ĵ (or swap rows/negate one column) to flip space orientation.',
    targetLabel: '-3.5 ≤ det(A) ≤ -1.5',
    evaluate: (m) => {
      const det = num(m, 'det', 1);
      const ok = det <= -1.5 && det >= -3.5;
      const dist = ok ? 0 : det > -1.5 ? det - -1.5 : -3.5 - det;
      return {
        passed: ok,
        progress: ok ? 100 : clamp(Math.round((1 - Math.min(1, dist / 4)) * 100), 0, 95),
        currentReadout: `det(A) = ${det.toFixed(2)}`,
      };
    },
  },
  {
    id: 'c3_complex_rotation',
    labId: 3,
    title: 'Induce Complex Conjugate Eigenvalues',
    difficulty: 'Intermediate',
    objective: 'Configure A to produce Complex Conjugate Eigenvalues while keeping σ₁ ≥ 1.2.',
    hint: 'Off-diagonal entries with opposite signs (like [[1.1, -0.8], [0.8, 1.1]]) create pure rotational dynamics.',
    targetLabel: 'Complex λ & σ₁ ≥ 1.2',
    evaluate: (m) => {
      const isComplex = bool(m, 'isComplex', false);
      const s1 = num(m, 'sigma1', 0);
      const ok = isComplex && s1 >= 1.2;
      return {
        passed: ok,
        progress: ok ? 100 : isComplex ? 60 : clamp(Math.round((s1 / 1.2) * 40), 0, 40),
        currentReadout: `${isComplex ? 'Complex λ' : 'Real λ'}, σ₁=${s1.toFixed(2)}`,
      };
    },
  },

  // =========================================================================
  // LAB 4: Classification & Kernels
  // =========================================================================
  {
    id: 'c4_spiral_mlp',
    labId: 4,
    title: 'Solve the Nonlinear Spiral',
    difficulty: 'Advanced',
    objective: 'On the Spiral dataset, train a 2-Layer MLP to achieve Validation Accuracy ≥ 85% without divergence.',
    hint: 'Use 10–14 hidden units with Tanh activation, LR ≈ 0.08–0.15, and low L₂.',
    targetLabel: 'Spiral Val Acc ≥ 85%',
    evaluate: (m) => {
      const ds = str(m, 'dataset', '');
      const mod = str(m, 'model', '');
      const valAcc = num(m, 'valAcc', 0);
      const div = bool(m, 'diverged', false);
      const ok = ds === 'spiral' && mod === 'mlp' && !div && valAcc >= 0.85;
      return {
        passed: ok,
        progress: ds === 'spiral' && mod === 'mlp' ? clamp(Math.round((valAcc / 0.85) * 100), 0, 100) : 0,
        currentReadout: `${ds}/${mod}: Val ${(valAcc * 100).toFixed(1)}%`,
      };
    },
  },
  {
    id: 'c4_overfitting_gap',
    labId: 4,
    title: 'Trigger & Spot the Overfitting Alert',
    difficulty: 'Intermediate',
    objective: 'Create a generalization gap where Train Acc - Val Acc > 15% on Linear+Out (or noisy data).',
    hint: 'Choose "Linear+Out", raise Noise to ~0.35, and use k-NN with k = 1 (or high-γ RBF).',
    targetLabel: 'Train - Val > 15%',
    evaluate: (m) => {
      const gap = num(m, 'overfittingGap', 0);
      const ok = gap > 0.15;
      return {
        passed: ok,
        progress: clamp(Math.round((gap / 0.15) * 100), 0, 100),
        currentReadout: `Gap = ${(gap * 100).toFixed(1)}%`,
      };
    },
  },

  // =========================================================================
  // LAB 5: Clustering
  // =========================================================================
  {
    id: 'c5_gmm_anisotropic',
    labId: 5,
    title: 'Converge Soft EM Ellipses',
    difficulty: 'Intermediate',
    objective: 'Run GMM (Soft EM) with K = 3 on the Anisotropic dataset until converged with Log-Likelihood > -380.',
    hint: 'Select "GMM (Soft EM)", K=3, "Anisotropic", and click Auto-Converge.',
    targetLabel: 'GMM Converged (K=3)',
    evaluate: (m) => {
      const algo = str(m, 'algo', '');
      const k = num(m, 'k', 0);
      const conv = bool(m, 'converged', false);
      const iter = num(m, 'iter', 0);
      const ok = algo === 'gmm' && k === 3 && conv;
      return {
        passed: ok,
        progress: ok ? 100 : algo === 'gmm' && k === 3 ? clamp(iter * 8, 10, 90) : 10,
        currentReadout: `${algo} K=${k}, iter=${iter}, ${conv ? 'Converged' : 'Running'}`,
      };
    },
  },
  {
    id: 'c5_kmeans_voronoi',
    labId: 5,
    title: 'Minimize K-Means Inertia',
    difficulty: 'Beginner',
    objective: 'Run K-Means with K = 4 until converged with Inertia < 90.',
    hint: 'Set K = 4 in K-Means mode and click Auto-Converge.',
    targetLabel: 'K-Means K=4, Inertia < 90',
    evaluate: (m) => {
      const algo = str(m, 'algo', '');
      const k = num(m, 'k', 0);
      const metric = num(m, 'metric', 999);
      const conv = bool(m, 'converged', false);
      const ok = algo === 'kmeans' && k === 4 && conv && metric < 90;
      return {
        passed: ok,
        progress: ok ? 100 : algo === 'kmeans' && k === 4 ? clamp(Math.round((90 / Math.max(metric, 40)) * 85), 10, 92) : 10,
        currentReadout: `${algo} K=${k}, Inertia=${metric.toFixed(1)}`,
      };
    },
  },

  // =========================================================================
  // LAB 6: PCA
  // =========================================================================
  {
    id: 'c6_high_variance',
    labId: 6,
    title: 'Maximize 1D Variance Capture',
    difficulty: 'Beginner',
    objective: 'Adjust Correlation ρ or drag points so PC₁ explains at least 92% of total variance.',
    hint: 'Slide Correlation ρ toward ±0.92 so the scatter cloud aligns tightly along PC₁.',
    targetLabel: 'PC₁ Variance ≥ 92.0%',
    evaluate: (m) => {
      const v1 = num(m, 'varRatio1', 0.5) * 100;
      const ok = v1 >= 92;
      return {
        passed: ok,
        progress: clamp(Math.round((v1 / 92) * 100), 0, 100),
        currentReadout: `PC₁ = ${v1.toFixed(1)}%`,
      };
    },
  },
  {
    id: 'c6_low_recon_error',
    labId: 6,
    title: 'Minimize 1D Reconstruction MSE',
    difficulty: 'Intermediate',
    objective: 'Shape the cloud so 1D Reconstruction MSE drops below 0.12 while keeping λ₁ ≥ 2.0.',
    hint: 'High correlation keeps spread along PC₁ (λ₁ ≥ 2.0) while shrinking orthogonal error drop-lines.',
    targetLabel: 'Recon MSE < 0.12 & λ₁ ≥ 2.0',
    evaluate: (m) => {
      const mse = num(m, 'reconMse', 1);
      const l1 = num(m, 'lambda1', 0);
      const ok = mse < 0.12 && l1 >= 2.0;
      return {
        passed: ok,
        progress: ok ? 100 : clamp(Math.round((0.12 / Math.max(mse, 0.06)) * 60 + Math.min(1, l1 / 2) * 40), 0, 95),
        currentReadout: `MSE=${mse.toFixed(3)}, λ₁=${l1.toFixed(2)}`,
      };
    },
  },

  // =========================================================================
  // LAB 7: Bias-Variance
  // =========================================================================
  {
    id: 'c7_tame_variance',
    labId: 7,
    title: 'Tame High-Degree Variance with Ridge/Lasso',
    difficulty: 'Intermediate',
    objective: 'With Polynomial Degree ≥ 11 and Bootstrap Ensemble enabled, tune λ so Variance drops below 0.04 while Total MSE < 0.10.',
    hint: 'Raise Degree to 12, turn on Bootstrap Ensemble, and nudge Penalty λ around 0.04–0.12.',
    targetLabel: 'Deg≥11, Var<0.04, MSE<0.10',
    evaluate: (m) => {
      const deg = num(m, 'degree', 1);
      const v = num(m, 'variance', 1);
      const mse = num(m, 'totalMse', 1);
      const ok = deg >= 11 && v < 0.04 && mse < 0.10;
      return {
        passed: ok,
        progress: deg >= 11 ? clamp(Math.round((0.04 / Math.max(v, 0.02)) * 50 + (0.10 / Math.max(mse, 0.05)) * 50), 0, ok ? 100 : 94) : 15,
        currentReadout: `d=${deg}, Var=${v.toFixed(3)}, MSE=${mse.toFixed(3)}`,
      };
    },
  },
  {
    id: 'c7_underfit_trap',
    labId: 7,
    title: 'Observe Pure High-Bias Underfitting',
    difficulty: 'Beginner',
    objective: 'On Sinusoid or Runge Curve, configure a model where Bias² exceeds 0.25.',
    hint: 'Drop Polynomial Degree to d = 1 or 2 (or crank λ above 1.2).',
    targetLabel: 'Bias² ≥ 0.25',
    evaluate: (m) => {
      const b2 = num(m, 'bias2', 0);
      const ok = b2 >= 0.25;
      return {
        passed: ok,
        progress: clamp(Math.round((b2 / 0.25) * 100), 0, 100),
        currentReadout: `Bias² = ${b2.toFixed(3)}`,
      };
    },
  },

  // =========================================================================
  // LAB 8: Trees & Ensembles
  // =========================================================================
  {
    id: 'c8_solve_checkerboard',
    labId: 8,
    title: 'Carve the 3×3 Checkerboard',
    difficulty: 'Intermediate',
    objective: 'On the Checkerboard dataset, achieve Train Accuracy ≥ 90% using a Single Decision Tree or Random Forest.',
    hint: 'Increase Max Depth to 5–7 so axis-aligned cuts isolate the alternating checkerboard tiles.',
    targetLabel: 'Checkerboard Acc ≥ 90%',
    evaluate: (m) => {
      const ds = str(m, 'dataset', '');
      const acc = num(m, 'accuracy', 0);
      const ok = ds === 'checker' && acc >= 0.9;
      return {
        passed: ok,
        progress: ds === 'checker' ? clamp(Math.round((acc / 0.9) * 100), 0, 100) : 0,
        currentReadout: `${ds}: Acc = ${(acc * 100).toFixed(1)}%`,
      };
    },
  },
  {
    id: 'c8_boosting_moons',
    labId: 8,
    title: 'Gradient Boosting on Two Moons',
    difficulty: 'Beginner',
    objective: 'Switch to Gradient Boosting on Two Moons and reach ≥ 94% accuracy.',
    hint: 'Choose "Grad Boosting", "Two Moons", Depth 3, and ≥ 12 stages.',
    targetLabel: 'Boosting Moons Acc ≥ 94%',
    evaluate: (m) => {
      const mode = str(m, 'mode', '');
      const ds = str(m, 'dataset', '');
      const acc = num(m, 'accuracy', 0);
      const ok = mode === 'boosting' && ds === 'moons' && acc >= 0.94;
      return {
        passed: ok,
        progress: mode === 'boosting' && ds === 'moons' ? clamp(Math.round((acc / 0.94) * 100), 0, 100) : 10,
        currentReadout: `${mode}/${ds}: ${(acc * 100).toFixed(1)}%`,
      };
    },
  },

  // =========================================================================
  // LAB 9: SVM Margin Lab
  // =========================================================================
  {
    id: 'c9_sparse_rbf_svm',
    labId: 9,
    title: 'High-Accuracy Sparse Support Vectors',
    difficulty: 'Advanced',
    objective: 'Achieve Train Accuracy ≥ 92% while keeping Support Vectors strictly fewer than 12.',
    hint: 'On Separable or Two Moons, tune C and RBF γ so only boundary points carry gold SV rings.',
    targetLabel: 'Acc ≥ 92% & SVs < 12',
    evaluate: (m) => {
      const acc = num(m, 'accuracy', 0);
      const sv = num(m, 'svCount', 99);
      const ok = acc >= 0.92 && sv > 0 && sv < 12;
      return {
        passed: ok,
        progress: ok ? 100 : clamp(Math.round((acc / 0.92) * 55 + (sv < 12 ? 45 : (12 / Math.max(sv, 12)) * 45)), 0, 95),
        currentReadout: `Acc=${(acc * 100).toFixed(1)}%, SVs=${sv}`,
      };
    },
  },
  {
    id: 'c9_wide_linear_margin',
    labId: 9,
    title: 'Maximize Linear Margin Street',
    difficulty: 'Beginner',
    objective: 'In Linear Hyperplane mode, adjust Cost C or drag points to obtain Margin Width ≥ 1.20 with Accuracy ≥ 90%.',
    hint: 'Lower Cost C slightly on Separable/Soft Overlap (or pull class clusters slightly apart).',
    targetLabel: 'Margin ≥ 1.20 & Acc ≥ 90%',
    evaluate: (m) => {
      const kernel = str(m, 'kernel', '');
      const mw = num(m, 'marginWidth', 0);
      const acc = num(m, 'accuracy', 0);
      const ok = kernel === 'linear' && Number.isFinite(mw) && mw >= 1.2 && acc >= 0.9;
      return {
        passed: ok,
        progress: kernel === 'linear' ? clamp(Math.round(Math.min(1, mw / 1.2) * 60 + Math.min(1, acc / 0.9) * 40), 0, ok ? 100 : 95) : 0,
        currentReadout: `${kernel}: width=${Number.isFinite(mw) ? mw.toFixed(2) : '—'}, Acc=${(acc * 100).toFixed(0)}%`,
      };
    },
  },

  // =========================================================================
  // LAB 10: Probability, Bayes & CLT
  // =========================================================================
  {
    id: 'c10_beta_mass',
    labId: 10,
    title: 'Integrate Beta Probability Mass',
    difficulty: 'Beginner',
    objective: 'In PDF/CDF mode with Beta distribution, drag bounds [a, b] to capture between 65% and 75% probability mass.',
    hint: 'Select "Beta" and drag the amber [a, b] markers smoothly until P reads 65%–75%.',
    targetLabel: 'Beta: 65% ≤ P ≤ 75%',
    evaluate: (m) => {
      const mode = str(m, 'mode', '');
      const dist = str(m, 'dist', '');
      const p = num(m, 'integralProb', 0) * 100;
      const ok = mode === 'pdf' && dist === 'beta' && p >= 65 && p <= 75;
      return {
        passed: ok,
        progress: mode === 'pdf' && dist === 'beta' ? (ok ? 100 : clamp(Math.round(100 - Math.abs(p - 70) * 2), 10, 94)) : 10,
        currentReadout: `${dist}: P = ${p.toFixed(1)}%`,
      };
    },
  },
  {
    id: 'c10_clt_convergence',
    labId: 10,
    title: 'Witness Skewed-to-Gaussian CLT',
    difficulty: 'Intermediate',
    objective: 'In CLT Race mode on the Skewed population with Sample Size n ≥ 25, draw at least 800 sample means.',
    hint: 'Switch to "CLT Race", select "Skewed", slide n ≥ 25, and let the simulation sample 800+ means.',
    targetLabel: 'CLT Skewed, n≥25, ≥800 draws',
    evaluate: (m) => {
      const mode = str(m, 'mode', '');
      const n = num(m, 'cltSampleSize', 1);
      const draws = num(m, 'cltDraws', 0);
      const ok = mode === 'clt' && n >= 25 && draws >= 800;
      return {
        passed: ok,
        progress: mode === 'clt' ? clamp(Math.round((Math.min(n, 25) / 25) * 40 + (Math.min(draws, 800) / 800) * 60), 0, 100) : 0,
        currentReadout: `${mode}: n=${n}, draws=${draws}`,
      };
    },
  },

  // =========================================================================
  // LAB 11: Backprop & Gradient Flow
  // =========================================================================
  {
    id: 'c11_healthy_deep_flow',
    labId: 11,
    title: 'Preserve Healthy Gradients in 5+ Layers',
    difficulty: 'Intermediate',
    objective: 'Configure at least 5 layers so Layer-1 gradient norm stays healthy: 0.05 ≤ ‖∂L/∂W¹‖₂ < 2.0.',
    hint: 'Set Total Layers = 5 or 6, choose ReLU or LeakyReLU, and tune Weight Init Scale σ near 1.0–1.4.',
    targetLabel: 'Layers≥5 & 0.05 ≤ grad₁ < 2.0',
    evaluate: (m) => {
      const layers = num(m, 'layers', 2);
      const g1 = num(m, 'gradNorm1', 0);
      const maxG = num(m, 'maxGradNorm', 0);
      const ok = layers >= 5 && g1 >= 0.05 && g1 < 2.0 && maxG <= 12;
      return {
        passed: ok,
        progress: layers >= 5 ? (ok ? 100 : clamp(Math.round((Math.min(g1, 0.05) / 0.05) * 80), 5, 85)) : 20,
        currentReadout: `L=${layers}, grad₁=${g1.toFixed(4)}`,
      };
    },
  },
  {
    id: 'c11_trigger_vanishing',
    labId: 11,
    title: 'Reproduce Sigmoid Vanishing Gradients',
    difficulty: 'Beginner',
    objective: 'Demonstrate the vanishing gradient trap on a 6-layer network (‖∂L/∂W¹‖₂ < 0.005).',
    hint: 'Set Total Layers = 6, pick Sigmoid activation, and lower Weight Init Scale σ below 0.6 (or click Demo Vanishing).',
    targetLabel: 'L=6 & grad₁ < 0.005',
    evaluate: (m) => {
      const layers = num(m, 'layers', 2);
      const g1 = num(m, 'gradNorm1', 1);
      const ok = layers === 6 && g1 < 0.005;
      return {
        passed: ok,
        progress: layers === 6 ? (ok ? 100 : clamp(Math.round((0.005 / Math.max(g1, 0.005)) * 85), 10, 90)) : 15,
        currentReadout: `L=${layers}, grad₁=${g1.toFixed(5)}`,
      };
    },
  },

  // =========================================================================
  // LAB 12: AI Search & Game Trees
  // =========================================================================
  {
    id: 'c12_astar_optimal',
    labId: 12,
    title: 'Optimal Weighted Path with A*',
    difficulty: 'Beginner',
    objective: 'Run A* in Grid Pathfinding and find a path avoiding the brown Cost-5 swamp (visited < 130 nodes, path found).',
    hint: 'Select Grid Pathfinding -> A* -> Replay Search (or paint extra walls to guide A*).',
    targetLabel: 'A* Path Found (< 130 visited)',
    evaluate: (m) => {
      const sm = str(m, 'searchMode', '');
      const algo = str(m, 'gridAlgo', '');
      const found = bool(m, 'pathFound', false);
      const vis = num(m, 'visitedCount', 999);
      const ok = sm === 'grid' && algo === 'astar' && found && vis < 130;
      return {
        passed: ok,
        progress: sm === 'grid' && algo === 'astar' ? (ok ? 100 : found ? 75 : 35) : 10,
        currentReadout: `${algo}: visited=${vis}, ${found ? 'Solved' : 'Searching'}`,
      };
    },
  },
  {
    id: 'c12_alphabeta_pruning',
    labId: 12,
    title: 'Maximize Alpha-Beta Branch Pruning',
    difficulty: 'Intermediate',
    objective: 'In Game Trees with Alpha-Beta active, edit leaf utilities so at least 4 nodes are pruned.',
    hint: 'Make left-branch leaf values favorable early (or click Randomize) in Alpha-Beta mode.',
    targetLabel: 'Alpha-Beta Pruned ≥ 4 nodes',
    evaluate: (m) => {
      const sm = str(m, 'searchMode', '');
      const ga = str(m, 'gameAlgo', '');
      const pruned = num(m, 'prunedCount', 0);
      const ok = sm === 'gametree' && ga === 'alphabeta' && pruned >= 4;
      return {
        passed: ok,
        progress: sm === 'gametree' && ga === 'alphabeta' ? clamp(Math.round((pruned / 4) * 100), 0, 100) : 0,
        currentReadout: `${ga}: pruned=${pruned}`,
      };
    },
  },

  // =========================================================================
  // LAB 13: Complex & Conformal Maps
  // =========================================================================
  {
    id: 'c13_angle_doubling',
    labId: 13,
    title: 'Verify Polar Angle Doubling under w = z²',
    difficulty: 'Beginner',
    objective: 'Select w = z² and drag vector z so |z| ≈ 1.40 (±0.15) and arg(w) is between 80° and 100°.',
    hint: 'Since arg(z²) = 2·arg(z), point z near 45° with radius ~1.4 so w points straight up (~90°)!',
    targetLabel: '|z|∈[1.25,1.55], arg(w)∈[80°,100°]',
    evaluate: (m) => {
      const map = str(m, 'mapId', '');
      const r = num(m, 'zMod', 0);
      const wAng = num(m, 'wArgDeg', 0);
      const ok = map === 'z2' && r >= 1.25 && r <= 1.55 && wAng >= 80 && wAng <= 100;
      return {
        passed: ok,
        progress: map === 'z2' ? (ok ? 100 : clamp(Math.round(100 - Math.abs(wAng - 90) * 0.6 - Math.abs(r - 1.4) * 20), 10, 94)) : 10,
        currentReadout: `${map}: |z|=${r.toFixed(2)}, arg(w)=${wAng.toFixed(0)}°`,
      };
    },
  },
  {
    id: 'c13_joukowsky_airfoil',
    labId: 13,
    title: 'Explore the Joukowsky Airfoil Map',
    difficulty: 'Intermediate',
    objective: 'Switch to Joukowsky Airfoil and position z near the trailing cusp (0.75 ≤ Re(z) ≤ 1.05, |Im(z)| ≤ 0.35).',
    hint: 'Choose "Joukowsky Airfoil" and drag z right onto the sharp right tip of the circle near (0.85, 0).',
    targetLabel: 'Joukowsky z near cusp (0.85, 0)',
    evaluate: (m) => {
      const map = str(m, 'mapId', '');
      const r = num(m, 'zMod', 0);
      const zAng = Math.abs(num(m, 'zArgDeg', 90));
      const ok = map === 'joukowsky' && r >= 0.72 && r <= 1.1 && zAng <= 22;
      return {
        passed: ok,
        progress: map === 'joukowsky' ? (ok ? 100 : clamp(Math.round(100 - zAng * 0.7), 15, 92)) : 10,
        currentReadout: `${map}: |z|=${r.toFixed(2)}, arg(z)=${zAng.toFixed(0)}°`,
      };
    },
  },

  // =========================================================================
  // LAB 14: Taylor & Riemann Series
  // =========================================================================
  {
    id: 'c14_taylor_convergence',
    labId: 14,
    title: 'Respect the Radius of Convergence',
    difficulty: 'Intermediate',
    objective: 'Select ln(1+x) or 1/(1-x), shift center x₀ away from 0 so Radius R ≥ 1.60, and set Taylor Degree N ≥ 10.',
    hint: 'For ln(1+x), drag x₀ > +0.60 so distance to singularity x = -1 grows past 1.60!',
    targetLabel: 'Finite R ≥ 1.60 & N ≥ 10',
    evaluate: (m) => {
      const rad = num(m, 'radius', Infinity);
      const deg = num(m, 'degree', 0);
      const ok = Number.isFinite(rad) && rad >= 1.6 && deg >= 10;
      return {
        passed: ok,
        progress: Number.isFinite(rad) ? clamp(Math.round(Math.min(1, rad / 1.6) * 55 + Math.min(1, deg / 10) * 45), 0, ok ? 100 : 95) : 10,
        currentReadout: `R=${Number.isFinite(rad) ? rad.toFixed(2) : '∞'}, N=${deg}`,
      };
    },
  },
  {
    id: 'c14_simpson_precision',
    labId: 14,
    title: "Fourth-Order Simpson's Quadrature",
    difficulty: 'Beginner',
    objective: "Use Simpson's rule with ≤ 16 subintervals to achieve Absolute Integration Error < 0.0005.",
    hint: "Select sin(x) or e^x, click Simpson's integration, and set subintervals n between 8 and 16.",
    targetLabel: "Simpson n≤16, Error < 0.0005",
    evaluate: (m) => {
      const met = str(m, 'integMethod', '');
      const pan = num(m, 'panels', 100);
      const err = num(m, 'absError', 1);
      const ok = met === 'simpson' && pan <= 16 && err < 0.0005;
      return {
        passed: ok,
        progress: met === 'simpson' ? (ok ? 100 : clamp(Math.round((0.0005 / Math.max(err, 0.0005)) * 75), 10, 92)) : 15,
        currentReadout: `${met} (n=${pan}): err=${err.toExponential(1)}`,
      };
    },
  },

  // =========================================================================
  // LAB 15: ROC-AUC & Threshold Metrics
  // =========================================================================
  {
    id: 'c15_imbalanced_recall',
    labId: 15,
    title: 'High Recall Under 90/10 Class Imbalance',
    difficulty: 'Advanced',
    objective: 'Set Positive Class Balance to ≤ 10% (90/10 or rarer), then tune threshold τ and separation d\' until Recall ≥ 0.85 AND Precision ≥ 0.55.',
    hint: 'Set Balance to 10%, increase Class Separation d\' ≥ 2.4, and slide threshold τ near 0.2–0.6.',
    targetLabel: 'Bal≤10%, Rec≥0.85, Prec≥0.55',
    evaluate: (m) => {
      const imb = num(m, 'posRatio', 0.5);
      const rec = num(m, 'recall', 0);
      const prec = num(m, 'precision', 0);
      const ok = imb <= 0.105 && rec >= 0.85 && prec >= 0.55;
      return {
        passed: ok,
        progress: imb <= 0.105 ? clamp(Math.round(Math.min(1, rec / 0.85) * 50 + Math.min(1, prec / 0.55) * 50), 0, ok ? 100 : 95) : 10,
        currentReadout: `Bal=${(imb * 100).toFixed(0)}%, Rec=${rec.toFixed(2)}, Prec=${prec.toFixed(2)}`,
      };
    },
  },
  {
    id: 'c15_maximize_f1',
    labId: 15,
    title: 'Optimize Balanced F₁ Score',
    difficulty: 'Beginner',
    objective: 'With 50/50 balance and d\' ≤ 2.2, position threshold τ to achieve F₁ Score ≥ 0.85.',
    hint: 'At 50/50 balance, optimal symmetric threshold sits right near τ = 0.00.',
    targetLabel: "d'≤2.2, 50/50, F₁ ≥ 0.85",
    evaluate: (m) => {
      const sep = num(m, 'separation', 2);
      const imb = num(m, 'posRatio', 0.5);
      const f1 = num(m, 'f1', 0);
      const ok = sep <= 2.25 && Math.abs(imb - 0.5) < 0.03 && f1 >= 0.85;
      return {
        passed: ok,
        progress: clamp(Math.round((f1 / 0.85) * 100), 0, ok ? 100 : 95),
        currentReadout: `F₁=${f1.toFixed(3)} (d'=${sep.toFixed(1)})`,
      };
    },
  },

  // =========================================================================
  // LAB 16: t-SNE vs UMAP Manifolds
  // =========================================================================
  {
    id: 'c16_unwrap_swiss',
    labId: 16,
    title: 'Unroll the 3D Swiss Roll',
    difficulty: 'Beginner',
    objective: 'Run the Swiss Roll manifold optimization past 250 steps with Perplexity between 12 and 28.',
    hint: 'Select "Swiss Roll (3D)", set Perplexity ≈ 15–20, and let t-SNE & UMAP iterate past step 250.',
    targetLabel: 'Swiss Roll Step ≥ 250',
    evaluate: (m) => {
      const ds = str(m, 'dataset', '');
      const perp = num(m, 'perplexity', 15);
      const st = num(m, 'step', 0);
      const ok = ds === 'swiss' && perp >= 12 && perp <= 28 && st >= 250;
      return {
        passed: ok,
        progress: ds === 'swiss' ? clamp(Math.round((st / 250) * 100), 0, 100) : 0,
        currentReadout: `${ds}: step=${st}/450, perp=${perp}`,
      };
    },
  },
  {
    id: 'c16_rings_topology',
    labId: 16,
    title: 'Separate Concentric Rings Topology',
    difficulty: 'Intermediate',
    objective: 'On Concentric Rings, compare tight local UMAP n_neighbors ≤ 8 with Perplexity ≥ 20 past step 200.',
    hint: 'Choose "Concentric Rings", set n_neighbors ≤ 8, Perplexity ≥ 20, and let it run to step 200.',
    targetLabel: 'Rings, nn≤8, perp≥20, step≥200',
    evaluate: (m) => {
      const ds = str(m, 'dataset', '');
      const nn = num(m, 'nNeighbors', 10);
      const perp = num(m, 'perplexity', 15);
      const st = num(m, 'step', 0);
      const ok = ds === 'rings' && nn <= 8 && perp >= 20 && st >= 200;
      return {
        passed: ok,
        progress: ds === 'rings' ? clamp(Math.round((st / 200) * 70 + (nn <= 8 ? 15 : 0) + (perp >= 20 ? 15 : 0)), 0, 100) : 0,
        currentReadout: `${ds}: nn=${nn}, perp=${perp}, step=${st}`,
      };
    },
  },

  // =========================================================================
  // LAB 17: CNN Filter Studio
  // =========================================================================
  {
    id: 'c17_spatial_halving',
    labId: 17,
    title: 'Exact Spatial Tensor Downsampling',
    difficulty: 'Beginner',
    objective: 'Configure Stride, Padding, and Pooling so the final Output Tensor shrinks to exactly 4×4×1.',
    hint: 'Try Stride = 2, Padding = 1 (gives 8×8 Feature Map), and Max or Avg 2×2 Pooling (gives 4×4)!',
    targetLabel: 'Output Tensor = 4×4×1',
    evaluate: (m) => {
      const ps = num(m, 'poolSize', 16);
      const ok = ps === 4;
      return {
        passed: ok,
        progress: ok ? 100 : clamp(Math.round((4 / Math.max(ps, 4)) * 80), 15, 85),
        currentReadout: `Output = ${ps}×${ps}×1`,
      };
    },
  },
  {
    id: 'c17_edge_detector',
    labId: 17,
    title: 'Strong Edge Response with Laplacian/Sobel',
    difficulty: 'Intermediate',
    objective: 'Using Laplacian or Sobel X with ReLU enabled, produce a Feature Map peak activation ≥ 3.0.',
    hint: 'On Digit 7 or Checkerboard, Sobel X (max up to 4.0) or Laplacian (up to 4.0) triggers sharp edge peaks.',
    targetLabel: 'ReLU Edge Peak ≥ 3.0',
    evaluate: (m) => {
      const k = str(m, 'kernelId', '');
      const relu = bool(m, 'useRelu', false);
      const maxF = num(m, 'maxFeatureVal', 0);
      const ok = (k === 'sobel_x' || k === 'sobel_y' || k === 'laplacian') && relu && maxF >= 3.0;
      return {
        passed: ok,
        progress: relu ? clamp(Math.round((maxF / 3.0) * 100), 0, ok ? 100 : 95) : 10,
        currentReadout: `${k}: max=${maxF.toFixed(2)}, ReLU=${relu ? 'On' : 'Off'}`,
      };
    },
  },

  // =========================================================================
  // LAB 18: Transformer Self-Attention
  // =========================================================================
  {
    id: 'c18_sharpen_attention',
    labId: 18,
    title: 'Focus >70% Attention onto Antecedent Token',
    difficulty: 'Intermediate',
    objective: 'In Bidirectional Head 1 on an ambiguity sentence, adjust Temperature τ so the selected token focuses >70% weight onto a single key token.',
    hint: 'Click token "it", select Head 1 + Bidirectional (BERT), and lower Temperature τ to ~0.4–0.6.',
    targetLabel: 'Max Attn Weight > 70%',
    evaluate: (m) => {
      const head = num(m, 'head', 1);
      const causal = bool(m, 'causalMask', false);
      const maxW = num(m, 'maxWeight', 0) * 100;
      const ok = head === 1 && !causal && maxW > 70;
      return {
        passed: ok,
        progress: head === 1 && !causal ? clamp(Math.round((maxW / 70) * 100), 0, 100) : 15,
        currentReadout: `H${head}${causal ? ' (Causal)' : ''}: max=${maxW.toFixed(1)}%`,
      };
    },
  },
  {
    id: 'c18_causal_entropy',
    labId: 18,
    title: 'Compare Causal GPT Masking & High Entropy',
    difficulty: 'Beginner',
    objective: 'Enable Causal Mask (GPT) and raise Softmax Temperature τ ≥ 2.0 so attention spreads smoothly (Entropy ≥ 1.2 nats).',
    hint: 'Click "Causal Mask (GPT)" and drag Temperature τ up above 2.0.',
    targetLabel: 'Causal & Entropy ≥ 1.20',
    evaluate: (m) => {
      const causal = bool(m, 'causalMask', false);
      const ent = num(m, 'entropy', 0);
      const ok = causal && ent >= 1.2;
      return {
        passed: ok,
        progress: causal ? clamp(Math.round((ent / 1.2) * 100), 0, 100) : 10,
        currentReadout: `${causal ? 'Causal' : 'Bidir'}: H=${ent.toFixed(2)} nats`,
      };
    },
  },

  // =========================================================================
  // LAB 19: Diffusion Generative Lab
  // =========================================================================
  {
    id: 'c19_reverse_denoise',
    labId: 19,
    title: 'Crystallize Pure Noise via Reverse Diffusion',
    difficulty: 'Beginner',
    objective: 'In Reverse (x_T → x₀) mode on Spiral or Two Moons, let the score field denoise particles down to t ≤ 2 (Signal ≥ 0.99).',
    hint: 'Select "Reverse (x_T → x₀)", click Respawn, and let the particle ODE reach t = 0.',
    targetLabel: 'Reverse t ≤ 2 (Signal ≥ 0.99)',
    evaluate: (m) => {
      const dir = str(m, 'direction', '');
      const t = num(m, 'stepT', 50);
      const sig = num(m, 'signalLevel', 0);
      const ok = dir === 'reverse' && t <= 2 && sig >= 0.99;
      return {
        passed: ok,
        progress: dir === 'reverse' ? clamp(Math.round(((50 - t) / 48) * 100), 0, 100) : 0,
        currentReadout: `${dir}: t=${t}/50, √ᾱ=${sig.toFixed(3)}`,
      };
    },
  },
  {
    id: 'c19_noise_crossover',
    labId: 19,
    title: 'Inspect the Mid-Schedule Noise Crossover',
    difficulty: 'Intermediate',
    objective: 'Scrub Diffusion Timestep t so Signal √ᾱₜ and Noise √(1-ᾱₜ) are balanced within ±0.08 of each other.',
    hint: 'Pause simulation and scrub Timestep t near t = 24–26 where √ᾱₜ ≈ √(1-ᾱₜ) ≈ 0.71.',
    targetLabel: '|Signal - Noise| ≤ 0.08',
    evaluate: (m) => {
      const sig = num(m, 'signalLevel', 0);
      const noi = num(m, 'noiseLevel', 1);
      const diff = Math.abs(sig - noi);
      const ok = diff <= 0.08;
      return {
        passed: ok,
        progress: ok ? 100 : clamp(Math.round((1 - Math.min(1, diff)) * 100), 0, 94),
        currentReadout: `Signal=${sig.toFixed(2)}, Noise=${noi.toFixed(2)}`,
      };
    },
  },

  // =========================================================================
  // LAB 20: RL & Q-Learning Gridworld
  // =========================================================================
  {
    id: 'c20_qlearning_goal',
    labId: 20,
    title: 'Train an Optimal Policy to the +10 Goal',
    difficulty: 'Beginner',
    objective: 'In Q-Learning mode, train for ≥ 15 episodes until the greedy policy reaches the +10 Goal with Last Return > 5.0.',
    hint: 'Keep ε around 0.15–0.25, α = 0.25, and let the cyan agent complete 15+ episodes.',
    targetLabel: 'Episodes≥15, Policy→Goal, Return>5',
    evaluate: (m) => {
      const algo = str(m, 'algo', '');
      const ep = num(m, 'episodes', 0);
      const ret = num(m, 'lastReturn', 0);
      const reaches = bool(m, 'policyReachesGoal', false);
      const ok = algo === 'qlearning' && ep >= 15 && reaches && ret > 5.0;
      return {
        passed: ok,
        progress: algo === 'qlearning' ? clamp(Math.round((Math.min(ep, 15) / 15) * 40 + (reaches ? 35 : 0) + clamp(ret / 10, 0, 1) * 25), 0, ok ? 100 : 95) : 10,
        currentReadout: `Ep=${ep}, Ret=${ret.toFixed(1)}, π*→Goal=${reaches ? 'Yes' : 'No'}`,
      };
    },
  },
  {
    id: 'c20_stochastic_detour',
    labId: 20,
    title: 'Solve a Stochastic Cliff with Value Iteration',
    difficulty: 'Intermediate',
    objective: 'Add at least 2 Hazard (-10) pits, set Stochastic Slip ≥ 20%, and converge Value Iteration (≥ 20 sweeps) with a valid policy to Goal.',
    hint: 'Paint extra -10 Pits along a corridor, slide Slip ≥ 20%, and switch to Value Iteration.',
    targetLabel: 'Slip≥20%, Pits≥2, VI Sweeps≥20, π*→Goal',
    evaluate: (m) => {
      const algo = str(m, 'algo', '');
      const slip = num(m, 'slip', 0);
      const pits = num(m, 'hazardCount', 0);
      const sweeps = num(m, 'episodes', 0);
      const reaches = bool(m, 'policyReachesGoal', false);
      const ok = algo === 'value_iter' && slip >= 0.2 && pits >= 2 && sweeps >= 20 && reaches;
      return {
        passed: ok,
        progress: algo === 'value_iter' ? clamp(Math.round((slip >= 0.2 ? 25 : 0) + (pits >= 2 ? 25 : 0) + (Math.min(sweeps, 20) / 20) * 25 + (reaches ? 25 : 0)), 0, 100) : 10,
        currentReadout: `${algo}: slip=${(slip * 100).toFixed(0)}%, pits=${pits}, sweeps=${sweeps}`,
      };
    },
  },
];

export const LEARNING_PATHS: LearningPath[] = [
  {
    id: 'math-foundations',
    title: 'Foundations of Math for AI',
    badge: 'Track 1 • Core Math',
    description:
      'Master calculus, linear transformations, complex conformal maps, Taylor series, probability, and PCA projections.',
    estimatedMinutes: 35,
    labIds: [1, 3, 13, 14, 10, 6],
  },
  {
    id: 'classical-ml',
    title: 'Classical Machine Learning Mastery',
    badge: 'Track 2 • ML Core',
    description:
      'Build rock-solid intuition for gradient descent, generalization, clustering, ensembles, SVM margins, ROC metrics, and manifolds.',
    estimatedMinutes: 45,
    labIds: [2, 4, 7, 5, 8, 9, 15, 16],
  },
  {
    id: 'dl-genai',
    title: 'Deep Learning & Modern GenAI',
    badge: 'Track 3 • Neural & GenAI',
    description:
      'Trace optimization dynamics, vanishing gradients, CNN convolutions, Transformer self-attention, and score-based diffusion.',
    estimatedMinutes: 35,
    labIds: [2, 11, 17, 18, 19],
  },
  {
    id: 'gate-da-rapid',
    title: 'AI Search, Decision Making & GATE DA Rapid Track',
    badge: 'Track 4 • Exam & AI',
    description:
      'Targeted high-yield review of PCA, Trees, SVMs, Probability/Bayes, A*/Alpha-Beta Search, ROC Metrics, and MDP Q-Learning.',
    estimatedMinutes: 40,
    labIds: [6, 8, 9, 10, 12, 15, 20],
  },
];
