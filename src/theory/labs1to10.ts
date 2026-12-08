import type { LabTheory } from './types';
import type { TabId } from '../utils/urlState';

export const LABS_1_TO_10_THEORY: Partial<Record<TabId, LabTheory>> = {
  graph: {
    id: 'graph',
    title: '1. Universal Equation & Multi-Mode Graph Studio',
    category: 'Calculus & Signals',
    subtitle: 'Analytical Geometry, Numerical Calculus, ODE Phase Portraits & Fourier Synthesis',
    intuition: [
      'A mathematical function is a geometric object: explicit curves trace heights y = f(x), while implicit equations F(x, y) = 0 carve out zero-level contours in 2D space.',
      'Local linear behavior is captured by the tangent slope f\'(x) and normal vector (-f\'(x), 1), while global accumulation is measured by the signed area under the curve.',
      'Vector fields (P(x, y), Q(x, y)) assign a velocity arrow to every point in the plane, revealing equilibrium sinks, sources, and limit cycles in differential equations.',
      'Any periodic waveform can be decomposed into a weighted sum of orthogonal sine and cosine harmonics via Fourier analysis.',
    ],
    formulations: [
      {
        heading: 'Central-Difference Derivative & Normal Vector',
        latex: "f'(x) \\approx \\frac{f(x+h) - f(x-h)}{2h}, \\qquad \\vec{n}(x) = \\frac{(-f'(x),\\, 1)}{\\sqrt{1 + f'(x)^2}}",
        explanation:
          'Symmetric central differences cancel the O(h) error term in the Taylor expansion, yielding O(h²) accuracy for tangent lines and unit normals.',
        symbols: [
          { symbol: 'h', meaning: 'Small step perturbation (10⁻⁵)' },
          { symbol: 'f\'(x)', meaning: 'Instantaneous rate of change (tangent slope)' },
          { symbol: '\\vec{n}(x)', meaning: 'Unit normal vector perpendicular to the curve' },
        ],
      },
      {
        heading: "Simpson's 1/3 Rule for Definite Integrals",
        latex: '\\int_a^b f(x)\\,dx \\approx \\frac{h}{3}\\Big[f(x_0) + 4\\sum_{i\\text{ odd}} f(x_i) + 2\\sum_{i\\text{ even}} f(x_i) + f(x_n)\\Big]',
        explanation:
          'Approximates f(x) piecewise with quadratic parabolas across even subintervals h = (b - a)/n, achieving O(h⁴) global convergence.',
        symbols: [
          { symbol: '[a, b]', meaning: 'Draggable lower and upper integration bounds' },
          { symbol: 'n', meaning: 'Even number of subintervals' },
        ],
      },
      {
        heading: 'Fourier Series Decomposition',
        latex: 'f(x) = \\frac{a_0}{2} + \\sum_{n=1}^{N} \\big(a_n \\cos(nx) + b_n \\sin(nx)\\big)',
        explanation:
          'Represents periodic signals as rotating phasor epicycles whose radii decay as 1/n (square/sawtooth) or 1/n² (triangle).',
        symbols: [
          { symbol: 'N', meaning: 'Number of harmonics summed' },
          { symbol: 'a_n, b_n', meaning: 'Fourier cosine and sine amplitudes at frequency n' },
        ],
      },
    ],
    algorithm: {
      steps: [
        'Tokenize the expression into numbers, identifiers, operators, and implicit multiplication (*).',
        'Parse tokens via recursive descent into an Abstract Syntax Tree (AST) respecting operator precedence (^ right-associative).',
        'Detect free parameters outside coordinate variables and bind them to interactive sliders.',
        'Evaluate the AST per pixel/grid cell, breaking lines cleanly on NaN or vertical asymptote jumps.',
      ],
      timeComplexity: 'O(P) per frame for explicit/parametric curves; O(G²) cached offscreen for Marching Squares & 2D contours.',
      spaceComplexity: 'O(G²) offscreen pixel buffer + O(AST nodes) memory.',
      assumptions: [
        'Functions are real-valued on the plotted domain; out-of-domain operations return NaN.',
        'Numerical derivatives assume local smoothness around x.',
      ],
    },
    experiments: [
      {
        prompt: 'Load "Damped Cosine Envelope", drag the amber integral bounds [a, b], and toggle Osc on parameter w.',
        expectedObservation: 'The shaded area and Simpson integral value update live while the tangent/normal vectors track the oscillating wave.',
        actionLabel: 'Try in Canvas',
      },
      {
        prompt: 'Switch to Fourier mode with Square wave and increase Harmonics N from 1 to 50.',
        expectedObservation: 'The sharp corners sharpen as epicycles accumulate, leaving the classic ~9% Gibbs phenomenon overshoot at discontinuities.',
        actionLabel: 'Try in Canvas',
      },
    ],
    pitfalls: [
      {
        title: 'Asymptote Vertical Artifacts',
        detail: 'Naively connecting points across tan(x) or 1/x creates false vertical lines; pen-up breaks on large y-jumps or NaN are essential.',
      },
      {
        title: 'Gibbs Phenomenon',
        detail: 'Truncating a Fourier series at a jump discontinuity never eliminates the ~9% overshoot—it only squeezes it closer to the jump.',
      },
    ],
  },

  optimizer: {
    id: 'optimizer',
    title: '2. 2D Optimization & Gradient Descent Race',
    category: 'Core Machine Learning',
    subtitle: 'First-Order Dynamics, Momentum, Adaptive Preconditioning & Loss Geometry',
    intuition: [
      'Gradient descent rolls downhill along the steepest local slope -∇f(x), but narrow ravines cause vanilla SGD to zig-zag violently across steep walls.',
      'Momentum and Nesterov (NAG) accumulate velocity along consistent directions, damping transverse oscillations and punching through flat saddle points.',
      'Adaptive optimizers (AdaGrad, RMSprop, Adam) rescale each coordinate by its historical gradient magnitude, acting like a diagonal preconditioner.',
      'Real neural network loss landscapes are dominated by saddle points and ill-conditioned valleys rather than isolated local minima.',
    ],
    formulations: [
      {
        heading: 'Momentum & Nesterov Accelerated Gradient (NAG)',
        latex: 'v_t = \\beta v_{t-1} - \\alpha \\nabla f(\\theta_{t-1} + \\beta v_{t-1}), \\qquad \\theta_t = \\theta_{t-1} + v_t',
        explanation:
          'NAG evaluates the gradient at the lookahead position θ + βv, applying a corrective braking force before overshooting curved valleys.',
        symbols: [
          { symbol: '\\alpha', meaning: 'Learning rate (step size)' },
          { symbol: '\\beta', meaning: 'Momentum decay factor (typically 0.9)' },
          { symbol: 'v_t', meaning: 'Exponentially weighted velocity vector' },
        ],
      },
      {
        heading: 'Adam (Adaptive Moment Estimation)',
        latex: '\\hat{m}_t = \\frac{m_t}{1 - \\beta_1^t}, \\quad \\hat{v}_t = \\frac{v_t}{1 - \\beta_2^t}, \\quad \\theta_t = \\theta_{t-1} - \\frac{\\alpha}{\\sqrt{\\hat{v}_t} + \\epsilon}\\hat{m}_t',
        explanation:
          'Combines momentum (first moment m_t) with RMSprop scaling (second raw moment v_t) plus zero-initialization bias correction.',
        symbols: [
          { symbol: '\\hat{m}_t, \\hat{v}_t', meaning: 'Bias-corrected 1st and 2nd gradient moments' },
          { symbol: '\\epsilon', meaning: 'Numerical stability constant (10⁻⁸)' },
        ],
      },
    ],
    algorithm: {
      steps: [
        'Initialize all 6 optimizers at the exact same starting point (x₀, y₀).',
        'At each step, compute the surface gradient ∇f(x, y) (plus optional Gaussian noise σ).',
        'Update each optimizer\'s velocity/accumulator state and step parameters θ.',
        'Clamp magnitudes via safeMath; if any solver exceeds bounds or becomes NaN, halt only that solver with a divergence alert.',
      ],
      timeComplexity: 'O(1) per optimizer per step.',
      spaceComplexity: 'O(T) for storing trajectory trails of length T.',
      assumptions: [
        'Loss surface is piecewise differentiable almost everywhere.',
        'Fixed learning rate α without external cosine/step decay.',
      ],
    },
    experiments: [
      {
        prompt: 'Select "Ill-Conditioned Ravine" and watch Vanilla SGD vs. Momentum vs. Adam.',
        expectedObservation: 'SGD bounces across the steep y-walls, while Adam normalizes the x/y curvature and glides directly toward (0, 0).',
        actionLabel: 'Try in Canvas',
      },
      {
        prompt: 'Select "Saddle Point" and drag the white START circle near (-1.8, 0.05) with α = 0.03.',
        expectedObservation: 'Solvers with momentum or adaptive scaling escape the unstable saddle ridge much faster than slow-moving vanilla steps.',
        actionLabel: 'Try in Canvas',
      },
    ],
    pitfalls: [
      {
        title: 'Learning Rate Explosion',
        detail: 'When α > 2 / L (where L is the largest Hessian eigenvalue), gradient descent diverges exponentially along the steepest curvature direction.',
      },
      {
        title: 'AdaGrad Premature Stopping',
        detail: 'AdaGrad sums all squared gradients monotonically from t=0, which can shrink its effective learning rate to near-zero before reaching a minimum.',
      },
    ],
  },

  linalg: {
    id: 'linalg',
    title: '3. Linear Algebra, Matrix & Eigen-Space Lab',
    category: 'Linear Algebra',
    subtitle: 'Basis Transformations, Signed Determinant, Eigendecomposition & SVD',
    intuition: [
      'A 2×2 matrix A is completely defined by where it sends the two standard basis vectors î = (1, 0) and ĵ = (0, 1).',
      'The determinant det(A) measures the signed area scaling factor of the unit square; negative determinants indicate a mirror flip of space.',
      'Eigenvectors are special directions that only get stretched or flipped (Av = λv) without rotating off their span line.',
      'Every matrix—even non-square or singular—decomposes via SVD (UΣVᵀ) into a rotation, an orthogonal stretch of the unit circle into an ellipse, and another rotation.',
    ],
    formulations: [
      {
        heading: 'Matrix Action & Signed Determinant',
        latex: 'A = \\begin{bmatrix} a & b \\\\ c & d \\end{bmatrix}, \\qquad \\det(A) = ad - bc',
        explanation:
          'Columns [a, c]ᵀ and [b, d]ᵀ are the transformed basis vectors Aî and Aĵ. When det(A) = 0, space collapses onto a 1D line or 0D point.',
        symbols: [
          { symbol: '(a, c)', meaning: 'Transformed cyan basis vector Aî' },
          { symbol: '(b, d)', meaning: 'Transformed emerald basis vector Aĵ' },
          { symbol: '\\det(A)', meaning: 'Signed area of the unit parallelogram' },
        ],
      },
      {
        heading: 'Characteristic Polynomial & Eigenvalues',
        latex: '\\det(A - \\lambda I) = \\lambda^2 - \\text{tr}(A)\\lambda + \\det(A) = 0 \\implies \\lambda = \\frac{\\text{tr}(A) \\pm \\sqrt{\\text{tr}(A)^2 - 4\\det(A)}}{2}',
        explanation:
          'When the discriminant tr(A)² - 4det(A) < 0, eigenvalues form a complex conjugate pair α ± βi corresponding to rotational/spiral dynamics.',
        symbols: [
          { symbol: '\\text{tr}(A)', meaning: 'Trace a + d (sum of eigenvalues)' },
          { symbol: '\\lambda_1, \\lambda_2', meaning: 'Eigenvalues (scaling factors along eigenvectors)' },
        ],
      },
      {
        heading: 'Singular Value Decomposition (SVD)',
        latex: 'A = U \\Sigma V^T, \\qquad \\sigma_i = \\sqrt{\\lambda_i(A^T A)}',
        explanation:
          'Maps the unit circle onto an ellipse whose semi-axes have lengths σ₁, σ₂ aligned with left singular vectors u₁, u₂.',
        symbols: [
          { symbol: '\\sigma_1, \\sigma_2', meaning: 'Non-negative singular values (ellipse radii)' },
          { symbol: '\\kappa = \\sigma_1 / \\sigma_2', meaning: 'Condition number measuring anisotropy' },
        ],
      },
    ],
    algorithm: {
      steps: [
        'Interpolate matrix entries smoothly toward target matrix A(t) = (1 - t)I + tA.',
        'Compute determinant, trace, and quadratic characteristic roots for eigenvalues.',
        'Solve (A - λI)v = 0 for real eigenvectors; flag complex conjugates when discriminant < 0.',
        'Eigendecompose symmetric AᵀA to extract exact 2×2 singular values σ₁, σ₂ and orthogonal U, V.',
      ],
      timeComplexity: 'O(1) closed-form analytical 2×2 spectral decomposition.',
      spaceComplexity: 'O(1).',
      assumptions: [
        '2D real linear transformations R² → R².',
      ],
    },
    experiments: [
      {
        prompt: 'Drag î and ĵ until they lie on the same line through the origin.',
        expectedObservation: 'det(A) drops to 0, the SVD ellipse flattens into a 1D segment (σ₂ = 0), and the Singular Matrix warning appears.',
        actionLabel: 'Try in Canvas',
      },
      {
        prompt: 'Click "Rotate 45°" or "Spiral" preset.',
        expectedObservation: 'Real eigenvector span lines disappear and the Complex Conjugate Eigenvalues indicator activates.',
        actionLabel: 'Try in Canvas',
      },
    ],
    pitfalls: [
      {
        title: 'Confusing Eigenvalues with Singular Values',
        detail: 'Eigenvalues can be negative or complex and only exist for square matrices; singular values σᵢ are always real and ≥ 0.',
      },
      {
        title: 'Row vs. Column Convention',
        detail: 'In standard Ax multiplication, the columns of A—not the rows—are the transformed basis vectors î and ĵ.',
      },
    ],
  },

  classification: {
    id: 'classification',
    title: '4. ML Classification, Kernels & Overfitting Sandbox',
    category: 'Core Machine Learning',
    subtitle: 'Decision Boundaries, Kernel Trick, Neural Backpropagation & Generalization Gap',
    intuition: [
      'A classifier partitions 2D feature space into probability regions P(y = 1 | x), with the P = 0.5 contour acting as the decision boundary.',
      'k-NN makes non-parametric local votes: k=1 memorizes every noisy point (high variance), while large k oversmooths boundaries (high bias).',
      'Kernel methods implicitly lift data into high-dimensional spaces using similarity functions like RBF K(x, z) = exp(-γ‖x - z‖²).',
      'Holding out a 20% validation set (hollow rings) exposes overfitting whenever training accuracy keeps climbing while validation accuracy stagnates or drops.',
    ],
    formulations: [
      {
        heading: 'Binary Cross-Entropy & Sigmoid Log-Odds',
        latex: '\\hat{y} = \\sigma(z) = \\frac{1}{1 + e^{-z}}, \\qquad \\mathcal{L}_{\\text{BCE}} = -\\frac{1}{N}\\sum_{i=1}^N \\big[y_i \\ln \\hat{y}_i + (1 - y_i)\\ln(1 - \\hat{y}_i)\\big] + \\frac{\\lambda}{2}\\|W\\|_2^2',
        explanation:
          'Penalizes confident wrong predictions logarithmically while L₂ weight decay λ shrinks large weights to smooth the decision boundary.',
        symbols: [
          { symbol: '\\hat{y}', meaning: 'Predicted probability P(y = 1 | x)' },
          { symbol: '\\lambda', meaning: 'L₂ regularization strength' },
        ],
      },
      {
        heading: 'RBF Kernel Similarity',
        latex: 'K_{\\text{RBF}}(x, x_i) = \\exp\\big(-\\gamma \\|x - x_i\\|_2^2\\big)',
        explanation:
          'Measures localized similarity around support points; large γ creates tight islands around training points, risking overfitting.',
        symbols: [
          { symbol: '\\gamma', meaning: 'Inverse kernel bandwidth' },
          { symbol: '\\alpha_i', meaning: 'Dual weight (nonzero for support points)' },
        ],
      },
    ],
    algorithm: {
      steps: [
        'Split points deterministically into 80% Train (solid) and 20% Validation (hollow rings).',
        'Evaluate k-NN distance votes, dual Kernel hinge updates, or 2-layer MLP forward/backward passes.',
        'Render the offscreen probability heatmap and extract the P = 0.5 boundary via Marching Squares.',
        'Trigger Overfitting Alert whenever Train Acc - Val Acc > 15%.',
      ],
      timeComplexity: 'O(N) per query for k-NN/Kernel; O(N·H) per MLP epoch.',
      spaceComplexity: 'O(N + H) model parameters + O(W·H) offscreen heatmap.',
      assumptions: [
        'Training and validation points are drawn i.i.d. from the same distribution.',
      ],
    },
    experiments: [
      {
        prompt: 'Select "Linear+Out" dataset, switch to k-NN with k = 1, and increase Noise.',
        expectedObservation: 'k = 1 carves jagged islands around outliers, causing high Train Acc but lower Val Acc.',
        actionLabel: 'Try in Canvas',
      },
      {
        prompt: 'Switch to 2-Layer MLP on "Spiral", set Hidden = 14, L₂ = 0, and LR = 0.75.',
        expectedObservation: 'Observe either rapid overfitting or the Divergence Guard pausing training if LR is too extreme.',
        actionLabel: 'Try in Canvas',
      },
    ],
    pitfalls: [
      {
        title: 'Optimizing Only Training Accuracy',
        detail: 'A sufficiently flexible model can achieve 100% training accuracy on pure noise; only held-out validation metrics measure generalization.',
      },
      {
        title: 'Unscaled Features in k-NN / RBF',
        detail: 'Euclidean distance and RBF kernels are sensitive to feature scaling; one large-scale axis can dominate similarity.',
      },
    ],
  },

  clustering: {
    id: 'clustering',
    title: '5. Clustering Lab (K-Means & Gaussian Mixture Models)',
    category: 'Core Machine Learning',
    subtitle: "Hard Voronoi Partitions (Lloyd's Algorithm) vs. Soft Expectation-Maximization",
    intuition: [
      'K-Means partitions space into flat Voronoi cells by assigning every point to its nearest centroid, implicitly assuming spherical, equal-variance clusters.',
      'Gaussian Mixture Models (GMM) model each cluster as a full elliptical Gaussian with its own covariance matrix Σ_k and mixing weight π_k.',
      'Instead of hard 0/1 assignments, GMM computes soft responsibility probabilities γ_ik so overlapping points blend smoothly between clusters.',
      'The Elbow Curve plots Inertia (within-cluster SSE) across K = 1…7 to help spot diminishing returns when choosing K.',
    ],
    formulations: [
      {
        heading: 'K-Means Objective (Inertia / Within-Cluster SSE)',
        latex: 'J = \\sum_{k=1}^{K} \\sum_{x_i \\in C_k} \\|x_i - \\mu_k\\|_2^2',
        explanation:
          "Lloyd's algorithm alternates between assigning points to nearest μ_k (E-step) and recomputing cluster means (M-step), monotonically decreasing J.",
        symbols: [
          { symbol: '\\mu_k', meaning: 'Centroid of cluster k' },
          { symbol: 'C_k', meaning: 'Voronoi cell of points assigned to cluster k' },
        ],
      },
      {
        heading: 'GMM Expectation-Maximization (E-Step & M-Step)',
        latex: '\\gamma_{ik} = \\frac{\\pi_k \\mathcal{N}(x_i \\mid \\mu_k, \\Sigma_k)}{\\sum_{j=1}^K \\pi_j \\mathcal{N}(x_i \\mid \\mu_j, \\Sigma_j)}, \\qquad \\Sigma_k = \\frac{1}{N_k}\\sum_{i=1}^N \\gamma_{ik}(x_i - \\mu_k)(x_i - \\mu_k)^T',
        explanation:
          'E-step computes posterior responsibilities γ_ik; M-step updates means μ_k, covariances Σ_k, and priors π_k weighted by N_k = Σ_i γ_ik.',
        symbols: [
          { symbol: '\\gamma_{ik}', meaning: 'Soft responsibility of component k for point i' },
          { symbol: '\\Sigma_k', meaning: '2×2 covariance matrix (1σ / 2σ ellipses)' },
        ],
      },
    ],
    algorithm: {
      steps: [
        'Initialize K centroids/components across the point cloud.',
        'E-Phase: assign hard Voronoi labels (K-Means) or compute soft responsibilities γ_ik (GMM).',
        'M-Phase: move means to weighted averages and update regularized covariance matrices Σ_k + εI.',
        'Repeat until centroid shift Δ < 10⁻⁴.',
      ],
      timeComplexity: 'O(N·K) per E/M iteration.',
      spaceComplexity: 'O(N·K) for responsibility matrix.',
      assumptions: [
        'K-Means assumes isotropic, equal-sized convex clusters.',
        'GMM assumes data is generated from a mixture of K multivariate Gaussians.',
      ],
    },
    experiments: [
      {
        prompt: 'Select "Anisotropic" dataset with K = 3 and compare K-Means vs. GMM (click Auto-Converge).',
        expectedObservation: 'K-Means slices diagonally through stretched clusters due to Euclidean distance, while GMM aligns 1σ/2σ ellipses along them.',
        actionLabel: 'Try in Canvas',
      },
      {
        prompt: 'Drag a centroid manually to another region and click Step E-Phase then Step M-Phase.',
        expectedObservation: 'Watch points immediately re-color in the E-phase and the centroid snap to the new weighted center in the M-phase.',
        actionLabel: 'Try in Canvas',
      },
    ],
    pitfalls: [
      {
        title: 'Local Minima Sensitivity',
        detail: 'Both K-Means and EM are non-convex; poor initial centroid placement can trap them in suboptimal partitions.',
      },
      {
        title: 'Covariance Singularity in GMM',
        detail: 'If a Gaussian component collapses onto a single point, det(Σ_k) → 0 and likelihood → ∞; adding a small diagonal floor εI prevents crashes.',
      },
    ],
  },

  pca: {
    id: 'pca',
    title: '6. Dimensionality Reduction (PCA & Variance Projection)',
    category: 'Linear Algebra',
    subtitle: 'Covariance Eigenvectors, Orthogonal 1D Subspaces & Reconstruction Error',
    intuition: [
      'Principal Component Analysis (PCA) finds the orthogonal coordinate axes along which the centered data varies the most.',
      'PC₁ points in the direction of maximum variance; PC₂ is strictly perpendicular to PC₁ and captures the remaining variance.',
      'Projecting 2D points orthogonally onto PC₁ compresses 2D data into 1D while minimizing the sum of squared reconstruction error distances.',
      'Because PCA only relies on linear covariance, it preserves global linear spread but cannot unwrap curved nonlinear manifolds.',
    ],
    formulations: [
      {
        heading: 'Sample Covariance Matrix & Spectral Decomposition',
        latex: '\\Sigma = \\frac{1}{n - 1} X_c^T X_c = V \\Lambda V^T, \\qquad \\Sigma v_k = \\lambda_k v_k',
        explanation:
          'Since Σ is symmetric positive semi-definite, its eigenvectors v₁, v₂ are orthogonal and eigenvalues λ₁ ≥ λ₂ ≥ 0 equal the variance along each PC.',
        symbols: [
          { symbol: 'X_c', meaning: 'Mean-centered data matrix (xᵢ - μ)' },
          { symbol: '\\lambda_k', meaning: 'Variance captured along Principal Component k' },
        ],
      },
      {
        heading: 'Explained Variance Ratio & 1D Reconstruction MSE',
        latex: '\\text{VarRatio}_1 = \\frac{\\lambda_1}{\\lambda_1 + \\lambda_2}, \\qquad \\text{MSE}_{1\\text{D}} = \\frac{1}{n}\\sum_{i=1}^n \\big((x_i - \\mu)\\cdot v_2\\big)^2',
        explanation:
          'Minimizing orthogonal projection residuals onto PC₁ is mathematically equivalent to maximizing the variance of the projected scores.',
        symbols: [
          { symbol: 'v_1, v_2', meaning: 'Unit eigenvectors PC₁ and PC₂' },
          { symbol: '\\text{MSE}_{1\\text{D}}', meaning: 'Average squared length of red error drop-lines' },
        ],
      },
    ],
    algorithm: {
      steps: [
        'Compute sample mean μ = (x̄, ȳ) and center all points.',
        'Compute the 2×2 sample covariance matrix Σ.',
        'Extract eigenvalues λ₁ ≥ λ₂ and orthonormal eigenvectors PC₁, PC₂.',
        'Project every point onto μ + ((p - μ)·v₁)v₁ to draw 1D projections and error segments.',
      ],
      timeComplexity: 'O(N) for 2D covariance computation + O(1) eigendecomposition.',
      spaceComplexity: 'O(N) for N scatter points.',
      assumptions: [
        'Linearity: important structure lies in a linear subspace.',
        'Large variance corresponds to signal rather than high-amplitude noise.',
      ],
    },
    experiments: [
      {
        prompt: 'Select "Positive Corr", enable Orthogonal Projections, and drag one point far perpendicular to PC₁.',
        expectedObservation: 'Notice how a single outlier pulls PC₁ toward itself, demonstrating PCA\'s sensitivity to squared-error outliers.',
        actionLabel: 'Try in Canvas',
      },
      {
        prompt: 'Slide Correlation ρ close to 0 (Isotropic Cloud).',
        expectedObservation: 'PC₁ and PC₂ variance explained approach 50% / 50%, making the 1D projection axis unstable.',
        actionLabel: 'Try in Canvas',
      },
    ],
    pitfalls: [
      {
        title: 'Forgetting to Center or Standardize',
        detail: 'PCA must subtract the mean first; if features have wildly different units (e.g. meters vs. millimeters), standardize to unit variance first.',
      },
      {
        title: 'Variance ≠ Class Separability',
        detail: 'PCA is unsupervised; the direction of largest variance is not guaranteed to be the best direction for separating labeled classes.',
      },
    ],
  },

  biasvar: {
    id: 'biasvar',
    title: '7. Bias-Variance Tradeoff & Regularization Lab',
    category: 'Core Machine Learning',
    subtitle: 'Polynomial Complexity, Ridge (L₂) vs. Lasso (L₁) & Bootstrap Ensembles',
    intuition: [
      'Simple models (low polynomial degree) cannot bend enough to match curved truth—this systematic error is Bias² (underfitting).',
      'Complex models (high degree d = 12..15) wiggle wildly to chase noisy samples—this sensitivity to training data is Variance (overfitting).',
      'Bootstrap Ensemble Mode resamples the dataset 15 times to make Variance directly visible as a glowing fan of diverging curves.',
      'Ridge (L₂) and Lasso (L₁) penalties tame high-degree variance by shrinking large polynomial coefficients toward zero.',
    ],
    formulations: [
      {
        heading: 'Bias-Variance Decomposition of Expected MSE',
        latex: '\\mathbb{E}\\big[(y - \\hat{f}(x))^2\\big] = \\underbrace{\\big(\\mathbb{E}[\\hat{f}(x)] - f(x)\\big)^2}_{\\text{Bias}^2} + \\underbrace{\\mathbb{E}\\big[(\\hat{f}(x) - \\mathbb{E}[\\hat{f}(x)])^2\\big]}_{\\text{Variance}} + \\sigma^2',
        explanation:
          'Total expected error splits into squared bias (average miss from truth), variance (spread across resampled datasets), and irreducible noise σ².',
        symbols: [
          { symbol: 'f(x)', meaning: 'True underlying noiseless function' },
          { symbol: '\\hat{f}(x)', meaning: 'Fitted polynomial model on a finite sample' },
          { symbol: '\\sigma^2', meaning: 'Irreducible observation noise variance' },
        ],
      },
      {
        heading: 'Ridge (L₂) vs. Lasso (L₁) Regularization',
        latex: '\\mathcal{L}_{\\text{Ridge}} = \\|Xw - y\\|_2^2 + \\lambda \\|w_{1:d}\\|_2^2, \\qquad \\mathcal{L}_{\\text{Lasso}} = \\|Xw - y\\|_2^2 + \\lambda \\|w_{1:d}\\|_1',
        explanation:
          'Ridge has a closed-form solution (XᵀX + λD)⁻¹Xᵀy that shrinks weights smoothly; Lasso uses soft-thresholding to drive weights to exact zero.',
        symbols: [
          { symbol: '\\lambda', meaning: 'Regularization penalty strength' },
          { symbol: 'd', meaning: 'Legendre polynomial degree (1…15)' },
        ],
      },
    ],
    algorithm: {
      steps: [
        'Evaluate orthonormal Legendre polynomial basis P₀(u)…P_d(u) on normalized domain u = x/2 to avoid Vandermonde ill-conditioning.',
        'Solve Ridge via Gaussian elimination with partial pivoting, or Lasso via Coordinate Descent soft-thresholding.',
        'Fit 15 deterministic bootstrap resamples to compute empirical Bias² and Variance across [-1.85, 1.85].',
      ],
      timeComplexity: 'O(N·d² + d³) for Ridge; O(I·N·d) for Lasso coordinate descent.',
      spaceComplexity: 'O(N·d + d²).',
      assumptions: [
        'Additive zero-mean homoscedastic noise around ground truth f(x).',
      ],
    },
    experiments: [
      {
        prompt: 'Set Degree d = 13, λ = 0, and enable Bootstrap Ensemble.',
        expectedObservation: 'The 15 amber bootstrap curves fan out dramatically near the edges while Variance shoots up.',
        actionLabel: 'Try in Canvas',
      },
      {
        prompt: 'Slowly raise λ from 0 to 0.25 with Ridge or Lasso.',
        expectedObservation: 'The bootstrap fan collapses smoothly and Total Expected MSE drops into the sweet-spot U-curve minimum.',
        actionLabel: 'Try in Canvas',
      },
    ],
    pitfalls: [
      {
        title: 'Regularizing the Intercept w₀',
        detail: 'Penalizing the constant bias term w₀ shifts predictions toward zero; standard Ridge/Lasso only penalize slopes w₁…w_d.',
      },
      {
        title: 'Raw Monomials at High Degree',
        detail: 'Fitting 1, x, x², …, x¹⁵ directly causes catastrophic floating-point ill-conditioning; orthogonal Legendre polynomials keep degree 15 stable.',
      },
    ],
  },

  trees: {
    id: 'trees',
    title: '8. Trees & Ensembles (CART, Random Forest & Boosting)',
    category: 'Core Machine Learning',
    subtitle: 'Axis-Aligned Impurity Splits, Bagging Variance Reduction & Sequential Residuals',
    intuition: [
      'A Decision Tree recursively slices feature space with axis-aligned thresholds (x ≤ t or y ≤ t) that maximize node purity.',
      'Deep trees can isolate single points (low bias, high variance), creating staircase boundaries.',
      'Random Forests train many deep trees on bootstrap resamples with random feature subsampling and average their votes to slash variance.',
      'Gradient Boosting trains shallow trees sequentially, where each new tree fits the remaining pseudo-residuals (errors) of the ensemble so far.',
    ],
    formulations: [
      {
        heading: 'Gini Impurity & Shannon Entropy',
        latex: 'G(p) = 2p(1 - p), \\qquad H(p) = -p\\log_2 p - (1 - p)\\log_2(1 - p)',
        explanation:
          'Both impurity measures equal 0 for pure nodes (p=0 or 1) and peak at p=0.5. Splits maximize weighted impurity reduction ΔI.',
        symbols: [
          { symbol: 'p', meaning: 'Fraction of Class 1 samples in the node' },
          { symbol: '\\Delta I', meaning: 'Information gain of candidate split' },
        ],
      },
      {
        heading: 'Gradient Boosting Log-Loss Residuals',
        latex: 'r_{im} = y_i - \\sigma\\big(F_{m-1}(x_i)\\big), \\qquad F_m(x) = F_{m-1}(x) + \\eta\\, h_m(x)',
        explanation:
          'Each weak regression tree h_m fits the negative gradient of binary cross-entropy, nudging log-odds F(x) toward true labels.',
        symbols: [
          { symbol: 'r_{im}', meaning: 'Pseudo-residual for point i at stage m' },
          { symbol: '\\eta', meaning: 'Boosting shrinkage / learning rate' },
        ],
      },
    ],
    algorithm: {
      steps: [
        'For each feature (x, y), sort points and scan candidate midpoints to maximize Gini/Entropy gain.',
        'Recurse until Max Depth is reached or node is pure.',
        'For Random Forest, build T trees on bootstrap subsets with random feature selection.',
        'For Gradient Boosting, iteratively fit shallow regression trees to residual errors y_i - p_i.',
      ],
      timeComplexity: 'O(N log N · D) per tree of depth D.',
      spaceComplexity: 'O(T · 2^D) tree nodes.',
      assumptions: [
        'Decision boundaries are well-approximated by axis-aligned rectangular regions.',
      ],
    },
    experiments: [
      {
        prompt: 'Select "XOR Quadrants" with Single Tree and increase Max Depth from 1 to 4.',
        expectedObservation: 'Depth 1 cannot solve XOR (50% acc), while Depth 2–3 cleanly carves the 4 quadrants.',
        actionLabel: 'Try in Canvas',
      },
      {
        prompt: 'Select "Two Moons" and compare Single Tree vs. Random Forest vs. Grad Boosting.',
        expectedObservation: 'Random Forest smooths noisy boundary edges, while Boosting builds a tight, stepped diagonal contour.',
        actionLabel: 'Try in Canvas',
      },
    ],
    pitfalls: [
      {
        title: 'Diagonal Boundaries Require Many Splits',
        detail: 'Because CART splits are perpendicular to axes, a simple 45° diagonal boundary requires a deep staircase of horizontal/vertical cuts.',
      },
      {
        title: 'Boosting Overfitting with Too Many Stages',
        detail: 'Unlike Random Forests (which rarely overfit by adding more trees), Gradient Boosting can overfit noisy labels if stages M or depth are too high.',
      },
    ],
  },

  svm: {
    id: 'svm',
    title: '9. SVM Margin Lab',
    category: 'Core Machine Learning',
    subtitle: 'Maximum Margin Hyperplane, Soft-Margin Slack Variables & KKT Support Vectors',
    intuition: [
      'Among infinitely many separating lines, Support Vector Machines pick the unique hyperplane that maximizes the street width (margin) between classes.',
      'Only the points touching or violating the margin gutters (Support Vectors, ringed in gold) determine the hyperplane; distant points have α_i = 0.',
      'Cost C controls the tradeoff between a wide margin and penalizing slack violations ξ_i.',
      'With the RBF kernel, linear separation in an infinite-dimensional space folds back into smooth nonlinear boundaries in 2D.',
    ],
    formulations: [
      {
        heading: 'Soft-Margin Primal & Margin Width',
        latex: '\\min_{w, b, \\xi} \\frac{1}{2}\\|w\\|_2^2 + C\\sum_{i=1}^N \\xi_i \\quad \\text{s.t. } y_i(w^T x_i + b) \\ge 1 - \\xi_i,\\; \\xi_i \\ge 0',
        explanation:
          'Minimizing ‖w‖² maximizes the geometric margin width 2/‖w‖, while C scales the penalty on margin violations ξ_i.',
        symbols: [
          { symbol: '2/\\|w\\|', meaning: 'Geometric margin width between ±1 gutters' },
          { symbol: 'C', meaning: 'Cost penalty for slack violations ξᵢ' },
        ],
      },
      {
        heading: 'Dual Lagrangian & SMO Optimization',
        latex: '\\max_{0 \\le \\alpha_i \\le C} \\sum_{i=1}^N \\alpha_i - \\frac{1}{2}\\sum_{i,j} \\alpha_i \\alpha_j y_i y_j K(x_i, x_j) \\quad \\text{s.t. } \\sum_{i=1}^N \\alpha_i y_i = 0',
        explanation:
          'By KKT complementarity, only points with α_i > 0 lie on or inside the margin and act as Support Vectors.',
        symbols: [
          { symbol: '\\alpha_i', meaning: 'Lagrange multiplier for point i' },
          { symbol: 'K(x_i, x_j)', meaning: 'Linear or RBF kernel inner product' },
        ],
      },
    ],
    algorithm: {
      steps: [
        'Precompute N×N kernel matrix K(x_i, x_j).',
        'Run Platt Sequential Minimal Optimization (SMO) updating pairs (α_i, α_j) subject to box constraints [0, C].',
        'Extract primal weights w = Σ α_i y_i x_i (for linear) and bias b.',
        'Highlight points with α_i > 10⁻³ as Support Vectors and draw slack lines to target margins.',
      ],
      timeComplexity: 'O(N²) to O(N³) worst-case for SMO kernel matrix & passes.',
      spaceComplexity: 'O(N²) kernel matrix.',
      assumptions: [
        'Binary labels y_i ∈ {-1, +1}; classes are separable in original or kernel-mapped feature space.',
      ],
    },
    experiments: [
      {
        prompt: 'Select "Soft Overlap" with Linear Hyperplane and sweep Cost C from 0.1 to 15.',
        expectedObservation: 'Low C allows a wide margin with several amber slack lines; high C shrinks the margin to aggressively classify every point.',
        actionLabel: 'Try in Canvas',
      },
      {
        prompt: 'Drag a non-support point (no gold ring) far away from the boundary.',
        expectedObservation: 'The hyperplane does not budge at all—only dragging a gold-ringed Support Vector moves the decision boundary.',
        actionLabel: 'Try in Canvas',
      },
    ],
    pitfalls: [
      {
        title: 'Large C + Large γ Overfitting',
        detail: 'In RBF mode, setting both C and γ very high wraps tight support-vector islands around individual training points.',
      },
      {
        title: 'SVM Outputs Are Uncalibrated Margins',
        detail: 'Raw f(x) = wᵀx + b distances are not probabilities; Platt scaling (logistic fit) is needed to convert margins to calibrated probabilities.',
      },
    ],
  },

  probability: {
    id: 'probability',
    title: "10. Probability, Bayes' Theorem & CLT",
    category: 'Probability & Metrics',
    subtitle: 'Density Axioms, Conjugate Bayesian Updating & Central Limit Convergence',
    intuition: [
      'For continuous random variables, probability is area under the PDF f(x) over an interval [a, b], never the height at a single point.',
      "Bayes' Theorem updates prior beliefs P(θ) using observed data likelihood P(D|θ) to form a sharper posterior P(θ|D).",
      'As sample size N grows, the likelihood dominates the prior, pulling the posterior toward the empirical data mean.',
      'The Central Limit Theorem guarantees that sample means X̄_n from almost any population (even heavily skewed or bimodal!) converge to a Normal bell curve.',
    ],
    formulations: [
      {
        heading: "Bayes' Conjugate Normal Updating",
        latex: 'p(\\theta \\mid D) \\propto p(D \\mid \\theta)\\, p(\\theta), \\qquad \\frac{1}{\\sigma_n^2} = \\frac{1}{\\sigma_0^2} + \\frac{N}{\\sigma^2}',
        explanation:
          'Posterior precision (inverse variance) equals prior precision plus data precision, while posterior mean is a precision-weighted average.',
        symbols: [
          { symbol: '\\mu_0, \\sigma_0', meaning: 'Prior belief mean and uncertainty' },
          { symbol: 'N', meaning: 'Number of observed data samples' },
        ],
      },
      {
        heading: 'Central Limit Theorem (CLT)',
        latex: '\\bar{X}_n = \\frac{1}{n}\\sum_{i=1}^n X_i \\;\\xrightarrow{\\,d\\,}\\; \\mathcal{N}\\!\\left(\\mu,\\, \\frac{\\sigma^2}{n}\\right)',
        explanation:
          'The standard error of the sample mean shrinks as σ / √n regardless of whether the underlying population is Uniform, Skewed, or Bimodal.',
        symbols: [
          { symbol: 'n', meaning: 'Sample size per batch mean' },
          { symbol: '\\sigma / \\sqrt{n}', meaning: 'Standard error (width of the CLT bell curve)' },
        ],
      },
    ],
    algorithm: {
      steps: [
        'PDF/CDF mode: evaluate exact density via Lanczos log-gamma for Beta/Chi-Squared/Binomial/Poisson and integrate [a, b] via Simpson\'s rule.',
        'Bayes mode: compute exact conjugate Normal posterior mean and standard deviation.',
        'CLT mode: draw batches of n i.i.d. samples per frame, bin sample means, and overlay theoretical N(μ, σ²/n).',
      ],
      timeComplexity: 'O(n) per CLT sample mean drawn; O(1) per PDF evaluation.',
      spaceComplexity: 'O(B) histogram bins.',
      assumptions: [
        'CLT requires i.i.d. samples from a population with finite mean μ and finite variance σ².',
      ],
    },
    experiments: [
      {
        prompt: 'Switch to CLT Race, choose "Skewed" or "Bimodal", and compare n = 1 vs. n = 30.',
        expectedObservation: 'At n = 1 the histogram mirrors the skewed/bimodal population; by n = 30 it collapses into a tight Gaussian bell.',
        actionLabel: 'Try in Canvas',
      },
      {
        prompt: "Switch to Bayes' Rule and increase Observations N from 1 to 30.",
        expectedObservation: 'The emerald Posterior slides away from the cyan Prior and narrows sharply around the amber Likelihood.',
        actionLabel: 'Try in Canvas',
      },
    ],
    pitfalls: [
      {
        title: 'PDF Height Can Exceed 1',
        detail: 'A probability density f(x) is not a probability; for narrow Normal (σ < 0.39) or Beta distributions, f(x) > 1 is completely valid as long as ∫f(x)dx = 1.',
      },
      {
        title: 'Heavy-Tailed Distributions Break CLT',
        detail: 'Distributions without finite variance (such as Cauchy) do not converge to a Normal distribution under averaging.',
      },
    ],
  },
};
