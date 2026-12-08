import type { LabTheory } from './types';
import type { TabId } from '../utils/urlState';

export const LABS_11_TO_20_THEORY: Partial<Record<TabId, LabTheory>> = {
  backprop: {
    id: 'backprop',
    title: '11. Backprop & Gradient Flow',
    category: 'Deep Learning, GenAI & AI',
    subtitle: 'Reverse-Mode Autodiff, Adjoint Chain Rule & Vanishing/Exploding Jacobians',
    intuition: [
      'Forward propagation computes neuron activations layer-by-layer from input to loss; backpropagation reverses the graph to propagate error adjoints δ^(l) = ∂L/∂z^(l).',
      'Because each layer multiplies the incoming gradient by its activation derivative σ\'(z) and weight matrix Wᵀ, deep networks multiply many Jacobians together.',
      'Sigmoid derivatives peak at 0.25, so multiplying 5+ layers shrinks early-layer gradients exponentially toward zero (vanishing gradient).',
      'Conversely, oversized weights (> 1/√n) amplify gradients exponentially across layers (exploding gradient), destabilizing training.',
    ],
    formulations: [
      {
        heading: 'Reverse-Mode Chain Rule & Weight Gradient',
        latex: '\\delta^{(l)} = \\big((W^{(l+1)})^T \\delta^{(l+1)}\\big) \\odot \\sigma\'\\!\\big(z^{(l)}\\big), \\qquad \\frac{\\partial \\mathcal{L}}{\\partial W^{(l)}} = \\delta^{(l)} \\big(a^{(l-1)}\\big)^T',
        explanation:
          'Each layer caches its forward activation a^(l-1) and pre-activation z^(l) so the backward pass can compute weight gradients in a single reverse sweep.',
        symbols: [
          { symbol: '\\delta^{(l)}', meaning: 'Error adjoint ∂L/∂z^(l) at layer l' },
          { symbol: "\\sigma'(z)", meaning: 'Local activation derivative (0 or 1 for ReLU; ≤ 0.25 for Sigmoid)' },
        ],
      },
      {
        heading: 'Layer-to-Layer Gradient Norm Scaling',
        latex: '\\left\\|\\frac{\\partial \\mathcal{L}}{\\partial a^{(1)}}\\right\\| \\le \\prod_{l=2}^{L} \\|W^{(l)}\\|_2 \\cdot \\|\\text{diag}(\\sigma\'(z^{(l)}))\\|_2 \\cdot \\|\\delta^{(L)}\\|',
        explanation:
          'Xavier/He initialization sets Var(W) = 2/(n_in + n_out) or 2/n_in so the product of layer Jacobians stays near 1.',
        symbols: [
          { symbol: 'L', meaning: 'Total network depth (2…6 layers)' },
          { symbol: '\\|W^{(l)}\\|_2', meaning: 'Spectral norm of layer weight matrix' },
        ],
      },
    ],
    algorithm: {
      steps: [
        'Forward sweep: compute z^(l) = W^(l)a^(l-1) + b^(l) and a^(l) = σ(z^(l)), caching both.',
        'Compute output loss gradient δ^(L) = ŷ - y.',
        'Backward sweep: propagate δ^(l) from l = L-1 down to 1 and accumulate ‖∂L/∂W^(l)‖₂ per layer.',
      ],
      timeComplexity: 'O(Σ n_l · n_{l+1}) for one forward + backward pass.',
      spaceComplexity: 'O(Σ n_l) to cache forward activations for adjoint reuse.',
      assumptions: [
        'Piecewise differentiable activations (ReLU subgradient 0 at z = 0).',
      ],
    },
    experiments: [
      {
        prompt: 'Set Layers = 6 and click "Demo Vanishing" (Sigmoid, σ = 0.35).',
        expectedObservation: 'Backward red pulses shrink and Layer 1→2 gradient norm collapses near 0.0000 while the Vanishing Gradient alert triggers.',
        actionLabel: 'Try in Canvas',
      },
      {
        prompt: 'Switch to ReLU or LeakyReLU with σ = 1.0, then try "Demo Exploding" (σ = 2.8).',
        expectedObservation: 'ReLU preserves gradient flow cleanly at σ = 1.0, whereas σ = 2.8 triggers exponential growth and the Exploding Gradient badge.',
        actionLabel: 'Try in Canvas',
      },
    ],
    pitfalls: [
      {
        title: 'Dying ReLU Neurons',
        detail: 'If a ReLU neuron\'s bias becomes strongly negative so z < 0 for all inputs, σ\'(z) = 0 permanently and its gradient stays zero; LeakyReLU fixes this with slope 0.1.',
      },
      {
        title: 'Zero Weight Initialization Symmetry',
        detail: 'Initializing all weights to 0 causes every hidden neuron in a layer to compute identical activations and identical gradients, preventing symmetry breaking.',
      },
    ],
  },

  search: {
    id: 'search',
    title: '12. AI Search & Game Trees',
    category: 'Deep Learning, GenAI & AI',
    subtitle: 'Informed/Uninformed Graph Search (A*, UCS) & Alpha-Beta Adversarial Pruning',
    intuition: [
      'Grid pathfinding explores a frontier of open states: BFS expands layer-by-layer (optimal for unit costs), while UCS (Dijkstra) expands lowest cumulative cost g(n).',
      'A* combines exact path cost g(n) with a heuristic estimate h(n) to goal, focusing the search wave directly toward the target without losing optimality.',
      'In two-player zero-sum games, Minimax alternates MAX and MIN layers assuming an optimal adversary.',
      'Alpha-Beta Pruning tracks best guaranteed bounds [α, β] and slices off entire subtrees whenever β ≤ α, yielding the exact same root value in far fewer evaluations.',
    ],
    formulations: [
      {
        heading: 'A* Evaluation Function & Admissibility',
        latex: 'f(n) = g(n) + h(n), \\qquad 0 \\le h(n) \\le h^*(n) \\;\\;(\\text{admissible})',
        explanation:
          'If heuristic h(n) never overestimates true remaining cost h*(n) (and is consistent: h(n) ≤ c(n, n\') + h(n\')), A* is guaranteed to find the minimum-cost path.',
        symbols: [
          { symbol: 'g(n)', meaning: 'Exact accumulated cost from Start to node n' },
          { symbol: 'h(n)', meaning: 'Manhattan or Euclidean heuristic distance to Goal' },
        ],
      },
      {
        heading: 'Alpha-Beta Cutoff Condition',
        latex: '\\alpha = \\max(\\alpha, v_{\\text{MAX}}), \\qquad \\beta = \\min(\\beta, v_{\\text{MIN}}), \\qquad \\text{prune if } \\beta \\le \\alpha',
        explanation:
          'α is the highest value MAX can already guarantee; β is the lowest value MIN can already force. When β ≤ α, neither rational player will ever enter the remaining branch.',
        symbols: [
          { symbol: '\\alpha', meaning: 'MAX lower bound (starts at -∞)' },
          { symbol: '\\beta', meaning: 'MIN upper bound (starts at +∞)' },
        ],
      },
    ],
    algorithm: {
      steps: [
        'Grid Search: pop next node by FIFO (BFS), LIFO (DFS), g (UCS), h (Greedy), or f = g + h (A*).',
        'Relax neighbor costs (step cost 1 for empty, 5 for weighted terrain) and record parent pointers.',
        'Game Tree: traverse depth-first, updating α at MAX nodes and β at MIN nodes; prune right child if β ≤ α.',
      ],
      timeComplexity: 'Grid: O(V log V) for A*/UCS; Game Tree: O(b^d) Minimax vs. O(b^(d/2)) optimal Alpha-Beta.',
      spaceComplexity: 'O(V) frontier/closed sets; O(d) recursion stack for Alpha-Beta.',
      assumptions: [
        'Non-negative edge weights (1 or 5) for UCS/A* optimality.',
        'Zero-sum deterministic turn-based game for Minimax/Alpha-Beta.',
      ],
    },
    experiments: [
      {
        prompt: 'In Grid Pathfinding, compare BFS vs. UCS vs. A* across the brown Cost-5 terrain patch.',
        expectedObservation: 'BFS walks straight through Cost-5 terrain (higher total cost), whereas UCS and A* route around it while A* visits far fewer nodes.',
        actionLabel: 'Try in Canvas',
      },
      {
        prompt: 'Switch to Game Trees and toggle Minimax vs. Alpha-Beta on the default leaves.',
        expectedObservation: 'Alpha-Beta returns the exact same root value while slashing red X pruned branches and reducing Nodes Evaluated.',
        actionLabel: 'Try in Canvas',
      },
    ],
    pitfalls: [
      {
        title: 'Greedy Best-First Is Not Optimal',
        detail: 'Using f(n) = h(n) alone ignores g(n), so Greedy can charge into expensive terrain or dead-end traps.',
      },
      {
        title: 'Euclidean vs. Manhattan on 4-Way Grids',
        detail: 'Both are admissible on 4-directional unit grids, but Manhattan is tighter (closer to h*) so A* expands fewer nodes.',
      },
    ],
  },

  complex: {
    id: 'complex',
    title: '13. Complex & Conformal Maps',
    category: 'Calculus & Signals',
    subtitle: "Euler's Formula, Holomorphic Cauchy-Riemann Maps & Joukowsky Airfoils",
    intuition: [
      'Every complex number z = x + iy = r·e^(iθ) represents a 2D vector with length r and angle θ.',
      'Multiplying complex numbers multiplies their lengths and adds their angles—so z² doubles θ, and √z halves θ.',
      'Holomorphic (analytic) functions f(z) with f\'(z) ≠ 0 are conformal: they warp straight grid lines into curves that still intersect at exact 90° angles.',
      'The Joukowsky map w = z + k²/z transforms an off-center circle into a real aerodynamic airfoil with a sharp trailing edge.',
    ],
    formulations: [
      {
        heading: "Euler's Formula & Polar Power Law",
        latex: 'z = r e^{i\\theta} = r(\\cos\\theta + i\\sin\\theta), \\qquad z^n = r^n e^{in\\theta}',
        explanation:
          'Raising z to power n scales radius by rⁿ and rotates angle by nθ.',
        symbols: [
          { symbol: 'r = |z|', meaning: 'Modulus √(x² + y²)' },
          { symbol: '\\theta = \\arg(z)', meaning: 'Phase angle atan2(y, x)' },
        ],
      },
      {
        heading: 'Cauchy-Riemann Equations & Joukowsky Map',
        latex: '\\frac{\\partial u}{\\partial x} = \\frac{\\partial v}{\\partial y}, \\quad \\frac{\\partial u}{\\partial y} = -\\frac{\\partial v}{\\partial x}, \\qquad w = z + \\frac{k^2}{z}',
        explanation:
          'Functions satisfying Cauchy-Riemann equations act locally as pure rotation + uniform scaling, preserving angles everywhere f\'(z) ≠ 0.',
        symbols: [
          { symbol: 'w = u + iv', meaning: 'Transformed output point in the w-plane' },
          { symbol: 'k', meaning: 'Joukowsky singularity parameter (0.85)' },
        ],
      },
    ],
    algorithm: {
      steps: [
        'Sample orthogonal Cartesian grid lines (or off-center circle for Joukowsky) in the z-plane.',
        'Evaluate complex arithmetic w = f(z) at each segment vertex.',
        'Break lines cleanly across branch cuts (√z) or poles (z = 0 in 1/z).',
      ],
      timeComplexity: 'O(G) per frame for grid curves.',
      spaceComplexity: 'O(1).',
      assumptions: [
        'Principal branch arg(z) ∈ (-π, π] for √z.',
      ],
    },
    experiments: [
      {
        prompt: 'Select w = e^z and watch the cyan vertical lines and emerald horizontal lines in the w-plane.',
        expectedObservation: 'Vertical lines x = const map to concentric circles of radius eˣ, while horizontal lines y = const map to radial rays at angle y.',
        actionLabel: 'Try in Canvas',
      },
      {
        prompt: 'Select w = z² and rotate the cyan vector z around the unit circle.',
        expectedObservation: 'The amber vector w rotates at twice the angular speed (2θ), completing two full turns for every one turn of z.',
        actionLabel: 'Try in Canvas',
      },
    ],
    pitfalls: [
      {
        title: 'Branch Cut Discontinuity in √z',
        detail: 'Crossing the negative real axis jumps arg(z) from +π to -π, flipping the principal square root sign.',
      },
      {
        title: 'Conformality Fails Where f\'(z) = 0',
        detail: 'At critical points like z = 0 for w = z², angles double instead of being preserved.',
      },
    ],
  },

  taylor: {
    id: 'taylor',
    title: '14. Taylor & Riemann Series',
    category: 'Calculus & Signals',
    subtitle: 'Local Polynomial Approximation, Convergence Radius & Quadrature Error Bounds',
    intuition: [
      'A Taylor polynomial matches a smooth function\'s value, slope, curvature, and higher derivatives at a single anchor point x₀.',
      'Near x₀, higher degrees N hug the true curve tightly, but singularities (like x = -1 for ln(1+x) or x = 1 for 1/(1-x)) create a hard Radius of Convergence wall.',
      'Outside the Radius of Convergence, adding more Taylor terms actually diverges faster!',
      'Numerical quadrature (Left Riemann, Midpoint, Trapezoid, Simpson) approximates definite integrals with rapidly shrinking error orders O(h) → O(h²) → O(h⁴).',
    ],
    formulations: [
      {
        heading: 'Taylor Polynomial & Lagrange Remainder',
        latex: 'T_N(x) = \\sum_{k=0}^{N} \\frac{f^{(k)}(x_0)}{k!}(x - x_0)^k, \\qquad R_N(x) = \\frac{f^{(N+1)}(\\xi)}{(N+1)!}(x - x_0)^{N+1}',
        explanation:
          'Remainder R_N(x) shrinks factorially with N inside the interval of convergence |x - x₀| < R.',
        symbols: [
          { symbol: 'x_0', meaning: 'Draggable expansion center' },
          { symbol: 'R', meaning: 'Radius of convergence to nearest complex/real singularity' },
        ],
      },
      {
        heading: 'Quadrature Error Orders',
        latex: 'E_{\\text{Left}} = O(h), \\qquad E_{\\text{Mid/Trap}} = O(h^2), \\qquad E_{\\text{Simpson}} = O(h^4), \\quad h = \\frac{b - a}{n}',
        explanation:
          'Doubling subintervals n cuts Left Riemann error by 2×, Trapezoid/Midpoint error by 4×, and Simpson\'s parabolic error by 16×.',
        symbols: [
          { symbol: 'n', meaning: 'Number of integration subintervals' },
          { symbol: 'h', meaning: 'Panel width (b - a)/n' },
        ],
      },
    ],
    algorithm: {
      steps: [
        'Compute exact analytical k-th derivative coefficients f^(k)(x₀)/k! up to degree N.',
        'Evaluate T_N(x) via Horner-like power accumulation around (x - x₀).',
        'Compute Left, Midpoint, Trapezoid, or Simpson sums over [a, b] and compare against high-resolution reference.',
      ],
      timeComplexity: 'O(N) per point for Taylor; O(n) for quadrature.',
      spaceComplexity: 'O(N).',
      assumptions: [
        'f is C^(N+1) smooth around x₀.',
      ],
    },
    experiments: [
      {
        prompt: 'Select 1/(1-x), keep x₀ = 0, and raise Taylor Degree N from 2 to 15.',
        expectedObservation: 'Inside (-1, 1) the polynomial converges rapidly, but for |x| > 1 it explodes away from the true curve.',
        actionLabel: 'Try in Canvas',
      },
      {
        prompt: 'Compare Left Riemann vs. Simpson\'s at n = 12 subintervals on sin(x).',
        expectedObservation: 'Simpson\'s parabolic panels achieve orders-of-magnitude smaller Abs Error than rectangular Riemann bars.',
        actionLabel: 'Try in Canvas',
      },
    ],
    pitfalls: [
      {
        title: 'Infinitely Smooth ≠ Analytic',
        detail: 'Functions like exp(-1/x²) have all derivatives equal to 0 at x=0, so their Taylor series is identically 0 despite the function being nonzero.',
      },
      {
        title: 'Simpson Requires Even Subintervals',
        detail: 'Each parabolic Simpson panel spans 2 subintervals, so n must be even.',
      },
    ],
  },

  roc: {
    id: 'roc',
    title: '15. ROC-AUC & Threshold Metrics',
    category: 'Probability & Metrics',
    subtitle: 'Score Distributions, Confusion Matrix Tradeoffs, ROC vs. Precision-Recall Curves',
    intuition: [
      'Binary classifiers output continuous scores; choosing a decision threshold τ trades off False Positives (amber) against False Negatives (rose).',
      'The ROC curve plots True Positive Rate (Recall) vs. False Positive Rate across all thresholds τ; its area (ROC-AUC) equals the probability a random positive scores higher than a random negative.',
      'Crucially, ROC-AUC is invariant to class imbalance because TPR and FPR normalize within each class separately.',
      'Under severe imbalance (e.g. 99% negative / 1% positive), Precision-Recall (PR-AUC) drops sharply and exposes false-alarm floods that ROC-AUC hides.',
    ],
    formulations: [
      {
        heading: 'Precision, Recall, FPR & F₁ Score',
        latex: '\\text{Precision} = \\frac{TP}{TP + FP}, \\qquad \\text{Recall (TPR)} = \\frac{TP}{TP + FN}, \\qquad F_1 = \\frac{2 \\cdot \\text{Prec} \\cdot \\text{Rec}}{\\text{Prec} + \\text{Rec}}',
        explanation:
          'Precision answers "of predicted positives, how many are real?"; Recall answers "of all real positives, how many did we catch?".',
        symbols: [
          { symbol: '\\tau', meaning: 'Draggable decision threshold' },
          { symbol: "d'", meaning: 'Separation between Class 0 and Class 1 score means' },
        ],
      },
      {
        heading: 'Probabilistic Meaning of ROC-AUC',
        latex: '\\text{AUC}_{\\text{ROC}} = P\\big(S(x^+) > S(x^-)\\big) = \\int_0^1 \\text{TPR}(\\text{FPR}^{-1}(u))\\,du',
        explanation:
          'Measures threshold-free ranking quality: 0.5 is random guessing, 1.0 is perfect separation.',
        symbols: [
          { symbol: 'S(x^+), S(x^-)', meaning: 'Model scores on random positive and negative examples' },
        ],
      },
    ],
    algorithm: {
      steps: [
        'Model Class 0 as N(-d\'/2, 1) weighted by (1 - p_pos) and Class 1 as N(+d\'/2, 1) weighted by p_pos.',
        'Evaluate exact analytical Gaussian CDF tail integrals at threshold τ for TP, FP, FN, TN.',
        'Sweep τ ∈ [-5, 5] to trace ROC and PR curves and compute trapezoidal AUCs.',
      ],
      timeComplexity: 'O(K) for K = 160 curve sweep points.',
      spaceComplexity: 'O(K).',
      assumptions: [
        'Equal-variance Gaussian score distributions (binormal ROC model).',
      ],
    },
    experiments: [
      {
        prompt: 'Set Class Separation d\' = 1.8 and slide Positive Class Balance from 50% down to 2%.',
        expectedObservation: 'Notice ROC-AUC stays completely unchanged (~0.90) while PR-AUC plummets dramatically!',
        actionLabel: 'Try in Canvas',
      },
      {
        prompt: 'Drag the amber threshold τ left and right on the top distribution plot.',
        expectedObservation: 'Moving τ right boosts Precision (fewer amber FP) at the expense of Recall (more missed positives).',
        actionLabel: 'Try in Canvas',
      },
    ],
    pitfalls: [
      {
        title: 'Accuracy Paradox on Imbalanced Data',
        detail: 'On a 99:1 dataset, predicting "always negative" gives 99% accuracy with 0% recall; never evaluate imbalanced classifiers by accuracy alone.',
      },
      {
        title: 'Using ROC-AUC Alone for Rare Events',
        detail: 'In fraud or rare-disease detection, a 1% FPR still generates massive false-positive volume; always inspect Precision-Recall.',
      },
    ],
  },

  manifold: {
    id: 'manifold',
    title: '16. t-SNE vs. UMAP Manifolds',
    category: 'Core Machine Learning',
    subtitle: 'Curse of Dimensionality, Student-t Crowding Relief & Fuzzy Simplicial Sets',
    intuition: [
      'Linear PCA projects a 3D Swiss Roll flat like a shadow, crushing distinct spiral layers on top of each other.',
      't-SNE converts high-dimensional distances into Gaussian probabilities (calibrated by Perplexity) and uses a heavy-tailed Student-t distribution in 2D to prevent points from crowding together.',
      'UMAP builds a weighted k-NN fuzzy topological graph (controlled by n_neighbors) and optimizes cross-entropy attraction/repulsion, preserving more global manifold continuity.',
      'Both t-SNE and UMAP are nonlinear visualization tools: cluster sizes and inter-cluster gaps in 2D are NOT true Euclidean distances.',
    ],
    formulations: [
      {
        heading: 't-SNE KL Divergence & Student-t Kernel',
        latex: 'q_{ij} = \\frac{(1 + \\|y_i - y_j\\|^2)^{-1}}{\\sum_{k \\ne l}(1 + \\|y_k - y_l\\|^2)^{-1}}, \\qquad \\text{KL}(P \\parallel Q) = \\sum_{i \\ne j} p_{ij} \\ln\\frac{p_{ij}}{q_{ij}}',
        explanation:
          'Because Student-t tails decay as 1/d² (much slower than Gaussian exp(-d²)), moderate distances in 3D get enough room in 2D without collapsing.',
        symbols: [
          { symbol: '\\text{Perplexity}', meaning: 'Effective number of local neighbors (5…50)' },
          { symbol: 'p_{ij}, q_{ij}', meaning: 'High-D Gaussian vs. Low-D Student-t affinities' },
        ],
      },
      {
        heading: 'UMAP Fuzzy Graph Cross-Entropy',
        latex: 'C_{\\text{UMAP}} = \\sum_{e \\in E} \\Big[w_e \\ln\\frac{w_e}{q_e} + (1 - w_e)\\ln\\frac{1 - w_e}{1 - q_e}\\Big]',
        explanation:
          'First term pulls k-NN connected edges together; second term pushes non-neighbors apart via negative sampling.',
        symbols: [
          { symbol: 'k', meaning: 'n_neighbors controlling local vs. global scale' },
          { symbol: 'w_e', meaning: 'Symmetrized fuzzy k-NN edge weight' },
        ],
      },
    ],
    algorithm: {
      steps: [
        'Compute exact 3D→2D PCA baseline via power iteration.',
        't-SNE: binary-search σ_i per point to match target Perplexity, then run early-exaggerated gradient descent on KL(P‖Q).',
        'UMAP: build symmetric k-NN fuzzy graph and run attractive edge + negative-sampling repulsive updates.',
      ],
      timeComplexity: 'O(N²) per t-SNE step; O(N·k) per UMAP step.',
      spaceComplexity: 'O(N²) affinity matrix.',
      assumptions: [
        'Data lies near a smooth low-dimensional manifold embedded in higher dimensions.',
      ],
    },
    experiments: [
      {
        prompt: 'Select "Swiss Roll (3D)" and watch PCA vs. t-SNE vs. UMAP.',
        expectedObservation: 'PCA overlaps colors in a flat rectangle, whereas t-SNE and UMAP unroll the rainbow ribbon cleanly.',
        actionLabel: 'Try in Canvas',
      },
      {
        prompt: 'Set t-SNE Perplexity to 5 vs. 45 on "3-Cluster Star".',
        expectedObservation: 'Very low perplexity fragments clusters into tiny islands; higher perplexity pulls global clusters into cohesive groups.',
        actionLabel: 'Try in Canvas',
      },
    ],
    pitfalls: [
      {
        title: 'Over-Interpreting t-SNE Cluster Sizes & Distances',
        detail: 'Perplexity equalizes local density, so dense and sparse clusters end up looking the same size, and distances between separated clusters are meaningless.',
      },
      {
        title: 'Using t-SNE Embeddings for Downstream Prediction',
        detail: 'Standard t-SNE is non-parametric (no learned f(x) mapping for new test points) and distorts global geometry.',
      },
    ],
  },

  cnn: {
    id: 'cnn',
    title: '17. CNN Filter Studio',
    category: 'Deep Learning, GenAI & AI',
    subtitle: '2D Convolution / Cross-Correlation, Tensor Shape Math, ReLU & Pooling',
    intuition: [
      'A convolutional filter slides a small 3×3 weight template across an image, computing a dot product at every location to detect edges, corners, or textures.',
      'Unlike dense layers, weight sharing means the exact same 9 weights scan the entire image, giving translation equivariance.',
      'Stride S controls how many pixels the window skips per step, while zero-padding P preserves spatial borders.',
      'ReLU zeroes out negative filter responses, and 2×2 Max Pooling downsamples the feature map while retaining the strongest local activations.',
    ],
    formulations: [
      {
        heading: '2D Discrete Cross-Correlation & Output Shape',
        latex: 'Y[i, j] = \\sum_{m=0}^{K-1}\\sum_{n=0}^{K-1} X[i\\cdot S + m,\\, j\\cdot S + n]\\, W[m, n], \\qquad O = \\left\\lfloor \\frac{H + 2P - K}{S} \\right\\rfloor + 1',
        explanation:
          'With K=3, Padding P=1, and Stride S=1, output spatial size O equals input size H ("same" convolution).',
        symbols: [
          { symbol: 'K = 3', meaning: 'Kernel width/height' },
          { symbol: 'S, P', meaning: 'Stride and zero-padding' },
          { symbol: 'O', meaning: 'Output feature map spatial dimension' },
        ],
      },
    ],
    algorithm: {
      steps: [
        'Pad the 16×16 input matrix with P zeros on all sides.',
        'Slide the 3×3 kernel by stride S, computing element-wise products and optionally applying ReLU(x) = max(0, x).',
        'Apply 2×2 Max or Average Pooling over non-overlapping 2×2 blocks.',
      ],
      timeComplexity: 'O(O² · K²) per channel.',
      spaceComplexity: 'O((H + 2P)² + O²).',
      assumptions: [
        'Spatial locality and translation equivariance of visual features.',
      ],
    },
    experiments: [
      {
        prompt: 'Select "Digit 7" and compare Sobel X vs. Sobel Y vs. Laplacian kernels.',
        expectedObservation: 'Sobel X lights up vertical strokes, Sobel Y lights up the horizontal top bar, and Laplacian highlights all edges/corners.',
        actionLabel: 'Try in Canvas',
      },
      {
        prompt: 'Toggle ReLU off vs. on with Sobel X.',
        expectedObservation: 'With ReLU off, rising and falling edges appear in opposite colors (cyan vs. rose); ReLU keeps only positive-polarity edges.',
        actionLabel: 'Try in Canvas',
      },
    ],
    pitfalls: [
      {
        title: 'Convolution vs. Cross-Correlation',
        detail: 'Deep learning frameworks actually implement cross-correlation (sliding W without flipping it 180°); since weights are learned, flipping makes no difference.',
      },
      {
        title: 'Odd-Sized Feature Maps with 2×2 Pooling',
        detail: 'When O is odd (e.g. Stride=2, Pad=1 gives O=8 or O=7), floor(O/2) drops the last border row/column unless padded.',
      },
    ],
  },

  attention: {
    id: 'attention',
    title: '18. Transformer Self-Attention',
    category: 'Deep Learning, GenAI & AI',
    subtitle: 'Scaled Dot-Product Attention, Softmax Temperature & Causal Masking',
    intuition: [
      'Self-attention lets every token directly look up relevant context from every other token in a single parallel step—no recurrent bottleneck.',
      'Each token emits a Query ("what am I looking for?"), a Key ("what do I offer?"), and a Value ("what info do I pass along?").',
      'Dividing QKᵀ by √d_k prevents large dot products from pushing softmax into tiny-gradient saturation.',
      'Decoder LLMs (GPT) apply a causal upper-triangular mask so tokens cannot peek at future words, while encoders (BERT) attend bidirectionally.',
    ],
    formulations: [
      {
        heading: 'Scaled Dot-Product Attention',
        latex: '\\text{Attention}(Q, K, V) = \\text{softmax}\\!\\left(\\frac{Q K^T}{\\tau \\sqrt{d_k}} + M\\right) V',
        explanation:
          'Mask M sets future positions j > i to -∞ in Causal mode so exp(-∞) = 0 after softmax. Lowering temperature τ sharpens focus onto the single top key.',
        symbols: [
          { symbol: 'Q, K, V', meaning: 'Query, Key, Value matrices' },
          { symbol: '\\sqrt{d_k}', meaning: 'Variance-stabilizing scaling factor' },
          { symbol: '\\tau', meaning: 'Softmax temperature (sharp vs. uniform)' },
        ],
      },
    ],
    algorithm: {
      steps: [
        'Tokenize input sequence and compute head-specific Query-Key compatibility logits.',
        'Apply optional causal mask (logits[i][j] = -∞ for j > i) and divide by temperature τ.',
        'Apply numerically stable row-wise softmax (subtracting max logit) to obtain attention weights.',
      ],
      timeComplexity: 'O(N² · d) quadratic in sequence length N.',
      spaceComplexity: 'O(N²) attention matrix per head.',
      assumptions: [
        'Pairwise token interactions are sufficient to route contextual meaning across heads.',
      ],
    },
    experiments: [
      {
        prompt: 'Compare "...because it was too tired" vs. "...because it was too wide" in Head 1 and click token "it".',
        expectedObservation: 'The strongest glowing arc from "it" flips from "animal" to "street" based on the adjective at the end of the sentence!',
        actionLabel: 'Try in Canvas',
      },
      {
        prompt: 'Toggle Causal Mask (GPT) on and inspect the upper triangle of the heatmap.',
        expectedObservation: 'All upper-right cells turn black (0% weight) so "it" can no longer see "tired" or "wide" ahead of it.',
        actionLabel: 'Try in Canvas',
      },
    ],
    pitfalls: [
      {
        title: 'Quadratic O(N²) Memory Bottleneck',
        detail: 'Doubling context length quadruples the N×N attention matrix size, motivating FlashAttention and sparse attention.',
      },
      {
        title: 'Forgetting √d_k Scaling',
        detail: 'If Q and K have unit-variance entries, Q·K has variance d_k; without dividing by √d_k, softmax saturates to one-hot spikes with near-zero gradients.',
      },
    ],
  },

  diffusion: {
    id: 'diffusion',
    title: '19. Diffusion Generative Lab',
    category: 'Deep Learning, GenAI & AI',
    subtitle: 'Forward Markov Noising, Stein Score Field ∇log p_t(x) & Reverse Denoising',
    intuition: [
      'Diffusion models learn to generate data by reversing a gradual noising process: forward diffusion destroys structure into pure Gaussian noise.',
      'At any timestep t, the noisy distribution p_t(x) is a smoothed version of the data distribution whose gradient ∇_x log p_t(x) (the Score) points back toward high-density data regions.',
      'At high noise (t ≈ T), the score field points smoothly inward from everywhere; near t ≈ 0, it sharpens into intricate spiral or moon ridges.',
      'Starting from pure random noise x_T ~ N(0, I) and stepping along the score field crystallizes noise into realistic samples.',
    ],
    formulations: [
      {
        heading: 'Forward Closed-Form Noising Kernel',
        latex: 'q(x_t \\mid x_0) = \\mathcal{N}\\!\\big(x_t;\\, \\sqrt{\\bar{\\alpha}_t}\\, x_0,\\; (1 - \\bar{\\alpha}_t) I\\big), \\qquad x_t = \\sqrt{\\bar{\\alpha}_t}\\,x_0 + \\sqrt{1 - \\bar{\\alpha}_t}\\,\\epsilon',
        explanation:
          'Noise schedule ᾱ_t decays from ~1 at t=0 to ~0 at t=T, smoothly trading signal √ᾱ_t for Gaussian noise √(1 - ᾱ_t).',
        symbols: [
          { symbol: '\\bar{\\alpha}_t', meaning: 'Cumulative signal retention schedule at step t' },
          { symbol: '\\epsilon \\sim \\mathcal{N}(0, I)', meaning: 'Standard Gaussian noise' },
        ],
      },
      {
        heading: 'Stein Score Field & Reverse Probability Flow',
        latex: '\\nabla_x \\log p_t(x) = \\frac{\\sum_k w_k(x) \\frac{\\sqrt{\\bar{\\alpha}_t}\\mu_k - x}{1 - \\bar{\\alpha}_t}}{\\sum_k w_k(x)}, \\qquad dx = \\big[-\\tfrac{1}{2}\\beta_t x - \\tfrac{1}{2}\\beta_t \\nabla_x \\log p_t(x)\\big]\\,dt',
        explanation:
          'A neural network ε_θ(x_t, t) predicts the noise, which is proportional to -√(1-ᾱ_t) ∇_x log p_t(x), guiding reverse denoising.',
        symbols: [
          { symbol: '\\nabla_x \\log p_t(x)', meaning: 'Score vector pointing toward higher probability density' },
        ],
      },
    ],
    algorithm: {
      steps: [
        'Sample pure Gaussian noise particles x_T ~ N(0, I).',
        'At each reverse step t → t - Δt, evaluate the score vector ∇_x log p_t(x) using log-sum-exp stability.',
        'Integrate particles along the reverse probability-flow ODE until t = 0.',
      ],
      timeComplexity: 'O(N · M) per step for N particles and M target modes.',
      spaceComplexity: 'O(N + M).',
      assumptions: [
        'Cosine noise schedule sufficiently destroys initial structure by t = T.',
      ],
    },
    experiments: [
      {
        prompt: 'Select "Spiral", click Reverse (x_T → x₀), and watch the blue score arrows as t drops from 50 to 0.',
        expectedObservation: 'At t=50 arrows point radially inward; as t→0 the arrows twist into local ridges that pull particles onto the spiral.',
        actionLabel: 'Try in Canvas',
      },
      {
        prompt: 'Drag the Timestep t slider manually back and forth between 0 and 50.',
        expectedObservation: 'See the exact interpolation between crisp data points and the isotropic Gaussian cloud.',
        actionLabel: 'Try in Canvas',
      },
    ],
    pitfalls: [
      {
        title: 'Score Estimation Fails in Empty Space at t ≈ 0',
        detail: 'When t=0, data lies on a thin manifold with zero density elsewhere, making ∇log p₀(x) undefined off-manifold—which is why noise perturbation across t ∈ [0, T] is essential.',
      },
      {
        title: 'Too Few Denoising Steps',
        detail: 'Large Euler step sizes Δt cause particles to overshoot sharp curved ridges, blurring generated samples.',
      },
    ],
  },

  rl: {
    id: 'rl',
    title: '20. RL & Q-Learning Gridworld',
    category: 'Deep Learning, GenAI & AI',
    subtitle: 'Markov Decision Processes, Bellman Optimality & Temporal-Difference Learning',
    intuition: [
      'A Markov Decision Process (MDP) formalizes sequential decision making: an agent observes state s, takes action a, receives reward r, and transitions to s\'.',
      'Q(s, a) estimates the total discounted future return from taking action a in state s and acting optimally thereafter.',
      'Q-Learning learns directly from trial-and-error experience without knowing transition probabilities, balancing exploration (ε) and exploitation.',
      'Increasing Stochastic Slip makes shortcuts near -10 hazard pits dangerous, forcing the optimal policy π* to take safer detours.',
    ],
    formulations: [
      {
        heading: 'Bellman Optimality Equation (Value Iteration)',
        latex: 'Q^*(s, a) = \\sum_{s\'} P(s\' \\mid s, a)\\Big[R(s, a, s\') + \\gamma \\max_{a\'} Q^*(s\', a\')\\Big]',
        explanation:
          'Value Iteration repeatedly applies this Bellman backup across all states until Q-values converge to the unique fixed point Q*.',
        symbols: [
          { symbol: '\\gamma \\in [0, 1)', meaning: 'Discount factor weighting future rewards' },
          { symbol: 'P(s\'\\mid s,a)', meaning: 'Transition dynamics including stochastic slip' },
        ],
      },
      {
        heading: 'Tabular Q-Learning (TD Update)',
        latex: 'Q(s, a) \\leftarrow Q(s, a) + \\alpha\\Big[\\underbrace{r + \\gamma \\max_{a\'} Q(s\', a\')}_{\\text{TD Target}} - Q(s, a)\\Big]',
        explanation:
          'Model-free off-policy update: nudges Q(s, a) toward the bootstrapped TD target at learning rate α.',
        symbols: [
          { symbol: '\\alpha', meaning: 'Step size / learning rate' },
          { symbol: '\\epsilon', meaning: 'Probability of taking a random exploratory action' },
        ],
      },
    ],
    algorithm: {
      steps: [
        'Initialize Q(s, a) = 0 for all grid cells and 4 cardinal actions.',
        'Q-Learning: agent selects action via ε-greedy, steps with stochastic slip, and updates Q(s, a) via TD error.',
        'Value Iteration: sweep all non-terminal cells using exact slip transition probabilities.',
      ],
      timeComplexity: 'O(1) per Q-Learning step; O(|S|·|A|²) per Value Iteration sweep.',
      spaceComplexity: 'O(|S|·|A|) Q-table entries.',
      assumptions: [
        'Markov property: next state and reward depend only on current (s, a), not past history.',
      ],
    },
    experiments: [
      {
        prompt: 'Switch to Value Iteration, place a -10 Pit next to the shortest path, and raise Stochastic Slip to 35%.',
        expectedObservation: 'The white policy arrows π* dynamically detour away from the risky edge to avoid accidentally slipping into the pit.',
        actionLabel: 'Try in Canvas',
      },
      {
        prompt: 'In Q-Learning, set Living Step Penalty to -0.60 vs. -0.02.',
        expectedObservation: 'Harsh step penalties force the agent to sprint to +10 quickly, even past hazards; tiny penalties allow cautious long detours.',
        actionLabel: 'Try in Canvas',
      },
    ],
    pitfalls: [
      {
        title: 'Q-Learning Divergence with γ = 1 in Cyclic MDPs',
        detail: 'Without a discount factor γ < 1 or negative living penalty, infinite-horizon loops with zero rewards never prefer shorter paths.',
      },
      {
        title: 'Exploration = 0 Too Early',
        detail: 'Setting ε = 0 before visiting the +10 goal causes the agent to get stuck exploiting whatever suboptimal path it saw first.',
      },
    ],
  },
};
