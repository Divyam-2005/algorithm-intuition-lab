# Algorithm Intuition Lab

A zero-backend, adaptive 144Hz+ interactive Mathematics, Machine Learning, Probability, Deep Learning, GenAI, and AI Search visualization studio built with React 18, TypeScript (`strict: true`), Tailwind CSS, and HTML5 Canvas.

## Core Architecture
- **Adaptive Refresh-Rate & Eco Engine (`30 FPS Eco` to `240Hz+`):** Decoupled fixed-timestep simulation (`useSimulationLoop`) with `30 FPS (Eco)`, `Auto (Native Hz)`, `60 FPS`, `120 FPS`, `144 FPS`, and `Uncapped` targets, DPR capped at `1.5`, offscreen heatmap caching, and automatic `rAF` idle sleep when paused.
- **Lazy Loading & `Ctrl + K` Command Palette:** All 20 labs are code-split via `React.lazy` and searchable by name, category, math keyword, equation, or pitfall.
- **Theory & Math Drawer + 20-Chapter Study Handbook:** Click `Theory & Math` (`&theory=1` shareable in URLs) for lazy-loaded KaTeX derivations, symbol breakdowns, complexity analysis, guided canvas experiments, and pitfalls; click `Handbook` to browse all 20 chapters in one searchable index.
- **Safe Universal Math Engine:** Zero-dependency recursive-descent tokenizer and AST compiler (`mathEngine.ts`) with implicit multiplication, numerical derivatives, gradients, Jacobians, Simpson integration, and automatic free-parameter detection.
- **Shareable Experiment URLs:** Every tab's equations, hyperparameters, and active mode serialize safely into URL query parameters with strict validation and clamping.

## Keyboard Shortcuts
- `Ctrl + K` (or `Cmd + K`): Open Command Palette to search and jump to any of the 20 labs
- `↑` / `↓` / `Enter` / `Esc`: Navigate and open labs inside the Command Palette
- `Space + Drag` (or Middle-Click Drag): Pan any 2D canvas
- `Mouse Wheel`: Zoom centered at cursor

## The 20 Interactive Labs

### Calculus & Signals
1. **Equation Studio:** Explicit 2D curves (tangent/normal vectors + draggable integral bounds), Implicit $F(x,y)=0$ Marching Squares, Parametric/Polar curves, Vector Fields & ODEs, rotatable 3D/Contour surfaces (with handoff to Tab 2), and Fourier epicycle synthesis.
13. **Complex & Conformal Maps:** Split $z$-plane and $w=f(z)$ dual canvas with draggable $z = r e^{i\theta}$ vector, Euler form readout, and conformal grid warps ($z^2, z^3, \sqrt{z}, e^z, 1/z$, Joukowsky Airfoil).
14. **Taylor & Riemann Series:** Ground-truth curves ($e^x, \sin x, \cos x, \ln(1+x), \frac{1}{1-x}$), draggable center $x_0$, $N=0\dots15$ Taylor polynomial, shaded radius of convergence, and Left/Midpoint/Trapezoidal/Simpson integration bars.

### Linear Algebra
3. **Linear Algebra:** Interactive $2 \times 2$ basis vectors ($\hat{i}, \hat{j}$), smooth matrix morphing, signed determinant parallelogram, real/complex eigenvalues & eigenvectors, and SVD ellipse ($U\Sigma V^T$).
6. **PCA:** Interactive scatter cloud with live covariance matrix, $PC_1 / PC_2$ eigenvectors, orthogonal projection drop-lines, and % variance explained.

### Probability & Metrics
10. **Probability, Bayes & CLT:** Interactive PDF/CDF explorer (Normal, Binomial, Poisson, Exponential, Beta, Chi-Squared) with draggable integral bounds, Bayes' Prior $\times$ Likelihood $\to$ Posterior visualizer, and live Central Limit Theorem sampling race.
15. **ROC-AUC & Threshold Metrics:** Synchronized 3-panel lab with overlapping Class 0/1 score distributions, draggable threshold $\tau$, live Confusion Matrix, ROC & Precision-Recall curves, and Separation/Imbalance sliders.

### Core Machine Learning
2. **Optimizer Race:** Side-by-side race of Vanilla SGD, Momentum, Nesterov (NAG), AdaGrad, RMSprop, and Adam across Rosenbrock, Saddle, Himmelblau, Ravine, Rastrigin, or custom $f(x,y)$ surfaces.
4. **Classification & Kernels:** Dataset painter with 80/20 Train/Validation split, k-NN, Kernel SVM, and live 2-layer MLP backpropagation with overfitting alerts.
5. **Clustering (K-Means / GMM):** K-Means Voronoi partitions and GMM soft Expectation-Maximization with $1\sigma / 2\sigma$ covariance ellipses and an Inertia Elbow Curve.
7. **Bias-Variance:** Legendre polynomial fitting ($d = 1 \dots 15$), Ridge ($L_2$) / Lasso ($L_1$) regularization, 15-model bootstrap ensemble fan-out, and $\text{Bias}^2$ / Variance / MSE bars.
8. **Trees & Ensembles:** Single Decision Tree (Gini/Entropy axis-aligned splits), Random Forest (Bagging), and Gradient Boosting with configurable depth and ensemble size.
9. **SVM Margin Lab:** Draggable data points, Linear/RBF maximum margin hyperplane, dashed $\pm 1$ margin gutters, ringed support vectors, and slack violation lines.
16. **t-SNE vs. UMAP Manifolds:** Side-by-side projection race comparing linear PCA against iterative t-SNE (Perplexity) and UMAP (`n_neighbors`) across Swiss Roll, Concentric Rings, Two Moons, and 3-Cluster Star.

### Deep Learning, GenAI & AI
11. **Backprop & Gradient Flow:** Multi-layer perceptron node-edge graph (`2..6` layers) with animated forward activation pulses, backward gradient pulses, and per-layer gradient norm bars detecting vanishing/exploding gradients.
17. **CNN Filter Studio:** Interactive $16 \times 16$ pixel canvas with sliding $3 \times 3$ kernel window, Sobel/Laplacian/Sharpen/Blur/Custom weights, Stride/Padding/ReLU/Pooling controls, and live output tensor shape math.
18. **Transformer Self-Attention:** Interactive attention heatmap ($\text{softmax}(QK^T/\sqrt{d_k})$) and curved attention arcs over tokens, Causal (GPT) vs. Bidirectional (BERT) masking, 4 attention heads, and Softmax Temperature ($\tau$).
19. **Diffusion Generative Lab:** Forward noising ($x_0 \to x_t$) and Reverse denoising ($x_T \to x_0$) particle simulator with exact analytical Score Vector Field ($\nabla_x \log p_t(x)$) and interactive timestep scrubber.
12. **AI Search & Game Trees:** Interactive weighted grid pathfinding (BFS, DFS, UCS, Greedy, A\*) and step-by-step Adversarial Game Tree traversal (Minimax vs. Alpha-Beta Pruning).
20. **RL & Q-Learning Gridworld:** Interactive MDP gridworld with Q-value directional triangles, optimal policy arrows ($\pi^*$), animated Q-Learning / Value Iteration solver, and $\alpha / \gamma / \epsilon / \text{Slip}$ sliders.

## Development & Deployment

```bash
npm install
npm run dev
npm run build
```

Deploy the static `dist/` folder directly to Vercel, Netlify, or GitHub Pages.
