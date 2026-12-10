# Algorithm Intuition Lab

**An adaptive 144Hz+ interactive Mathematics, Machine Learning, and Deep Learning visualization studio — 100% client-side, zero-backend, and offline-ready.**

[![Live Demo](https://img.shields.io/badge/Live_Demo-Vercel-0ea5e9?style=for-the-badge&logo=vercel)](https://algorithm-intuition-lab.vercel.app)
[![TypeScript](https://img.shields.io/badge/TypeScript-Strict-3178C6?style=for-the-badge&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![React](https://img.shields.io/badge/React-18+-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)
[![Vite](https://img.shields.io/badge/Vite-PWA-646CFF?style=for-the-badge&logo=vite&logoColor=white)](https://vitejs.dev/)

> **[Demo Screenshot / GIF Placeholder]** — Replace with `./public/og-preview.png` or a recorded WebM/GIF loop from the built-in Canvas Recorder.

---

## Key Capabilities

- **Adaptive 30Hz–240Hz+ Simulation Engine:** Hardware-synced `requestAnimationFrame` loop with `30 FPS (Eco)`, `60 FPS`, `120 FPS`, `144 FPS`, `Auto (Native Hz)`, and `Uncapped` modes, decoupled fixed-timestep physics, offscreen heatmap caching, and automatic idle sleep when paused or converged.
- **Zero-Dependency Safe Math Engine:** Custom recursive-descent tokenizer and AST compiler (`src/engine/mathEngine.ts`) with implicit multiplication, automatic free-parameter slider detection, numerical derivatives/integrals, and asymptote-safe `NaN` handling.
- **KaTeX Theory & Math Drawer + 20-Chapter Study Handbook:** Lazy-loaded mathematical derivations, symbol tables, Big-O complexity, assumptions, guided experiments, and common interview/exam pitfalls for all 20 labs.
- **40 Auto-Graded Interactive Challenges & Learning Paths:** Real-time metric verification (`src/challenges/challengeBus.ts`) with 2 hands-on challenges per lab, pinned progress tracker, and 4 curated multi-lab learning tracks persisted in `localStorage`.
- **Live "Export to Python" Code Sync:** Generates runnable `NumPy`, `SciPy`, `Scikit-Learn`, or `PyTorch` scripts (`src/codegen/pythonGenerator.ts`) synced directly to your current lab hyperparameters, with one-click copy and `.py` download.
- **Bring Your Own Data (CSV / TSV / JSON & Matrix Paste):** Drag-and-drop datasets (up to 2,500 rows) with column mapping and standardization across 8 ML labs, plus NumPy/MATLAB matrix paste in Labs 3 & 6.
- **Classroom & Creator Toolkit:** `Dark Studio` & `Light Paper` (projector/print) themes, `Zen` presentation mode, high-res PNG snapshots, native `60 FPS` WebM video clip recording, shareable URL query state, and installable offline PWA.

---

## The 20 Interactive Labs

### Calculus & Signals
1. **Universal Equation & Multi-Mode Graph Studio** — Explicit curves (tangent, normal, definite integral), Implicit Marching Squares, Parametric/Polar, Vector Fields & ODEs, 2.5D/3D Surfaces, and Fourier Series.
13. **Complex & Conformal Maps** — Dual $z$-plane / $w=f(z)$-plane with Euler's formula vector and conformal warps ($z^2, e^z, 1/z$, Joukowsky airfoil).
14. **Taylor & Riemann Series** — Live $N$-th degree Taylor polynomials, convergence radius, and Riemann/Trapezoidal/Simpson quadrature error bounds.

### Linear Algebra
3. **Linear Algebra, Matrix & Eigen-Space Lab** — Draggable basis vectors $\hat{i}, \hat{j}$, signed determinant area, eigenvalues/eigenvectors, and SVD ellipse.
6. **Dimensionality Reduction (PCA & Variance Projection)** — Live covariance matrix, orthogonal $PC_1$ projection drop-lines, and % variance explained.

### Probability & Metrics
10. **Probability, Bayes & CLT** — Interactive PDF/CDF Explorer, Bayes' Prior $\times$ Likelihood $\to$ Posterior updater, and Central Limit Theorem race.
15. **ROC-AUC & Threshold Metrics** — Synchronized score distributions, draggable threshold $\tau$, live Confusion Matrix, ROC/PR curves, $d'$, and class imbalance.

### Core Machine Learning
2. **2D Optimization & Gradient Descent Race** — Vanilla SGD, Momentum, Nesterov, AdaGrad, RMSprop, and Adam racing on Rosenbrock, Saddle, Himmelblau, Ravine, Rastrigin, or custom Tab 1 surfaces.
4. **ML Classification, Kernels & Overfitting Sandbox** — Interactive dataset painter with KNN, RBF/Poly Kernel Classifier, 2-layer MLP backprop, and Overfitting Alert.
5. **Clustering Lab (K-Means & GMM)** — Voronoi partitions, GMM $1\sigma/2\sigma$ covariance ellipses, E/M step controls, and Elbow plot.
7. **Bias-Variance Tradeoff & Regularization Lab** — Polynomial degrees `1..15`, Ridge ($L_2$) / Lasso ($L_1$), Bootstrap Ensemble fan-out, and $\text{Bias}^2$/Variance/MSE bars.
8. **Trees & Ensembles** — Decision Tree (Gini/Entropy splits), Random Forest bagging, and Gradient Boosting residual fitting.
9. **SVM Margin Lab** — Draggable support vectors, linear/RBF hyperplanes, margin gutters, slack variables, and cost $C$.
16. **t-SNE vs. UMAP Manifolds** — Side-by-side nonlinear unwrapping race (Swiss Roll, Rings, Moons, Star) vs. PCA.

### Deep Learning, GenAI & AI
11. **Backprop & Gradient Flow** — Animated forward/backward pulses across 2–6 layers with per-layer gradient norm bars showing vanishing/exploding gradients.
17. **CNN Filter Studio** — Interactive $16\times16$ pixel grid, sliding $3\times3$ convolution kernels, feature maps, and Max/Avg pooling.
18. **Transformer Self-Attention** — $\text{softmax}(QK^T/\sqrt{d_k})$ matrix heatmap, glowing token attention arcs, causal mask, multi-head selector, and temperature $\tau$.
19. **Diffusion Generative Lab** — Forward noising & reverse denoising with learned Stein score vector field $\nabla_x \log p_t(x)$.
12. **AI Search & Game Trees** — Grid pathfinding (BFS, DFS, UCS, Greedy, $A^*$) and Adversarial Game Trees (Minimax vs. Alpha-Beta Pruning).
20. **RL & Q-Learning Gridworld** — Paintable MDP walls/goals/hazards with directional Q-value triangles, Value Iteration, Q-Learning, and $\epsilon$-greedy exploration.

---

## Keyboard & Touch Controls

- **`Ctrl + K` / `Cmd + K`** — Open searchable Command Palette (search labs, equations, and concepts).
- **`F`** — Toggle **Zen / Presentation Mode** (`Esc` to exit).
- **Mouse Wheel / Two-Finger Pinch** — Zoom canvas around cursor/midpoint.
- **Drag / Single-Finger Pan** — Pan canvas (or drag interactive handles, points, and thresholds).

---

## Architecture Overview

```text
src/
├── challenges/        # Throttled metric bus + 40 auto-graded lab challenges
├── codegen/           # Live-synced Python generator (NumPy/SciPy/Sklearn/PyTorch)
├── components/        # TheoryDrawer, StudyHandbookModal, CommandPalette, DataImportModal, PythonCodeModal, CanvasExportMenu
├── context/           # Dual Dark Studio / Light Paper & Zen Mode context
├── engine/            # Adaptive 144Hz+ simulationLoop & zero-eval AST mathEngine
├── hooks/             # Multi-touch + mouse pan/zoom viewport hook
├── labs/              # 20 lazy-loaded interactive HTML5 <canvas> visualization labs
├── theory/            # Lazy-loaded KaTeX theory modules (labs 1–10 & 11–20)
└── utils/             # safeMath, urlState serializer, dataImporter, canvasTheme, Vitest unit tests
```

---

## Local Development

```bash
npm install
npm run dev      # Start Vite dev server
npm run test     # Run Vitest unit tests
npm run build    # Type-check (tsc --noEmit) & build production PWA bundle
```
