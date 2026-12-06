# Algorithm Intuition Lab

A zero-backend, adaptive 144Hz+ interactive Mathematics, Machine Learning, Probability, and AI Search visualization studio built with React 18, TypeScript (`strict: true`), Tailwind CSS, and HTML5 Canvas.

## Features
- **Adaptive Refresh-Rate Engine (`60Hz–240Hz+`):** Decoupled fixed-timestep simulation (`useSimulationLoop`) with `Auto (Native Hz)`, `60 FPS`, `120 FPS`, `144 FPS`, and `Uncapped` targets, offscreen heatmap caching, HiDPI `devicePixelRatio` scaling, and live `FPS / ms` telemetry.
- **Safe Universal Math Engine:** Zero-dependency recursive-descent tokenizer and AST compiler (`mathEngine.ts`) with implicit multiplication, numerical partial derivatives, gradients, Jacobians, Simpson integration, and automatic free-parameter detection.
- **Shareable Experiment URLs:** Every tab's equations, hyperparameters, and active mode serialize safely into URL query parameters with strict validation and clamping.

## The 12 Interactive Labs

### Math & Optimization
1. **Equation Studio:** Explicit 2D curves (with tangent/normal vectors and draggable definite integral bounds), Implicit $F(x,y)=0$ Marching Squares, Parametric/Polar curves, 2D Vector Fields & ODE phase portraits, rotatable 3D/Contour surfaces (with handoff to Tab 2), and Fourier epicycle synthesis.
2. **Optimizer Race:** Side-by-side race of Vanilla SGD, Momentum, Nesterov (NAG), AdaGrad, RMSprop, and Adam across Rosenbrock, Saddle, Himmelblau, Ravine, Rastrigin, or custom $f(x,y)$ surfaces.
3. **Linear Algebra:** Interactive $2 \times 2$ basis vectors ($\hat{i}, \hat{j}$), smooth matrix morphing, signed determinant parallelogram, real/complex eigenvalues & eigenvectors, and SVD ellipse ($U\Sigma V^T$).

### Core Machine Learning
4. **Classification & MLP:** Dataset painter with 80/20 Train/Validation split, k-NN, Kernel SVM, and live 2-layer MLP backpropagation with overfitting alerts.
5. **Clustering:** K-Means Voronoi partitions and GMM soft Expectation-Maximization with $1\sigma / 2\sigma$ covariance ellipses and an Inertia Elbow Curve.
6. **PCA:** Interactive scatter cloud with live covariance matrix, $PC_1 / PC_2$ eigenvectors, orthogonal projection drop-lines, and % variance explained.
7. **Bias-Variance:** Legendre polynomial fitting ($d = 1 \dots 15$), Ridge ($L_2$) / Lasso ($L_1$) regularization, 15-model bootstrap ensemble fan-out, and $\text{Bias}^2$ / Variance / MSE bars.

### Trees, Margins & Deep Learning
8. **Trees & Ensembles:** Single Decision Tree (Gini/Entropy axis-aligned splits), Random Forest (Bagging), and Gradient Boosting with configurable depth and ensemble size.
9. **SVM Margin Lab:** Draggable data points, Linear/RBF maximum margin hyperplane, dashed $\pm 1$ margin gutters, ringed support vectors, and slack violation lines.
11. **Backprop & Gradient Flow:** Multi-layer perceptron node-edge graph (`2..6` layers) with animated forward activation pulses, backward gradient pulses, and per-layer gradient norm bars showing vanishing/exploding gradients.

### Probability & AI Search
10. **Probability, Bayes & CLT:** Interactive PDF/CDF explorer (Normal, Binomial, Poisson, Exponential, Beta, Chi-Squared) with draggable integral bounds, Bayes' Prior $\times$ Likelihood $\to$ Posterior visualizer, and live Central Limit Theorem sampling race.
12. **AI Search & Game Trees:** Interactive weighted grid pathfinding (BFS, DFS, UCS, Greedy, A\*) and step-by-step Adversarial Game Tree traversal (Minimax vs. Alpha-Beta Pruning).

## Development & Deployment

```bash
npm install
npm run dev
npm run build
```

Deploy the static `dist/` folder directly to Vercel, Netlify, or GitHub Pages.
