import type { LabMetrics } from '../challenges/types';

export type PythonLibrary = 'NumPy' | 'SciPy' | 'Scikit-Learn' | 'PyTorch';

export interface GeneratedPythonSnippet {
  filename: string;
  library: PythonLibrary;
  title: string;
  code: string;
}

function num(m: LabMetrics, key: string, fallback: number): number {
  const v = m[key];
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

function str(m: LabMetrics, key: string, fallback: string): string {
  const v = m[key];
  return typeof v === 'string' && v.length > 0 ? v : fallback;
}

function bool(m: LabMetrics, key: string, fallback: boolean): boolean {
  const v = m[key];
  return typeof v === 'boolean' ? v : fallback;
}

export function generatePythonCode(
  labId: number,
  metrics: LabMetrics = {}
): GeneratedPythonSnippet {
  switch (labId) {
    case 1: {
      const mode = str(metrics, 'mode', 'explicit');
      const span = num(metrics, 'integralSpan', 2.5);
      const fourierN = Math.round(num(metrics, 'fourierN', 9));
      return {
        filename: 'ail_01_equation_studio.py',
        library: 'SciPy',
        title: 'Universal Equation Studio & Fourier Analysis',
        code: `import numpy as np
from scipy.integrate import quad
from scipy.fft import rfft, rfftfreq

# Synced from Lab 1 (mode=${mode})
a, b, w = 2.4, 0.25, 3.0
f = lambda x: a * np.exp(-b * np.abs(x)) * np.cos(w * x)

span = ${span.toFixed(2)}
area, err = quad(f, -span * 0.5, span * 0.5)
print(f"Definite integral over [{-span*0.5:.2f}, {span*0.5:.2f}]: {area:.5f} (err={err:.2e})")

# Fourier square-wave synthesis with N=${fourierN} harmonics
x = np.linspace(-np.pi, np.pi, 512)
y_fourier = sum((4 / (np.pi * (2 * k + 1))) * np.sin((2 * k + 1) * x) for k in range(${fourierN}))
spectrum = np.abs(rfft(y_fourier))
freqs = rfftfreq(len(x), d=(x[1] - x[0]))
print("Dominant frequency bin:", freqs[np.argmax(spectrum)])
`,
      };
    }

    case 2: {
      const surface = str(metrics, 'surface', 'rosenbrock');
      const adamSteps = Math.round(num(metrics, 'adamSteps', 40));
      const adamLoss = num(metrics, 'adamLoss', 0.015);
      return {
        filename: 'ail_02_optimizer_race.py',
        library: 'PyTorch',
        title: '2D Optimizer Race (SGD vs. Momentum vs. Adam)',
        code: `import torch

# Synced from Lab 2 (surface="${surface}", adam_loss=${adamLoss.toFixed(4)})
def loss_fn(xy: torch.Tensor) -> torch.Tensor:
    x, y = xy[0], xy[1]
    if "${surface}" == "saddle":
        return x**2 - y**2
    if "${surface}" == "ravine":
        return 0.05 * x**2 + 2.5 * y**2
    # Rosenbrock valley
    return (1.0 - x) ** 2 + 10.0 * (y - x**2) ** 2

def run_optimizer(opt_cls, lr: float, steps: int = ${Math.max(25, adamSteps)}, **kwargs):
    p = torch.tensor([-1.5, 1.8], requires_grad=True)
    opt = opt_cls([p], lr=lr, **kwargs)
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn(p)
        loss.backward()
        opt.step()
    return float(loss_fn(p).item()), p.detach().tolist()

print("SGD:     ", run_optimizer(torch.optim.SGD, lr=0.015))
print("Momentum:", run_optimizer(torch.optim.SGD, lr=0.015, momentum=0.9))
print("Adam:    ", run_optimizer(torch.optim.Adam, lr=0.04))
`,
      };
    }

    case 3: {
      const det = num(metrics, 'det', 1.95);
      const trace = num(metrics, 'trace', 2.7);
      const s1 = num(metrics, 'sigma1', 1.65);
      const s2 = num(metrics, 'sigma2', 1.18);
      return {
        filename: 'ail_03_linear_algebra_eigen_svd.py',
        library: 'NumPy',
        title: 'Linear Transformations, Eigenvalues & SVD',
        code: `import numpy as np

# Synced from Lab 3 (det=${det.toFixed(3)}, trace=${trace.toFixed(3)})
A = np.array([
    [1.5, 0.5],
    [-0.3, 1.2],
], dtype=np.float64)

det_A = np.linalg.det(A)
eigvals, eigvecs = np.linalg.eig(A)
U, singular_values, Vt = np.linalg.svd(A)

print(f"det(A) = {det_A:.4f}, trace(A) = {np.trace(A):.4f}")
print("Eigenvalues:", eigvals)
print("SVD singular values (live ref: ${s1.toFixed(2)}, ${s2.toFixed(2)}):", singular_values)
`,
      };
    }

    case 4: {
      const dataset = str(metrics, 'dataset', 'moons');
      const model = str(metrics, 'model', 'mlp');
      const valAcc = num(metrics, 'valAcc', 0.9);
      return {
        filename: 'ail_04_classification_kernels.py',
        library: 'Scikit-Learn',
        title: 'ML Classification, Kernels & Overfitting Sandbox',
        code: `from sklearn.datasets import make_moons, make_circles
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

# Synced from Lab 4 (dataset="${dataset}", model="${model}", val_acc=${(valAcc * 100).toFixed(1)}%)
X, y = make_circles(n_samples=200, noise=0.15, factor=0.5) if "${dataset}" == "circles" else make_moons(n_samples=200, noise=0.15)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

models = {
    "knn": KNeighborsClassifier(n_neighbors=5),
    "kernel": SVC(kernel="rbf", gamma=1.5, C=1.0),
    "mlp": MLPClassifier(hidden_layer_sizes=(8,), activation="tanh", max_iter=800, random_state=42),
}

clf = models.get("${model}", models["mlp"]).fit(X_train, y_train)
print(f"Train Acc: {clf.score(X_train, y_train):.3f} | Val Acc: {clf.score(X_val, y_val):.3f}")
`,
      };
    }

    case 5: {
      const algo = str(metrics, 'algo', 'kmeans');
      const k = Math.round(num(metrics, 'k', 3));
      const metric = num(metrics, 'metric', 42.0);
      return {
        filename: 'ail_05_clustering_kmeans_gmm.py',
        library: 'Scikit-Learn',
        title: 'K-Means & Gaussian Mixture Models (EM)',
        code: `from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

# Synced from Lab 5 (algo="${algo}", K=${k}, metric=${metric.toFixed(2)})
X, _ = make_blobs(n_samples=150, centers=${k}, cluster_std=0.65, random_state=42)

if "${algo}" == "gmm":
    gmm = GaussianMixture(n_components=${k}, covariance_type="full", random_state=42).fit(X)
    print(f"GMM Converged={gmm.converged_} | Avg Log-Likelihood={gmm.score(X):.4f}")
else:
    km = KMeans(n_clusters=${k}, n_init=10, random_state=42).fit(X)
    print(f"K-Means Inertia={km.inertia_:.3f} | Centroids:\\n{km.cluster_centers_}")
`,
      };
    }

    case 6: {
      const var1 = num(metrics, 'varRatio1', 0.91);
      const reconMse = num(metrics, 'reconMse', 0.14);
      return {
        filename: 'ail_06_pca_projection.py',
        library: 'Scikit-Learn',
        title: 'Principal Component Analysis (PCA) & 1D Projection',
        code: `import numpy as np
from sklearn.decomposition import PCA

# Synced from Lab 6 (PC1 explained=${(var1 * 100).toFixed(1)}%, recon_mse=${reconMse.toFixed(3)})
rng = np.random.default_rng(42)
X = rng.multivariate_normal([0.0, 0.0], [[2.0, 1.4], [1.4, 1.3]], size=80)

pca = PCA(n_components=2).fit(X)
Z_1d = X @ pca.components_[0:1].T
X_recon = Z_1d @ pca.components_[0:1] + pca.mean_
mse = np.mean(np.sum((X - X_recon) ** 2, axis=1))

print("Explained variance ratio:", pca.explained_variance_ratio_)
print(f"1D Reconstruction MSE: {mse:.4f}")
`,
      };
    }

    case 7: {
      const degree = Math.round(num(metrics, 'degree', 5));
      const regType = str(metrics, 'regType', 'ridge');
      const lam = num(metrics, 'lambda', 0.05);
      return {
        filename: 'ail_07_bias_variance_reg.py',
        library: 'Scikit-Learn',
        title: 'Polynomial Bias-Variance Tradeoff & Regularization',
        code: `import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge, Lasso

# Synced from Lab 7 (degree=${degree}, reg="${regType}", lambda=${lam.toFixed(3)})
rng = np.random.default_rng(7)
X = np.linspace(-1.8, 1.8, 24).reshape(-1, 1)
y_true = np.sin(2.4 * X[:, 0]) + 0.25 * X[:, 0]
y = y_true + rng.normal(0, 0.22, size=len(X))

reg = Lasso(alpha=${Math.max(1e-4, lam).toFixed(4)}, max_iter=5000) if "${regType}" == "lasso" else Ridge(alpha=${lam.toFixed(4)})
model = make_pipeline(PolynomialFeatures(degree=${degree}), reg).fit(X, y)
print(f"Train MSE (deg=${degree}): {np.mean((model.predict(X) - y) ** 2):.4f}")
`,
      };
    }

    case 8: {
      const mode = str(metrics, 'mode', 'forest');
      const depth = Math.round(num(metrics, 'maxDepth', 4));
      const trees = Math.round(num(metrics, 'treeCount', 11));
      return {
        filename: 'ail_08_trees_ensembles.py',
        library: 'Scikit-Learn',
        title: 'Decision Trees, Random Forest & Gradient Boosting',
        code: `from sklearn.datasets import make_moons
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# Synced from Lab 8 (mode="${mode}", max_depth=${depth}, n_estimators=${trees})
X, y = make_moons(n_samples=160, noise=0.18, random_state=42)

if "${mode}" == "single":
    clf = DecisionTreeClassifier(max_depth=${depth}, criterion="gini", random_state=42)
elif "${mode}" == "boosting":
    clf = GradientBoostingClassifier(n_estimators=${trees}, max_depth=min(${depth}, 3), learning_rate=0.25, random_state=42)
else:
    clf = RandomForestClassifier(n_estimators=${trees}, max_depth=${depth}, random_state=42)

clf.fit(X, y)
print(f"${mode} Train Accuracy: {clf.score(X, y):.3f}")
`,
      };
    }

    case 9: {
      const kernel = str(metrics, 'kernel', 'rbf');
      const costC = num(metrics, 'C', 2.0);
      const gamma = num(metrics, 'gamma', 1.2);
      const svCount = Math.round(num(metrics, 'svCount', 8));
      return {
        filename: 'ail_09_svm_margin.py',
        library: 'Scikit-Learn',
        title: 'Support Vector Machine (Max Margin & Kernel)',
        code: `from sklearn.datasets import make_moons
from sklearn.svm import SVC

# Synced from Lab 9 (kernel="${kernel}", C=${costC.toFixed(2)}, gamma=${gamma.toFixed(2)}, live SVs=${svCount})
X, y = make_moons(n_samples=80, noise=0.12, random_state=42)
svm = SVC(kernel="${kernel}", C=${costC.toFixed(3)}, gamma=${gamma.toFixed(3)}).fit(X, y)

print("Support vectors found:", len(svm.support_vectors_))
print(f"Training accuracy: {svm.score(X, y):.3f}")
`,
      };
    }

    case 10: {
      const mode = str(metrics, 'mode', 'bayes');
      const cltN = Math.round(num(metrics, 'cltSampleSize', 15));
      const postMean = num(metrics, 'postMean', 0.6);
      const postStd = num(metrics, 'postStd', 0.35);
      return {
        filename: 'ail_10_probability_bayes_clt.py',
        library: 'SciPy',
        title: "Probability Distributions, Bayes' Theorem & CLT",
        code: `import numpy as np
from scipy.stats import norm

# Synced from Lab 10 (mode="${mode}", clt_n=${cltN}, post_mean=${postMean.toFixed(2)})
prior_mu, prior_sd = -1.2, 0.9
lik_mu, lik_sd = 1.1, 0.45

post_var = 1.0 / (1.0 / prior_sd**2 + 1.0 / lik_sd**2)
post_mu = post_var * (prior_mu / prior_sd**2 + lik_mu / lik_sd**2)
print(f"Bayesian Posterior: N({post_mu:.3f}, {np.sqrt(post_var):.3f}^2) (live std={${postStd.toFixed(3)}})")

# Central Limit Theorem simulation (n=${cltN} per draw)
rng = np.random.default_rng(42)
sample_means = rng.exponential(scale=1.0, size=(2000, ${cltN})).mean(axis=1)
print(f"CLT Sample Means: mean={sample_means.mean():.3f}, std={sample_means.std():.3f} (theory={1/np.sqrt(${cltN}):.3f})")
print("P(Z <= 1.96):", norm.cdf(1.96))
`,
      };
    }

    case 11: {
      const layers = Math.round(num(metrics, 'layers', 4));
      const act = str(metrics, 'activation', 'relu');
      const grad1 = num(metrics, 'gradNorm1', 0.12);
      return {
        filename: 'ail_11_backprop_gradient_flow.py',
        library: 'PyTorch',
        title: 'Backpropagation & Vanishing/Exploding Gradient Flow',
        code: `import torch
import torch.nn as nn

# Synced from Lab 11 (layers=${layers}, activation="${act}", live layer1_grad=${grad1.toFixed(4)})
act_cls = {"relu": nn.ReLU, "leaky_relu": nn.LeakyReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}.get("${act}", nn.ReLU)

modules = []
for idx in range(${Math.max(2, layers)} - 1):
    in_dim = 2 if idx == 0 else 4
    out_dim = 1 if idx == ${Math.max(2, layers)} - 2 else 4
    modules.append(nn.Linear(in_dim, out_dim))
    if idx < ${Math.max(2, layers)} - 2:
        modules.append(act_cls())

net = nn.Sequential(*modules)
x = torch.tensor([[0.8, -0.6]])
loss = nn.BCEWithLogitsLoss()(net(x), torch.tensor([[1.0]]))
loss.backward()

for i, (name, p) in enumerate(net.named_parameters()):
    if "weight" in name and p.grad is not None:
        print(f"Layer {i // 2 + 1} grad L2 norm: {p.grad.norm(2).item():.5f}")
`,
      };
    }

    case 12: {
      const algo = str(metrics, 'gridAlgo', 'astar');
      const visited = Math.round(num(metrics, 'visitedCount', 42));
      return {
        filename: 'ail_12_astar_search.py',
        library: 'NumPy',
        title: 'Heuristic Grid Search (A* / UCS / BFS)',
        code: `import heapq

# Synced from Lab 12 (algo="${algo}", live visited=${visited})
ROWS, COLS = 10, 14
start, goal = (4, 1), (4, 12)
walls = {(r, 6) for r in range(2, 8)}

def heuristic(a: tuple[int, int], b: tuple[int, int]) -> int:
    return 0 if "${algo}" in ("bfs", "ucs") else abs(a[0] - b[0]) + abs(a[1] - b[1])

pq = [(heuristic(start, goal), 0, start)]
best_g = {start: 0}
visited_order = []

while pq:
    _, g, cur = heapq.heappop(pq)
    if cur in visited_order:
        continue
    visited_order.append(cur)
    if cur == goal:
        break
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nxt = (cur[0] + dr, cur[1] + dc)
        if 0 <= nxt[0] < ROWS and 0 <= nxt[1] < COLS and nxt not in walls:
            ng = g + 1
            if ng < best_g.get(nxt, 10**9):
                best_g[nxt] = ng
                heapq.heappush(pq, (ng + heuristic(nxt, goal), ng, nxt))

print(f"Expanded {len(visited_order)} nodes | Shortest cost: {best_g.get(goal)}")
`,
      };
    }

    case 13: {
      const mapId = str(metrics, 'mapId', 'z2');
      const zMod = num(metrics, 'zMod', 1.3);
      const zArgDeg = num(metrics, 'zArgDeg', 32.5);
      return {
        filename: 'ail_13_complex_conformal.py',
        library: 'NumPy',
        title: 'Complex Plane & Conformal Transformations',
        code: `import numpy as np

# Synced from Lab 13 (map="${mapId}", |z|=${zMod.toFixed(2)}, arg(z)=${zArgDeg.toFixed(1)} deg)
r = ${zMod.toFixed(3)}
theta = np.deg2rad(${zArgDeg.toFixed(2)})
z = r * np.exp(1j * theta)

transforms = {
    "z2": z**2,
    "z3": z**3,
    "sqrt": np.sqrt(z),
    "exp": np.exp(z),
    "inv": 1.0 / z,
    "joukowsky": z + 0.85 / z,
}
w = transforms.get("${mapId}", z**2)
print(f"z = {z:.3f} -> w = {w:.3f} (|w|={abs(w):.3f}, arg={np.rad2deg(np.angle(w)):.1f} deg)")
`,
      };
    }

    case 14: {
      const fnId = str(metrics, 'fnId', 'sin');
      const deg = Math.round(num(metrics, 'degree', 5));
      const panels = Math.round(num(metrics, 'panels', 12));
      return {
        filename: 'ail_14_taylor_simpson.py',
        library: 'SciPy',
        title: "Taylor Polynomials & Simpson's Quadrature",
        code: `import math
import numpy as np
from scipy.integrate import simpson

# Synced from Lab 14 (fn="${fnId}", taylor_degree=${deg}, panels=${panels})
x = np.linspace(0.0, 2.0, ${Math.max(3, panels % 2 === 0 ? panels + 1 : panels + 2)})
y_true = np.exp(x) if "${fnId}" == "exp" else np.sin(x)

# Maclaurin Taylor series of sin(x) or exp(x) up to degree ${deg}
if "${fnId}" == "exp":
    y_taylor = sum((x**k) / math.factorial(k) for k in range(${deg} + 1))
else:
    y_taylor = sum(((-1)**m) * (x**(2*m+1)) / math.factorial(2*m+1) for m in range((${deg} + 1) // 2))

area_simpson = simpson(y_true, x=x)
print(f"Max Taylor approx error: {np.max(np.abs(y_true - y_taylor)):.5f}")
print(f"Composite Simpson integral: {area_simpson:.6f}")
`,
      };
    }

    case 15: {
      const thresh = num(metrics, 'threshold', 0.0);
      const sep = num(metrics, 'separation', 1.8);
      const posRatio = num(metrics, 'posRatio', 0.5);
      const rocAuc = num(metrics, 'rocAuc', 0.9);
      return {
        filename: 'ail_15_roc_pr_metrics.py',
        library: 'Scikit-Learn',
        title: 'ROC-AUC, PR-AUC & Imbalanced Threshold Metrics',
        code: `import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, f1_score

# Synced from Lab 15 (tau=${thresh.toFixed(2)}, d'=${sep.toFixed(2)}, pos_ratio=${posRatio.toFixed(2)}, live_AUC=${rocAuc.toFixed(3)})
rng = np.random.default_rng(42)
n_total = 1000
n_pos = max(5, int(n_total * ${posRatio.toFixed(3)}))
y_true = np.array([1] * n_pos + [0] * (n_total - n_pos))
scores = np.concatenate([
    rng.normal(${(sep * 0.5).toFixed(3)}, 1.0, size=n_pos),
    rng.normal(${(-sep * 0.5).toFixed(3)}, 1.0, size=n_total - n_pos),
])

y_pred = (scores >= ${thresh.toFixed(3)}).astype(int)
print(f"ROC-AUC: {roc_auc_score(y_true, scores):.3f} | PR-AUC: {average_precision_score(y_true, scores):.3f}")
print(f"At tau=${thresh.toFixed(2)}: Prec={precision_score(y_true, y_pred):.3f}, Rec={recall_score(y_true, y_pred):.3f}, F1={f1_score(y_true, y_pred):.3f}")
`,
      };
    }

    case 16: {
      const ds = str(metrics, 'dataset', 'swiss');
      const perp = Math.round(num(metrics, 'perplexity', 18));
      return {
        filename: 'ail_16_tsne_manifold.py',
        library: 'Scikit-Learn',
        title: 'PCA vs. t-SNE Nonlinear Manifold Unwrapping',
        code: `from sklearn.datasets import make_swiss_roll, make_moons
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Synced from Lab 16 (dataset="${ds}", perplexity=${perp})
if "${ds}" == "moons":
    X, color = make_moons(n_samples=200, noise=0.08, random_state=42)
else:
    X, color = make_swiss_roll(n_samples=250, noise=0.1, random_state=42)

X_pca = PCA(n_components=2).fit_transform(X)
X_tsne = TSNE(n_components=2, perplexity=${perp}, learning_rate="auto", init="pca", random_state=42).fit_transform(X)
print("PCA shape:", X_pca.shape, "| t-SNE KL divergence:", TSNE(perplexity=${perp}, init="pca", random_state=42).fit(X).kl_divergence_)
`,
      };
    }

    case 17: {
      const kernelId = str(metrics, 'kernelId', 'sobel_x');
      const stride = Math.round(num(metrics, 'stride', 1));
      const padding = Math.round(num(metrics, 'padding', 1));
      const useRelu = bool(metrics, 'useRelu', true);
      return {
        filename: 'ail_17_cnn_conv2d.py',
        library: 'PyTorch',
        title: '2D Convolution, Padding, Stride & Pooling',
        code: `import torch
import torch.nn as nn
import torch.nn.functional as F

# Synced from Lab 17 (kernel="${kernelId}", stride=${stride}, padding=${padding}, relu=${useRelu})
conv = nn.Conv2d(1, 1, kernel_size=3, stride=${stride}, padding=${padding}, bias=False)
sobel_x = torch.tensor([[[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]]])
with torch.no_grad():
    conv.weight.copy_(sobel_x)

img = torch.randn(1, 1, 16, 16)
feat = conv(img)
if ${useRelu ? 'True' : 'False'}:
    feat = F.relu(feat)
pooled = F.max_pool2d(feat, kernel_size=2)
print("Feature map shape:", tuple(feat.shape), "-> Pooled shape:", tuple(pooled.shape))
`,
      };
    }

    case 18: {
      const causal = bool(metrics, 'causalMask', false);
      const temp = num(metrics, 'temperature', 1.0);
      const tokens = Math.round(num(metrics, 'tokenCount', 11));
      return {
        filename: 'ail_18_transformer_attention.py',
        library: 'PyTorch',
        title: 'Transformer Scaled Dot-Product Self-Attention',
        code: `import math
import torch
import torch.nn.functional as F

# Synced from Lab 18 (tokens=${tokens}, causal=${causal}, temperature=${temp.toFixed(2)})
T, d_k = ${Math.max(2, tokens)}, 16
Q = torch.randn(T, d_k)
K = torch.randn(T, d_k)
V = torch.randn(T, d_k)

scores = (Q @ K.T) / (math.sqrt(d_k) * ${temp.toFixed(2)})
if ${causal ? 'True' : 'False'}:
    mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, float("-inf"))

attn_weights = F.softmax(scores, dim=-1)
out = attn_weights @ V
print("Attention matrix shape:", tuple(attn_weights.shape), "| Output shape:", tuple(out.shape))
`,
      };
    }

    case 19: {
      const target = str(metrics, 'target', 'spiral');
      const stepT = Math.round(num(metrics, 'stepT', 25));
      return {
        filename: 'ail_19_diffusion_ddpm.py',
        library: 'PyTorch',
        title: 'DDPM Forward Noising & Reverse Score Denoising',
        code: `import torch

# Synced from Lab 19 (target="${target}", timestep t=${stepT}/50)
T = 50
betas = torch.linspace(1e-4, 0.04, T + 1)
alphas = 1.0 - betas
alpha_bar = torch.cumprod(alphas, dim=0)

x0 = torch.randn(128, 2)  # 2D target manifold samples
t = ${Math.min(50, Math.max(0, stepT))}
eps = torch.randn_like(x0)

# Forward diffusion q(x_t | x_0)
x_t = torch.sqrt(alpha_bar[t]) * x0 + torch.sqrt(1.0 - alpha_bar[t]) * eps
print(f"t={t}: signal_scale={torch.sqrt(alpha_bar[t]):.3f}, noise_scale={torch.sqrt(1 - alpha_bar[t]):.3f}")
`,
      };
    }

    case 20:
    default: {
      const algo = str(metrics, 'algo', 'qlearning');
      const gamma = num(metrics, 'gamma', 0.92);
      const slip = num(metrics, 'slip', 0.1);
      const episodes = Math.round(num(metrics, 'episodes', 20));
      return {
        filename: 'ail_20_rl_qlearning.py',
        library: 'NumPy',
        title: 'Tabular MDP Q-Learning & Value Iteration',
        code: `import numpy as np

# Synced from Lab 20 (algo="${algo}", gamma=${gamma.toFixed(2)}, slip=${slip.toFixed(2)}, episodes=${episodes})
ROWS, COLS, ACTIONS = 6, 8, 4
Q = np.zeros((ROWS, COLS, ACTIONS), dtype=np.float64)
alpha, gamma, epsilon = 0.25, ${gamma.toFixed(2)}, 0.20

for ep in range(${Math.max(10, episodes)}):
    r, c = 5, 0
    for _ in range(60):
        a = np.random.randint(ACTIONS) if np.random.rand() < epsilon else int(np.argmax(Q[r, c]))
        dr, dc = [(-1, 0), (0, 1), (1, 0), (0, -1)][a]
        nr, nc = int(np.clip(r + dr, 0, ROWS - 1)), int(np.clip(c + dc, 0, COLS - 1))
        reward = 10.0 if (nr, nc) == (0, 7) else -0.08
        td_target = reward + (0.0 if reward > 0 else gamma * np.max(Q[nr, nc]))
        Q[r, c, a] += alpha * (td_target - Q[r, c, a])
        r, c = nr, nc
        if (r, c) == (0, 7):
            break

print("Max Q at start state:", np.max(Q[5, 0]))
`,
      };
    }
  }
}
