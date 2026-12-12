"""
run_experiment_v2_camready.py
Camera-Ready Experimental Extensions for TAIMMA 2027 Paper 236:
"Lineage-Aware Anomaly Detection on Active Metadata Graphs:
 When Does Graph Structure Help Data Fabric-Mesh Business Intelligence?"

Directly addresses all empirical reviewer comments from R1, R2, and R3:
  1. [R1 #2] Granular Breakdown by Pipeline Hop Depth (Hops 0-3) and Anomaly Type
     (Normal, Schema Drift, Critical Degradation), prominently reporting the tuned
     Logistic Neighbor-Feature baseline alongside Rules, LP, Perceptron, GCN, and GAT.
  2. [R2b, R3 #12] Post-Hoc Label Propagation (LP) baseline smoothing local Perceptron
     probabilities over the normalized lineage operator A_hat (tuned on validation split).
  3. [R2a, R3 #4, #5] Second Propagation Simulator (Stochastic & Filtered Inheritance):
     Forward edges transmit faults probabilistically (p_trans = 0.75) with non-linear
     signal jitter, and wrangling operators sanitize Schema Drift with p_sanitize = 0.20
     so descendants do NOT deterministically inherit source labels.
  4. [R3 #10] Structured Lineage Corruption Modes at 20% and 50% (test_only & train_and_test):
     (a) Missing Edges (catalog deletion), (b) Reversed Edges (direction parser errors),
     and (c) Random Rewiring (stale/spurious dependencies).
  5. [R3 #8, #9, #13] Complete Scaling Study (N = 24, 96, 384, 1536):
     - Reconciles N=24 to use the exact 30-edge reference graph (fixing 29 vs. 30 edges).
     - Adds GAT to the scaling table via memory-safe padded-neighbor sparse aggregation.
     - Diagnoses the N=1,536 GCN collapse by contrasting Fixed-Source injection (64x
       anomaly sparsity drop) against Proportional-Source injection (constant ~13% base rate).
  6. [R3 #11, #16] Guarantees identical per-seed (X, Y) realizations across all detectors,
     and outputs 95% confidence intervals, paired t-tests, and Wilcoxon signed-rank tests
     for both GCN and GAT against every baseline.

Dependencies: numpy, scipy, scikit-learn, autograd
Usage:
    python run_experiment_v2_camready.py all
  Or run individual stages:
    python run_experiment_v2_camready.py granular
    python run_experiment_v2_camready.py stochastic
    python run_experiment_v2_camready.py lineage
    python run_experiment_v2_camready.py scale

Outputs:
    results_camready/<stage>.json
    results_camready/camready_summary_tables.md
"""

import itertools
import json
import os
import sys
import time
import numpy as np
import autograd.numpy as anp
from autograd import grad
from scipy import stats
from sklearn.metrics import f1_score, roc_auc_score

# =============================================================================
# 1. PATHS, CONSTANTS, AND REFERENCE 24-NODE / 30-EDGE LINEAGE GRAPH
# =============================================================================
HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "results_camready")
os.makedirs(OUT_DIR, exist_ok=True)

T, N, D, C = 500, 24, 6, 3
TRAIN, VAL = 300, 375  # Strict chronological split: 300 train / 75 val / 125 test
HOP_COEF = [0.65, 0.45, 0.30]
SEEDS = 30
CW = np.array([1.0, 2.2, 2.8], dtype=np.float32)

# Exact 30 directed lineage edges across 4 pipeline stages:
# Stage 0 (Hop 0): Sources 0..7 | Stage 1 (Hop 1): Wrangling 8..13
# Stage 2 (Hop 2): Products 14..19 | Stage 3 (Hop 3): Executive Marts 20..23
EDGES = [
    (0, 8), (1, 8), (2, 9), (3, 10), (4, 11), (5, 11), (6, 9), (6, 12), (7, 13), (3, 12),
    (8, 14), (8, 15), (9, 18), (10, 14), (10, 15), (11, 16), (11, 17), (12, 18), (13, 19), (11, 19),
    (14, 22), (15, 22), (16, 20), (16, 21), (17, 20), (18, 21), (19, 23), (20, 23), (21, 23), (22, 23),
]
assert len(EDGES) == 30, "Reference 24-node graph must contain exactly 30 directed edges."

STAGE_SLICES = {
    "hop0_source": slice(0, 8),
    "hop1_wrangle": slice(8, 14),
    "hop2_product": slice(14, 20),
    "hop3_mart": slice(20, 24),
}

LEARNED = ["logistic", "mlp", "temporal", "gcn", "gat"]
ALL_DETECTORS = ["rules", "rules_lineage", "label_prop"] + LEARNED
GRID = list(itertools.product([0.003, 0.01, 0.03], [16, 32], [1e-4, 1e-3]))


def load_real_profiles():
    """Locate and load real_profiles.npy (shape 500 x 8 x 6) from common project paths."""
    candidates = [
        os.path.join(HERE, "real_profiles.npy"),
        os.path.join(HERE, "Claude_Working", "05_experiment_v2", "real_profiles.npy"),
        os.path.join(os.path.dirname(HERE), "real_profiles.npy"),
    ]
    for path in candidates:
        if os.path.exists(path):
            arr = np.load(path)
            print(f"[INFO] Loaded real source profiles from: {path} (shape={arr.shape})")
            return arr.astype(np.float32)
    raise FileNotFoundError(
        "Could not find 'real_profiles.npy'. Place this script next to 'real_profiles.npy' "
        "or run 'extract_real_profiles.py' first."
    )


def load_or_tune_cfg(real_profiles):
    """Reuse existing results_v2/tune.json if available, else run the shared 12-config grid."""
    candidates = [
        os.path.join(HERE, "results_v2", "tune.json"),
        os.path.join(OUT_DIR, "tune.json"),
        os.path.join(HERE, "Claude_Working", "05_experiment_v2", "results_v2", "tune.json"),
    ]
    for path in candidates:
        if os.path.exists(path):
            c = json.load(open(path, "r", encoding="utf-8"))
            cfg = {k: (c[k]["lr"], c[k]["hidden"], c[k]["wd"]) for k in LEARNED}
            print(f"[INFO] Loaded tuned hyperparameters from: {path}")
            return cfg

    print("[INFO] tune.json not found; running shared 12-configuration validation grid...")
    A = build_A(EDGES, N)
    A_hat = normalize(A)
    M = ((A > 0).astype(np.float32) + np.eye(N, dtype=np.float32))
    res = {}
    for kind in LEARNED:
        scores = []
        for (lr, hid, wd) in GRID:
            vals = []
            for seed in range(3):
                X, Y = generate_deterministic(seed, real=real_profiles)
                Xn = standardize(X)
                Xi = inputs_for(kind, Xn, A_hat)
                mdl = Model(kind, Xi.shape[-1], hid, np.random.RandomState(1000 + seed), A_hat, M)
                vals.append(mdl.fit(Xi[:TRAIN], Y[:TRAIN], Xi[TRAIN:VAL], Y[TRAIN:VAL], lr, wd, CW))
            scores.append((float(np.mean(vals)), lr, hid, wd))
        best = max(scores)
        res[kind] = {"lr": best[1], "hidden": best[2], "wd": best[3], "val_f1": best[0] * 100.0}
        print(f"  [tune] {kind:9s} -> lr={best[1]}, h={best[2]}, wd={best[3]} (val F1={best[0]*100:.2f}%)")
    with open(os.path.join(OUT_DIR, "tune.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    return {k: (res[k]["lr"], res[k]["hidden"], res[k]["wd"]) for k in LEARNED}


# =============================================================================
# 2. GRAPH OPERATORS & SPARSE PADDED-NEIGHBOR STRUCTURES (FAST SCALING)
# =============================================================================
def build_A(edges, n):
    """Build asymmetric weighted adjacency matrix (1.0 forward, 0.5 reverse)."""
    A = np.zeros((n, n), dtype=np.float32)
    for u, v in edges:
        A[u, v] = 1.0
        if A[v, u] == 0.0:
            A[v, u] = 0.5
    return A


def normalize(A):
    """Symmetric degree normalization of A + I_N (Eq. 2)."""
    At = A + np.eye(A.shape[0], dtype=np.float32)
    d = At.sum(axis=1)
    d_inv_sqrt = np.where(d > 0, d ** -0.5, 0.0)
    return ((d_inv_sqrt[:, None] * At) * d_inv_sqrt[None, :]).astype(np.float32)


def build_padded_neighbors(A_hat, M):
    """
    Converts sparse adjacency A_hat and binary mask M into padded neighbor tables
    of shape (N, K_max) so GCN and GAT run in O(B * N * K_max * F) instead of O(B * N^2 * F).
    Mathematically identical to dense matmul while using ~50x less RAM at N=1,536.
    """
    n = A_hat.shape[0]
    nbr_lists = [np.where(M[i] > 0)[0] for i in range(n)]
    k_max = max(len(lst) for lst in nbr_lists)
    nbr_idx = np.zeros((n, k_max), dtype=np.int64)
    nbr_a = np.zeros((n, k_max), dtype=np.float32)
    nbr_m = np.zeros((n, k_max), dtype=np.float32)
    for i, lst in enumerate(nbr_lists):
        L = len(lst)
        nbr_idx[i, :L] = lst
        nbr_a[i, :L] = A_hat[i, lst]
        nbr_m[i, :L] = 1.0
    return nbr_idx, nbr_a, nbr_m


def descendants(edges, n):
    """Compute shortest forward hop distance from each node to all reachable descendants."""
    fwd = {i: [] for i in range(n)}
    for u, v in edges:
        fwd[u].append(v)
    out = {}
    for s in range(n):
        dist = {s: 0}
        q = [s]
        while q:
            u = q.pop(0)
            for v in fwd[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        del dist[s]
        out[s] = dist
    return out


# =============================================================================
# 3. DATA GENERATORS (SIMULATOR 1: DETERMINISTIC; SIMULATOR 2: STOCHASTIC)
# =============================================================================
def generate_deterministic(seed, att=1.0, rate=0.35, edges=EDGES, n=N, real=None, n_src=8, n_inject_override=None):
    """
    Simulator 1 (original v2 protocol):
    Source nodes carry 100% real UCI profiles. Downstream nodes carry baseline noise.
    Anomalies propagate deterministically to all forward descendants with hop decay.
    If n_inject_override is provided (int), injects exactly that many root sources per
    anomalous window (used in Proportional-Source scaling diagnostics).
    """
    rng = np.random.RandomState(seed)
    desc = descendants(edges, n)
    X = np.zeros((T, n, D), dtype=np.float32)
    Y = np.zeros((T, n), dtype=np.int64)
    for t in range(T):
        base = np.abs(rng.normal(0.05, 0.03, size=(n, D)))
        if real is not None:
            base[:n_src] = real[t]
        labels = np.zeros(n, dtype=np.int64)
        if rng.rand() < rate:
            kind = 1 if rng.rand() < 0.6 else 2
            k_src = n_inject_override if n_inject_override is not None else rng.randint(1, 3)
            k_src = min(k_src, n_src)
            srcs = rng.choice(range(n_src), size=k_src, replace=False)
            for s in srcs:
                labels[s] = kind
                sig = np.zeros(D)
                if kind == 1:
                    sig[1] = rng.uniform(0.35, 0.65)
                    sig[2] = rng.uniform(0.25, 0.50)
                else:
                    sig[0] = rng.uniform(0.50, 0.85)
                    sig[5] = rng.uniform(0.40, 0.75)
                base[s] += sig
                for v, h in desc[s].items():
                    labels[v] = kind
                    base[v] += att * HOP_COEF[min(h, 3) - 1] * sig + rng.normal(0, 0.02, D)
        if rng.rand() < 0.25:
            j = rng.randint(0, n)
            if labels[j] == 0:
                base[j, rng.randint(0, D)] += rng.uniform(0.25, 0.40)
        X[t] = np.clip(base, 0.0, 2.0)
        Y[t] = labels
    return X, Y


def generate_stochastic(
    seed,
    att=1.0,
    rate=0.35,
    p_trans=0.75,
    p_sanitize=0.20,
    edges=EDGES,
    n=N,
    real=None,
    n_src=8,
):
    """
    Simulator 2 (R2a, R3 #4 & #5 — Independent Stochastic & Filtered Propagation):
    Descendants do NOT deterministically inherit source labels:
      - Each forward edge transmits an active fault with probability p_trans (0.75).
      - Wrangling operators (nodes 8..13) sanitize Schema Drift with probability p_sanitize
        (0.20), halting further downstream spread along that branch.
      - Transmitted signal amplitude undergoes non-linear multiplicative jitter U(0.7, 1.3).
    """
    rng = np.random.RandomState(seed)
    fwd = {i: [] for i in range(n)}
    for u, v in edges:
        fwd[u].append(v)

    X = np.zeros((T, n, D), dtype=np.float32)
    Y = np.zeros((T, n), dtype=np.int64)
    for t in range(T):
        base = np.abs(rng.normal(0.05, 0.03, size=(n, D)))
        if real is not None:
            base[:n_src] = real[t]
        labels = np.zeros(n, dtype=np.int64)

        if rng.rand() < rate:
            kind = 1 if rng.rand() < 0.6 else 2
            srcs = rng.choice(range(n_src), size=rng.randint(1, 3), replace=False)
            for s in srcs:
                labels[s] = kind
                sig = np.zeros(D)
                if kind == 1:
                    sig[1] = rng.uniform(0.35, 0.65)
                    sig[2] = rng.uniform(0.25, 0.50)
                else:
                    sig[0] = rng.uniform(0.50, 0.85)
                    sig[5] = rng.uniform(0.40, 0.75)
                base[s] += sig

                # Hop-by-hop stochastic BFS propagation with wrangling sanitization
                frontier = [(s, 0)]
                visited = {s}
                while frontier:
                    u, h = frontier.pop(0)
                    # Wrangling nodes (8..13) can sanitize Schema Drift before forwarding
                    if kind == 1 and (8 <= u < 14) and (rng.rand() < p_sanitize):
                        continue
                    for v in fwd[u]:
                        if v not in visited and (rng.rand() < p_trans):
                            visited.add(v)
                            nh = h + 1
                            labels[v] = kind
                            jitter = rng.uniform(0.70, 1.30)
                            base[v] += att * HOP_COEF[min(nh, 3) - 1] * jitter * sig + rng.normal(0, 0.02, D)
                            frontier.append((v, nh))

        if rng.rand() < 0.25:
            j = rng.randint(0, n)
            if labels[j] == 0:
                base[j, rng.randint(0, D)] += rng.uniform(0.25, 0.40)
        X[t] = np.clip(base, 0.0, 2.0)
        Y[t] = labels
    return X, Y


def standardize(X):
    """Train-only z-score standardization (windows 0..TRAIN-1)."""
    mu = X[:TRAIN].mean((0, 1), keepdims=True)
    sd = X[:TRAIN].std((0, 1), keepdims=True) + 1e-6
    return ((X - mu) / sd).astype(np.float32)


def temporal_stack(Xn, K=3):
    """Chronological context stack: window t observes t, t-1, t-2."""
    parts = [np.roll(Xn, k, axis=0) for k in range(K)]
    for k in range(1, K):
        parts[k][:k] = Xn[:1]
    return np.concatenate(parts, axis=-1)


# =============================================================================
# 4. METRICS (OVERALL + PER-HOP DEPTH + PER-ANOMALY CLASS)
# =============================================================================
def compute_metrics(Y, Z, n_src=8, detailed=False):
    """Compute overall Macro F1, AUROC, FPR, Blast-Radius F1, plus optional hop/class F1."""
    y = Y.flatten()
    z = Z.reshape(-1, C)
    p = z.argmax(1)
    out = {"f1": f1_score(y, p, average="macro") * 100.0}
    try:
        out["auroc"] = roc_auc_score(np.eye(C)[y], z, average="macro", multi_class="ovr") * 100.0
    except ValueError:
        out["auroc"] = float("nan")
    out["fpr"] = ((p != 0) & (y == 0)).sum() / max(1, (y == 0).sum()) * 100.0

    # Blast-radius localization F1 over downstream nodes in anomalous windows
    P = Z.argmax(-1)
    pr, rc, f1s = [], [], []
    for t in range(Y.shape[0]):
        if Y[t].max() == 0:
            continue
        tb = set(np.where(Y[t, n_src:] != 0)[0])
        pb = set(np.where(P[t, n_src:] != 0)[0])
        tp = len(tb & pb)
        prec = tp / len(pb) if pb else (1.0 if not tb else 0.0)
        rec = tp / len(tb) if tb else 1.0
        pr.append(prec)
        rc.append(rec)
        f1s.append(0.0 if prec + rec == 0 else 2.0 * prec * rec / (prec + rec))
    out["blast_precision"] = float(np.mean(pr) * 100.0) if pr else 100.0
    out["blast_recall"] = float(np.mean(rc) * 100.0) if rc else 100.0
    out["blast_f1"] = float(np.mean(f1s) * 100.0) if f1s else 100.0

    if detailed and Y.shape[1] == 24:
        # Per-class F1: Normal (0), Schema Drift (1), Critical Degradation (2)
        per_cls = f1_score(y, p, labels=[0, 1, 2], average=None, zero_division=0) * 100.0
        out["cls_normal_f1"] = float(per_cls[0])
        out["cls_drift_f1"] = float(per_cls[1])
        out["cls_critical_f1"] = float(per_cls[2])

        # Per-pipeline-depth Macro F1 (Hops 0, 1, 2, 3)
        for stage_name, sl in STAGE_SLICES.items():
            ys = Y[:, sl].flatten()
            ps = P[:, sl].flatten()
            out[f"{stage_name}_f1"] = float(f1_score(ys, ps, average="macro", zero_division=0) * 100.0)

    return out


# =============================================================================
# 5. DETECTORS: RULES, LINEAGE-RULES, LABEL PROPAGATION, AND LEARNED MODELS
# =============================================================================
def rules(Xraw, thr):
    tc, td = thr
    z = np.tile(np.array([0.85, 0.10, 0.05], dtype=np.float32), (*Xraw.shape[:2], 1))
    crit = (Xraw[..., 0] > tc) | (Xraw[..., 5] > tc)
    drift = ((Xraw[..., 1] > td) | (Xraw[..., 2] > td)) & ~crit
    z[drift] = [0.15, 0.75, 0.10]
    z[crit] = [0.10, 0.15, 0.75]
    return z


def rules_lineage(Xraw, thr, desc, n_src=8):
    z = rules(Xraw, thr)
    P = z.argmax(-1)
    out = z.copy()
    for t in range(Xraw.shape[0]):
        for s in range(n_src):
            if P[t, s] != 0:
                for v in desc[s]:
                    out[t, v] = z[t, s]
    return out


def tune_rules(Xraw, Y, fn):
    best, arg = -1.0, None
    for tc in [0.15, 0.2, 0.25, 0.3, 0.35, 0.45]:
        for td in [0.1, 0.15, 0.2, 0.22, 0.25, 0.3]:
            f = f1_score(
                Y[TRAIN:VAL].flatten(),
                fn(Xraw[TRAIN:VAL], (tc, td)).argmax(-1).flatten(),
                average="macro",
            )
            if f > best:
                best, arg = f, (tc, td)
    return arg


def label_propagation(Z0, A_hat, gamma, steps):
    """
    Post-hoc iterative Label Propagation (R2b, R3 #12):
    Z^(k+1) = (1 - gamma) * Z^(0) + gamma * (A_hat @ Z^(k))
    """
    Z = Z0.copy()
    for _ in range(steps):
        Z = (1.0 - gamma) * Z0 + gamma * np.matmul(A_hat, Z)
    Z = np.clip(Z, 1e-8, 1.0)
    Z = Z / Z.sum(axis=-1, keepdims=True)
    return Z.astype(np.float32)


def tune_label_propagation(Z0_val, Y_val, A_hat):
    """Tune (gamma, steps) on validation windows 301-375 using validation Macro F1."""
    best_f1, best_cfg = -1.0, (0.3, 2)
    yv = Y_val.flatten()
    for gamma in [0.0, 0.15, 0.30, 0.45, 0.60, 0.75]:
        for steps in [1, 2, 3]:
            Zp = label_propagation(Z0_val, A_hat, gamma, steps)
            f = f1_score(yv, Zp.argmax(-1).flatten(), average="macro")
            if f > best_f1:
                best_f1, best_cfg = f, (gamma, steps)
    return best_cfg


def init_w(rng, shape):
    return (rng.randn(*shape) * np.sqrt(2.0 / shape[0])).astype(np.float32)


def softmax(l):
    l = l - anp.max(l, -1, keepdims=True)
    e = anp.exp(l)
    return e / anp.sum(e, -1, keepdims=True)


def relu(x):
    return anp.maximum(0.0, x)


class Model:
    """
    Unified autograd model supporting: logistic | mlp | temporal | gcn | gat.
    Uses dense operators for small graphs (N <= 100) and mathematically equivalent
    padded-neighbor sparse operators for large graphs (N > 100) so GAT scales cleanly
    to N = 1,536 on a laptop CPU.
    """
    def __init__(self, kind, in_dim, hidden, rng, A_hat=None, mask=None, use_sparse=False):
        self.kind = kind
        self.A = A_hat
        self.M = mask
        self.use_sparse = use_sparse
        if use_sparse and A_hat is not None and mask is not None:
            self.nbr_idx, self.nbr_a, self.nbr_m = build_padded_neighbors(A_hat, mask)
        else:
            self.nbr_idx = self.nbr_a = self.nbr_m = None

        if kind == "logistic":
            self.p = {"W": init_w(rng, (in_dim, C)), "b": np.zeros(C, np.float32)}
        elif kind == "gat":
            self.p = {
                "W0": init_w(rng, (in_dim, hidden)), "b0": np.zeros(hidden, np.float32),
                "a0": init_w(rng, (2 * hidden, 1)),
                "W1": init_w(rng, (hidden, C)), "b1": np.zeros(C, np.float32),
                "a1": init_w(rng, (2 * C, 1)),
            }
        else:
            self.p = {
                "W0": init_w(rng, (in_dim, hidden)), "b0": np.zeros(hidden, np.float32),
                "W1": init_w(rng, (hidden, C)), "b1": np.zeros(C, np.float32),
            }

    def set_graph(self, A_hat, mask):
        self.A = A_hat
        self.M = mask
        if self.use_sparse:
            self.nbr_idx, self.nbr_a, self.nbr_m = build_padded_neighbors(A_hat, mask)

    def _gcn_agg(self, X):
        if not self.use_sparse:
            return anp.matmul(self.A, X)
        X_nbr = X[:, self.nbr_idx, :]  # (B, N, K_max, F)
        return anp.sum(self.nbr_a[None, :, :, None] * X_nbr, axis=2)

    def _att(self, H, a):
        F = H.shape[-1]
        s = anp.matmul(H, a[:F])  # (B, N, 1)
        r = anp.matmul(H, a[F:])  # (B, N, 1)
        if not self.use_sparse:
            e = anp.where(self.M[None] > 0, s + anp.transpose(r, (0, 2, 1)), -1e9)
            e = anp.maximum(0.2 * e, e)
            e = e - anp.max(e, -1, keepdims=True)
            w = anp.exp(e) * self.M[None]
            w = w / (anp.sum(w, -1, keepdims=True) + 1e-9)
            return anp.matmul(w, H)

        # Sparse padded-neighbor GAT (exact match to dense attention, O(B * N * K_max * F))
        r_nbr = r[:, self.nbr_idx, 0]  # (B, N, K_max)
        e = s + r_nbr
        e = anp.maximum(0.2 * e, e)
        e = anp.where(self.nbr_m[None, :, :] > 0, e, -1e9)
        e = e - anp.max(e, axis=-1, keepdims=True)
        w = anp.exp(e) * self.nbr_m[None, :, :]
        w = w / (anp.sum(w, axis=-1, keepdims=True) + 1e-9)
        H_nbr = H[:, self.nbr_idx, :]  # (B, N, K_max, F)
        return anp.sum(w[:, :, :, None] * H_nbr, axis=2)

    def forward(self, p, X):
        if self.kind == "logistic":
            return softmax(anp.matmul(X, p["W"]) + p["b"])
        if self.kind == "gcn":
            H = relu(anp.matmul(self._gcn_agg(X), p["W0"]) + p["b0"])
            return softmax(anp.matmul(self._gcn_agg(H), p["W1"]) + p["b1"])
        if self.kind == "gat":
            H = relu(self._att(anp.matmul(X, p["W0"]), p["a0"]) + p["b0"])
            return softmax(self._att(anp.matmul(H, p["W1"]), p["a1"]) + p["b1"])
        H = relu(anp.matmul(X, p["W0"]) + p["b0"])
        return softmax(anp.matmul(H, p["W1"]) + p["b1"])

    def loss(self, p, X, Yoh, w, wd):
        Z = self.forward(p, X)
        ce = -anp.mean(w * anp.sum(Yoh * anp.log(Z + 1e-8), -1))
        reg = sum(anp.sum(v ** 2) for k, v in p.items() if k.startswith("W") or k.startswith("a"))
        return ce + 0.5 * wd * reg

    def fit(self, X, Y, Xv, Yv, lr, wd, cw, epochs=500, patience=30, batch_size=None):
        Yoh = np.eye(C, dtype=np.float32)[Y]
        w = cw[Y]
        g = grad(self.loss)
        m = {k: np.zeros_like(v) for k, v in self.p.items()}
        v2 = {k: np.zeros_like(v) for k, v in self.p.items()}
        best, best_p, bad = -1.0, None, 0
        n_tr = X.shape[0]
        step = 0

        for ep in range(1, epochs + 1):
            if batch_size is None or batch_size >= n_tr:
                step += 1
                gr = g(self.p, X, Yoh, w, wd)
                for k in self.p:
                    m[k] = 0.9 * m[k] + 0.1 * gr[k]
                    v2[k] = 0.999 * v2[k] + 0.001 * gr[k] ** 2
                    self.p[k] = self.p[k] - lr * (m[k] / (1 - 0.9 ** step)) / (
                        np.sqrt(v2[k] / (1 - 0.999 ** step)) + 1e-8
                    )
            else:
                for start in range(0, n_tr, batch_size):
                    step += 1
                    sl = slice(start, min(start + batch_size, n_tr))
                    gr = g(self.p, X[sl], Yoh[sl], w[sl], wd)
                    for k in self.p:
                        m[k] = 0.9 * m[k] + 0.1 * gr[k]
                        v2[k] = 0.999 * v2[k] + 0.001 * gr[k] ** 2
                        self.p[k] = self.p[k] - lr * (m[k] / (1 - 0.9 ** step)) / (
                            np.sqrt(v2[k] / (1 - 0.999 ** step)) + 1e-8
                        )

            if ep % 5 == 0:
                f = f1_score(
                    Yv.flatten(),
                    np.asarray(self.forward(self.p, Xv)).argmax(-1).flatten(),
                    average="macro",
                )
                if f > best + 1e-4:
                    best, best_p, bad = f, {k: v.copy() for k, v in self.p.items()}, 0
                else:
                    bad += 1
                    if bad >= patience // 5:
                        break
        self.p = best_p if best_p is not None else self.p
        self.epochs_run = ep
        return best


def inputs_for(kind, Xn, A_hat):
    if kind == "logistic":
        return np.concatenate([Xn, A_hat @ Xn, A_hat @ (A_hat @ Xn)], -1)
    if kind == "temporal":
        return temporal_stack(Xn)
    return Xn


# =============================================================================
# 6. UNIFIED SETTING RUNNER (SHARED PER-SEED REALIZATIONS + PAIRED TESTS)
# =============================================================================
def summarize_runs(R, seeds):
    S = {}
    for k, d in R.items():
        S[k] = {}
        for mk, v in d.items():
            arr = np.array(v, dtype=np.float64)
            sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            ci = float(stats.t.ppf(0.975, len(arr) - 1) * sd / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
            S[k][mk] = {"mean": float(np.mean(arr)), "std": sd, "ci95": ci}
    if seeds >= 5:
        for ref in ["gcn", "gat"]:
            if ref not in R:
                continue
            S[f"_tests_{ref}_vs"] = {}
            a = np.array(R[ref]["f1"])
            for k in R:
                if k == ref:
                    continue
                b = np.array(R[k]["f1"])
                tt = stats.ttest_rel(a, b)
                wx = stats.wilcoxon(a, b) if np.any(a != b) else None
                S[f"_tests_{ref}_vs"][k] = {
                    "diff_mean": float((a - b).mean()),
                    "t_p": float(tt.pvalue),
                    "wilcoxon_p": float(wx.pvalue) if wx else 1.0,
                }
    return S


def run_benchmark_setting(
    real_profiles,
    cfg,
    simulator="deterministic",
    att=1.0,
    seeds=SEEDS,
    edges=EDGES,
    model_edges=None,
    test_edges=None,
    detailed=False,
    seed0=0,
    verbose=True,
):
    """
    Generates ONE identical (X, Y) realization per seed and evaluates all 8 detectors
    on that exact same realization to guarantee valid paired significance tests (R3 #11).
    """
    model_edges = edges if model_edges is None else model_edges
    A = build_A(model_edges, N)
    A_hat = normalize(A)
    M = ((A > 0).astype(np.float32) + np.eye(N, dtype=np.float32))
    desc = descendants(model_edges, N)

    if test_edges is not None:
        A_te_raw = build_A(test_edges, N)
        A_te = normalize(A_te_raw)
        M_te = ((A_te_raw > 0).astype(np.float32) + np.eye(N, dtype=np.float32))
        desc_te = descendants(test_edges, N)
    else:
        A_te, M_te, desc_te = A_hat, M, desc

    R = {k: {} for k in ALL_DETECTORS}
    for seed in range(seed0, seed0 + seeds):
        if simulator == "deterministic":
            X, Y = generate_deterministic(seed, att=att, edges=edges, n=N, real=real_profiles)
        else:
            X, Y = generate_stochastic(seed, att=att, edges=edges, n=N, real=real_profiles)
        Xn = standardize(X)
        rng = np.random.RandomState(1000 + seed)
        outs = {}

        # 1. Tuned Rules
        thr = tune_rules(X, Y, rules)
        t0 = time.perf_counter()
        outs["rules"] = (rules(X[VAL:], thr), time.perf_counter() - t0)

        # 2. Rules + Lineage
        thr2 = tune_rules(X, Y, lambda x, th: rules_lineage(x, th, desc))
        t0 = time.perf_counter()
        outs["rules_lineage"] = (rules_lineage(X[VAL:], thr2, desc_te, 8), time.perf_counter() - t0)

        # 3. Learned models (logistic, mlp, temporal, gcn, gat)
        mlp_val_probs, mlp_test_probs = None, None
        for kind in LEARNED:
            lr, hid, wd = cfg[kind]
            Xi = inputs_for(kind, Xn, A_hat)
            mdl = Model(kind, Xi.shape[-1], hid, rng, A_hat, M)
            mdl.fit(Xi[:TRAIN], Y[:TRAIN], Xi[TRAIN:VAL], Y[TRAIN:VAL], lr, wd, CW)
            if kind == "mlp":
                mlp_val_probs = np.asarray(mdl.forward(mdl.p, Xi[TRAIN:VAL]))
            if test_edges is not None:
                mdl.set_graph(A_te, M_te)
                Xi = inputs_for(kind, Xn, A_te)
            t0 = time.perf_counter()
            Z = np.asarray(mdl.forward(mdl.p, Xi[VAL:]))
            outs[kind] = (Z, time.perf_counter() - t0)
            if kind == "mlp":
                mlp_test_probs = Z

        # 4. Post-Hoc Label Propagation on top of tuned Perceptron probabilities
        gamma, steps = tune_label_propagation(mlp_val_probs, Y[TRAIN:VAL], A_hat)
        t0 = time.perf_counter()
        Z_lp = label_propagation(mlp_test_probs, A_te, gamma, steps)
        outs["label_prop"] = (Z_lp, time.perf_counter() - t0)

        for k, (Z, lat) in outs.items():
            mm = compute_metrics(Y[VAL:], Z, n_src=8, detailed=detailed)
            mm["latency_ms"] = lat / (T - VAL) * 1000.0
            for mk, mv in mm.items():
                R[k].setdefault(mk, []).append(float(mv))

        if verbose and ((seed - seed0 + 1) % 10 == 0 or seeds <= 5):
            print(
                f"  [{simulator} att={att}] seed {seed:2d}  "
                + "  ".join(f"{k}={R[k]['f1'][-1]:5.1f}" for k in ["logistic", "mlp", "label_prop", "gcn", "gat"]),
                flush=True,
            )

    summary = summarize_runs(R, seeds)
    summary["_per_seed"] = R
    return summary


# =============================================================================
# 7. STAGE 1: GRANULAR BREAKDOWN BY HOP DEPTH & ANOMALY TYPE (R1 #2 + R3 #12)
# =============================================================================
def stage_granular(real_profiles, cfg):
    print("\n=== STAGE 1: Granular Breakdown (Hop Depth & Anomaly Type) + Label Propagation ===")
    out = {}
    for att in [1.0, 0.25]:
        key = f"att_{att}"
        out[key] = run_benchmark_setting(
            real_profiles, cfg, simulator="deterministic", att=att, seeds=SEEDS, detailed=True
        )
    return out


# =============================================================================
# 8. STAGE 2: SECOND PROPAGATION SIMULATOR — STOCHASTIC & FILTERED (R2a, R3 #4-5)
# =============================================================================
def stage_stochastic(real_profiles, cfg):
    print("\n=== STAGE 2: Second Simulator (Stochastic p_trans=0.75, Sanitization p=0.20) ===")
    out = {}
    for att in [1.0, 0.25]:
        key = f"stochastic_att_{att}"
        out[key] = run_benchmark_setting(
            real_profiles, cfg, simulator="stochastic", att=att, seeds=SEEDS, detailed=True
        )
    return out


# =============================================================================
# 9. STAGE 3: STRUCTURED LINEAGE CORRUPTION MODES (R3 #10)
# =============================================================================
def corrupt_edges_structured(mode, frac, seed):
    """
    Three distinct real-world lineage catalog failure modes:
      - 'missing':  drops frac of true edges (incomplete catalog extraction)
      - 'reversed': flips direction (u, v) -> (v, u) on frac of true edges (parser inversion)
      - 'rewired':  replaces frac of true edges with random forward pairs (stale lineage)
    """
    rng = np.random.RandomState(seed)
    edges = list(EDGES)
    k = int(round(frac * len(edges)))
    chosen = set(rng.choice(len(edges), size=k, replace=False))

    if mode == "missing":
        return [e for i, e in enumerate(edges) if i not in chosen]

    if mode == "reversed":
        return [(v, u) if i in chosen else (u, v) for i, (u, v) in enumerate(edges)]

    if mode == "rewired":
        kept = [e for i, e in enumerate(edges) if i not in chosen]
        stage_of = lambda i: 0 if i < 8 else 1 if i < 14 else 2 if i < 20 else 3
        while len(kept) < len(edges):
            u, v = int(rng.randint(0, N)), int(rng.randint(0, N))
            if stage_of(u) < stage_of(v) and (u, v) not in kept:
                kept.append((u, v))
        return kept

    raise ValueError(f"Unknown corruption mode: {mode}")


def stage_lineage(real_profiles, cfg):
    print("\n=== STAGE 3: Structured Lineage Corruption (Missing, Reversed, Rewired) ===")
    out = {}
    for corrupt_type in ["missing", "reversed", "rewired"]:
        for frac in [0.2, 0.5]:
            for eval_mode in ["test_only", "train_and_test"]:
                tag = f"{corrupt_type}_{eval_mode}_{frac}"
                print(f"  [lineage] running {tag} ({SEEDS} seeds)...", flush=True)
                accum = None
                for seed in range(SEEDS):
                    bad = corrupt_edges_structured(corrupt_type, frac, 500 + seed)
                    S = run_benchmark_setting(
                        real_profiles,
                        cfg,
                        simulator="deterministic",
                        att=1.0,
                        seeds=1,
                        edges=EDGES,
                        model_edges=EDGES if eval_mode == "test_only" else bad,
                        test_edges=bad,
                        detailed=False,
                        seed0=seed,
                        verbose=False,
                    )
                    if accum is None:
                        accum = {k: {mk: [] for mk in v} for k, v in S["_per_seed"].items()}
                    for k, v in S["_per_seed"].items():
                        for mk, vals in v.items():
                            accum[k][mk].extend(vals)
                out[tag] = summarize_runs(accum, SEEDS)
    return out


# =============================================================================
# 10. STAGE 4: COMPLETE SCALING STUDY (ADD GAT + FIX 29/30 + COLLAPSE DIAGNOSIS)
# =============================================================================
def layered_graph(n, rng):
    """
    For N = 24, returns the EXACT 30-edge reference graph EDGES (reconciling R3 #13).
    For N > 24, constructs a layered DAG preserving the 8:6:6:4 stage ratio and ~1.25 edges/node.
    """
    if n == 24:
        return list(EDGES), 8
    sizes = [round(n * f) for f in (8 / 24, 6 / 24, 6 / 24)]
    sizes.append(n - sum(sizes))
    bounds = np.cumsum([0] + sizes)
    edges = []
    for s in range(3):
        for u in range(bounds[s], bounds[s + 1]):
            n_out = 1 + (1 if rng.rand() < 0.25 else 0)
            targets = rng.choice(range(bounds[s + 1], bounds[s + 2]), size=n_out, replace=False)
            for v in targets:
                edges.append((int(u), int(v)))
    for v in range(bounds[1], n):
        if not any(e[1] == v for e in edges):
            s = next(i for i in range(3) if bounds[i + 1] <= v < bounds[i + 2])
            edges.append((int(rng.randint(bounds[s], bounds[s + 1])), int(v)))
    return edges, int(sizes[0])


def stage_scale(real_profiles, cfg):
    """
    Scaling study across N in [24, 96, 384, 1536] for Rules, Perceptron, GCN, and GAT.
    Runs TWO regimes to diagnose the N=1,536 GCN collapse (R3 #8 & #9):
      - 'fixed_source': 1-2 root sources regardless of N (positive rate drops 64x to <0.3%).
      - 'proportional_source': ~18.75% of source nodes injected (keeps positive rate ~13%).
    """
    print("\n=== STAGE 4: Scaling Study (N=24..1536, Adding GAT + Collapse Diagnosis) ===")
    out = {}
    for regime in ["fixed_source", "proportional_source"]:
        out[regime] = {}
        for n in [24, 96, 384, 1536]:
            rng = np.random.RandomState(7)
            edges, n_src = layered_graph(n, rng)
            real = np.tile(real_profiles, (1, int(np.ceil(n_src / 8)), 1))[:, :n_src] if n > 24 else real_profiles
            A = build_A(edges, n)
            A_hat = normalize(A)
            M = ((A > 0).astype(np.float32) + np.eye(n, dtype=np.float32))
            use_sparse = n > 100
            batch_sz = 60 if n >= 384 else None
            n_inj = None if regime == "fixed_source" else max(1, int(round(n_src * 0.1875)))

            rec = {}
            pos_rates = []
            for seed in range(3):
                X, Y = generate_deterministic(
                    seed, edges=edges, n=n, real=real, n_src=n_src, n_inject_override=n_inj
                )
                pos_rates.append(float((Y != 0).mean() * 100.0))
                Xn = standardize(X)

                # Rules
                thr = tune_rules(X, Y, rules)
                t0 = time.perf_counter()
                Zr = rules(X[VAL:], thr)
                lat_r = (time.perf_counter() - t0) / (T - VAL) * 1000.0
                rec.setdefault("rules", []).append((compute_metrics(Y[VAL:], Zr, n_src)["f1"], 0.0, lat_r))

                # Perceptron, GCN, and GAT
                for kind in ["mlp", "gcn", "gat"]:
                    lr, hid, wd = cfg[kind]
                    mdl = Model(
                        kind, D, hid, np.random.RandomState(1000 + seed),
                        A_hat=A_hat, mask=M, use_sparse=use_sparse
                    )
                    t0 = time.perf_counter()
                    mdl.fit(
                        Xn[:TRAIN], Y[:TRAIN], Xn[TRAIN:VAL], Y[TRAIN:VAL],
                        lr, wd, CW, epochs=350 if n >= 1536 else 500, patience=30, batch_size=batch_sz
                    )
                    tr_s = time.perf_counter() - t0
                    t0 = time.perf_counter()
                    Z = np.asarray(mdl.forward(mdl.p, Xn[VAL:]))
                    lat_ms = (time.perf_counter() - t0) / (T - VAL) * 1000.0
                    rec.setdefault(kind, []).append((compute_metrics(Y[VAL:], Z, n_src)["f1"], tr_s, lat_ms))

                print(
                    f"  [scale:{regime}] n={n:4d} (E={len(edges):4d}, pos={pos_rates[-1]:4.2f}%) "
                    f"seed={seed} " + " ".join(f"{k}={v[-1][0]:5.1f}" for k, v in rec.items()),
                    flush=True,
                )

            out[regime][str(n)] = {
                "edges": len(edges),
                "pos_rate_pct": float(np.mean(pos_rates)),
                **{
                    k: {
                        "f1_mean": float(np.mean([r[0] for r in v])),
                        "f1_std": float(np.std([r[0] for r in v], ddof=1)),
                        "train_s": float(np.mean([r[1] for r in v])),
                        "infer_ms": float(np.mean([r[2] for r in v])),
                    }
                    for k, v in rec.items()
                },
            }
    return out


# =============================================================================
# 11. MARKDOWN SUMMARY GENERATOR (READY FOR CAMERA-READY TABLES)
# =============================================================================
def write_markdown_summary():
    """Reads all JSON files in results_camready/ and writes clean Markdown tables."""
    lines = ["# TAIMMA 2027 Paper 236 — Camera-Ready Empirical Summary\n"]

    def load_j(name):
        p = os.path.join(OUT_DIR, f"{name}.json")
        return json.load(open(p, "r", encoding="utf-8")) if os.path.exists(p) else None

    gran = load_j("granular")
    if gran:
        for att_key, title in [
            ("att_1.0", "Granular Breakdown at Full Propagation (alpha = 1.0, 30 seeds)"),
            ("att_0.25", "Granular Breakdown at Weak Propagation (alpha = 0.25, 30 seeds)"),
        ]:
            d = gran[att_key]
            lines.append(f"## {title}\n")
            lines.append("| Detector | Overall F1 (±SD, 95% CI) | Hop 0 (Src) | Hop 1 (Wrg) | Hop 2 (Prd) | Hop 3 (Mart) | Schema Drift F1 | Critical F1 | Blast-Radius F1 |")
            lines.append("|:---|:---|:---|:---|:---|:---|:---|:---|:---|")
            for k in ALL_DETECTORS:
                m = d[k]
                lines.append(
                    f"| {k} | {m['f1']['mean']:.2f} ± {m['f1']['std']:.2f} (±{m['f1']['ci95']:.2f}) | "
                    f"{m['hop0_source_f1']['mean']:.2f} | {m['hop1_wrangle_f1']['mean']:.2f} | "
                    f"{m['hop2_product_f1']['mean']:.2f} | {m['hop3_mart_f1']['mean']:.2f} | "
                    f"{m['cls_drift_f1']['mean']:.2f} | {m['cls_critical_f1']['mean']:.2f} | "
                    f"{m['blast_f1']['mean']:.2f} |"
                )
            lines.append("")

    stoch = load_j("stochastic")
    if stoch:
        lines.append("## Second Simulator: Stochastic & Filtered Propagation (p_trans=0.75, p_sanitize=0.20, 30 seeds)\n")
        lines.append("| Detector | alpha=1.0 Macro F1 | alpha=1.0 Blast F1 | alpha=0.25 Macro F1 | alpha=0.25 Blast F1 |")
        lines.append("|:---|:---|:---|:---|:---|")
        s1, s25 = stoch["stochastic_att_1.0"], stoch["stochastic_att_0.25"]
        for k in ALL_DETECTORS:
            lines.append(
                f"| {k} | {s1[k]['f1']['mean']:.2f} ± {s1[k]['f1']['std']:.2f} | "
                f"{s1[k]['blast_f1']['mean']:.2f} ± {s1[k]['blast_f1']['std']:.2f} | "
                f"{s25[k]['f1']['mean']:.2f} ± {s25[k]['f1']['std']:.2f} | "
                f"{s25[k]['blast_f1']['mean']:.2f} ± {s25[k]['blast_f1']['std']:.2f} |"
            )
        lines.append("")

    lin = load_j("lineage")
    if lin:
        lines.append("## Structured Lineage Corruption Modes (alpha = 1.0, 30 seeds, Macro F1 %)\n")
        lines.append("| Detector | Missing 20% (Te/Tr+Te) | Missing 50% (Te/Tr+Te) | Reversed 20% (Te/Tr+Te) | Reversed 50% (Te/Tr+Te) | Rewired 20% (Te/Tr+Te) | Rewired 50% (Te/Tr+Te) |")
        lines.append("|:---|:---|:---|:---|:---|:---|:---|")
        for k in ["rules_lineage", "label_prop", "logistic", "mlp", "gcn", "gat"]:
            vals = []
            for mode in ["missing", "reversed", "rewired"]:
                for frac in [0.2, 0.5]:
                    v_te = lin[f"{mode}_test_only_{frac}"][k]["f1"]["mean"]
                    v_tr = lin[f"{mode}_train_and_test_{frac}"][k]["f1"]["mean"]
                    vals.append(f"{v_te:.2f} / {v_tr:.2f}")
            lines.append(f"| {k} | " + " | ".join(vals) + " |")
        lines.append("")

    sc = load_j("scale")
    if sc:
        for regime, title in [
            ("fixed_source", "Scaling Study — Fixed 1-2 Sources (Sparsity Collapse Diagnosis)"),
            ("proportional_source", "Scaling Study — Proportional Sources (Constant ~13% Base Rate)"),
        ]:
            lines.append(f"## {title}\n")
            lines.append("| Nodes (Edges) | Pos Rate (%) | Rules F1 | MLP F1 | GCN F1 | GAT F1 | Train s (MLP/GCN/GAT) | Infer ms (MLP/GCN/GAT) |")
            lines.append("|:---|:---|:---|:---|:---|:---|:---|:---|")
            for n_str in ["24", "96", "384", "1536"]:
                r = sc[regime][n_str]
                lines.append(
                    f"| {n_str} ({r['edges']}) | {r['pos_rate_pct']:.2f}% | "
                    f"{r['rules']['f1_mean']:.2f} ± {r['rules']['f1_std']:.2f} | "
                    f"{r['mlp']['f1_mean']:.2f} ± {r['mlp']['f1_std']:.2f} | "
                    f"{r['gcn']['f1_mean']:.2f} ± {r['gcn']['f1_std']:.2f} | "
                    f"{r['gat']['f1_mean']:.2f} ± {r['gat']['f1_std']:.2f} | "
                    f"{r['mlp']['train_s']:.1f} / {r['gcn']['train_s']:.1f} / {r['gat']['train_s']:.1f} | "
                    f"{r['mlp']['infer_ms']:.3f} / {r['gcn']['infer_ms']:.3f} / {r['gat']['infer_ms']:.3f} |"
                )
            lines.append("")

    out_md = os.path.join(OUT_DIR, "camready_summary_tables.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n[SAVED] Markdown summary tables -> {out_md}")


def main():
    if len(sys.argv) < 2:
        print("Usage: python run_experiment_v2_camready.py [all | granular | stochastic | lineage | scale | summary]")
        sys.exit(1)

    stage = sys.argv[1].lower()
    if stage == "summary":
        write_markdown_summary()
        return

    real_profiles = load_real_profiles()
    cfg = load_or_tune_cfg(real_profiles)

    stages_to_run = ["granular", "stochastic", "lineage", "scale"] if stage == "all" else [stage]
    for st in stages_to_run:
        t0 = time.time()
        if st == "granular":
            res = stage_granular(real_profiles, cfg)
        elif st == "stochastic":
            res = stage_stochastic(real_profiles, cfg)
        elif st == "lineage":
            res = stage_lineage(real_profiles, cfg)
        elif st == "scale":
            res = stage_scale(real_profiles, cfg)
        else:
            raise ValueError(f"Unknown stage: {st}")

        out_path = os.path.join(OUT_DIR, f"{st}.json")
        # Strip raw _per_seed arrays only if needed? Keep full JSON for reproducibility!
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
        print(f"[DONE] Stage '{st}' saved to {out_path} in {time.time() - t0:.1f}s")

    write_markdown_summary()


if __name__ == "__main__":
    main()