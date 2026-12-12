"""run_experiment_v2.py  (experiment v2, written to address reviewer concerns M1 to M5 and M8)

Changes from BDP_run_experiment_taimma.py
  M1  thirty seeds in every setting, paired tests and 95% confidence intervals
  M2  all six profiling features of the eight source nodes are computed from the real UCI records
      (real_profiles.npy from extract_real_profiles.py), plus a corrupted-lineage test
  M3  baselines: tuned rules, rules with lineage propagation, logistic model on neighbor features,
      MLP, temporal window model on chronologically ordered windows, GCN, graph attention model;
      all learned models use Adam with early stopping on a validation split
  M4  chronological split 300 / 75 / 125 windows, train-only standardization, one shared tuning grid
  M5  anomalies propagate to every forward descendant (marts included), blast radius scored as
      precision, recall and F1 over the truly affected downstream nodes
  M8  scaling study on layered graphs with 24 to 1536 nodes

Dependencies: numpy, scipy, scikit-learn, autograd  (pip install autograd)
Usage:  python run_experiment_v2.py <stage>   where stage is one of
        tune | main | att_0.0 | att_0.25 | att_0.5 | lineage | scale
Results are written to results_v2/<stage>.json next to this script.
"""
import sys, os, json, time, itertools
import numpy as np
import autograd.numpy as anp
from autograd import grad
from sklearn.metrics import f1_score, roc_auc_score
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_v2"); os.makedirs(OUT, exist_ok=True)
REAL = np.load(os.path.join(HERE, "real_profiles.npy"))          # (500, 8, 6)
T, N, D, C = 500, 24, 6, 3
TRAIN, VAL = 300, 375                                             # chronological boundaries
HOP_COEF = [0.65, 0.45, 0.30]                                      # propagation coefficient by hop
SEEDS = 30

# ----------------------------------------------------------------------------- graph
EDGES = [(0, 8), (1, 8), (2, 9), (3, 10), (4, 11), (5, 11), (6, 9), (6, 12), (7, 13), (3, 12),
         (8, 14), (8, 15), (9, 18), (10, 14), (10, 15), (11, 16), (11, 17), (12, 18), (13, 19), (11, 19),
         (14, 22), (15, 22), (16, 20), (16, 21), (17, 20), (18, 21), (19, 23), (20, 23), (21, 23), (22, 23)]

def build_A(edges, n):
    A = np.zeros((n, n), dtype=np.float32)
    for u, v in edges: A[u, v] = 1.0; A[v, u] = 0.5
    return A

def normalize(A):
    At = A + np.eye(A.shape[0], dtype=np.float32); d = At.sum(1)
    Dm = np.diag(d ** -0.5); return (Dm @ At @ Dm).astype(np.float32)

def descendants(edges, n):
    fwd = {i: [] for i in range(n)}
    for u, v in edges: fwd[u].append(v)
    out = {}
    for s in range(n):
        dist = {s: 0}; q = [s]
        while q:
            u = q.pop(0)
            for v in fwd[u]:
                if v not in dist: dist[v] = dist[u] + 1; q.append(v)
        del dist[s]; out[s] = dist
    return out

# ----------------------------------------------------------------------------- data generator
def generate(seed, att=1.0, rate=0.35, edges=EDGES, n=N, real=REAL, n_src=8):
    """Source nodes carry real profiles. Downstream nodes carry simulated baseline noise.
    Injected anomalies propagate to every forward descendant with hop coefficient HOP_COEF[hop-1] * att."""
    rng = np.random.RandomState(seed)
    desc = descendants(edges, n)
    X = np.zeros((T, n, D), dtype=np.float32); Y = np.zeros((T, n), dtype=np.int64)
    for t in range(T):
        base = np.abs(rng.normal(0.05, 0.03, size=(n, D)))
        if real is not None: base[:n_src] = real[t]
        labels = np.zeros(n, dtype=np.int64)
        if rng.rand() < rate:
            kind = 1 if rng.rand() < 0.6 else 2
            srcs = rng.choice(range(n_src), size=rng.randint(1, 3), replace=False)
            for s in srcs:
                labels[s] = kind; sig = np.zeros(D)
                if kind == 1: sig[1] = rng.uniform(0.35, 0.65); sig[2] = rng.uniform(0.25, 0.50)
                else:         sig[0] = rng.uniform(0.50, 0.85); sig[5] = rng.uniform(0.40, 0.75)
                base[s] += sig
                for v, h in desc[s].items():
                    labels[v] = kind
                    base[v] += att * HOP_COEF[min(h, 3) - 1] * sig + rng.normal(0, 0.02, D)
        if rng.rand() < 0.25:
            j = rng.randint(0, n)
            if labels[j] == 0: base[j, rng.randint(0, D)] += rng.uniform(0.25, 0.40)
        X[t] = np.clip(base, 0.0, 2.0); Y[t] = labels
    return X, Y

def standardize(X):
    mu = X[:TRAIN].mean((0, 1), keepdims=True); sd = X[:TRAIN].std((0, 1), keepdims=True) + 1e-6
    return ((X - mu) / sd).astype(np.float32)

def temporal_stack(Xn, K=3):
    """Chronological context: window t sees t, t-1, t-2 (edge padded). Shape (T, N, K*D)."""
    parts = [np.roll(Xn, k, axis=0) for k in range(K)]
    for k in range(1, K): parts[k][:k] = Xn[:1]
    return np.concatenate(parts, axis=-1)

# ----------------------------------------------------------------------------- metrics
def metrics(Y, Z, n_src=8):
    y = Y.flatten(); z = Z.reshape(-1, C); p = z.argmax(1)
    out = {"f1": f1_score(y, p, average="macro") * 100}
    try: out["auroc"] = roc_auc_score(np.eye(C)[y], z, average="macro", multi_class="ovr") * 100
    except ValueError: out["auroc"] = float("nan")
    out["fpr"] = ((p != 0) & (y == 0)).sum() / max(1, (y == 0).sum()) * 100
    # blast radius: downstream nodes (index >= n_src) in windows that contain an injected anomaly
    P = Z.argmax(-1); pr, rc, f1 = [], [], []
    for t in range(Y.shape[0]):
        if Y[t].max() == 0: continue
        tb = set(np.where(Y[t, n_src:] != 0)[0]); pb = set(np.where(P[t, n_src:] != 0)[0])
        tp = len(tb & pb); prec = tp / len(pb) if pb else (1.0 if not tb else 0.0); rec = tp / len(tb) if tb else 1.0
        pr.append(prec); rc.append(rec); f1.append(0 if prec + rec == 0 else 2 * prec * rec / (prec + rec))
    out["blast_precision"] = np.mean(pr) * 100; out["blast_recall"] = np.mean(rc) * 100; out["blast_f1"] = np.mean(f1) * 100
    return out

# ----------------------------------------------------------------------------- rule detectors
def rules(Xraw, thr):
    tc, td = thr
    z = np.tile(np.array([0.85, 0.10, 0.05], dtype=np.float32), (*Xraw.shape[:2], 1))
    crit = (Xraw[..., 0] > tc) | (Xraw[..., 5] > tc); drift = ((Xraw[..., 1] > td) | (Xraw[..., 2] > td)) & ~crit
    z[drift] = [0.15, 0.75, 0.10]; z[crit] = [0.10, 0.15, 0.75]; return z

def rules_lineage(Xraw, thr, desc, n_src=8):
    """Rules on source nodes, then the source verdict is pushed to every forward descendant."""
    z = rules(Xraw, thr); P = z.argmax(-1); out = z.copy()
    for t in range(Xraw.shape[0]):
        for s in range(n_src):
            if P[t, s] != 0:
                for v in desc[s]: out[t, v] = z[t, s]
    return out

def tune_rules(Xraw, Y, fn):
    best, arg = -1, None
    for tc in [0.15, 0.2, 0.25, 0.3, 0.35, 0.45]:
        for td in [0.1, 0.15, 0.2, 0.22, 0.25, 0.3]:
            f = f1_score(Y[TRAIN:VAL].flatten(), fn(Xraw[TRAIN:VAL], (tc, td)).argmax(-1).flatten(), average="macro")
            if f > best: best, arg = f, (tc, td)
    return arg

# ----------------------------------------------------------------------------- learned models (autograd)
def init(rng, shape): return (rng.randn(*shape) * np.sqrt(2.0 / shape[0])).astype(np.float32)

def softmax(l): l = l - anp.max(l, -1, keepdims=True); e = anp.exp(l); return e / anp.sum(e, -1, keepdims=True)
def relu(x): return anp.maximum(0.0, x)

class Model:
    """kind: logistic | mlp | temporal | gcn | gat. Graph models receive A_hat (and mask for gat)."""
    def __init__(self, kind, in_dim, hidden, rng, A_hat=None, mask=None):
        self.kind, self.A, self.M = kind, A_hat, mask
        if kind == "logistic":
            self.p = {"W": init(rng, (in_dim, C)), "b": np.zeros(C, np.float32)}
        elif kind == "gat":
            self.p = {"W0": init(rng, (in_dim, hidden)), "b0": np.zeros(hidden, np.float32), "a0": init(rng, (2 * hidden, 1)),
                      "W1": init(rng, (hidden, C)), "b1": np.zeros(C, np.float32), "a1": init(rng, (2 * C, 1))}
        else:
            self.p = {"W0": init(rng, (in_dim, hidden)), "b0": np.zeros(hidden, np.float32),
                      "W1": init(rng, (hidden, C)), "b1": np.zeros(C, np.float32)}

    def _att(self, H, a):
        n = H.shape[1]; s = anp.matmul(H, a[: H.shape[-1]]); r = anp.matmul(H, a[H.shape[-1]:])
        e = anp.where(self.M[None] > 0, s + anp.transpose(r, (0, 2, 1)), -1e9); e = anp.maximum(0.2 * e, e)
        e = e - anp.max(e, -1, keepdims=True); w = anp.exp(e) * self.M[None]; w = w / (anp.sum(w, -1, keepdims=True) + 1e-9)
        return anp.matmul(w, H)

    def forward(self, p, X):
        if self.kind == "logistic": return softmax(anp.matmul(X, p["W"]) + p["b"])
        if self.kind == "gcn":
            H = relu(anp.matmul(anp.matmul(self.A, X), p["W0"]) + p["b0"])
            return softmax(anp.matmul(anp.matmul(self.A, H), p["W1"]) + p["b1"])
        if self.kind == "gat":
            H = relu(self._att(anp.matmul(X, p["W0"]), p["a0"]) + p["b0"])
            return softmax(self._att(anp.matmul(H, p["W1"]), p["a1"]) + p["b1"])
        H = relu(anp.matmul(X, p["W0"]) + p["b0"]); return softmax(anp.matmul(H, p["W1"]) + p["b1"])

    def loss(self, p, X, Yoh, w, wd):
        Z = self.forward(p, X); ce = -anp.mean(w * anp.sum(Yoh * anp.log(Z + 1e-8), -1))
        reg = sum(anp.sum(v ** 2) for k, v in p.items() if k.startswith("W") or k.startswith("a"))
        return ce + 0.5 * wd * reg

    def fit(self, X, Y, Xv, Yv, lr, wd, cw, epochs=500, patience=30):
        Yoh = np.eye(C, dtype=np.float32)[Y]; w = cw[Y]; g = grad(self.loss)
        m = {k: np.zeros_like(v) for k, v in self.p.items()}; v2 = {k: np.zeros_like(v) for k, v in self.p.items()}
        best, best_p, bad, hist = -1, None, 0, []
        for ep in range(1, epochs + 1):
            gr = g(self.p, X, Yoh, w, wd)
            for k in self.p:
                m[k] = 0.9 * m[k] + 0.1 * gr[k]; v2[k] = 0.999 * v2[k] + 0.001 * gr[k] ** 2
                self.p[k] = self.p[k] - lr * (m[k] / (1 - 0.9 ** ep)) / (np.sqrt(v2[k] / (1 - 0.999 ** ep)) + 1e-8)
            if ep % 5 == 0:
                f = f1_score(Yv.flatten(), np.asarray(self.forward(self.p, Xv)).argmax(-1).flatten(), average="macro"); hist.append(f)
                if f > best + 1e-4: best, best_p, bad = f, {k: v.copy() for k, v in self.p.items()}, 0
                else:
                    bad += 1
                    if bad >= patience // 5: break
        self.p = best_p if best_p is not None else self.p; self.epochs_run = ep; return best

LEARNED = ["logistic", "mlp", "temporal", "gcn", "gat"]
GRID = list(itertools.product([0.003, 0.01, 0.03], [16, 32], [1e-4, 1e-3]))   # lr, hidden, weight decay
CW = np.array([1.0, 2.2, 2.8], dtype=np.float32)

def inputs_for(kind, Xn, A_hat):
    if kind == "logistic": return np.concatenate([Xn, A_hat @ Xn, A_hat @ (A_hat @ Xn)], -1)
    if kind == "temporal": return temporal_stack(Xn)
    return Xn

def run_setting(att=1.0, seeds=SEEDS, cfg=None, edges=EDGES, model_edges=None, test_edges=None, n=N, real=REAL, n_src=8, verbose=True, seed0=0):
    """edges: true lineage used to generate data. model_edges: lineage given to the detectors at training time
    (defaults to edges). test_edges: lineage given at test time (defaults to model_edges)."""
    model_edges = edges if model_edges is None else model_edges
    A = build_A(model_edges, n); A_hat = normalize(A); desc = descendants(model_edges, n)
    A_te = normalize(build_A(test_edges, n)) if test_edges is not None else A_hat
    desc_te = descendants(test_edges, n) if test_edges is not None else desc
    names = ["rules", "rules_lineage"] + LEARNED
    R = {k: {} for k in names}; ep = {}
    for seed in range(seed0, seed0 + seeds):
        X, Y = generate(seed, att=att, edges=edges, n=n, real=real, n_src=n_src); Xn = standardize(X)
        rng = np.random.RandomState(1000 + seed); outs = {}
        thr = tune_rules(X, Y, rules); t0 = time.perf_counter(); outs["rules"] = (rules(X[VAL:], thr), time.perf_counter() - t0)
        thr2 = tune_rules(X, Y, lambda x, th: rules_lineage(x, th, desc)); t0 = time.perf_counter()
        outs["rules_lineage"] = (rules_lineage(X[VAL:], thr2, desc_te, n_src), time.perf_counter() - t0)
        for kind in LEARNED:
            lr, hid, wd = cfg[kind] if cfg else (0.01, 16, 1e-4)
            Xi = inputs_for(kind, Xn, A_hat); mdl = Model(kind, Xi.shape[-1], hid, rng, A_hat, (A > 0).astype(np.float32) + np.eye(n, dtype=np.float32))
            mdl.fit(Xi[:TRAIN], Y[:TRAIN], Xi[TRAIN:VAL], Y[TRAIN:VAL], lr, wd, CW)
            if test_edges is not None:
                mdl.A = A_te; mdl.M = (build_A(test_edges, n) > 0).astype(np.float32) + np.eye(n, dtype=np.float32)
                Xi = inputs_for(kind, Xn, A_te)
            t0 = time.perf_counter(); Z = np.asarray(mdl.forward(mdl.p, Xi[VAL:])); outs[kind] = (Z, time.perf_counter() - t0)
            ep.setdefault(kind, []).append(mdl.epochs_run)
        for k, (Z, lat) in outs.items():
            mm = metrics(Y[VAL:], Z, n_src); mm["latency_ms"] = lat / (T - VAL) * 1000
            for mk, mv in mm.items(): R[k].setdefault(mk, []).append(float(mv))
        if verbose: print(f"  seed {seed:2d}  " + "  ".join(f"{k}={R[k]['f1'][-1]:5.1f}" for k in names), flush=True)
    S = {k: {mk: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                  "ci95": float(stats.t.ppf(0.975, len(v) - 1) * np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0}
             for mk, v in d.items()} for k, d in R.items()}
    S["_per_seed"] = R; S["_epochs"] = {k: float(np.mean(v)) for k, v in ep.items()}
    S["_tests_gcn_vs"] = {}
    for k in names:
        if k == "gcn" or seeds < 5: continue
        a, b = np.array(R["gcn"]["f1"]), np.array(R[k]["f1"])
        tt = stats.ttest_rel(a, b); wx = stats.wilcoxon(a, b) if np.any(a != b) else None
        S["_tests_gcn_vs"][k] = {"diff_mean": float((a - b).mean()), "t_p": float(tt.pvalue), "wilcoxon_p": float(wx.pvalue) if wx else 1.0}
    return S

# ----------------------------------------------------------------------------- stages
def stage_tune():
    """Shared budget: 12 configurations per learned model, three seeds, selection by validation Macro F1."""
    A = build_A(EDGES, N); A_hat = normalize(A); M = (A > 0).astype(np.float32) + np.eye(N, dtype=np.float32)
    res = {}
    for kind in LEARNED:
        scores = []
        for (lr, hid, wd) in GRID:
            vals = []
            for seed in range(3):
                X, Y = generate(seed); Xn = standardize(X); Xi = inputs_for(kind, Xn, A_hat)
                mdl = Model(kind, Xi.shape[-1], hid, np.random.RandomState(1000 + seed), A_hat, M)
                vals.append(mdl.fit(Xi[:TRAIN], Y[:TRAIN], Xi[TRAIN:VAL], Y[TRAIN:VAL], lr, wd, CW))
            scores.append((float(np.mean(vals)), lr, hid, wd)); print(f"  {kind:9s} lr={lr} h={hid} wd={wd}  val F1={np.mean(vals)*100:.2f}", flush=True)
        best = max(scores); res[kind] = {"lr": best[1], "hidden": best[2], "wd": best[3], "val_f1": best[0] * 100, "grid": scores}
    return res

def load_cfg():
    c = json.load(open(os.path.join(OUT, "tune.json")))
    return {k: (c[k]["lr"], c[k]["hidden"], c[k]["wd"]) for k in LEARNED}

def corrupt_edges(frac, seed):
    """Removes a fraction of lineage edges and rewires each removed edge to a random forward pair."""
    rng = np.random.RandomState(seed); edges = list(EDGES); k = int(round(frac * len(edges)))
    drop = set(rng.choice(len(edges), size=k, replace=False)); kept = [e for i, e in enumerate(edges) if i not in drop]
    stage_of = lambda i: 0 if i < 8 else 1 if i < 14 else 2 if i < 20 else 3
    while len(kept) < len(edges):
        u, v = rng.randint(0, N), rng.randint(0, N)
        if stage_of(u) < stage_of(v) and (u, v) not in kept: kept.append((u, v))
    return kept

def stage_lineage(cfg):
    out = {}
    for frac in [0.2, 0.5]:
        for mode in ["test_only", "train_and_test"]:
            print(f"[lineage] corruption {frac} {mode}", flush=True); accum = None
            for seed in range(SEEDS):
                bad = corrupt_edges(frac, 500 + seed)   # data always come from the TRUE lineage EDGES
                S = run_setting(seeds=1, seed0=seed, cfg=cfg, edges=EDGES, model_edges=EDGES if mode == "test_only" else bad, test_edges=bad, verbose=False)
                if accum is None: accum = {k: {mk: [] for mk in v} for k, v in S["_per_seed"].items()}
                for k, v in S["_per_seed"].items():
                    for mk, vals in v.items(): accum[k][mk].extend(vals)
            out[f"{mode}_{frac}"] = {k: {mk: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))} for mk, v in d.items()} for k, d in accum.items()}
    return out

def layered_graph(n, rng):
    """Layered DAG with the same 8:6:6:4 stage proportions as the 24-node graph and about 1.25 edges per node."""
    sizes = [round(n * f) for f in (8 / 24, 6 / 24, 6 / 24)]; sizes.append(n - sum(sizes))
    bounds = np.cumsum([0] + sizes); edges = []
    for s in range(3):
        for u in range(bounds[s], bounds[s + 1]):
            for v in rng.choice(range(bounds[s + 1], bounds[s + 2]), size=1 + (rng.rand() < 0.25), replace=False): edges.append((u, int(v)))
    for v in range(bounds[1], n):
        if not any(e[1] == v for e in edges):
            s = next(i for i in range(3) if bounds[i + 1] <= v < bounds[i + 2]); edges.append((int(rng.randint(bounds[s], bounds[s + 1])), v))
    return edges, sizes[0]

def stage_scale(cfg):
    out = {}
    for n in [24, 96, 384, 1536]:
        rng = np.random.RandomState(7); edges, n_src = layered_graph(n, rng)
        real = np.tile(REAL, (1, int(np.ceil(n_src / 8)), 1))[:, :n_src] if n > 24 else REAL
        A = build_A(edges, n); A_hat = normalize(A); M = (A > 0).astype(np.float32) + np.eye(n, dtype=np.float32)
        rec = {}
        for seed in range(3):
            X, Y = generate(seed, edges=edges, n=n, real=real, n_src=n_src); Xn = standardize(X); desc = descendants(edges, n)
            thr = tune_rules(X, Y, rules); t0 = time.perf_counter(); Z = rules(X[VAL:], thr); lat = time.perf_counter() - t0
            rec.setdefault("rules", []).append((metrics(Y[VAL:], Z, n_src)["f1"], 0.0, lat / 125 * 1000))
            for kind in ["mlp", "gcn"]:
                lr, hid, wd = cfg[kind]; mdl = Model(kind, D, hid, np.random.RandomState(1000 + seed), A_hat, M)
                t0 = time.perf_counter(); mdl.fit(Xn[:TRAIN], Y[:TRAIN], Xn[TRAIN:VAL], Y[TRAIN:VAL], lr, wd, CW); tr = time.perf_counter() - t0
                t0 = time.perf_counter(); Z = np.asarray(mdl.forward(mdl.p, Xn[VAL:])); lat = time.perf_counter() - t0
                rec.setdefault(kind, []).append((metrics(Y[VAL:], Z, n_src)["f1"], tr, lat / 125 * 1000))
            print(f"[scale] n={n} seed={seed} " + " ".join(f"{k}={v[-1][0]:.1f}" for k, v in rec.items()), flush=True)
        out[str(n)] = {"edges": len(edges), **{k: {"f1_mean": float(np.mean([r[0] for r in v])), "f1_std": float(np.std([r[0] for r in v], ddof=1)),
                       "train_s": float(np.mean([r[1] for r in v])), "infer_ms": float(np.mean([r[2] for r in v]))} for k, v in rec.items()}}
    return out

if __name__ == "__main__":
    stage = sys.argv[1]; t0 = time.time()
    if stage == "tune": res = stage_tune()
    elif stage == "main": res = run_setting(att=1.0, cfg=load_cfg())
    elif stage.startswith("att_"): res = run_setting(att=float(stage[4:]), cfg=load_cfg())
    elif stage == "lineage": res = stage_lineage(load_cfg())
    elif stage == "scale": res = stage_scale(load_cfg())
    json.dump(res, open(os.path.join(OUT, stage + ".json"), "w"), indent=1)
    print(f"done {stage} in {time.time() - t0:.0f}s")
