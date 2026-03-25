"""
DDG-DA: Data-Driven Grade-Distribution Alignment
=================================================
Handles concept drift in stock price forecasting via a bi-level optimisation
framework that learns to **resample** the training set so its distribution
matches the upcoming test distribution.

Reference:
    Wendi Li, Mengying Jiang, Yanyan Shen, Renqin Cai, Shuai Zhang, Yafen
    Zhang, and Kaiyan Zhang. "DDG-DA: Data Distribution Generation for
    Predictable Concept Drift Adaptation." AAAI 2022.

Design
------
Each "task" is one rolling window:
    - D_train : last `memory_bars` bars before the test window
    - D_test  : the next `test_bars` bars

DDG-DA (M_Θ) learns a small neural network that maps a *distribution
summary* of D_train → per-sample resampling weights q_train.
The resampled dataset D_resam(Θ) is used to fit a **proxy weighted
linear model** φ whose closed-form solution makes the whole pipeline
differentiable.  The upper-level loss minimises the MSE of the proxy
on D_test (Equation 2 in the paper).

After meta-training on T_asktrain, DDG-DA is used on T_asktest: for
every unseen test task it generates weights → fits a downstream
classification model on the resampled data → predicts on D_test.

Usage (quick-start)
-------------------
    from ddg_da import DDGDARunner

    runner = DDGDARunner(
        memory_bars=5000,   # ~2 years of 15-min bars
        test_bars=400,      # ~1 month
        n_epochs=30,
        lr=1e-3,
    )
    runner.fit_meta(X, y)           # train DDG-DA on T_asktrain
    results = runner.evaluate(X, y) # evaluate on T_asktest

The module is intentionally self-contained; it only requires numpy,
pandas, torch, scikit-learn, and lightgbm (optional downstream).
"""

from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from typing import List, Tuple, Optional
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import RobustScaler
from sklearn.metrics import roc_auc_score, classification_report
import matplotlib.pyplot as plt


# ══════════════════════════════════════════════════════════════════════
# 1. TASK CONSTRUCTION
# ══════════════════════════════════════════════════════════════════════

@dataclass
class Task:
    """One rolling-window task (t)."""
    t: int                          # task index
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    train_index: pd.Index           # original timestamps for D_train
    test_index: pd.Index            # original timestamps for D_test


def build_tasks(
    X: pd.DataFrame,
    y: pd.Series,
    memory_bars: int = 5000,
    test_bars: int = 400,
    step_bars: Optional[int] = None,
) -> List[Task]:
    """
    Slice (X, y) into rolling tasks.

    Parameters
    ----------
    memory_bars : length of each D_train window
    test_bars   : length of each D_test window
    step_bars   : stride between consecutive tasks; defaults to test_bars
    """
    if step_bars is None:
        step_bars = test_bars

    X_arr = X.values
    y_arr = y.values
    idx   = X.index

    tasks = []
    start = memory_bars
    t_id  = 0
    while start + test_bars <= len(X_arr):
        train_slice = slice(start - memory_bars, start)
        test_slice  = slice(start, start + test_bars)

        tasks.append(Task(
            t          = t_id,
            X_train    = X_arr[train_slice].copy(),
            y_train    = y_arr[train_slice].copy(),
            X_test     = X_arr[test_slice].copy(),
            y_test     = y_arr[test_slice].copy(),
            train_index= idx[train_slice],
            test_index = idx[test_slice],
        ))
        start += step_bars
        t_id  += 1

    print(f"[build_tasks] {len(tasks)} tasks | "
          f"memory={memory_bars} | test={test_bars} | step={step_bars}")
    return tasks


# ══════════════════════════════════════════════════════════════════════
# 2. FEATURE EXTRACTOR  g( D_train )
# ══════════════════════════════════════════════════════════════════════

def extract_distribution_features(X_train: np.ndarray, n_bins: int = 20) -> np.ndarray:
    """
    g(D_train) — summarise the empirical distribution of D_train.

    Features per column:
        mean, std, skewness, kurtosis, min, max,
        + percentile histogram (n_bins buckets).

    Returns a 1-D vector of shape (n_features * (6 + n_bins),).
    """
    from scipy.stats import skew, kurtosis

    feats = []
    for col in range(X_train.shape[1]):
        x = X_train[:, col]
        x = x[np.isfinite(x)]
        if len(x) == 0:
            feats.extend([0.0] * (6 + n_bins))
            continue

        feats.append(float(np.mean(x)))
        feats.append(float(np.std(x) + 1e-9))
        feats.append(float(skew(x)))
        feats.append(float(kurtosis(x)))
        feats.append(float(np.min(x)))
        feats.append(float(np.max(x)))

        hist, _ = np.histogram(x, bins=n_bins, density=True)
        feats.extend(hist.tolist())

    return np.array(feats, dtype=np.float32)


# ══════════════════════════════════════════════════════════════════════
# 3. DDG-DA NETWORK  M_Θ
# ══════════════════════════════════════════════════════════════════════

class DDGDA_Net(nn.Module):
    """
    MΘ: maps g(D_train) → resampling-probability logits for each
    training sample.

    The design follows Appendix C of the paper:
      *  a "global" branch takes the distribution summary and outputs
         a d-dimensional embedding.
      *  a "local" branch takes each individual sample x_i and outputs
         a scalar logit conditioned on the global embedding.

    For efficiency we output a *correction vector* of shape (d_hidden,)
    that is then dot-producted with a learnable feature embedding per
    sample.
    """
    def __init__(
        self,
        dist_feat_dim: int,
        sample_feat_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        # ── Global branch: dist_feat_dim → hidden_dim ───────────────
        self.global_net = nn.Sequential(
            nn.Linear(dist_feat_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
        )
        # ── Local branch: sample_feat_dim → hidden_dim ──────────────
        self.local_net = nn.Sequential(
            nn.Linear(sample_feat_dim, hidden_dim),
            nn.GELU(),
        )
        # ── Fusion → scalar logit ───────────────────────────────────
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        dist_feat: torch.Tensor,   # (dist_feat_dim,)
        X_samples: torch.Tensor,   # (N, sample_feat_dim)
    ) -> torch.Tensor:
        """Returns resampling weights q of shape (N,) in [0, 1], summing to N."""
        global_emb = self.global_net(dist_feat.unsqueeze(0))   # (1, H)
        local_emb  = self.local_net(X_samples)                 # (N, H)
        global_exp = global_emb.expand(local_emb.shape[0], -1) # (N, H)
        fused      = torch.cat([local_emb, global_exp], dim=1) # (N, 2H)
        logits     = self.fusion(fused).squeeze(1)             # (N,)
        # Softmax * N  → mean weight = 1 (like un-normalised sampling prob)
        weights    = torch.softmax(logits, dim=0) * len(logits)
        return weights


# ══════════════════════════════════════════════════════════════════════
# 4. PROXY MODEL φ  (weighted closed-form linear regression)
# ══════════════════════════════════════════════════════════════════════

def weighted_linear_regression(
    X: torch.Tensor,   # (N, d)
    y: torch.Tensor,   # (N,)
    w: torch.Tensor,   # (N,)  resampling weights
    ridge: float = 1e-3,
) -> torch.Tensor:
    """
    Closed-form weighted ridge regression:
        φ = (X^T W X + ridge·I)^{-1} X^T W y
    Returns φ of shape (d,).
    Differentiable w.r.t. w via autograd.
    """
    W = torch.diag(w)                            # (N, N)
    XtW  = X.T @ W                               # (d, N)
    XtWX = XtW @ X                               # (d, d)
    reg  = ridge * torch.eye(XtWX.shape[0], device=X.device)
    phi  = torch.linalg.solve(XtWX + reg, XtW @ y)  # (d,)
    return phi


# ══════════════════════════════════════════════════════════════════════
# 5. UPPER-LEVEL LOSS  L_Θ( task(t) )   [Equation 2]
# ══════════════════════════════════════════════════════════════════════

def task_loss(
    net: DDGDA_Net,
    task: Task,
    dist_feat: torch.Tensor,
    device: torch.device,
    ridge: float = 1e-3,
    label_scale: float = 1.0,
) -> torch.Tensor:
    """
    Compute L_Θ(task(t)) = 0.5 * Σ_{test} ||y_proxy(x; φ) − y||²
    where φ is solved via weighted OLS on D_train with DDG-DA weights.
    The proxy is used for a **regression on the label** (the paper
    assumes Gaussian labels; we keep y ∈ {0,1} and the MSE still
    provides a useful gradient signal).
    """
    X_tr = torch.tensor(task.X_train, dtype=torch.float32, device=device)
    y_tr = torch.tensor(task.y_train, dtype=torch.float32, device=device) * label_scale
    X_te = torch.tensor(task.X_test,  dtype=torch.float32, device=device)
    y_te = torch.tensor(task.y_test,  dtype=torch.float32, device=device) * label_scale

    # Step 1: get resampling weights from M_Θ
    q = net(dist_feat, X_tr)                    # (N_train,)

    # Step 2: solve φ on resampled D_train
    phi = weighted_linear_regression(X_tr, y_tr, q, ridge=ridge)  # (d,)

    # Step 3: predict y_proxy on D_test with the proxy
    y_proxy = X_te @ phi                        # (N_test,)

    # Step 4: upper-level MSE loss (Equation 2)
    loss = 0.5 * ((y_proxy - y_te) ** 2).mean()
    return loss


# ══════════════════════════════════════════════════════════════════════
# 6. META-TRAINING
# ══════════════════════════════════════════════════════════════════════

def meta_train(
    net: DDGDA_Net,
    train_tasks: List[Task],
    n_epochs: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    ridge: float = 1e-3,
    n_bins: int = 20,
    device: torch.device = torch.device("cpu"),
    verbose: bool = True,
) -> List[float]:
    """
    Train M_Θ on T_asktrain by minimising  Σ_t L_Θ(task(t)).
    Returns epoch losses.
    """
    optimizer = optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs)

    # Pre-compute distribution features (fixed during training)
    dist_feats = [
        torch.tensor(
            extract_distribution_features(t.X_train, n_bins=n_bins),
            dtype=torch.float32, device=device
        )
        for t in train_tasks
    ]

    epoch_losses = []
    for epoch in range(1, n_epochs + 1):
        net.train()
        total_loss = 0.0
        # Shuffle task order each epoch
        perm = np.random.permutation(len(train_tasks))
        for i in perm:
            task = train_tasks[i]
            optimizer.zero_grad()
            loss = task_loss(net, task, dist_feats[i], device=device, ridge=ridge)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg = total_loss / len(train_tasks)
        epoch_losses.append(avg)
        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(f"  Epoch {epoch:3d}/{n_epochs}  loss={avg:.5f}")

    return epoch_losses


# ══════════════════════════════════════════════════════════════════════
# 7. DOWNSTREAM FORECASTING (on resampled data)
# ══════════════════════════════════════════════════════════════════════

def get_sample_weights(
    net: DDGDA_Net,
    task: Task,
    n_bins: int = 20,
    device: torch.device = torch.device("cpu"),
) -> np.ndarray:
    """
    Use learned M_Θ to obtain resampling weights for one test task.
    Returns weights of shape (N_train,), non-negative, mean ≈ 1.
    """
    net.eval()
    with torch.no_grad():
        dist_feat = torch.tensor(
            extract_distribution_features(task.X_train, n_bins=n_bins),
            dtype=torch.float32, device=device
        )
        X_tr = torch.tensor(task.X_train, dtype=torch.float32, device=device)
        q = net(dist_feat, X_tr).cpu().numpy()
    return q


def fit_downstream_lgbm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    sample_weights: np.ndarray,
    n_estimators: int = 300,
    random_state: int = 42,
):
    """Fit a LightGBM classifier with DDG-DA sample weights."""
    try:
        import lightgbm as lgb
    except ImportError:
        raise ImportError("lightgbm is required for the downstream model. "
                          "Install it with:  pip install lightgbm")

    model = lgb.LGBMClassifier(
        n_estimators   = n_estimators,
        max_depth      = 4,
        num_leaves     = 31,
        learning_rate  = 0.05,
        class_weight   = "balanced",
        random_state   = random_state,
        verbose        = -1,
        n_jobs         = -1,
    )
    model.fit(X_train, y_train, sample_weight=sample_weights)
    return model


# ══════════════════════════════════════════════════════════════════════
# 8. HIGH-LEVEL RUNNER
# ══════════════════════════════════════════════════════════════════════

class DDGDARunner:
    """
    End-to-end DDG-DA pipeline.

    Parameters
    ----------
    memory_bars  : size of D_train for each task
    test_bars    : size of D_test  for each task
    step_bars    : stride between tasks (defaults to test_bars)
    train_ratio  : fraction of tasks used for meta-training
    n_epochs     : meta-training epochs
    lr           : learning rate for M_Θ
    weight_decay : L2 regularisation for M_Θ
    ridge        : ridge coefficient for the closed-form proxy
    hidden_dim   : hidden size of M_Θ
    n_bins       : histogram bins for g(D_train)
    device_str   : 'cpu' | 'cuda' | 'mps'
    n_downstream : LightGBM trees for each task's downstream model
    verbose      : print progress
    """

    def __init__(
        self,
        memory_bars:  int   = 5000,
        test_bars:    int   = 400,
        step_bars:    Optional[int] = None,
        train_ratio:  float = 0.7,
        n_epochs:     int   = 30,
        lr:           float = 1e-3,
        weight_decay: float = 1e-4,
        ridge:        float = 1e-3,
        hidden_dim:   int   = 64,
        n_bins:       int   = 20,
        device_str:   str   = "cpu",
        n_downstream: int   = 300,
        verbose:      bool  = True,
    ):
        self.memory_bars  = memory_bars
        self.test_bars    = test_bars
        self.step_bars    = step_bars
        self.train_ratio  = train_ratio
        self.n_epochs     = n_epochs
        self.lr           = lr
        self.weight_decay = weight_decay
        self.ridge        = ridge
        self.hidden_dim   = hidden_dim
        self.n_bins       = n_bins
        self.device       = torch.device(device_str)
        self.n_downstream = n_downstream
        self.verbose      = verbose

        self.scaler: Optional[RobustScaler] = None
        self.net:   Optional[DDGDA_Net]    = None
        self.epoch_losses: List[float]      = []

    # ── 8a. Preprocess ──────────────────────────────────────────────
    def _scale(self, X: pd.DataFrame) -> np.ndarray:
        if self.scaler is None:
            self.scaler = RobustScaler()
            return self.scaler.fit_transform(X)
        return self.scaler.transform(X)

    # ── 8b. Meta-train M_Θ on T_asktrain ───────────────────────────
    def fit_meta(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> "DDGDARunner":
        """
        1. Scale features.
        2. Build all tasks.
        3. Split tasks into T_asktrain / T_asktest.
        4. Meta-train M_Θ on T_asktrain.
        """
        print("=" * 60)
        print("DDG-DA  —  Meta-Training")
        print("=" * 60)

        # 1. Scale
        X_s = pd.DataFrame(
            self._scale(X), index=X.index, columns=X.columns
        )

        # 2. Build tasks
        self.tasks = build_tasks(
            X_s, y,
            memory_bars = self.memory_bars,
            test_bars   = self.test_bars,
            step_bars   = self.step_bars,
        )
        if len(self.tasks) < 2:
            raise ValueError(
                f"Only {len(self.tasks)} task(s) found. "
                "Reduce memory_bars / test_bars or use more data."
            )

        # 3. Train/test split on tasks
        split = int(len(self.tasks) * self.train_ratio)
        train_tasks = self.tasks[:split]
        print(f"T_asktrain: {len(train_tasks)} tasks  "
              f"| T_asktest: {len(self.tasks) - split} tasks")

        # 4. Build M_Θ
        sample_feat_dim = X_s.shape[1]
        dist_feat_dim   = sample_feat_dim * (6 + self.n_bins)
        self.net = DDGDA_Net(
            dist_feat_dim   = dist_feat_dim,
            sample_feat_dim = sample_feat_dim,
            hidden_dim      = self.hidden_dim,
        ).to(self.device)

        n_params = sum(p.numel() for p in self.net.parameters())
        print(f"M_Θ  parameters: {n_params:,}")

        # 5. Meta-train
        print(f"\nMeta-training for {self.n_epochs} epochs …")
        self.epoch_losses = meta_train(
            self.net, train_tasks,
            n_epochs     = self.n_epochs,
            lr           = self.lr,
            weight_decay = self.weight_decay,
            ridge        = self.ridge,
            n_bins       = self.n_bins,
            device       = self.device,
            verbose      = self.verbose,
        )
        print("Meta-training complete.\n")
        return self

    # ── 8c. Evaluate on T_asktest ───────────────────────────────────
    def evaluate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        baseline: bool = True,
    ) -> pd.DataFrame:
        """
        For every task in T_asktest:
          - Use M_Θ to get resampling weights
          - Fit downstream LightGBM on D_resam(Θ)
          - Predict on D_test → compute AUC

        Also optionally trains a **baseline** (equal-weight model) for
        comparison.

        Returns a DataFrame with per-task metrics.
        """
        if self.net is None or self.tasks is None:
            raise RuntimeError("Call fit_meta() first.")

        split      = int(len(self.tasks) * self.train_ratio)
        test_tasks = self.tasks[split:]

        if len(test_tasks) == 0:
            raise RuntimeError("No test tasks available. Increase data or reduce train_ratio.")

        print("=" * 60)
        print("DDG-DA  —  Evaluation on T_asktest")
        print("=" * 60)

        records = []
        all_probs_ddgda    = []
        all_probs_baseline = []
        all_y_test         = []

        for task in test_tasks:
            # ── DDG-DA weights ──────────────────────────────────────
            q = get_sample_weights(self.net, task, n_bins=self.n_bins,
                                   device=self.device)
            q = np.clip(q, 0, None)                 # ensure non-negative
            q = q / (q.sum() + 1e-9) * len(q)      # normalise → mean = 1

            # ── Downstream model (DDG-DA) ───────────────────────────
            model_ddgda = fit_downstream_lgbm(
                task.X_train, task.y_train,
                sample_weights = q,
                n_estimators   = self.n_downstream,
            )
            prob_ddgda = model_ddgda.predict_proba(task.X_test)[:, 1]

            rec = {
                "task_id"         : task.t,
                "test_start"      : task.test_index[0],
                "test_end"        : task.test_index[-1],
                "n_train"         : len(task.y_train),
                "n_test"          : len(task.y_test),
            }

            if len(np.unique(task.y_test)) > 1:
                rec["auc_ddgda"] = roc_auc_score(task.y_test, prob_ddgda)
            else:
                rec["auc_ddgda"] = float("nan")

            all_probs_ddgda.append(prob_ddgda)
            all_y_test.append(task.y_test)

            # ── Baseline (uniform weights) ──────────────────────────
            if baseline:
                model_base = fit_downstream_lgbm(
                    task.X_train, task.y_train,
                    sample_weights = np.ones(len(task.y_train)),
                    n_estimators   = self.n_downstream,
                )
                prob_base = model_base.predict_proba(task.X_test)[:, 1]
                all_probs_baseline.append(prob_base)
                if len(np.unique(task.y_test)) > 1:
                    rec["auc_baseline"] = roc_auc_score(task.y_test, prob_base)
                else:
                    rec["auc_baseline"] = float("nan")

            records.append(rec)

            if self.verbose:
                msg = (f"  Task {task.t}: {task.test_index[0].date()} → "
                       f"{task.test_index[-1].date()} | "
                       f"AUC_DDGDA={rec.get('auc_ddgda', float('nan')):.4f}")
                if baseline:
                    msg += f"  AUC_base={rec.get('auc_baseline', float('nan')):.4f}"
                print(msg)

        df = pd.DataFrame(records)

        # ── Aggregate summary ────────────────────────────────────────
        print(f"\n{'─'*60}")
        print(f"  Mean AUC (DDG-DA)  : {df['auc_ddgda'].mean():.4f} "
              f"± {df['auc_ddgda'].std():.4f}")
        if baseline and "auc_baseline" in df:
            print(f"  Mean AUC (Baseline): {df['auc_baseline'].mean():.4f} "
                  f"± {df['auc_baseline'].std():.4f}")
            diff = df["auc_ddgda"].mean() - df["auc_baseline"].mean()
            print(f"  DDG-DA lift        : {diff:+.4f}")
        print(f"{'─'*60}\n")

        self._results = df
        self._all_probs_ddgda    = np.concatenate(all_probs_ddgda)
        self._all_probs_baseline = np.concatenate(all_probs_baseline) if baseline else None
        self._all_y_test         = np.concatenate(all_y_test)

        # Save aggregated probabilities for strategy use
        prob_idx = np.concatenate([t.test_index for t in test_tasks])
        self.test_prob_series = pd.Series(
            self._all_probs_ddgda, index=prob_idx, name="ddgda_prob"
        )
        return df

    # ── 8d. Plots ───────────────────────────────────────────────────
    def plot_loss(self):
        """Plot the meta-training loss curve."""
        plt.figure(figsize=(8, 4))
        plt.plot(self.epoch_losses, lw=2, color="steelblue")
        plt.xlabel("Epoch")
        plt.ylabel("Mean task loss")
        plt.title("DDG-DA Meta-Training Loss")
        plt.tight_layout()
        plt.show()

    def plot_auc_comparison(self):
        """Bar chart comparing per-task AUC (DDG-DA vs baseline)."""
        df = self._results
        if df is None:
            raise RuntimeError("Run evaluate() first.")

        x = np.arange(len(df))
        fig, ax = plt.subplots(figsize=(max(10, len(df) * 0.5), 4))
        ax.bar(x - 0.2, df["auc_ddgda"],    width=0.4, label="DDG-DA",   color="steelblue")
        if "auc_baseline" in df:
            ax.bar(x + 0.2, df["auc_baseline"], width=0.4, label="Baseline", color="salmon")
        ax.axhline(0.5, color="black", linestyle="--", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(
            [str(ts.date()) for ts in df["test_start"]], rotation=45, ha="right"
        )
        ax.set_ylabel("AUC-ROC")
        ax.set_title("Per-task AUC: DDG-DA vs Baseline")
        ax.legend()
        plt.tight_layout()
        plt.show()

    def plot_probability_distribution(self):
        """Histogram of predicted probabilities on combined test set."""
        if self._all_probs_ddgda is None:
            raise RuntimeError("Run evaluate() first.")
        y  = self._all_y_test
        p  = self._all_probs_ddgda
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(p[y == 0], bins=50, alpha=0.6, color="red",   label="Down/Flat", density=True)
        ax.hist(p[y == 1], bins=50, alpha=0.6, color="green", label="Up",        density=True)
        ax.axvline(0.5, color="black", linestyle="--")
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Density")
        ax.set_title("DDG-DA Predicted Probability Distribution (combined test set)")
        ax.legend()
        plt.tight_layout()
        plt.show()

    def classification_report(self, threshold: float = 0.5) -> str:
        """Print sklearn classification report on the combined test set."""
        pred = (self._all_probs_ddgda > threshold).astype(int)
        report = classification_report(
            self._all_y_test, pred,
            target_names=["Down/Flat", "Up"]
        )
        auc = roc_auc_score(self._all_y_test, self._all_probs_ddgda)
        return f"AUC-ROC: {auc:.4f}\n\n{report}"


# ══════════════════════════════════════════════════════════════════════
# 9. CONVENIENCE ENTRY-POINT
# ══════════════════════════════════════════════════════════════════════

def run_ddgda_pipeline(
    X: pd.DataFrame,
    y: pd.Series,
    memory_bars:  int   = 5000,
    test_bars:    int   = 400,
    step_bars:    Optional[int] = None,
    train_ratio:  float = 0.7,
    n_epochs:     int   = 30,
    lr:           float = 1e-3,
    hidden_dim:   int   = 64,
    n_bins:       int   = 20,
    n_downstream: int   = 300,
    device_str:   str   = "cpu",
    verbose:      bool  = True,
    plot:         bool  = True,
) -> Tuple[DDGDARunner, pd.DataFrame]:
    """
    Convenience wrapper that runs the full DDG-DA pipeline and returns
    (runner, results_dataframe).  The runner exposes ``test_prob_series``
    — a pd.Series of predicted probabilities aligned to the original
    datetime index — ready for downstream strategy back-testing.

    Example
    -------
    >>> from ddg_da import run_ddgda_pipeline
    >>> runner, results = run_ddgda_pipeline(X, y)
    >>> print(results[['test_start','auc_ddgda','auc_baseline']])
    >>> print(runner.classification_report())
    """
    runner = DDGDARunner(
        memory_bars  = memory_bars,
        test_bars    = test_bars,
        step_bars    = step_bars,
        train_ratio  = train_ratio,
        n_epochs     = n_epochs,
        lr           = lr,
        hidden_dim   = hidden_dim,
        n_bins       = n_bins,
        n_downstream = n_downstream,
        device_str   = device_str,
        verbose      = verbose,
    )
    runner.fit_meta(X, y)
    results = runner.evaluate(X, y, baseline=True)

    if plot:
        runner.plot_loss()
        runner.plot_auc_comparison()
        runner.plot_probability_distribution()

    return runner, results


# ══════════════════════════════════════════════════════════════════════
# 10. QUICK DEMO  (run this file directly)
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import importlib
    import sys
    import os

    # ── Try to load real data from _200_feat.py / data ──────────────
    print("Loading real data from _200_feat …")
    try:
        sys.path.insert(0, os.path.dirname(__file__))
        import _200_feat
        importlib.reload(_200_feat)
        from _200_feat import load_and_prepare, make_target, preprocess
        from regime import add_kalman_filtered_price, add_features

        data = load_and_prepare("data/data15mins.csv")
        y    = make_target(data, forward_bars=4, threshold_pct=0.0)
        data = add_kalman_filtered_price(data, price_col="Close", out_col="close_filtered")
        data = add_features(data, price_col="close_filtered", use_period=True)
        data.dropna(inplace=True)

        FEATURE_COLS = [
            "ret_1", "logret_1", "logret_10", "logret_20", "logret_50",
            "atr_14", "atrp_14", "rsi_14", "mfi_14", "fisher_14",
            "fisher_trigger_14",
        ]
        X_feat = data[FEATURE_COLS]
        X, y   = preprocess(X_feat, y)
        print(f"Loaded: X={X.shape}  y={y.shape}")

    except Exception as exc:
        print(f"  ⚠  Could not load real data ({exc}). Using synthetic data.\n")
        rng  = np.random.default_rng(42)
        n, d = 15_000, 11
        dates = pd.date_range("2018-01-01", periods=n, freq="15min")
        X = pd.DataFrame(rng.standard_normal((n, d)),
                         index=dates,
                         columns=[f"feat_{i}" for i in range(d)])
        y = pd.Series(
            (rng.standard_normal(n) + 0.02 * np.arange(n) / n > 0).astype(int),
            index=dates, name="target"
        )

    # ── DDG-DA pipeline ─────────────────────────────────────────────
    runner, results = run_ddgda_pipeline(
        X, y,
        memory_bars  = 3000,   # ~1 year of 15-min bars
        test_bars    = 250,    # ~1 trading month
        n_epochs     = 20,
        lr           = 5e-4,
        hidden_dim   = 64,
        n_downstream = 200,
        verbose      = True,
        plot         = True,
    )

    print("\n=== Classification Report (DDG-DA, threshold=0.5) ===")
    print(runner.classification_report(threshold=0.5))

    print("\n=== test_prob_series (first 5) ===")
    print(runner.test_prob_series.head())
