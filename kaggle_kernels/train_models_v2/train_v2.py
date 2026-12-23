"""NeuroMindNet v2 (NeuroMind-RGA): Publishable EEG Mindfulness State & Trait Benchmark Suite.

Upgrades over Shang et al. (2023) & NeuroMindNet v1 — designed for Kaggle Tesla T4 GPU:
1. Full-Resolution 250 Hz Tri-Branch Architecture (NeuroMindNet-v2):
   - Branch 1: Full-res 250 Hz Multi-Scale Spatio-Temporal Conv + SE + 2-Layer Transformer.
   - Branch 2: Differentiable Multi-Band Trace-Normalized SPD Covariance / BiMap Connectivity Branch
               (100% scale-invariant across labs/headsets & 100% opset-17 ONNX-native).
   - Branch 3: 88-D Neurophysiological Spectral Biomarker Encoder with feature jitter/dropout.
   - Interpretable 3-Way Softmax Gated Fusion (outputs live per-sample [Temporal, Connectivity, Spectral] weights).
2. Masked-EEG Self-Supervised Pretraining (EEG-MAE) strictly on unlabeled train_val epochs.
3. Subject-Adversarial Invariance (Gradient Reversal Layer / DANN) + Branch Dropout + Subject-Mixup.
4. Temperature Scaling Calibration (ECE before/after) baked into exported ONNX logits.
5. Comprehensive Multi-Run Verification:
   - Full 5-Fold StratifiedGroupKFold Inter-Subject CV (10 models x 6 tasks).
   - Full 5-Fold Stratified Mix-Subject CV (Shang et al. Table 2 comparison).
   - 5-Stage Progressive Ablation Study (A0 Base -> +SPD -> +SSL -> +GRL/Mixup -> +Unsupervised Test-Time EA).
   - 3-Seed Production Evaluation on Sealed Held-Out (20 unseen subjects) & External ds001787 (22 subjects).
   - Unified Multi-Task vs Per-Task Specialist Comparison + Subject-Transfer Fine-Tuning.
   - Paired Wilcoxon Signed-Rank, McNemar's Test, Kruskal-Wallis, Per-Branch CCA (Table 7), and Opset-17 ONNX Export.
"""

from __future__ import annotations

import copy
import functools
import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

print = functools.partial(print, flush=True)

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from scipy import signal, special, stats
from sklearn.cross_decomposition import CCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

try:
    import onnx

    HAS_ONNX = True
except ImportError:
    onnx = None
    HAS_ONNX = False

SEED = 42
SEEDS = [42, 137, 2026]
FS = 250
N_CH = 32
N_T = 1250
N_FEAT = 88
WORK_DIR = Path("/kaggle/working")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(SEED)
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True

print(
    f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | "
    f"CPUs: {os.cpu_count()} | PyTorch: {torch.__version__} | HAS_ONNX={HAS_ONNX}"
)


# ==============================================================================
# 0. DATA LOADING & PREPROCESSING UTILITIES
# ==============================================================================
def find_dataset_dir() -> Path:
    for root in [Path("/kaggle/input"), Path("/kaggle/working")]:
        if not root.exists():
            continue
        for p in root.rglob("train_val_epochs.npz"):
            return p.parent
    raise FileNotFoundError("Could not locate train_val_epochs.npz under /kaggle/input")


def load_npz(path: Path) -> dict[str, np.ndarray]:
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def normalize_epoch_signals(X: np.ndarray) -> np.ndarray:
    """Per-epoch, per-channel z-score normalization (100% causal single-epoch browser compatible)."""
    Xf = X.astype(np.float32)
    mean = np.mean(Xf, axis=-1, keepdims=True)
    std = np.std(Xf, axis=-1, keepdims=True) + 1e-6
    return np.clip((Xf - mean) / std, -8.0, 8.0).astype(np.float32)


def euclidean_align_by_subject(X: np.ndarray, subjects: np.ndarray) -> np.ndarray:
    """Unsupervised subject-wise Euclidean Alignment (He & Wu 2019): X' = R_s^{-1/2} X. Uses ZERO labels."""
    X_out = np.empty_like(X, dtype=np.float32)
    for sub in np.unique(subjects):
        idx = np.where(subjects == sub)[0]
        Xs = X[idx].astype(np.float64)
        Xs = Xs - np.mean(Xs, axis=-1, keepdims=True)
        covs = np.einsum("nct,ndt->ncd", Xs, Xs) / float(Xs.shape[-1])
        R_bar = np.mean(covs, axis=0)
        R_bar = 0.5 * (R_bar + R_bar.T)
        tr = float(np.trace(R_bar)) / float(R_bar.shape[0]) + 1e-6
        R_bar = R_bar + (1e-3 * tr) * np.eye(R_bar.shape[0])
        evals, evecs = np.linalg.eigh(R_bar)
        evals = np.maximum(evals, 1e-6)
        R_inv_sqrt = (evecs / np.sqrt(evals)) @ evecs.T
        X_out[idx] = np.einsum("cd,ndt->nct", R_inv_sqrt, Xs).astype(np.float32)
    return normalize_epoch_signals(X_out)


# ==============================================================================
# 1. TRADITIONAL ML: COVARIANCE-DOMAIN CSP + SVM, FBCSP + SVM, LGBM, XGB
# ==============================================================================
def compute_cov_matrices(X: np.ndarray, batch: int = 512) -> np.ndarray:
    n, c, _ = X.shape
    covs = np.empty((n, c, c), dtype=np.float32)
    for st in range(0, n, batch):
        xb = X[st : st + batch].astype(np.float32)
        xb = xb - np.mean(xb, axis=-1, keepdims=True)
        cm = np.matmul(xb, np.swapaxes(xb, 1, 2))
        tr = np.trace(cm, axis1=1, axis2=2)[:, None, None] + 1e-9
        covs[st : st + batch] = cm / tr
    return covs


def compute_filterbank_covs(X: np.ndarray) -> list[np.ndarray]:
    bands = [(1, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32), (32, 40)]
    out: list[np.ndarray] = []
    Xf = X.astype(np.float32)
    for lo, hi in bands:
        sos = signal.butter(4, [lo, hi], btype="bandpass", fs=FS, output="sos")
        xb = signal.sosfiltfilt(sos, Xf, axis=-1).astype(np.float32)
        out.append(compute_cov_matrices(xb))
        del xb
    return out


class BinaryCSP:
    def __init__(self, n_components: int = 4, reg: float = 1e-4):
        self.n_components = n_components
        self.reg = reg
        self.filters_: np.ndarray | None = None

    def fit(self, covs: np.ndarray, y: np.ndarray) -> "BinaryCSP":
        classes = np.unique(y)
        cov0 = np.mean(covs[y == classes[0]], axis=0, dtype=np.float64)
        cov1 = np.mean(covs[y == classes[1]], axis=0, dtype=np.float64)
        composite = cov0 + cov1 + self.reg * np.eye(covs.shape[1])
        evals, evecs = np.linalg.eigh(composite)
        evals = np.maximum(evals, 1e-8)
        W = (evecs / np.sqrt(evals)) @ evecs.T
        S0 = 0.5 * ((W @ cov0 @ W.T) + (W @ cov0 @ W.T).T)
        _, U = np.linalg.eigh(S0)
        half = self.n_components // 2
        sel = np.concatenate([np.arange(half), np.arange(U.shape[1] - half, U.shape[1])])
        self.filters_ = (U[:, sel].T @ W).astype(np.float32)
        return self

    def transform(self, covs: np.ndarray) -> np.ndarray:
        assert self.filters_ is not None
        var = np.einsum("fc,ncd,fd->nf", self.filters_, covs, self.filters_) + 1e-9
        return np.log(var / (np.sum(var, axis=1, keepdims=True) + 1e-9)).astype(np.float32)


class MultiClassCSP:
    def __init__(self, n_components: int = 4):
        self.n_components = n_components
        self.csps: list[BinaryCSP] = []

    def fit(self, covs: np.ndarray, y: np.ndarray) -> "MultiClassCSP":
        classes = np.unique(y)
        self.csps = []
        if len(classes) == 2:
            self.csps.append(BinaryCSP(self.n_components).fit(covs, y))
        else:
            for c in classes:
                self.csps.append(BinaryCSP(self.n_components).fit(covs, (y == c).astype(int)))
        return self

    def transform(self, covs: np.ndarray) -> np.ndarray:
        return np.concatenate([c.transform(covs) for c in self.csps], axis=1)


def eval_csp_svm(
    cov_tr: np.ndarray,
    y_tr: np.ndarray,
    cov_te: np.ndarray,
    y_te: np.ndarray,
    use_fb: bool = False,
    fb_tr: list[np.ndarray] | None = None,
    fb_te: list[np.ndarray] | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    if not use_fb:
        csp = MultiClassCSP(4).fit(cov_tr, y_tr)
        F_tr = csp.transform(cov_tr)
        F_te = csp.transform(cov_te)
    else:
        assert fb_tr is not None and fb_te is not None
        tr_parts, te_parts = [], []
        for b_tr, b_te in zip(fb_tr, fb_te):
            csp = MultiClassCSP(4).fit(b_tr, y_tr)
            tr_parts.append(csp.transform(b_tr))
            te_parts.append(csp.transform(b_te))
        F_tr = np.concatenate(tr_parts, axis=1)
        F_te = np.concatenate(te_parts, axis=1)
        k_best = min(24, F_tr.shape[1])
        sel = SelectKBest(f_classif, k=k_best)
        F_tr = np.nan_to_num(sel.fit_transform(F_tr, y_tr), nan=0.0)
        F_te = np.nan_to_num(sel.transform(F_te), nan=0.0)

    scaler = StandardScaler().fit(F_tr)
    clf = SVC(C=1.0, kernel="rbf", probability=False, class_weight="balanced", cache_size=500, random_state=SEED)
    clf.fit(scaler.transform(F_tr), y_tr)
    dec = clf.decision_function(scaler.transform(F_te))
    if dec.ndim == 1:
        p1 = special.expit(dec)
        probs = np.column_stack([1.0 - p1, p1])
    else:
        probs = special.softmax(dec, axis=1)
    return compute_metrics(y_te, probs), probs


def run_lgb(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    clf = lgb.LGBMClassifier(
        n_estimators=260, learning_rate=0.04, num_leaves=31, subsample=0.8, colsample_bytree=0.8,
        min_child_samples=20, reg_alpha=0.1, reg_lambda=1.0, class_weight="balanced",
        random_state=SEED, verbose=-1, n_jobs=4,
    )
    clf.fit(X_tr, y_tr)
    probs = clf.predict_proba(X_te)
    return compute_metrics(y_te, probs), probs


def run_xgb(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, n_cls: int) -> tuple[dict[str, Any], np.ndarray]:
    counts = np.maximum(np.bincount(y_tr, minlength=n_cls).astype(np.float32), 1.0)
    sw = (len(y_tr) / (n_cls * counts))[y_tr]
    clf = xgb.XGBClassifier(
        n_estimators=260, learning_rate=0.04, max_depth=5, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=1.0, eval_metric="mlogloss" if n_cls > 2 else "logloss",
        random_state=SEED, n_jobs=4, tree_method="hist",
    )
    clf.fit(X_tr, y_tr, sample_weight=sw)
    probs = clf.predict_proba(X_te)
    return compute_metrics(y_te, probs), probs


# ==============================================================================
# 2. FULL-RESOLUTION 250 Hz BASELINES + PROPOSED NEUROMINDNET-V2 (RGA)
# ==============================================================================
class GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float) -> torch.Tensor:
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float) -> torch.Tensor:
    return GradReverseFn.apply(x, lambd)


class ShallowConvNet(nn.Module):
    """Full-Resolution 250 Hz Shallow ConvNet (Schirrmeister 2017 / Shang 2023 Fig. 2)."""

    def __init__(self, n_ch: int = N_CH, n_classes: int = 4):
        super().__init__()
        self.temp_conv = nn.Conv2d(1, 40, kernel_size=(1, 25), stride=(1, 2), padding=(0, 12), bias=False)
        self.spat_conv = nn.Conv2d(40, 40, kernel_size=(n_ch, 1), bias=False)
        self.bn = nn.BatchNorm2d(40)
        self.pool = nn.AvgPool2d(kernel_size=(1, 35), stride=(1, 8))
        self.drop = nn.Dropout(0.45)
        with torch.no_grad():
            flat = self.forward_features(torch.zeros(1, 1, n_ch, N_T)).numel()
        self.fc = nn.Linear(flat, n_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.bn(self.spat_conv(self.temp_conv(x)))
        x = torch.log(torch.clamp(self.pool(x * x), min=1e-6))
        return x.flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.drop(self.forward_features(x)))


class DeepConvNet(nn.Module):
    """Full-Resolution 250 Hz Deep ConvNet (Shang 2023 Fig. 3)."""

    def __init__(self, n_ch: int = N_CH, n_classes: int = 4):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 25, kernel_size=(1, 15), stride=(1, 2), padding=(0, 7), bias=False),
            nn.Conv2d(25, 25, kernel_size=(n_ch, 1), bias=False),
            nn.BatchNorm2d(25),
            nn.ELU(),
            nn.MaxPool2d(kernel_size=(1, 3), stride=(1, 3)),
            nn.Dropout(0.35),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(25, 50, kernel_size=(1, 10), padding=(0, 4), bias=False),
            nn.BatchNorm2d(50),
            nn.ELU(),
            nn.MaxPool2d(kernel_size=(1, 3), stride=(1, 3)),
            nn.Dropout(0.35),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(50, 100, kernel_size=(1, 10), padding=(0, 4), bias=False),
            nn.BatchNorm2d(100),
            nn.ELU(),
            nn.MaxPool2d(kernel_size=(1, 3), stride=(1, 3)),
            nn.Dropout(0.35),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(100, 200, kernel_size=(1, 5), padding=(0, 2), bias=False),
            nn.BatchNorm2d(200),
            nn.ELU(),
            nn.MaxPool2d(kernel_size=(1, 3), stride=(1, 3)),
            nn.Dropout(0.35),
        )
        with torch.no_grad():
            flat = self.forward_features(torch.zeros(1, 1, n_ch, N_T)).numel()
        self.fc = nn.Linear(flat, n_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.block4(self.block3(self.block2(self.block1(x)))).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.forward_features(x))


class EEGNet(nn.Module):
    """Full-Resolution 250 Hz EEGNet-8,2 (Lawhern 2018)."""

    def __init__(self, n_ch: int = N_CH, n_classes: int = 4, F1: int = 8, D: int = 2, F2: int = 16):
        super().__init__()
        self.firstconv = nn.Sequential(
            nn.Conv2d(1, F1, kernel_size=(1, 63), stride=(1, 2), padding=(0, 31), bias=False),
            nn.BatchNorm2d(F1),
        )
        self.depthwise = nn.Sequential(
            nn.Conv2d(F1, F1 * D, kernel_size=(n_ch, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4), stride=(1, 4)),
            nn.Dropout(0.35),
        )
        self.separable = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, kernel_size=(1, 15), padding=(0, 7), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8), stride=(1, 8)),
            nn.Dropout(0.35),
        )
        with torch.no_grad():
            flat = self.forward_features(torch.zeros(1, 1, n_ch, N_T)).numel()
        self.fc = nn.Linear(flat, n_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.separable(self.depthwise(self.firstconv(x))).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.forward_features(x))


class SpectralMindMLP(nn.Module):
    """Residual Spectral Biomarker MLP over the 88 standardized neurophysiological features."""

    def __init__(self, in_dim: int = N_FEAT, hidden: int = 128, n_classes: int = 4):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.30))
        self.res1 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.30), nn.Linear(hidden, hidden))
        self.res2 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.30), nn.Linear(hidden, hidden))
        self.head = nn.Linear(hidden, n_classes)

    def forward_features(self, f: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(f)
        h = h + self.res1(h)
        h = h + self.res2(h)
        return h

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(f))


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        mid = max(4, channels // reduction)
        self.fc1 = nn.Linear(channels, mid)
        self.fc2 = nn.Linear(mid, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.sigmoid(self.fc2(F.gelu(self.fc1(x.mean(dim=(2, 3))))))
        return x * w.unsqueeze(-1).unsqueeze(-1)


class ExplicitSelfAttentionBlock(nn.Module):
    """ONNX opset-17 portable Multi-Head Self-Attention block."""

    def __init__(self, dim: int = 64, n_heads: int = 4, dropout: float = 0.25):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim), nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, l, d = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, l, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = self.drop(torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * self.scale, dim=-1))
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(b, l, d)
        x = x + self.drop(self.proj(ctx))
        x = x + self.ffn(self.norm2(x))
        return x


class NeuroMindNetV1(nn.Module):
    """Baseline NeuroMindNet v1 (Dual-Branch 125 Hz strided) retained for direct v1 vs v2 comparison."""

    def __init__(self, n_ch: int = N_CH, n_feat: int = N_FEAT, n_classes: int = 4):
        super().__init__()
        self.stem_ds = nn.AvgPool2d(kernel_size=(1, 2), stride=(1, 2))
        self.ms_short = nn.Sequential(nn.Conv2d(1, 10, kernel_size=(1, 9), stride=(1, 8), padding=(0, 4), bias=False), nn.BatchNorm2d(10))
        self.ms_med = nn.Sequential(nn.Conv2d(1, 10, kernel_size=(1, 21), stride=(1, 8), padding=(0, 10), bias=False), nn.BatchNorm2d(10))
        self.ms_long = nn.Sequential(nn.Conv2d(1, 10, kernel_size=(1, 41), stride=(1, 8), padding=(0, 20), bias=False), nn.BatchNorm2d(10))
        self.spatial = nn.Sequential(
            nn.Conv2d(30, 48, kernel_size=(n_ch, 1), bias=False), nn.BatchNorm2d(48), nn.GELU(),
            SEBlock(48, reduction=4), nn.AvgPool2d(kernel_size=(1, 3), stride=(1, 3)), nn.Dropout(0.25),
        )
        with torch.no_grad():
            d = torch.zeros(1, 1, n_ch, N_T)
            xd = self.stem_ds(d)
            n_tok = self.spatial(torch.cat([self.ms_short(xd), self.ms_med(xd), self.ms_long(xd)], dim=1)).shape[-1]
        self.pos_emb = nn.Parameter(torch.zeros(1, n_tok, 48))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        self.attn1 = ExplicitSelfAttentionBlock(dim=48, n_heads=4, dropout=0.20)
        self.attn2 = ExplicitSelfAttentionBlock(dim=48, n_heads=4, dropout=0.20)
        self.eeg_norm = nn.LayerNorm(96)
        self.spec_enc = nn.Sequential(
            nn.Linear(n_feat, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(128, 96), nn.LayerNorm(96), nn.GELU(),
        )
        self.gate = nn.Sequential(nn.Linear(192, 96), nn.Sigmoid())
        self.fusion_proj = nn.Sequential(nn.Linear(192, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.25))
        self.classifier = nn.Linear(96, n_classes)

    def forward_features(self, x_sig: torch.Tensor, x_feat: torch.Tensor) -> torch.Tensor:
        xd = self.stem_ds(x_sig)
        ms = torch.cat([self.ms_short(xd), self.ms_med(xd), self.ms_long(xd)], dim=1)
        tok = self.spatial(ms).squeeze(2).transpose(1, 2) + self.pos_emb
        tok = self.attn2(self.attn1(tok))
        mp = tok.mean(dim=1)
        sp = torch.sqrt(torch.mean((tok - mp.unsqueeze(1)) ** 2, dim=1) + 1e-6)
        z_eeg = self.eeg_norm(torch.cat([mp, sp], dim=1))
        z_spec = self.spec_enc(x_feat)
        cat = torch.cat([z_eeg, z_spec], dim=1)
        g = self.gate(cat)
        return self.fusion_proj(cat) + (g * z_eeg + (1.0 - g) * z_spec)

    def forward(self, x_sig: torch.Tensor, x_feat: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x_sig, x_feat))


class FullResTemporalEncoder(nn.Module):
    """Branch 1: Full-Resolution 250 Hz Multi-Scale Spatio-Temporal Conv + SE + 2-Layer Transformer."""

    def __init__(self, n_ch: int = N_CH, embed_dim: int = 64):
        super().__init__()
        self.ms_fast = nn.Sequential(nn.Conv2d(1, 12, kernel_size=(1, 15), stride=(1, 4), padding=(0, 7), bias=False), nn.BatchNorm2d(12))
        self.ms_mid = nn.Sequential(nn.Conv2d(1, 12, kernel_size=(1, 31), stride=(1, 4), padding=(0, 15), bias=False), nn.BatchNorm2d(12))
        self.ms_slow = nn.Sequential(nn.Conv2d(1, 12, kernel_size=(1, 63), stride=(1, 4), padding=(0, 31), bias=False), nn.BatchNorm2d(12))
        self.spatial = nn.Sequential(
            nn.Conv2d(36, embed_dim, kernel_size=(n_ch, 1), bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
            SEBlock(embed_dim, reduction=4),
            nn.AvgPool2d(kernel_size=(1, 8), stride=(1, 8)),  # 313 -> 39 tokens (~128 ms/token)
            nn.Dropout(0.30),
        )
        with torch.no_grad():
            d = torch.zeros(1, 1, n_ch, N_T)
            n_tok = self.spatial(torch.cat([self.ms_fast(d), self.ms_mid(d), self.ms_slow(d)], dim=1)).shape[-1]
        self.n_tok = n_tok
        self.pos_emb = nn.Parameter(torch.zeros(1, n_tok, embed_dim))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        self.attn1 = ExplicitSelfAttentionBlock(dim=embed_dim, n_heads=4, dropout=0.25)
        self.attn2 = ExplicitSelfAttentionBlock(dim=embed_dim, n_heads=4, dropout=0.25)
        self.out_proj = nn.Sequential(nn.Linear(embed_dim * 2, embed_dim), nn.LayerNorm(embed_dim), nn.GELU())

    def encode_tokens(self, x_sig: torch.Tensor) -> torch.Tensor:
        ms = torch.cat([self.ms_fast(x_sig), self.ms_mid(x_sig), self.ms_slow(x_sig)], dim=1)
        tok = self.spatial(ms).squeeze(2).transpose(1, 2) + self.pos_emb
        return self.attn2(self.attn1(tok))

    def forward(self, x_sig: torch.Tensor) -> torch.Tensor:
        tok = self.encode_tokens(x_sig)
        mp = tok.mean(dim=1)
        sp = torch.sqrt(torch.mean((tok - mp.unsqueeze(1)) ** 2, dim=1) + 1e-6)
        return self.out_proj(torch.cat([mp, sp], dim=1))


class MultiBandSPDConnectivityBranch(nn.Module):
    """Branch 2: Differentiable Multi-Band Trace-Normalized SPD Covariance / BiMap Connectivity Encoder.

    Uses 5 fixed-geometry neurophysiological FIR bandpass filters (Delta, Theta, Alpha, Beta, Gamma)
    implemented as a depthwise Conv2d (initialized via Hann-windowed sinc FIR kernels, lightly tunable),
    computes exact trace-normalized [B, 5, 32, 32] spatial covariance matrices (scale-invariant across labs),
    applies SPDNet-style BiMap spatial projections (W_b S_b W_b^T -> Log-Diag FBCSP + Off-Diag Connectivity),
    using 100% standard opset-17 ONNX operations.
    """

    def __init__(self, n_ch: int = N_CH, n_bands: int = 5, n_proj: int = 12, out_dim: int = 64):
        super().__init__()
        self.n_ch = n_ch
        self.n_bands = n_bands
        self.n_proj = n_proj
        # 5 FIR bandpass temporal filters applied identically to every channel
        self.band_conv = nn.Conv2d(1, n_bands, kernel_size=(1, 65), stride=(1, 2), padding=(0, 32), bias=False)
        self._init_fir_filterbank()

        # Learnable SPDNet BiMap projection matrices per band: W_b in R^{n_bands x n_proj x n_ch}
        self.bimap_w = nn.Parameter(torch.empty(n_bands, n_proj, n_ch))
        for b in range(n_bands):
            nn.init.orthogonal_(self.bimap_w[b])

        # Off-diagonal connectivity spatial CNN over projected [B, n_bands, n_proj, n_proj] SPD matrices
        self.conn_conv = nn.Sequential(
            nn.Conv2d(n_bands, 24, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
            nn.AvgPool2d(2),
            nn.Conv2d(24, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.register_buffer("eye_ch", torch.eye(n_ch).unsqueeze(0).unsqueeze(0))
        self.register_buffer("eye_proj", torch.eye(n_proj).unsqueeze(0).unsqueeze(0))

        self.out_proj = nn.Sequential(
            nn.Linear(n_bands * n_proj + 32, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(96, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def _init_fir_filterbank(self) -> None:
        band_edges = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
        with torch.no_grad():
            for i, (lo, hi) in enumerate(band_edges):
                taps = signal.firwin(65, [lo, hi], pass_zero=False, fs=FS, window="hann")
                self.band_conv.weight[i, 0, 0, :] = torch.from_numpy(taps.astype(np.float32))

    def forward(self, x_sig: torch.Tensor) -> torch.Tensor:
        # x_sig: [B, 1, 32, 1250] -> z: [B, 5, 32, 625]
        z = self.band_conv(x_sig)
        z = z - z.mean(dim=-1, keepdim=True)
        # Spatial covariance S = Z Z^T / trace(Z Z^T) -> [B, 5, 32, 32]
        cov = torch.matmul(z, z.transpose(-1, -2))  # [B, 5, 32, 32]
        # Trace via elementwise multiply with eye_ch (ONNX-clean, no torch.diagonal issues)
        tr = (cov * self.eye_ch).sum(dim=(-1, -2), keepdim=True) + 1e-5
        cov_norm = cov / tr + 1e-3 * self.eye_ch

        # BiMap: P = W S W^T -> [B, 5, n_proj, n_proj]
        w = self.bimap_w.unsqueeze(0)  # [1, 5, n_proj, 32]
        p = torch.matmul(torch.matmul(w, cov_norm), w.transpose(-1, -2))

        # Log-diagonal variances (differentiable FBCSP features): [B, 5 * n_proj]
        diag_var = (p * self.eye_proj).sum(dim=-1)  # [B, 5, n_proj]
        log_var = torch.log(torch.clamp(diag_var, min=1e-5)).flatten(1)

        # Signed log compression of off-diagonal connectivity matrix for CNN
        p_comp = torch.sign(p) * torch.log1p(torch.abs(p) * 10.0)
        conn_feat = self.conn_conv(p_comp).flatten(1)  # [B, 32]
        return self.out_proj(torch.cat([log_var, conn_feat], dim=1))


class MaskedEEGPretrainer(nn.Module):
    """EEG-MAE Self-Supervised Pretrainer (Masked Temporal Patch Reconstruction, Shang et al. Sec. 5)."""

    def __init__(self, encoder: FullResTemporalEncoder, embed_dim: int = 64):
        super().__init__()
        self.encoder = encoder
        # Reconstruct downsampled 32-channel temporal envelope [B, 32, n_tok] from Transformer tokens
        self.decoder = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.GELU(),
            nn.Linear(64, N_CH),
        )
        self.target_pool = nn.AdaptiveAvgPool1d(encoder.n_tok)

    def forward(self, x_sig: torch.Tensor, mask_ratio: float = 0.40) -> torch.Tensor:
        # Target: pooled normalized waveform & energy envelope across tokens [B, n_tok, 32]
        raw_2d = x_sig.squeeze(1)  # [B, 32, 1250]
        target = self.target_pool(raw_2d).transpose(1, 2)  # [B, n_tok, 32]

        # Mask random temporal blocks (~160 ms each) in input signal
        b, _, c, t = x_sig.shape
        n_patches = 25  # 50 samples = 200 ms each
        patch_len = t // n_patches
        patch_mask = (torch.rand(b, 1, 1, n_patches, device=x_sig.device) > mask_ratio).float()
        time_mask = patch_mask.repeat_interleave(patch_len, dim=-1)
        if time_mask.shape[-1] < t:
            time_mask = F.pad(time_mask, (0, t - time_mask.shape[-1]), value=1.0)
        x_masked = x_sig * time_mask

        tok = self.encoder.encode_tokens(x_masked)  # [B, n_tok, embed_dim]
        pred = self.decoder(tok)  # [B, n_tok, 32]
        return F.smooth_l1_loss(pred, target)


class NeuroMindNetV2(nn.Module):
    """Proposed Tri-Branch Riemannian-Spectral Gated Attention Network (NeuroMind-RGA).

    - Configurable ablation flags: `use_spd`, `use_grl`, `n_subjects`.
    - Includes calibrated temperature buffer (`temperature`) applied directly to logits.
    - ONNX export wrapper returns `(calibrated_logits, branch_weights)` where `branch_weights` is [B, 3].
    """

    def __init__(
        self,
        n_ch: int = N_CH,
        n_feat: int = N_FEAT,
        n_classes: int = 4,
        embed_dim: int = 64,
        use_spd: bool = True,
        n_subjects: int = 0,
        branch_drop_p: float = 0.15,
    ):
        super().__init__()
        self.use_spd = use_spd
        self.branch_drop_p = branch_drop_p
        self.n_classes = n_classes

        self.temp_enc = FullResTemporalEncoder(n_ch=n_ch, embed_dim=embed_dim)
        self.conn_enc = MultiBandSPDConnectivityBranch(n_ch=n_ch, n_bands=5, n_proj=12, out_dim=embed_dim) if use_spd else None
        self.spec_enc = nn.Sequential(
            nn.Linear(n_feat, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.30),
            nn.Linear(128, embed_dim), nn.LayerNorm(embed_dim), nn.GELU(),
        )

        n_branches = 3 if use_spd else 2
        self.gate_net = nn.Sequential(
            nn.Linear(embed_dim * n_branches, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(64, n_branches),
        )
        self.fusion_res = nn.Sequential(
            nn.Linear(embed_dim * n_branches, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(0.30),
        )
        self.fused_norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, n_classes)

        # Auxiliary modality-balanced training heads (prevent branch starvation)
        self.aux_temp = nn.Linear(embed_dim, n_classes)
        self.aux_conn = nn.Linear(embed_dim, n_classes) if use_spd else None
        self.aux_spec = nn.Linear(embed_dim, n_classes)

        # Subject-Adversarial Discriminator (training only, via GRL on signal branches)
        self.subj_disc = (
            nn.Sequential(
                nn.Linear(embed_dim * (2 if use_spd else 1), 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(0.25),
                nn.Linear(64, n_subjects),
            )
            if n_subjects > 1
            else None
        )

        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float32))

    def encode_branches(self, x_sig: torch.Tensor, x_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        z_t = self.temp_enc(x_sig)
        z_c = self.conn_enc(x_sig) if self.conn_enc is not None else None
        if self.training:
            x_feat = x_feat + 0.05 * torch.randn_like(x_feat)
            f_mask = (torch.rand_like(x_feat) > 0.08).float()
            x_feat = x_feat * f_mask
        z_s = self.spec_enc(x_feat)
        return z_t, z_c, z_s

    def fuse(self, z_t: torch.Tensor, z_c: torch.Tensor | None, z_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_spd and z_c is not None:
            cat = torch.cat([z_t, z_c, z_s], dim=1)
            raw_w = torch.softmax(self.gate_net(cat), dim=-1)  # [B, 3]
            if self.training and self.branch_drop_p > 0.0:
                keep = (torch.rand(raw_w.size(0), 3, device=raw_w.device) > self.branch_drop_p).float()
                # Guarantee at least 1 branch remains active
                all_zero = (keep.sum(dim=1, keepdim=True) < 0.5).float()
                keep = keep + all_zero * torch.tensor([[0.0, 0.0, 1.0]], device=raw_w.device)
                w = raw_w * keep
                w = w / (w.sum(dim=1, keepdim=True) + 1e-6)
            else:
                w = raw_w
            blended = w[:, 0:1] * z_t + w[:, 1:2] * z_c + w[:, 2:3] * z_s
            z = self.fused_norm(blended + 0.5 * self.fusion_res(cat))
            return z, w
        else:
            cat = torch.cat([z_t, z_s], dim=1)
            w2 = torch.softmax(self.gate_net(cat), dim=-1)  # [B, 2]
            blended = w2[:, 0:1] * z_t + w2[:, 1:2] * z_s
            z = self.fused_norm(blended + 0.5 * self.fusion_res(cat))
            # Pad middle connectivity weight with 0 for unified [B, 3] interface
            zeros = torch.zeros_like(w2[:, 0:1])
            w3 = torch.cat([w2[:, 0:1], zeros, w2[:, 1:2]], dim=1)
            return z, w3

    def forward_features(self, x_sig: torch.Tensor, x_feat: torch.Tensor) -> torch.Tensor:
        z_t, z_c, z_s = self.encode_branches(x_sig, x_feat)
        z, _ = self.fuse(z_t, z_c, z_s)
        return z

    def forward_with_details(self, x_sig: torch.Tensor, x_feat: torch.Tensor, grl_lambda: float = 0.0) -> dict[str, Any]:
        z_t, z_c, z_s = self.encode_branches(x_sig, x_feat)
        z, w = self.fuse(z_t, z_c, z_s)
        logits = self.classifier(z) / torch.clamp(self.temperature, min=0.25, max=5.0)
        out: dict[str, Any] = {
            "logits": logits,
            "branch_weights": w,
            "z_fused": z,
            "z_temp": z_t,
            "z_conn": z_c,
            "z_spec": z_s,
            "aux_temp_logits": self.aux_temp(z_t),
            "aux_conn_logits": self.aux_conn(z_c) if (self.aux_conn is not None and z_c is not None) else None,
            "aux_spec_logits": self.aux_spec(z_s),
            "subj_logits": None,
        }
        if self.subj_disc is not None and grl_lambda > 0.0:
            sig_rep = torch.cat([z_t, z_c], dim=1) if z_c is not None else z_t
            out["subj_logits"] = self.subj_disc(grad_reverse(sig_rep, grl_lambda))
        return out

    def forward(self, x_sig: torch.Tensor, x_feat: torch.Tensor) -> torch.Tensor:
        z_t, z_c, z_s = self.encode_branches(x_sig, x_feat)
        z, _ = self.fuse(z_t, z_c, z_s)
        return self.classifier(z) / torch.clamp(self.temperature, min=0.25, max=5.0)


class NeuroMindV2OnnxWrapper(nn.Module):
    """Exports both calibrated logits AND [Temporal, Connectivity, Spectral] branch weights cleanly."""

    def __init__(self, core: NeuroMindNetV2):
        super().__init__()
        self.core = core

    def forward(self, eeg_signal: torch.Tensor, spectral_features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_t, z_c, z_s = self.core.encode_branches(eeg_signal, spectral_features)
        z, w = self.core.fuse(z_t, z_c, z_s)
        logits = self.core.classifier(z) / torch.clamp(self.core.temperature, min=0.25, max=5.0)
        return logits, w


class UnifiedMultiTaskNeuroMindV2(nn.Module):
    """Unified Multi-Task NeuroMindNet-v2 jointly predicting State (2), Trait (2), and 4-Class (4)."""

    def __init__(self, n_ch: int = N_CH, n_feat: int = N_FEAT, embed_dim: int = 64, n_subjects: int = 0):
        super().__init__()
        self.backbone = NeuroMindNetV2(n_ch=n_ch, n_feat=n_feat, n_classes=4, embed_dim=embed_dim, use_spd=True, n_subjects=n_subjects)
        self.head_state = nn.Linear(embed_dim, 2)
        self.head_trait = nn.Linear(embed_dim, 2)

    def forward_all(self, x_sig: torch.Tensor, x_feat: torch.Tensor, grl_lambda: float = 0.0) -> dict[str, Any]:
        det = self.backbone.forward_with_details(x_sig, x_feat, grl_lambda=grl_lambda)
        det["logits_4class"] = det["logits"]
        det["logits_state"] = self.head_state(det["z_fused"])
        det["logits_trait"] = self.head_trait(det["z_fused"])
        return det


# ==============================================================================
# 3. METRICS, CALIBRATION (ECE), STATISTICAL TESTS, & GPU TRAINING LOOPS
# ==============================================================================
def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(acc[m])) - float(np.mean(conf[m])))
    return float(ece)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    y_pred = np.argmax(probs, axis=1)
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    ece = compute_ece(y_true, probs)
    n_cls = probs.shape[1]
    try:
        auc = float(roc_auc_score(y_true, probs[:, 1]) if n_cls == 2 else roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except Exception:
        auc = float("nan")
    return {
        "accuracy": acc,
        "macro_f1": f1,
        "roc_auc": auc,
        "ece": ece,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(n_cls))).tolist(),
    }


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, float]:
    corr_a = pred_a == y_true
    corr_b = pred_b == y_true
    b = int(np.sum(corr_a & (~corr_b)))  # A right, B wrong
    c = int(np.sum((~corr_a) & corr_b))  # A wrong, B right
    if b + c == 0:
        return {"b": 0, "c": 0, "stat": 0.0, "p_value": 1.0}
    stat = float((abs(b - c) - 1.0) ** 2 / (b + c)) if abs(b - c) >= 1 else 0.0
    p_val = float(stats.chi2.sf(stat, df=1))
    return {"b": b, "c": c, "stat": round(stat, 4), "p_value": round(p_val, 6)}


def make_class_weights(y: np.ndarray, n_classes: int) -> torch.Tensor:
    counts = np.maximum(np.bincount(y, minlength=n_classes).astype(np.float32), 1.0)
    return torch.tensor(len(y) / (n_classes * counts), dtype=torch.float32, device=DEVICE)


def pretrain_eeg_mae(X_sig_unlabeled: np.ndarray, epochs: int = 30, batch_size: int = 128, lr: float = 2e-3) -> dict[str, torch.Tensor]:
    """Masked-EEG Self-Supervised Pretraining strictly on unlabeled train_val signals."""
    t0 = time.time()
    set_seed(SEED)
    enc = FullResTemporalEncoder(n_ch=N_CH, embed_dim=64).to(DEVICE)
    mae = MaskedEEGPretrainer(enc, embed_dim=64).to(DEVICE)
    opt = torch.optim.AdamW(mae.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    xs_all = torch.from_numpy(X_sig_unlabeled[:, None]).to(DEVICE)
    n = xs_all.size(0)
    losses = []
    mae.train()
    for ep in range(epochs):
        perm = torch.randperm(n, device=DEVICE)
        ep_loss = 0.0
        steps = 0
        for st in range(0, n, batch_size):
            idx = perm[st : st + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = mae(xs_all[idx], mask_ratio=0.40)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mae.parameters(), 2.0)
            opt.step()
            ep_loss += float(loss.item())
            steps += 1
        sched.step()
        losses.append(ep_loss / max(1, steps))
    print(f"[EEG-MAE SSL] Pretrained {epochs} epochs on {n} unlabeled train_val epochs in {time.time()-t0:.1f}s | loss {losses[0]:.4f} -> {losses[-1]:.4f}")
    return {k: v.detach().cpu().clone() for k, v in enc.state_dict().items()}


@torch.no_grad()
def predict_torch_probs(
    model: nn.Module,
    X_sig: np.ndarray,
    X_feat: np.ndarray,
    dual_input: bool = False,
    feat_only: bool = False,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X_feat), batch_size):
        if feat_only:
            xf = torch.from_numpy(X_feat[i : i + batch_size]).to(DEVICE, non_blocking=True)
            logits = model(xf)
        elif dual_input:
            xs = torch.from_numpy(X_sig[i : i + batch_size, None]).to(DEVICE, non_blocking=True)
            xf = torch.from_numpy(X_feat[i : i + batch_size]).to(DEVICE, non_blocking=True)
            logits = model(xs, xf)
        else:
            xs = torch.from_numpy(X_sig[i : i + batch_size, None]).to(DEVICE, non_blocking=True)
            logits = model(xs)
        out.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(out, axis=0)


@torch.no_grad()
def predict_v2_with_gates(
    model: NeuroMindNetV2, X_sig: np.ndarray, X_feat: np.ndarray, batch_size: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_list, gates_list = [], []
    for i in range(0, len(X_feat), batch_size):
        xs = torch.from_numpy(X_sig[i : i + batch_size, None]).to(DEVICE, non_blocking=True)
        xf = torch.from_numpy(X_feat[i : i + batch_size]).to(DEVICE, non_blocking=True)
        det = model.forward_with_details(xs, xf, grl_lambda=0.0)
        probs_list.append(torch.softmax(det["logits"], dim=-1).cpu().numpy())
        gates_list.append(det["branch_weights"].cpu().numpy())
    return np.concatenate(probs_list, axis=0), np.concatenate(gates_list, axis=0)


def calibrate_temperature(model: NeuroMindNetV2, X_sig_va: np.ndarray, X_feat_va: np.ndarray, y_va: np.ndarray) -> tuple[float, float, float]:
    """Fit post-hoc temperature scaling on validation logits to minimize NLL & ECE."""
    model.eval()
    model.temperature.fill_(1.0)
    logits_list = []
    with torch.no_grad():
        for i in range(0, len(X_feat_va), 256):
            xs = torch.from_numpy(X_sig_va[i : i + 256, None]).to(DEVICE)
            xf = torch.from_numpy(X_feat_va[i : i + 256]).to(DEVICE)
            logits_list.append(model(xs, xf))
    logits_va = torch.cat(logits_list, dim=0)
    y_t = torch.from_numpy(y_va).long().to(DEVICE)
    ece_before = compute_ece(y_va, torch.softmax(logits_va, dim=-1).cpu().numpy())

    log_t = nn.Parameter(torch.zeros(1, device=DEVICE))
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=40)

    def closure():
        opt.zero_grad()
        temp = torch.clamp(torch.exp(log_t), 0.35, 4.0)
        loss = F.cross_entropy(logits_va / temp, y_t)
        loss.backward()
        return loss

    opt.step(closure)
    best_t = float(torch.clamp(torch.exp(log_t.detach()), 0.35, 4.0).item())
    model.temperature.fill_(best_t)
    ece_after = compute_ece(y_va, torch.softmax(logits_va / best_t, dim=-1).cpu().numpy())
    return best_t, ece_before, ece_after


def train_baseline_torch(
    model_fn,
    X_sig_tr: np.ndarray,
    X_feat_tr: np.ndarray,
    y_tr: np.ndarray,
    X_sig_va: np.ndarray,
    X_feat_va: np.ndarray,
    y_va: np.ndarray,
    n_classes: int,
    dual_input: bool = False,
    feat_only: bool = False,
    epochs: int = 26,
    batch_size: int = 128,
    lr: float = 1.2e-3,
    weight_decay: float = 5e-3,
    seed: int = SEED,
) -> nn.Module:
    set_seed(seed)
    model = model_fn().to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=make_class_weights(y_tr, n_classes), label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    y_tr_t = torch.from_numpy(y_tr).long().to(DEVICE)
    xf_tr_t = torch.from_numpy(X_feat_tr).to(DEVICE)
    xs_tr_t = None if feat_only else torch.from_numpy(X_sig_tr[:, None]).to(DEVICE)
    n_tr = len(y_tr)

    best_score = -1.0
    best_state = None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=DEVICE)
        for st in range(0, n_tr, batch_size):
            idx = perm[st : st + batch_size]
            opt.zero_grad(set_to_none=True)
            if feat_only:
                xf = xf_tr_t[idx] + 0.04 * torch.randn_like(xf_tr_t[idx])
                logits = model(xf)
            elif dual_input:
                xs = xs_tr_t[idx]
                mask = (torch.rand(xs.size(0), 1, xs.size(2), 1, device=DEVICE) > 0.08).float()
                logits = model(xs * mask, xf_tr_t[idx])
            else:
                xs = xs_tr_t[idx]
                mask = (torch.rand(xs.size(0), 1, xs.size(2), 1, device=DEVICE) > 0.08).float()
                logits = model(xs * mask)
            loss = criterion(logits, y_tr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep >= epochs // 3 and (ep == epochs - 1 or (ep + 1) % 3 == 0):
            m = compute_metrics(y_va, predict_torch_probs(model, X_sig_va, X_feat_va, dual_input=dual_input, feat_only=feat_only))
            score = 0.5 * m["accuracy"] + 0.5 * m["macro_f1"]
            if score >= best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    model.eval()
    return model


def train_neuromind_v2(
    X_sig_tr: np.ndarray,
    X_feat_tr: np.ndarray,
    y_tr: np.ndarray,
    subs_tr: np.ndarray,
    X_sig_va: np.ndarray,
    X_feat_va: np.ndarray,
    y_va: np.ndarray,
    n_classes: int,
    use_spd: bool = True,
    ssl_state: dict[str, torch.Tensor] | None = None,
    use_grl: bool = True,
    use_mixup: bool = True,
    epochs: int = 34,
    batch_size: int = 128,
    lr: float = 1.0e-3,
    weight_decay: float = 1.0e-2,
    seed: int = SEED,
    calibrate: bool = True,
) -> NeuroMindNetV2:
    set_seed(seed)
    uniq_subs, sub_idx_np = np.unique(subs_tr, return_inverse=True)
    n_subs = len(uniq_subs) if (use_grl and len(uniq_subs) > 2) else 0

    model = NeuroMindNetV2(
        n_ch=N_CH, n_feat=N_FEAT, n_classes=n_classes, embed_dim=64,
        use_spd=use_spd, n_subjects=n_subs, branch_drop_p=0.15 if use_grl else 0.0,
    ).to(DEVICE)

    if ssl_state is not None:
        model.temp_enc.load_state_dict({k: v.to(DEVICE) for k, v in ssl_state.items()}, strict=True)

    cls_weights = make_class_weights(y_tr, n_classes)
    criterion = nn.CrossEntropyLoss(weight=cls_weights, label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    xs_tr_t = torch.from_numpy(X_sig_tr[:, None]).to(DEVICE)
    xf_tr_t = torch.from_numpy(X_feat_tr).to(DEVICE)
    y_tr_t = torch.from_numpy(y_tr).long().to(DEVICE)
    s_tr_t = torch.from_numpy(sub_idx_np).long().to(DEVICE)
    n_tr = len(y_tr)

    best_score = -1.0
    best_state = None

    for ep in range(epochs):
        model.train()
        p = float(ep) / max(1.0, float(epochs - 1))
        grl_lam = float(0.20 * (2.0 / (1.0 + math.exp(-8.0 * p)) - 1.0)) if (use_grl and n_subs > 1) else 0.0
        perm = torch.randperm(n_tr, device=DEVICE)

        for st in range(0, n_tr, batch_size):
            idx = perm[st : st + batch_size]
            xs = xs_tr_t[idx]
            xf = xf_tr_t[idx]
            yb = y_tr_t[idx]
            sb = s_tr_t[idx]

            # Channel + time-patch augmentation
            ch_mask = (torch.rand(xs.size(0), 1, N_CH, 1, device=DEVICE) > 0.08).float()
            xs_aug = xs * ch_mask + 0.03 * torch.randn_like(xs)

            # Subject-aware Mixup (within batch, 35% of steps)
            do_mix = use_mixup and (torch.rand(1).item() < 0.35) and (xs.size(0) >= 8)
            if do_mix:
                lam = float(np.random.beta(0.4, 0.4))
                ridx = torch.randperm(xs.size(0), device=DEVICE)
                xs_in = lam * xs_aug + (1.0 - lam) * xs_aug[ridx]
                xf_in = lam * xf + (1.0 - lam) * xf[ridx]
                det = model.forward_with_details(xs_in, xf_in, grl_lambda=0.0)
                loss_main = lam * criterion(det["logits"], yb) + (1.0 - lam) * criterion(det["logits"], yb[ridx])
                loss_aux = (
                    0.18 * (lam * criterion(det["aux_temp_logits"], yb) + (1.0 - lam) * criterion(det["aux_temp_logits"], yb[ridx]))
                    + 0.18 * (lam * criterion(det["aux_spec_logits"], yb) + (1.0 - lam) * criterion(det["aux_spec_logits"], yb[ridx]))
                )
                if det["aux_conn_logits"] is not None:
                    loss_aux = loss_aux + 0.18 * (lam * criterion(det["aux_conn_logits"], yb) + (1.0 - lam) * criterion(det["aux_conn_logits"], yb[ridx]))
                loss = loss_main + loss_aux
            else:
                det = model.forward_with_details(xs_aug, xf, grl_lambda=grl_lam)
                loss_main = criterion(det["logits"], yb)
                loss_aux = 0.18 * criterion(det["aux_temp_logits"], yb) + 0.18 * criterion(det["aux_spec_logits"], yb)
                if det["aux_conn_logits"] is not None:
                    loss_aux = loss_aux + 0.18 * criterion(det["aux_conn_logits"], yb)
                loss = loss_main + loss_aux
                if det["subj_logits"] is not None:
                    loss = loss + 0.15 * F.cross_entropy(det["subj_logits"], sb)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

        sched.step()

        if ep >= epochs // 3 and (ep == epochs - 1 or (ep + 1) % 3 == 0):
            probs_va = predict_torch_probs(model, X_sig_va, X_feat_va, dual_input=True)
            m = compute_metrics(y_va, probs_va)
            score = 0.5 * m["accuracy"] + 0.5 * m["macro_f1"]
            if score >= best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    if calibrate:
        calibrate_temperature(model, X_sig_va, X_feat_va, y_va)
    model.eval()
    return model


def train_unified_multitask_v2(
    X_sig_tr: np.ndarray,
    X_feat_tr: np.ndarray,
    y4_tr: np.ndarray,
    ys_tr: np.ndarray,
    yt_tr: np.ndarray,
    subs_tr: np.ndarray,
    X_sig_va: np.ndarray,
    X_feat_va: np.ndarray,
    y4_va: np.ndarray,
    ys_va: np.ndarray,
    yt_va: np.ndarray,
    ssl_state: dict[str, torch.Tensor] | None = None,
    epochs: int = 34,
    batch_size: int = 128,
    lr: float = 1.0e-3,
    seed: int = SEED,
) -> UnifiedMultiTaskNeuroMindV2:
    set_seed(seed)
    uniq_subs, sub_idx_np = np.unique(subs_tr, return_inverse=True)
    model = UnifiedMultiTaskNeuroMindV2(n_ch=N_CH, n_feat=N_FEAT, embed_dim=64, n_subjects=len(uniq_subs)).to(DEVICE)
    if ssl_state is not None:
        model.backbone.temp_enc.load_state_dict({k: v.to(DEVICE) for k, v in ssl_state.items()}, strict=True)

    c4 = nn.CrossEntropyLoss(weight=make_class_weights(y4_tr, 4), label_smoothing=0.05)
    cs = nn.CrossEntropyLoss(weight=make_class_weights(ys_tr, 2), label_smoothing=0.05)
    ct = nn.CrossEntropyLoss(weight=make_class_weights(yt_tr, 2), label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    xs_t = torch.from_numpy(X_sig_tr[:, None]).to(DEVICE)
    xf_t = torch.from_numpy(X_feat_tr).to(DEVICE)
    y4_t = torch.from_numpy(y4_tr).long().to(DEVICE)
    ys_t = torch.from_numpy(ys_tr).long().to(DEVICE)
    yt_t = torch.from_numpy(yt_tr).long().to(DEVICE)
    s_t = torch.from_numpy(sub_idx_np).long().to(DEVICE)
    n_tr = len(y4_tr)

    best_score = -1.0
    best_state = None
    for ep in range(epochs):
        model.train()
        p = float(ep) / max(1.0, float(epochs - 1))
        grl_lam = float(0.20 * (2.0 / (1.0 + math.exp(-8.0 * p)) - 1.0))
        perm = torch.randperm(n_tr, device=DEVICE)
        for st in range(0, n_tr, batch_size):
            idx = perm[st : st + batch_size]
            xs = xs_t[idx]
            ch_mask = (torch.rand(xs.size(0), 1, N_CH, 1, device=DEVICE) > 0.08).float()
            det = model.forward_all(xs * ch_mask + 0.03 * torch.randn_like(xs), xf_t[idx], grl_lambda=grl_lam)
            loss = (
                c4(det["logits_4class"], y4_t[idx])
                + 0.7 * cs(det["logits_state"], ys_t[idx])
                + 0.7 * ct(det["logits_trait"], yt_t[idx])
                + 0.15 * c4(det["aux_temp_logits"], y4_t[idx])
                + 0.15 * c4(det["aux_conn_logits"], y4_t[idx])
                + 0.15 * c4(det["aux_spec_logits"], y4_t[idx])
            )
            if det["subj_logits"] is not None:
                loss = loss + 0.15 * F.cross_entropy(det["subj_logits"], s_t[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep >= epochs // 3 and (ep == epochs - 1 or (ep + 1) % 3 == 0):
            model.eval()
            with torch.no_grad():
                p4, ps, pt = [], [], []
                for i in range(0, len(X_feat_va), 256):
                    det = model.forward_all(torch.from_numpy(X_sig_va[i : i + 256, None]).to(DEVICE), torch.from_numpy(X_feat_va[i : i + 256]).to(DEVICE))
                    p4.append(torch.softmax(det["logits_4class"], -1).cpu().numpy())
                    ps.append(torch.softmax(det["logits_state"], -1).cpu().numpy())
                    pt.append(torch.softmax(det["logits_trait"], -1).cpu().numpy())
                a4 = accuracy_score(y4_va, np.argmax(np.concatenate(p4), 1))
                as_ = accuracy_score(ys_va, np.argmax(np.concatenate(ps), 1))
                at = accuracy_score(yt_va, np.argmax(np.concatenate(pt), 1))
                score = (a4 + as_ + at) / 3.0
                if score >= best_score:
                    best_score = score
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    model.eval()
    return model


@torch.no_grad()
def extract_penultimate_features(model: nn.Module, X_sig: np.ndarray, X_feat: np.ndarray, dual_input: bool = False, batch_size: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X_feat), batch_size):
        if dual_input:
            out.append(model.forward_features(torch.from_numpy(X_sig[i : i + batch_size, None]).to(DEVICE), torch.from_numpy(X_feat[i : i + batch_size]).to(DEVICE)).cpu().numpy())
        else:
            out.append(model.forward_features(torch.from_numpy(X_sig[i : i + batch_size, None]).to(DEVICE)).cpu().numpy())
    return np.concatenate(out, axis=0)


def export_model_onnx(
    model: nn.Module,
    name: str,
    dummy_inputs: tuple[torch.Tensor, ...],
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]],
) -> dict[str, Any]:
    model_cpu = copy.deepcopy(model).eval().cpu()
    pt_path = WORK_DIR / f"{name}.pt"
    torch.save(model_cpu.state_dict(), str(pt_path))
    info: dict[str, Any] = {"pt_kb": round(pt_path.stat().st_size / 1024.0, 1), "onnx_exported": False}
    if not HAS_ONNX:
        return info
    try:
        out_path = WORK_DIR / f"{name}.onnx"
        try:
            torch.onnx.export(
                model_cpu, dummy_inputs, str(out_path), export_params=True, opset_version=17,
                do_constant_folding=True, input_names=input_names, output_names=output_names,
                dynamic_axes=dynamic_axes, dynamo=False,
            )
        except TypeError:
            torch.onnx.export(
                model_cpu, dummy_inputs, str(out_path), export_params=True, opset_version=17,
                do_constant_folding=True, input_names=input_names, output_names=output_names,
                dynamic_axes=dynamic_axes,
            )
        proto = onnx.load(str(out_path))
        onnx.checker.check_model(proto)
        onnx.save_model(proto, str(out_path), save_as_external_data=False)
        info["onnx_exported"] = True
        info["onnx_kb"] = round(out_path.stat().st_size / 1024.0, 1)
        print(f"  [ONNX] {name}.onnx exported & checked | {info['onnx_kb']:.1f} KB")
    except Exception as exc:
        print(f"  [WARN] ONNX export failed for {name}: {exc}")
        info["error"] = str(exc)
    return info


TASKS = [
    ("state_novice", "State (Rest vs Med | Novice)", lambda d: np.isin(d["y_4class"], [0, 1]), lambda d, m: d["y_state"][m], 2),
    ("state_expert", "State (Rest vs Med | Expert)", lambda d: np.isin(d["y_4class"], [2, 3]), lambda d, m: d["y_state"][m], 2),
    ("state_combined", "State Combined (Rest vs Med)", lambda d: np.ones(len(d["y_state"]), dtype=bool), lambda d, m: d["y_state"][m], 2),
    ("trait_meditation", "Trait (Novice vs Expert | Med)", lambda d: np.isin(d["y_4class"], [1, 3]), lambda d, m: d["y_trait"][m], 2),
    ("trait_resting", "Trait (Novice vs Expert | Rest)", lambda d: np.isin(d["y_4class"], [0, 2]), lambda d, m: d["y_trait"][m], 2),
    ("four_class", "4-Class (State x Trait)", lambda d: np.ones(len(d["y_4class"]), dtype=bool), lambda d, m: d["y_4class"][m], 4),
]

SHANG_PAPER_REF = {
    "state_novice": {"inter_fbcsp": 68.49, "inter_scnn": 48.95, "inter_dcnn": 52.65, "mix_scnn": 98.33, "mix_dcnn": 99.59},
    "state_expert": {"inter_fbcsp": 70.17, "inter_scnn": 52.24, "inter_dcnn": 44.02, "mix_scnn": 92.53, "mix_dcnn": 99.70},
    "state_combined": {"inter_fbcsp": 63.17, "inter_scnn": 50.42, "inter_dcnn": 49.96, "mix_scnn": 87.79, "mix_dcnn": 81.83},
    "trait_meditation": {"inter_fbcsp": 85.00, "inter_scnn": 45.14, "inter_dcnn": 35.90, "mix_scnn": 99.81, "mix_dcnn": 99.95},
    "trait_resting": {"inter_fbcsp": 78.96, "inter_scnn": 60.66, "inter_dcnn": 56.46, "mix_scnn": 99.88, "mix_dcnn": 99.78},
    "four_class": {"inter_fbcsp": 26.09, "inter_scnn": 30.12, "inter_dcnn": 23.92, "mix_scnn": 96.72, "mix_dcnn": 97.53},
}


def main() -> None:
    t0 = time.time()
    ds_dir = find_dataset_dir()
    print(f"Loading dataset from: {ds_dir}")
    tr_raw = load_npz(ds_dir / "train_val_epochs.npz")
    te_raw = load_npz(ds_dir / "held_out_test_epochs.npz")
    ex_raw = load_npz(ds_dir / "external_ds001787_epochs.npz")
    manifest = json.loads((ds_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    vault = json.loads((ds_dir / "client_test_vault.json").read_text(encoding="utf-8"))

    X_sig_tr = normalize_epoch_signals(tr_raw["X"])
    X_sig_te = normalize_epoch_signals(te_raw["X"])
    X_sig_ex = normalize_epoch_signals(ex_raw["X"])

    X_ea_tr = euclidean_align_by_subject(tr_raw["X"], tr_raw["subject_id"])
    X_ea_te = euclidean_align_by_subject(te_raw["X"], te_raw["subject_id"])
    X_ea_ex = euclidean_align_by_subject(ex_raw["X"], ex_raw["subject_id"])

    X_feat_tr = tr_raw["X_feat"].astype(np.float32)
    X_feat_te = te_raw["X_feat"].astype(np.float32)
    X_feat_ex = ex_raw["X_feat"].astype(np.float32)

    print(f"Loaded in {time.time()-t0:.1f}s | train={X_sig_tr.shape} test={X_sig_te.shape} ext={X_sig_ex.shape}")

    # Precompute CSP / FBCSP covariance matrices once
    t_cov = time.time()
    cov_tr_all = compute_cov_matrices(X_sig_tr)
    cov_te_all = compute_cov_matrices(X_sig_te)
    cov_ex_all = compute_cov_matrices(X_sig_ex)
    fb_tr_all = compute_filterbank_covs(X_sig_tr)
    fb_te_all = compute_filterbank_covs(X_sig_te)
    fb_ex_all = compute_filterbank_covs(X_sig_ex)
    print(f"Covariance & 9-band FBCSP ready in {time.time()-t_cov:.1f}s")

    # ==========================================================================
    # STEP 1: MASKED-EEG SELF-SUPERVISED PRETRAINING (STRICTLY UNLABELED TRAIN_VAL)
    # ==========================================================================
    ssl_state_raw = pretrain_eeg_mae(X_sig_tr, epochs=30, batch_size=128, lr=2e-3)
    ssl_state_ea = pretrain_eeg_mae(X_ea_tr, epochs=30, batch_size=128, lr=2e-3)

    # ==========================================================================
    # STEP 2: FULL 5-FOLD INTER-SUBJECT CV & 5-FOLD MIX-SUBJECT CV (10 MODELS x 6 TASKS)
    # ==========================================================================
    model_names = [
        "CSP+SVM", "FBCSP+SVM", "LightGBM", "XGBoost",
        "ShallowConvNet", "DeepConvNet", "EEGNet", "SpectralMindMLP",
        "NeuroMindNet-v1", "NeuroMindNet",
    ]
    mix_models = ["FBCSP+SVM", "LightGBM", "ShallowConvNet", "DeepConvNet", "EEGNet", "NeuroMindNet"]

    inter_cv_results: dict[str, dict[str, Any]] = {}
    mix_cv_results: dict[str, dict[str, Any]] = {}

    for task_id, task_label, mask_fn, y_fn, n_cls in TASKS:
        t_task = time.time()
        print(f"\n=== 5-Fold CV Task: {task_label} ({task_id}) ===")
        mask = mask_fn(tr_raw)
        Xt_sig, Xt_cov, Xt_feat = X_sig_tr[mask], cov_tr_all[mask], X_feat_tr[mask]
        yt, subs_t = y_fn(tr_raw, mask), tr_raw["subject_id"][mask]
        fb_t = [b[mask] for b in fb_tr_all]

        inter_cv_results[task_id] = {m: {"fold_acc": [], "fold_f1": [], "fold_auc": [], "fold_ece": []} for m in model_names}
        mix_cv_results[task_id] = {m: {"fold_acc": [], "fold_f1": []} for m in mix_models}

        # 2A. Inter-Subject 5-Fold StratifiedGroupKFold (zero subject leakage)
        sgkf = StratifiedGroupKFold(n_splits=5)
        for fold, (tr_i, va_i) in enumerate(sgkf.split(Xt_feat, yt, subs_t)):
            scaler = StandardScaler().fit(Xt_feat[tr_i])
            F_tr = scaler.transform(Xt_feat[tr_i]).astype(np.float32)
            F_va = scaler.transform(Xt_feat[va_i]).astype(np.float32)

            m_csp, _ = eval_csp_svm(Xt_cov[tr_i], yt[tr_i], Xt_cov[va_i], yt[va_i], use_fb=False)
            m_fb, _ = eval_csp_svm(Xt_cov[tr_i], yt[tr_i], Xt_cov[va_i], yt[va_i], use_fb=True, fb_tr=[b[tr_i] for b in fb_t], fb_te=[b[va_i] for b in fb_t])
            m_lgb, _ = run_lgb(F_tr, yt[tr_i], F_va, yt[va_i])
            m_xgb, _ = run_xgb(F_tr, yt[tr_i], F_va, yt[va_i], n_cls)

            smlp = train_baseline_torch(lambda: SpectralMindMLP(N_FEAT, 128, n_cls), Xt_sig[tr_i], F_tr, yt[tr_i], Xt_sig[va_i], F_va, yt[va_i], n_cls, feat_only=True, epochs=28, lr=1.2e-3, seed=SEED + fold)
            m_smlp = compute_metrics(yt[va_i], predict_torch_probs(smlp, Xt_sig[va_i], F_va, feat_only=True))

            scnn = train_baseline_torch(lambda: ShallowConvNet(N_CH, n_cls), Xt_sig[tr_i], F_tr, yt[tr_i], Xt_sig[va_i], F_va, yt[va_i], n_cls, epochs=24, lr=1.5e-3, seed=SEED + fold)
            m_scnn = compute_metrics(yt[va_i], predict_torch_probs(scnn, Xt_sig[va_i], F_va))

            dcnn = train_baseline_torch(lambda: DeepConvNet(N_CH, n_cls), Xt_sig[tr_i], F_tr, yt[tr_i], Xt_sig[va_i], F_va, yt[va_i], n_cls, epochs=24, lr=1.5e-3, seed=SEED + fold)
            m_dcnn = compute_metrics(yt[va_i], predict_torch_probs(dcnn, Xt_sig[va_i], F_va))

            enet = train_baseline_torch(lambda: EEGNet(N_CH, n_cls), Xt_sig[tr_i], F_tr, yt[tr_i], Xt_sig[va_i], F_va, yt[va_i], n_cls, epochs=24, lr=1.5e-3, seed=SEED + fold)
            m_enet = compute_metrics(yt[va_i], predict_torch_probs(enet, Xt_sig[va_i], F_va))

            nmv1 = train_baseline_torch(lambda: NeuroMindNetV1(N_CH, N_FEAT, n_cls), Xt_sig[tr_i], F_tr, yt[tr_i], Xt_sig[va_i], F_va, yt[va_i], n_cls, dual_input=True, epochs=24, lr=1.2e-3, seed=SEED + fold)
            m_nmv1 = compute_metrics(yt[va_i], predict_torch_probs(nmv1, Xt_sig[va_i], F_va, dual_input=True))

            nmv2 = train_neuromind_v2(
                Xt_sig[tr_i], F_tr, yt[tr_i], subs_t[tr_i], Xt_sig[va_i], F_va, yt[va_i],
                n_classes=n_cls, use_spd=True, ssl_state=ssl_state_raw, use_grl=True, use_mixup=True,
                epochs=30, lr=1.0e-3, seed=SEED + fold, calibrate=False,
            )
            m_nmv2 = compute_metrics(yt[va_i], predict_torch_probs(nmv2, Xt_sig[va_i], F_va, dual_input=True))

            for mn, mv in [
                ("CSP+SVM", m_csp), ("FBCSP+SVM", m_fb), ("LightGBM", m_lgb), ("XGBoost", m_xgb),
                ("ShallowConvNet", m_scnn), ("DeepConvNet", m_dcnn), ("EEGNet", m_enet),
                ("SpectralMindMLP", m_smlp), ("NeuroMindNet-v1", m_nmv1), ("NeuroMindNet", m_nmv2),
            ]:
                inter_cv_results[task_id][mn]["fold_acc"].append(mv["accuracy"])
                inter_cv_results[task_id][mn]["fold_f1"].append(mv["macro_f1"])
                inter_cv_results[task_id][mn]["fold_auc"].append(mv["roc_auc"])
                inter_cv_results[task_id][mn]["fold_ece"].append(mv["ece"])

        for mn in model_names:
            d = inter_cv_results[task_id][mn]
            d["mean_acc"] = float(np.mean(d["fold_acc"]))
            d["std_acc"] = float(np.std(d["fold_acc"]))
            d["mean_f1"] = float(np.mean(d["fold_f1"]))
            d["mean_auc"] = float(np.nanmean(d["fold_auc"]))
            d["mean_ece"] = float(np.mean(d["fold_ece"]))
        print(
            f"  Inter-5Fold ({time.time()-t_task:.1f}s):",
            {mn: round(inter_cv_results[task_id][mn]["mean_acc"] * 100, 1) for mn in ["FBCSP+SVM", "ShallowConvNet", "SpectralMindMLP", "NeuroMindNet-v1", "NeuroMindNet"]},
        )

        # 2B. Mix-Subject 5-Fold Stratified CV (Shang et al. Table 2 comparison)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        for fold, (tr_i, va_i) in enumerate(skf.split(Xt_feat, yt)):
            scaler = StandardScaler().fit(Xt_feat[tr_i])
            F_tr = scaler.transform(Xt_feat[tr_i]).astype(np.float32)
            F_va = scaler.transform(Xt_feat[va_i]).astype(np.float32)

            m_fb, _ = eval_csp_svm(Xt_cov[tr_i], yt[tr_i], Xt_cov[va_i], yt[va_i], use_fb=True, fb_tr=[b[tr_i] for b in fb_t], fb_te=[b[va_i] for b in fb_t])
            m_lgb, _ = run_lgb(F_tr, yt[tr_i], F_va, yt[va_i])
            scnn = train_baseline_torch(lambda: ShallowConvNet(N_CH, n_cls), Xt_sig[tr_i], F_tr, yt[tr_i], Xt_sig[va_i], F_va, yt[va_i], n_cls, epochs=22, lr=1.5e-3, seed=SEED + fold)
            m_scnn = compute_metrics(yt[va_i], predict_torch_probs(scnn, Xt_sig[va_i], F_va))
            dcnn = train_baseline_torch(lambda: DeepConvNet(N_CH, n_cls), Xt_sig[tr_i], F_tr, yt[tr_i], Xt_sig[va_i], F_va, yt[va_i], n_cls, epochs=22, lr=1.5e-3, seed=SEED + fold)
            m_dcnn = compute_metrics(yt[va_i], predict_torch_probs(dcnn, Xt_sig[va_i], F_va))
            enet = train_baseline_torch(lambda: EEGNet(N_CH, n_cls), Xt_sig[tr_i], F_tr, yt[tr_i], Xt_sig[va_i], F_va, yt[va_i], n_cls, epochs=22, lr=1.5e-3, seed=SEED + fold)
            m_enet = compute_metrics(yt[va_i], predict_torch_probs(enet, Xt_sig[va_i], F_va))
            nmv2 = train_neuromind_v2(
                Xt_sig[tr_i], F_tr, yt[tr_i], subs_t[tr_i], Xt_sig[va_i], F_va, yt[va_i],
                n_classes=n_cls, use_spd=True, ssl_state=ssl_state_raw, use_grl=False, use_mixup=True,
                epochs=26, lr=1.0e-3, seed=SEED + fold, calibrate=False,
            )
            m_nmv2 = compute_metrics(yt[va_i], predict_torch_probs(nmv2, Xt_sig[va_i], F_va, dual_input=True))
            for mn, mv in [("FBCSP+SVM", m_fb), ("LightGBM", m_lgb), ("ShallowConvNet", m_scnn), ("DeepConvNet", m_dcnn), ("EEGNet", m_enet), ("NeuroMindNet", m_nmv2)]:
                mix_cv_results[task_id][mn]["fold_acc"].append(mv["accuracy"])
                mix_cv_results[task_id][mn]["fold_f1"].append(mv["macro_f1"])

        for mn in mix_models:
            d = mix_cv_results[task_id][mn]
            d["mean_acc"] = float(np.mean(d["fold_acc"]))
            d["std_acc"] = float(np.std(d["fold_acc"]))
            d["mean_f1"] = float(np.mean(d["fold_f1"]))
        print(
            f"  Mix-5Fold   ({time.time()-t_task:.1f}s):",
            {mn: round(mix_cv_results[task_id][mn]["mean_acc"] * 100, 1) for mn in ["FBCSP+SVM", "LightGBM", "ShallowConvNet", "NeuroMindNet"]},
        )

    # ==========================================================================
    # STEP 3: PROGRESSIVE 5-STAGE ABLATION STUDY (INTER-5FOLD, HELD-OUT, EXTERNAL)
    # ==========================================================================
    print("\n=== Step 3: Progressive 5-Stage Ablation Study ===")
    global_scaler = StandardScaler().fit(X_feat_tr)
    F_tr_all = global_scaler.transform(X_feat_tr).astype(np.float32)
    F_te_all = global_scaler.transform(X_feat_te).astype(np.float32)
    F_ex_all = global_scaler.transform(X_feat_ex).astype(np.float32)

    ablation_configs = [
        ("A0_base_250hz", "Base 250 Hz Dual-Branch (No SPD/SSL/GRL/EA)", False, False, False, False, False),
        ("A1_plus_spd", "+ Differentiable Multi-Band SPD Connectivity", True, False, False, False, False),
        ("A2_plus_ssl", "+ Masked-EEG SSL Pretraining (EEG-MAE)", True, True, False, False, False),
        ("A3_plus_grl_mixup", "+ Subject-Adversarial GRL & Mixup (NeuroMind-v2)", True, True, True, True, False),
        ("A4_plus_ea", "+ Unsupervised Test-Time Euclidean Alignment (EA)", True, True, True, True, True),
    ]
    ablation_tasks = ["state_combined", "trait_meditation", "trait_resting", "four_class"]
    ablation_study: dict[str, dict[str, Any]] = {}

    task_map = {t[0]: t for t in TASKS}
    for tid in ablation_tasks:
        _, tlbl, mask_fn, y_fn, n_cls = task_map[tid]
        m_tr, m_te, m_ex = mask_fn(tr_raw), mask_fn(te_raw), mask_fn(ex_raw)
        y_tr, subs_tr = y_fn(tr_raw, m_tr), tr_raw["subject_id"][m_tr]
        y_te, y_ex = y_fn(te_raw, m_te), y_fn(ex_raw, m_ex)
        ablation_study[tid] = {"label": tlbl, "stages": {}}

        sgkf_ab = StratifiedGroupKFold(n_splits=5)
        splits_ab = list(sgkf_ab.split(X_feat_tr[m_tr], y_tr, subs_tr))
        es_tr, es_va = splits_ab[0]

        for cid, clbl, use_spd, use_ssl, use_grl, use_mixup, use_ea in ablation_configs:
            sig_tr_use = X_ea_tr[m_tr] if use_ea else X_sig_tr[m_tr]
            sig_te_use = X_ea_te[m_te] if use_ea else X_sig_te[m_te]
            sig_ex_use = X_ea_ex[m_ex] if use_ea else X_sig_ex[m_ex]
            ssl_use = (ssl_state_ea if use_ea else ssl_state_raw) if use_ssl else None

            fold_accs, fold_f1s = [], []
            for fold, (tr_i, va_i) in enumerate(splits_ab):
                sc = StandardScaler().fit(X_feat_tr[m_tr][tr_i])
                Ft_tr = sc.transform(X_feat_tr[m_tr][tr_i]).astype(np.float32)
                Ft_va = sc.transform(X_feat_tr[m_tr][va_i]).astype(np.float32)
                mdl = train_neuromind_v2(
                    sig_tr_use[tr_i], Ft_tr, y_tr[tr_i], subs_tr[tr_i],
                    sig_tr_use[va_i], Ft_va, y_tr[va_i],
                    n_classes=n_cls, use_spd=use_spd, ssl_state=ssl_use,
                    use_grl=use_grl, use_mixup=use_mixup, epochs=30, lr=1.0e-3,
                    seed=SEED + fold, calibrate=False,
                )
                mv = compute_metrics(y_tr[va_i], predict_torch_probs(mdl, sig_tr_use[va_i], Ft_va, dual_input=True))
                fold_accs.append(mv["accuracy"])
                fold_f1s.append(mv["macro_f1"])

            # Held-out & External across 3 seeds for stability
            ho_accs, ex_accs = [], []
            for sd in SEEDS:
                mdl_f = train_neuromind_v2(
                    sig_tr_use[es_tr], F_tr_all[m_tr][es_tr], y_tr[es_tr], subs_tr[es_tr],
                    sig_tr_use[es_va], F_tr_all[m_tr][es_va], y_tr[es_va],
                    n_classes=n_cls, use_spd=use_spd, ssl_state=ssl_use,
                    use_grl=use_grl, use_mixup=use_mixup, epochs=34, lr=1.0e-3,
                    seed=sd, calibrate=True,
                )
                ho_accs.append(compute_metrics(y_te, predict_torch_probs(mdl_f, sig_te_use, F_te_all[m_te], dual_input=True))["accuracy"])
                ex_accs.append(compute_metrics(y_ex, predict_torch_probs(mdl_f, sig_ex_use, F_ex_all[m_ex], dual_input=True))["accuracy"])

            ablation_study[tid]["stages"][cid] = {
                "name": clbl,
                "inter_cv_acc": float(np.mean(fold_accs)),
                "inter_cv_std": float(np.std(fold_accs)),
                "inter_cv_f1": float(np.mean(fold_f1s)),
                "held_out_acc_mean": float(np.mean(ho_accs)),
                "held_out_acc_std": float(np.std(ho_accs)),
                "external_acc_mean": float(np.mean(ex_accs)),
                "external_acc_std": float(np.std(ex_accs)),
            }
            print(
                f"  [{tid}] {cid}: Inter5F={np.mean(fold_accs)*100:.1f}% | "
                f"HeldOut={np.mean(ho_accs)*100:.1f}+-{np.std(ho_accs)*100:.1f}% | "
                f"External={np.mean(ex_accs)*100:.1f}+-{np.std(ex_accs)*100:.1f}%"
            )

    ea_ablation_compat = {
        tid: {
            "no_ea_mean": ablation_study[tid]["stages"]["A3_plus_grl_mixup"]["inter_cv_acc"],
            "with_ea_mean": ablation_study[tid]["stages"]["A4_plus_ea"]["inter_cv_acc"],
            "held_out_no_ea": ablation_study[tid]["stages"]["A3_plus_grl_mixup"]["held_out_acc_mean"],
            "held_out_with_ea": ablation_study[tid]["stages"]["A4_plus_ea"]["held_out_acc_mean"],
            "external_no_ea": ablation_study[tid]["stages"]["A3_plus_grl_mixup"]["external_acc_mean"],
            "external_with_ea": ablation_study[tid]["stages"]["A4_plus_ea"]["external_acc_mean"],
        }
        for tid in ablation_tasks
    }

    # ==========================================================================
    # STEP 4: MULTI-SEED (3 SEEDS) FINAL PRODUCTION MODELS -> HELD-OUT & EXTERNAL
    # ==========================================================================
    print("\n=== Step 4: Multi-Seed Production Benchmarks on Sealed Held-Out & External ds001787 ===")
    held_out_results: dict[str, dict[str, Any]] = {}
    external_results: dict[str, dict[str, Any]] = {}
    multi_seed_summary: dict[str, dict[str, Any]] = {}
    mcnemar_results: dict[str, Any] = {}
    calibration_report: dict[str, Any] = {}
    final_models: dict[str, nn.Module] = {}

    for task_id, task_label, mask_fn, y_fn, n_cls in TASKS:
        m_tr, m_te, m_ex = mask_fn(tr_raw), mask_fn(te_raw), mask_fn(ex_raw)
        sgkf_es = StratifiedGroupKFold(n_splits=5)
        es_tr, es_va = next(sgkf_es.split(F_tr_all[m_tr], y_fn(tr_raw, m_tr), tr_raw["subject_id"][m_tr]))

        Xs_tr, Xc_tr, Xf_tr, y_tr, subs_tr = X_sig_tr[m_tr], cov_tr_all[m_tr], F_tr_all[m_tr], y_fn(tr_raw, m_tr), tr_raw["subject_id"][m_tr]
        Xs_te, Xc_te, Xf_te, y_te = X_sig_te[m_te], cov_te_all[m_te], F_te_all[m_te], y_fn(te_raw, m_te)
        Xs_ex, Xc_ex, Xf_ex, y_ex = X_sig_ex[m_ex], cov_ex_all[m_ex], F_ex_all[m_ex], y_fn(ex_raw, m_ex)

        ho_csp, _ = eval_csp_svm(Xc_tr, y_tr, Xc_te, y_te, use_fb=False)
        ho_fb, ho_fb_p = eval_csp_svm(Xc_tr, y_tr, Xc_te, y_te, use_fb=True, fb_tr=[b[m_tr] for b in fb_tr_all], fb_te=[b[m_te] for b in fb_te_all])
        ho_lgb, _ = run_lgb(Xf_tr, y_tr, Xf_te, y_te)
        ho_xgb, _ = run_xgb(Xf_tr, y_tr, Xf_te, y_te, n_cls)

        ex_csp, _ = eval_csp_svm(Xc_tr, y_tr, Xc_ex, y_ex, use_fb=False)
        ex_fb, ex_fb_p = eval_csp_svm(Xc_tr, y_tr, Xc_ex, y_ex, use_fb=True, fb_tr=[b[m_tr] for b in fb_tr_all], fb_te=[b[m_ex] for b in fb_ex_all])
        ex_lgb, _ = run_lgb(Xf_tr, y_tr, Xf_ex, y_ex)
        ex_xgb, _ = run_xgb(Xf_tr, y_tr, Xf_ex, y_ex, n_cls)

        # Multi-seed ensemble & per-seed stats for neural models
        def eval_multiseed(name: str, train_fn, dual_input: bool = False, feat_only: bool = False):
            ho_probs_seeds, ex_probs_seeds = [], []
            ho_accs, ex_accs = [], []
            best_va_score = -1.0
            best_model = None
            for sd in SEEDS:
                mdl = train_fn(sd)
                p_va = predict_torch_probs(mdl, Xs_tr[es_va], Xf_tr[es_va], dual_input=dual_input, feat_only=feat_only)
                m_va = compute_metrics(y_tr[es_va], p_va)
                sc_va = 0.5 * m_va["accuracy"] + 0.5 * m_va["macro_f1"]
                p_ho = predict_torch_probs(mdl, Xs_te, Xf_te, dual_input=dual_input, feat_only=feat_only)
                p_ex = predict_torch_probs(mdl, Xs_ex, Xf_ex, dual_input=dual_input, feat_only=feat_only)
                ho_probs_seeds.append(p_ho)
                ex_probs_seeds.append(p_ex)
                ho_accs.append(float(accuracy_score(y_te, np.argmax(p_ho, 1))))
                ex_accs.append(float(accuracy_score(y_ex, np.argmax(p_ex, 1))))
                if sc_va >= best_va_score:
                    best_va_score = sc_va
                    best_model = mdl
            # Report metrics of the best-validated single checkpoint (matches deployed ONNX 1-to-1!)
            # plus 3-seed mean +- std in multi_seed_summary
            assert best_model is not None
            p_ho_best = predict_torch_probs(best_model, Xs_te, Xf_te, dual_input=dual_input, feat_only=feat_only)
            p_ex_best = predict_torch_probs(best_model, Xs_ex, Xf_ex, dual_input=dual_input, feat_only=feat_only)
            p_ho_ens = np.mean(ho_probs_seeds, axis=0)
            p_ex_ens = np.mean(ex_probs_seeds, axis=0)
            ms = {
                "held_out_mean": float(np.mean(ho_accs)),
                "held_out_std": float(np.std(ho_accs)),
                "held_out_ens": float(accuracy_score(y_te, np.argmax(p_ho_ens, 1))),
                "external_mean": float(np.mean(ex_accs)),
                "external_std": float(np.std(ex_accs)),
                "external_ens": float(accuracy_score(y_ex, np.argmax(p_ex_ens, 1))),
            }
            return best_model, compute_metrics(y_te, p_ho_best), compute_metrics(y_ex, p_ex_best), p_ho_best, p_ex_best, ms

        scnn, ho_sc, ex_sc, ho_sc_p, ex_sc_p, ms_sc = eval_multiseed(
            "ShallowConvNet", lambda sd: train_baseline_torch(lambda: ShallowConvNet(N_CH, n_cls), Xs_tr[es_tr], Xf_tr[es_tr], y_tr[es_tr], Xs_tr[es_va], Xf_tr[es_va], y_tr[es_va], n_cls, epochs=28, lr=1.5e-3, seed=sd)
        )
        dcnn, ho_dc, ex_dc, _, _, ms_dc = eval_multiseed(
            "DeepConvNet", lambda sd: train_baseline_torch(lambda: DeepConvNet(N_CH, n_cls), Xs_tr[es_tr], Xf_tr[es_tr], y_tr[es_tr], Xs_tr[es_va], Xf_tr[es_va], y_tr[es_va], n_cls, epochs=28, lr=1.5e-3, seed=sd)
        )
        enet, ho_eg, ex_eg, _, _, ms_eg = eval_multiseed(
            "EEGNet", lambda sd: train_baseline_torch(lambda: EEGNet(N_CH, n_cls), Xs_tr[es_tr], Xf_tr[es_tr], y_tr[es_tr], Xs_tr[es_va], Xf_tr[es_va], y_tr[es_va], n_cls, epochs=28, lr=1.5e-3, seed=sd)
        )
        smlp, ho_sp, ex_sp, _, _, ms_sp = eval_multiseed(
            "SpectralMindMLP", lambda sd: train_baseline_torch(lambda: SpectralMindMLP(N_FEAT, 128, n_cls), Xs_tr[es_tr], Xf_tr[es_tr], y_tr[es_tr], Xs_tr[es_va], Xf_tr[es_va], y_tr[es_va], n_cls, feat_only=True, epochs=36, lr=1.2e-3, seed=sd), feat_only=True
        )
        nmv1, ho_v1, ex_v1, _, _, ms_v1 = eval_multiseed(
            "NeuroMindNet-v1", lambda sd: train_baseline_torch(lambda: NeuroMindNetV1(N_CH, N_FEAT, n_cls), Xs_tr[es_tr], Xf_tr[es_tr], y_tr[es_tr], Xs_tr[es_va], Xf_tr[es_va], y_tr[es_va], n_cls, dual_input=True, epochs=28, lr=1.2e-3, seed=sd), dual_input=True
        )
        nmv2, ho_v2, ex_v2, ho_v2_p, ex_v2_p, ms_v2 = eval_multiseed(
            "NeuroMindNet",
            lambda sd: train_neuromind_v2(
                Xs_tr[es_tr], Xf_tr[es_tr], y_tr[es_tr], subs_tr[es_tr],
                Xs_tr[es_va], Xf_tr[es_va], y_tr[es_va],
                n_classes=n_cls, use_spd=True, ssl_state=ssl_state_raw,
                use_grl=True, use_mixup=True, epochs=36, lr=1.0e-3, seed=sd, calibrate=True,
            ),
            dual_input=True,
        )

        # Record temperature & ECE calibration for NeuroMindNet-v2
        temp_val = float(nmv2.temperature.item())
        calibration_report[task_id] = {
            "temperature": round(temp_val, 4),
            "held_out_ece_calibrated": round(ho_v2["ece"], 4),
            "external_ece_calibrated": round(ex_v2["ece"], 4),
        }

        held_out_results[task_id] = {
            "CSP+SVM": ho_csp, "FBCSP+SVM": ho_fb, "LightGBM": ho_lgb, "XGBoost": ho_xgb,
            "ShallowConvNet": ho_sc, "DeepConvNet": ho_dc, "EEGNet": ho_eg,
            "SpectralMindMLP": ho_sp, "NeuroMindNet-v1": ho_v1, "NeuroMindNet": ho_v2,
        }
        external_results[task_id] = {
            "CSP+SVM": ex_csp, "FBCSP+SVM": ex_fb, "LightGBM": ex_lgb, "XGBoost": ex_xgb,
            "ShallowConvNet": ex_sc, "DeepConvNet": ex_dc, "EEGNet": ex_eg,
            "SpectralMindMLP": ex_sp, "NeuroMindNet-v1": ex_v1, "NeuroMindNet": ex_v2,
        }
        multi_seed_summary[task_id] = {
            "ShallowConvNet": ms_sc, "DeepConvNet": ms_dc, "EEGNet": ms_eg,
            "SpectralMindMLP": ms_sp, "NeuroMindNet-v1": ms_v1, "NeuroMindNet": ms_v2,
        }
        mcnemar_results[task_id] = {
            "held_out_vs_shallow": mcnemar_test(y_te, np.argmax(ho_v2_p, 1), np.argmax(ho_sc_p, 1)),
            "held_out_vs_fbcsp": mcnemar_test(y_te, np.argmax(ho_v2_p, 1), np.argmax(ho_fb_p, 1)),
            "external_vs_shallow": mcnemar_test(y_ex, np.argmax(ex_v2_p, 1), np.argmax(ex_sc_p, 1)),
            "external_vs_fbcsp": mcnemar_test(y_ex, np.argmax(ex_v2_p, 1), np.argmax(ex_fb_p, 1)),
        }
        print(f"  [{task_id}] Held-Out:", {k: round(v["accuracy"] * 100, 1) for k, v in held_out_results[task_id].items()})
        print(f"  [{task_id}] External:", {k: round(v["accuracy"] * 100, 1) for k, v in external_results[task_id].items()})
        print(f"  [{task_id}] 3-Seed v2: HO={ms_v2['held_out_mean']*100:.1f}+-{ms_v2['held_out_std']*100:.1f}% (Ens {ms_v2['held_out_ens']*100:.1f}%) | Ext={ms_v2['external_mean']*100:.1f}+-{ms_v2['external_std']*100:.1f}% (Ens {ms_v2['external_ens']*100:.1f}%)")

        if task_id == "four_class":
            final_models["neuromind_4class"] = nmv2
            final_models["spectral_4class"] = smlp
            final_models["eegnet_4class"] = enet
            final_models["shallow_4class"] = scnn
        elif task_id == "state_combined":
            final_models["neuromind_state"] = nmv2

    # All-State Trait Classifier (Novice vs Trained across Rest + Meditation)
    sgkf_tr = StratifiedGroupKFold(n_splits=5)
    es_tr, es_va = next(sgkf_tr.split(F_tr_all, tr_raw["y_trait"], tr_raw["subject_id"]))
    best_tr_sc, nm_trait_all = -1.0, None
    for sd in SEEDS:
        cand = train_neuromind_v2(
            X_sig_tr[es_tr], F_tr_all[es_tr], tr_raw["y_trait"][es_tr], tr_raw["subject_id"][es_tr],
            X_sig_tr[es_va], F_tr_all[es_va], tr_raw["y_trait"][es_va],
            n_classes=2, use_spd=True, ssl_state=ssl_state_raw, use_grl=True, use_mixup=True,
            epochs=36, lr=1.0e-3, seed=sd, calibrate=True,
        )
        mv = compute_metrics(tr_raw["y_trait"][es_va], predict_torch_probs(cand, X_sig_tr[es_va], F_tr_all[es_va], dual_input=True))
        if 0.5 * mv["accuracy"] + 0.5 * mv["macro_f1"] >= best_tr_sc:
            best_tr_sc = 0.5 * mv["accuracy"] + 0.5 * mv["macro_f1"]
            nm_trait_all = cand
    assert nm_trait_all is not None
    ho_trait_all = compute_metrics(te_raw["y_trait"], predict_torch_probs(nm_trait_all, X_sig_te, F_te_all, dual_input=True))
    ex_trait_all = compute_metrics(ex_raw["y_trait"], predict_torch_probs(nm_trait_all, X_sig_ex, F_ex_all, dual_input=True))
    print(f"  All-State Trait NeuroMindNet-v2: Held-Out={ho_trait_all['accuracy']*100:.2f}% | External={ex_trait_all['accuracy']*100:.2f}%")
    final_models["neuromind_trait"] = nm_trait_all

    # Unified Multi-Task NeuroMindNet-v2 Comparison
    sgkf_mt = StratifiedGroupKFold(n_splits=5)
    mt_tr, mt_va = next(sgkf_mt.split(F_tr_all, tr_raw["y_4class"], tr_raw["subject_id"]))
    mt_model = train_unified_multitask_v2(
        X_sig_tr[mt_tr], F_tr_all[mt_tr], tr_raw["y_4class"][mt_tr], tr_raw["y_state"][mt_tr], tr_raw["y_trait"][mt_tr], tr_raw["subject_id"][mt_tr],
        X_sig_tr[mt_va], F_tr_all[mt_va], tr_raw["y_4class"][mt_va], tr_raw["y_state"][mt_va], tr_raw["y_trait"][mt_va],
        ssl_state=ssl_state_raw, epochs=36, lr=1.0e-3, seed=SEED,
    )

    def eval_multitask(Xs: np.ndarray, Xf: np.ndarray, raw_d: dict[str, np.ndarray]) -> dict[str, Any]:
        mt_model.eval()
        p4, ps, pt = [], [], []
        with torch.no_grad():
            for i in range(0, len(Xf), 256):
                det = mt_model.forward_all(torch.from_numpy(Xs[i : i + 256, None]).to(DEVICE), torch.from_numpy(Xf[i : i + 256]).to(DEVICE))
                p4.append(torch.softmax(det["logits_4class"], -1).cpu().numpy())
                ps.append(torch.softmax(det["logits_state"], -1).cpu().numpy())
                pt.append(torch.softmax(det["logits_trait"], -1).cpu().numpy())
        return {
            "four_class": compute_metrics(raw_d["y_4class"], np.concatenate(p4)),
            "state_combined": compute_metrics(raw_d["y_state"], np.concatenate(ps)),
            "trait_all": compute_metrics(raw_d["y_trait"], np.concatenate(pt)),
        }

    multitask_comparison = {
        "held_out": eval_multitask(X_sig_te, F_te_all, te_raw),
        "external": eval_multitask(X_sig_ex, F_ex_all, ex_raw),
    }
    print(
        f"  Unified Multi-Task v2: HO(4c={multitask_comparison['held_out']['four_class']['accuracy']*100:.1f}%, "
        f"st={multitask_comparison['held_out']['state_combined']['accuracy']*100:.1f}%, "
        f"tr={multitask_comparison['held_out']['trait_all']['accuracy']*100:.1f}%) | "
        f"Ext(4c={multitask_comparison['external']['four_class']['accuracy']*100:.1f}%, "
        f"st={multitask_comparison['external']['state_combined']['accuracy']*100:.1f}%, "
        f"tr={multitask_comparison['external']['trait_all']['accuracy']*100:.1f}%)"
    )

    # ==========================================================================
    # STEP 5: SUBJECT-TRANSFER FINE-TUNING (ALL ELIGIBLE HELD-OUT SUBJECTS)
    # ==========================================================================
    transfer_rows = []
    ho_subs = sorted(set(str(s) for s in te_raw["subject_id"]))
    base_state_sd = {k: v.detach().cpu().clone() for k, v in final_models["neuromind_state"].state_dict().items()}
    for sub in ho_subs:
        idx = np.where(te_raw["subject_id"] == sub)[0]
        ys = te_raw["y_state"][idx]
        if len(np.unique(ys)) < 2 or len(idx) < 12:
            continue
        skf_s = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        eval_i, cal_i = next(skf_s.split(idx, ys))
        cal_idx, eval_idx = idx[cal_i], idx[eval_i]
        m_pre = compute_metrics(te_raw["y_state"][eval_idx], predict_torch_probs(final_models["neuromind_state"], X_sig_te[eval_idx], F_te_all[eval_idx], dual_input=True))
        ft = NeuroMindNetV2(N_CH, N_FEAT, 2, embed_dim=64, use_spd=True, n_subjects=0, branch_drop_p=0.0).to(DEVICE)
        ft.load_state_dict({k: v.to(DEVICE) for k, v in base_state_sd.items() if not k.startswith("subj_disc.")}, strict=False)
        opt = torch.optim.AdamW(ft.parameters(), lr=3e-4, weight_decay=1e-3)
        xs_c = torch.from_numpy(X_sig_te[cal_idx, None]).to(DEVICE)
        xf_c = torch.from_numpy(F_te_all[cal_idx]).to(DEVICE)
        y_c = torch.from_numpy(te_raw["y_state"][cal_idx]).long().to(DEVICE)
        ft.train()
        for _ in range(12):
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(ft(xs_c, xf_c), y_c).backward()
            opt.step()
        m_ft = compute_metrics(te_raw["y_state"][eval_idx], predict_torch_probs(ft, X_sig_te[eval_idx], F_te_all[eval_idx], dual_input=True))
        transfer_rows.append({"subject_id": sub, "pre_acc": m_pre["accuracy"], "transfer_acc": m_ft["accuracy"]})

    transfer_summary = {
        "n_subjects": len(transfer_rows),
        "mean_pre_acc": float(np.mean([r["pre_acc"] for r in transfer_rows])) if transfer_rows else 0.0,
        "mean_transfer_acc": float(np.mean([r["transfer_acc"] for r in transfer_rows])) if transfer_rows else 0.0,
        "per_subject": transfer_rows,
    }
    print(f"  Subject-Transfer (N={transfer_summary['n_subjects']}): Cold={transfer_summary['mean_pre_acc']*100:.1f}% -> Transfer={transfer_summary['mean_transfer_acc']*100:.1f}%")

    # ==========================================================================
    # STEP 6: BRANCH ATTRIBUTION, CCA (TABLE 7), & STATISTICAL SIGNIFICANCE TESTS
    # ==========================================================================
    feat_names = manifest["feature_names"]
    da_idx = [feat_names.index(f"ratio_{r}_delta_over_alpha") for r in ["frontal", "centro_parietal", "occipital", "global"]]
    db_idx = [feat_names.index(f"ratio_{r}_delta_over_beta") for r in ["frontal", "centro_parietal", "occipital", "global"]]

    nm_emb = extract_penultimate_features(final_models["neuromind_4class"], X_sig_te, F_te_all, dual_input=True)
    sc_emb = extract_penultimate_features(final_models["shallow_4class"], X_sig_te, F_te_all, dual_input=False)
    _, ho_gates_4c = predict_v2_with_gates(final_models["neuromind_4class"], X_sig_te, F_te_all)
    _, ex_gates_4c = predict_v2_with_gates(final_models["neuromind_4class"], X_sig_ex, F_ex_all)

    rng = np.random.default_rng(SEED)
    noise_ref = rng.standard_normal((len(X_sig_te), 4))

    def cca_r(A: np.ndarray, B: np.ndarray) -> float:
        u, v = CCA(n_components=1, max_iter=1000).fit_transform(A, B)
        return float(np.corrcoef(u[:, 0], v[:, 0])[0, 1])

    def top_proj(Z: np.ndarray) -> np.ndarray:
        Zc = Z - np.mean(Z, axis=0, keepdims=True)
        U, S, _ = np.linalg.svd(Zc, full_matrices=False)
        k = min(10, max(2, Z.shape[0] // 6), Z.shape[1])
        return U[:, :k] * S[:k]

    cca_table = []
    branch_attribution_by_state = {}
    class_4_names = ["REST_NOVICE", "MED_NOVICE", "REST_EXPERT", "MED_EXPERT"]
    for c_idx, cname in enumerate(class_4_names):
        sel = np.where(te_raw["y_4class"] == c_idx)[0]
        if len(sel) < 12:
            continue
        nm_z, sc_z = top_proj(nm_emb[sel]), top_proj(sc_emb[sel])
        cca_table.append({
            "state": cname,
            "n_epochs": int(len(sel)),
            "neuromind_delta_alpha_r": round(cca_r(nm_z, X_feat_te[sel][:, da_idx]), 4),
            "neuromind_delta_beta_r": round(cca_r(nm_z, X_feat_te[sel][:, db_idx]), 4),
            "shallow_delta_alpha_r": round(cca_r(sc_z, X_feat_te[sel][:, da_idx]), 4),
            "shallow_delta_beta_r": round(cca_r(sc_z, X_feat_te[sel][:, db_idx]), 4),
            "chance_noise_r": round(cca_r(nm_z, noise_ref[sel]), 4),
        })
        mg = np.mean(ho_gates_4c[sel], axis=0)
        branch_attribution_by_state[cname] = {
            "temporal": round(float(mg[0]), 4),
            "connectivity": round(float(mg[1]), 4),
            "spectral": round(float(mg[2]), 4),
        }

    branch_attribution_summary = {
        "held_out_mean": {
            "temporal": round(float(np.mean(ho_gates_4c[:, 0])), 4),
            "connectivity": round(float(np.mean(ho_gates_4c[:, 1])), 4),
            "spectral": round(float(np.mean(ho_gates_4c[:, 2])), 4),
        },
        "external_mean": {
            "temporal": round(float(np.mean(ex_gates_4c[:, 0])), 4),
            "connectivity": round(float(np.mean(ex_gates_4c[:, 1])), 4),
            "spectral": round(float(np.mean(ex_gates_4c[:, 2])), 4),
        },
        "by_state_held_out": branch_attribution_by_state,
    }

    # Paired Wilcoxon Signed-Rank + Mann-Whitney U across all 30 paired inter-subject folds (5 folds x 6 tasks)
    nm2_all = np.concatenate([inter_cv_results[t]["NeuroMindNet"]["fold_acc"] for t, *_ in TASKS])
    nm1_all = np.concatenate([inter_cv_results[t]["NeuroMindNet-v1"]["fold_acc"] for t, *_ in TASKS])
    sc_all = np.concatenate([inter_cv_results[t]["ShallowConvNet"]["fold_acc"] for t, *_ in TASKS])
    dc_all = np.concatenate([inter_cv_results[t]["DeepConvNet"]["fold_acc"] for t, *_ in TASKS])
    eg_all = np.concatenate([inter_cv_results[t]["EEGNet"]["fold_acc"] for t, *_ in TASKS])
    fb_all = np.concatenate([inter_cv_results[t]["FBCSP+SVM"]["fold_acc"] for t, *_ in TASKS])
    sp_all = np.concatenate([inter_cv_results[t]["SpectralMindMLP"]["fold_acc"] for t, *_ in TASKS])

    def paired_wilcoxon(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
        diff = a - b
        if np.allclose(diff, 0.0):
            return {"W": 0.0, "p_value": 1.0, "mean_diff_pp": 0.0}
        w, p = stats.wilcoxon(a, b, alternative="greater")
        return {"W": float(w), "p_value": float(p), "mean_diff_pp": round(float(np.mean(diff) * 100.0), 2)}

    u_ns, p_ns = stats.mannwhitneyu(nm2_all, sc_all, alternative="greater")
    u_nd, p_nd = stats.mannwhitneyu(nm2_all, dc_all, alternative="greater")
    u_nf, p_nf = stats.mannwhitneyu(nm2_all, fb_all, alternative="greater")
    kw_h, kw_p = stats.kruskal(*[inter_cv_results[t]["NeuroMindNet"]["fold_acc"] for t, *_ in TASKS])

    stat_tests = {
        "mann_whitney_neuromind_vs_shallow": {"U": float(u_ns), "p_value": float(p_ns)},
        "mann_whitney_neuromind_vs_deep": {"U": float(u_nd), "p_value": float(p_nd)},
        "mann_whitney_neuromind_vs_fbcsp": {"U": float(u_nf), "p_value": float(p_nf)},
        "wilcoxon_v2_vs_v1": paired_wilcoxon(nm2_all, nm1_all),
        "wilcoxon_v2_vs_shallow": paired_wilcoxon(nm2_all, sc_all),
        "wilcoxon_v2_vs_deep": paired_wilcoxon(nm2_all, dc_all),
        "wilcoxon_v2_vs_eegnet": paired_wilcoxon(nm2_all, eg_all),
        "wilcoxon_v2_vs_fbcsp": paired_wilcoxon(nm2_all, fb_all),
        "wilcoxon_v2_vs_spectral": paired_wilcoxon(nm2_all, sp_all),
        "kruskal_wallis_across_6_tasks": {"H": float(kw_h), "p_value": float(kw_p)},
        "mcnemar_tests": mcnemar_results,
    }

    group_topos = {
        cname: np.round(np.mean(te_raw["X_topo"][np.where(te_raw["y_4class"] == c_idx)[0]], axis=0), 5).tolist()
        for c_idx, cname in enumerate(class_4_names)
        if np.any(te_raw["y_4class"] == c_idx)
    }

    # ==========================================================================
    # STEP 7: EXPORT SELF-CONTAINED OPSET-17 ONNX MODELS + VAULT REFERENCE PREDS
    # ==========================================================================
    print("\n=== Step 7: Exporting Self-Contained Opset-17 ONNX Models ===")
    d_sig = torch.randn(1, 1, N_CH, N_T, dtype=torch.float32)
    d_feat = torch.randn(1, N_FEAT, dtype=torch.float32)
    dyn_v2 = {"eeg_signal": {0: "batch"}, "spectral_features": {0: "batch"}, "logits": {0: "batch"}, "branch_weights": {0: "batch"}}

    w4 = NeuroMindV2OnnxWrapper(final_models["neuromind_4class"])
    wst = NeuroMindV2OnnxWrapper(final_models["neuromind_state"])
    wtr = NeuroMindV2OnnxWrapper(final_models["neuromind_trait"])

    onnx_exports = {
        "neuromind_4class": export_model_onnx(w4, "neuromind_4class", (d_sig, d_feat), ["eeg_signal", "spectral_features"], ["logits", "branch_weights"], dyn_v2),
        "neuromind_state": export_model_onnx(wst, "neuromind_state", (d_sig, d_feat), ["eeg_signal", "spectral_features"], ["logits", "branch_weights"], dyn_v2),
        "neuromind_trait": export_model_onnx(wtr, "neuromind_trait", (d_sig, d_feat), ["eeg_signal", "spectral_features"], ["logits", "branch_weights"], dyn_v2),
        "spectral_4class": export_model_onnx(final_models["spectral_4class"], "spectral_4class", (d_feat,), ["spectral_features"], ["logits"], {"spectral_features": {0: "batch"}, "logits": {0: "batch"}}),
        "eegnet_4class": export_model_onnx(final_models["eegnet_4class"], "eegnet_4class", (d_sig,), ["eeg_signal"], ["logits"], {"eeg_signal": {0: "batch"}, "logits": {0: "batch"}}),
    }

    w4_cpu, wst_cpu, wtr_cpu = copy.deepcopy(w4).eval().cpu(), copy.deepcopy(wst).eval().cpu(), copy.deepcopy(wtr).eval().cpu()
    vault_preds = []
    with torch.no_grad():
        for item in vault:
            sig_t = torch.from_numpy(normalize_epoch_signals(np.array(item["signal_250hz_uV"], dtype=np.float32)[None, :, :])[:, None, :, :])
            feat_t = torch.from_numpy(global_scaler.transform(np.array(item["features_88"], dtype=np.float32)[None, :]).astype(np.float32))
            l4, bw4 = w4_cpu(sig_t, feat_t)
            ls, bws = wst_cpu(sig_t, feat_t)
            lt, bwt = wtr_cpu(sig_t, feat_t)
            p4 = torch.softmax(l4, dim=-1).numpy()[0]
            ps = torch.softmax(ls, dim=-1).numpy()[0]
            pt = torch.softmax(lt, dim=-1).numpy()[0]
            vault_preds.append({
                "id": item["id"],
                "true_4class": item["true_4class"],
                "pred_4class": int(np.argmax(p4)),
                "probs_4class": np.round(p4, 5).tolist(),
                "branch_weights_4class": np.round(bw4.numpy()[0], 5).tolist(),
                "true_state": item["true_state"],
                "pred_state": int(np.argmax(ps)),
                "probs_state": np.round(ps, 5).tolist(),
                "branch_weights_state": np.round(bws.numpy()[0], 5).tolist(),
                "true_trait": item["true_trait"],
                "pred_trait": int(np.argmax(pt)),
                "probs_trait": np.round(pt, 5).tolist(),
                "branch_weights_trait": np.round(bwt.numpy()[0], 5).tolist(),
            })

    feature_presets = {
        cname: np.round(np.mean(X_feat_tr[np.where(tr_raw["y_4class"] == c_idx)[0]], axis=0), 5).tolist()
        for c_idx, cname in enumerate(class_4_names)
    }

    model_config = {
        "architecture_version": "NeuroMindNet-v2 (Tri-Branch RGA + EEG-MAE SSL + Subject-Adversarial GRL)",
        "fs": FS,
        "epoch_samples": N_T,
        "channels": manifest["channels"],
        "feature_names": feat_names,
        "feature_scaler_mean": np.round(global_scaler.mean_, 6).tolist(),
        "feature_scaler_std": np.round(global_scaler.scale_, 6).tolist(),
        "class_4_names": class_4_names,
        "state_names": ["REST / Mind-Wandering", "MEDITATION"],
        "trait_names": ["NOVICE / Control", "TRAINED / Expert"],
        "branch_names": ["Temporal (250 Hz Transformer)", "Connectivity (5-Band SPD)", "Spectral (88-D Biomarkers)"],
        "feature_presets_raw_88": feature_presets,
        "calibration": calibration_report,
        "onnx_exports": onnx_exports,
    }
    benchmark_results = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "architecture_version": "NeuroMindNet-v2 (NeuroMind-RGA)",
        "elapsed_sec": round(time.time() - t0, 2),
        "compute_backend": f"Kaggle ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else DEVICE}, {os.cpu_count()} CPU cores)",
        "cv_protocol": {"inter_subject_folds": 5, "mix_subject_folds": 5, "production_seeds": SEEDS},
        "dataset_splits": manifest["splits"],
        "tasks": [{"id": tid, "label": tlbl, "n_classes": nc} for tid, tlbl, _, _, nc in TASKS],
        "models": model_names,
        "shang_2023_reference": SHANG_PAPER_REF,
        "inter_subject_5fold_cv": inter_cv_results,
        "mix_subject_5fold_cv": mix_cv_results,
        "sealed_held_out_test": held_out_results,
        "external_ds001787_test": external_results,
        "multi_seed_summary": multi_seed_summary,
        "ablation_study": ablation_study,
        "all_state_trait_neuromind": {"held_out": ho_trait_all, "external": ex_trait_all},
        "unified_multitask_v2": multitask_comparison,
        "ea_ablation": ea_ablation_compat,
        "calibration": calibration_report,
        "branch_attribution": branch_attribution_summary,
        "subject_transfer": transfer_summary,
        "cca_feature_analysis": cca_table,
        "statistical_tests": stat_tests,
        "group_topographies_32x5": group_topos,
        "vault_reference_predictions": vault_preds,
    }

    (WORK_DIR / "model_config.json").write_text(json.dumps(model_config, indent=2), encoding="utf-8")
    (WORK_DIR / "benchmark_results.json").write_text(json.dumps(benchmark_results, indent=2), encoding="utf-8")
    (WORK_DIR / "client_test_vault.json").write_text(json.dumps(vault), encoding="utf-8")
    (WORK_DIR / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n=== ALL NEUROMINDNET-V2 TRAINING, ABLATIONS & ONNX EXPORT COMPLETE in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
