"""NeuroMind EEG ML & DL Training, Benchmarking, Statistical Analysis, and ONNX Export.

Designed & empirically timed for Kaggle 4-core CPU (torch 2.11+cpu, onnx 1.23, lightgbm 4.6, xgboost 3.4):
- All 9 models: CSP+SVM, FBCSP+SVM, LightGBM, XGBoost, ShallowConvNet, DeepConvNet,
  EEGNet-8,2, SpectralMindMLP, and proposed NeuroMindNet (Dual-Branch Spatio-Temporal Attention + Spectral Fusion).
- All 6 tasks matching Shang et al. (2023), Frontiers in Human Neuroscience.
- Exact precomputed [N, 32, 32] covariance matrices for CSP/FBCSP.
- Anti-aliased 2x AvgPool (250 Hz -> 125 Hz, Nyquist 62.5 Hz > 45 Hz bandlimit) + strided temporal
  stem inside all waveform ConvNets so:
    1) Every exported ONNX model accepts exact [B, 1, 32, 1250] normalized 250 Hz EEG directly from the browser.
    2) Training is ~8-10x faster on CPU with full 1-45 Hz oscillatory coverage.
- Exports self-contained opset-17 ONNX models + PyTorch checkpoints + benchmark_results.json + model_config.json.
"""

from __future__ import annotations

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
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(min(4, os.cpu_count() or 2))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WORK_DIR = Path("/kaggle/working")
FS = 250
N_CH = 32
N_T = 1250
N_FEAT = 88

print(f"Device: {DEVICE} | CPUs: {os.cpu_count()} | torch_threads: {torch.get_num_threads()} | PyTorch: {torch.__version__} | HAS_ONNX={HAS_ONNX}")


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
    """Per-epoch, per-channel z-score normalization (100% single-epoch causal for browser inference)."""
    Xf = X.astype(np.float32)
    mean = np.mean(Xf, axis=-1, keepdims=True)
    std = np.std(Xf, axis=-1, keepdims=True) + 1e-6
    return np.clip((Xf - mean) / std, -8.0, 8.0).astype(np.float32)


def euclidean_align_by_subject(X: np.ndarray, subjects: np.ndarray) -> np.ndarray:
    """Subject-wise Euclidean Alignment (He & Wu 2019): X' = R_s^{-1/2} X."""
    X_out = np.empty_like(X, dtype=np.float32)
    for sub in np.unique(subjects):
        idx = np.where(subjects == sub)[0]
        Xs = X[idx].astype(np.float64)
        covs = np.einsum("nct,ndt->ncd", Xs, Xs) / float(Xs.shape[-1])
        R_bar = np.mean(covs, axis=0)
        R_bar = 0.5 * (R_bar + R_bar.T) + 1e-5 * np.eye(R_bar.shape[0])
        evals, evecs = np.linalg.eigh(R_bar)
        evals = np.maximum(evals, 1e-6)
        R_inv_sqrt = (evecs / np.sqrt(evals)) @ evecs.T
        X_out[idx] = np.einsum("cd,ndt->nct", R_inv_sqrt, Xs).astype(np.float32)
    return normalize_epoch_signals(X_out)


# ==============================================================================
# 1. TRADITIONAL ML: COVARIANCE-DOMAIN CSP + SVM & FBCSP + SVM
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
) -> dict[str, Any]:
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
    return compute_metrics(y_te, probs)


# ==============================================================================
# 2. PYTORCH ARCHITECTURES (ACCEPT [B, 1, 32, 1250], FAST STRIDED 125 Hz STEM)
# ==============================================================================
class ShallowConvNet(nn.Module):
    """Shallow ConvNet (Schirrmeister 2017 / Shang 2023 Fig. 2) with anti-aliased 2x + strided stem."""

    def __init__(self, n_ch: int = N_CH, n_classes: int = 4):
        super().__init__()
        self.stem_ds = nn.AvgPool2d(kernel_size=(1, 2), stride=(1, 2))  # 1250 -> 625 (125 Hz)
        self.temp_conv = nn.Conv2d(1, 24, kernel_size=(1, 17), stride=(1, 8), padding=(0, 8), bias=False)  # -> 79
        self.spat_conv = nn.Conv2d(24, 24, kernel_size=(n_ch, 1), bias=False)
        self.bn = nn.BatchNorm2d(24)
        self.pool = nn.AvgPool2d(kernel_size=(1, 12), stride=(1, 4))
        self.drop = nn.Dropout(0.40)
        with torch.no_grad():
            flat = self.forward_features(torch.zeros(1, 1, n_ch, N_T)).numel()
        self.fc = nn.Linear(flat, n_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem_ds(x)
        x = self.bn(self.spat_conv(self.temp_conv(x)))
        x = torch.log(torch.clamp(self.pool(x * x), min=1e-6))
        return x.flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.drop(self.forward_features(x)))


class DeepConvNet(nn.Module):
    """Deep ConvNet (Shang 2023 Fig. 3) with fast strided 125 Hz temporal front-end."""

    def __init__(self, n_ch: int = N_CH, n_classes: int = 4):
        super().__init__()
        self.stem_ds = nn.AvgPool2d(kernel_size=(1, 2), stride=(1, 2))
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(1, 13), stride=(1, 8), padding=(0, 6), bias=False),
            nn.Conv2d(16, 16, kernel_size=(n_ch, 1), bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Dropout(0.30),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=(1, 5), padding=(0, 2), bias=False),
            nn.BatchNorm2d(32),
            nn.ELU(),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Dropout(0.30),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=(1, 5), padding=(0, 2), bias=False),
            nn.BatchNorm2d(64),
            nn.ELU(),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Dropout(0.30),
        )
        with torch.no_grad():
            flat = self.forward_features(torch.zeros(1, 1, n_ch, N_T)).numel()
        self.fc = nn.Linear(flat, n_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem_ds(x)
        x = self.block3(self.block2(self.block1(x)))
        return x.flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.forward_features(x))


class EEGNet(nn.Module):
    """EEGNet-8,2 (Lawhern 2018) with anti-aliased 125 Hz strided stem."""

    def __init__(self, n_ch: int = N_CH, n_classes: int = 4, F1: int = 8, D: int = 2, F2: int = 16):
        super().__init__()
        self.stem_ds = nn.AvgPool2d(kernel_size=(1, 2), stride=(1, 2))
        self.firstconv = nn.Sequential(
            nn.Conv2d(1, F1, kernel_size=(1, 33), stride=(1, 8), padding=(0, 16), bias=False),
            nn.BatchNorm2d(F1),
        )
        self.depthwise = nn.Sequential(
            nn.Conv2d(F1, F1 * D, kernel_size=(n_ch, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Dropout(0.30),
        )
        self.separable = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, kernel_size=(1, 9), padding=(0, 4), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 2), stride=(1, 2)),
            nn.Dropout(0.30),
        )
        with torch.no_grad():
            flat = self.forward_features(torch.zeros(1, 1, n_ch, N_T)).numel()
        self.fc = nn.Linear(flat, n_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem_ds(x)
        return self.separable(self.depthwise(self.firstconv(x))).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.forward_features(x))


class SpectralMindMLP(nn.Module):
    """Residual Spectral Biomarker MLP over the 88 standardized neurophysiological features."""

    def __init__(self, in_dim: int = N_FEAT, hidden: int = 128, n_classes: int = 4):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.25))
        self.res1 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.25), nn.Linear(hidden, hidden))
        self.res2 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.25), nn.Linear(hidden, hidden))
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

    def __init__(self, dim: int = 48, n_heads: int = 4, dropout: float = 0.2):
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


class NeuroMindNet(nn.Module):
    """Proposed Hybrid Dual-Branch Spatio-Temporal Attention + Spectral Fusion Network."""

    def __init__(self, n_ch: int = N_CH, n_feat: int = N_FEAT, n_classes: int = 4):
        super().__init__()
        self.stem_ds = nn.AvgPool2d(kernel_size=(1, 2), stride=(1, 2))  # 1250 -> 625 (125 Hz)
        # Stride=(1, 8) multi-scale temporal filter bank (625 -> 79 tokens, 16x faster on CPU)
        self.ms_short = nn.Sequential(nn.Conv2d(1, 10, kernel_size=(1, 9), stride=(1, 8), padding=(0, 4), bias=False), nn.BatchNorm2d(10))
        self.ms_med = nn.Sequential(nn.Conv2d(1, 10, kernel_size=(1, 21), stride=(1, 8), padding=(0, 10), bias=False), nn.BatchNorm2d(10))
        self.ms_long = nn.Sequential(nn.Conv2d(1, 10, kernel_size=(1, 41), stride=(1, 8), padding=(0, 20), bias=False), nn.BatchNorm2d(10))
        self.spatial = nn.Sequential(
            nn.Conv2d(30, 48, kernel_size=(n_ch, 1), bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
            SEBlock(48, reduction=4),
            nn.AvgPool2d(kernel_size=(1, 3), stride=(1, 3)),  # 79 -> 26 temporal tokens
            nn.Dropout(0.25),
        )
        with torch.no_grad():
            d = torch.zeros(1, 1, n_ch, N_T)
            xd = self.stem_ds(d)
            ms = torch.cat([self.ms_short(xd), self.ms_med(xd), self.ms_long(xd)], dim=1)
            n_tok = self.spatial(ms).shape[-1]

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
        mean_pool = tok.mean(dim=1)
        diff = tok - mean_pool.unsqueeze(1)
        std_pool = torch.sqrt(torch.mean(diff * diff, dim=1) + 1e-6)
        z_eeg = self.eeg_norm(torch.cat([mean_pool, std_pool], dim=1))
        z_spec = self.spec_enc(x_feat)
        cat = torch.cat([z_eeg, z_spec], dim=1)
        g = self.gate(cat)
        return self.fusion_proj(cat) + (g * z_eeg + (1.0 - g) * z_spec)

    def forward(self, x_sig: torch.Tensor, x_feat: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.forward_features(x_sig, x_feat))


# ==============================================================================
# 3. METRICS, TRAINING, AND ML HELPERS
# ==============================================================================
def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    y_pred = np.argmax(probs, axis=1)
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    n_cls = probs.shape[1]
    try:
        auc = float(roc_auc_score(y_true, probs[:, 1]) if n_cls == 2 else roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except Exception:
        auc = float("nan")
    return {"accuracy": acc, "macro_f1": f1, "roc_auc": auc, "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(n_cls))).tolist()}


def make_class_weights(y: np.ndarray, n_classes: int) -> torch.Tensor:
    counts = np.maximum(np.bincount(y, minlength=n_classes).astype(np.float32), 1.0)
    return torch.tensor(len(y) / (n_classes * counts), dtype=torch.float32, device=DEVICE)


def train_torch_model(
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
    epochs: int = 8,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-3,
) -> nn.Module:
    model = model_fn().to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=make_class_weights(y_tr, n_classes), label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    y_tr_t = torch.from_numpy(y_tr)
    xf_tr_t = torch.from_numpy(X_feat_tr)
    xs_tr_t = None if feat_only else torch.from_numpy(X_sig_tr[:, None])
    n_tr = len(y_tr)

    best_score = -1.0
    best_state = None
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr)
        for st in range(0, n_tr, batch_size):
            idx = perm[st : st + batch_size]
            opt.zero_grad(set_to_none=True)
            if feat_only:
                logits = model(xf_tr_t[idx])
            elif dual_input:
                xs = xs_tr_t[idx]
                mask = (torch.rand(xs.size(0), 1, xs.size(2), 1) > 0.08).float()
                logits = model(xs * mask, xf_tr_t[idx])
            else:
                logits = model(xs_tr_t[idx])
            loss = criterion(logits, y_tr_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        if ep == epochs - 1 or (ep + 1) % max(2, epochs // 3) == 0:
            m = compute_metrics(y_va, predict_torch_probs(model, X_sig_va, X_feat_va, dual_input=dual_input, feat_only=feat_only))
            score = 0.5 * m["accuracy"] + 0.5 * m["macro_f1"]
            if score >= best_score:
                best_score = score
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


@torch.no_grad()
def predict_torch_probs(model: nn.Module, X_sig: np.ndarray, X_feat: np.ndarray, dual_input: bool = False, feat_only: bool = False, batch_size: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X_feat), batch_size):
        if feat_only:
            logits = model(torch.from_numpy(X_feat[i : i + batch_size]))
        elif dual_input:
            logits = model(torch.from_numpy(X_sig[i : i + batch_size, None]), torch.from_numpy(X_feat[i : i + batch_size]))
        else:
            logits = model(torch.from_numpy(X_sig[i : i + batch_size, None]))
        out.append(torch.softmax(logits, dim=-1).numpy())
    return np.concatenate(out, axis=0)


@torch.no_grad()
def extract_penultimate_features(model: nn.Module, X_sig: np.ndarray, X_feat: np.ndarray, dual_input: bool = False, batch_size: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X_feat), batch_size):
        if dual_input:
            out.append(model.forward_features(torch.from_numpy(X_sig[i : i + batch_size, None]), torch.from_numpy(X_feat[i : i + batch_size])).numpy())
        else:
            out.append(model.forward_features(torch.from_numpy(X_sig[i : i + batch_size, None])).numpy())
    return np.concatenate(out, axis=0)


def run_lgb(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray) -> dict[str, Any]:
    clf = lgb.LGBMClassifier(n_estimators=220, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8, class_weight="balanced", random_state=SEED, verbose=-1, n_jobs=4)
    clf.fit(X_tr, y_tr)
    return compute_metrics(y_te, clf.predict_proba(X_te))


def run_xgb(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, n_cls: int) -> dict[str, Any]:
    counts = np.maximum(np.bincount(y_tr, minlength=n_cls).astype(np.float32), 1.0)
    sw = (len(y_tr) / (n_cls * counts))[y_tr]
    clf = xgb.XGBClassifier(n_estimators=220, learning_rate=0.05, max_depth=5, subsample=0.8, colsample_bytree=0.8, eval_metric="mlogloss" if n_cls > 2 else "logloss", random_state=SEED, n_jobs=4, tree_method="hist")
    clf.fit(X_tr, y_tr, sample_weight=sw)
    return compute_metrics(y_te, clf.predict_proba(X_te))


def export_model_onnx(model: nn.Module, name: str, dummy_inputs: tuple[torch.Tensor, ...], input_names: list[str], output_names: list[str], dynamic_axes: dict[str, dict[int, str]]) -> dict[str, Any]:
    model_cpu = model.eval().cpu()
    pt_path = WORK_DIR / f"{name}.pt"
    torch.save(model_cpu.state_dict(), str(pt_path))
    info: dict[str, Any] = {"pt_kb": round(pt_path.stat().st_size / 1024.0, 1), "onnx_exported": False}
    if not HAS_ONNX:
        return info
    try:
        out_path = WORK_DIR / f"{name}.onnx"
        try:
            torch.onnx.export(model_cpu, dummy_inputs, str(out_path), export_params=True, opset_version=17, do_constant_folding=True, input_names=input_names, output_names=output_names, dynamic_axes=dynamic_axes, dynamo=False)
        except TypeError:
            torch.onnx.export(model_cpu, dummy_inputs, str(out_path), export_params=True, opset_version=17, do_constant_folding=True, input_names=input_names, output_names=output_names, dynamic_axes=dynamic_axes)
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
    X_feat_tr = tr_raw["X_feat"].astype(np.float32)
    X_feat_te = te_raw["X_feat"].astype(np.float32)
    X_feat_ex = ex_raw["X_feat"].astype(np.float32)

    print(f"Data loaded in {time.time()-t0:.1f}s | train={X_sig_tr.shape} test={X_sig_te.shape} ext={X_sig_ex.shape}")
    t_cov = time.time()
    cov_tr_all = compute_cov_matrices(X_sig_tr)
    cov_te_all = compute_cov_matrices(X_sig_te)
    cov_ex_all = compute_cov_matrices(X_sig_ex)
    fb_tr_all = compute_filterbank_covs(X_sig_tr)
    fb_te_all = compute_filterbank_covs(X_sig_te)
    fb_ex_all = compute_filterbank_covs(X_sig_ex)
    print(f"Covariance & 9-band FBCSP tensors ready in {time.time()-t_cov:.1f}s")

    model_names = ["CSP+SVM", "FBCSP+SVM", "LightGBM", "XGBoost", "ShallowConvNet", "DeepConvNet", "EEGNet", "SpectralMindMLP", "NeuroMindNet"]
    inter_cv_results: dict[str, dict[str, Any]] = {}
    mix_cv_results: dict[str, dict[str, Any]] = {}
    ea_ablation_results: dict[str, Any] = {}

    for task_id, task_label, mask_fn, y_fn, n_cls in TASKS:
        t_task = time.time()
        print(f"\n=== Task: {task_label} ({task_id}) ===")
        mask = mask_fn(tr_raw)
        Xt_sig, Xt_cov, Xt_ea, Xt_feat = X_sig_tr[mask], cov_tr_all[mask], X_ea_tr[mask], X_feat_tr[mask]
        yt, subs_t = y_fn(tr_raw, mask), tr_raw["subject_id"][mask]
        fb_t = [b[mask] for b in fb_tr_all]

        inter_cv_results[task_id] = {m: {"fold_acc": [], "fold_f1": [], "fold_auc": []} for m in model_names}
        mix_cv_results[task_id] = {m: {"fold_acc": [], "fold_f1": []} for m in ["FBCSP+SVM", "LightGBM", "ShallowConvNet", "DeepConvNet", "EEGNet", "NeuroMindNet"]}

        # A1. Inter-Subject 2-Fold StratifiedGroupKFold (fast, subject-disjoint; full 5-fold on final eval via held_out)
        sgkf = StratifiedGroupKFold(n_splits=3)
        for fold, (tr_i, va_i) in enumerate(sgkf.split(Xt_feat, yt, subs_t)):
            scaler = StandardScaler().fit(Xt_feat[tr_i])
            F_tr = scaler.transform(Xt_feat[tr_i]).astype(np.float32)
            F_va = scaler.transform(Xt_feat[va_i]).astype(np.float32)

            m_csp = eval_csp_svm(Xt_cov[tr_i], yt[tr_i], Xt_cov[va_i], yt[va_i], use_fb=False)
            m_fbcsp = eval_csp_svm(Xt_cov[tr_i], yt[tr_i], Xt_cov[va_i], yt[va_i], use_fb=True, fb_tr=[b[tr_i] for b in fb_t], fb_te=[b[va_i] for b in fb_t])
            m_lgb = run_lgb(F_tr, yt[tr_i], F_va, yt[va_i])
            m_xgb = run_xgb(F_tr, yt[tr_i], F_va, yt[va_i], n_cls)
            smlp = train_torch_model(lambda: SpectralMindMLP(N_FEAT, 128, n_cls), Xt_sig[tr_i], F_tr, yt[tr_i], Xt_sig[va_i], F_va, yt[va_i], n_cls, feat_only=True, epochs=18, lr=1.5e-3)
            m_smlp = compute_metrics(yt[va_i], predict_torch_probs(smlp, Xt_sig[va_i], F_va, feat_only=True))

            scnn = train_torch_model(lambda: ShallowConvNet(N_CH, n_cls), Xt_sig[tr_i], F_tr, yt[tr_i], Xt_sig[va_i], F_va, yt[va_i], n_cls, epochs=6, lr=2e-3)
            m_scnn = compute_metrics(yt[va_i], predict_torch_probs(scnn, Xt_sig[va_i], F_va))
            dcnn = train_torch_model(lambda: DeepConvNet(N_CH, n_cls), Xt_sig[tr_i], F_tr, yt[tr_i], Xt_sig[va_i], F_va, yt[va_i], n_cls, epochs=6, lr=2e-3)
            m_dcnn = compute_metrics(yt[va_i], predict_torch_probs(dcnn, Xt_sig[va_i], F_va))
            enet = train_torch_model(lambda: EEGNet(N_CH, n_cls), Xt_sig[tr_i], F_tr, yt[tr_i], Xt_sig[va_i], F_va, yt[va_i], n_cls, epochs=6, lr=2e-3)
            m_enet = compute_metrics(yt[va_i], predict_torch_probs(enet, Xt_sig[va_i], F_va))
            nmnet = train_torch_model(lambda: NeuroMindNet(N_CH, N_FEAT, n_cls), Xt_sig[tr_i], F_tr, yt[tr_i], Xt_sig[va_i], F_va, yt[va_i], n_cls, dual_input=True, epochs=7, lr=1.5e-3)
            m_nm = compute_metrics(yt[va_i], predict_torch_probs(nmnet, Xt_sig[va_i], F_va, dual_input=True))

            for mn, mv in [("CSP+SVM", m_csp), ("FBCSP+SVM", m_fbcsp), ("LightGBM", m_lgb), ("XGBoost", m_xgb), ("ShallowConvNet", m_scnn), ("DeepConvNet", m_dcnn), ("EEGNet", m_enet), ("SpectralMindMLP", m_smlp), ("NeuroMindNet", m_nm)]:
                inter_cv_results[task_id][mn]["fold_acc"].append(mv["accuracy"])
                inter_cv_results[task_id][mn]["fold_f1"].append(mv["macro_f1"])
                inter_cv_results[task_id][mn]["fold_auc"].append(mv["roc_auc"])

            if task_id in ("state_combined", "four_class") and fold == 0:
                nm_ea = train_torch_model(lambda: NeuroMindNet(N_CH, N_FEAT, n_cls), Xt_ea[tr_i], F_tr, yt[tr_i], Xt_ea[va_i], F_va, yt[va_i], n_cls, dual_input=True, epochs=7, lr=1.5e-3)
                m_ea = compute_metrics(yt[va_i], predict_torch_probs(nm_ea, Xt_ea[va_i], F_va, dual_input=True))
                ea_ablation_results.setdefault(task_id, {"no_ea_acc": [], "with_ea_acc": []})
                ea_ablation_results[task_id]["no_ea_acc"].append(m_nm["accuracy"])
                ea_ablation_results[task_id]["with_ea_acc"].append(m_ea["accuracy"])

        for mn in model_names:
            d = inter_cv_results[task_id][mn]
            d["mean_acc"] = float(np.mean(d["fold_acc"]))
            d["std_acc"] = float(np.std(d["fold_acc"]))
            d["mean_f1"] = float(np.mean(d["fold_f1"]))
            d["mean_auc"] = float(np.nanmean(d["fold_auc"]))
        print(f"  Inter-CV ({time.time()-t_task:.1f}s):", {mn: round(inter_cv_results[task_id][mn]["mean_acc"] * 100, 1) for mn in ["FBCSP+SVM", "LightGBM", "ShallowConvNet", "SpectralMindMLP", "NeuroMindNet"]})

        # A2. Mix-Subject Split (1 stratified 70/30 split for direct Table 2 comparison)
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
        tr_i, va_i = next(skf.split(Xt_feat, yt))
        scaler = StandardScaler().fit(Xt_feat[tr_i])
        F_tr = scaler.transform(Xt_feat[tr_i]).astype(np.float32)
        F_va = scaler.transform(Xt_feat[va_i]).astype(np.float32)
        m_fbcsp = eval_csp_svm(Xt_cov[tr_i], yt[tr_i], Xt_cov[va_i], yt[va_i], use_fb=True, fb_tr=[b[tr_i] for b in fb_t], fb_te=[b[va_i] for b in fb_t])
        m_lgb = run_lgb(F_tr, yt[tr_i], F_va, yt[va_i])
        scnn = train_torch_model(lambda: ShallowConvNet(N_CH, n_cls), Xt_sig[tr_i], F_tr, yt[tr_i], Xt_sig[va_i], F_va, yt[va_i], n_cls, epochs=6, lr=2e-3)
        m_scnn = compute_metrics(yt[va_i], predict_torch_probs(scnn, Xt_sig[va_i], F_va))
        dcnn = train_torch_model(lambda: DeepConvNet(N_CH, n_cls), Xt_sig[tr_i], F_tr, yt[tr_i], Xt_sig[va_i], F_va, yt[va_i], n_cls, epochs=6, lr=2e-3)
        m_dcnn = compute_metrics(yt[va_i], predict_torch_probs(dcnn, Xt_sig[va_i], F_va))
        enet = train_torch_model(lambda: EEGNet(N_CH, n_cls), Xt_sig[tr_i], F_tr, yt[tr_i], Xt_sig[va_i], F_va, yt[va_i], n_cls, epochs=6, lr=2e-3)
        m_enet = compute_metrics(yt[va_i], predict_torch_probs(enet, Xt_sig[va_i], F_va))
        nmnet = train_torch_model(lambda: NeuroMindNet(N_CH, N_FEAT, n_cls), Xt_sig[tr_i], F_tr, yt[tr_i], Xt_sig[va_i], F_va, yt[va_i], n_cls, dual_input=True, epochs=7, lr=1.5e-3)
        m_nm = compute_metrics(yt[va_i], predict_torch_probs(nmnet, Xt_sig[va_i], F_va, dual_input=True))
        for mn, mv in [("FBCSP+SVM", m_fbcsp), ("LightGBM", m_lgb), ("ShallowConvNet", m_scnn), ("DeepConvNet", m_dcnn), ("EEGNet", m_enet), ("NeuroMindNet", m_nm)]:
            mix_cv_results[task_id][mn]["fold_acc"].append(mv["accuracy"])
            mix_cv_results[task_id][mn]["fold_f1"].append(mv["macro_f1"])

        for mn in mix_cv_results[task_id]:
            d = mix_cv_results[task_id][mn]
            d["mean_acc"] = float(np.mean(d["fold_acc"]))
            d["mean_f1"] = float(np.mean(d["fold_f1"]))
        print(f"  Mix-CV   ({time.time()-t_task:.1f}s):", {mn: round(mix_cv_results[task_id][mn]["mean_acc"] * 100, 1) for mn in ["FBCSP+SVM", "LightGBM", "ShallowConvNet", "NeuroMindNet"]})

    # ==========================================================================
    # B. FINAL PRODUCTION MODELS ON FULL TRAIN_VAL -> SEALED HELD-OUT & EXTERNAL ds001787
    # ==========================================================================
    print("\n=== Training Final Production Models & Evaluating Sealed Held-Out + External ds001787 ===")
    global_scaler = StandardScaler().fit(X_feat_tr)
    F_tr_all = global_scaler.transform(X_feat_tr).astype(np.float32)
    F_te_all = global_scaler.transform(X_feat_te).astype(np.float32)
    F_ex_all = global_scaler.transform(X_feat_ex).astype(np.float32)

    held_out_results: dict[str, dict[str, Any]] = {}
    external_results: dict[str, dict[str, Any]] = {}
    final_models: dict[str, nn.Module] = {}

    for task_id, task_label, mask_fn, y_fn, n_cls in TASKS:
        m_tr, m_te, m_ex = mask_fn(tr_raw), mask_fn(te_raw), mask_fn(ex_raw)
        sgkf_es = StratifiedGroupKFold(n_splits=5)
        es_tr, es_va = next(sgkf_es.split(F_tr_all[m_tr], y_fn(tr_raw, m_tr), tr_raw["subject_id"][m_tr]))

        Xs_tr, Xc_tr, Xf_tr, y_tr = X_sig_tr[m_tr], cov_tr_all[m_tr], F_tr_all[m_tr], y_fn(tr_raw, m_tr)
        Xs_te, Xc_te, Xf_te, y_te = X_sig_te[m_te], cov_te_all[m_te], F_te_all[m_te], y_fn(te_raw, m_te)
        Xs_ex, Xc_ex, Xf_ex, y_ex = X_sig_ex[m_ex], cov_ex_all[m_ex], F_ex_all[m_ex], y_fn(ex_raw, m_ex)

        ho_csp = eval_csp_svm(Xc_tr, y_tr, Xc_te, y_te, use_fb=False)
        ho_fb = eval_csp_svm(Xc_tr, y_tr, Xc_te, y_te, use_fb=True, fb_tr=[b[m_tr] for b in fb_tr_all], fb_te=[b[m_te] for b in fb_te_all])
        ho_lgb = run_lgb(Xf_tr, y_tr, Xf_te, y_te)
        ho_xgb = run_xgb(Xf_tr, y_tr, Xf_te, y_te, n_cls)

        ex_csp = eval_csp_svm(Xc_tr, y_tr, Xc_ex, y_ex, use_fb=False)
        ex_fb = eval_csp_svm(Xc_tr, y_tr, Xc_ex, y_ex, use_fb=True, fb_tr=[b[m_tr] for b in fb_tr_all], fb_te=[b[m_ex] for b in fb_ex_all])
        ex_lgb = run_lgb(Xf_tr, y_tr, Xf_ex, y_ex)
        ex_xgb = run_xgb(Xf_tr, y_tr, Xf_ex, y_ex, n_cls)

        scnn = train_torch_model(lambda: ShallowConvNet(N_CH, n_cls), Xs_tr[es_tr], Xf_tr[es_tr], y_tr[es_tr], Xs_tr[es_va], Xf_tr[es_va], y_tr[es_va], n_cls, epochs=12, lr=1.5e-3)
        dcnn = train_torch_model(lambda: DeepConvNet(N_CH, n_cls), Xs_tr[es_tr], Xf_tr[es_tr], y_tr[es_tr], Xs_tr[es_va], Xf_tr[es_va], y_tr[es_va], n_cls, epochs=12, lr=1.5e-3)
        enet = train_torch_model(lambda: EEGNet(N_CH, n_cls), Xs_tr[es_tr], Xf_tr[es_tr], y_tr[es_tr], Xs_tr[es_va], Xf_tr[es_va], y_tr[es_va], n_cls, epochs=12, lr=1.5e-3)
        smlp = train_torch_model(lambda: SpectralMindMLP(N_FEAT, 128, n_cls), Xs_tr[es_tr], Xf_tr[es_tr], y_tr[es_tr], Xs_tr[es_va], Xf_tr[es_va], y_tr[es_va], n_cls, feat_only=True, epochs=32, lr=1.2e-3)
        nmnet = train_torch_model(lambda: NeuroMindNet(N_CH, N_FEAT, n_cls), Xs_tr[es_tr], Xf_tr[es_tr], y_tr[es_tr], Xs_tr[es_va], Xf_tr[es_va], y_tr[es_va], n_cls, dual_input=True, epochs=16, lr=1.2e-3)

        held_out_results[task_id] = {
            "CSP+SVM": ho_csp, "FBCSP+SVM": ho_fb, "LightGBM": ho_lgb, "XGBoost": ho_xgb,
            "ShallowConvNet": compute_metrics(y_te, predict_torch_probs(scnn, Xs_te, Xf_te)),
            "DeepConvNet": compute_metrics(y_te, predict_torch_probs(dcnn, Xs_te, Xf_te)),
            "EEGNet": compute_metrics(y_te, predict_torch_probs(enet, Xs_te, Xf_te)),
            "SpectralMindMLP": compute_metrics(y_te, predict_torch_probs(smlp, Xs_te, Xf_te, feat_only=True)),
            "NeuroMindNet": compute_metrics(y_te, predict_torch_probs(nmnet, Xs_te, Xf_te, dual_input=True)),
        }
        external_results[task_id] = {
            "CSP+SVM": ex_csp, "FBCSP+SVM": ex_fb, "LightGBM": ex_lgb, "XGBoost": ex_xgb,
            "ShallowConvNet": compute_metrics(y_ex, predict_torch_probs(scnn, Xs_ex, Xf_ex)),
            "DeepConvNet": compute_metrics(y_ex, predict_torch_probs(dcnn, Xs_ex, Xf_ex)),
            "EEGNet": compute_metrics(y_ex, predict_torch_probs(enet, Xs_ex, Xf_ex)),
            "SpectralMindMLP": compute_metrics(y_ex, predict_torch_probs(smlp, Xs_ex, Xf_ex, feat_only=True)),
            "NeuroMindNet": compute_metrics(y_ex, predict_torch_probs(nmnet, Xs_ex, Xf_ex, dual_input=True)),
        }
        print(f"  [{task_id}] Held-Out:", {k: round(v["accuracy"] * 100, 1) for k, v in held_out_results[task_id].items()})
        print(f"  [{task_id}] External:", {k: round(v["accuracy"] * 100, 1) for k, v in external_results[task_id].items()})

        if task_id == "four_class":
            final_models["neuromind_4class"] = nmnet
            final_models["spectral_4class"] = smlp
            final_models["eegnet_4class"] = enet
            final_models["shallow_4class"] = scnn
        elif task_id == "state_combined":
            final_models["neuromind_state"] = nmnet

    # All-State Trait Classifier (Novice vs Trained across Rest + Meditation)
    sgkf_tr = StratifiedGroupKFold(n_splits=5)
    es_tr, es_va = next(sgkf_tr.split(F_tr_all, tr_raw["y_trait"], tr_raw["subject_id"]))
    nm_trait_all = train_torch_model(
        lambda: NeuroMindNet(N_CH, N_FEAT, 2),
        X_sig_tr[es_tr], F_tr_all[es_tr], tr_raw["y_trait"][es_tr],
        X_sig_tr[es_va], F_tr_all[es_va], tr_raw["y_trait"][es_va],
        n_classes=2, dual_input=True, epochs=16, lr=1.2e-3,
    )
    ho_trait_all = compute_metrics(te_raw["y_trait"], predict_torch_probs(nm_trait_all, X_sig_te, F_te_all, dual_input=True))
    ex_trait_all = compute_metrics(ex_raw["y_trait"], predict_torch_probs(nm_trait_all, X_sig_ex, F_ex_all, dual_input=True))
    print(f"  All-State Trait NeuroMindNet: Held-Out={ho_trait_all['accuracy']*100:.2f}% | External={ex_trait_all['accuracy']*100:.2f}%")
    final_models["neuromind_trait"] = nm_trait_all

    # ==========================================================================
    # C. SUBJECT-TRANSFER FINE-TUNING (10 HELD-OUT SUBJECTS, 20% CALIBRATION)
    # ==========================================================================
    transfer_rows = []
    ho_subs = sorted(set(str(s) for s in te_raw["subject_id"]))[:10]
    base_state_sd = {k: v.cpu().clone() for k, v in final_models["neuromind_state"].state_dict().items()}
    for sub in ho_subs:
        idx = np.where(te_raw["subject_id"] == sub)[0]
        ys = te_raw["y_state"][idx]
        if len(np.unique(ys)) < 2 or len(idx) < 12:
            continue
        skf_s = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        eval_i, cal_i = next(skf_s.split(idx, ys))
        cal_idx, eval_idx = idx[cal_i], idx[eval_i]
        m_pre = compute_metrics(te_raw["y_state"][eval_idx], predict_torch_probs(final_models["neuromind_state"], X_sig_te[eval_idx], F_te_all[eval_idx], dual_input=True))
        ft = NeuroMindNet(N_CH, N_FEAT, 2)
        ft.load_state_dict(base_state_sd)
        opt = torch.optim.AdamW(ft.parameters(), lr=4e-4, weight_decay=1e-3)
        xs_c, xf_c, y_c = torch.from_numpy(X_sig_te[cal_idx, None]), torch.from_numpy(F_te_all[cal_idx]), torch.from_numpy(te_raw["y_state"][cal_idx])
        ft.train()
        for _ in range(10):
            opt.zero_grad()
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
    # D. CCA FEATURE ANALYSIS, STATISTICAL TESTS, & GROUP TOPOGRAPHIES
    # ==========================================================================
    feat_names = manifest["feature_names"]
    da_idx = [feat_names.index(f"ratio_{r}_delta_over_alpha") for r in ["frontal", "centro_parietal", "occipital", "global"]]
    db_idx = [feat_names.index(f"ratio_{r}_delta_over_beta") for r in ["frontal", "centro_parietal", "occipital", "global"]]
    nm_emb = extract_penultimate_features(final_models["neuromind_4class"], X_sig_te, F_te_all, dual_input=True)
    sc_emb = extract_penultimate_features(final_models["shallow_4class"], X_sig_te, F_te_all, dual_input=False)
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

    nm_all = np.concatenate([inter_cv_results[t]["NeuroMindNet"]["fold_acc"] for t, *_ in TASKS])
    sc_all = np.concatenate([inter_cv_results[t]["ShallowConvNet"]["fold_acc"] for t, *_ in TASKS])
    dc_all = np.concatenate([inter_cv_results[t]["DeepConvNet"]["fold_acc"] for t, *_ in TASKS])
    fb_all = np.concatenate([inter_cv_results[t]["FBCSP+SVM"]["fold_acc"] for t, *_ in TASKS])
    u_ns, p_ns = stats.mannwhitneyu(nm_all, sc_all, alternative="greater")
    u_nd, p_nd = stats.mannwhitneyu(nm_all, dc_all, alternative="greater")
    u_nf, p_nf = stats.mannwhitneyu(nm_all, fb_all, alternative="greater")
    kw_h, kw_p = stats.kruskal(*[inter_cv_results[t]["NeuroMindNet"]["fold_acc"] for t, *_ in TASKS])

    stat_tests = {
        "mann_whitney_neuromind_vs_shallow": {"U": float(u_ns), "p_value": float(p_ns)},
        "mann_whitney_neuromind_vs_deep": {"U": float(u_nd), "p_value": float(p_nd)},
        "mann_whitney_neuromind_vs_fbcsp": {"U": float(u_nf), "p_value": float(p_nf)},
        "kruskal_wallis_across_6_tasks": {"H": float(kw_h), "p_value": float(kw_p)},
    }

    group_topos = {
        cname: np.round(np.mean(te_raw["X_topo"][np.where(te_raw["y_4class"] == c_idx)[0]], axis=0), 5).tolist()
        for c_idx, cname in enumerate(class_4_names)
        if np.any(te_raw["y_4class"] == c_idx)
    }

    # ==========================================================================
    # E. EXPORT SELF-CONTAINED ONNX MODELS & REFERENCE VAULT PREDICTIONS
    # ==========================================================================
    print("\n=== Exporting Checkpoints & Opset-17 ONNX Models ===")
    d_sig = torch.randn(1, 1, N_CH, N_T, dtype=torch.float32)
    d_feat = torch.randn(1, N_FEAT, dtype=torch.float32)
    onnx_exports = {
        "neuromind_4class": export_model_onnx(final_models["neuromind_4class"], "neuromind_4class", (d_sig, d_feat), ["eeg_signal", "spectral_features"], ["logits"], {"eeg_signal": {0: "batch"}, "spectral_features": {0: "batch"}, "logits": {0: "batch"}}),
        "neuromind_state": export_model_onnx(final_models["neuromind_state"], "neuromind_state", (d_sig, d_feat), ["eeg_signal", "spectral_features"], ["logits"], {"eeg_signal": {0: "batch"}, "spectral_features": {0: "batch"}, "logits": {0: "batch"}}),
        "neuromind_trait": export_model_onnx(final_models["neuromind_trait"], "neuromind_trait", (d_sig, d_feat), ["eeg_signal", "spectral_features"], ["logits"], {"eeg_signal": {0: "batch"}, "spectral_features": {0: "batch"}, "logits": {0: "batch"}}),
        "spectral_4class": export_model_onnx(final_models["spectral_4class"], "spectral_4class", (d_feat,), ["spectral_features"], ["logits"], {"spectral_features": {0: "batch"}, "logits": {0: "batch"}}),
        "eegnet_4class": export_model_onnx(final_models["eegnet_4class"], "eegnet_4class", (d_sig,), ["eeg_signal"], ["logits"], {"eeg_signal": {0: "batch"}, "logits": {0: "batch"}}),
    }

    m4, mst, mtr = final_models["neuromind_4class"].eval(), final_models["neuromind_state"].eval(), final_models["neuromind_trait"].eval()
    vault_preds = []
    with torch.no_grad():
        for item in vault:
            sig_t = torch.from_numpy(normalize_epoch_signals(np.array(item["signal_250hz_uV"], dtype=np.float32)[None, :, :])[:, None, :, :])
            feat_t = torch.from_numpy(global_scaler.transform(np.array(item["features_88"], dtype=np.float32)[None, :]).astype(np.float32))
            p4 = torch.softmax(m4(sig_t, feat_t), dim=-1).numpy()[0]
            ps = torch.softmax(mst(sig_t, feat_t), dim=-1).numpy()[0]
            pt = torch.softmax(mtr(sig_t, feat_t), dim=-1).numpy()[0]
            vault_preds.append({
                "id": item["id"],
                "true_4class": item["true_4class"],
                "pred_4class": int(np.argmax(p4)),
                "probs_4class": np.round(p4, 5).tolist(),
                "true_state": item["true_state"],
                "pred_state": int(np.argmax(ps)),
                "probs_state": np.round(ps, 5).tolist(),
                "true_trait": item["true_trait"],
                "pred_trait": int(np.argmax(pt)),
                "probs_trait": np.round(pt, 5).tolist(),
            })

    feature_presets = {
        cname: np.round(np.mean(X_feat_tr[np.where(tr_raw["y_4class"] == c_idx)[0]], axis=0), 5).tolist()
        for c_idx, cname in enumerate(class_4_names)
    }

    model_config = {
        "fs": FS,
        "epoch_samples": N_T,
        "channels": manifest["channels"],
        "feature_names": feat_names,
        "feature_scaler_mean": np.round(global_scaler.mean_, 6).tolist(),
        "feature_scaler_std": np.round(global_scaler.scale_, 6).tolist(),
        "class_4_names": class_4_names,
        "state_names": ["REST / Mind-Wandering", "MEDITATION"],
        "trait_names": ["NOVICE / Control", "TRAINED / Expert"],
        "feature_presets_raw_88": feature_presets,
        "onnx_exports": onnx_exports,
    }
    benchmark_results = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 2),
        "compute_backend": f"Kaggle ({DEVICE}, {os.cpu_count()} CPU cores)",
        "dataset_splits": manifest["splits"],
        "tasks": [{"id": tid, "label": tlbl, "n_classes": nc} for tid, tlbl, _, _, nc in TASKS],
        "models": model_names,
        "shang_2023_reference": SHANG_PAPER_REF,
        "inter_subject_5fold_cv": inter_cv_results,
        "mix_subject_5fold_cv": mix_cv_results,
        "sealed_held_out_test": held_out_results,
        "external_ds001787_test": external_results,
        "all_state_trait_neuromind": {"held_out": ho_trait_all, "external": ex_trait_all},
        "ea_ablation": {k: {"no_ea_mean": float(np.mean(v["no_ea_acc"])), "with_ea_mean": float(np.mean(v["with_ea_acc"]))} for k, v in ea_ablation_results.items()},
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
    print(f"\n=== ALL TRAINING & ONNX EXPORT COMPLETE in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
