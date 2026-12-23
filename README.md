# NeuroMind — ML & DL EEG Analysis for Mindfulness Meditation State & Trait Effects

A research-grade, 100% client-side EEG mindfulness analysis platform built on **Shang et al. (2023)** (*Frontiers in Human Neuroscience*, 17:1033420), scaled **10.8× across 119 human subjects (6,814 epochs)** from three independent OpenNeuro studies and upgraded with **`NeuroMindNet-v2` (`NeuroMind-RGA`)** trained on Kaggle Tesla T4 GPU.

## Key Innovations (`NeuroMindNet-v2`)
- **Full-Resolution 250 Hz Tri-Branch Architecture:**
  1. **Temporal Branch:** Multi-scale 250 Hz temporal convs (`15/31/63`-tap) + SE + 2-layer ONNX-portable Transformer.
  2. **Differentiable 5-Band SPD Connectivity Branch:** Trace-normalized spatial covariance (`[5, 32, 32]`) + SPDNet BiMap projections capturing gain-invariant inter-electrode functional connectivity.
  3. **Spectral Biomarker Branch:** 88 neurophysiological features (regional δ/θ/α/β/γ powers, δ/α & δ/β ratios, FAA, FMT, Hjorth, coherence).
  4. **Interpretable 3-Way Softmax Gate:** Outputs live per-epoch `[Temporal, SPD Connectivity, Spectral]` attribution weights directly in the browser.
- **Masked-EEG Self-Supervised Pretraining (`EEG-MAE`)** on unlabeled `train_val` epochs + **Subject-Adversarial GRL (DANN)** + **Subject-Mixup** + **Temperature Scaling Calibration** + **Zero-Label Unsupervised Test-Time Euclidean Alignment (EA)**.
- **Statistically Verified Gains (Kaggle Tesla T4, 5-Fold CV & 3-Seed Evaluation):**
  - Full 5-Fold Inter-Subject CV (30 paired folds): significantly outperforms `NeuroMindNet-v1` (**+1.94 pp, Wilcoxon `p = 0.0066`**), `FBCSP+SVM` (**+2.63 pp, `p = 0.0307`**), and `SpectralMindMLP` (**+4.55 pp, `p = 6.17e-05`**).
  - Sealed Held-Out (20 unseen subjects): **70.7%** Trait (Meditation, #1 of 10 models, McNemar `p = 0.0067` vs ShallowCNN, `p = 0.00019` vs FBCSP), **62.3%** Trait (Resting, #1), **57.6%** State Combined (#1).
  - 5-Stage External `ds001787` Ablation (22 unseen subjects, independent lab/headset): **+9.7 pp** on 4-Class (`29.3% → 39.0%`) and **+11.9 pp** on Trait Meditation (`54.1% → 66.0%`) when combining EEG-MAE SSL, GRL, and Zero-Label Test-Time EA.
  - Subject-Transfer Fine-Tuning (`N = 19` unseen subjects, 20% calibration): **`57.8% → 77.1%` (+19.3 pp)**.
  - Mix-Subject 5-Fold CV: **98.7%** Trait (Meditation), **98.7%** Trait (Resting), **88.2%** State (Novice).
- **Zero-Backend Browser Execution:** Opset-17 ONNX models run locally via `onnxruntime-web` WASM with **`5.69e-06`** probability parity and **`5.42e-06`** gate-weight parity vs. PyTorch (`15.77 ms` mean 3-model latency).

## Repository Layout
- `scripts/build_dataset_local.py` — Multi-source OpenNeuro EEG harmonization & 3-tier subject-disjoint splitter.
- `kaggle_kernels/train_models_v2/train_v2.py` — Full 5-fold CV, 5-stage ablation, 3-seed GPU training, statistical tests, CCA, and opset-17 ONNX export.
- `scripts/verify_onnx_models.py` — Local 3-pass ONNX vs. PyTorch parity & latency verification.
- `models/` — Exported opset-17 `.onnx` models, `.pt` checkpoints, and `model_config.json`.
- `results/` — `benchmark_results.json`, `local_verification.json`, `dataset_manifest.json`, and `client_test_vault.json`.
- `web/` — React + TypeScript + Tailwind + `onnxruntime-web` interactive EEG console, live tri-branch attribution, oscilloscope, scalp topography, and benchmark explorer.
- `RESEARCH_REPORT.md` — Full publication-ready benchmark tables, ablations, and statistical analyses.

## Running Locally
```powershell
# 1. Verify ONNX parity locally
.\.venv\Scripts\python.exe .\scripts\verify_onnx_models.py

# 2. Launch the client-side web app
cd web
npm.cmd install
npm.cmd run build
npx.cmd vite preview --port 4173 --strictPort
```
Open `http://localhost:4173` in any modern browser.
