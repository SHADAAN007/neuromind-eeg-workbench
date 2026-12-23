"""NeuroMind Multi-Source EEG Dataset Builder (Kaggle CPU Kernel).

Aggregates, harmonizes, and preprocesses 3 independent public meditation EEG datasets:
1. OpenNeuro ds003969 (Delorme & Braboszcz, PLOS ONE 2017): 98 subjects across 5 groups
   (ctr=novice/control; vip, htr, sny, tm=trained meditators; med1breath/med2 vs think1/think2).
2. OpenNeuro ds003816 (Loving-Kindness Meditation): up to 48 subjects (st=short-term/novice vs
   lt=long-term/expert; PreResting/PostResting vs LKMSelf/LKMOther).
3. OpenNeuro ds001787 (Brandmeyer & Delorme, 2018): 24 subjects (novice vs expert;
   mind_wandering vs meditating pre-probe windows) — KEPT 100% SEALED AS EXTERNAL COHORT.

Strict 3-Tier Subject-Disjoint Partitioning (Zero Data Leakage):
- train_val (~80% of ds003969 + ds003816 subjects, stratified by source x trait)
- held_out_test (~20% of ds003969 + ds003816 subjects, stratified by source x trait)
- external_ds001787 (100% of ds001787 subjects, completely independent study/cohort)
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal
from sklearn.model_selection import StratifiedShuffleSplit

# Install MNE if missing
try:
    import mne
except ImportError:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "mne"]
    )
    import mne

_TRAPEZOID = getattr(np, "trapezoid", getattr(np, "trapz", None))

mne.set_log_level("WARNING")

WORK_DIR = Path("/kaggle/working")
TMP_DIR = Path("/tmp/eeg_stream")
TMP_DIR.mkdir(parents=True, exist_ok=True)
INPUT_ROOT = Path("/kaggle/input")

FS = 250
EPOCH_SEC = 5
EPOCH_SAMPLES = FS * EPOCH_SEC  # 1250 samples
SEED = 42

# Exact 32-channel 10-20 intersection across ds003969, ds001787, and ds003816
CANONICAL_32 = [
    "Fp1", "AF3", "AFz", "AF4",
    "F7", "F3", "Fz", "F4", "F8",
    "FC5", "FC1", "FC2", "FC6",
    "T7", "C3", "Cz", "C4", "T8",
    "CP5", "CP1", "CPz", "CP2", "CP6",
    "P7", "P3", "Pz", "P4", "P8",
    "POz", "O1", "Oz", "O2",
]
CH_TO_IDX = {ch: i for i, ch in enumerate(CANONICAL_32)}

REGIONS = {
    "frontal": ["Fp1", "AF3", "AFz", "AF4", "F7", "F3", "Fz", "F4", "F8"],
    "central": ["FC5", "FC1", "FC2", "FC6", "C3", "Cz", "C4"],
    "parietal": ["CP5", "CP1", "CPz", "CP2", "CP6", "P7", "P3", "Pz", "P4", "P8"],
    "temporal": ["F7", "F8", "T7", "T8", "CP5", "CP6"],
    "occipital": ["POz", "O1", "Oz", "O2"],
    "global": CANONICAL_32,
}
RATIO_REGIONS = {
    "frontal": REGIONS["frontal"],
    "centro_parietal": REGIONS["central"] + REGIONS["parietal"],
    "occipital": REGIONS["occipital"],
    "global": CANONICAL_32,
}
BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "beta": (12.0, 30.0),
    "gamma": (30.0, 45.0),
}
BAND_ORDER = ["delta", "theta", "alpha", "beta", "gamma"]
REGION_ORDER = ["frontal", "central", "parietal", "temporal", "occipital", "global"]
RATIO_REGION_ORDER = ["frontal", "centro_parietal", "occipital", "global"]
RATIO_PAIRS = [("delta", "alpha"), ("delta", "beta"), ("theta", "alpha"), ("theta", "beta"), ("alpha", "beta")]


def get_feature_names() -> list[str]:
    names: list[str] = []
    for reg in REGION_ORDER:
        for b in BAND_ORDER:
            names.append(f"{reg}_{b}_logpow")
        for b in BAND_ORDER:
            names.append(f"{reg}_{b}_relpow")
    for reg in RATIO_REGION_ORDER:
        for num, den in RATIO_PAIRS:
            names.append(f"ratio_{reg}_{num}_over_{den}")
    names.extend([
        "frontal_alpha_asymmetry",
        "frontal_midline_theta_rel",
        "posterior_alpha_rel",
        "posterior_alpha_peak_hz",
        "global_spectral_entropy",
        "hjorth_mobility",
        "hjorth_complexity",
        "fronto_occipital_alpha_coherence",
    ])
    return names


FEATURE_NAMES = get_feature_names()
assert len(FEATURE_NAMES) == 88, f"Expected 88 features, got {len(FEATURE_NAMES)}"


def download_file(url: str, dest: Path, retries: int = 3, timeout: int = 120) -> bool:
    for attempt in range(retries):
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(url, headers={"User-Agent": "NeuroMind-EEG-Research/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as f:
                shutil.copyfileobj(resp, f, length=1024 * 256)
            return dest.exists() and dest.stat().st_size > 0
        except Exception as exc:
            if attempt == retries - 1:
                print(f"  [WARN] Failed download {url}: {exc}")
                return False
            time.sleep(1.5 * (attempt + 1))
    return False


def preprocess_raw_to_canonical_uV(raw: mne.io.BaseRaw, target_sfreq: int = FS) -> np.ndarray | None:
    """Standardize channel order, units (uV), filtering, CAR, and bad-channel interpolation."""
    ch_names_upper = {ch.upper(): ch for ch in raw.ch_names}
    picks: list[str] = []
    missing: list[str] = []
    for c in CANONICAL_32:
        if c in raw.ch_names:
            picks.append(c)
        elif c.upper() in ch_names_upper:
            picks.append(ch_names_upper[c.upper()])
        else:
            missing.append(c)

    if len(missing) > 4:
        return None

    # Pick available canonical channels, add missing as flat channels to interpolate
    avail_canon = [c for c in CANONICAL_32 if c in raw.ch_names or c.upper() in ch_names_upper]
    rename_map = {ch_names_upper[c.upper()]: c for c in avail_canon}
    raw = raw.copy().pick([ch_names_upper[c.upper()] for c in avail_canon])
    raw.rename_channels(rename_map)
    if missing:
        info_add = mne.create_info(ch_names=missing, sfreq=raw.info["sfreq"], ch_types="eeg")
        zero_raw = mne.io.RawArray(np.zeros((len(missing), raw.n_times)), info_add, verbose=False)
        raw.add_channels([zero_raw], force_update_info=True)
        raw.reorder_channels(CANONICAL_32)
        raw.info["bads"] = list(missing)
    else:
        raw.reorder_channels(CANONICAL_32)

    raw.set_montage("standard_1020", on_missing="ignore", verbose=False)

    if int(round(raw.info["sfreq"])) != target_sfreq:
        raw.resample(target_sfreq, npad="auto", verbose=False)

    data_uV = raw.get_data() * 1e6  # MNE stores Volts -> convert to microvolts

    # Sanity unit check: if median channel std is absurdly small (<0.05 uV) or huge (>5e4 uV), skip
    med_std = float(np.median(np.std(data_uV, axis=1)))
    if not np.isfinite(med_std) or med_std < 0.05 or med_std > 5e4:
        return None

    # Zero-phase notch (50 Hz, 100 Hz) + 1-45 Hz Butterworth bandpass
    sos_bp = signal.butter(4, [1.0, 45.0], btype="bandpass", fs=target_sfreq, output="sos")
    data_uV = signal.sosfiltfilt(sos_bp, data_uV, axis=1)
    for freq in (50.0, 100.0):
        if freq < target_sfreq / 2.0 - 1.0:
            b_n, a_n = signal.iirnotch(freq, Q=30.0, fs=target_sfreq)
            data_uV = signal.filtfilt(b_n, a_n, data_uV, axis=1)

    # Detect & interpolate up to 4 bad channels (flatline or extreme artifact)
    ch_stds = np.std(data_uV, axis=1)
    med_s = float(np.median(ch_stds)) + 1e-6
    bad_idx = [i for i, s in enumerate(ch_stds) if (s < 0.1 or s > max(350.0, 12.0 * med_s))]
    if 0 < len(bad_idx) <= 4:
        temp_raw = mne.io.RawArray(data_uV * 1e-6, raw.info, verbose=False)
        temp_raw.info["bads"] = [CANONICAL_32[i] for i in bad_idx]
        temp_raw.interpolate_bads(reset_bads=True, verbose=False)
        data_uV = temp_raw.get_data() * 1e6
    elif len(bad_idx) > 4:
        return None

    # Common Average Reference (CAR)
    data_uV = data_uV - np.mean(data_uV, axis=0, keepdims=True)
    return data_uV.astype(np.float32)


def extract_clean_epochs(data_uV: np.ndarray, max_epochs: int = 48, skip_start_sec: float = 5.0) -> np.ndarray:
    """Slice continuous recording [32, T] into clean non-overlapping [N, 32, 1250] epochs."""
    start_idx = int(skip_start_sec * FS)
    if data_uV.shape[1] < start_idx + EPOCH_SAMPLES:
        start_idx = 0
    n_avail = (data_uV.shape[1] - start_idx) // EPOCH_SAMPLES
    if n_avail <= 0:
        return np.empty((0, 32, EPOCH_SAMPLES), dtype=np.float32)

    epochs = []
    for k in range(n_avail):
        seg = data_uV[:, start_idx + k * EPOCH_SAMPLES : start_idx + (k + 1) * EPOCH_SAMPLES]
        if not np.all(np.isfinite(seg)):
            continue
        p2p = np.max(seg, axis=1) - np.min(seg, axis=1)
        stds = np.std(seg, axis=1)
        if np.max(p2p) > 350.0 or np.min(stds) < 0.2:
            continue
        epochs.append(seg)

    if not epochs:
        return np.empty((0, 32, EPOCH_SAMPLES), dtype=np.float32)

    arr = np.stack(epochs, axis=0)
    if len(arr) > max_epochs:
        # Uniformly subsample across the recording so early/middle/late segments are balanced
        idx = np.linspace(0, len(arr) - 1, max_epochs, dtype=int)
        arr = arr[idx]
    return arr


def compute_epoch_features_and_psd(epoch_uV: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 88 neurophysiological features + [32, 5] band power map for topographies.

    Uses Welch PSD with nperseg=512, noverlap=256, nfft=512, Hann window so TypeScript Radix-2 FFT
    reproduces these values identically in the browser.
    """
    freqs, psd = signal.welch(
        epoch_uV,
        fs=FS,
        window="hann",
        nperseg=512,
        noverlap=256,
        nfft=512,
        axis=1,
        scaling="density",
    )
    # psd shape: [32, 257]
    valid_mask = (freqs >= 1.0) & (freqs <= 45.0)
    total_pow = _TRAPEZOID(psd[:, valid_mask], freqs[valid_mask], axis=1) + 1e-12

    ch_band_abs = np.zeros((32, 5), dtype=np.float64)
    ch_band_rel = np.zeros((32, 5), dtype=np.float64)
    for b_idx, b_name in enumerate(BAND_ORDER):
        lo, hi = BANDS[b_name]
        m = (freqs >= lo) & (freqs <= hi)
        bp = _TRAPEZOID(psd[:, m], freqs[m], axis=1)
        ch_band_abs[:, b_idx] = bp
        ch_band_rel[:, b_idx] = bp / total_pow

    feats: list[float] = []
    # 1. Regional log10 absolute & relative band powers (6 * 10 = 60 features)
    for reg in REGION_ORDER:
        r_idx = [CH_TO_IDX[c] for c in REGIONS[reg]]
        reg_abs = np.mean(ch_band_abs[r_idx], axis=0)
        reg_rel = np.mean(ch_band_rel[r_idx], axis=0)
        for b_idx in range(5):
            feats.append(float(np.log10(reg_abs[b_idx] + 1e-9)))
        for b_idx in range(5):
            feats.append(float(reg_rel[b_idx]))

    # 2. Shang et al. Table 7 ROI Band-Power Ratios (4 * 5 = 20 features)
    band_idx_map = {b: i for i, b in enumerate(BAND_ORDER)}
    for reg in RATIO_REGION_ORDER:
        r_idx = [CH_TO_IDX[c] for c in RATIO_REGIONS[reg]]
        reg_abs = np.mean(ch_band_abs[r_idx], axis=0)
        for num, den in RATIO_PAIRS:
            val = np.log10((reg_abs[band_idx_map[num]] + 1e-9) / (reg_abs[band_idx_map[den]] + 1e-9))
            feats.append(float(val))

    # 3. Mindfulness & Affective Biomarkers (8 features)
    faa = float(
        np.log10(ch_band_abs[CH_TO_IDX["F4"], 2] + 1e-9)
        - np.log10(ch_band_abs[CH_TO_IDX["F3"], 2] + 1e-9)
    )
    fmt_rel = float(np.mean(ch_band_rel[[CH_TO_IDX["Fz"], CH_TO_IDX["AFz"]], 1]))
    post_idx = [CH_TO_IDX[c] for c in ["POz", "O1", "Oz", "O2"]]
    post_alpha_rel = float(np.mean(ch_band_rel[post_idx, 2]))

    post_psd = np.mean(psd[post_idx], axis=0)
    alpha_win = (freqs >= 7.5) & (freqs <= 13.5)
    alpha_freqs = freqs[alpha_win]
    post_alpha_peak_hz = float(alpha_freqs[int(np.argmax(post_psd[alpha_win]))])

    glob_psd = np.mean(psd[:, valid_mask], axis=0)
    p_norm = glob_psd / (np.sum(glob_psd) + 1e-12)
    spec_entropy = float(-np.sum(p_norm * np.log2(p_norm + 1e-12)) / np.log2(len(p_norm)))

    # Hjorth Mobility & Complexity averaged across channels
    var0 = np.var(epoch_uV, axis=1) + 1e-9
    d1 = np.diff(epoch_uV, axis=1)
    var1 = np.var(d1, axis=1) + 1e-9
    d2 = np.diff(d1, axis=1)
    var2 = np.var(d2, axis=1) + 1e-9
    mob = np.sqrt(var1 / var0)
    comp = np.sqrt(var2 / var1) / (mob + 1e-9)
    hjorth_mobility = float(np.mean(mob))
    hjorth_complexity = float(np.mean(comp))

    # Fronto-Occipital Alpha Coherence
    f_sig = np.mean(epoch_uV[[CH_TO_IDX[c] for c in REGIONS["frontal"]]], axis=0)
    o_sig = np.mean(epoch_uV[post_idx], axis=0)
    f_coh, coh_vals = signal.coherence(f_sig, o_sig, fs=FS, window="hann", nperseg=512, noverlap=256, nfft=512)
    coh_alpha = float(np.mean(coh_vals[(f_coh >= 8.0) & (f_coh <= 12.0)]))

    feats.extend([
        faa,
        fmt_rel,
        post_alpha_rel,
        post_alpha_peak_hz,
        spec_entropy,
        hjorth_mobility,
        hjorth_complexity,
        coh_alpha,
    ])
    return np.array(feats, dtype=np.float32), ch_band_rel.astype(np.float32)


def batch_extract_features(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(X)
    X_feat = np.zeros((n, 88), dtype=np.float32)
    X_topo = np.zeros((n, 32, 5), dtype=np.float32)
    for i in range(n):
        f, t = compute_epoch_features_and_psd(X[i])
        X_feat[i] = f
        X_topo[i] = t
    return X_feat, X_topo


def find_input_dir(keyword_files: list[str]) -> Path | None:
    if not INPUT_ROOT.exists():
        return None
    for d in INPUT_ROOT.iterdir():
        for kf in keyword_files:
            if (d / kf).exists():
                return d
    return None


def collect_ds003969(time_budget_sec: float = 2100.0) -> list[dict[str, Any]]:
    """Stream & preprocess OpenNeuro ds003969 (98 subjects) directly from S3."""
    print("\n=== [1/3] Collecting OpenNeuro ds003969 (Meditation vs Thinking, 98 subjects) ===")
    t0 = time.time()
    part_path = TMP_DIR / "ds003969_participants.tsv"
    if not download_file("https://s3.amazonaws.com/openneuro.org/ds003969/participants.tsv", part_path):
        print("  [ERR] Could not fetch ds003969 participants.tsv")
        return []

    df = pd.read_csv(part_path, sep="\t")
    print(f"  Loaded participants.tsv: {len(df)} subjects | groups={df['group'].value_counts().to_dict()}")

    # Order subjects balanced across ctr (novice) and expert groups so even partial budget is balanced
    ctr_rows = df[df["group"] == "ctr"].to_dict("records")
    exp_rows = df[df["group"] != "ctr"].to_dict("records")
    interleaved = []
    for i in range(max(len(ctr_rows), len(exp_rows))):
        if i < len(ctr_rows):
            interleaved.append(ctr_rows[i])
        if i < len(exp_rows):
            interleaved.append(exp_rows[i])

    records: list[dict[str, Any]] = []

    def process_subject(row: dict[str, Any]) -> list[dict[str, Any]]:
        if time.time() - t0 > time_budget_sec:
            return []
        sub = str(row["participant_id"]).strip()
        grp = str(row["group"]).strip().lower()
        trait = 0 if grp == "ctr" else 1
        sub_recs = []

        # Primary tasks: med1breath (State=1) and think1 (State=0), plus med2/think2 if available
        task_pairs = [
            ("med1breath", 1, 36),
            ("think1", 0, 36),
            ("med2", 1, 24),
            ("think2", 0, 24),
        ]
        # Only fetch med2/think2 if we are well within budget (<65% elapsed)
        for task, state, cap in task_pairs:
            if task in ("med2", "think2") and (time.time() - t0) > 0.65 * time_budget_sec:
                continue
            fname = f"{sub}_task-{task}_eeg.bdf"
            url = f"https://s3.amazonaws.com/openneuro.org/ds003969/{sub}/eeg/{fname}"
            local_bdf = TMP_DIR / f"ds003969_{fname}"
            if not download_file(url, local_bdf, retries=2, timeout=90):
                continue
            try:
                raw = mne.io.read_raw_bdf(local_bdf, preload=True, verbose=False)
                data_uV = preprocess_raw_to_canonical_uV(raw)
                if data_uV is not None:
                    epochs = extract_clean_epochs(data_uV, max_epochs=cap, skip_start_sec=5.0)
                    if len(epochs) >= 4:
                        sub_recs.append({
                            "subject_id": f"ds003969_{sub}",
                            "source": "ds003969",
                            "group_raw": grp,
                            "task_raw": task,
                            "state": state,
                            "trait": trait,
                            "epochs": epochs,
                        })
            except Exception as exc:
                print(f"  [WARN] {sub}/{task} parse error: {exc}")
            finally:
                if local_bdf.exists():
                    local_bdf.unlink()
        return sub_recs

    # 4 concurrent downloads + preprocessing
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futures = [ex.submit(process_subject, r) for r in interleaved]
        done_cnt = 0
        for fut in concurrent.futures.as_completed(futures):
            done_cnt += 1
            res = fut.result()
            records.extend(res)
            if done_cnt % 10 == 0 or done_cnt == len(interleaved):
                ep_tot = sum(len(r["epochs"]) for r in records)
                subj_tot = len({r["subject_id"] for r in records})
                print(f"  [ds003969] progress {done_cnt}/{len(interleaved)} | subjects={subj_tot} | epochs={ep_tot} | elapsed={time.time()-t0:.1f}s")

    return records


def collect_ds003816() -> list[dict[str, Any]]:
    """Collect OpenNeuro ds003816 (Loving-Kindness Meditation) from Kaggle input + S3 fallback."""
    print("\n=== [2/3] Collecting OpenNeuro ds003816 (Loving-Kindness Meditation) ===")
    mount_dir = find_input_dir(["participants.tsv", "raw"])
    if mount_dir:
        print(f"  Found Kaggle mount for ds003816: {mount_dir}")

    # List all subjects from S3 so we get all 48 subjects (including missing lt subjects)
    s3_subs: list[str] = []
    try:
        xml_data = urllib.request.urlopen(
            "https://s3.amazonaws.com/openneuro.org/?list-type=2&prefix=ds003816/&delimiter=/&max-keys=100",
            timeout=20,
        ).read()
        root = ET.fromstring(xml_data)
        ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
        s3_subs = [
            p.find("s3:Prefix", ns).text.split("/")[1]
            for p in root.findall("s3:CommonPrefixes", ns)
            if "sub-" in p.find("s3:Prefix", ns).text
        ]
    except Exception as exc:
        print(f"  [WARN] S3 listing ds003816 failed: {exc}")

    if not s3_subs and mount_dir and (mount_dir / "raw").exists():
        s3_subs = sorted([d.name for d in (mount_dir / "raw").iterdir() if d.is_dir()])

    print(f"  Total ds003816 subjects discovered: {len(s3_subs)}")

    # Map tasks: PreResting/PostResting -> State 0, LKMSelf/LKMOther -> State 1
    task_map = [
        ("PreResting", 0, 24),
        ("PostResting", 0, 24),
        ("LKMSelf", 1, 24),
        ("LKMOther", 1, 24),
    ]

    records: list[dict[str, Any]] = []
    for idx, sub in enumerate(s3_subs, 1):
        trait = 1 if "lt" in sub.lower() else 0
        # Check ses-01 (and ses-02 for lt if ses-01 only has partial)
        for task, state, cap in task_map:
            vhdr_path = None
            tmp_files: list[Path] = []
            if mount_dir:
                cand = mount_dir / "raw" / sub / "ses-01" / "eeg" / f"{sub}_ses-01_task-{task}_eeg.vhdr"
                if cand.exists():
                    vhdr_path = cand
            if vhdr_path is None:
                # Stream .vhdr, .vmrk, .eeg from S3
                base_url = f"https://s3.amazonaws.com/openneuro.org/ds003816/{sub}/ses-01/eeg/{sub}_ses-01_task-{task}_eeg"
                local_base = TMP_DIR / f"ds003816_{sub}_ses01_{task}"
                ok_vhdr = download_file(base_url + ".vhdr", Path(str(local_base) + ".vhdr"), retries=2, timeout=45)
                ok_vmrk = download_file(base_url + ".vmrk", Path(str(local_base) + ".vmrk"), retries=2, timeout=45)
                ok_eeg = download_file(base_url + ".eeg", Path(str(local_base) + ".eeg"), retries=2, timeout=90)
                tmp_files = [Path(str(local_base) + ext) for ext in (".vhdr", ".vmrk", ".eeg")]
                if ok_vhdr and ok_vmrk and ok_eeg:
                    # Fix internal relative DataFile/MarkerFile in vhdr/vmrk if filename differs
                    vhdr_txt = tmp_files[0].read_text(encoding="utf-8", errors="replace")
                    orig_prefix = f"{sub}_ses-01_task-{task}_eeg"
                    vhdr_txt = vhdr_txt.replace(orig_prefix + ".eeg", local_base.name + ".eeg")
                    vhdr_txt = vhdr_txt.replace(orig_prefix + ".vmrk", local_base.name + ".vmrk")
                    tmp_files[0].write_text(vhdr_txt, encoding="utf-8")
                    vmrk_txt = tmp_files[1].read_text(encoding="utf-8", errors="replace")
                    vmrk_txt = vmrk_txt.replace(orig_prefix + ".eeg", local_base.name + ".eeg")
                    tmp_files[1].write_text(vmrk_txt, encoding="utf-8")
                    vhdr_path = tmp_files[0]

            if vhdr_path is not None and vhdr_path.exists():
                try:
                    raw = mne.io.read_raw_brainvision(vhdr_path, preload=True, verbose=False)
                    data_uV = preprocess_raw_to_canonical_uV(raw)
                    if data_uV is not None:
                        epochs = extract_clean_epochs(data_uV, max_epochs=cap, skip_start_sec=3.0)
                        if len(epochs) >= 3:
                            records.append({
                                "subject_id": f"ds003816_{sub}",
                                "source": "ds003816",
                                "group_raw": "lt" if trait == 1 else "st",
                                "task_raw": task,
                                "state": state,
                                "trait": trait,
                                "epochs": epochs,
                            })
                except Exception as exc:
                    print(f"  [WARN] ds003816 {sub}/{task}: {exc}")

            for tf in tmp_files:
                if tf.exists():
                    tf.unlink()

        if idx % 10 == 0 or idx == len(s3_subs):
            ep_tot = sum(len(r["epochs"]) for r in records)
            subj_tot = len({r["subject_id"] for r in records})
            print(f"  [ds003816] progress {idx}/{len(s3_subs)} | subjects={subj_tot} | epochs={ep_tot}")

    return records


def collect_ds001787_external() -> list[dict[str, Any]]:
    """Collect OpenNeuro ds001787 (Mind-Wandering vs Meditating + Expert vs Novice) for EXTERNAL TEST ONLY."""
    print("\n=== [3/3] Collecting OpenNeuro ds001787 (External Independent Test Cohort) ===")
    nerv_dir = find_input_dir(["labels.csv", "eegnet_pre.npz"])
    bids_dir = find_input_dir(["BIDS_EEG_meditation_experiment"])

    if not nerv_dir:
        print("  [ERR] nerv-mind-before-the-bell not found in /kaggle/input/")
        return []

    labels_df = pd.read_csv(nerv_dir / "labels.csv")
    print(f"  Loaded NERV labels.csv: {len(labels_df)} probes across {labels_df['subject'].nunique()} subjects")

    records: list[dict[str, Any]] = []
    grouped = labels_df.groupby(["subject", "session"])

    for (sub, ses), grp_df in grouped:
        trait = 1 if str(grp_df["group"].iloc[0]).strip().lower() == "expert" else 0
        bdf_path = None
        events_path = None
        tmp_files: list[Path] = []

        if bids_dir:
            base = bids_dir / "BIDS_EEG_meditation_experiment" / sub / ses / "eeg"
            c_bdf = base / f"{sub}_{ses}_task-meditation_eeg.bdf"
            c_evt = base / f"{sub}_{ses}_task-meditation_events.tsv"
            if c_bdf.exists() and c_evt.exists():
                bdf_path, events_path = c_bdf, c_evt

        if bdf_path is None:
            s3_base = f"https://s3.amazonaws.com/openneuro.org/ds001787/{sub}/{ses}/eeg/{sub}_{ses}_task-meditation"
            l_bdf = TMP_DIR / f"ds001787_{sub}_{ses}.bdf"
            l_evt = TMP_DIR / f"ds001787_{sub}_{ses}_events.tsv"
            tmp_files = [l_bdf, l_evt]
            if download_file(s3_base + "_eeg.bdf", l_bdf, retries=2, timeout=90) and download_file(
                s3_base + "_events.tsv", l_evt, retries=2, timeout=30
            ):
                bdf_path, events_path = l_bdf, l_evt

        if bdf_path is not None and events_path is not None:
            try:
                evt_df = pd.read_csv(events_path, sep="\t")
                stim_df = evt_df[evt_df["trial_type"].astype(str).str.strip() == "stimulus"].reset_index(drop=True)
                raw = mne.io.read_raw_bdf(bdf_path, preload=True, verbose=False)
                data_uV = preprocess_raw_to_canonical_uV(raw)
                if data_uV is not None and len(stim_df) > 0:
                    med_epochs = []
                    mw_epochs = []
                    for _, prow in grp_df.iterrows():
                        probe_idx = int(prow["probe"]) - 1  # 1-indexed probe number -> 0-indexed stimulus
                        if probe_idx < 0 or probe_idx >= len(stim_df):
                            continue
                        onset_sec = float(stim_df.loc[probe_idx, "onset"])
                        end_samp = int(round(onset_sec * FS))
                        start_samp = end_samp - 2 * EPOCH_SAMPLES  # 10s pre-probe -> two 5s epochs
                        if start_samp < 0 or end_samp > data_uV.shape[1]:
                            continue
                        state_str = str(prow["state"]).strip().lower()
                        state_label = 1 if state_str == "meditating" else 0
                        for w in range(2):
                            seg = data_uV[:, start_samp + w * EPOCH_SAMPLES : start_samp + (w + 1) * EPOCH_SAMPLES]
                            if not np.all(np.isfinite(seg)):
                                continue
                            p2p = np.max(seg, axis=1) - np.min(seg, axis=1)
                            stds = np.std(seg, axis=1)
                            if np.max(p2p) > 350.0 or np.min(stds) < 0.2:
                                continue
                            if state_label == 1:
                                med_epochs.append(seg)
                            else:
                                mw_epochs.append(seg)
                    if med_epochs:
                        records.append({
                            "subject_id": f"ds001787_{sub}",
                            "source": "ds001787",
                            "group_raw": "expert" if trait == 1 else "novice",
                            "task_raw": "meditating",
                            "state": 1,
                            "trait": trait,
                            "epochs": np.stack(med_epochs, axis=0),
                        })
                    if mw_epochs:
                        records.append({
                            "subject_id": f"ds001787_{sub}",
                            "source": "ds001787",
                            "group_raw": "expert" if trait == 1 else "novice",
                            "task_raw": "mind_wandering",
                            "state": 0,
                            "trait": trait,
                            "epochs": np.stack(mw_epochs, axis=0),
                        })
            except Exception as exc:
                print(f"  [WARN] ds001787 {sub}/{ses}: {exc}")

        for tf in tmp_files:
            if tf.exists():
                tf.unlink()

    ep_tot = sum(len(r["epochs"]) for r in records)
    subj_tot = len({r["subject_id"] for r in records})
    print(f"  [ds001787] Collected subjects={subj_tot} | epochs={ep_tot}")
    return records


def pack_records(records: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    if not records:
        raise RuntimeError("No records to pack!")
    X_list, ys_list, yt_list, y4_list, sub_list, src_list = [], [], [], [], [], []
    for r in records:
        ep = r["epochs"]
        n = len(ep)
        s = int(r["state"])
        t = int(r["trait"])
        c4 = t * 2 + s  # 0=REST_NOVICE, 1=MED_NOVICE, 2=REST_EXPERT, 3=MED_EXPERT
        X_list.append(ep)
        ys_list.append(np.full(n, s, dtype=np.int64))
        yt_list.append(np.full(n, t, dtype=np.int64))
        y4_list.append(np.full(n, c4, dtype=np.int64))
        sub_list.extend([r["subject_id"]] * n)
        src_list.extend([r["source"]] * n)

    X = np.concatenate(X_list, axis=0).astype(np.float32)
    X_feat, X_topo = batch_extract_features(X)
    return {
        "X": X.astype(np.float16),
        "X_feat": X_feat.astype(np.float32),
        "X_topo": X_topo.astype(np.float32),
        "y_state": np.concatenate(ys_list),
        "y_trait": np.concatenate(yt_list),
        "y_4class": np.concatenate(y4_list),
        "subject_id": np.array(sub_list),
        "source": np.array(src_list),
    }


def build_client_test_vault(
    held_out: dict[str, np.ndarray],
    external: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    """Export 16 real unseen EEG samples (12 held-out + 4 external ds001787) for the web app."""
    vault: list[dict[str, Any]] = []
    class_names = ["REST_NOVICE", "MED_NOVICE", "REST_EXPERT", "MED_EXPERT"]

    # 3 samples per class from held_out_test (preferring distinct subjects)
    for c in range(4):
        idx_c = np.where(held_out["y_4class"] == c)[0]
        if len(idx_c) == 0:
            continue
        seen_subs = set()
        chosen = []
        for idx in idx_c:
            sub = str(held_out["subject_id"][idx])
            if sub not in seen_subs:
                chosen.append(idx)
                seen_subs.add(sub)
            if len(chosen) == 3:
                break
        while len(chosen) < 3 and len(idx_c) > len(chosen):
            for idx in idx_c:
                if idx not in chosen:
                    chosen.append(idx)
                    break
        for k, idx in enumerate(chosen):
            sig_full = held_out["X"][idx].astype(np.float32)  # [32, 1250]
            vault.append({
                "id": f"heldout_{class_names[c].lower()}_{k+1}",
                "tier": "Sealed Held-Out Subject",
                "source": str(held_out["source"][idx]),
                "subject_id": str(held_out["subject_id"][idx]),
                "true_state": int(held_out["y_state"][idx]),
                "true_trait": int(held_out["y_trait"][idx]),
                "true_4class": int(held_out["y_4class"][idx]),
                "true_label_name": class_names[int(held_out["y_4class"][idx])],
                "signal_250hz_uV": np.round(sig_full, 2).tolist(),
                "features_88": np.round(held_out["X_feat"][idx], 5).tolist(),
                "topo_32x5": np.round(held_out["X_topo"][idx], 5).tolist(),
            })

    # 1 sample per class from external ds001787
    for c in range(4):
        idx_c = np.where(external["y_4class"] == c)[0]
        if len(idx_c) == 0:
            continue
        idx = int(idx_c[len(idx_c) // 2])
        sig_full = external["X"][idx].astype(np.float32)
        vault.append({
            "id": f"ext_ds001787_{class_names[c].lower()}",
            "tier": "External Cohort (ds001787)",
            "source": "ds001787",
            "subject_id": str(external["subject_id"][idx]),
            "true_state": int(external["y_state"][idx]),
            "true_trait": int(external["y_trait"][idx]),
            "true_4class": int(external["y_4class"][idx]),
            "true_label_name": class_names[int(external["y_4class"][idx])],
            "signal_250hz_uV": np.round(sig_full, 2).tolist(),
            "features_88": np.round(external["X_feat"][idx], 5).tolist(),
            "topo_32x5": np.round(external["X_topo"][idx], 5).tolist(),
        })
    return vault


def summarize_split(name: str, data: dict[str, np.ndarray]) -> dict[str, Any]:
    subs = sorted(set(str(s) for s in data["subject_id"]))
    c4_counts = {str(i): int(np.sum(data["y_4class"] == i)) for i in range(4)}
    src_counts = {}
    for s in set(str(x) for x in data["source"]):
        src_counts[s] = int(np.sum(data["source"] == s))
    return {
        "name": name,
        "n_epochs": int(len(data["X"])),
        "n_subjects": len(subs),
        "subjects": subs,
        "class_4_counts": c4_counts,
        "state_counts": {"rest": int(np.sum(data["y_state"] == 0)), "meditation": int(np.sum(data["y_state"] == 1))},
        "trait_counts": {"novice": int(np.sum(data["y_trait"] == 0)), "trained": int(np.sum(data["y_trait"] == 1))},
        "source_epoch_counts": src_counts,
    }


def main() -> None:
    t_start = time.time()
    rec_3969 = collect_ds003969(time_budget_sec=2100.0)
    rec_3816 = collect_ds003816()
    rec_1787 = collect_ds001787_external()

    pool_records = rec_3969 + rec_3816
    if not pool_records or not rec_1787:
        raise RuntimeError(f"Insufficient records: pool={len(pool_records)}, ext={len(rec_1787)}")

    # Subject-level stratified split (80% train_val, 20% held_out_test)
    subj_meta: dict[str, tuple[str, int]] = {}
    for r in pool_records:
        subj_meta[r["subject_id"]] = (r["source"], r["trait"])

    subj_ids = sorted(subj_meta.keys())
    strat_labels = [f"{subj_meta[s][0]}_{subj_meta[s][1]}" for s in subj_ids]

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    train_idx, test_idx = next(splitter.split(subj_ids, strat_labels))
    train_subs = set(subj_ids[i] for i in train_idx)
    test_subs = set(subj_ids[i] for i in test_idx)
    assert train_subs.isdisjoint(test_subs), "Subject overlap detected!"

    train_recs = [r for r in pool_records if r["subject_id"] in train_subs]
    test_recs = [r for r in pool_records if r["subject_id"] in test_subs]

    print("\nPacking & extracting 88 neurophysiological features...")
    train_data = pack_records(train_recs)
    test_data = pack_records(test_recs)
    ext_data = pack_records(rec_1787)

    np.savez_compressed(WORK_DIR / "train_val_epochs.npz", **train_data)
    np.savez_compressed(WORK_DIR / "held_out_test_epochs.npz", **test_data)
    np.savez_compressed(WORK_DIR / "external_ds001787_epochs.npz", **ext_data)

    vault = build_client_test_vault(test_data, ext_data)
    (WORK_DIR / "client_test_vault.json").write_text(json.dumps(vault), encoding="utf-8")

    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t_start, 2),
        "fs": FS,
        "epoch_sec": EPOCH_SEC,
        "epoch_samples": EPOCH_SAMPLES,
        "channels": CANONICAL_32,
        "feature_names": FEATURE_NAMES,
        "class_4_names": ["REST_NOVICE", "MED_NOVICE", "REST_EXPERT", "MED_EXPERT"],
        "splits": {
            "train_val": summarize_split("train_val", train_data),
            "held_out_test": summarize_split("held_out_test", test_data),
            "external_ds001787": summarize_split("external_ds001787", ext_data),
        },
        "client_vault_count": len(vault),
    }
    (WORK_DIR / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== DATASET BUILD COMPLETE ===")
    print(json.dumps(manifest["splits"], indent=2))


if __name__ == "__main__":
    main()
