"""Local Multi-Source EEG Dataset Builder & Kaggle Dataset Packager.

Aggregates, harmonizes, and preprocesses 3 independent public meditation EEG datasets:
1. OpenNeuro ds003969 (Delorme & Braboszcz, PLOS ONE 2017):
   Streamed from S3 via exact BDF HTTP Range requests (first 185s per recording = ~45 MB),
   balanced across ctr (novice/control) and vip/htr/sny (trained meditators).
2. OpenNeuro ds003816 (Loving-Kindness Meditation):
   Loaded from local Kaggle download (scratch/ds003816) + S3 fallback for extra lt subjects.
3. OpenNeuro ds001787 (Brandmeyer & Delorme, 2018):
   Loaded from local Kaggle download (scratch/ds001787) — KEPT 100% SEALED AS EXTERNAL COHORT.

Outputs to data/processed/:
- train_val_epochs.npz, held_out_test_epochs.npz, external_ds001787_epochs.npz
- dataset_manifest.json, client_test_vault.json, dataset-metadata.json
"""

from __future__ import annotations

import concurrent.futures
import json
import shutil
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.model_selection import StratifiedShuffleSplit

mne.set_log_level("WARNING")
_TRAPEZOID = getattr(np, "trapezoid", getattr(np, "trapz", None))

ROOT_DIR = Path(__file__).resolve().parent.parent
SCRATCH_DIR = ROOT_DIR / "scratch"
OUT_DIR = ROOT_DIR / "data" / "processed"
TMP_DIR = SCRATCH_DIR / "tmp_stream"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR.mkdir(parents=True, exist_ok=True)

FS = 250
EPOCH_SEC = 5
EPOCH_SAMPLES = FS * EPOCH_SEC  # 1250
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
assert len(FEATURE_NAMES) == 88


def http_get_bytes(url: str, start: int | None = None, end: int | None = None, timeout: int = 120, retries: int = 3) -> bytes | None:
    for attempt in range(retries):
        try:
            headers = {"User-Agent": "NeuroMind-EEG/1.0"}
            if start is not None and end is not None:
                headers["Range"] = f"bytes={start}-{end}"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            if attempt == retries - 1:
                print(f"  [WARN] HTTP failed {url}: {exc}")
                return None
            time.sleep(1.2 * (attempt + 1))
    return None


def download_bdf_prefix(url: str, dest: Path, target_seconds: float = 185.0) -> bool:
    """Fetch only the first `target_seconds` of a BioSemi BDF via HTTP Range & patch n_records."""
    hdr0 = http_get_bytes(url, 0, 255, timeout=30)
    if not hdr0 or len(hdr0) < 256:
        return False
    try:
        n_hdr_bytes = int(hdr0[184:192].decode("ascii").strip())
        n_records = int(hdr0[236:244].decode("ascii").strip())
        rec_dur = float(hdr0[244:252].decode("ascii").strip())
        n_ch = int(hdr0[252:256].decode("ascii").strip())
    except Exception:
        return False

    hdr_full = http_get_bytes(url, 0, n_hdr_bytes - 1, timeout=45)
    if not hdr_full or len(hdr_full) < n_hdr_bytes:
        return False

    # Parse samples_per_rec (8 ASCII bytes per channel starting at 256 + 216*n_ch)
    off = 256 + 216 * n_ch
    try:
        spr = [int(hdr_full[off + 8 * i : off + 8 * (i + 1)].decode("ascii").strip()) for i in range(n_ch)]
    except Exception:
        return False

    bytes_per_rec = sum(spr) * 3
    keep_rec = min(n_records, max(1, int(round(target_seconds / max(rec_dur, 1e-6)))))
    payload_bytes = keep_rec * bytes_per_rec

    data_chunk = http_get_bytes(url, n_hdr_bytes, n_hdr_bytes + payload_bytes - 1, timeout=180)
    if not data_chunk or len(data_chunk) < payload_bytes:
        return False

    patched_hdr = bytearray(hdr_full)
    patched_hdr[236:244] = f"{keep_rec:<8d}".encode("ascii")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as f:
        f.write(patched_hdr)
        f.write(data_chunk[:payload_bytes])
    return True


def preprocess_raw_to_canonical_uV(raw: mne.io.BaseRaw, target_sfreq: int = FS) -> np.ndarray | None:
    ch_names_upper = {ch.upper(): ch for ch in raw.ch_names}
    avail_canon = [c for c in CANONICAL_32 if c in raw.ch_names or c.upper() in ch_names_upper]
    missing = [c for c in CANONICAL_32 if c not in avail_canon]
    if len(missing) > 4:
        return None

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

    data_uV = raw.get_data() * 1e6
    return filter_and_car_uV(data_uV, raw.info, target_sfreq)


def filter_and_car_uV(data_uV: np.ndarray, info: mne.Info | None = None, target_sfreq: int = FS) -> np.ndarray | None:
    med_std = float(np.median(np.std(data_uV, axis=1)))
    if not np.isfinite(med_std) or med_std < 0.05 or med_std > 5e4:
        return None

    sos_bp = signal.butter(4, [1.0, 45.0], btype="bandpass", fs=target_sfreq, output="sos")
    data_uV = signal.sosfiltfilt(sos_bp, data_uV, axis=1)
    for freq in (50.0, 100.0):
        if freq < target_sfreq / 2.0 - 1.0:
            b_n, a_n = signal.iirnotch(freq, Q=30.0, fs=target_sfreq)
            data_uV = signal.filtfilt(b_n, a_n, data_uV, axis=1)

    ch_stds = np.std(data_uV, axis=1)
    med_s = float(np.median(ch_stds)) + 1e-6
    bad_idx = [i for i, s in enumerate(ch_stds) if (s < 0.1 or s > max(350.0, 12.0 * med_s))]
    if 0 < len(bad_idx) <= 4:
        if info is None:
            info = mne.create_info(ch_names=CANONICAL_32, sfreq=target_sfreq, ch_types="eeg")
        temp_raw = mne.io.RawArray(data_uV * 1e-6, info, verbose=False)
        temp_raw.set_montage("standard_1020", on_missing="ignore", verbose=False)
        temp_raw.info["bads"] = [CANONICAL_32[i] for i in bad_idx]
        temp_raw.interpolate_bads(reset_bads=True, verbose=False)
        data_uV = temp_raw.get_data() * 1e6
    elif len(bad_idx) > 4:
        return None

    data_uV = data_uV - np.mean(data_uV, axis=0, keepdims=True)
    return data_uV.astype(np.float32)


def extract_clean_epochs(data_uV: np.ndarray, max_epochs: int = 34, skip_start_sec: float = 4.0) -> np.ndarray:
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
        idx = np.linspace(0, len(arr) - 1, max_epochs, dtype=int)
        arr = arr[idx]
    return arr


def compute_epoch_features_and_psd(epoch_uV: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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
    for reg in REGION_ORDER:
        r_idx = [CH_TO_IDX[c] for c in REGIONS[reg]]
        reg_abs = np.mean(ch_band_abs[r_idx], axis=0)
        reg_rel = np.mean(ch_band_rel[r_idx], axis=0)
        for b_idx in range(5):
            feats.append(float(np.log10(reg_abs[b_idx] + 1e-9)))
        for b_idx in range(5):
            feats.append(float(reg_rel[b_idx]))

    band_idx_map = {b: i for i, b in enumerate(BAND_ORDER)}
    for reg in RATIO_REGION_ORDER:
        r_idx = [CH_TO_IDX[c] for c in RATIO_REGIONS[reg]]
        reg_abs = np.mean(ch_band_abs[r_idx], axis=0)
        for num, den in RATIO_PAIRS:
            val = np.log10((reg_abs[band_idx_map[num]] + 1e-9) / (reg_abs[band_idx_map[den]] + 1e-9))
            feats.append(float(val))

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

    var0 = np.var(epoch_uV, axis=1) + 1e-9
    d1 = np.diff(epoch_uV, axis=1)
    var1 = np.var(d1, axis=1) + 1e-9
    d2 = np.diff(d1, axis=1)
    var2 = np.var(d2, axis=1) + 1e-9
    mob = np.sqrt(var1 / var0)
    comp = np.sqrt(var2 / var1) / (mob + 1e-9)
    hjorth_mobility = float(np.mean(mob))
    hjorth_complexity = float(np.mean(comp))

    f_sig = np.mean(epoch_uV[[CH_TO_IDX[c] for c in REGIONS["frontal"]]], axis=0)
    o_sig = np.mean(epoch_uV[post_idx], axis=0)
    f_coh, coh_vals = signal.coherence(f_sig, o_sig, fs=FS, window="hann", nperseg=512, noverlap=256, nfft=512)
    coh_alpha = float(np.mean(coh_vals[(f_coh >= 8.0) & (f_coh <= 12.0)]))

    feats.extend([
        faa, fmt_rel, post_alpha_rel, post_alpha_peak_hz,
        spec_entropy, hjorth_mobility, hjorth_complexity, coh_alpha,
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


def collect_ds003969(time_budget_sec: float = 1100.0) -> list[dict[str, Any]]:
    print("\n=== [1/3] Collecting OpenNeuro ds003969 (via HTTP Range BDF prefix) ===")
    t0 = time.time()
    part_bytes = http_get_bytes("https://s3.amazonaws.com/openneuro.org/ds003969/participants.tsv", timeout=20)
    if not part_bytes:
        raise RuntimeError("Could not download ds003969 participants.tsv")
    part_path = TMP_DIR / "ds003969_participants.tsv"
    part_path.write_bytes(part_bytes)
    df = pd.read_csv(part_path, sep="\t")

    # Select balanced cohort: all 31 ctr + 11 vip + 11 htr + 11 sny = 64 subjects (plus extra if time)
    ctr = df[df["group"] == "ctr"].to_dict("records")
    vip = df[df["group"] == "vip"].head(12).to_dict("records")
    htr = df[df["group"] == "htr"].head(12).to_dict("records")
    sny = df[df["group"] == "sny"].head(12).to_dict("records")
    tm = df[df["group"] == "tm"].to_dict("records")
    exp = []
    for i in range(max(len(vip), len(htr), len(sny), len(tm))):
        for grp_list in (vip, htr, sny, tm):
            if i < len(grp_list):
                exp.append(grp_list[i])

    ordered = []
    for i in range(max(len(ctr), len(exp))):
        if i < len(ctr):
            ordered.append(ctr[i])
        if i < len(exp):
            ordered.append(exp[i])

    print(f"  Planned ds003969 subjects: {len(ordered)} (ctr={len(ctr)}, trained={len(exp)})")
    records: list[dict[str, Any]] = []

    def process_subject(row: dict[str, Any]) -> list[dict[str, Any]]:
        if time.time() - t0 > time_budget_sec:
            return []
        sub = str(row["participant_id"]).strip()
        grp = str(row["group"]).strip().lower()
        trait = 0 if grp == "ctr" else 1
        sub_recs = []

        for task, state, cap in [("med1breath", 1, 34), ("think1", 0, 34)]:
            fname = f"{sub}_task-{task}_eeg.bdf"
            url = f"https://s3.amazonaws.com/openneuro.org/ds003969/{sub}/eeg/{fname}"
            local_bdf = TMP_DIR / f"ds003969_{fname}"
            try:
                if not download_bdf_prefix(url, local_bdf, target_seconds=185.0):
                    continue
                raw = mne.io.read_raw_bdf(local_bdf, preload=True, verbose=False)
                data_uV = preprocess_raw_to_canonical_uV(raw)
                if data_uV is not None:
                    epochs = extract_clean_epochs(data_uV, max_epochs=cap, skip_start_sec=4.0)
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
                print(f"  [WARN] {sub}/{task}: {exc}")
            finally:
                if local_bdf.exists():
                    local_bdf.unlink()
        return sub_recs

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(process_subject, r) for r in ordered]
        done_cnt = 0
        for fut in concurrent.futures.as_completed(futs):
            done_cnt += 1
            records.extend(fut.result())
            if done_cnt % 8 == 0 or done_cnt == len(ordered):
                ep_tot = sum(len(r["epochs"]) for r in records)
                subj_tot = len({r["subject_id"] for r in records})
                print(f"  [ds003969] {done_cnt}/{len(ordered)} done | subjects={subj_tot} | epochs={ep_tot} | {time.time()-t0:.1f}s")

    return records


def collect_ds003816() -> list[dict[str, Any]]:
    print("\n=== [2/3] Collecting OpenNeuro ds003816 (Local Kaggle + S3 extra lt) ===")
    local_root = SCRATCH_DIR / "ds003816" / "raw"
    records: list[dict[str, Any]] = []
    seen_sub_task = set()
    task_map = [("PreResting", 0, 24), ("PostResting", 0, 24), ("LKMSelf", 1, 24), ("LKMOther", 1, 24)]

    # 1. Process all local subjects from scratch/ds003816/raw
    if local_root.exists():
        local_subs = sorted([d.name for d in local_root.iterdir() if d.is_dir()])
        print(f"  Local ds003816 subjects: {len(local_subs)}")
        for sub in local_subs:
            trait = 1 if "lt" in sub.lower() else 0
            for task, state, cap in task_map:
                vhdr = local_root / sub / "ses-01" / "eeg" / f"{sub}_ses-01_task-{task}_eeg.vhdr"
                if not vhdr.exists():
                    continue
                try:
                    raw = mne.io.read_raw_brainvision(vhdr, preload=True, verbose=False)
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
                            seen_sub_task.add((sub, task))
                except Exception as exc:
                    print(f"  [WARN] local ds003816 {sub}/{task}: {exc}")

    # 2. Fetch additional lt (long-term) subjects from S3 to balance st vs lt in ds003816
    xml_bytes = http_get_bytes("https://s3.amazonaws.com/openneuro.org/?list-type=2&prefix=ds003816/&delimiter=/&max-keys=100", timeout=20)
    if xml_bytes:
        root = ET.fromstring(xml_bytes)
        ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
        s3_lt_subs = [
            p.find("s3:Prefix", ns).text.split("/")[1]
            for p in root.findall("s3:CommonPrefixes", ns)
            if "lt" in p.find("s3:Prefix", ns).text.lower()
        ]
        print(f"  S3 lt subjects discovered: {len(s3_lt_subs)}")
        for sub in s3_lt_subs:
            for task, state, cap in task_map:
                if (sub, task) in seen_sub_task:
                    continue
                base_url = f"https://s3.amazonaws.com/openneuro.org/ds003816/{sub}/ses-01/eeg/{sub}_ses-01_task-{task}_eeg"
                local_base = TMP_DIR / f"ds003816_{sub}_{task}"
                b_vhdr = http_get_bytes(base_url + ".vhdr", timeout=20, retries=1)
                b_vmrk = http_get_bytes(base_url + ".vmrk", timeout=20, retries=1)
                b_eeg = http_get_bytes(base_url + ".eeg", timeout=60, retries=1)
                tmp_paths = [Path(str(local_base) + ext) for ext in (".vhdr", ".vmrk", ".eeg")]
                try:
                    if b_vhdr and b_vmrk and b_eeg:
                        orig_prefix = f"{sub}_ses-01_task-{task}_eeg"
                        vhdr_txt = b_vhdr.decode("utf-8", errors="replace").replace(orig_prefix + ".eeg", local_base.name + ".eeg").replace(orig_prefix + ".vmrk", local_base.name + ".vmrk")
                        vmrk_txt = b_vmrk.decode("utf-8", errors="replace").replace(orig_prefix + ".eeg", local_base.name + ".eeg")
                        tmp_paths[0].write_text(vhdr_txt, encoding="utf-8")
                        tmp_paths[1].write_text(vmrk_txt, encoding="utf-8")
                        tmp_paths[2].write_bytes(b_eeg)
                        raw = mne.io.read_raw_brainvision(tmp_paths[0], preload=True, verbose=False)
                        data_uV = preprocess_raw_to_canonical_uV(raw)
                        if data_uV is not None:
                            epochs = extract_clean_epochs(data_uV, max_epochs=cap, skip_start_sec=3.0)
                            if len(epochs) >= 3:
                                records.append({
                                    "subject_id": f"ds003816_{sub}",
                                    "source": "ds003816",
                                    "group_raw": "lt",
                                    "task_raw": task,
                                    "state": state,
                                    "trait": 1,
                                    "epochs": epochs,
                                })
                except Exception as exc:
                    print(f"  [WARN] S3 ds003816 {sub}/{task}: {exc}")
                finally:
                    for tp in tmp_paths:
                        if tp.exists():
                            tp.unlink()

    ep_tot = sum(len(r["epochs"]) for r in records)
    subj_tot = len({r["subject_id"] for r in records})
    print(f"  [ds003816] Collected subjects={subj_tot} | epochs={ep_tot}")
    return records


def collect_ds001787_external() -> list[dict[str, Any]]:
    print("\n=== [3/3] Collecting OpenNeuro ds001787 (External Independent Test Cohort) ===")
    base_dir = SCRATCH_DIR / "ds001787"
    labels_df = pd.read_csv(base_dir / "labels.csv")
    ch_df = pd.read_csv(base_dir / "channels.csv")
    npz = np.load(base_dir / "eegnet_pre.npz", allow_pickle=True)
    print(f"  eegnet_pre.npz keys: {npz.files}")

    # Explicitly use 'pre_gamma' (256 Hz, 10s = 2560 samples) so full 1-45 Hz gamma band is intact
    arr_key = "pre_gamma" if "pre_gamma" in npz.files else next(k for k in npz.files if npz[k].ndim >= 3)
    X_raw = npz[arr_key].astype(np.float32)
    print(f"  Raw eegnet_pre[{arr_key}] shape={X_raw.shape}, median_std={np.median(np.std(X_raw, axis=-1)):.4g}")

    # Expect [N, 64, T] or [N, T, 64]
    if X_raw.shape[1] != 64 and X_raw.shape[2] == 64:
        X_raw = np.transpose(X_raw, (0, 2, 1))
    assert X_raw.shape[1] == 64, f"Unexpected shape: {X_raw.shape}"
    assert len(X_raw) == len(labels_df), f"Row mismatch: {len(X_raw)} vs {len(labels_df)}"

    # Map channels to CANONICAL_32
    ch_list = [str(c).strip() for c in ch_df["channel"].tolist()]
    ch_map = {c.upper(): i for i, c in enumerate(ch_list)}
    pick_idx = [ch_map[c.upper()] for c in CANONICAL_32]
    X_32 = X_raw[:, pick_idx, :]  # [N, 32, T]

    # Harmonize amplitude units to microvolts (~10 uV nominal std if pre-normalized/z-scored or in Volts)
    med_std = float(np.median(np.std(X_32, axis=-1)))
    if med_std < 0.05:
        X_32 = X_32 * 1e6
        print(f"  Scaled Volts -> uV (new median_std={np.median(np.std(X_32, axis=-1)):.2f} uV)")
    elif med_std < 2.5:
        X_32 = X_32 * (9.5 / (med_std + 1e-6))
        print(f"  Rescaled z-scored NERV -> nominal uV (new median_std={np.median(np.std(X_32, axis=-1)):.2f} uV)")

    # Resample 10-second windows to 2500 samples @ 250 Hz -> split into two 5s [32, 1250] epochs
    n_orig_t = X_32.shape[-1]
    target_10s = 2 * EPOCH_SAMPLES  # 2500
    if n_orig_t != target_10s:
        X_32 = signal.resample(X_32, target_10s, axis=-1).astype(np.float32)

    records_by_key: dict[tuple[str, int, int], list[np.ndarray]] = {}
    info_32 = mne.create_info(ch_names=CANONICAL_32, sfreq=FS, ch_types="eeg")
    for i, row in labels_df.iterrows():
        sub = f"ds001787_{str(row['subject']).strip()}"
        trait = 1 if str(row["group"]).strip().lower() == "expert" else 0
        state = 1 if str(row["state"]).strip().lower() == "meditating" else 0
        cleaned = filter_and_car_uV(X_32[i], info=info_32, target_sfreq=FS)
        if cleaned is None:
            continue
        for w in range(2):
            seg = cleaned[:, w * EPOCH_SAMPLES : (w + 1) * EPOCH_SAMPLES]
            if not np.all(np.isfinite(seg)):
                continue
            p2p = np.max(seg, axis=1) - np.min(seg, axis=1)
            stds = np.std(seg, axis=1)
            if np.max(p2p) > 350.0 or np.min(stds) < 0.2:
                continue
            records_by_key.setdefault((sub, state, trait), []).append(seg)

    records = []
    for (sub, state, trait), segs in sorted(records_by_key.items()):
        records.append({
            "subject_id": sub,
            "source": "ds001787",
            "group_raw": "expert" if trait == 1 else "novice",
            "task_raw": "meditating" if state == 1 else "mind_wandering",
            "state": state,
            "trait": trait,
            "epochs": np.stack(segs, axis=0),
        })

    ep_tot = sum(len(r["epochs"]) for r in records)
    subj_tot = len({r["subject_id"] for r in records})
    print(f"  [ds001787] Collected subjects={subj_tot} | epochs={ep_tot}")
    return records


def pack_records(records: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    X_list, ys_list, yt_list, y4_list, sub_list, src_list = [], [], [], [], [], []
    for r in records:
        ep = r["epochs"]
        n = len(ep)
        s = int(r["state"])
        t = int(r["trait"])
        c4 = t * 2 + s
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


def build_client_test_vault(held_out: dict[str, np.ndarray], external: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    vault: list[dict[str, Any]] = []
    class_names = ["REST_NOVICE", "MED_NOVICE", "REST_EXPERT", "MED_EXPERT"]
    for c in range(4):
        idx_c = np.where(held_out["y_4class"] == c)[0]
        seen_subs = set()
        chosen = []
        for idx in idx_c:
            sub = str(held_out["subject_id"][idx])
            if sub not in seen_subs:
                chosen.append(int(idx))
                seen_subs.add(sub)
            if len(chosen) == 3:
                break
        while len(chosen) < 3 and len(idx_c) > len(chosen):
            for idx in idx_c:
                if int(idx) not in chosen:
                    chosen.append(int(idx))
                    break
        for k, idx in enumerate(chosen):
            vault.append({
                "id": f"heldout_{class_names[c].lower()}_{k+1}",
                "tier": "Sealed Held-Out Subject",
                "source": str(held_out["source"][idx]),
                "subject_id": str(held_out["subject_id"][idx]),
                "true_state": int(held_out["y_state"][idx]),
                "true_trait": int(held_out["y_trait"][idx]),
                "true_4class": int(held_out["y_4class"][idx]),
                "true_label_name": class_names[int(held_out["y_4class"][idx])],
                "signal_250hz_uV": np.round(held_out["X"][idx].astype(np.float32), 2).tolist(),
                "features_88": np.round(held_out["X_feat"][idx], 5).tolist(),
                "topo_32x5": np.round(held_out["X_topo"][idx], 5).tolist(),
            })

    for c in range(4):
        idx_c = np.where(external["y_4class"] == c)[0]
        if len(idx_c) == 0:
            continue
        idx = int(idx_c[len(idx_c) // 2])
        vault.append({
            "id": f"ext_ds001787_{class_names[c].lower()}",
            "tier": "External Cohort (ds001787)",
            "source": "ds001787",
            "subject_id": str(external["subject_id"][idx]),
            "true_state": int(external["y_state"][idx]),
            "true_trait": int(external["y_trait"][idx]),
            "true_4class": int(external["y_4class"][idx]),
            "true_label_name": class_names[int(external["y_4class"][idx])],
            "signal_250hz_uV": np.round(external["X"][idx].astype(np.float32), 2).tolist(),
            "features_88": np.round(external["X_feat"][idx], 5).tolist(),
            "topo_32x5": np.round(external["X_topo"][idx], 5).tolist(),
        })
    return vault


def summarize_split(name: str, data: dict[str, np.ndarray]) -> dict[str, Any]:
    subs = sorted(set(str(s) for s in data["subject_id"]))
    c4_counts = {str(i): int(np.sum(data["y_4class"] == i)) for i in range(4)}
    src_counts = {s: int(np.sum(data["source"] == s)) for s in sorted(set(str(x) for x in data["source"]))}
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
    rec_3969 = collect_ds003969(time_budget_sec=1100.0)
    rec_3816 = collect_ds003816()
    rec_1787 = collect_ds001787_external()

    pool_records = rec_3969 + rec_3816
    if not pool_records or not rec_1787:
        raise RuntimeError(f"Insufficient records: pool={len(pool_records)}, ext={len(rec_1787)}")

    subj_meta: dict[str, tuple[str, int]] = {}
    for r in pool_records:
        subj_meta[r["subject_id"]] = (r["source"], r["trait"])

    subj_ids = sorted(subj_meta.keys())
    strat_labels = [f"{subj_meta[s][0]}_{subj_meta[s][1]}" for s in subj_ids]
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    train_idx, test_idx = next(splitter.split(subj_ids, strat_labels))
    train_subs = set(subj_ids[i] for i in train_idx)
    test_subs = set(subj_ids[i] for i in test_idx)
    assert train_subs.isdisjoint(test_subs)

    train_recs = [r for r in pool_records if r["subject_id"] in train_subs]
    test_recs = [r for r in pool_records if r["subject_id"] in test_subs]

    print("\nExtracting 88 neurophysiological features and saving compressed NPZ...")
    train_data = pack_records(train_recs)
    test_data = pack_records(test_recs)
    ext_data = pack_records(rec_1787)

    np.savez_compressed(OUT_DIR / "train_val_epochs.npz", **train_data)
    np.savez_compressed(OUT_DIR / "held_out_test_epochs.npz", **test_data)
    np.savez_compressed(OUT_DIR / "external_ds001787_epochs.npz", **ext_data)

    vault = build_client_test_vault(test_data, ext_data)
    (OUT_DIR / "client_test_vault.json").write_text(json.dumps(vault), encoding="utf-8")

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
    (OUT_DIR / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    dataset_meta = {
        "title": "NeuroMind EEG Preprocessed Multi-Source",
        "id": "bishalchowdhury01/neuromind-eeg-preprocessed",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (OUT_DIR / "dataset-metadata.json").write_text(json.dumps(dataset_meta, indent=2), encoding="utf-8")

    print("\n=== LOCAL MULTI-SOURCE BUILD COMPLETE ===")
    print(json.dumps(manifest["splits"], indent=2))
    for p in sorted(OUT_DIR.iterdir()):
        print(f"  {p.name}: {p.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
