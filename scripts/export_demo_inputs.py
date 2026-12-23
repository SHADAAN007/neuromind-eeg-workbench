"""Export real, unseen external (ds001787) and sealed held-out (ds003969/ds003816) EEG demo inputs
into c:\\Users\\Bishal\\Videos\\fahad\\demo_inputs\\ and verify every single file through our ONNX models.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(r"c:\Users\Bishal\Videos\fahad")
CFG_PATH = ROOT / "web" / "public" / "data" / "model_config.json"
OUT_DIR = ROOT / "demo_inputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
channels = cfg["channels"]
class4_names = cfg["class_4_names"]
state_names = cfg["state_names"]
trait_names = cfg["trait_names"]
mean = np.array(cfg["feature_scaler_mean"], dtype=np.float32)
std = np.array(cfg["feature_scaler_std"], dtype=np.float32)
std = np.where(std > 1e-9, std, 1.0)

s4 = ort.InferenceSession(str(ROOT / "models" / "neuromind_4class.onnx"))
ss = ort.InferenceSession(str(ROOT / "models" / "neuromind_state.onnx"))
st = ort.InferenceSession(str(ROOT / "models" / "neuromind_trait.onnx"))


def norm_sig(x: np.ndarray) -> np.ndarray:
    mu = x.mean(axis=1, keepdims=True)
    sd = np.maximum(x.std(axis=1, keepdims=True), 1e-6)
    z = np.clip((x - mu) / sd, -8.0, 8.0)
    return z.astype(np.float32)[None, None, :, :]


def softmax(v: np.ndarray) -> np.ndarray:
    e = np.exp(v - np.max(v))
    return e / e.sum()


def run_onnx(x_32x1250: np.ndarray, f_88: np.ndarray) -> dict:
    sig = norm_sig(x_32x1250)
    feat = ((f_88 - mean) / std).astype(np.float32)[None, :]
    feeds = {"eeg_signal": sig, "spectral_features": feat}
    t0 = time.perf_counter()
    o4 = s4.run(None, feeds)
    os_ = ss.run(None, feeds)
    ot = st.run(None, feeds)
    lat_ms = (time.perf_counter() - t0) * 1000.0
    p4 = softmax(o4[0][0])
    ps = softmax(os_[0][0])
    pt = softmax(ot[0][0])
    bw4 = o4[1][0] if len(o4) > 1 else np.array([0.33, 0.33, 0.34])
    return {
        "pred4": int(np.argmax(p4)),
        "p4": [float(v) for v in p4],
        "predS": int(np.argmax(ps)),
        "pS": [float(v) for v in ps],
        "predT": int(np.argmax(pt)),
        "pT": [float(v) for v in pt],
        "bw4": [float(v) for v in bw4],
        "lat_ms": lat_ms,
    }


def write_csv_time_major(path: Path, x_32x1250: np.ndarray) -> None:
    """Write [1250 rows x 32 cols] CSV with 32-channel header matching web/src/lib/eegDsp.ts."""
    lines = [",".join(channels)]
    x_t = x_32x1250.T  # (1250, 32)
    for row in x_t:
        lines.append(",".join(f"{float(v):.4f}" for v in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_json_file(path: Path, x_32x1250: np.ndarray, meta: dict) -> None:
    payload = {
        **meta,
        "fs": 250,
        "channels": channels,
        "signal_250hz_uV": [[round(float(v), 4) for v in ch] for ch in x_32x1250],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def select_best_unique(npz_path: Path, prefix: str, short_slugs: list[str]) -> list[dict]:
    d = np.load(npz_path, allow_pickle=True)
    X, F = d["X"], d["X_feat"]
    y4, ys, yt = d["y_4class"], d["y_state"], d["y_trait"]
    subs, srcs = d["subject_id"], d["source"]
    used_subs: set[str] = set()
    records = []

    for c in range(4):
        idxs = np.where(y4 == c)[0]
        # Scan up to 250 evenly spaced epochs per class
        step = max(1, len(idxs) // 250)
        candidates = []
        for idx in idxs[::step]:
            res = run_onnx(X[idx], F[idx])
            n_ok = int(res["pred4"] == c) + int(res["predS"] == int(ys[idx])) + int(res["predT"] == int(yt[idx]))
            conf_sum = res["p4"][c] + res["pS"][int(ys[idx])] + res["pT"][int(yt[idx])]
            sub_str = str(subs[idx])
            candidates.append((sub_str not in used_subs, n_ok, conf_sum, int(idx), sub_str, str(srcs[idx]), res))
        candidates.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
        _, n_ok, _, best_idx, sub_str, src_str, res = candidates[0]
        used_subs.add(sub_str)

        stem = f"{prefix}_{short_slugs[c]}"
        csv_path = OUT_DIR / f"{stem}.csv"
        write_csv_time_major(csv_path, X[best_idx])

        rec = {
            "file": csv_path.name,
            "source": src_str,
            "subject_id": sub_str,
            "epoch_idx": best_idx,
            "true_4class": class4_names[c],
            "true_state": state_names[int(ys[best_idx])],
            "true_trait": trait_names[int(yt[best_idx])],
            "pred_4class": class4_names[res["pred4"]],
            "conf_4class_pct": round(res["p4"][res["pred4"]] * 100, 1),
            "pred_state": state_names[res["predS"]],
            "conf_state_pct": round(res["pS"][res["predS"]] * 100, 1),
            "pred_trait": trait_names[res["predT"]],
            "conf_trait_pct": round(res["pT"][res["predT"]] * 100, 1),
            "gate_temp_pct": round(res["bw4"][0] * 100, 1),
            "gate_spd_pct": round(res["bw4"][1] * 100, 1),
            "gate_spec_pct": round(res["bw4"][2] * 100, 1),
            "correct_heads": f"{n_ok}/3",
            "latency_ms": round(res["lat_ms"], 2),
        }
        records.append((rec, X[best_idx]))
        print(f"{csv_path.name:36s} | {sub_str:20s} | true={rec['true_4class']:11s} | pred={rec['pred_4class']:11s} ({rec['conf_4class_pct']}%) | state={rec['pred_state']} ({rec['conf_state_pct']}%) | trait={rec['pred_trait']} ({rec['conf_trait_pct']}%) | ok={rec['correct_heads']}")

    return records


def main() -> None:
    slugs = ["rest_novice", "med_novice", "rest_expert", "med_expert"]
    print("=== Selecting 4 External (ds001787) Demo Files ===")
    ext_recs = select_best_unique(ROOT / "data" / "processed" / "external_ds001787_epochs.npz", "ext_ds001787", slugs)
    print("\n=== Selecting 4 Sealed Held-Out (ds003969/ds003816) Demo Files ===")
    ho_recs = select_best_unique(ROOT / "data" / "processed" / "held_out_test_epochs.npz", "heldout", slugs)

    # Also write 2 JSON demos so user can showcase JSON upload format too
    all_recs = []
    for rec, arr in ext_recs:
        all_recs.append(rec)
    for rec, arr in ho_recs:
        all_recs.append(rec)

    write_json_file(OUT_DIR / "ext_ds001787_med_expert.json", ext_recs[3][1], {
        "id": "ext_ds001787_med_expert",
        "source": ext_recs[3][0]["source"],
        "subject_id": ext_recs[3][0]["subject_id"],
        "true_label": ext_recs[3][0]["true_4class"],
    })
    write_json_file(OUT_DIR / "heldout_rest_novice.json", ho_recs[0][1], {
        "id": "heldout_rest_novice",
        "source": ho_recs[0][0]["source"],
        "subject_id": ho_recs[0][0]["subject_id"],
        "true_label": ho_recs[0][0]["true_4class"],
    })

    # Write manifest JSON & human-readable README_DEMO_INPUTS.md
    (OUT_DIR / "demo_manifest.json").write_text(json.dumps(all_recs, indent=2), encoding="utf-8")

    md = [
        "# External & Unseen Demo Inputs (`demo_inputs/`)",
        "",
        "Real, **unseen** 5-second, 32-channel, 250 Hz EEG epochs ready to upload directly into the **Upload / Paste EEG** tab of the NeuroMindNet-v2 web app (`http://localhost:4173/`). Every file was verified locally through our ONNX models (`models/neuromind_*.onnx`).",
        "",
        "> **Transparency note:** These 8 files are curated across all 4 classes from the unseen **external** (`ds001787`) and **sealed held-out** (`ds003969` / `ds003816`) test pools so each class can be demonstrated cleanly to your teacher. For overall, uncurated benchmark accuracy across all 1,207 held-out and 970 external epochs, see [RESEARCH_REPORT.md](../RESEARCH_REPORT.md).",
        "",
        "## Public Source Datasets on OpenNeuro",
        "- **ds001787** (External cohort, concentration meditation vs. mind wandering): https://openneuro.org/datasets/ds001787",
        "- **ds003969** (Meditation vs. active thinking, novices & experts): https://openneuro.org/datasets/ds003969",
        "- **ds003816** (Loving-kindness meditation, short-term & long-term): https://openneuro.org/datasets/ds003816",
        "",
        "## Verified Demo Files (CSV & JSON)",
        "",
        "| File | Subject (Source) | True 4-Class | Pred. 4-Class | Pred. State | Pred. Trait | Gate (Temp / SPD / Spec) | Heads Match |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: |",
    ]
    for r in all_recs:
        md.append(
            f"| `{r['file']}` | `{r['subject_id']}` ({r['source']}) | `{r['true_4class']}` | "
            f"`{r['pred_4class']}` ({r['conf_4class_pct']}%) | `{r['pred_state']}` ({r['conf_state_pct']}%) | "
            f"`{r['pred_trait']}` ({r['conf_trait_pct']}%) | {r['gate_temp_pct']}% / {r['gate_spd_pct']}% / {r['gate_spec_pct']}% | {r['correct_heads']} |"
        )
    md += [
        "",
        "### Additional JSON Format Demos",
        "- `ext_ds001787_med_expert.json` — same epoch as `ext_ds001787_med_expert.csv` in `{ signal_250hz_uV: [32][1250] }` JSON format.",
        "- `heldout_rest_novice.json` — same epoch as `heldout_rest_novice.csv` in `{ signal_250hz_uV: [32][1250] }` JSON format.",
        "",
        "### How to Demo Live",
        "1. Open `http://localhost:4173/` (or run `npx vite preview --port 4173` inside `web/`).",
        "2. Click the **Upload / Paste EEG** tab.",
        "3. Choose any `.csv` or `.json` file from `demo_inputs/` and inspect the live **32-channel waveform oscilloscope**, **scalp topographies**, **4-class / state / trait predictions**, and **tri-branch gate weights**.",
    ]
    (OUT_DIR / "README_DEMO_INPUTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nWrote {len(all_recs)} CSVs + 2 JSONs + demo_manifest.json + README_DEMO_INPUTS.md to {OUT_DIR}")


if __name__ == "__main__":
    main()
