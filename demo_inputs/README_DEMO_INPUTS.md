# External & Unseen Demo Inputs (`demo_inputs/`)

Real, **unseen** 5-second, 32-channel, 250 Hz EEG epochs ready to upload directly into the **Upload / Paste EEG** tab of the NeuroMindNet-v2 web app (`http://localhost:4173/`). Every file was verified locally through our ONNX models (`models/neuromind_*.onnx`).

> **Transparency note:** These 8 files are curated across all 4 classes from the unseen **external** (`ds001787`) and **sealed held-out** (`ds003969` / `ds003816`) test pools so each class can be demonstrated cleanly to your teacher. For overall, uncurated benchmark accuracy across all 1,207 held-out and 970 external epochs, see [RESEARCH_REPORT.md](../RESEARCH_REPORT.md).

## Public Source Datasets on OpenNeuro
- **ds001787** (External cohort, concentration meditation vs. mind wandering): https://openneuro.org/datasets/ds001787
- **ds003969** (Meditation vs. active thinking, novices & experts): https://openneuro.org/datasets/ds003969
- **ds003816** (Loving-kindness meditation, short-term & long-term): https://openneuro.org/datasets/ds003816

## Verified Demo Files (CSV & JSON)

| File | Subject (Source) | True 4-Class | Pred. 4-Class | Pred. State | Pred. Trait | Gate (Temp / SPD / Spec) | Heads Match |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| `ext_ds001787_rest_novice.csv` | `ds001787_sub-016` (ds001787) | `REST_NOVICE` | `REST_NOVICE` (67.2%) | `REST / Mind-Wandering` (72.0%) | `NOVICE / Control` (80.7%) | 21.7% / 46.5% / 31.7% | 3/3 |
| `ext_ds001787_med_novice.csv` | `ds001787_sub-017` (ds001787) | `MED_NOVICE` | `MED_NOVICE` (68.0%) | `MEDITATION` (66.8%) | `NOVICE / Control` (82.5%) | 22.2% / 63.6% / 14.2% | 3/3 |
| `ext_ds001787_rest_expert.csv` | `ds001787_sub-005` (ds001787) | `REST_EXPERT` | `REST_EXPERT` (50.4%) | `REST / Mind-Wandering` (69.5%) | `TRAINED / Expert` (72.0%) | 31.1% / 14.8% / 54.1% | 3/3 |
| `ext_ds001787_med_expert.csv` | `ds001787_sub-001` (ds001787) | `MED_EXPERT` | `MED_EXPERT` (63.1%) | `MEDITATION` (73.2%) | `TRAINED / Expert` (76.8%) | 8.2% / 55.5% / 36.3% | 3/3 |
| `heldout_rest_novice.csv` | `ds003969_sub-036` (ds003969) | `REST_NOVICE` | `REST_NOVICE` (64.7%) | `REST / Mind-Wandering` (60.7%) | `NOVICE / Control` (80.9%) | 19.3% / 55.0% / 25.6% | 3/3 |
| `heldout_med_novice.csv` | `ds003969_sub-055` (ds003969) | `MED_NOVICE` | `MED_NOVICE` (63.8%) | `MEDITATION` (73.2%) | `NOVICE / Control` (81.9%) | 33.3% / 19.5% / 47.2% | 3/3 |
| `heldout_rest_expert.csv` | `ds003969_sub-060` (ds003969) | `REST_EXPERT` | `REST_EXPERT` (49.4%) | `REST / Mind-Wandering` (69.7%) | `TRAINED / Expert` (73.0%) | 35.2% / 21.4% / 43.4% | 3/3 |
| `heldout_med_expert.csv` | `ds003816_sub-37lt` (ds003816) | `MED_EXPERT` | `MED_EXPERT` (59.0%) | `MEDITATION` (70.9%) | `TRAINED / Expert` (76.3%) | 36.8% / 31.5% / 31.7% | 3/3 |

### Additional JSON Format Demos
- `ext_ds001787_med_expert.json` — same epoch as `ext_ds001787_med_expert.csv` in `{ signal_250hz_uV: [32][1250] }` JSON format.
- `heldout_rest_novice.json` — same epoch as `heldout_rest_novice.csv` in `{ signal_250hz_uV: [32][1250] }` JSON format.

### How to Demo Live
1. Open `http://localhost:4173/` (or run `npx vite preview --port 4173` inside `web/`).
2. Click the **Upload / Paste EEG** tab.
3. Choose any `.csv` or `.json` file from `demo_inputs/` and inspect the live **32-channel waveform oscilloscope**, **scalp topographies**, **4-class / state / trait predictions**, and **tri-branch gate weights**.
