/**
 * Client-Side EEG Digital Signal Processing & 88-Feature Extractor
 * Mirrors `scripts/build_dataset_local.py` 1-to-1:
 *  - 32 Canonical 10-20 channels @ 250 Hz, 5s epoch = 1250 samples
 *  - Welch PSD with 512-point Hann window, 50% overlap (noverlap=256), nfft=512
 *  - 60 Regional log10(abs) + relative band powers (delta, theta, alpha, beta, gamma)
 *  - 20 Shang et al. (2023) Table 7 ROI band-power log-ratios
 *  - 8 Mindfulness & affective biomarkers (FAA, FMT, Posterior Alpha, Alpha Peak Hz,
 *    Spectral Entropy, Hjorth Mobility/Complexity, Fronto-Occipital Alpha Coherence)
 */

export const FS = 250;
export const N_CH = 32;
export const N_SAMPLES = 1250;
export const N_FEAT = 88;

export const CANONICAL_32 = [
  'Fp1', 'AF3', 'AFz', 'AF4',
  'F7', 'F3', 'Fz', 'F4', 'F8',
  'FC5', 'FC1', 'FC2', 'FC6',
  'T7', 'C3', 'Cz', 'C4', 'T8',
  'CP5', 'CP1', 'CPz', 'CP2', 'CP6',
  'P7', 'P3', 'Pz', 'P4', 'P8',
  'POz', 'O1', 'Oz', 'O2',
] as const;

export const CH_TO_IDX: Record<string, number> = Object.fromEntries(
  CANONICAL_32.map((c, i) => [c, i])
);

export const REGIONS: Record<string, string[]> = {
  frontal: ['Fp1', 'AF3', 'AFz', 'AF4', 'F7', 'F3', 'Fz', 'F4', 'F8'],
  central: ['FC5', 'FC1', 'FC2', 'FC6', 'C3', 'Cz', 'C4'],
  parietal: ['CP5', 'CP1', 'CPz', 'CP2', 'CP6', 'P7', 'P3', 'Pz', 'P4', 'P8'],
  temporal: ['F7', 'F8', 'T7', 'T8', 'CP5', 'CP6'],
  occipital: ['POz', 'O1', 'Oz', 'O2'],
  global: [...CANONICAL_32],
};

export const RATIO_REGIONS: Record<string, string[]> = {
  frontal: REGIONS.frontal,
  centro_parietal: [...REGIONS.central, ...REGIONS.parietal],
  occipital: REGIONS.occipital,
  global: [...CANONICAL_32],
};

export const BAND_ORDER = ['delta', 'theta', 'alpha', 'beta', 'gamma'] as const;
export const BANDS: Record<(typeof BAND_ORDER)[number], [number, number]> = {
  delta: [1.0, 4.0],
  theta: [4.0, 8.0],
  alpha: [8.0, 12.0],
  beta: [12.0, 30.0],
  gamma: [30.0, 45.0],
};

const REGION_ORDER = ['frontal', 'central', 'parietal', 'temporal', 'occipital', 'global'] as const;
const RATIO_REGION_ORDER = ['frontal', 'centro_parietal', 'occipital', 'global'] as const;
const RATIO_PAIRS: Array<[number, number]> = [
  [0, 2], // delta/alpha
  [0, 3], // delta/beta
  [1, 2], // theta/alpha
  [1, 3], // theta/beta
  [2, 3], // alpha/beta
];

// Precompute 512-point Hann window & normalization factor matching scipy.signal.welch(scaling='density')
const NFFT = 512;
const HOP = 256;
const HANN = new Float64Array(NFFT);
let winSqSum = 0;
for (let i = 0; i < NFFT; i++) {
  const w = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (NFFT - 1)));
  HANN[i] = w;
  winSqSum += w * w;
}
const PSD_SCALE = 2.0 / (FS * winSqSum);
const FREQS = new Float64Array(NFFT / 2 + 1);
for (let k = 0; k <= NFFT / 2; k++) {
  FREQS[k] = (k * FS) / NFFT;
}

/** In-place iterative Cooley-Tukey Radix-2 FFT on N=512 complex arrays. */
function fft512(re: Float64Array, im: Float64Array): void {
  const n = NFFT;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const tr = re[i]; re[i] = re[j]; re[j] = tr;
      const ti = im[i]; im[i] = im[j]; im[j] = ti;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const ang = (-2 * Math.PI) / len;
    const wLenRe = Math.cos(ang);
    const wLenIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wRe = 1;
      let wIm = 0;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextRe = wRe * wLenRe - wIm * wLenIm;
        wIm = wRe * wLenIm + wIm * wLenRe;
        wRe = nextRe;
      }
    }
  }
}

function welchSegments(sig: Float32Array): { psd: Float64Array; segRe: Float64Array[]; segIm: Float64Array[] } {
  const starts = [0, HOP, HOP * 2, sig.length - NFFT];
  const psd = new Float64Array(NFFT / 2 + 1);
  const segRe: Float64Array[] = [];
  const segIm: Float64Array[] = [];

  for (const st of starts) {
    const re = new Float64Array(NFFT);
    const im = new Float64Array(NFFT);
    let mean = 0;
    for (let i = 0; i < NFFT; i++) mean += sig[st + i];
    mean /= NFFT;
    for (let i = 0; i < NFFT; i++) {
      re[i] = (sig[st + i] - mean) * HANN[i];
    }
    fft512(re, im);
    segRe.push(re);
    segIm.push(im);
    for (let k = 0; k <= NFFT / 2; k++) {
      const mag2 = re[k] * re[k] + im[k] * im[k];
      const factor = k === 0 || k === NFFT / 2 ? 0.5 : 1.0;
      psd[k] += (mag2 * PSD_SCALE * factor) / starts.length;
    }
  }
  return { psd, segRe, segIm };
}

function trapzRange(psd: Float64Array, lo: number, hi: number): number {
  let area = 0;
  for (let k = 0; k < NFFT / 2; k++) {
    const f0 = FREQS[k];
    const f1 = FREQS[k + 1];
    if (f0 >= lo && f1 <= hi) {
      area += 0.5 * (psd[k] + psd[k + 1]) * (f1 - f0);
    }
  }
  return area;
}

/** Per-epoch, per-channel z-score normalization matching Python training pipeline. */
export function normalizeSignalForOnnx(signal32x1250: number[][]): Float32Array {
  const out = new Float32Array(N_CH * N_SAMPLES);
  for (let ch = 0; ch < N_CH; ch++) {
    const row = signal32x1250[ch];
    let sum = 0;
    for (let t = 0; t < N_SAMPLES; t++) sum += row[t];
    const mean = sum / N_SAMPLES;
    let sq = 0;
    for (let t = 0; t < N_SAMPLES; t++) {
      const d = row[t] - mean;
      sq += d * d;
    }
    const std = Math.sqrt(sq / N_SAMPLES) + 1e-6;
    const base = ch * N_SAMPLES;
    for (let t = 0; t < N_SAMPLES; t++) {
      const z = (row[t] - mean) / std;
      out[base + t] = z > 8 ? 8 : z < -8 ? -8 : z;
    }
  }
  return out;
}

/** Extract exact 88 neurophysiological features + 32x5 relative band-power topo map from [32, 1250] uV EEG. */
export function extractFeaturesFromSignal(signal32x1250: number[][]): {
  features88: number[];
  topo32x5: number[][];
} {
  // Apply Common Average Reference (CAR)
  const car: Float32Array[] = Array.from({ length: N_CH }, () => new Float32Array(N_SAMPLES));
  for (let t = 0; t < N_SAMPLES; t++) {
    let meanT = 0;
    for (let ch = 0; ch < N_CH; ch++) meanT += signal32x1250[ch][t];
    meanT /= N_CH;
    for (let ch = 0; ch < N_CH; ch++) car[ch][t] = signal32x1250[ch][t] - meanT;
  }

  const chPsds: Float64Array[] = [];
  const chBandAbs: number[][] = Array.from({ length: N_CH }, () => [0, 0, 0, 0, 0]);
  const chBandRel: number[][] = Array.from({ length: N_CH }, () => [0, 0, 0, 0, 0]);

  for (let ch = 0; ch < N_CH; ch++) {
    const { psd } = welchSegments(car[ch]);
    chPsds.push(psd);
    const totalPow = trapzRange(psd, 1.0, 45.0) + 1e-12;
    BAND_ORDER.forEach((b, bIdx) => {
      const [lo, hi] = BANDS[b];
      const bp = trapzRange(psd, lo, hi);
      chBandAbs[ch][bIdx] = bp;
      chBandRel[ch][bIdx] = bp / totalPow;
    });
  }

  const feats: number[] = [];
  // 60 Regional features
  for (const reg of REGION_ORDER) {
    const idxs = REGIONS[reg].map((c) => CH_TO_IDX[c]);
    const absMean = [0, 0, 0, 0, 0];
    const relMean = [0, 0, 0, 0, 0];
    for (const idx of idxs) {
      for (let b = 0; b < 5; b++) {
        absMean[b] += chBandAbs[idx][b] / idxs.length;
        relMean[b] += chBandRel[idx][b] / idxs.length;
      }
    }
    for (let b = 0; b < 5; b++) feats.push(Math.log10(absMean[b] + 1e-9));
    for (let b = 0; b < 5; b++) feats.push(relMean[b]);
  }

  // 20 ROI Ratios
  for (const reg of RATIO_REGION_ORDER) {
    const idxs = RATIO_REGIONS[reg].map((c) => CH_TO_IDX[c]);
    const absMean = [0, 0, 0, 0, 0];
    for (const idx of idxs) {
      for (let b = 0; b < 5; b++) absMean[b] += chBandAbs[idx][b] / idxs.length;
    }
    for (const [num, den] of RATIO_PAIRS) {
      feats.push(Math.log10((absMean[num] + 1e-9) / (absMean[den] + 1e-9)));
    }
  }

  // 8 Mindfulness & Affective Biomarkers
  const faa = Math.log10(chBandAbs[CH_TO_IDX['F4']][2] + 1e-9) - Math.log10(chBandAbs[CH_TO_IDX['F3']][2] + 1e-9);
  const fmtRel = 0.5 * (chBandRel[CH_TO_IDX['Fz']][1] + chBandRel[CH_TO_IDX['AFz']][1]);
  const postIdx = ['POz', 'O1', 'Oz', 'O2'].map((c) => CH_TO_IDX[c]);
  const postAlphaRel = postIdx.reduce((acc, i) => acc + chBandRel[i][2], 0) / postIdx.length;

  let bestFreq = 10.0;
  let bestVal = -1;
  for (let k = 0; k <= NFFT / 2; k++) {
    if (FREQS[k] >= 7.5 && FREQS[k] <= 13.5) {
      let avgP = 0;
      for (const i of postIdx) avgP += chPsds[i][k];
      if (avgP > bestVal) {
        bestVal = avgP;
        bestFreq = FREQS[k];
      }
    }
  }

  // Global spectral entropy
  const validBins: number[] = [];
  for (let k = 0; k <= NFFT / 2; k++) {
    if (FREQS[k] >= 1.0 && FREQS[k] <= 45.0) validBins.push(k);
  }
  let sumGlob = 0;
  const globVals = validBins.map((k) => {
    let m = 0;
    for (let ch = 0; ch < N_CH; ch++) m += chPsds[ch][k] / N_CH;
    sumGlob += m;
    return m;
  });
  let specEnt = 0;
  for (const v of globVals) {
    const p = v / (sumGlob + 1e-12);
    specEnt -= p * Math.log2(p + 1e-12);
  }
  specEnt /= Math.log2(validBins.length);

  // Hjorth mobility & complexity
  let mobSum = 0;
  let compSum = 0;
  for (let ch = 0; ch < N_CH; ch++) {
    const s = car[ch];
    const v0 = variance(s) + 1e-9;
    const d1 = diff(s);
    const v1 = variance(d1) + 1e-9;
    const d2 = diff(d1);
    const v2 = variance(d2) + 1e-9;
    const mob = Math.sqrt(v1 / v0);
    const comp = Math.sqrt(v2 / v1) / (mob + 1e-9);
    mobSum += mob;
    compSum += comp;
  }

  // Fronto-occipital alpha coherence
  const fSig = new Float32Array(N_SAMPLES);
  const oSig = new Float32Array(N_SAMPLES);
  const fIdx = REGIONS.frontal.map((c) => CH_TO_IDX[c]);
  for (let t = 0; t < N_SAMPLES; t++) {
    let sf = 0;
    for (const i of fIdx) sf += car[i][t];
    fSig[t] = sf / fIdx.length;
    let so = 0;
    for (const i of postIdx) so += car[i][t];
    oSig[t] = so / postIdx.length;
  }
  const wf = welchSegments(fSig);
  const wo = welchSegments(oSig);
  let cohSum = 0;
  let cohCnt = 0;
  for (let k = 0; k <= NFFT / 2; k++) {
    if (FREQS[k] >= 8.0 && FREQS[k] <= 12.0) {
      let sxyRe = 0;
      let sxyIm = 0;
      let sxx = 0;
      let syy = 0;
      for (let s = 0; s < wf.segRe.length; s++) {
        const aRe = wf.segRe[s][k];
        const aIm = wf.segIm[s][k];
        const bRe = wo.segRe[s][k];
        const bIm = wo.segIm[s][k];
        sxyRe += aRe * bRe + aIm * bIm;
        sxyIm += aIm * bRe - aRe * bIm;
        sxx += aRe * aRe + aIm * aIm;
        syy += bRe * bRe + bIm * bIm;
      }
      const c2 = (sxyRe * sxyRe + sxyIm * sxyIm) / (sxx * syy + 1e-12);
      cohSum += c2;
      cohCnt++;
    }
  }

  feats.push(
    faa,
    fmtRel,
    postAlphaRel,
    bestFreq,
    specEnt,
    mobSum / N_CH,
    compSum / N_CH,
    cohCnt > 0 ? cohSum / cohCnt : 0.25
  );

  return { features88: feats, topo32x5: chBandRel };
}

function variance(arr: Float32Array): number {
  let m = 0;
  for (let i = 0; i < arr.length; i++) m += arr[i];
  m /= arr.length;
  let s = 0;
  for (let i = 0; i < arr.length; i++) {
    const d = arr[i] - m;
    s += d * d;
  }
  return s / arr.length;
}

function diff(arr: Float32Array): Float32Array {
  const out = new Float32Array(arr.length - 1);
  for (let i = 0; i < out.length; i++) out[i] = arr[i + 1] - arr[i];
  return out;
}

/** Parse CSV or JSON EEG text uploaded/pasted by the user into [32, 1250] uV matrix. */
export function parseEegInputText(text: string): number[][] {
  const trimmed = text.trim();
  if (!trimmed) throw new Error('Input is empty. Paste CSV rows or upload an EEG CSV/JSON file.');

  if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
    const parsed = JSON.parse(trimmed);
    const mat: number[][] = Array.isArray(parsed) ? parsed : parsed.signal_250hz_uV ?? parsed.signal ?? parsed.eeg;
    if (!Array.isArray(mat) || !Array.isArray(mat[0])) {
      throw new Error('JSON must contain a 2D array [32][1250] or { signal_250hz_uV: [...] }.');
    }
    return fitMatrix32x1250(mat);
  }

  // CSV parsing (supports optional header row & either [1250 rows x 32 cols] or [32 rows x 1250 cols])
  const lines = trimmed.split(/\r?\n/).filter((l) => l.trim().length > 0);
  const rows: number[][] = [];
  for (const line of lines) {
    const parts = line.split(/[,\t;]+/).map((p) => p.trim());
    const nums = parts.map(Number);
    if (nums.some((v) => Number.isNaN(v))) continue; // skip header
    rows.push(nums);
  }
  if (rows.length === 0) throw new Error('No numeric EEG rows found in CSV.');

  // Orientation detection
  if (rows.length >= 200 && rows[0].length >= 8) {
    // Time-major [T, C] -> transpose to [C, T]
    const nT = rows.length;
    const nC = rows[0].length;
    const chFirst: number[][] = Array.from({ length: nC }, (_, c) =>
      Array.from({ length: nT }, (_, t) => rows[t][c] ?? 0)
    );
    return fitMatrix32x1250(chFirst);
  }
  return fitMatrix32x1250(rows);
}

function fitMatrix32x1250(mat: number[][]): number[][] {
  const out: number[][] = Array.from({ length: N_CH }, () => new Array(N_SAMPLES).fill(0));
  for (let ch = 0; ch < N_CH; ch++) {
    const src = mat[ch % mat.length];
    for (let t = 0; t < N_SAMPLES; t++) {
      out[ch][t] = Number.isFinite(src[t % src.length]) ? src[t % src.length] : 0;
    }
  }
  return out;
}

/** Synthesize a plausible 32-channel 5s EEG waveform matching user-specified band powers (for Mode 3). */
export function synthesizeWaveformFromBands(bandsRel: {
  delta: number;
  theta: number;
  alpha: number;
  beta: number;
  gamma: number;
  faa: number;
}): number[][] {
  const sum = bandsRel.delta + bandsRel.theta + bandsRel.alpha + bandsRel.beta + bandsRel.gamma + 1e-9;
  const ampScale = 18.0;
  const aD = ampScale * Math.sqrt(bandsRel.delta / sum);
  const aT = ampScale * Math.sqrt(bandsRel.theta / sum);
  const aA = ampScale * Math.sqrt(bandsRel.alpha / sum);
  const aB = ampScale * Math.sqrt(bandsRel.beta / sum);
  const aG = ampScale * Math.sqrt(bandsRel.gamma / sum);

  const out: number[][] = [];
  for (let ch = 0; ch < N_CH; ch++) {
    const name = CANONICAL_32[ch];
    const isFrontal = REGIONS.frontal.includes(name);
    const isOccip = REGIONS.occipital.includes(name);
    const faaBoost = name === 'F4' ? Math.pow(10, bandsRel.faa * 0.5) : name === 'F3' ? Math.pow(10, -bandsRel.faa * 0.5) : 1.0;
    const row = new Array(N_SAMPLES);
    const p1 = ch * 0.47;
    const p2 = ch * 0.83;
    for (let t = 0; t < N_SAMPLES; t++) {
      const sec = t / FS;
      const v =
        aD * Math.sin(2 * Math.PI * 2.3 * sec + p1) +
        aT * (isFrontal ? 1.25 : 0.85) * Math.sin(2 * Math.PI * 6.1 * sec + p2) +
        aA * (isOccip ? 1.35 : 0.9) * faaBoost * Math.sin(2 * Math.PI * 10.2 * sec + p1 * 0.7) +
        aB * Math.sin(2 * Math.PI * 19.5 * sec + p2 * 1.3) +
        aG * Math.sin(2 * Math.PI * 36.0 * sec + ch * 1.1);
      row[t] = Math.round(v * 100) / 100;
    }
    out.push(row);
  }
  return out;
}
