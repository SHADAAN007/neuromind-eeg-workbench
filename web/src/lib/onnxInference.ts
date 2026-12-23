import * as ort from 'onnxruntime-web';
import { N_CH, N_FEAT, N_SAMPLES, normalizeSignalForOnnx } from './eegDsp';

// Point ONNX Runtime Web to self-hosted WASM assets in public/ort/
const BASE = import.meta.env.BASE_URL;
ort.env.wasm.wasmPaths = `${BASE}ort/`;
ort.env.wasm.numThreads = 1;

export interface ModelConfig {
  architecture_version?: string;
  fs: number;
  epoch_samples: number;
  channels: string[];
  feature_names: string[];
  feature_scaler_mean: number[];
  feature_scaler_std: number[];
  class_4_names: string[];
  state_names: string[];
  trait_names: string[];
  branch_names?: string[];
  feature_presets_raw_88: Record<string, number[]>;
}

export interface BranchWeights {
  temporal: number;
  connectivity: number;
  spectral: number;
}

export interface SensitivityItem {
  groupId: string;
  label: string;
  deltaProb: number; // baselineProb - ablatedProb (positive = pushed prediction UP)
  ablatedProb: number;
}

export interface SpectralFeatureGroupDef {
  id: string;
  label: string;
  indices: number[];
}

export interface InferenceResult {
  probs4Class: number[];
  pred4Class: number;
  probsState: number[];
  predState: number;
  probsTrait: number[];
  predTrait: number;
  branchWeights4Class?: BranchWeights;
  branchWeightsState?: BranchWeights;
  branchWeightsTrait?: BranchWeights;
  latencyMs: number;
  engineMode: 'tri-branch-v2' | 'spectral-mlp';
}

class OnnxEngine {
  private sess4: ort.InferenceSession | null = null;
  private sessState: ort.InferenceSession | null = null;
  private sessTrait: ort.InferenceSession | null = null;
  private sessSpectral: ort.InferenceSession | null = null;
  private config: ModelConfig | null = null;
  private initPromise: Promise<ModelConfig> | null = null;
  private runQueue: Promise<unknown> = Promise.resolve();

  private enqueue<T>(fn: () => Promise<T>): Promise<T> {
    const next = this.runQueue.then(fn, fn);
    this.runQueue = next.then(
      () => undefined,
      () => undefined
    );
    return next;
  }

  async init(): Promise<ModelConfig> {
    if (this.config && this.sess4) return this.config;
    if (this.initPromise) return this.initPromise;

    this.initPromise = (async () => {
      const cfgResp = await fetch(`${BASE}data/model_config.json`);
      if (!cfgResp.ok) throw new Error('Failed to load model_config.json');
      const cfg: ModelConfig = await cfgResp.json();
      this.config = cfg;

      const opts: ort.InferenceSession.SessionOptions = {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      };

      // Initialize sequentially for single-threaded WASM backend safety
      this.sess4 = await ort.InferenceSession.create(`${BASE}models/neuromind_4class.onnx`, opts);
      this.sessState = await ort.InferenceSession.create(`${BASE}models/neuromind_state.onnx`, opts);
      this.sessTrait = await ort.InferenceSession.create(`${BASE}models/neuromind_trait.onnx`, opts);
      this.sessSpectral = await ort.InferenceSession.create(`${BASE}models/spectral_4class.onnx`, opts);
      return cfg;
    })();

    return this.initPromise;
  }

  private standardizeFeatures(raw88: number[]): Float32Array {
    if (!this.config) throw new Error('Engine not initialized');
    const mean = this.config.feature_scaler_mean;
    const std = this.config.feature_scaler_std;
    const out = new Float32Array(N_FEAT);
    for (let i = 0; i < N_FEAT; i++) {
      const s = std[i] > 1e-9 ? std[i] : 1.0;
      out[i] = (raw88[i] - mean[i]) / s;
    }
    return out;
  }

  async runDualBranch(signal32x1250: number[][], rawFeatures88: number[]): Promise<InferenceResult> {
    return this.enqueue(async () => {
      await this.init();
      const t0 = performance.now();
      const sigArr = normalizeSignalForOnnx(signal32x1250);
      const featArr = this.standardizeFeatures(rawFeatures88);

      const sigTensor = new ort.Tensor('float32', sigArr, [1, 1, N_CH, N_SAMPLES]);
      const featTensor = new ort.Tensor('float32', featArr, [1, N_FEAT]);
      const feeds = { eeg_signal: sigTensor, spectral_features: featTensor };

      // Execute sequentially inside WASM mutex to prevent "Session already started"
      const r4 = await this.sess4!.run(feeds);
      const rs = await this.sessState!.run(feeds);
      const rt = await this.sessTrait!.run(feeds);

      const probs4 = softmax(Array.from(r4.logits.data as Float32Array));
      const probsS = softmax(Array.from(rs.logits.data as Float32Array));
      const probsT = softmax(Array.from(rt.logits.data as Float32Array));
      const latencyMs = performance.now() - t0;

      const parseBw = (res: ort.InferenceSession.OnnxValueMapType): BranchWeights | undefined => {
        const bw = res.branch_weights?.data as Float32Array | undefined;
        if (!bw || bw.length < 3) return undefined;
        return { temporal: bw[0], connectivity: bw[1], spectral: bw[2] };
      };

      return {
        probs4Class: probs4,
        pred4Class: argmax(probs4),
        probsState: probsS,
        predState: argmax(probsS),
        probsTrait: probsT,
        predTrait: argmax(probsT),
        branchWeights4Class: parseBw(r4),
        branchWeightsState: parseBw(rs),
        branchWeightsTrait: parseBw(rt),
        latencyMs,
        engineMode: 'tri-branch-v2' as const,
      };
    });
  }

  async runSpectralOnly(rawFeatures88: number[]): Promise<InferenceResult> {
    return this.enqueue(async () => {
      await this.init();
      const t0 = performance.now();
      const featArr = this.standardizeFeatures(rawFeatures88);
      const featTensor = new ort.Tensor('float32', featArr, [1, N_FEAT]);
      const res = await this.sessSpectral!.run({ spectral_features: featTensor });
      const probs4 = softmax(Array.from(res.logits.data as Float32Array));
      // Marginalize 4-class [REST_NOVICE, MED_NOVICE, REST_EXPERT, MED_EXPERT] into state & trait
      const pRest = probs4[0] + probs4[2];
      const pMed = probs4[1] + probs4[3];
      const pNov = probs4[0] + probs4[1];
      const pExp = probs4[2] + probs4[3];
      const probsS = [pRest, pMed];
      const probsT = [pNov, pExp];
      return {
        probs4Class: probs4,
        pred4Class: argmax(probs4),
        probsState: probsS,
        predState: argmax(probsS),
        probsTrait: probsT,
        predTrait: argmax(probsT),
        latencyMs: performance.now() - t0,
        engineMode: 'spectral-mlp' as const,
      };
    });
  }

  /**
   * Real client-side occlusion sensitivity on the SpectralMindMLP ONNX model.
   * Replaces each human-interpretable feature group with the dataset mean (z = 0)
   * and measures how much the predicted class probability changes.
   */
  async computeSpectralSensitivity(
    rawFeatures88: number[],
    targetClassIdx: number,
    groups: SpectralFeatureGroupDef[]
  ): Promise<SensitivityItem[]> {
    return this.enqueue(async () => {
      await this.init();
      const baseArr = this.standardizeFeatures(rawFeatures88);
      const baseTensor = new ort.Tensor('float32', baseArr, [1, N_FEAT]);
      const baseRes = await this.sessSpectral!.run({ spectral_features: baseTensor });
      const baseProbs = softmax(Array.from(baseRes.logits.data as Float32Array));
      const baseProb = baseProbs[targetClassIdx] ?? 0;

      const items: SensitivityItem[] = [];
      for (const group of groups) {
        const perturbed = new Float32Array(baseArr);
        for (const idx of group.indices) {
          if (idx >= 0 && idx < N_FEAT) perturbed[idx] = 0; // z = 0 == dataset mean
        }
        const tensor = new ort.Tensor('float32', perturbed, [1, N_FEAT]);
        const res = await this.sessSpectral!.run({ spectral_features: tensor });
        const probs = softmax(Array.from(res.logits.data as Float32Array));
        const ablatedProb = probs[targetClassIdx] ?? 0;
        items.push({
          groupId: group.id,
          label: group.label,
          deltaProb: baseProb - ablatedProb,
          ablatedProb,
        });
      }
      return items;
    });
  }
}

function softmax(logits: number[]): number[] {
  const maxVal = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

function argmax(arr: number[]): number {
  let idx = 0;
  for (let i = 1; i < arr.length; i++) {
    if (arr[i] > arr[idx]) idx = i;
  }
  return idx;
}

export const onnxEngine = new OnnxEngine();
