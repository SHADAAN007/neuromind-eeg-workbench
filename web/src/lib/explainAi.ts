import type { BranchWeights, InferenceResult, ModelConfig, SensitivityItem, SpectralFeatureGroupDef } from './onnxInference';

export const CLASS_PLAIN_LABELS: Record<number, { name: string; short: string; description: string }> = {
  0: {
    name: 'Resting · Novice',
    short: 'Resting / Novice',
    description: 'a relaxed or mind-wandering moment in someone without long-term meditation training',
  },
  1: {
    name: 'Meditating · Novice',
    short: 'Meditating / Novice',
    description: 'active meditation in someone newer to the practice',
  },
  2: {
    name: 'Resting · Trained Practitioner',
    short: 'Resting / Trained',
    description: 'a resting baseline that still carries patterns common in experienced meditators',
  },
  3: {
    name: 'Meditating · Trained Practitioner',
    short: 'Meditating / Trained',
    description: 'active meditation showing patterns common in experienced, long-term practitioners',
  },
};

export const BIOMARKER_PLAIN_ENGLISH: Record<string, string> = {
  'Global Alpha Rel. Power (8–12 Hz)': 'Calm, relaxed alertness across the scalp',
  'Frontal Midline Theta (Fz/AFz)': 'Focused, steady inward attention in the front of the brain',
  'Posterior Alpha Peak Freq': 'Natural speed of the brain’s calm idle rhythm (back of head)',
  'Frontal Alpha Asymmetry (F4−F3)': 'Left-vs-right balance linked to positive vs. withdrawn mood',
  'Global log10(δ / α) Ratio': 'Balance between very slow stillness (delta) and calm alertness (alpha)',
  'Global log10(δ / β) Ratio': 'Balance between slow deep calm (delta) and active thinking (beta)',
  'Fronto-Occipital α Coherence': 'How closely front and back brain regions pulse in sync',
  'Global Spectral Entropy': 'Overall complexity or variety of brainwave frequencies',
};

export const SPECTRAL_GROUP_META: Record<string, { label: string; plainMeaning: string }> = {
  alpha: {
    label: 'Alpha waves (8–12 Hz)',
    plainMeaning: 'Linked to calm, relaxed awareness and resting eyes-closed rhythms.',
  },
  theta: {
    label: 'Theta waves (4–8 Hz)',
    plainMeaning: 'Linked to sustained inner focus and meditative absorption.',
  },
  delta: {
    label: 'Delta waves (1–4 Hz)',
    plainMeaning: 'Very slow waves reflecting deep stillness, drowsiness, or baseline drift.',
  },
  beta: {
    label: 'Beta waves (12–30 Hz)',
    plainMeaning: 'Faster waves linked to active thinking, planning, and alert focus.',
  },
  gamma: {
    label: 'Gamma waves (30–45 Hz)',
    plainMeaning: 'High-frequency activity linked to rapid sensory integration and alertness.',
  },
  ratios: {
    label: 'Wave-power balance ratios',
    plainMeaning: 'Comparisons like slow-vs-fast energy that capture overall arousal level.',
  },
  asymmetry_coherence: {
    label: 'Left–right balance & sync',
    plainMeaning: 'Frontal mood balance and front-to-back brainwave coordination.',
  },
  complexity: {
    label: 'Rhythm smoothness & variety',
    plainMeaning: 'How regular, smooth, or complex the overall signal looks.',
  },
};

export function buildSpectralFeatureGroups(featureNames: string[]): SpectralFeatureGroupDef[] {
  const buckets: Record<string, number[]> = {
    alpha: [],
    theta: [],
    delta: [],
    beta: [],
    gamma: [],
    ratios: [],
    asymmetry_coherence: [],
    complexity: [],
  };

  featureNames.forEach((name, idx) => {
    if (name.startsWith('ratio_')) {
      buckets.ratios.push(idx);
    } else if (name === 'frontal_alpha_asymmetry' || name === 'fronto_occipital_alpha_coherence') {
      buckets.asymmetry_coherence.push(idx);
    } else if (name === 'global_spectral_entropy' || name === 'hjorth_mobility' || name === 'hjorth_complexity') {
      buckets.complexity.push(idx);
    } else if (name.includes('alpha')) {
      buckets.alpha.push(idx);
    } else if (name.includes('theta')) {
      buckets.theta.push(idx);
    } else if (name.includes('delta')) {
      buckets.delta.push(idx);
    } else if (name.includes('beta')) {
      buckets.beta.push(idx);
    } else if (name.includes('gamma')) {
      buckets.gamma.push(idx);
    } else {
      buckets.complexity.push(idx);
    }
  });

  return Object.entries(buckets)
    .filter(([, indices]) => indices.length > 0)
    .map(([id, indices]) => ({
      id,
      label: SPECTRAL_GROUP_META[id]?.label ?? id,
      indices,
    }));
}

export interface PlainEnglishSignalNote {
  key: string;
  label: string;
  valueText: string;
  status: 'higher' | 'slightly higher' | 'typical' | 'slightly lower' | 'lower';
  zScore: number;
  explanation: string;
}

export interface PlainEnglishExplanation {
  headline: string;
  summary: string;
  confidenceLabel: string;
  confidenceSentence: string;
  agreementSentence: string;
  groundTruthSentence: string | null;
  branchSummary: string;
  dominantBranchName: string | null;
  signalNotes: PlainEnglishSignalNote[];
  closestProfile: { key: string; label: string; similarityNote: string } | null;
  topDrivers: Array<SensitivityItem & { plainMeaning: string; impactText: string }>;
}

function getConfidenceDescriptor(prob: number, margin: number): { label: string; phrasing: string } {
  if (prob >= 0.72 && margin >= 0.35) {
    return { label: 'High confidence', phrasing: 'strongly leans toward' };
  }
  if (prob >= 0.52 && margin >= 0.15) {
    return { label: 'Moderate confidence', phrasing: 'moderately favors' };
  }
  return { label: 'Close call / low margin', phrasing: 'tentatively leans toward' };
}

function describeZScore(z: number): PlainEnglishSignalNote['status'] {
  if (z >= 1.0) return 'higher';
  if (z >= 0.45) return 'slightly higher';
  if (z <= -1.0) return 'lower';
  if (z <= -0.45) return 'slightly lower';
  return 'typical';
}

function explainBranchWeights(bw?: BranchWeights, engineMode?: InferenceResult['engineMode']): {
  summary: string;
  dominant: string | null;
} {
  if (engineMode === 'spectral-mlp' || !bw) {
    return {
      summary:
        'This prediction used the Spectral-Only model (88 summary brainwave features), because only biomarker sliders or a cohort profile were provided instead of a raw 32-channel recording.',
      dominant: '88-D Spectral Biomarkers',
    };
  }

  const parts = [
    {
      name: '250 Hz raw brainwave patterns (Temporal)',
      short: 'Raw Brainwave Timing',
      weight: bw.temporal,
      detail: 'moment-to-moment rhythm changes across the 5-second recording',
    },
    {
      name: 'brain-region sync patterns (SPD Connectivity)',
      short: 'Brain-Region Sync',
      weight: bw.connectivity,
      detail: 'how strongly different scalp regions rose and fell together',
    },
    {
      name: 'summary brainwave frequencies (Spectral Biomarkers)',
      short: 'Brainwave Frequency Mix',
      weight: bw.spectral,
      detail: 'overall strength of slow vs. fast waves (delta through gamma)',
    },
  ].sort((a, b) => b.weight - a.weight);

  const top = parts[0];
  const second = parts[1];
  const gapPts = Math.round((top.weight - second.weight) * 100);

  if (gapPts < 8) {
    return {
      summary: `The model blended evidence fairly evenly, relying on ${top.name} (${(top.weight * 100).toFixed(0)}%) and ${second.name} (${(second.weight * 100).toFixed(0)}%) together to reach its answer.`,
      dominant: `${top.short} + ${second.short}`,
    };
  }

  return {
    summary: `To make this call, the model relied most heavily on ${top.name} (${(top.weight * 100).toFixed(0)}% of its decision weight) — focusing on ${top.detail} — followed by ${second.name} (${(second.weight * 100).toFixed(0)}%).`,
    dominant: top.short,
  };
}

export function generatePlainEnglishExplanation(params: {
  inference: InferenceResult;
  features88: number[];
  config: ModelConfig;
  true4Class?: number;
  sensitivity?: SensitivityItem[] | null;
}): PlainEnglishExplanation {
  const { inference, features88, config, true4Class, sensitivity } = params;
  const pred4 = inference.pred4Class;
  const meta4 = CLASS_PLAIN_LABELS[pred4] ?? CLASS_PLAIN_LABELS[0];

  const probs4 = inference.probs4Class;
  const sortedProbs = [...probs4]
    .map((p, i) => ({ p, i }))
    .sort((a, b) => b.p - a.p);
  const topProb = sortedProbs[0]?.p ?? 0;
  const runnerUp = sortedProbs[1] ?? { p: 0, i: 0 };
  const margin = topProb - runnerUp.p;
  const conf = getConfidenceDescriptor(topProb, margin);

  const stateWord = inference.predState === 1 ? 'meditating right now' : 'at rest / not actively meditating';
  const stateConf = ((inference.probsState[inference.predState] ?? 0) * 100).toFixed(1);
  const traitWord =
    inference.predTrait === 1
      ? 'an experienced, trained meditator'
      : 'a novice / control participant';
  const traitConf = ((inference.probsTrait[inference.predTrait] ?? 0) * 100).toFixed(1);

  const headline = `${meta4.name} — ${conf.label}`;
  const summary = `In plain English, the AI ${conf.phrasing} reading this 5-second brainwave clip as ${meta4.description}. Looking at the two separate questions, it sees the person as ${stateWord} (${stateConf}% sure) and as having patterns like ${traitWord} (${traitConf}% sure).`;

  const runnerMeta = CLASS_PLAIN_LABELS[runnerUp.i] ?? CLASS_PLAIN_LABELS[0];
  const confidenceSentence = `Top choice: ${meta4.short} at ${(topProb * 100).toFixed(1)}%, ahead of ${runnerMeta.short} (${(runnerUp.p * 100).toFixed(1)}%) by ${(margin * 100).toFixed(1)} percentage points.${
    margin < 0.15
      ? ' Because these scores are close, the recording shares traits of both categories and should be read cautiously.'
      : ''
  }`;

  const impliedStateFrom4 = pred4 === 1 || pred4 === 3 ? 1 : 0;
  const impliedTraitFrom4 = pred4 === 2 || pred4 === 3 ? 1 : 0;
  const agreesState = impliedStateFrom4 === inference.predState;
  const agreesTrait = impliedTraitFrom4 === inference.predTrait;

  let agreementSentence: string;
  if (agreesState && agreesTrait) {
    agreementSentence =
      'All three specialized prediction heads agree (State, Trait, and Joint 4-Class point to the exact same answer).';
  } else if (!agreesState && !agreesTrait) {
    agreementSentence =
      'The separate State and Trait heads disagree slightly with the combined 4-Class head — a sign that this recording has mixed or borderline cues.';
  } else if (!agreesState) {
    agreementSentence =
      'The Trait head agrees with the 4-Class verdict, while the standalone State head reads the moment slightly differently (mixed rest/meditation cues).';
  } else {
    agreementSentence =
      'The State head agrees with the 4-Class verdict, while the standalone Trait head reads the experience level slightly differently (borderline novice/trained cues).';
  }

  let groundTruthSentence: string | null = null;
  if (true4Class !== undefined) {
    const gtMeta = CLASS_PLAIN_LABELS[true4Class] ?? CLASS_PLAIN_LABELS[0];
    if (pred4 === true4Class) {
      groundTruthSentence = `Result vs. known label: Exact match (${gtMeta.short}).`;
    } else {
      const gtState = true4Class === 1 || true4Class === 3 ? 1 : 0;
      const gtTrait = true4Class === 2 || true4Class === 3 ? 1 : 0;
      const rightState = inference.predState === gtState;
      const rightTrait = inference.predTrait === gtTrait;
      const detail =
        rightState && !rightTrait
          ? 'It got the current activity (State) right, but missed experience level (Trait).'
          : !rightState && rightTrait
            ? 'It got the experience level (Trait) right, but missed the current activity (State).'
            : 'Both heads leaned toward a different label than the recording tag.';
      groundTruthSentence = `Result vs. known label: Predicted ${meta4.short}, while the actual label is ${gtMeta.short}. ${detail}`;
    }
  }

  const branchInfo = explainBranchWeights(inference.branchWeights4Class, inference.engineMode);

  // Build plain-English biomarker comparisons against dataset average (mean / std)
  const getFeature = (name: string): { val: number; z: number } => {
    const idx = config.feature_names.indexOf(name);
    if (idx < 0 || features88.length !== config.feature_names.length) return { val: 0, z: 0 };
    const val = features88[idx];
    const mean = config.feature_scaler_mean[idx] ?? 0;
    const std = Math.max(config.feature_scaler_std[idx] ?? 1, 1e-6);
    return { val, z: (val - mean) / std };
  };

  const candidateNotes: Array<{
    key: string;
    label: string;
    featureName: string;
    format: (v: number) => string;
    highText: string;
    lowText: string;
    midText: string;
  }> = [
    {
      key: 'alpha',
      label: 'Alpha Waves (8–12 Hz)',
      featureName: 'global_alpha_relpow',
      format: (v) => `${(v * 100).toFixed(1)}% of total power`,
      highText: 'Above-average alpha suggests a calmer, relaxed, quietly alert brain rhythm.',
      lowText: 'Below-average alpha suggests less idle relaxation and more active or distracted processing.',
      midText: 'Alpha sits near the typical average across recordings in this dataset.',
    },
    {
      key: 'fmt',
      label: 'Frontal Midline Theta',
      featureName: 'frontal_midline_theta_rel',
      format: (v) => `${(v * 100).toFixed(1)}% of frontal power`,
      highText: 'Elevated frontal theta is often seen during steady, focused inward attention.',
      lowText: 'Lower frontal theta suggests less sustained inward focus during this 5-second slice.',
      midText: 'Frontal theta is in the typical middle range.',
    },
    {
      key: 'beta',
      label: 'Beta Waves (12–30 Hz)',
      featureName: 'global_beta_relpow',
      format: (v) => `${(v * 100).toFixed(1)}% of total power`,
      highText: 'Higher beta points to brisk, active thinking or heightened mental effort.',
      lowText: 'Lower beta points to reduced busy mental chatter and a quieter rhythm.',
      midText: 'Beta activity sits close to the typical dataset average.',
    },
    {
      key: 'delta',
      label: 'Delta Waves (1–4 Hz)',
      featureName: 'global_delta_relpow',
      format: (v) => `${(v * 100).toFixed(1)}% of total power`,
      highText: 'Higher slow-wave delta reflects deeper stillness (or gentle slow baseline drift).',
      lowText: 'Lower delta indicates the brain signal is mostly carried by faster waking rhythms.',
      midText: 'Slow-wave delta power is in the typical range.',
    },
    {
      key: 'coherence',
      label: 'Front-to-Back Alpha Sync',
      featureName: 'fronto_occipital_alpha_coherence',
      format: (v) => `${(v * 100).toFixed(0)}% coherence`,
      highText: 'Front and back regions are pulsing closely in sync, a sign of coordinated calm.',
      lowText: 'Front and back regions are pulsing more independently rather than locking together.',
      midText: 'Front-to-back synchronization is near average.',
    },
    {
      key: 'faa',
      label: 'Frontal Alpha Balance (F4−F3)',
      featureName: 'frontal_alpha_asymmetry',
      format: (v) => `${v >= 0 ? '+' : ''}${v.toFixed(3)}`,
      highText: 'Tilts toward stronger right-frontal alpha (often linked to approach-oriented, calmer mood).',
      lowText: 'Tilts toward stronger left-frontal alpha (often linked to more inward or reflective balance).',
      midText: 'Left and right frontal alpha levels are fairly balanced.',
    },
    {
      key: 'entropy',
      label: 'Signal Complexity (Entropy)',
      featureName: 'global_spectral_entropy',
      format: (v) => v.toFixed(3),
      highText: 'Power is spread across many frequencies, meaning a busier or more varied signal.',
      lowText: 'Power is concentrated in fewer frequencies, meaning a smoother, more dominant rhythm.',
      midText: 'Overall signal complexity is close to the average recording.',
    },
  ];

  const signalNotes: PlainEnglishSignalNote[] = candidateNotes
    .map((c) => {
      const { val, z } = getFeature(c.featureName);
      const status = describeZScore(z);
      const explanation =
        status === 'higher' || status === 'slightly higher'
          ? c.highText
          : status === 'lower' || status === 'slightly lower'
            ? c.lowText
            : c.midText;
      return {
        key: c.key,
        label: c.label,
        valueText: c.format(val),
        status,
        zScore: z,
        explanation,
      };
    })
    .sort((a, b) => Math.abs(b.zScore) - Math.abs(a.zScore))
    .slice(0, 4);

  // Find closest cohort mean profile in standardized 88-D space
  let closestProfile: PlainEnglishExplanation['closestProfile'] = null;
  if (features88.length === config.feature_names.length && config.feature_presets_raw_88) {
    const presetLabels: Record<string, string> = {
      REST_NOVICE: 'Resting · Novice',
      MED_NOVICE: 'Meditating · Novice',
      REST_EXPERT: 'Resting · Trained Practitioner',
      MED_EXPERT: 'Meditating · Trained Practitioner',
    };
    let bestKey = '';
    let bestDist = Infinity;
    for (const [k, vec] of Object.entries(config.feature_presets_raw_88)) {
      if (vec.length !== features88.length) continue;
      let sq = 0;
      for (let i = 0; i < vec.length; i++) {
        const s = Math.max(config.feature_scaler_std[i] ?? 1, 1e-6);
        const diff = (features88[i] - vec[i]) / s;
        sq += diff * diff;
      }
      const d = Math.sqrt(sq / vec.length);
      if (d < bestDist) {
        bestDist = d;
        bestKey = k;
      }
    }
    if (bestKey) {
      const matchName = presetLabels[bestKey] ?? bestKey;
      const matchesPred = bestKey === config.class_4_names[pred4];
      closestProfile = {
        key: bestKey,
        label: matchName,
        similarityNote: matchesPred
          ? `Its average brainwave profile also looks closest to ${matchName}, reinforcing the model’s verdict.`
          : `On simple average wave powers alone it sits closest to ${matchName}, which means the neural network also noticed subtler timing or connectivity patterns.`,
      };
    }
  }

  const topDrivers = (sensitivity ?? [])
    .slice()
    .sort((a, b) => Math.abs(b.deltaProb) - Math.abs(a.deltaProb))
    .slice(0, 5)
    .map((item) => {
      const pts = item.deltaProb * 100;
      const impactText =
        Math.abs(pts) < 0.2
          ? 'Minimal effect'
          : pts > 0
            ? `Pushed prediction UP by +${pts.toFixed(1)} pts`
            : `Pulled prediction DOWN by ${pts.toFixed(1)} pts`;
      return {
        ...item,
        plainMeaning: SPECTRAL_GROUP_META[item.groupId]?.plainMeaning ?? '',
        impactText,
      };
    });

  return {
    headline,
    summary,
    confidenceLabel: conf.label,
    confidenceSentence,
    agreementSentence,
    groundTruthSentence,
    branchSummary: branchInfo.summary,
    dominantBranchName: branchInfo.dominant,
    signalNotes,
    closestProfile,
    topDrivers,
  };
}
