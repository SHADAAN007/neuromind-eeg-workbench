import { useEffect, useMemo, useRef, useState } from 'react';
import { Activity, BarChart3, BookOpen, Download, FileUp, Play, SlidersHorizontal, Upload } from 'lucide-react';
import {
  BAND_ORDER,
  CANONICAL_32,
  extractFeaturesFromSignal,
  parseEegInputText,
  synthesizeWaveformFromBands,
} from './lib/eegDsp';
import { InferenceResult, ModelConfig, SensitivityItem, onnxEngine } from './lib/onnxInference';
import { BIOMARKER_PLAIN_ENGLISH, buildSpectralFeatureGroups } from './lib/explainAi';
import { EegOscilloscope } from './components/EegOscilloscope';
import { ExplainableAiPanel } from './components/ExplainableAiPanel';
import { ScalpTopography } from './components/ScalpTopography';
import { BenchmarkData, ResearchBenchmarkView } from './components/ResearchBenchmarkView';
import { MethodologyView } from './components/MethodologyView';

interface VaultSample {
  id: string;
  tier: string;
  source: string;
  subject_id: string;
  true_state: number;
  true_trait: number;
  true_4class: number;
  true_label_name: string;
  signal_250hz_uV: number[][];
  features_88: number[];
  topo_32x5: number[][];
}

type MainTab = 'console' | 'benchmarks' | 'methodology';
type InputMode = 'vault' | 'upload' | 'biomarkers';

const CLASS_META = [
  { key: 'REST_NOVICE', label: 'Resting · Novice', short: 'Rest / Novice', tone: 'neutral' },
  { key: 'MED_NOVICE', label: 'Meditating · Novice', short: 'Med / Novice', tone: 'teal' },
  { key: 'REST_EXPERT', label: 'Resting · Trained Trait', short: 'Rest / Trained', tone: 'ochre' },
  { key: 'MED_EXPERT', label: 'Meditating · Trained Trait', short: 'Med / Trained', tone: 'teal' },
];

const BASE = import.meta.env.BASE_URL;

export function App() {
  const [tab, setTab] = useState<MainTab>('console');
  const [inputMode, setInputMode] = useState<InputMode>('vault');

  const [config, setConfig] = useState<ModelConfig | null>(null);
  const [vault, setVault] = useState<VaultSample[]>([]);
  const [benchmarks, setBenchmarks] = useState<BenchmarkData | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [selectedVaultId, setSelectedVaultId] = useState<string>('');
  const [rawTextInput, setRawTextInput] = useState<string>('');
  const [inputParseErr, setInputParseErr] = useState<string | null>(null);

  // Biomarker lab parameters (Mode 3)
  const [biomarkerInput, setBiomarkerInput] = useState({
    delta: 0.24,
    theta: 0.20,
    alpha: 0.34,
    beta: 0.16,
    gamma: 0.06,
    faa: 0.08,
    fmt: 0.21,
    entropy: 0.72,
    coherence: 0.42,
  });

  // Active signal + features + ONNX output
  const [activeSignal, setActiveSignal] = useState<number[][]>([]);
  const [activeFeatures, setActiveFeatures] = useState<number[]>([]);
  const [activeTopo, setActiveTopo] = useState<number[][]>([]);
  const [topoBandIdx, setTopoBandIdx] = useState<number>(2); // Alpha default
  const [activeMeta, setActiveMeta] = useState<{
    title: string;
    subtitle: string;
    trueLabelName?: string;
    true4Class?: number;
  }>({ title: 'Loading EEG sample...', subtitle: '' });

  const [inference, setInference] = useState<InferenceResult | null>(null);
  const [sensitivity, setSensitivity] = useState<SensitivityItem[] | null>(null);
  const [isSensitivityLoading, setIsSensitivityLoading] = useState<boolean>(false);
  const [isRunning, setIsRunning] = useState<boolean>(false);
  const sensReqIdRef = useRef<number>(0);

  const spectralGroups = useMemo(
    () => (config ? buildSpectralFeatureGroups(config.feature_names) : []),
    [config]
  );

  // Run real client-side occlusion sensitivity whenever a new inference completes
  useEffect(() => {
    if (!inference || !config || activeFeatures.length !== 88 || spectralGroups.length === 0) {
      setSensitivity(null);
      setIsSensitivityLoading(false);
      return;
    }
    const reqId = ++sensReqIdRef.current;
    setIsSensitivityLoading(true);
    onnxEngine
      .computeSpectralSensitivity(activeFeatures, inference.pred4Class, spectralGroups)
      .then((items) => {
        if (sensReqIdRef.current === reqId) {
          setSensitivity(items);
        }
      })
      .catch(() => {
        if (sensReqIdRef.current === reqId) {
          setSensitivity(null);
        }
      })
      .finally(() => {
        if (sensReqIdRef.current === reqId) {
          setIsSensitivityLoading(false);
        }
      });
  }, [inference, activeFeatures, config, spectralGroups]);

  // Load config, vault, benchmarks, and warm up ONNX Runtime Web
  useEffect(() => {
    let mounted = true;
    (async () => {
      try {
        const [cfg, vaultResp, benchResp] = await Promise.all([
          onnxEngine.init(),
          fetch(`${BASE}data/client_test_vault.json`),
          fetch(`${BASE}data/benchmark_results.json`),
        ]);
        if (!vaultResp.ok || !benchResp.ok) {
          throw new Error('Failed to load evaluation artifacts from /data/.');
        }
        const vaultData: VaultSample[] = await vaultResp.json();
        const benchData: BenchmarkData = await benchResp.json();
        if (!mounted) return;
        setConfig(cfg);
        setVault(vaultData);
        setBenchmarks(benchData);

        if (vaultData.length > 0) {
          const first = vaultData[0];
          setSelectedVaultId(first.id);
          await evaluateSample(first.signal_250hz_uV, first.features_88, first.topo_32x5, {
            title: `${first.subject_id} · ${first.tier}`,
            subtitle: `Source: ${first.source} · 32 ch @ 250 Hz`,
            trueLabelName: first.true_label_name,
            true4Class: first.true_4class,
          });
        }
      } catch (err) {
        if (mounted) setLoadError(err instanceof Error ? err.message : String(err));
      }
    })();
    return () => {
      mounted = false;
    };
  }, []);

  async function evaluateSample(
    signal: number[][],
    features88: number[],
    topo: number[][],
    meta: { title: string; subtitle: string; trueLabelName?: string; true4Class?: number }
  ) {
    setIsRunning(true);
    setLoadError(null);
    setActiveSignal(signal);
    setActiveFeatures(features88);
    setActiveTopo(topo);
    setActiveMeta(meta);
    try {
      const res = await onnxEngine.runDualBranch(signal, features88);
      setInference(res);
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : String(err));
    } finally {
      setIsRunning(false);
    }
  }

  async function handleSelectVault(sample: VaultSample) {
    setSelectedVaultId(sample.id);
    setInputParseErr(null);
    await evaluateSample(sample.signal_250hz_uV, sample.features_88, sample.topo_32x5, {
      title: `${sample.subject_id} · ${sample.tier}`,
      subtitle: `Source: ${sample.source} · Unseen during model training`,
      trueLabelName: sample.true_label_name,
      true4Class: sample.true_4class,
    });
  }

  async function handleParseAndRunText(text: string, label = 'Custom Pasted EEG Matrix') {
    setInputParseErr(null);
    try {
      const sig = parseEegInputText(text);
      const { features88, topo32x5 } = extractFeaturesFromSignal(sig);
      await evaluateSample(sig, features88, topo32x5, {
        title: label,
        subtitle: 'Client-side Welch PSD (512-pt Hann FFT) -> Tri-Branch NeuroMindNet-v2 ONNX',
      });
    } catch (err) {
      setInputParseErr(err instanceof Error ? err.message : String(err));
    }
  }

  async function handleFileUpload(file: File) {
    const txt = await file.text();
    setRawTextInput(txt.slice(0, 12000) + (txt.length > 12000 ? '\n# ... truncated preview ...' : ''));
    await handleParseAndRunText(txt, `Uploaded: ${file.name}`);
  }

  function handleDownloadSampleCsv() {
    const sample = vault.find((v) => v.id === selectedVaultId) ?? vault[0];
    if (!sample) return;
    // Write time-major [1250 rows x 32 channels] CSV with canonical header
    const lines = [CANONICAL_32.join(',')];
    for (let t = 0; t < sample.signal_250hz_uV[0].length; t++) {
      lines.push(sample.signal_250hz_uV.map((ch) => ch[t].toFixed(2)).join(','));
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${sample.id}_32ch_250hz.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  async function handleRunBiomarkerPreset(presetName?: string) {
    if (!config) return;
    setIsRunning(true);
    try {
      let feats88: number[];
      let sig: number[][];
      let topo: number[][];

      if (presetName && config.feature_presets_raw_88[presetName]) {
        feats88 = [...config.feature_presets_raw_88[presetName]];
        const idx = config.feature_names;
        const gD = feats88[idx.indexOf('global_delta_relpow')];
        const gT = feats88[idx.indexOf('global_theta_relpow')];
        const gA = feats88[idx.indexOf('global_alpha_relpow')];
        const gB = feats88[idx.indexOf('global_beta_relpow')];
        const gG = feats88[idx.indexOf('global_gamma_relpow')];
        const faa = feats88[idx.indexOf('frontal_alpha_asymmetry')];
        const fmt = feats88[idx.indexOf('frontal_midline_theta_rel')];
        const ent = feats88[idx.indexOf('global_spectral_entropy')];
        const coh = feats88[idx.indexOf('fronto_occipital_alpha_coherence')];
        setBiomarkerInput({
          delta: Number(gD.toFixed(3)),
          theta: Number(gT.toFixed(3)),
          alpha: Number(gA.toFixed(3)),
          beta: Number(gB.toFixed(3)),
          gamma: Number(gG.toFixed(3)),
          faa: Number(faa.toFixed(3)),
          fmt: Number(fmt.toFixed(3)),
          entropy: Number(ent.toFixed(3)),
          coherence: Number(coh.toFixed(3)),
        });
        sig = synthesizeWaveformFromBands({ delta: gD, theta: gT, alpha: gA, beta: gB, gamma: gG, faa });
        topo = extractFeaturesFromSignal(sig).topo32x5;
      } else {
        sig = synthesizeWaveformFromBands(biomarkerInput);
        const extracted = extractFeaturesFromSignal(sig);
        feats88 = [...extracted.features88];
        topo = extracted.topo32x5;
        // Inject exact user-specified biomarkers into the 88-vector
        const fn = config.feature_names;
        const setIf = (name: string, val: number) => {
          const k = fn.indexOf(name);
          if (k >= 0) feats88[k] = val;
        };
        const sumB = biomarkerInput.delta + biomarkerInput.theta + biomarkerInput.alpha + biomarkerInput.beta + biomarkerInput.gamma + 1e-9;
        setIf('global_delta_relpow', biomarkerInput.delta / sumB);
        setIf('global_theta_relpow', biomarkerInput.theta / sumB);
        setIf('global_alpha_relpow', biomarkerInput.alpha / sumB);
        setIf('global_beta_relpow', biomarkerInput.beta / sumB);
        setIf('global_gamma_relpow', biomarkerInput.gamma / sumB);
        setIf('frontal_alpha_asymmetry', biomarkerInput.faa);
        setIf('frontal_midline_theta_rel', biomarkerInput.fmt);
        setIf('global_spectral_entropy', biomarkerInput.entropy);
        setIf('fronto_occipital_alpha_coherence', biomarkerInput.coherence);
      }

      setActiveSignal(sig);
      setActiveFeatures(feats88);
      setActiveTopo(topo);
      setActiveMeta({
        title: presetName ? `Group Mean Profile · ${presetName}` : 'Custom Spectral Biomarker Vector',
        subtitle: 'Evaluated via SpectralMindMLP ONNX (88-D neurophysiological features)',
      });
      const res = await onnxEngine.runSpectralOnly(feats88);
      setInference(res);
    } finally {
      setIsRunning(false);
    }
  }

  const keyBiomarkers = useMemo(() => {
    if (!config || activeFeatures.length !== 88) return [];
    const get = (name: string) => {
      const idx = config.feature_names.indexOf(name);
      return idx >= 0 ? activeFeatures[idx] : 0;
    };
    return [
      { label: 'Global Alpha Rel. Power (8–12 Hz)', value: `${(get('global_alpha_relpow') * 100).toFixed(1)}%` },
      { label: 'Frontal Midline Theta (Fz/AFz)', value: `${(get('frontal_midline_theta_rel') * 100).toFixed(1)}%` },
      { label: 'Posterior Alpha Peak Freq', value: `${get('posterior_alpha_peak_hz').toFixed(1)} Hz` },
      { label: 'Frontal Alpha Asymmetry (F4−F3)', value: get('frontal_alpha_asymmetry').toFixed(3) },
      { label: 'Global log10(δ / α) Ratio', value: get('ratio_global_delta_over_alpha').toFixed(3) },
      { label: 'Global log10(δ / β) Ratio', value: get('ratio_global_delta_over_beta').toFixed(3) },
      { label: 'Fronto-Occipital α Coherence', value: get('fronto_occipital_alpha_coherence').toFixed(3) },
      { label: 'Global Spectral Entropy', value: get('global_spectral_entropy').toFixed(3) },
    ];
  }, [config, activeFeatures]);

  const headlineMetric = useMemo(() => {
    if (!benchmarks) return null;
    const hoTraitMed = benchmarks.sealed_held_out_test?.trait_meditation?.NeuroMindNet;
    const ex4EA = benchmarks.ablation_study?.four_class?.stages?.A4_plus_ea;
    const tr = benchmarks.subject_transfer;
    return {
      hoTraitMedAcc: hoTraitMed ? (hoTraitMed.accuracy * 100).toFixed(1) : '—',
      transferAcc: tr ? (tr.mean_transfer_acc * 100).toFixed(1) : '—',
      ex4EaAcc: ex4EA ? (ex4EA.external_acc_mean * 100).toFixed(1) : '—',
    };
  }, [benchmarks]);

  return (
    <div className="min-h-screen bg-[var(--paper)] text-[var(--ink)]">
      {/* Top Instrument Bar */}
      <header className="sticky top-0 z-20 border-b border-[var(--line)] bg-[var(--paper)]/95 backdrop-blur-sm">
        <div className="mx-auto flex max-w-[1400px] flex-wrap items-center justify-between gap-4 px-5 py-3">
          <div className="flex items-center gap-3">
            <img
              src={`${BASE}brand-mark.png`}
              alt="NeuroMind mark"
              className="h-9 w-9 object-contain"
              style={{ mixBlendMode: 'multiply' }}
            />
            <div>
              <div className="flex items-baseline gap-2.5">
                <span className="font-display text-xl font-semibold tracking-tight text-[var(--ink)]">NeuroMind</span>
                <span className="hidden text-xs text-[var(--ink-muted)] sm:inline">
                  Mindfulness State &amp; Trait EEG Workbench
                </span>
              </div>
            </div>
          </div>

          <nav className="flex items-center gap-1 border border-[var(--line)] bg-[var(--paper-elevated)] p-0.5 text-xs">
            {(
              [
                ['console', 'Inference Console', Activity],
                ['benchmarks', 'Research & Benchmarks', BarChart3],
                ['methodology', 'Methodology', BookOpen],
              ] as const
            ).map(([k, label, Icon]) => (
              <button
                key={k}
                onClick={() => setTab(k)}
                className={`flex items-center gap-1.5 px-3 py-1.5 font-medium transition-colors ${
                  tab === k ? 'bg-[var(--ink)] text-[var(--paper)]' : 'text-[var(--ink-muted)] hover:text-[var(--ink)]'
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                <span>{label}</span>
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="mx-auto max-w-[1400px] px-5 py-6">
        {loadError && (
          <div className="mb-6 border border-[var(--ochre)] bg-[var(--ochre-soft)] px-4 py-3 text-sm text-[var(--ochre)]">
            {loadError}
          </div>
        )}

        {tab === 'console' && (
          <div className="space-y-6">
            {/* Editorial Header Strip */}
            <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[var(--line)] pb-5">
              <div className="max-w-2xl">
                <h1 className="font-display text-3xl font-medium tracking-tight text-[var(--ink)] sm:text-4xl">
                  Mindfulness State &amp; Trait EEG Classifier
                </h1>
                <p className="mt-1.5 text-sm leading-relaxed text-[var(--ink-muted)]">
                  <strong className="font-medium text-[var(--ink)]">NeuroMindNet-v2 (Tri-Branch RGA)</strong> combines a
                  full-resolution 250 Hz Spatio-Temporal Transformer, a differentiable 5-band trace-normalized SPD connectivity
                  branch, and 88 spectral biomarkers—pretrained via Masked-EEG SSL and subject-adversarial GRL, running calibrated
                  inference directly in browser WebAssembly.
                </p>
              </div>
              {headlineMetric && (
                <div className="flex gap-6 border border-[var(--line)] bg-[var(--paper-elevated)] px-4 py-2.5 font-mono-num text-xs">
                  <div>
                    <div className="text-[var(--ink-muted)]">Held-Out Trait (v2)</div>
                    <div className="text-base font-semibold text-[var(--accent)]">{headlineMetric.hoTraitMedAcc}%</div>
                  </div>
                  <div className="border-l border-[var(--line)] pl-6">
                    <div className="text-[var(--ink-muted)]">Subject Transfer</div>
                    <div className="text-base font-semibold text-[var(--ink)]">{headlineMetric.transferAcc}%</div>
                  </div>
                  <div className="border-l border-[var(--line)] pl-6">
                    <div className="text-[var(--ink-muted)]">External 4-Class (+EA)</div>
                    <div className="text-base font-semibold text-[var(--ochre)]">{headlineMetric.ex4EaAcc}%</div>
                  </div>
                </div>
              )}
            </div>

            {/* Asymmetric Split Instrument Layout */}
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
              {/* LEFT RAIL: 3 Input Modes (5 cols) */}
              <div className="space-y-4 lg:col-span-5">
                <div className="border border-[var(--line)] bg-[var(--paper-elevated)]">
                  {/* Input Mode Switcher */}
                  <div className="grid grid-cols-3 border-b border-[var(--line)] bg-[var(--paper)] text-xs">
                    {(
                      [
                        ['vault', 'Unseen Test Vault', Activity],
                        ['upload', 'Upload / Paste EEG', Upload],
                        ['biomarkers', 'Biomarker Lab', SlidersHorizontal],
                      ] as const
                    ).map(([m, label, Icon]) => (
                      <button
                        key={m}
                        onClick={() => setInputMode(m)}
                        className={`flex items-center justify-center gap-1.5 border-r last:border-r-0 border-[var(--line)] px-2 py-2.5 font-medium transition-colors ${
                          inputMode === m
                            ? 'bg-[var(--paper-elevated)] text-[var(--accent)] shadow-[inset_0_-2px_0_var(--accent)]'
                            : 'text-[var(--ink-muted)] hover:text-[var(--ink)]'
                        }`}
                      >
                        <Icon className="h-3.5 w-3.5" />
                        <span>{label}</span>
                      </button>
                    ))}
                  </div>

                  {/* TAB A: Unseen Test Vault */}
                  {inputMode === 'vault' && (
                    <div className="p-4">
                      <div className="flex items-center justify-between pb-2.5">
                        <span className="text-xs font-medium text-[var(--ink-muted)]">
                          Select a strictly unseen recording ({vault.length} subjects/epochs)
                        </span>
                        <button
                          onClick={handleDownloadSampleCsv}
                          className="inline-flex items-center gap-1 border border-[var(--line)] bg-[var(--paper)] px-2 py-1 text-[11px] font-medium text-[var(--ink)] hover:border-[var(--ink)]"
                        >
                          <Download className="h-3 w-3" />
                          Sample CSV
                        </button>
                      </div>
                      <div className="max-h-[470px] divide-y divide-[var(--line)] overflow-y-auto border border-[var(--line)]">
                        {vault.map((sample) => {
                          const active = sample.id === selectedVaultId;
                          return (
                            <button
                              key={sample.id}
                              onClick={() => handleSelectVault(sample)}
                              className={`flex w-full items-center justify-between px-3 py-2.5 text-left transition-colors ${
                                active ? 'bg-[var(--accent-soft)]' : 'bg-[var(--paper-elevated)] hover:bg-[var(--paper)]'
                              }`}
                            >
                              <div>
                                <div className="font-mono-num text-xs font-semibold text-[var(--ink)]">
                                  {sample.subject_id}
                                </div>
                                <div className="text-[11px] text-[var(--ink-muted)]">{sample.tier}</div>
                              </div>
                              <span
                                className={`border px-2 py-0.5 font-mono-num text-[10px] font-medium ${
                                  sample.true_state === 1
                                    ? 'border-[var(--accent)]/40 bg-[var(--accent-soft)] text-[var(--accent)]'
                                    : 'border-[var(--line)] bg-[var(--paper)] text-[var(--ink-muted)]'
                                }`}
                              >
                                {sample.true_label_name}
                              </span>
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  {/* TAB B: Upload / Paste EEG Signal */}
                  {inputMode === 'upload' && (
                    <div className="space-y-3 p-4">
                      <label className="flex cursor-pointer flex-col items-center justify-center border border-dashed border-[var(--ink-muted)]/50 bg-[var(--paper)] px-4 py-5 text-center hover:border-[var(--accent)]">
                        <FileUp className="mb-1.5 h-5 w-5 text-[var(--accent)]" />
                        <span className="text-xs font-medium text-[var(--ink)]">
                          Drop or choose an EEG .csv or .json file
                        </span>
                        <span className="mt-0.5 text-[11px] text-[var(--ink-muted)]">
                          Expects 32 canonical 10-20 channels at 250 Hz (1250 samples)
                        </span>
                        <input
                          type="file"
                          accept=".csv,.json,.txt"
                          className="hidden"
                          onChange={(e) => {
                            const f = e.target.files?.[0];
                            if (f) handleFileUpload(f);
                          }}
                        />
                      </label>

                      <div>
                        <div className="mb-1 flex items-center justify-between text-xs">
                          <span className="font-medium text-[var(--ink)]">Or paste CSV / JSON EEG matrix</span>
                          <button
                            onClick={handleDownloadSampleCsv}
                            className="text-[11px] font-medium text-[var(--accent)] underline"
                          >
                            Download unseen CSV template
                          </button>
                        </div>
                        <textarea
                          value={rawTextInput}
                          onChange={(e) => setRawTextInput(e.target.value)}
                          rows={8}
                          placeholder="Fp1,AF3,AFz,...&#10;12.4,-3.1,8.7,..."
                          className="w-full border border-[var(--line)] bg-[var(--paper)] p-2.5 font-mono-num text-[11px] text-[var(--ink)] focus:border-[var(--accent)] focus:outline-none"
                        />
                      </div>

                      {inputParseErr && (
                        <div className="border border-[var(--ochre)] bg-[var(--ochre-soft)] px-3 py-2 text-xs text-[var(--ochre)]">
                          {inputParseErr}
                        </div>
                      )}

                      <button
                        onClick={() => handleParseAndRunText(rawTextInput)}
                        className="flex w-full items-center justify-center gap-2 bg-[var(--accent)] px-4 py-2 text-xs font-semibold text-white hover:opacity-95"
                      >
                        <Play className="h-3.5 w-3.5" />
                        Compute Welch PSD &amp; Run ONNX Inference
                      </button>
                    </div>
                  )}

                  {/* TAB C: Interactive Biomarker & Band-Power Lab */}
                  {inputMode === 'biomarkers' && (
                    <div className="space-y-4 p-4">
                      <div>
                        <div className="mb-1.5 text-xs font-medium text-[var(--ink-muted)]">
                          Load real cohort mean profile:
                        </div>
                        <div className="grid grid-cols-2 gap-1.5 text-xs">
                          {['REST_NOVICE', 'MED_NOVICE', 'REST_EXPERT', 'MED_EXPERT'].map((p) => (
                            <button
                              key={p}
                              onClick={() => handleRunBiomarkerPreset(p)}
                              className="border border-[var(--line)] bg-[var(--paper)] px-2.5 py-1.5 font-mono-num text-[11px] font-medium text-[var(--ink)] hover:border-[var(--accent)] hover:text-[var(--accent)]"
                            >
                              {p}
                            </button>
                          ))}
                        </div>
                      </div>

                      <div className="space-y-2.5 border-t border-[var(--line)] pt-3">
                        {(
                          [
                            ['delta', 'Delta (1–4 Hz)', 0.02, 0.7, 0.01],
                            ['theta', 'Theta (4–8 Hz)', 0.02, 0.6, 0.01],
                            ['alpha', 'Alpha (8–12 Hz)', 0.02, 0.7, 0.01],
                            ['beta', 'Beta (12–30 Hz)', 0.02, 0.6, 0.01],
                            ['gamma', 'Gamma (30–45 Hz)', 0.01, 0.35, 0.01],
                            ['faa', 'Frontal α Asymmetry', -0.4, 0.4, 0.01],
                            ['fmt', 'Frontal Midline θ', 0.03, 0.5, 0.01],
                            ['coherence', 'F-O α Coherence', 0.05, 0.9, 0.01],
                          ] as const
                        ).map(([key, label, min, max, step]) => (
                          <div key={key} className="grid grid-cols-12 items-center gap-2 text-xs">
                            <span className="col-span-5 text-[var(--ink)]">{label}</span>
                            <input
                              type="range"
                              min={min}
                              max={max}
                              step={step}
                              value={biomarkerInput[key]}
                              onChange={(e) =>
                                setBiomarkerInput((prev) => ({ ...prev, [key]: parseFloat(e.target.value) }))
                              }
                              className="col-span-5 accent-[var(--accent)]"
                            />
                            <input
                              type="number"
                              min={min}
                              max={max}
                              step={step}
                              value={biomarkerInput[key]}
                              onChange={(e) =>
                                setBiomarkerInput((prev) => ({
                                  ...prev,
                                  [key]: Number.isFinite(parseFloat(e.target.value)) ? parseFloat(e.target.value) : 0,
                                }))
                              }
                              className="col-span-2 border border-[var(--line)] bg-[var(--paper)] px-1.5 py-0.5 text-right font-mono-num text-[11px]"
                            />
                          </div>
                        ))}
                      </div>

                      <button
                        onClick={() => handleRunBiomarkerPreset()}
                        className="flex w-full items-center justify-center gap-2 bg-[var(--accent)] px-4 py-2 text-xs font-semibold text-white hover:opacity-95"
                      >
                        <Play className="h-3.5 w-3.5" />
                        Run SpectralMindMLP ONNX Prediction
                      </button>
                    </div>
                  )}
                </div>
              </div>

              {/* RIGHT PANEL: Diagnostic Output, Oscilloscope & Scalp Topo (7 cols) */}
              <div className="space-y-4 lg:col-span-7">
                {/* Verdict Strip */}
                <section className="border border-[var(--line)] bg-[var(--paper-elevated)] p-5">
                  <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[var(--line)] pb-3.5">
                    <div>
                      <div className="font-mono-num text-xs font-medium text-[var(--ink)]">{activeMeta.title}</div>
                      <div className="text-xs text-[var(--ink-muted)]">{activeMeta.subtitle}</div>
                    </div>
                    <div className="flex items-center gap-2 font-mono-num text-xs">
                      {activeMeta.trueLabelName && (
                        <span className="border border-[var(--line)] bg-[var(--paper)] px-2.5 py-1 text-[var(--ink)]">
                          Ground Truth: <strong>{activeMeta.trueLabelName}</strong>
                        </span>
                      )}
                      {inference && (
                        <span className="border border-[var(--line)] bg-[var(--paper)] px-2.5 py-1 text-[var(--ink-muted)]">
                          {inference.latencyMs.toFixed(1)} ms ({inference.engineMode})
                        </span>
                      )}
                    </div>
                  </div>

                  {inference && (
                    <div className="mt-4 space-y-5">
                      {/* Dual State + Trait Verdicts */}
                      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                        <div className="border border-[var(--line)] bg-[var(--paper)] p-3.5">
                          <div className="text-xs text-[var(--ink-muted)]">State Classification</div>
                          <div className="mt-1 flex items-baseline justify-between">
                            <span className="font-display text-xl font-medium text-[var(--ink)]">
                              {inference.predState === 1 ? 'Meditation State' : 'Resting / Baseline'}
                            </span>
                            <span className="font-mono-num text-base font-semibold text-[var(--accent)]">
                              {(inference.probsState[inference.predState] * 100).toFixed(1)}%
                            </span>
                          </div>
                          <div className="mt-2 h-1.5 w-full bg-[var(--line)]">
                            <div
                              className="h-full bg-[var(--accent)] transition-all duration-300"
                              style={{ width: `${inference.probsState[1] * 100}%` }}
                            />
                          </div>
                        </div>

                        <div className="border border-[var(--line)] bg-[var(--paper)] p-3.5">
                          <div className="text-xs text-[var(--ink-muted)]">Trait Experience Classification</div>
                          <div className="mt-1 flex items-baseline justify-between">
                            <span className="font-display text-xl font-medium text-[var(--ink)]">
                              {inference.predTrait === 1 ? 'Trained Practitioner' : 'Novice / Control'}
                            </span>
                            <span className="font-mono-num text-base font-semibold text-[var(--ochre)]">
                              {(inference.probsTrait[inference.predTrait] * 100).toFixed(1)}%
                            </span>
                          </div>
                          <div className="mt-2 h-1.5 w-full bg-[var(--line)]">
                            <div
                              className="h-full bg-[var(--ochre)] transition-all duration-300"
                              style={{ width: `${inference.probsTrait[1] * 100}%` }}
                            />
                          </div>
                        </div>
                      </div>

                      {/* 4-Class Posterior Distribution */}
                      <div>
                        <div className="mb-2 flex items-center justify-between text-xs">
                          <span className="font-medium text-[var(--ink)]">
                            Joint 4-Class State &times; Trait Posterior
                          </span>
                          {activeMeta.true4Class !== undefined && (
                            <span
                              className={`font-mono-num font-semibold ${
                                inference.pred4Class === activeMeta.true4Class
                                  ? 'text-[var(--accent)]'
                                  : 'text-[var(--ochre)]'
                              }`}
                            >
                              {inference.pred4Class === activeMeta.true4Class
                                ? '4-Class Exact Match'
                                : `Predicted ${CLASS_META[inference.pred4Class].key}`}
                            </span>
                          )}
                        </div>
                        <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                          {CLASS_META.map((cm, idx) => {
                            const prob = inference.probs4Class[idx] ?? 0;
                            const isPred = inference.pred4Class === idx;
                            return (
                              <div
                                key={cm.key}
                                className={`border p-2.5 ${
                                  isPred
                                    ? 'border-[var(--accent)] bg-[var(--accent-soft)]'
                                    : 'border-[var(--line)] bg-[var(--paper)]'
                                }`}
                              >
                                <div className="text-[11px] font-medium text-[var(--ink)]">{cm.short}</div>
                                <div className="mt-0.5 font-mono-num text-sm font-semibold text-[var(--ink)]">
                                  {(prob * 100).toFixed(1)}%
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      </div>

                      {/* Live Tri-Branch Attribution Explainability (NeuroMindNet-v2) */}
                      {inference.branchWeights4Class && (
                        <div className="border-t border-[var(--line)] pt-3.5">
                          <div className="mb-1.5 flex items-center justify-between text-xs">
                            <span className="font-medium text-[var(--ink)]">
                              Live Tri-Branch Gate Attribution (Calibrated v2)
                            </span>
                            <span className="font-mono-num text-[11px] text-[var(--ink-muted)]">
                              Temp {(inference.branchWeights4Class.temporal * 100).toFixed(1)}% · SPD{' '}
                              {(inference.branchWeights4Class.connectivity * 100).toFixed(1)}% · Spec{' '}
                              {(inference.branchWeights4Class.spectral * 100).toFixed(1)}%
                            </span>
                          </div>
                          <div className="flex h-2 w-full overflow-hidden border border-[var(--line)] bg-[var(--paper)]">
                            <div
                              style={{ width: `${inference.branchWeights4Class.temporal * 100}%` }}
                              className="bg-[var(--ink)] transition-all duration-300"
                              title="Temporal 250 Hz Transformer"
                            />
                            <div
                              style={{ width: `${inference.branchWeights4Class.connectivity * 100}%` }}
                              className="bg-[var(--accent)] transition-all duration-300"
                              title="5-Band SPD Connectivity"
                            />
                            <div
                              style={{ width: `${inference.branchWeights4Class.spectral * 100}%` }}
                              className="bg-[var(--ochre)] transition-all duration-300"
                              title="88-D Spectral Biomarkers"
                            />
                          </div>
                          <div className="mt-1.5 flex flex-wrap gap-4 text-[11px] text-[var(--ink-muted)]">
                            <span className="inline-flex items-center gap-1.5">
                              <span className="h-2 w-2 bg-[var(--ink)]" /> Temporal (250 Hz Transformer)
                            </span>
                            <span className="inline-flex items-center gap-1.5">
                              <span className="h-2 w-2 bg-[var(--accent)]" /> 5-Band SPD Connectivity
                            </span>
                            <span className="inline-flex items-center gap-1.5">
                              <span className="h-2 w-2 bg-[var(--ochre)]" /> 88-D Spectral Biomarkers
                            </span>
                          </div>
                        </div>
                      )}
                    </div>
                  )}

                  {isRunning && !inference && (
                    <div className="py-8 text-center text-xs text-[var(--ink-muted)]">
                      Initializing WebAssembly ONNX Runtime...
                    </div>
                  )}
                </section>

                {/* Plain-English Explainable AI Summary */}
                {inference && config && activeFeatures.length === 88 && (
                  <ExplainableAiPanel
                    config={config}
                    features88={activeFeatures}
                    inference={inference}
                    true4Class={activeMeta.true4Class}
                    sensitivity={sensitivity}
                    isSensitivityLoading={isSensitivityLoading}
                  />
                )}

                {/* EEG Oscilloscope */}
                {activeSignal.length > 0 && <EegOscilloscope signal={activeSignal} />}

                {/* Scalp Topography + Neurophysiological Biomarkers */}
                <div className="grid grid-cols-1 gap-4 md:grid-cols-12">
                  <div className="border border-[var(--line)] bg-[var(--paper-elevated)] p-4 md:col-span-5">
                    <div className="mb-2 flex items-center justify-between">
                      <span className="text-xs font-medium text-[var(--ink)]">Scalp Band Topography</span>
                      <div className="flex border border-[var(--line)] bg-[var(--paper)] p-0.5 text-[10px]">
                        {BAND_ORDER.map((b, idx) => (
                          <button
                            key={b}
                            onClick={() => setTopoBandIdx(idx)}
                            className={`px-1.5 py-0.5 uppercase ${
                              topoBandIdx === idx ? 'bg-[var(--accent)] text-white' : 'text-[var(--ink-muted)]'
                            }`}
                          >
                            {b[0]}
                          </button>
                        ))}
                      </div>
                    </div>
                    <div className="flex justify-center">
                      {activeTopo.length === 32 && <ScalpTopography topo32x5={activeTopo} bandIdx={topoBandIdx} size={196} />}
                    </div>
                  </div>

                  <div className="border border-[var(--line)] bg-[var(--paper-elevated)] p-4 md:col-span-7">
                    <div className="mb-2 border-b border-[var(--line)] pb-1.5 text-xs font-medium text-[var(--ink)]">
                      Extracted Neurophysiological Biomarkers (88-D Subset)
                    </div>
                    <div className="divide-y divide-[var(--line)] text-xs">
                      {keyBiomarkers.map((row) => (
                        <div key={row.label} className="py-1.5">
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-[var(--ink)]">{row.label}</span>
                            <span className="font-mono-num font-medium text-[var(--ink)]">{row.value}</span>
                          </div>
                          {BIOMARKER_PLAIN_ENGLISH[row.label] && (
                            <div className="mt-0.5 text-[10px] text-[var(--ink-muted)]">
                              {BIOMARKER_PLAIN_ENGLISH[row.label]}
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}

        {tab === 'benchmarks' && benchmarks && <ResearchBenchmarkView data={benchmarks} />}
        {tab === 'methodology' && <MethodologyView />}
      </main>
    </div>
  );
}

export default App;
