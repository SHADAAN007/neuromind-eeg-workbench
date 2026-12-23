import { useState } from 'react';
import { ScalpTopography } from './ScalpTopography';
import { BAND_ORDER } from '../lib/eegDsp';

export interface AblationStage {
  name: string;
  inter_cv_acc: number;
  inter_cv_std: number;
  inter_cv_f1: number;
  held_out_acc_mean: number;
  held_out_acc_std: number;
  external_acc_mean: number;
  external_acc_std: number;
}

export interface BenchmarkData {
  architecture_version?: string;
  compute_backend?: string;
  dataset_splits: Record<
    string,
    {
      name: string;
      n_epochs: number;
      n_subjects: number;
      class_4_counts: Record<string, number>;
      state_counts: { rest: number; meditation: number };
      trait_counts: { novice: number; trained: number };
      source_epoch_counts: Record<string, number>;
    }
  >;
  tasks: Array<{ id: string; label: string; n_classes: number }>;
  models: string[];
  shang_2023_reference: Record<
    string,
    { inter_fbcsp: number; inter_scnn: number; inter_dcnn: number; mix_scnn: number; mix_dcnn: number }
  >;
  inter_subject_5fold_cv: Record<
    string,
    Record<string, { mean_acc: number; std_acc: number; mean_f1: number; mean_auc: number }>
  >;
  mix_subject_5fold_cv: Record<string, Record<string, { mean_acc: number; mean_f1: number }>>;
  sealed_held_out_test: Record<
    string,
    Record<string, { accuracy: number; macro_f1: number; roc_auc: number; ece?: number; confusion_matrix: number[][] }>
  >;
  external_ds001787_test: Record<
    string,
    Record<string, { accuracy: number; macro_f1: number; roc_auc: number; ece?: number; confusion_matrix: number[][] }>
  >;
  ablation_study?: Record<string, { label: string; stages: Record<string, AblationStage> }>;
  all_state_trait_neuromind: {
    held_out: { accuracy: number; macro_f1: number; roc_auc: number };
    external: { accuracy: number; macro_f1: number; roc_auc: number };
  };
  unified_multitask_v2?: {
    held_out: Record<string, { accuracy: number }>;
    external: Record<string, { accuracy: number }>;
  };
  branch_attribution?: {
    held_out_mean: { temporal: number; connectivity: number; spectral: number };
    external_mean: { temporal: number; connectivity: number; spectral: number };
    by_state_held_out: Record<string, { temporal: number; connectivity: number; spectral: number }>;
  };
  ea_ablation: Record<string, { no_ea_mean: number; with_ea_mean: number; external_no_ea?: number; external_with_ea?: number }>;
  subject_transfer: { n_subjects: number; mean_pre_acc: number; mean_transfer_acc: number };
  cca_feature_analysis: Array<{
    state: string;
    n_epochs: number;
    neuromind_delta_alpha_r: number;
    neuromind_delta_beta_r: number;
    shallow_delta_alpha_r: number;
    shallow_delta_beta_r: number;
    chance_noise_r: number;
  }>;
  statistical_tests: Record<string, unknown>;
  group_topographies_32x5: Record<string, number[][]>;
}

interface Props {
  data: BenchmarkData;
}

type EvalView = 'inter' | 'heldout' | 'external' | 'mix';

export function ResearchBenchmarkView({ data }: Props) {
  const [evalView, setEvalView] = useState<EvalView>('inter');
  const [selectedTask, setSelectedTask] = useState<string>('trait_meditation');
  const [ablationTask, setAblationTask] = useState<string>('four_class');
  const [topoBand, setTopoBand] = useState<number>(2); // Alpha default

  const getMetricCell = (taskId: string, model: string): string => {
    if (evalView === 'inter') {
      const m = data.inter_subject_5fold_cv[taskId]?.[model];
      return m ? `${(m.mean_acc * 100).toFixed(1)}%` : '—';
    }
    if (evalView === 'mix') {
      const m = data.mix_subject_5fold_cv[taskId]?.[model];
      return m ? `${(m.mean_acc * 100).toFixed(1)}%` : '—';
    }
    if (evalView === 'heldout') {
      const m = data.sealed_held_out_test[taskId]?.[model];
      return m ? `${(m.accuracy * 100).toFixed(1)}%` : '—';
    }
    const m = data.external_ds001787_test[taskId]?.[model];
    return m ? `${(m.accuracy * 100).toFixed(1)}%` : '—';
  };

  const cmSource =
    evalView === 'external'
      ? data.external_ds001787_test[selectedTask]?.NeuroMindNet
      : data.sealed_held_out_test[selectedTask]?.NeuroMindNet;

  const splitSummary = [
    data.dataset_splits.train_val,
    data.dataset_splits.held_out_test,
    data.dataset_splits.external_ds001787,
  ].filter(Boolean);

  const statRows = Object.entries(data.statistical_tests).filter(([k]) => k !== 'mcnemar_tests') as Array<
    [string, { U?: number; H?: number; W?: number; p_value: number; mean_diff_pp?: number }]
  >;

  const activeAblation = data.ablation_study?.[ablationTask];

  return (
    <div className="space-y-8">
      {/* Corpus & Strict 3-Tier Partition Summary */}
      <section className="border border-[var(--line)] bg-[var(--paper-elevated)]">
        <div className="border-b border-[var(--line)] px-5 py-3.5">
          <h2 className="font-display text-xl font-medium text-[var(--ink)]">
            Multi-Source Harmonized Corpus &amp; Zero-Leakage Splits
          </h2>
          <p className="mt-0.5 text-sm text-[var(--ink-muted)]">
            32 canonical 10-20 channels at 250 Hz (1–45 Hz bandpass, 50/100 Hz notch, CAR, 5 s epochs) · Executed on{' '}
            <span className="font-mono-num text-[var(--ink)]">{data.compute_backend ?? 'Kaggle Tesla T4'}</span>.
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-[var(--line)] bg-[var(--paper)] text-xs uppercase tracking-wider text-[var(--ink-muted)]">
                <th className="px-5 py-2.5 font-medium">Partition</th>
                <th className="px-4 py-2.5 font-medium">Subjects</th>
                <th className="px-4 py-2.5 font-medium">Total Epochs</th>
                <th className="px-4 py-2.5 font-medium">Rest / Med</th>
                <th className="px-4 py-2.5 font-medium">Novice / Trained</th>
                <th className="px-4 py-2.5 font-medium">Sources</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--line)] font-mono-num text-xs">
              {splitSummary.map((sp) => (
                <tr key={sp.name}>
                  <td className="px-5 py-3 font-sans text-sm font-medium text-[var(--ink)]">{sp.name}</td>
                  <td className="px-4 py-3">{sp.n_subjects}</td>
                  <td className="px-4 py-3 font-semibold text-[var(--ink)]">{sp.n_epochs.toLocaleString()}</td>
                  <td className="px-4 py-3">
                    {sp.state_counts.rest} / {sp.state_counts.meditation}
                  </td>
                  <td className="px-4 py-3">
                    {sp.trait_counts.novice} / {sp.trait_counts.trained}
                  </td>
                  <td className="px-4 py-3 text-[var(--ink-muted)]">
                    {Object.entries(sp.source_epoch_counts)
                      .map(([k, v]) => `${k}: ${v}`)
                      .join(' · ')}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Main Model x Task Benchmark Matrix */}
      <section className="border border-[var(--line)] bg-[var(--paper-elevated)]">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[var(--line)] px-5 py-3.5">
          <div>
            <h2 className="font-display text-xl font-medium text-[var(--ink)]">
              {data.models.length}-Model Benchmark Across All 6 State &amp; Trait Tasks
            </h2>
            <p className="mt-0.5 text-sm text-[var(--ink-muted)]">
              Full-resolution 250 Hz comparison against Shang et al. (2023) baselines and NeuroMindNet-v1.
            </p>
          </div>
          <div className="flex border border-[var(--line)] bg-[var(--paper)] p-0.5 text-xs">
            {(
              [
                ['inter', 'Inter-Subject 5-Fold CV'],
                ['heldout', 'Sealed Held-Out Test'],
                ['external', 'External ds001787'],
                ['mix', 'Mix-Subject 5-Fold CV'],
              ] as Array<[EvalView, string]>
            ).map(([k, label]) => (
              <button
                key={k}
                onClick={() => setEvalView(k)}
                className={`px-3 py-1.5 font-medium transition-colors ${
                  evalView === k ? 'bg-[var(--accent)] text-white' : 'text-[var(--ink-muted)] hover:text-[var(--ink)]'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-[var(--line)] bg-[var(--paper)] uppercase tracking-wider text-[var(--ink-muted)]">
                <th className="px-4 py-2.5 font-medium">Task</th>
                <th className="px-3 py-2.5 font-medium">Shang &apos;23 Ref</th>
                {data.models.map((m) => (
                  <th
                    key={m}
                    className={`px-3 py-2.5 font-medium ${
                      m === 'NeuroMindNet' ? 'bg-[var(--accent-soft)] text-[var(--accent)]' : ''
                    }`}
                  >
                    {m === 'NeuroMindNet' ? 'NeuroMind-v2' : m}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--line)] font-mono-num">
              {data.tasks.map((task) => {
                const ref = data.shang_2023_reference[task.id];
                const refStr = ref
                  ? evalView === 'mix'
                    ? `${ref.mix_dcnn.toFixed(1)}% (DCNN)`
                    : `${ref.inter_fbcsp.toFixed(1)}% / ${ref.inter_scnn.toFixed(1)}%`
                  : '—';
                return (
                  <tr key={task.id} className="hover:bg-[var(--paper)]">
                    <td className="px-4 py-2.5 font-sans text-xs font-medium text-[var(--ink)]">{task.label}</td>
                    <td className="px-3 py-2.5 text-[var(--ink-muted)]">{refStr}</td>
                    {data.models.map((m) => (
                      <td
                        key={m}
                        className={`px-3 py-2.5 ${
                          m === 'NeuroMindNet' ? 'bg-[var(--accent-soft)] font-semibold text-[var(--accent)]' : ''
                        }`}
                      >
                        {getMetricCell(task.id, m)}
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <div className="border-t border-[var(--line)] px-5 py-2.5 text-xs text-[var(--ink-muted)]">
          Shang &apos;23 Ref column shows published Inter-Subject (FBCSP / Shallow ConvNet) on N=11 MBSR subjects, or Mix-Subject Deep ConvNet when Mix-Subject tab is active.
        </div>
      </section>

      {/* Progressive 5-Stage Ablation Study */}
      {data.ablation_study && activeAblation && (
        <section className="border border-[var(--line)] bg-[var(--paper-elevated)]">
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-[var(--line)] px-5 py-3.5">
            <div>
              <h2 className="font-display text-xl font-medium text-[var(--ink)]">
                5-Stage Progressive Ablation Study (3-Seed Mean &plusmn; SD)
              </h2>
              <p className="mt-0.5 text-sm text-[var(--ink-muted)]">
                Isolating each architectural and training innovation across 5-Fold Inter-Subject CV, Sealed Held-Out, and External Cross-Cohort transfer.
              </p>
            </div>
            <div className="flex border border-[var(--line)] bg-[var(--paper)] p-0.5 text-xs">
              {Object.entries(data.ablation_study).map(([tid, item]) => (
                <button
                  key={tid}
                  onClick={() => setAblationTask(tid)}
                  className={`px-2.5 py-1.5 font-medium transition-colors ${
                    ablationTask === tid ? 'bg-[var(--ink)] text-[var(--paper)]' : 'text-[var(--ink-muted)] hover:text-[var(--ink)]'
                  }`}
                >
                  {item.label.split(' ')[0]} {tid.includes('resting') ? '(Rest)' : tid.includes('meditation') ? '(Med)' : ''}
                </button>
              ))}
            </div>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-[var(--line)] bg-[var(--paper)] uppercase tracking-wider text-[var(--ink-muted)]">
                  <th className="px-5 py-2.5 font-medium">Ablation Configuration</th>
                  <th className="px-4 py-2.5 font-medium">Inter-Subject 5-Fold CV</th>
                  <th className="px-4 py-2.5 font-medium">Sealed Held-Out (3-Seed)</th>
                  <th className="px-4 py-2.5 font-medium">External ds001787 (3-Seed)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--line)] font-mono-num">
                {Object.entries(activeAblation.stages).map(([cid, st]) => (
                  <tr key={cid} className={cid === 'A4_plus_ea' || cid === 'A3_plus_grl_mixup' ? 'bg-[var(--accent-soft)]/50' : ''}>
                    <td className="px-5 py-2.5 font-sans text-xs font-medium text-[var(--ink)]">{st.name}</td>
                    <td className="px-4 py-2.5">
                      {(st.inter_cv_acc * 100).toFixed(1)}% &plusmn; {(st.inter_cv_std * 100).toFixed(1)}%
                    </td>
                    <td className="px-4 py-2.5 font-semibold text-[var(--ink)]">
                      {(st.held_out_acc_mean * 100).toFixed(1)}% &plusmn; {(st.held_out_acc_std * 100).toFixed(1)}%
                    </td>
                    <td className="px-4 py-2.5 font-semibold text-[var(--accent)]">
                      {(st.external_acc_mean * 100).toFixed(1)}% &plusmn; {(st.external_acc_std * 100).toFixed(1)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Confusion Matrix + Statistical Tests & Transfer / Branch Attribution */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section className="border border-[var(--line)] bg-[var(--paper-elevated)] p-5">
          <div className="flex items-center justify-between gap-2 border-b border-[var(--line)] pb-3">
            <div>
              <h3 className="font-display text-lg font-medium text-[var(--ink)]">
                NeuroMindNet-v2 Confusion Matrix
              </h3>
              <p className="text-xs text-[var(--ink-muted)]">
                {evalView === 'external' ? 'External Independent Cohort (ds001787)' : 'Sealed Unseen Held-Out Subjects'}
              </p>
            </div>
            <select
              value={selectedTask}
              onChange={(e) => setSelectedTask(e.target.value)}
              className="border border-[var(--line)] bg-[var(--paper)] px-2.5 py-1 text-xs text-[var(--ink)]"
            >
              {data.tasks.map((t) => (
                <option key={t.id} value={t.id}>
                  {t.label}
                </option>
              ))}
            </select>
          </div>

          {cmSource && (
            <div className="mt-4 space-y-4">
              <div className="grid grid-cols-3 gap-3 font-mono-num text-xs">
                <div className="border border-[var(--line)] bg-[var(--paper)] p-3">
                  <div className="text-[var(--ink-muted)]">Accuracy</div>
                  <div className="mt-0.5 text-lg font-semibold text-[var(--accent)]">
                    {(cmSource.accuracy * 100).toFixed(2)}%
                  </div>
                </div>
                <div className="border border-[var(--line)] bg-[var(--paper)] p-3">
                  <div className="text-[var(--ink-muted)]">Macro F1</div>
                  <div className="mt-0.5 text-lg font-semibold text-[var(--ink)]">
                    {(cmSource.macro_f1 * 100).toFixed(2)}%
                  </div>
                </div>
                <div className="border border-[var(--line)] bg-[var(--paper)] p-3">
                  <div className="text-[var(--ink-muted)]">ROC-AUC</div>
                  <div className="mt-0.5 text-lg font-semibold text-[var(--ink)]">
                    {Number.isFinite(cmSource.roc_auc) ? cmSource.roc_auc.toFixed(3) : '—'}
                  </div>
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full border-collapse text-center font-mono-num text-xs">
                  <thead>
                    <tr className="text-[var(--ink-muted)]">
                      <th className="p-2 text-left">True \ Pred</th>
                      {cmSource.confusion_matrix.map((_, j) => (
                        <th key={j} className="p-2">
                          C{j}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {cmSource.confusion_matrix.map((row, i) => (
                      <tr key={i} className="border-t border-[var(--line)]">
                        <td className="p-2 text-left font-medium text-[var(--ink)]">Class {i}</td>
                        {row.map((val, j) => (
                          <td
                            key={j}
                            className={`p-2 ${
                              i === j ? 'bg-[var(--accent-soft)] font-semibold text-[var(--accent)]' : 'text-[var(--ink-muted)]'
                            }`}
                          >
                            {val}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </section>

        <section className="border border-[var(--line)] bg-[var(--paper-elevated)] p-5">
          <h3 className="border-b border-[var(--line)] pb-3 font-display text-lg font-medium text-[var(--ink)]">
            Statistical Significance, Multi-Task &amp; Subject-Transfer
          </h3>
          <div className="mt-4 space-y-2.5 text-xs">
            <div className="flex items-center justify-between border-b border-[var(--line)] pb-2">
              <span className="text-[var(--ink-muted)]">
                Subject-Transfer Fine-Tuning (N={data.subject_transfer.n_subjects}, 20% Calib)
              </span>
              <span className="font-mono-num font-semibold text-[var(--ink)]">
                {(data.subject_transfer.mean_pre_acc * 100).toFixed(1)}% &rarr;{' '}
                <span className="text-[var(--accent)]">{(data.subject_transfer.mean_transfer_acc * 100).toFixed(1)}%</span>
              </span>
            </div>
            {data.unified_multitask_v2 && (
              <div className="flex items-center justify-between border-b border-[var(--line)] pb-2">
                <span className="text-[var(--ink-muted)]">Unified Multi-Task v2 Trait (Held-Out / External)</span>
                <span className="font-mono-num font-semibold text-[var(--accent)]">
                  {(data.unified_multitask_v2.held_out.trait_all.accuracy * 100).toFixed(1)}% /{' '}
                  {(data.unified_multitask_v2.external.trait_all.accuracy * 100).toFixed(1)}%
                </span>
              </div>
            )}
            {data.branch_attribution && (
              <div className="flex items-center justify-between border-b border-[var(--line)] pb-2">
                <span className="text-[var(--ink-muted)]">External Gate Shift (Temp / SPD / Spec)</span>
                <span className="font-mono-num text-[var(--ink)]">
                  {(data.branch_attribution.external_mean.temporal * 100).toFixed(1)}% /{' '}
                  {(data.branch_attribution.external_mean.connectivity * 100).toFixed(1)}% /{' '}
                  {(data.branch_attribution.external_mean.spectral * 100).toFixed(1)}%
                </span>
              </div>
            )}
            {statRows.map(([testName, res]) => (
              <div key={testName} className="flex items-center justify-between border-b border-[var(--line)] pb-2">
                <span className="text-[var(--ink-muted)]">{testName.replace(/_/g, ' ')}</span>
                <span
                  className={`font-mono-num ${
                    res.p_value < 0.05 ? 'font-semibold text-[var(--accent)]' : 'text-[var(--ink)]'
                  }`}
                >
                  {res.W !== undefined
                    ? `W=${res.W.toFixed(0)} (${res.mean_diff_pp && res.mean_diff_pp > 0 ? '+' : ''}${res.mean_diff_pp?.toFixed(2)}pp)`
                    : res.U !== undefined
                      ? `U=${res.U.toFixed(1)}`
                      : `H=${res.H?.toFixed(2)}`}{' '}
                  · p={res.p_value < 0.001 ? res.p_value.toExponential(2) : res.p_value.toFixed(4)}
                </span>
              </div>
            ))}
          </div>
        </section>
      </div>

      {/* CCA Feature Correlation (Table 7) & 4-Class Group Scalp Topographies (Fig. 6) */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <section className="border border-[var(--line)] bg-[var(--paper-elevated)] p-5">
          <h3 className="border-b border-[var(--line)] pb-3 font-display text-lg font-medium text-[var(--ink)]">
            Canonical Correlation Analysis (Shang et al. Table 7)
          </h3>
          <p className="mt-2 text-xs text-[var(--ink-muted)]">
            Correlation (r) between penultimate NeuroMindNet-v2 features and handcrafted neurophysiological &delta;/&alpha; &amp; &delta;/&beta; ROI ratios vs white-noise chance level.
          </p>
          <div className="mt-3 overflow-x-auto">
            <table className="w-full text-left font-mono-num text-xs">
              <thead>
                <tr className="border-b border-[var(--line)] text-[var(--ink-muted)]">
                  <th className="py-2">Mental State</th>
                  <th className="py-2">NeuroMind &delta;/&alpha;</th>
                  <th className="py-2">NeuroMind &delta;/&beta;</th>
                  <th className="py-2">Shallow &delta;/&alpha;</th>
                  <th className="py-2">Chance</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--line)]">
                {data.cca_feature_analysis.map((row) => (
                  <tr key={row.state}>
                    <td className="py-2 font-sans font-medium text-[var(--ink)]">{row.state}</td>
                    <td className="py-2 font-semibold text-[var(--accent)]">{row.neuromind_delta_alpha_r.toFixed(3)}</td>
                    <td className="py-2 font-semibold text-[var(--accent)]">{row.neuromind_delta_beta_r.toFixed(3)}</td>
                    <td className="py-2">{row.shallow_delta_alpha_r.toFixed(3)}</td>
                    <td className="py-2 text-[var(--ink-muted)]">{row.chance_noise_r.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="border border-[var(--line)] bg-[var(--paper-elevated)] p-5">
          <div className="flex items-center justify-between border-b border-[var(--line)] pb-3">
            <div>
              <h3 className="font-display text-lg font-medium text-[var(--ink)]">
                Unseen Group Scalp Topographies
              </h3>
              <p className="text-xs text-[var(--ink-muted)]">Held-out subject grand-average band distributions</p>
            </div>
            <div className="flex border border-[var(--line)] bg-[var(--paper)] p-0.5 text-xs">
              {BAND_ORDER.map((b, idx) => (
                <button
                  key={b}
                  onClick={() => setTopoBand(idx)}
                  className={`px-2 py-1 uppercase ${
                    topoBand === idx ? 'bg-[var(--accent)] text-white' : 'text-[var(--ink-muted)]'
                  }`}
                >
                  {b}
                </button>
              ))}
            </div>
          </div>
          <div className="mt-4 grid grid-cols-2 gap-4 sm:grid-cols-4">
            {['REST_NOVICE', 'MED_NOVICE', 'REST_EXPERT', 'MED_EXPERT'].map(
              (cname) =>
                data.group_topographies_32x5[cname] && (
                  <ScalpTopography
                    key={cname}
                    topo32x5={data.group_topographies_32x5[cname]}
                    bandIdx={topoBand}
                    size={135}
                    title={cname}
                  />
                )
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
