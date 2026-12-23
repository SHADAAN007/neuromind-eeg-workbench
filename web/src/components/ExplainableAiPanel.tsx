import { HelpCircle, MessageSquareText, Sparkles } from 'lucide-react';
import { generatePlainEnglishExplanation } from '../lib/explainAi';
import type { InferenceResult, ModelConfig, SensitivityItem } from '../lib/onnxInference';

interface ExplainableAiPanelProps {
  config: ModelConfig;
  features88: number[];
  inference: InferenceResult;
  true4Class?: number;
  sensitivity: SensitivityItem[] | null;
  isSensitivityLoading: boolean;
}

const STATUS_BADGE_CLASS = {
  higher: 'border-[var(--accent)]/40 bg-[var(--accent-soft)] text-[var(--accent)]',
  'slightly higher': 'border-[var(--accent)]/30 bg-[var(--accent-soft)] text-[var(--accent)]',
  typical: 'border-[var(--line)] bg-[var(--paper-elevated)] text-[var(--ink-muted)]',
  'slightly lower': 'border-[var(--ochre)]/30 bg-[var(--ochre-soft)] text-[var(--ochre)]',
  lower: 'border-[var(--ochre)]/40 bg-[var(--ochre-soft)] text-[var(--ochre)]',
} as const;

export function ExplainableAiPanel({
  config,
  features88,
  inference,
  true4Class,
  sensitivity,
  isSensitivityLoading,
}: ExplainableAiPanelProps) {
  const xai = generatePlainEnglishExplanation({
    inference,
    features88,
    config,
    true4Class,
    sensitivity,
  });

  const maxAbsDelta = Math.max(
    ...xai.topDrivers.map((d) => Math.abs(d.deltaProb)),
    0.02
  );

  return (
    <section
      aria-label="Plain-English Explainable AI Summary"
      className="border border-[var(--line)] bg-[var(--paper-elevated)] p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--line)] pb-3">
        <div className="flex items-center gap-2">
          <MessageSquareText className="h-4 w-4 text-[var(--accent)]" />
          <h2 className="font-display text-lg font-medium text-[var(--ink)]">
            Explainable AI · Plain-English Reading
          </h2>
        </div>
        <span className="border border-[var(--accent)]/30 bg-[var(--accent-soft)] px-2.5 py-0.5 text-[11px] font-medium text-[var(--accent)]">
          {xai.confidenceLabel}
        </span>
      </div>

      {/* Main plain-English narrative */}
      <div className="mt-4 space-y-2.5 border-l-2 border-[var(--accent)] bg-[var(--paper)] px-4 py-3">
        <div className="text-xs font-semibold uppercase tracking-wide text-[var(--accent)]">
          {xai.headline}
        </div>
        <p className="text-sm leading-relaxed text-[var(--ink)]">{xai.summary}</p>
        <p className="text-xs leading-relaxed text-[var(--ink-muted)]">
          <strong className="font-medium text-[var(--ink)]">How sure is it?</strong>{' '}
          {xai.confidenceSentence}
        </p>
        <p className="text-xs leading-relaxed text-[var(--ink-muted)]">
          <strong className="font-medium text-[var(--ink)]">Do the models agree?</strong>{' '}
          {xai.agreementSentence}
          {xai.groundTruthSentence ? ` ${xai.groundTruthSentence}` : ''}
        </p>
      </div>

      {/* Two-column breakdown: Decision Pathway + Brainwave Meaning */}
      <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-12">
        {/* Pathway explanation */}
        <div className="space-y-3 md:col-span-6">
          <div className="border border-[var(--line)] bg-[var(--paper)] p-3.5">
            <div className="mb-1 flex items-center gap-1.5 text-xs font-semibold text-[var(--ink)]">
              <Sparkles className="h-3.5 w-3.5 text-[var(--accent)]" />
              What the AI Paid Most Attention To
            </div>
            <p className="text-xs leading-relaxed text-[var(--ink-muted)]">{xai.branchSummary}</p>
            {xai.closestProfile && (
              <p className="mt-2 border-t border-[var(--line)] pt-2 text-[11px] leading-relaxed text-[var(--ink-muted)]">
                <strong className="font-medium text-[var(--ink)]">Closest average brainwave group:</strong>{' '}
                {xai.closestProfile.similarityNote}
              </p>
            )}
          </div>

          {/* Real ONNX occlusion sensitivity */}
          <div className="border border-[var(--line)] bg-[var(--paper)] p-3.5">
            <div className="mb-1 flex items-center justify-between gap-2">
              <span className="text-xs font-semibold text-[var(--ink)]">
                Which Brainwave Groups Moved the Verdict?
              </span>
              <span className="text-[10px] text-[var(--ink-muted)]">Live ONNX test</span>
            </div>
            <p className="mb-2.5 text-[11px] leading-snug text-[var(--ink-muted)]">
              We temporarily set each wave group to the dataset average inside the browser Spectral model to see how much the predicted score shifts.
            </p>

            {isSensitivityLoading && xai.topDrivers.length === 0 ? (
              <div className="py-3 text-xs text-[var(--ink-muted)]">
                Computing live brainwave influence...
              </div>
            ) : (
              <div className="space-y-2.5">
                {xai.topDrivers.map((d) => {
                  const pctWidth = Math.min(100, (Math.abs(d.deltaProb) / maxAbsDelta) * 100);
                  const isPositive = d.deltaProb >= 0;
                  return (
                    <div key={d.groupId} className="space-y-1">
                      <div className="flex items-baseline justify-between gap-2 text-[11px]">
                        <span className="font-medium text-[var(--ink)]">{d.label}</span>
                        <span
                          className={`font-mono-num font-medium ${
                            Math.abs(d.deltaProb) < 0.002
                              ? 'text-[var(--ink-muted)]'
                              : isPositive
                                ? 'text-[var(--accent)]'
                                : 'text-[var(--ochre)]'
                          }`}
                        >
                          {d.impactText}
                        </span>
                      </div>
                      <div className="h-1.5 w-full overflow-hidden bg-[var(--line)]">
                        <div
                          className={`h-full transition-all duration-300 ${
                            isPositive ? 'bg-[var(--accent)]' : 'bg-[var(--ochre)]'
                          }`}
                          style={{ width: `${Math.max(pctWidth, 2)}%` }}
                        />
                      </div>
                      <div className="text-[10px] leading-snug text-[var(--ink-muted)]">
                        {d.plainMeaning}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>

        {/* Plain-English reading of standout biomarkers */}
        <div className="border border-[var(--line)] bg-[var(--paper)] p-3.5 md:col-span-6">
          <div className="mb-1 text-xs font-semibold text-[var(--ink)]">
            Standout Brainwave Signals in Everyday Language
          </div>
          <p className="mb-2.5 text-[11px] leading-snug text-[var(--ink-muted)]">
            The 4 signals that stand out most from the average recording in this dataset.
          </p>
          <div className="divide-y divide-[var(--line)]">
            {xai.signalNotes.map((note) => (
              <div key={note.key} className="py-2.5 first:pt-1 last:pb-0">
                <div className="flex flex-wrap items-center justify-between gap-1.5">
                  <span className="text-xs font-medium text-[var(--ink)]">{note.label}</span>
                  <div className="flex items-center gap-1.5">
                    <span className="font-mono-num text-[11px] text-[var(--ink-muted)]">
                      {note.valueText}
                    </span>
                    <span
                      className={`border px-1.5 py-0.5 text-[10px] font-medium capitalize ${STATUS_BADGE_CLASS[note.status]}`}
                    >
                      {note.status}
                    </span>
                  </div>
                </div>
                <p className="mt-1 text-[11px] leading-relaxed text-[var(--ink-muted)]">
                  {note.explanation}
                </p>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Friendly collapsible guide */}
      <details className="mt-3.5 border-t border-[var(--line)] pt-2.5 text-xs text-[var(--ink-muted)]">
        <summary className="inline-flex cursor-pointer items-center gap-1.5 font-medium text-[var(--ink)] hover:text-[var(--accent)]">
          <HelpCircle className="h-3.5 w-3.5" />
          What do “State”, “Trait”, and “Confidence” mean? (Quick plain-English guide)
        </summary>
        <div className="mt-2 grid grid-cols-1 gap-3 text-[11px] leading-relaxed sm:grid-cols-3">
          <div>
            <strong className="text-[var(--ink)]">State (right now):</strong> Tells whether the
            person’s brainwaves look like active meditation or ordinary resting/mind-wandering during
            this specific 5-second clip.
          </div>
          <div>
            <strong className="text-[var(--ink)]">Trait (experience level):</strong> Tells whether
            the overall signal pattern resembles a long-term trained meditator or a novice/control
            participant.
          </div>
          <div>
            <strong className="text-[var(--ink)]">Keep in mind:</strong> This runs 100% locally as a
            research demo on short 5-second EEG slices. It explains patterns mathematically — it is{' '}
            <em>not</em> a medical diagnosis or clinical test.
          </div>
        </div>
      </details>
    </section>
  );
}
