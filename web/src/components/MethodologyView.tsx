export function MethodologyView() {
  return (
    <div className="space-y-6">
      <section className="border border-[var(--line)] bg-[var(--paper-elevated)] p-6">
        <h2 className="font-display text-2xl font-medium text-[var(--ink)]">
          Solving the Inter-Subject Generalization Gap in Shang et al. (2023)
        </h2>
        <p className="mt-2 max-w-3xl text-sm leading-relaxed text-[var(--ink-muted)]">
          In the foundational study by Shang et al. (2023, <em>Frontiers in Human Neuroscience</em>), end-to-end Shallow and Deep
          ConvNets reached 95–99% accuracy under mix-subject and intra-subject splits on 11 MBSR practitioners, yet collapsed to
          chance levels (35.9–60.7% binary, 23.9–30.1% 4-class) under leave-one-subject-out evaluation because raw convolutional
          filters memorized subject-specific spatial patterns. Shang et al. Section 5 explicitly called for larger multi-center
          cohorts, self-supervised EEG pretraining, and subject-invariant representation learning.
        </p>

        <div className="mt-6 grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4">
          <div className="border border-[var(--line)] bg-[var(--paper)] p-4">
            <div className="font-mono-num text-xs uppercase tracking-wider text-[var(--accent)]">01 · Multi-Cohort Corpus</div>
            <h3 className="mt-1 font-display text-lg font-medium text-[var(--ink)]">119 Subjects · 3 Studies</h3>
            <p className="mt-1.5 text-xs leading-relaxed text-[var(--ink-muted)]">
              Harmonizes OpenNeuro <code className="font-mono-num">ds003969</code> and{' '}
              <code className="font-mono-num">ds003816</code> across a strict subject-disjoint train/val (77 subjects) and sealed
              held-out test set (20 subjects), plus independent external cohort <code className="font-mono-num">ds001787</code>{' '}
              (22 subjects from a separate lab and headset).
            </p>
          </div>

          <div className="border border-[var(--line)] bg-[var(--paper)] p-4">
            <div className="font-mono-num text-xs uppercase tracking-wider text-[var(--accent)]">02 · Tri-Branch RGA</div>
            <h3 className="mt-1 font-display text-lg font-medium text-[var(--ink)]">Temporal + SPD + Spectral</h3>
            <p className="mt-1.5 text-xs leading-relaxed text-[var(--ink-muted)]">
              Branch 1 runs full-res 250 Hz multi-scale convs (15/31/63 taps) + SE + 2-layer Transformer. Branch 2 computes
              trace-normalized 5-band SPD covariance matrices with SPDNet BiMap projections (gain-invariant functional connectivity).
              Branch 3 encodes 88 neurophysiological biomarkers via an interpretable 3-way softmax gate.
            </p>
          </div>

          <div className="border border-[var(--line)] bg-[var(--paper)] p-4">
            <div className="font-mono-num text-xs uppercase tracking-wider text-[var(--accent)]">03 · SSL + Adversarial GRL</div>
            <h3 className="mt-1 font-display text-lg font-medium text-[var(--ink)]">Subject-Invariant Learning</h3>
            <p className="mt-1.5 text-xs leading-relaxed text-[var(--ink-muted)]">
              Pretrained via Masked-EEG Autoencoding (EEG-MAE, 40% temporal patch masking on unlabeled train_val epochs), then
              fine-tuned with a Gradient Reversal Layer (DANN) erasing subject identity, branch dropout, Subject-Mixup,
              Temperature Scaling calibration, and optional zero-label Test-Time Euclidean Alignment (EA).
            </p>
          </div>

          <div className="border border-[var(--line)] bg-[var(--paper)] p-4">
            <div className="font-mono-num text-xs uppercase tracking-wider text-[var(--accent)]">04 · Client WebAssembly</div>
            <h3 className="mt-1 font-display text-lg font-medium text-[var(--ink)]">Zero-Backend Opset-17 ONNX</h3>
            <p className="mt-1.5 text-xs leading-relaxed text-[var(--ink-muted)]">
              All DSP (CAR, 512-pt Hann Radix-2 FFT Welch PSD, band ratios, coherence) and calibrated tri-branch ONNX inference
              (returning both class posteriors and live branch attribution gates) execute locally via{' '}
              <code className="font-mono-num">onnxruntime-web</code> with &lt;6&times;10<sup>&minus;6</sup> parity vs PyTorch.
            </p>
          </div>
        </div>
      </section>

      <section className="border border-[var(--line)] bg-[var(--paper-elevated)] p-6">
        <h3 className="font-display text-lg font-medium text-[var(--ink)]">
          Canonical 32-Channel 10-20 Montage &amp; 88-Feature Specification
        </h3>
        <div className="mt-3 grid grid-cols-1 gap-4 text-xs md:grid-cols-2">
          <div className="border border-[var(--line)] bg-[var(--paper)] p-4">
            <div className="font-medium text-[var(--ink)]">Standardized Preprocessing</div>
            <ul className="mt-2 list-disc space-y-1 pl-4 text-[var(--ink-muted)]">
              <li>32 exact 10-20 electrodes common across ds003969, ds003816, and ds001787</li>
              <li>Resampled to 250 Hz, 1–45 Hz 4th-order Butterworth bandpass + 50/100 Hz notch</li>
              <li>Bad-channel spherical interpolation + Common Average Reference (CAR)</li>
              <li>5-second non-overlapping epochs ([32, 1250]), artifact rejection (&gt;350 &mu;V p2p)</li>
            </ul>
          </div>
          <div className="border border-[var(--line)] bg-[var(--paper)] p-4">
            <div className="font-medium text-[var(--ink)]">88-Dimensional Neurophysiological Vector</div>
            <ul className="mt-2 list-disc space-y-1 pl-4 text-[var(--ink-muted)]">
              <li>60 regional log-absolute &amp; relative powers across &delta;, &theta;, &alpha;, &beta;, &gamma; (6 ROIs)</li>
              <li>20 Shang et al. Table 7 band ratios (&delta;/&alpha;, &delta;/&beta;, &theta;/&alpha;, &theta;/&beta;, &alpha;/&beta;)</li>
              <li>Frontal Alpha Asymmetry (log F4 &alpha; &minus; log F3 &alpha;) &amp; Frontal Midline Theta (Fz, AFz)</li>
              <li>Posterior Alpha Peak Hz, Spectral Entropy, Hjorth Mobility/Complexity, F-O &alpha; Coherence</li>
            </ul>
          </div>
        </div>
      </section>
    </div>
  );
}
