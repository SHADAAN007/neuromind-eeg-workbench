import { useEffect, useRef } from 'react';
import { CANONICAL_32 } from '../lib/eegDsp';

interface Props {
  signal: number[][];
}

const DISPLAY_LEADS = ['Fp1', 'F3', 'Fz', 'F4', 'C3', 'Cz', 'Pz', 'O1', 'Oz', 'O2'];

export function EegOscilloscope({ signal }: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !signal || signal.length === 0) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    ctx.scale(dpr, dpr);

    // Clear paper surface
    ctx.fillStyle = '#FCFBF8';
    ctx.fillRect(0, 0, width, height);

    const padLeft = 44;
    const padRight = 14;
    const padTop = 14;
    const padBottom = 22;
    const plotW = width - padLeft - padRight;
    const plotH = height - padTop - padBottom;

    // 1-second vertical time grid lines (0..5s)
    ctx.strokeStyle = '#ECEAE2';
    ctx.lineWidth = 1;
    ctx.font = '10px "JetBrains Mono", monospace';
    ctx.fillStyle = '#6B747E';
    for (let s = 0; s <= 5; s++) {
      const x = padLeft + (s / 5) * plotW;
      ctx.beginPath();
      ctx.moveTo(x, padTop);
      ctx.lineTo(x, padTop + plotH);
      ctx.stroke();
      ctx.fillText(`${s}s`, x - 5, height - 6);
    }

    const rowH = plotH / DISPLAY_LEADS.length;
    DISPLAY_LEADS.forEach((lead, rIdx) => {
      const chIdx = CANONICAL_32.indexOf(lead as (typeof CANONICAL_32)[number]);
      if (chIdx < 0 || !signal[chIdx]) return;
      const samples = signal[chIdx];
      const yCenter = padTop + (rIdx + 0.5) * rowH;

      // Baseline hairline
      ctx.strokeStyle = '#F0EEE7';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(padLeft, yCenter);
      ctx.lineTo(padLeft + plotW, yCenter);
      ctx.stroke();

      // Lead label
      ctx.fillStyle = '#14191F';
      ctx.font = '500 10.5px "JetBrains Mono", monospace';
      ctx.fillText(lead, 8, yCenter + 3.5);

      // Compute robust scale per lead
      let maxAbs = 15;
      for (let t = 0; t < samples.length; t++) {
        const a = Math.abs(samples[t]);
        if (a > maxAbs) maxAbs = a;
      }
      const scale = (rowH * 0.44) / Math.min(maxAbs, 90);

      // Highlight frontal/occipital mindfulness leads in teal, others in charcoal ink
      const isMindfulnessRoi = ['Fz', 'F3', 'F4', 'O1', 'Oz', 'O2'].includes(lead);
      ctx.strokeStyle = isMindfulnessRoi ? '#0F6B5B' : '#35404B';
      ctx.lineWidth = 1.15;
      ctx.beginPath();
      const step = Math.max(1, Math.floor(samples.length / plotW));
      for (let t = 0; t < samples.length; t += step) {
        const x = padLeft + (t / (samples.length - 1)) * plotW;
        const y = yCenter - samples[t] * scale;
        if (t === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    });
  }, [signal]);

  return (
    <div className="w-full overflow-hidden border border-[var(--line)] bg-[var(--paper-elevated)]">
      <div className="flex items-center justify-between border-b border-[var(--line)] px-3 py-1.5 text-xs text-[var(--ink-muted)]">
        <span className="font-medium text-[var(--ink)]">10-Lead Canonical EEG Trace (250 Hz, 5.0 s)</span>
        <span className="font-mono-num">Teal: Frontal/Occipital ROIs</span>
      </div>
      <canvas ref={canvasRef} className="block h-[270px] w-full" />
    </div>
  );
}
