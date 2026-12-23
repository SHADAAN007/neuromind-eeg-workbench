import { useEffect, useRef } from 'react';
import { BAND_ORDER, CANONICAL_32 } from '../lib/eegDsp';

// Approximate 2D unit-circle projections (x, y) for CANONICAL_32 on standard 10-20 scalp view
const CH_POS_2D: Record<string, [number, number]> = {
  Fp1: [-0.28, -0.82], AF3: [-0.24, -0.64], AFz: [0.0, -0.66], AF4: [0.24, -0.64],
  F7: [-0.68, -0.45], F3: [-0.36, -0.40], Fz: [0.0, -0.40], F4: [0.36, -0.40], F8: [0.68, -0.45],
  FC5: [-0.56, -0.20], FC1: [-0.19, -0.19], FC2: [0.19, -0.19], FC6: [0.56, -0.20],
  T7: [-0.82, 0.0], C3: [-0.42, 0.0], Cz: [0.0, 0.0], C4: [0.42, 0.0], T8: [0.82, 0.0],
  CP5: [-0.58, 0.22], CP1: [-0.20, 0.21], CPz: [0.0, 0.21], CP2: [0.20, 0.21], CP6: [0.58, 0.22],
  P7: [-0.68, 0.45], P3: [-0.36, 0.42], Pz: [0.0, 0.42], P4: [0.36, 0.42], P8: [0.68, 0.45],
  POz: [0.0, 0.64], O1: [-0.28, 0.80], Oz: [0.0, 0.82], O2: [0.28, 0.80],
};

interface Props {
  topo32x5: number[][];
  bandIdx: number;
  size?: number;
  title?: string;
}

/** Clinical ivory -> botanical teal -> warm ochre diverging/sequential colormap */
function valueToRgb(t: number): [number, number, number] {
  const c = Math.max(0, Math.min(1, t));
  if (c < 0.5) {
    const k = c * 2;
    // #E8ECE9 -> #2F8F81
    return [
      Math.round(232 + (47 - 232) * k),
      Math.round(236 + (143 - 236) * k),
      Math.round(233 + (129 - 233) * k),
    ];
  }
  const k = (c - 0.5) * 2;
  // #2F8F81 -> #C25E3A
  return [
    Math.round(47 + (194 - 47) * k),
    Math.round(143 + (94 - 143) * k),
    Math.round(129 + (58 - 129) * k),
  ];
}

export function ScalpTopography({ topo32x5, bandIdx, size = 210, title }: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !topo32x5 || topo32x5.length !== 32) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    canvas.width = size;
    canvas.height = size;
    ctx.clearRect(0, 0, size, size);

    const vals = topo32x5.map((row) => row[bandIdx] ?? 0);
    const vMin = Math.min(...vals);
    const vMax = Math.max(...vals);
    const span = vMax - vMin > 1e-6 ? vMax - vMin : 1.0;

    const cx = size / 2;
    const cy = size / 2 + 4;
    const radius = size * 0.40;

    // Pixel-level Inverse Distance Weighting (IDW) interpolation inside head circle
    const img = ctx.createImageData(size, size);
    const coords = CANONICAL_32.map((c) => CH_POS_2D[c]);
    for (let py = 0; py < size; py++) {
      for (let px = 0; px < size; px++) {
        const nx = (px - cx) / radius;
        const ny = (py - cy) / radius;
        if (nx * nx + ny * ny > 1.0) continue;

        let num = 0;
        let den = 0;
        for (let i = 0; i < coords.length; i++) {
          const dx = nx - coords[i][0];
          const dy = ny - coords[i][1];
          const d2 = dx * dx + dy * dy;
          if (d2 < 1e-5) {
            num = vals[i];
            den = 1;
            break;
          }
          const w = 1.0 / (d2 * d2 + 0.002);
          num += w * vals[i];
          den += w;
        }
        const normV = (num / den - vMin) / span;
        const [r, g, b] = valueToRgb(normV);
        const off = (py * size + px) * 4;
        img.data[off] = r;
        img.data[off + 1] = g;
        img.data[off + 2] = b;
        img.data[off + 3] = 245;
      }
    }
    ctx.putImageData(img, 0, 0);

    // Nose & ears + head outline
    ctx.strokeStyle = '#14191F';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(cx - radius * 0.14, cy - radius * 0.98);
    ctx.lineTo(cx, cy - radius * 1.13);
    ctx.lineTo(cx + radius * 0.14, cy - radius * 0.98);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(cx, cy, radius, 0, Math.PI * 2);
    ctx.stroke();

    // Electrode dots
    ctx.fillStyle = '#14191F';
    coords.forEach(([ex, ey]) => {
      ctx.beginPath();
      ctx.arc(cx + ex * radius, cy + ey * radius, 1.8, 0, Math.PI * 2);
      ctx.fill();
    });
  }, [topo32x5, bandIdx, size]);

  return (
    <div className="flex flex-col items-center">
      {title && <span className="mb-1 text-xs font-medium text-[var(--ink)]">{title}</span>}
      <canvas ref={canvasRef} style={{ width: size, height: size }} className="block" />
      <span className="mt-0.5 font-mono-num text-[10px] uppercase tracking-wider text-[var(--ink-muted)]">
        {BAND_ORDER[bandIdx]} Relative Power
      </span>
    </div>
  );
}
