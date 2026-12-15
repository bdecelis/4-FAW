import { useEffect, useRef } from "react";

interface Props {
  peaks: number[] | null;
  width: number;
  height: number;
  colour: string;
  dim?: boolean;
}

/** Draws a waveform from precomputed peaks (one max value per bucket). */
export function Waveform({ peaks, width, height, colour, dim }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = Math.max(1, Math.floor(width * dpr));
    c.height = Math.floor(height * dpr);
    const g = c.getContext("2d");
    if (!g) return;
    g.scale(dpr, dpr);
    g.clearRect(0, 0, width, height);
    if (!peaks || peaks.length === 0) return;
    g.fillStyle = colour;
    g.globalAlpha = dim ? 0.35 : 0.9;
    const mid = height / 2;
    const step = width / peaks.length;
    for (let i = 0; i < peaks.length; i++) {
      const h = Math.max(1, Math.min(1, peaks[i]) * (height - 4));
      g.fillRect(i * step, mid - h / 2, Math.max(1, step - 0.2), h);
    }
  }, [peaks, width, height, colour, dim]);
  return <canvas ref={ref} style={{ width, height, display: "block" }} />;
}
