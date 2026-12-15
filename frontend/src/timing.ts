// Bar and beat arithmetic shared by the timeline and the transport.

export interface GridLike {
  bpm: number;
  beats_per_bar: number;
  bars: number;
}

export const secondsPerBeat = (g: GridLike) => 60 / g.bpm;
export const secondsPerBar = (g: GridLike) => secondsPerBeat(g) * g.beats_per_bar;
export const songSeconds = (g: GridLike) => secondsPerBar(g) * g.bars;

/** Position as "bar.beat", both counted from 1, like most DAWs. */
export function formatPosition(seconds: number, g: GridLike): string {
  const beatsTotal = Math.max(0, seconds) / secondsPerBeat(g);
  const bar = Math.floor(beatsTotal / g.beats_per_bar) + 1;
  const beat = Math.floor(beatsTotal % g.beats_per_bar) + 1;
  return `${bar}.${beat}`;
}

/** Snap a time to the nearest bar line, clamped to the song. */
export function snapToBar(seconds: number, g: GridLike): number {
  const spb = secondsPerBar(g);
  const bar = Math.min(g.bars, Math.max(0, Math.round(seconds / spb)));
  return bar * spb;
}

/** Which tracks are heard: solo wins over mute, as in most mixers. */
export function audibleTracks<T extends { id: string; mute: number | boolean; solo: number | boolean }>(tracks: T[]): Set<string> {
  const soloed = tracks.filter((t) => Boolean(t.solo));
  const pool = soloed.length ? soloed : tracks.filter((t) => !t.mute);
  return new Set(pool.map((t) => t.id));
}

/** Check a plan before saving: names unique and each stem only listens to earlier ones. */
export function planProblems(stems: { name: string; listens_to: string[]; prompt: string }[]): string[] {
  const problems: string[] = [];
  const seen = new Set<string>();
  for (const s of stems) {
    if (!s.name.trim()) problems.push("Every stem needs a name.");
    if (seen.has(s.name)) problems.push(`Two stems are named "${s.name}".`);
    if (!s.prompt.trim()) problems.push(`"${s.name}" needs a prompt.`);
    for (const n of s.listens_to) if (!seen.has(n)) problems.push(`"${s.name}" listens to "${n}", which is not an earlier stem.`);
    seen.add(s.name);
  }
  return problems;
}
