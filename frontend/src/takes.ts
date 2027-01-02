// Takes you can compare and comp, and bar selections (ideas from Composer, our own code).

export interface TakeLike {
  id: string;
  match_db?: number;
  recipe?: { task: string; settings: Record<string, unknown> } | null;
}

/** Linear gain for a take's matched-loudness offset, or 1 when matching is off. */
export function matchGain(take: TakeLike | null | undefined, on: boolean): number {
  if (!on || !take || typeof take.match_db !== "number" || !Number.isFinite(take.match_db)) return 1;
  return Math.pow(10, take.match_db / 20);
}

/** The take heard in each bar when the comp editor opens: the comp's own choices if the
 * active take is a comp of this song's length, else the active take everywhere. */
export function initialBarTakes(takes: TakeLike[], activeId: string | null, bars: number): string[] {
  const active = takes.find((t) => t.id === activeId) ?? takes[takes.length - 1];
  if (!active) return [];
  const chosen = active.recipe?.task === "comp" ? active.recipe.settings["bar_takes"] : undefined;
  const ids = new Set(takes.map((t) => t.id));
  if (Array.isArray(chosen) && chosen.length === bars && chosen.every((c) => typeof c === "string" && ids.has(c))) {
    return chosen as string[];
  }
  return Array.from({ length: bars }, () => active.id);
}

/** Choose one take for bars from..to (both included, counted from 0, either order). */
export function assignBars(barTakes: string[], from: number, to: number, takeId: string): string[] {
  const [a, b] = from <= to ? [from, to] : [to, from];
  return barTakes.map((t, i) => (i >= a && i <= b ? takeId : t));
}

export interface BarRange {
  start: number; // first bar, from 0
  end: number; // one past the last bar
}

/** A bar range from two clicked bars (either order), clamped to the song. */
export function barRange(a: number, b: number, bars: number): BarRange {
  const lo = Math.max(0, Math.min(a, b, bars - 1));
  const hi = Math.min(bars - 1, Math.max(a, b, 0));
  return { start: lo, end: hi + 1 };
}

/** "bar 3" or "bars 3-6", counted from 1 as the ruler shows them. */
export function describeBars(r: BarRange): string {
  return r.end - r.start > 1 ? `bars ${r.start + 1}-${r.end}` : `bar ${r.start + 1}`;
}

/** Which bar a point on a lane falls in. */
export function barAt(x: number, barPx: number, bars: number): number {
  return Math.max(0, Math.min(bars - 1, Math.floor(x / barPx)));
}
