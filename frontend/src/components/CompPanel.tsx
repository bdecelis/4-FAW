import { useEffect, useState } from "react";
import { api, Snapshot, Take, Track } from "../api";
import { assignBars, barAt, initialBarTakes } from "../takes";
import { Waveform } from "./Waveform";

const TAKE_H = 44;

interface Props {
  projectId: string;
  track: Track;
  bars: number;
  width: number;
  barPx: number;
  headerWidth: number;
  colour: string;
  matchLoudness: boolean;
  onChange: (snap: Snapshot) => void;
  onError: (msg: string) => void;
  onClose: () => void;
}

/** The takes of one track, below each other. Click or drag across bars of a take to hear
 * that take there, then save the comp as a new take. Clicking a take's name plays that take
 * alone, at matched loudness when that is on. */
export function CompPanel({ projectId, track, bars, width, barPx, headerWidth, colour, matchLoudness, onChange, onError, onClose }: Props) {
  const [barTakes, setBarTakes] = useState<string[]>(() => initialBarTakes(track.takes, track.active_take_id, bars));
  const [drag, setDrag] = useState<{ takeId: string; from: number } | null>(null);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    const stop = () => setDrag(null);
    window.addEventListener("pointerup", stop);
    return () => window.removeEventListener("pointerup", stop);
  }, []);

  const pick = (takeId: string, from: number, to: number) => setBarTakes((prev) => assignBars(prev, from, to, takeId));
  const bar = (e: React.PointerEvent<HTMLDivElement>) => barAt(e.clientX - e.currentTarget.getBoundingClientRect().left, barPx, bars);
  const used = new Set(barTakes);
  const single = used.size === 1 ? [...used][0] : null;

  const save = () => {
    setSaving(true);
    api
      .comp(projectId, track.id, barTakes, matchLoudness)
      .then((s) => {
        onChange(s);
        onClose();
      })
      .catch((e) => onError(String(e.message ?? e)))
      .finally(() => setSaving(false));
  };

  return (
    <div className="comp-panel">
      {track.takes.map((tk, i) => (
        <div key={tk.id} className="comp-row" style={{ height: TAKE_H }}>
          <div className="comp-head" style={{ width: headerWidth }}>
            <button
              className={tk.id === track.active_take_id ? "toggle on solo" : "toggle"}
              title="Hear this take on its own"
              onClick={() => api.patchTrack(projectId, track.id, { active_take_id: tk.id }).then(onChange).catch((e) => onError(String(e.message ?? e)))}
            >
              Take {i + 1}
            </button>
            <span className="muted small comp-label">{takeNote(tk, matchLoudness)}</span>
          </div>
          <div
            className="comp-lane"
            style={{ width }}
            onPointerDown={(e) => {
              const b = bar(e);
              setDrag({ takeId: tk.id, from: b });
              pick(tk.id, b, b);
            }}
            onPointerMove={(e) => {
              if (drag && drag.takeId === tk.id) pick(tk.id, drag.from, bar(e));
            }}
          >
            <TakeWave projectId={projectId} take={tk} width={width} colour={colour} />
            {barTakes.map((chosen, b) =>
              chosen === tk.id ? <div key={b} className="comp-cell" style={{ left: b * barPx, width: barPx }} /> : null,
            )}
          </div>
        </div>
      ))}
      <div className="comp-actions" style={{ paddingLeft: headerWidth + 8 }}>
        <button className="primary" disabled={saving || single === track.active_take_id} onClick={save}>
          {saving ? "Saving" : "Save comp as a new take"}
        </button>
        <button onClick={onClose}>Close</button>
        <span className="muted small">
          Click or drag across bars to choose the take heard there. {matchLoudness ? "Takes are levelled to take 1." : "Takes keep their own levels."}
        </span>
      </div>
    </div>
  );
}

function takeNote(tk: Take, matchLoudness: boolean): string {
  const parts = [tk.label || tk.recipe?.task || "imported"];
  if (tk.loudness_lufs === null) parts.push("silent");
  else if (matchLoudness && Math.abs(tk.match_db) >= 0.5) parts.push(`${tk.match_db > 0 ? "+" : ""}${tk.match_db.toFixed(1)} dB`);
  return parts.join(" · ");
}

function TakeWave({ projectId, take, width, colour }: { projectId: string; take: Take; width: number; colour: string }) {
  const [peaks, setPeaks] = useState<number[] | null>(null);
  useEffect(() => {
    let live = true;
    api.peaks(projectId, take.audio_hash).then((p) => live && setPeaks(p)).catch(() => {});
    return () => {
      live = false;
    };
  }, [projectId, take.audio_hash]);
  return <Waveform peaks={peaks} width={width} height={TAKE_H - 8} colour={colour} dim />;
}
