import { useEffect, useRef, useState } from "react";
import { api, Snapshot, Take, Track } from "../api";
import { secondsPerBar, songSeconds } from "../timing";
import { Waveform } from "./Waveform";

const HEADER_W = 300;
const ROW_H = 72;

const COLOURS: Record<string, string> = {
  drums: "#f2994a",
  percussion: "#f2c94c",
  bass: "#eb5757",
  keyboard: "#56ccf2",
  guitar: "#6fcf97",
  strings: "#bb6bd9",
  synth: "#2f80ed",
  brass: "#f2c94c",
  woodwinds: "#27ae60",
  fx: "#9b9b9b",
  vocals: "#ff7eb6",
  backing_vocals: "#ff9ecb",
  mix: "#828282",
};

interface Props {
  snap: Snapshot;
  position: number;
  onSeek: (seconds: number) => void;
  onChange: (snap: Snapshot) => void;
  onError: (msg: string) => void;
  onJob: () => void;
}

export function Timeline({ snap, position, onSeek, onChange, onError, onJob }: Props) {
  const wrap = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(800);
  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(Math.max(300, el.clientWidth - HEADER_W - 2)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const p = snap.project;
  const total = songSeconds(p);
  const pxPerSec = width / total;
  const barPx = secondsPerBar(p) * pxPerSec;

  const seekFromEvent = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    onSeek(Math.max(0, Math.min(total, (e.clientX - rect.left) / pxPerSec)));
  };

  return (
    <div className="timeline" ref={wrap}>
      <div className="ruler-row">
        <div className="track-head ruler-head">
          {p.bpm} BPM · {p.key} · {p.beats_per_bar}/4 · {p.bars} bars
        </div>
        <div className="ruler" style={{ width }} onClick={seekFromEvent} title="Click to move the playhead">
          {p.sections.map((s) => (
            <div key={s.name + s.start_bar} className="section" style={{ left: s.start_bar * barPx, width: s.bars * barPx }}>
              {s.name}
            </div>
          ))}
          {Array.from({ length: p.bars }, (_, i) => (
            <div key={i} className="bar-tick" style={{ left: i * barPx }}>
              {barPx > 18 || i % 4 === 0 ? i + 1 : ""}
            </div>
          ))}
        </div>
      </div>
      {snap.tracks.length === 0 && <div className="empty">No tracks yet. Describe a song above, or add a track and drop in a WAV.</div>}
      {snap.tracks.map((t) => (
        <TrackRow
          key={t.id}
          projectId={p.id}
          track={t}
          width={width}
          barPx={barPx}
          bars={p.bars}
          onChange={onChange}
          onError={onError}
          onJob={onJob}
        />
      ))}
      <div className="playhead" style={{ left: HEADER_W + position * pxPerSec, height: 28 + snap.tracks.length * ROW_H }} />
    </div>
  );
}

interface RowProps {
  projectId: string;
  track: Track;
  width: number;
  barPx: number;
  bars: number;
  onChange: (snap: Snapshot) => void;
  onError: (msg: string) => void;
  onJob: () => void;
}

function TrackRow({ projectId, track, width, barPx, bars, onChange, onError, onJob }: RowProps) {
  const active = track.takes.find((tk) => tk.id === track.active_take_id) ?? null;
  const [peaks, setPeaks] = useState<number[] | null>(null);
  const [showTake, setShowTake] = useState(false);
  const [prompt, setPrompt] = useState("");
  const fileRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    let live = true;
    setPeaks(null);
    if (active) api.peaks(projectId, active.audio_hash).then((p) => live && setPeaks(p)).catch(() => {});
    return () => {
      live = false;
    };
  }, [projectId, active?.audio_hash]);

  const patch = (p: Parameters<typeof api.patchTrack>[2]) => api.patchTrack(projectId, track.id, p).then(onChange).catch((e) => onError(String(e.message ?? e)));
  const canGenerate = track.role !== "mix" && track.takes.some((tk) => tk.recipe);

  return (
    <div className="track-row" style={{ height: ROW_H }}>
      <div className="track-head">
        <div className="track-title">
          <span className="swatch" style={{ background: COLOURS[track.role] ?? "#aaa" }} />
          <strong>{track.name}</strong>
          <span className="muted">{track.role}</span>
          {active?.stale && (
            <span className="badge warn" title="Made while listening to an older version of another stem">
              older context
            </span>
          )}
        </div>
        <div className="track-controls">
          <button className={track.mute ? "toggle on" : "toggle"} onClick={() => patch({ mute: !track.mute })} title="Mute">
            M
          </button>
          <button className={track.solo ? "toggle on solo" : "toggle"} onClick={() => patch({ solo: !track.solo })} title="Solo">
            S
          </button>
          <input
            type="range"
            min={0}
            max={2}
            step={0.01}
            defaultValue={track.gain}
            title="Gain"
            onPointerUp={(e) => patch({ gain: Number(e.currentTarget.value) })}
            onKeyUp={(e) => patch({ gain: Number(e.currentTarget.value) })}
          />
          <input
            type="range"
            min={-1}
            max={1}
            step={0.01}
            defaultValue={track.pan}
            title="Pan"
            className="pan"
            onPointerUp={(e) => patch({ pan: Number(e.currentTarget.value) })}
            onKeyUp={(e) => patch({ pan: Number(e.currentTarget.value) })}
          />
          {track.takes.length > 0 && (
            <select value={track.active_take_id ?? ""} onChange={(e) => patch({ active_take_id: e.target.value })} title="Active take">
              {track.takes.map((tk, i) => (
                <option key={tk.id} value={tk.id}>
                  Take {i + 1}
                  {tk.label ? ` (${tk.label.slice(0, 18)})` : ""}
                  {tk.stale ? " *" : ""}
                </option>
              ))}
            </select>
          )}
          <button onClick={() => setShowTake((v) => !v)} title="Recipe and new take">
            ⋯
          </button>
        </div>
        {showTake && (
          <div className="take-pop">
            {active ? <RecipeView take={active} /> : <p className="muted">No audio on this track yet.</p>}
            {canGenerate && (
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  api
                    .regenerate(projectId, track.id, prompt.trim() || null, null)
                    .then(() => {
                      onJob();
                      setShowTake(false);
                    })
                    .catch((err) => onError(String(err.message ?? err)));
                }}
              >
                <input value={prompt} onChange={(e) => setPrompt(e.target.value)} placeholder="Describe a new take (blank keeps the prompt)" />
                <button type="submit">New take</button>
              </form>
            )}
            <div className="row">
              <button onClick={() => fileRef.current?.click()}>Import WAV as a take</button>
              <button
                className="danger"
                onClick={() => {
                  if (confirm(`Remove the track "${track.name}" from the song? Its takes stay in the project history.`))
                    api.deleteTrack(projectId, track.id).then(onChange).catch((e) => onError(String(e.message ?? e)));
                }}
              >
                Remove track
              </button>
            </div>
            <input
              ref={fileRef}
              type="file"
              accept="audio/*"
              hidden
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) api.upload(projectId, track.id, f).then(onChange).catch((err) => onError(String(err.message ?? err)));
                e.target.value = "";
              }}
            />
          </div>
        )}
      </div>
      <div className="lane" style={{ width }}>
        {Array.from({ length: bars }, (_, i) => (
          <div key={i} className="grid-line" style={{ left: i * barPx }} />
        ))}
        <Waveform peaks={peaks} width={width} height={ROW_H - 8} colour={COLOURS[track.role] ?? "#aaa"} dim={Boolean(track.mute)} />
      </div>
    </div>
  );
}

function RecipeView({ take }: { take: Take }) {
  const r = take.recipe;
  if (!r) return <p className="muted">{take.label || "Imported audio"} (no recipe)</p>;
  const listens = (r.settings["listens_to"] as string[] | undefined) ?? [];
  return (
    <dl className="recipe">
      <dt>Task</dt>
      <dd>
        {r.task} ({r.method})
      </dd>
      <dt>Model</dt>
      <dd>{r.model_id}</dd>
      <dt>Prompt</dt>
      <dd>{r.prompt}</dd>
      <dt>Seed</dt>
      <dd>{r.seed ?? "random"}</dd>
      <dt>Listened to</dt>
      <dd>{listens.length ? listens.join(", ") : "nothing"}</dd>
      {r.lyrics && (
        <>
          <dt>Lyrics</dt>
          <dd className="pre">{r.lyrics}</dd>
        </>
      )}
    </dl>
  );
}
