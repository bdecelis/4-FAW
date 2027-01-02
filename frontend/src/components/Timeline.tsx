import { useEffect, useRef, useState } from "react";
import { api, Snapshot, Take, Track } from "../api";
import { barAt, BarRange, barRange, describeBars } from "../takes";
import { secondsPerBar, songSeconds } from "../timing";
import { CompPanel } from "./CompPanel";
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
  matchLoudness: boolean;
  onSeek: (seconds: number) => void;
  onChange: (snap: Snapshot) => void;
  onError: (msg: string) => void;
  onJob: () => void;
}

export function Timeline({ snap, position, matchLoudness, onSeek, onChange, onError, onJob }: Props) {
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
          matchLoudness={matchLoudness}
          onChange={onChange}
          onError={onError}
          onJob={onJob}
        />
      ))}
      <div className="playhead" style={{ left: HEADER_W + position * pxPerSec }} />
    </div>
  );
}

interface RowProps {
  projectId: string;
  track: Track;
  width: number;
  barPx: number;
  bars: number;
  matchLoudness: boolean;
  onChange: (snap: Snapshot) => void;
  onError: (msg: string) => void;
  onJob: () => void;
}

function TrackRow({ projectId, track, width, barPx, bars, matchLoudness, onChange, onError, onJob }: RowProps) {
  const active = track.takes.find((tk) => tk.id === track.active_take_id) ?? null;
  const [peaks, setPeaks] = useState<number[] | null>(null);
  const [showTake, setShowTake] = useState(false);
  const [prompt, setPrompt] = useState("");
  const [sel, setSel] = useState<BarRange | null>(null);
  const [anchor, setAnchor] = useState<number | null>(null);
  const [comping, setComping] = useState(false);
  const [retakeFrom, setRetakeFrom] = useState(1);
  const [retakeTo, setRetakeTo] = useState(Math.min(bars, 2));
  const fileRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const stop = () => setAnchor(null);
    window.addEventListener("pointerup", stop);
    return () => window.removeEventListener("pointerup", stop);
  }, []);
  useEffect(() => {
    if (sel) {
      setRetakeFrom(sel.start + 1);
      setRetakeTo(sel.end);
    }
  }, [sel]);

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
  const canRetake = track.role !== "mix" && Boolean(active);
  const colour = COLOURS[track.role] ?? "#aaa";
  const laneBar = (e: React.PointerEvent<HTMLDivElement>) => barAt(e.clientX - e.currentTarget.getBoundingClientRect().left, barPx, bars);
  const retake = (r: BarRange, text: string) =>
    api
      .retake(projectId, track.id, r.start, r.end, text.trim() || null, null)
      .then(() => {
        onJob();
        setSel(null);
        setShowTake(false);
      })
      .catch((err) => onError(String(err.message ?? err)));

  return (
    <>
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
          {track.takes.length > 1 && (
            <button className={comping ? "toggle on solo" : "toggle"} onClick={() => setComping((v) => !v)} title="Show the takes below each other and pick the best bars of each">
              Comp
            </button>
          )}
          <button onClick={() => setShowTake((v) => !v)} title="Recipe and new take">
            ⋯
          </button>
        </div>
        {showTake && (
          <div className="take-pop">
            {active ? <RecipeView take={active} takes={track.takes} /> : <p className="muted">No audio on this track yet.</p>}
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
            {canRetake && (
              <form
                className="retake"
                onSubmit={(e) => {
                  e.preventDefault();
                  retake(barRange(retakeFrom - 1, retakeTo - 1, bars), prompt);
                }}
                title="Make a new take that changes only these bars. Drag across the track's lane to choose them."
              >
                <span className="muted small">Change bars</span>
                <input type="number" min={1} max={bars} value={retakeFrom} onChange={(e) => setRetakeFrom(Number(e.target.value))} />
                <span className="muted small">to</span>
                <input type="number" min={1} max={bars} value={retakeTo} onChange={(e) => setRetakeTo(Number(e.target.value))} />
                <button type="submit">Retake bars</button>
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
      <div
        className="lane"
        style={{ width }}
        title={canRetake ? "Drag across bars to change only those bars" : undefined}
        onPointerDown={(e) => {
          if (!canRetake || (e.target as HTMLElement).closest("button")) return;
          const b = laneBar(e);
          setAnchor(b);
          setSel(barRange(b, b, bars));
        }}
        onPointerMove={(e) => {
          if (anchor !== null) setSel(barRange(anchor, laneBar(e), bars));
        }}
      >
        {Array.from({ length: bars }, (_, i) => (
          <div key={i} className="grid-line" style={{ left: i * barPx }} />
        ))}
        <Waveform peaks={peaks} width={width} height={ROW_H - 8} colour={colour} dim={Boolean(track.mute)} />
        {sel && (
          <div className="bar-sel" style={{ left: sel.start * barPx, width: (sel.end - sel.start) * barPx }}>
            {anchor === null && (
              <div className="bar-sel-tools">
                <button onClick={() => retake(sel, prompt)} title="New take that changes only these bars (blank prompt keeps the stem's prompt)">
                  Retake {describeBars(sel)}
                </button>
                <button onClick={() => setSel(null)} title="Clear the selection">
                  ×
                </button>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
    {comping && (
      <CompPanel
        projectId={projectId}
        track={track}
        bars={bars}
        width={width}
        barPx={barPx}
        headerWidth={HEADER_W}
        colour={colour}
        matchLoudness={matchLoudness}
        onChange={onChange}
        onError={onError}
        onClose={() => setComping(false)}
      />
    )}
    </>
  );
}

interface CompSegment {
  take_id: string;
  start_bar: number;
  end_bar: number;
}

function compSummary(segments: CompSegment[], takes: Take[]): string {
  const name = (id: string) => {
    const i = takes.findIndex((t) => t.id === id);
    return i >= 0 ? `take ${i + 1}` : "an older take";
  };
  return segments.map((s) => `${describeBars({ start: s.start_bar, end: s.end_bar })} from ${name(s.take_id)}`).join(", ");
}

function RecipeView({ take, takes }: { take: Take; takes: Take[] }) {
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
      {r.method === "bar_retake" && r.bar_start !== null && r.bar_end !== null && (
        <>
          <dt>Changed</dt>
          <dd>{describeBars({ start: r.bar_start, end: r.bar_end })}, the rest kept from the take before</dd>
        </>
      )}
      {r.task === "comp" && Array.isArray(r.settings["segments"]) && (
        <>
          <dt>Made from</dt>
          <dd>{compSummary(r.settings["segments"] as CompSegment[], takes)}</dd>
        </>
      )}
      {r.lyrics && (
        <>
          <dt>Lyrics</dt>
          <dd className="pre">{r.lyrics}</dd>
        </>
      )}
    </dl>
  );
}
