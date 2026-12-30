import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ACE_TRACKS, api, Health, Job, Mode, ProjectSummary, Snapshot, subscribeJobs } from "./api";
import { engine, PlayableTrack } from "./audioEngine";
import { FlowEditor } from "./components/flow/FlowEditor";
import { PlanPanel } from "./components/PlanPanel";
import { JobsPanel, M1Panel } from "./components/Side";
import { Timeline } from "./components/Timeline";
import { audibleTracks, formatPosition, songSeconds } from "./timing";

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [snap, setSnap] = useState<Snapshot | null>(null);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [playing, setPlaying] = useState(false);
  const [loop, setLoop] = useState(true);
  const [position, setPosition] = useState(0);
  const [creating, setCreating] = useState(false);
  const [screen, setScreen] = useState<"song" | "flow">(() => (localStorage.getItem("faw.screen") === "flow" ? "flow" : "song"));
  const snapRef = useRef<Snapshot | null>(null);
  snapRef.current = snap;

  const refreshProjects = useCallback(() => api.projects().then(setProjects).catch(() => {}), []);
  const openProject = useCallback((id: string) => {
    engine.stop();
    setPlaying(false);
    engine.seek(0);
    setPosition(0);
    api.project(id).then(setSnap).catch((e) => setError(String(e.message ?? e)));
    localStorage.setItem("faw.project", id);
  }, []);

  useEffect(() => {
    api.health().then(setHealth).catch(() => setError("Cannot reach the backend. Is `faw serve` running?"));
    api.projects().then((ps) => {
      setProjects(ps);
      const last = localStorage.getItem("faw.project");
      if (last && ps.some((p) => p.id === last)) openProject(last);
      else if (ps.length) openProject(ps[0].id);
    });
  }, [openProject]);

  // Live job updates. Refresh the open project when one of its jobs finishes.
  useEffect(
    () =>
      subscribeJobs(
        (job) => {
          setJobs((prev) => {
            const i = prev.findIndex((j) => j.id === job.id);
            return i < 0 ? [...prev, job] : prev.map((j) => (j.id === job.id ? job : j));
          });
          if (job.status === "done" || job.status === "failed") {
            const cur = snapRef.current;
            if (cur && job.project_id === cur.project.id) api.project(cur.project.id).then(setSnap).catch(() => {});
            refreshProjects();
          }
          if (job.status === "failed" && job.error) setError(`${job.title} failed: ${job.error}`);
        },
        (all) => setJobs(all),
      ),
    [refreshProjects],
  );

  const playable: PlayableTrack[] = useMemo(() => {
    if (!snap) return [];
    return snap.tracks.map((t) => {
      const tk = t.takes.find((k) => k.id === t.active_take_id);
      return { id: t.id, url: tk ? api.audioUrl(snap.project.id, tk.audio_hash) : null, gain: t.gain, pan: t.pan };
    });
  }, [snap]);
  const audible = useMemo(() => (snap ? audibleTracks(snap.tracks) : new Set<string>()), [snap]);
  const total = snap ? songSeconds(snap.project) : 0;

  // Mixer changes apply live.
  useEffect(() => {
    if (playing) engine.setMix(playable, audible);
  }, [playable, audible, playing]);

  // Restart playback in place when the active takes change.
  const urls = playable.map((t) => t.url).join("|");
  useEffect(() => {
    if (engine.playing) {
      const at = engine.position();
      engine.play(playable, audible, at, total).catch((e) => setError(String(e.message ?? e)));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [urls]);

  useEffect(() => {
    let raf = 0;
    const tick = () => {
      setPosition(engine.position());
      if (engine.playing && !engine.loop && engine.position() >= total) {
        engine.stop();
        engine.seek(0);
        setPlaying(false);
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [total]);

  const togglePlay = useCallback(async () => {
    if (!snap) return;
    if (engine.playing) {
      engine.stop();
      setPlaying(false);
    } else {
      engine.loop = loop;
      try {
        await engine.play(playable, audible, engine.position(), total);
        setPlaying(true);
      } catch (e) {
        setError(String((e as Error).message ?? e));
      }
    }
  }, [snap, playable, audible, total, loop]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement).tagName;
      if (e.code === "Space" && !["INPUT", "TEXTAREA", "SELECT"].includes(tag)) {
        e.preventDefault();
        togglePlay();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [togglePlay]);

  const seek = (s: number) => {
    if (engine.playing) engine.play(playable, audible, s, total);
    else engine.seek(s);
    setPosition(s);
  };

  const busy = jobs.some((j) => j.status === "running" || j.status === "queued");
  const err = useCallback((m: string) => setError(m), []);

  return (
    <div className="app">
      <header className="top">
        <h1>Future Audio Workstation</h1>
        <select value={snap?.project.id ?? ""} onChange={(e) => openProject(e.target.value)}>
          <option value="" disabled>
            Open a project
          </option>
          {projects.map((p) => (
            <option key={p.id} value={p.id}>
              {p.name} ({p.mode})
            </option>
          ))}
        </select>
        <button onClick={() => setCreating((v) => !v)}>New project</button>
        <div className="seg">
          {(["song", "flow"] as const).map((s) => (
            <button
              key={s}
              className={screen === s ? "on" : ""}
              onClick={() => {
                setScreen(s);
                localStorage.setItem("faw.screen", s);
              }}
            >
              {s === "song" ? "Song" : "Flow editor"}
            </button>
          ))}
        </div>
        <span className="spacer" />
        {health && (
          <span className={`badge ${health.backend === "real" ? (health.music_model.ok ? "ok" : "warn") : ""}`} title={health.music_model.detail ?? ""}>
            {health.backend === "real" ? (health.music_model.ok ? "ACE-Step connected" : "ACE-Step not reachable") : "Test mode (no models)"}
          </span>
        )}
      </header>

      {error && (
        <div className="error-bar" onClick={() => setError(null)}>
          {error} <span className="muted">(click to dismiss)</span>
        </div>
      )}

      {creating && (
        <NewProjectForm
          onCreated={(s) => {
            setCreating(false);
            setSnap(s);
            localStorage.setItem("faw.project", s.project.id);
            refreshProjects();
          }}
          onError={err}
        />
      )}

      {screen === "flow" ? (
        <div className="main flow-screen">
          {snap ? (
            <FlowEditor
              key={snap.project.id}
              project={snap.project}
              onModeChange={(m) => api.patchProject(snap.project.id, { mode: m }).then(setSnap).catch((x) => err(String(x.message ?? x)))}
              onError={err}
            />
          ) : (
            <div className="panel empty">Create a project to start. Flows are saved in the project.</div>
          )}
          <aside className="side narrow">
            <JobsPanel jobs={jobs} />
          </aside>
        </div>
      ) : (
      <div className="main">
        <div className="work">
          {snap ? (
            <>
              <div className="transport">
                <button className="primary play" onClick={togglePlay}>
                  {playing ? "Stop" : "Play"}
                </button>
                <button
                  onClick={() => {
                    seek(0);
                  }}
                >
                  To start
                </button>
                <label>
                  <input
                    type="checkbox"
                    checked={loop}
                    onChange={(e) => {
                      setLoop(e.target.checked);
                      engine.loop = e.target.checked;
                    }}
                  />{" "}
                  Loop
                </label>
                <span className="position">{formatPosition(position, snap.project)}</span>
                <span className="muted">
                  {position.toFixed(2)}s / {total.toFixed(2)}s
                </span>
                <span className="spacer" />
                <strong>{snap.project.name}</strong>
                <select
                  value={snap.project.mode}
                  onChange={(e) => api.patchProject(snap.project.id, { mode: e.target.value as Mode }).then(setSnap).catch((x) => err(String(x.message ?? x)))}
                  title="Commercial projects only run models whose licences allow commercial use"
                >
                  <option value="commercial">Commercial</option>
                  <option value="experimental">Experimental</option>
                </select>
              </div>
              {snap.licence_audit.length > 0 && (
                <div className="warn-bar">
                  This project is {snap.project.mode}, but some stems were made with models it does not allow: {snap.licence_audit.join(", ")}. Make new
                  takes of those stems, or switch the project back to experimental.
                </div>
              )}
              <PlanPanel snap={snap} busy={busy} onChange={setSnap} onError={err} onJob={() => {}} />
              <Timeline snap={snap} position={position} onSeek={seek} onChange={setSnap} onError={err} onJob={() => {}} />
              <AddTrack projectId={snap.project.id} onChange={setSnap} onError={err} />
            </>
          ) : (
            <div className="panel empty">Create a project to start.</div>
          )}
        </div>
        <aside className="side">
          <JobsPanel jobs={jobs} />
          <M1Panel jobs={jobs} projects={projects} onOpen={openProject} onError={err} />
        </aside>
      </div>
      )}
    </div>
  );
}

function NewProjectForm({ onCreated, onError }: { onCreated: (s: Snapshot) => void; onError: (m: string) => void }) {
  const [name, setName] = useState("Untitled song");
  const [mode, setMode] = useState<Mode>("commercial");
  const [bpm, setBpm] = useState(90);
  const [key, setKey] = useState("C minor");
  const [bars, setBars] = useState(16);
  const [beats, setBeats] = useState(4);
  return (
    <form
      className="panel new-project"
      onSubmit={(e) => {
        e.preventDefault();
        api.createProject({ name, mode, bpm, key, bars, beats_per_bar: beats }).then(onCreated).catch((x) => onError(String(x.message ?? x)));
      }}
    >
      <label>
        Name <input value={name} onChange={(e) => setName(e.target.value)} required />
      </label>
      <label>
        Mode
        <select value={mode} onChange={(e) => setMode(e.target.value as Mode)}>
          <option value="commercial">Commercial</option>
          <option value="experimental">Experimental</option>
        </select>
      </label>
      <label>
        BPM <input type="number" min={30} max={300} value={bpm} onChange={(e) => setBpm(Number(e.target.value))} />
      </label>
      <label>
        Key <input value={key} onChange={(e) => setKey(e.target.value)} placeholder="C minor" />
      </label>
      <label>
        Metre
        <select value={beats} onChange={(e) => setBeats(Number(e.target.value))}>
          <option value={2}>2/4</option>
          <option value={3}>3/4</option>
          <option value={4}>4/4</option>
          <option value={6}>6/8</option>
        </select>
      </label>
      <label>
        Bars <input type="number" min={1} max={512} value={bars} onChange={(e) => setBars(Number(e.target.value))} />
      </label>
      <button type="submit" className="primary">
        Create
      </button>
    </form>
  );
}

function AddTrack({ projectId, onChange, onError }: { projectId: string; onChange: (s: Snapshot) => void; onError: (m: string) => void }) {
  const [name, setName] = useState("");
  const [role, setRole] = useState<string>("drums");
  return (
    <form
      className="add-track"
      onSubmit={(e) => {
        e.preventDefault();
        api
          .addTrack(projectId, name.trim(), role)
          .then((s) => {
            setName("");
            onChange(s);
          })
          .catch((x) => onError(String(x.message ?? x)));
      }}
    >
      <input value={name} onChange={(e) => setName(e.target.value)} placeholder="New track name" required />
      <select value={role} onChange={(e) => setRole(e.target.value)}>
        {ACE_TRACKS.map((t) => (
          <option key={t}>{t}</option>
        ))}
        <option value="other">other</option>
      </select>
      <button type="submit">Add track</button>
      <span className="muted small">Then use ⋯ on the track to import a WAV.</span>
    </form>
  );
}
