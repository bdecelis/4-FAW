import { useState } from "react";
import { api, Job, ProjectSummary } from "../api";

export function JobsPanel({ jobs }: { jobs: Job[] }) {
  const recent = [...jobs].reverse().slice(0, 8);
  return (
    <section className="panel jobs">
      <h3>Jobs</h3>
      {recent.length === 0 && <p className="muted">Nothing running. Model work runs here one job at a time.</p>}
      {recent.map((j) => (
        <div key={j.id} className={`job ${j.status}`}>
          <div className="row">
            <strong>{j.title}</strong>
            <span className="muted">{j.status}</span>
          </div>
          {(j.status === "running" || j.status === "queued") && (
            <progress value={j.progress} max={1} />
          )}
          {j.message && <div className="muted small">{j.message}</div>}
          {j.error && <div className="error small">{j.error}</div>}
        </div>
      ))}
    </section>
  );
}

interface M1Props {
  jobs: Job[];
  projects: ProjectSummary[];
  onOpen: (id: string) => void;
  onError: (msg: string) => void;
}

interface M1Result {
  output_folder: string;
  summary: {
    objective_lean: string | null;
    methods: Record<string, { label: string; seconds_total: number; mean_pct_on_grid: number | null; mean_context_similarity: number | null; stems_tempo_ok: number; stems_tempo_checked: number }>;
  };
  vocals: { project_id: string; lego: { verdict: string; lyrics_effect_ratio: number } } | null;
}

/** Runs the Milestone 1 comparisons and links to the projects they make. */
export function M1Panel({ jobs, projects, onOpen, onError }: M1Props) {
  const [description, setDescription] = useState("dusty 90 bpm boom bap with Rhodes and upright bass");
  const [bars, setBars] = useState(8);
  const [vocals, setVocals] = useState(true);
  const [methods, setMethods] = useState({ layered_lego: true, layered_text: true, fallback: true });
  const last = [...jobs].reverse().find((j) => j.kind === "m1");
  const result = last?.status === "done" ? (last.result as M1Result) : null;
  const names = new Map(projects.map((p) => [p.id, p.name]));

  return (
    <section className="panel m1">
      <h3>Milestone 1 tests</h3>
      <p className="muted small">
        Builds the same song three ways and tests whether the vocals layer follows lyrics. Each run makes its own projects, plus a report and
        listening sheet in the data folder.
      </p>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          api
            .runM1({
              description,
              bars,
              vocals,
              methods: Object.entries(methods)
                .filter(([, v]) => v)
                .map(([k]) => k),
            })
            .catch((err) => onError(String(err.message ?? err)));
        }}
      >
        <textarea rows={2} value={description} onChange={(e) => setDescription(e.target.value)} />
        <label>
          Bars <input type="number" min={4} max={64} value={bars} onChange={(e) => setBars(Number(e.target.value))} />
        </label>
        {(
          [
            ["layered_lego", "Layered, first stem over silence"],
            ["layered_text", "Layered, first stem from a prompt"],
            ["fallback", "Fallback: mix, extract, remake"],
          ] as const
        ).map(([k, label]) => (
          <label key={k}>
            <input type="checkbox" checked={methods[k]} onChange={(e) => setMethods({ ...methods, [k]: e.target.checked })} /> {label}
          </label>
        ))}
        <label>
          <input type="checkbox" checked={vocals} onChange={(e) => setVocals(e.target.checked)} /> Vocals and lyrics test
        </label>
        <button type="submit" disabled={last?.status === "running" || last?.status === "queued"}>
          Run the tests
        </button>
      </form>
      {result && (
        <div className="m1-result">
          <table>
            <thead>
              <tr>
                <th>Method</th>
                <th>On grid %</th>
                <th>Context sim.</th>
                <th>Secs</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(result.summary.methods).map(([k, m]) => (
                <tr key={k} className={k === result.summary.objective_lean ? "lean" : ""}>
                  <td>{m.label}</td>
                  <td>{m.mean_pct_on_grid ?? "n/a"}</td>
                  <td>{m.mean_context_similarity ?? "n/a"}</td>
                  <td>{m.seconds_total}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {result.vocals && <p className="small">Vocals: {result.vocals.lego.verdict}</p>}
          <p className="small muted">Report and WAVs: {result.output_folder}</p>
          <div className="links">
            {projects
              .filter((p) => p.name.startsWith("M1 "))
              .slice(0, 4)
              .map((p) => (
                <button key={p.id} onClick={() => onOpen(p.id)}>
                  Open {names.get(p.id)?.replace(/^M1 /, "")}
                </button>
              ))}
          </div>
        </div>
      )}
    </section>
  );
}
