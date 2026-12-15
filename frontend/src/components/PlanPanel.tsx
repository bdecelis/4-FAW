import { useEffect, useState } from "react";
import { ACE_TRACKS, api, ArrangementPlan, PlannedStem, Snapshot, TrackName } from "../api";
import { planProblems } from "../timing";

interface Props {
  snap: Snapshot;
  busy: boolean;
  onChange: (snap: Snapshot) => void;
  onError: (msg: string) => void;
  onJob: () => void;
}

/** Flow 1: describe the song, edit the arrangement plan, then build the stems. */
export function PlanPanel({ snap, busy, onChange, onError, onJob }: Props) {
  const p = snap.project;
  const hasAudio = snap.tracks.some((t) => t.takes.length > 0);
  const [description, setDescription] = useState(p.plan?.description ?? "");
  const [lyrics, setLyrics] = useState("");
  const [chooseGrid, setChooseGrid] = useState(!hasAudio);
  const [draft, setDraft] = useState<ArrangementPlan | null>(p.plan);
  const [method, setMethod] = useState<"layered" | "fallback">("layered");
  const [seedOption, setSeedOption] = useState("lego_silence");
  const [seed, setSeed] = useState("");
  const [open, setOpen] = useState(!hasAudio);

  useEffect(() => {
    setDraft(p.plan);
    if (p.plan?.description) setDescription(p.plan.description);
  }, [p.id, JSON.stringify(p.plan)]);

  const problems = draft ? planProblems(draft.stems) : [];
  const dirty = draft && JSON.stringify(draft) !== JSON.stringify(p.plan);

  const updateStem = (i: number, patch: Partial<PlannedStem>) => {
    if (!draft) return;
    const stems = draft.stems.map((s, j) => (j === i ? { ...s, ...patch } : s));
    if (patch.name !== undefined) {
      const old = draft.stems[i].name;
      for (const s of stems) s.listens_to = s.listens_to.map((n) => (n === old ? patch.name! : n));
    }
    setDraft({ ...draft, stems });
  };

  const move = (i: number, dir: -1 | 1) => {
    if (!draft) return;
    const stems = [...draft.stems];
    const j = i + dir;
    if (j < 0 || j >= stems.length) return;
    [stems[i], stems[j]] = [stems[j], stems[i]];
    setDraft({ ...draft, stems });
  };

  const addStem = () => {
    if (!draft) return;
    let n = 1;
    while (draft.stems.some((s) => s.name === `stem ${n}`)) n++;
    setDraft({
      ...draft,
      stems: [...draft.stems, { name: `stem ${n}`, track: "synth", prompt: "", listens_to: draft.stems.map((s) => s.name), sections: [], lyrics: "" }],
    });
  };

  const err = (e: unknown) => onError(String((e as Error).message ?? e));

  return (
    <section className="panel">
      <header className="panel-head" onClick={() => setOpen((v) => !v)}>
        <h2>Describe the song</h2>
        <span className="muted">{open ? "Hide" : "Show"}</span>
      </header>
      {open && (
        <>
          <form
            className="describe"
            onSubmit={(e) => {
              e.preventDefault();
              api.plan(p.id, description, lyrics, chooseGrid && !hasAudio).then(onJob).catch(err);
            }}
          >
            <textarea
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              placeholder="dusty 90 bpm boom bap with Rhodes and upright bass"
              rows={2}
              required
            />
            <details>
              <summary>Lyrics (optional, adds a vocal stem)</summary>
              <textarea value={lyrics} onChange={(e) => setLyrics(e.target.value)} rows={4} placeholder={"[verse]\n..."} />
            </details>
            <div className="row">
              <label title={hasAudio ? "Tempo and key are fixed once a project has audio" : ""}>
                <input type="checkbox" checked={chooseGrid && !hasAudio} disabled={hasAudio} onChange={(e) => setChooseGrid(e.target.checked)} /> Let the
                planner pick tempo and key
              </label>
              <button type="submit" disabled={busy || !description.trim()}>
                Plan the arrangement
              </button>
            </div>
          </form>

          {draft && (
            <div className="plan">
              <p className="muted">
                Plan from {draft.source}. Stems are made top to bottom; each one listens to the stems ticked in its row.
                {draft.notes && <span className="warn-text"> {draft.notes}</span>}
              </p>
              <label className="caption">
                Shared style
                <input value={draft.caption} onChange={(e) => setDraft({ ...draft, caption: e.target.value })} />
              </label>
              <table>
                <thead>
                  <tr>
                    <th />
                    <th>Stem</th>
                    <th>Track type</th>
                    <th>Prompt</th>
                    <th>Listens to</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {draft.stems.map((s, i) => (
                    <tr key={i}>
                      <td className="order">
                        <button type="button" onClick={() => move(i, -1)} disabled={i === 0}>
                          ↑
                        </button>
                        <button type="button" onClick={() => move(i, 1)} disabled={i === draft.stems.length - 1}>
                          ↓
                        </button>
                      </td>
                      <td>
                        <input value={s.name} onChange={(e) => updateStem(i, { name: e.target.value })} />
                      </td>
                      <td>
                        <select value={s.track} onChange={(e) => updateStem(i, { track: e.target.value as TrackName })}>
                          {ACE_TRACKS.map((t) => (
                            <option key={t}>{t}</option>
                          ))}
                        </select>
                      </td>
                      <td>
                        <input className="wide" value={s.prompt} onChange={(e) => updateStem(i, { prompt: e.target.value })} />
                        {(s.track === "vocals" || s.track === "backing_vocals") && (
                          <textarea rows={2} value={s.lyrics} placeholder="Lyrics" onChange={(e) => updateStem(i, { lyrics: e.target.value })} />
                        )}
                      </td>
                      <td className="listens">
                        {draft.stems.slice(0, i).map((o) => (
                          <label key={o.name}>
                            <input
                              type="checkbox"
                              checked={s.listens_to.includes(o.name)}
                              onChange={(e) =>
                                updateStem(i, {
                                  listens_to: e.target.checked ? [...s.listens_to, o.name] : s.listens_to.filter((n) => n !== o.name),
                                })
                              }
                            />
                            {o.name}
                          </label>
                        ))}
                        {i === 0 && <span className="muted">seed stem</span>}
                      </td>
                      <td>
                        <button
                          type="button"
                          className="danger"
                          onClick={() => {
                            const name = s.name;
                            setDraft({
                              ...draft,
                              stems: draft.stems.filter((_, j) => j !== i).map((o) => ({ ...o, listens_to: o.listens_to.filter((n) => n !== name) })),
                            });
                          }}
                        >
                          ✕
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {problems.length > 0 && (
                <ul className="problems">
                  {problems.map((m) => (
                    <li key={m}>{m}</li>
                  ))}
                </ul>
              )}
              <div className="row">
                <button type="button" onClick={addStem}>
                  Add a stem
                </button>
                <button type="button" disabled={!dirty || problems.length > 0} onClick={() => api.savePlan(p.id, draft).then(onChange).catch(err)}>
                  Save plan
                </button>
                <span className="spacer" />
                <select value={method} onChange={(e) => setMethod(e.target.value as "layered" | "fallback")} title="How the stems are made">
                  <option value="layered">Layered: one stem at a time</option>
                  <option value="fallback">Fallback: full mix, extract, remake</option>
                </select>
                {method === "layered" && (
                  <select value={seedOption} onChange={(e) => setSeedOption(e.target.value)} title="How the first stem is made">
                    <option value="lego_silence">First stem: layer over silence</option>
                    <option value="text2music">First stem: instrument-only prompt</option>
                  </select>
                )}
                <input className="seed" value={seed} onChange={(e) => setSeed(e.target.value.replace(/[^0-9]/g, ""))} placeholder="seed" title="Leave blank for random" />
                <button
                  type="button"
                  className="primary"
                  disabled={busy || Boolean(dirty) || problems.length > 0}
                  title={dirty ? "Save the plan first" : ""}
                  onClick={() => api.build(p.id, { method, seed_option: seedOption, seed: seed ? Number(seed) : null }).then(onJob).catch(err)}
                >
                  Build stems
                </button>
              </div>
            </div>
          )}
        </>
      )}
    </section>
  );
}
