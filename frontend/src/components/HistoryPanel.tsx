import { useEffect, useState } from "react";
import { api, HistoryEntry, Snapshot } from "../api";

interface Props {
  snap: Snapshot;
  busy: boolean;
  onChange: (snap: Snapshot) => void;
  onError: (msg: string) => void;
}

/** Go back to how the song was before any of the last 50 requests. Going back is itself
 * saved, so it can be undone the same way. Takes are never deleted, so nothing is lost. */
export function HistoryPanel({ snap, busy, onChange, onError }: Props) {
  const [entries, setEntries] = useState<HistoryEntry[]>([]);
  const pid = snap.project.id;
  // Reload whenever the project changes (a request finished, or a change was saved).
  const signature = snap.tracks.map((t) => `${t.id}:${t.active_take_id}:${t.takes.length}`).join("|") + JSON.stringify(snap.project.plan ?? null).length;

  useEffect(() => {
    let live = true;
    api
      .history(pid)
      .then((h) => live && setEntries(h))
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [pid, signature]);

  return (
    <section className="panel history">
      <h3>Go back</h3>
      {entries.length === 0 && <p className="muted small">Each request (plan, build, new take, retake, comp, import, remove) is saved here first.</p>}
      {entries.slice(0, 50).map((h) => (
        <div key={h.id} className="history-row">
          <div>
            <div className="small">Before: {h.label}</div>
            <div className="muted small">{new Date(h.created_at * 1000).toLocaleString()}</div>
          </div>
          <button
            disabled={busy}
            title={busy ? "Wait for the running jobs to finish" : "Put the song back as it was before this request"}
            onClick={() => {
              if (!confirm(`Put the song back as it was before "${h.label}"? You can undo this here too.`)) return;
              api
                .restore(pid, h.id)
                .then(onChange)
                .catch((e) => onError(String(e.message ?? e)));
            }}
          >
            Go back
          </button>
        </div>
      ))}
    </section>
  );
}
