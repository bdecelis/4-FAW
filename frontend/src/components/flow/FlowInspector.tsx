// The side panel: the whole flow when nothing is selected, else the selected step with all
// its options, its model's licence, its results and what happened when it last ran.

import { downstream, stepOf, TIER_LABEL, type FlowDoc } from "../../flowLogic";
import { ModelSelect, OptionField, Results, shownStatus, STATUS_TEXT, stepOutputs, useFlowCtx, type StepNodeT } from "./StepNode";

interface Props {
  doc: FlowDoc;
  node: StepNodeT | null;
  onName: (s: string) => void;
  onDescription: (s: string) => void;
  onDelete: (id: string) => void;
  onRunFrom: (id: string) => void;
  running: boolean;
  canRun: boolean;
}

export function FlowInspector({ doc, node, onName, onDescription, onDelete, onRunFrom, running, canRun }: Props) {
  const ctx = useFlowCtx();
  if (!node) {
    return (
      <aside className="flow-inspector">
        <h3>Flow</h3>
        <label className="opt opt-col">
          <span className="opt-label">Name</span>
          <input value={doc.name} onChange={(e) => onName(e.target.value)} />
        </label>
        <label className="opt opt-col">
          <span className="opt-label">Notes</span>
          <textarea rows={4} value={doc.description} onChange={(e) => onDescription(e.target.value)} />
        </label>
        <p className="muted small">
          Select a step to see all its settings and results. Each step keeps its result, so after a change only that step and the ones after it run
          again. Steps marked “kept” are reused.
        </p>
        <p className="muted small">
          Models that are non-commercial (such as DeFormer) only run in experimental projects. Switch the mode at the top to use them; their results
          aren’t for music you sell.
        </p>
      </aside>
    );
  }
  const step = stepOf(ctx.catalog, node.data.stepType);
  if (!step) return <aside className="flow-inspector">Unknown step</aside>;
  const data = node.data;
  const model = step.models.find((m) => m.id === (data.model ?? step.default_model));
  const status = shownStatus(ctx, node.id);
  const live = ctx.run?.nodes[node.id];
  const outputs = stepOutputs(ctx, node.id);
  const notes = (live?.notes ?? (outputs?._notes as string[] | undefined)) || [];
  const after = downstream(doc, node.id).size;
  const set = (name: string, v: unknown) => ctx.updateNode(node.id, { options: { ...data.options, [name]: v } });

  return (
    <aside className="flow-inspector">
      <div className="row">
        <h3>{data.label || step.label}</h3>
        {status && <span className={`step-badge st-${status.replace(" ", "-")}`}>{STATUS_TEXT[status]}</span>}
      </div>
      <p className="muted small">{step.description}</p>
      <label className="opt opt-col">
        <span className="opt-label">Name on the screen</span>
        <input value={data.label} placeholder={step.label} onChange={(e) => ctx.updateNode(node.id, { label: e.target.value })} />
      </label>
      {step.models.length > 0 && (
        <div className="opt opt-col">
          <span className="opt-label">Model</span>
          <ModelSelect step={step} value={data.model} mode={ctx.mode} onChange={(m) => ctx.updateNode(node.id, { model: m })} />
          {model && (
            <span className={`small ${model.allowed[ctx.mode] ? "muted" : "warn-text"}`}>
              {TIER_LABEL[model.tier]}: {model.licence}
              {model.conditions.length > 0 && `. ${model.conditions.join(". ")}`}
              {!model.allowed[ctx.mode] && ". Only experimental projects can use it."}
            </span>
          )}
        </div>
      )}
      {step.options.map((o) => (
        <OptionField key={o.name} spec={o} value={data.options[o.name]} onChange={(v) => set(o.name, v)} />
      ))}
      {(outputs || live) && <h3>Results</h3>}
      {live?.error && <div className="error small">{live.error}</div>}
      {notes.map((n, i) => (
        <div key={i} className="muted small">
          {n}
        </div>
      ))}
      {live?.seconds !== undefined && live.status === "ran" && <div className="muted small">Took {live.seconds} s.</div>}
      <Results outputs={outputs} play={ctx.play} playing={ctx.playing} />
      <div className="row inspector-actions">
        <button disabled={running || !canRun} onClick={() => onRunFrom(node.id)} title="Run this step again even if its result is kept, and the steps after it">
          Run again from here{after ? ` (+${after} after)` : ""}
        </button>
        <button className="danger" onClick={() => onDelete(node.id)}>
          Delete step
        </button>
      </div>
    </aside>
  );
}
