// The list view: the same flow as steps in run order, for when you don't want to wire
// anything. A step added here is wired to the latest step with a matching output.

import { useState } from "react";
import { addStepAutoWired, inputSources, stepOf, type FlowDoc } from "../../flowLogic";
import { ModelSelect, OptionField, Results, shownStatus, STATUS_TEXT, stepOutputs, useFlowCtx } from "./StepNode";

interface Props {
  doc: FlowDoc;
  order: string[];
  selected: string | null;
  onSelect: (id: string | null) => void;
  onChange: (d: FlowDoc) => void;
  onDelete: (id: string) => void;
}

export function FlowList({ doc, order, selected, onSelect, onChange, onDelete }: Props) {
  const ctx = useFlowCtx();
  const [adding, setAdding] = useState("");
  const ids = [...order, ...doc.nodes.map((n) => n.id).filter((id) => !order.includes(id))];
  return (
    <div className="flow-list">
      <table>
        <thead>
          <tr>
            <th>#</th>
            <th>Step</th>
            <th>Takes from</th>
            <th>Model</th>
            <th>Settings</th>
            <th>Results</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {ids.map((id, i) => {
            const n = doc.nodes.find((x) => x.id === id)!;
            const step = stepOf(ctx.catalog, n.type);
            if (!step) return null;
            const status = shownStatus(ctx, id);
            const problems = (ctx.preview?.problems ?? []).filter((p) => p.node === id);
            return (
              <tr key={id} className={selected === id ? "selected" : ""} onClick={() => onSelect(id)}>
                <td className="muted">{i + 1}</td>
                <td>
                  <strong>{n.label || step.label}</strong>
                  {status && <span className={`step-badge st-${status.replace(" ", "-")}`}>{STATUS_TEXT[status]}</span>}
                  {problems.map((p, k) => (
                    <div key={k} className="warn-text small">
                      {p.message}
                    </div>
                  ))}
                </td>
                <td className="small">
                  {inputSources(ctx.catalog, doc, id).map(({ input, from }) => (
                    <div key={input.name} className={from ? "" : input.optional ? "muted" : "warn-text"}>
                      {input.label}: {from ?? (input.optional ? "not used" : "not connected")}
                    </div>
                  ))}
                </td>
                <td onClick={(e) => e.stopPropagation()}>
                  <ModelSelect step={step} value={n.model} mode={ctx.mode} onChange={(m) => ctx.updateNode(id, { model: m })} compact />
                </td>
                <td className="list-opts" onClick={(e) => e.stopPropagation()}>
                  {step.options
                    .filter((o) => !o.advanced)
                    .map((o) => (
                      <OptionField key={o.name} spec={o} compact value={n.options[o.name]} onChange={(v) => ctx.updateNode(id, { options: { ...n.options, [o.name]: v } })} />
                    ))}
                </td>
                <td onClick={(e) => e.stopPropagation()}>
                  <Results outputs={stepOutputs(ctx, id)} play={ctx.play} playing={ctx.playing} max={2} />
                </td>
                <td onClick={(e) => e.stopPropagation()}>
                  <button className="danger" title="Remove this step and its wires" onClick={() => onDelete(id)}>
                    ✕
                  </button>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      <div className="row">
        <select value={adding} onChange={(e) => setAdding(e.target.value)}>
          <option value="">Add a step…</option>
          {ctx.catalog.steps.map((s) => (
            <option key={s.type} value={s.type}>
              {s.label}
            </option>
          ))}
        </select>
        <button
          disabled={!adding}
          onClick={() => {
            const { doc: next, id } = addStepAutoWired(ctx.catalog, doc, adding);
            onChange(next);
            onSelect(id);
            setAdding("");
          }}
        >
          Add
        </button>
        <span className="muted small">New steps are wired to the latest step with a matching output. Switch to Graph to rewire.</span>
      </div>
    </div>
  );
}
