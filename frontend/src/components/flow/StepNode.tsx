// One step of a flow on the canvas: its ports, model, main options, status and results.

import { createContext, memo, useContext } from "react";
import { Handle, Position, type Node, type NodeProps } from "@xyflow/react";
import type { Mode } from "../../api";
import {
  inHandle,
  isAudio,
  outHandle,
  stepOf,
  TIER_LABEL,
  type Catalog,
  type FlowRunState,
  type OptionSpec,
  type OutputFile,
  type Preview,
  type StepOutputs,
  type StepRun,
  type StepSpec,
} from "../../flowLogic";

export type StepData = {
  stepType: string;
  model: string | null;
  options: Record<string, unknown>;
  label: string;
};
export type StepNodeT = Node<StepData, "step">;

export interface FlowCtxValue {
  catalog: Catalog;
  mode: Mode;
  preview: Preview | null;
  run: FlowRunState | null;
  runActive: boolean;
  updateNode: (id: string, patch: Partial<StepData>) => void;
  playing: string | null;
  play: (url: string) => void;
}

export const FlowCtx = createContext<FlowCtxValue | null>(null);

export function useFlowCtx(): FlowCtxValue {
  const v = useContext(FlowCtx);
  if (!v) throw new Error("FlowCtx missing");
  return v;
}

export type ShownStatus = StepRun["status"] | "kept" | "will run" | "queued";

/** What a step's badge says: the live run first, then what the last check found. */
export function shownStatus(ctx: Pick<FlowCtxValue, "preview" | "run" | "runActive">, id: string): ShownStatus | null {
  const live = ctx.run?.nodes[id];
  if (live) return live.status;
  if (ctx.runActive) return "queued";
  const p = ctx.preview?.nodes[id];
  if (!p) return null;
  return p.cached ? "kept" : "will run";
}

export function stepOutputs(ctx: Pick<FlowCtxValue, "preview" | "run">, id: string): StepOutputs | undefined {
  return ctx.run?.nodes[id]?.outputs ?? ctx.preview?.nodes[id]?.outputs;
}

// -- shared bits used by the node, the list view and the side panel ------------------------

export function ModelSelect({ step, value, mode, onChange, compact }: { step: StepSpec; value: string | null; mode: Mode; onChange: (id: string) => void; compact?: boolean }) {
  if (!step.models.length) return compact ? null : <span className="muted small">No model: built-in code</span>;
  const current = value ?? step.default_model ?? "";
  return (
    <select className="nodrag model-select" value={current} onChange={(e) => onChange(e.target.value)} title="Which model runs this step">
      {step.models.map((m) => (
        <option key={m.id} value={m.id} disabled={!m.allowed[mode] && m.id !== current} title={`${m.licence}${m.allowed[mode] ? "" : ` (only in experimental projects)`}`}>
          {m.name}
          {m.allowed[mode] ? (m.tier === "open" ? "" : ` (${TIER_LABEL[m.tier]})`) : ` (${TIER_LABEL[m.tier]}: experimental only)`}
        </option>
      ))}
    </select>
  );
}

export function OptionField({ spec, value, onChange, compact }: { spec: OptionSpec; value: unknown; onChange: (v: unknown) => void; compact?: boolean }) {
  const label = (
    <span className="opt-label" title={spec.help}>
      {spec.label}
    </span>
  );
  if (spec.kind === "bool") {
    return (
      <label className="opt opt-bool nodrag" title={spec.help}>
        <input type="checkbox" checked={!!value} onChange={(e) => onChange(e.target.checked)} /> {spec.label}
      </label>
    );
  }
  if (spec.kind === "choice") {
    return (
      <label className="opt nodrag">
        {label}
        <select value={String(value ?? spec.default)} onChange={(e) => onChange(e.target.value)}>
          {(spec.choices ?? []).map((c) => (
            <option key={c}>{c}</option>
          ))}
        </select>
      </label>
    );
  }
  if (spec.kind === "int" || spec.kind === "float") {
    return (
      <label className="opt nodrag">
        {label}
        <input
          type="number"
          className="num"
          min={spec.min}
          max={spec.max}
          step={spec.step ?? (spec.kind === "int" ? 1 : "any")}
          value={value === null || value === undefined ? "" : String(value)}
          placeholder={spec.nullable ? "auto" : ""}
          onChange={(e) => {
            const t = e.target.value;
            if (t === "") onChange(spec.nullable ? null : spec.default);
            else onChange(spec.kind === "int" ? Math.round(Number(t)) : Number(t));
          }}
        />
      </label>
    );
  }
  if (spec.kind === "longtext") {
    if (compact) {
      const first = String(value ?? "").split("\n").find((l) => l.trim()) ?? "";
      return (
        <div className="opt opt-long" title="Edit in the side panel">
          {label}
          <span className="muted small clip">{first || "(empty)"}</span>
        </div>
      );
    }
    return (
      <label className="opt opt-col nodrag">
        {label}
        <textarea className="nowheel" rows={spec.name === "text" ? 10 : 3} value={String(value ?? "")} onChange={(e) => onChange(e.target.value)} />
        {spec.help && <span className="muted small">{spec.help}</span>}
      </label>
    );
  }
  return (
    <label className={`opt nodrag ${compact ? "" : "opt-col"}`}>
      {label}
      <input value={String(value ?? "")} placeholder={spec.kind === "path" ? "C:\\path\\to\\file" : ""} onChange={(e) => onChange(e.target.value)} />
      {!compact && spec.help && <span className="muted small">{spec.help}</span>}
    </label>
  );
}

export function Results({ outputs, play, playing, max }: { outputs: StepOutputs | undefined; play: (url: string) => void; playing: string | null; max?: number }) {
  if (!outputs) return null;
  const files: { port: string; f: OutputFile }[] = [];
  for (const [port, list] of Object.entries(outputs)) {
    if (port.startsWith("_")) continue;
    for (const f of list as OutputFile[]) files.push({ port, f });
  }
  if (!files.length) return null;
  const shown = max ? files.slice(0, max) : files;
  return (
    <div className="results nodrag">
      {shown.map(({ port, f }) =>
        isAudio(f.url) ? (
          <button key={f.url} className={`play-chip ${playing === f.url ? "on" : ""}`} onClick={() => play(f.url)} title={`${port}: ${f.name}`}>
            {playing === f.url ? "■" : "▶"} {f.name}
          </button>
        ) : (
          <a key={f.url} className="play-chip" href={`/api/flows/results/${f.url}`} download>
            ⤓ {f.name}
          </a>
        ),
      )}
      {max && files.length > max && <span className="muted small">+{files.length - max} more in the side panel</span>}
    </div>
  );
}

export const STATUS_TEXT: Record<ShownStatus, string> = {
  kept: "kept",
  "will run": "will run",
  queued: "waiting",
  running: "running…",
  ran: "done",
  reused: "kept",
  failed: "failed",
  skipped: "skipped",
};

// -- the node -------------------------------------------------------------------------------

function StepNodeImpl({ id, data, selected }: NodeProps<StepNodeT>) {
  const ctx = useFlowCtx();
  const step = stepOf(ctx.catalog, data.stepType);
  if (!step) return <div className="step-node unknown">Unknown step {data.stepType}</div>;
  const status = shownStatus(ctx, id);
  const problems = (ctx.preview?.problems ?? []).filter((p) => p.node === id);
  const live = ctx.run?.nodes[id];
  const colors = ctx.catalog.port_types;
  const inline = step.options.filter((o) => !o.advanced);
  return (
    <div className={`step-node ${selected ? "selected" : ""} ${status ? `st-${status.replace(" ", "-")}` : ""} ${problems.length ? "has-problem" : ""}`}>
      <div className="step-head">
        <span className="step-group">{step.group}</span>
        <strong className="step-title">{data.label || step.label}</strong>
        {status && <span className={`step-badge st-${status.replace(" ", "-")}`}>{STATUS_TEXT[status]}</span>}
      </div>
      <div className="ports">
        <div className="ports-in">
          {step.inputs.map((p) => (
            <div key={p.name} className="port in" title={colors[p.type]?.help}>
              <Handle type="target" position={Position.Left} id={inHandle(p.name)} style={{ background: colors[p.type]?.color }} />
              {p.label}
              {p.optional && <span className="muted"> (opt.)</span>}
            </div>
          ))}
        </div>
        <div className="ports-out">
          {step.outputs.map((p) => (
            <div key={p.name} className="port out" title={colors[p.type]?.help}>
              {p.label}
              <Handle type="source" position={Position.Right} id={outHandle(p.name)} style={{ background: colors[p.type]?.color }} />
            </div>
          ))}
        </div>
      </div>
      <div className="step-body">
        <ModelSelect step={step} value={data.model} mode={ctx.mode} compact onChange={(m) => ctx.updateNode(id, { model: m })} />
        {inline.map((o) => (
          <OptionField key={o.name} spec={o} compact value={data.options[o.name]} onChange={(v) => ctx.updateNode(id, { options: { ...data.options, [o.name]: v } })} />
        ))}
        <Results outputs={stepOutputs(ctx, id)} play={ctx.play} playing={ctx.playing} max={3} />
        {live?.error && <div className="error small">{live.error}</div>}
        {problems.map((p, i) => (
          <div key={i} className="warn-text small">
            {p.message}
          </div>
        ))}
      </div>
    </div>
  );
}

export const StepNode = memo(StepNodeImpl);
export const nodeTypes = { step: StepNode };
