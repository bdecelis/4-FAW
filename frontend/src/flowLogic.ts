// Types and pure logic for the flow editor (no React, so it can be unit tested).
// The backend (backend/faw/flow.py) is the authority on checks; these helpers keep the
// screen from offering connections that the backend would refuse.

import type { Mode } from "./api";

export type PortType = "lyrics" | "midi" | "mix" | "stem" | "stems";

export interface PortSpec {
  name: string;
  type: PortType;
  label: string;
  optional: boolean;
}

export interface OptionSpec {
  name: string;
  label: string;
  kind: "int" | "float" | "bool" | "text" | "longtext" | "choice" | "path";
  default: unknown;
  min?: number;
  max?: number;
  step?: number;
  choices?: string[];
  help: string;
  advanced: boolean;
  nullable: boolean;
}

export interface ModelSpec {
  id: string;
  name: string;
  tier: "open" | "conditional" | "non_commercial" | "unclear";
  licence: string;
  conditions: string[];
  notes: string;
  allowed: Record<Mode, boolean>;
}

export interface StepSpec {
  type: string;
  label: string;
  group: string;
  description: string;
  inputs: PortSpec[];
  outputs: PortSpec[];
  options: OptionSpec[];
  models: ModelSpec[];
  default_model: string | null;
}

export interface Catalog {
  version: number;
  backend: string;
  port_types: Record<PortType, { label: string; color: string; help: string }>;
  steps: StepSpec[];
}

export interface FlowNodeDoc {
  id: string;
  type: string;
  model: string | null;
  options: Record<string, unknown>;
  position: { x: number; y: number };
  label: string;
}

export interface FlowEdgeDoc {
  id: string;
  source: string;
  source_port: string;
  target: string;
  target_port: string;
}

export interface FlowDoc {
  version: number;
  name: string;
  description: string;
  nodes: FlowNodeDoc[];
  edges: FlowEdgeDoc[];
}

export interface OutputFile {
  name: string;
  url: string;
}

/** A step's kept results: port name -> files, plus `_notes`. */
export type StepOutputs = Record<string, OutputFile[] | string[]>;

export interface Problem {
  message: string;
  node: string | null;
  edge: string | null;
}

export interface Preview {
  problems: Problem[];
  order: string[];
  nodes: Record<string, { key: string; cached: boolean; outputs?: StepOutputs }>;
}

export type StepStatus = "running" | "ran" | "reused" | "failed" | "skipped";

export interface StepRun {
  key: string;
  label: string;
  status: StepStatus;
  error?: string;
  notes?: string[];
  seconds?: number;
  outputs?: StepOutputs;
}

export interface FlowRunState {
  job: { status: string; progress: number; message: string; error: string | null } | null;
  nodes: Record<string, StepRun>;
}

export interface Preset {
  id: string;
  name: string;
  description: string;
  flow: FlowDoc;
  /** Uses a model only experimental projects may run (for example GroovaMusic). */
  experimental?: boolean;
}

export interface SavedFlow {
  slug: string;
  name: string;
  description: string;
  updated_at: number;
  steps: number;
}

// -- handles ------------------------------------------------------------------------------

export const inHandle = (port: string) => `in:${port}`;
export const outHandle = (port: string) => `out:${port}`;
export const portOf = (handle: string | null | undefined) => (handle ?? "").replace(/^(in|out):/, "");

export function stepOf(catalog: Catalog, type: string): StepSpec | undefined {
  return catalog.steps.find((s) => s.type === type);
}

/** Can an output of one step be wired to an input of another? Ports must have the same type. */
export function canConnect(
  catalog: Catalog,
  nodes: Pick<FlowNodeDoc, "id" | "type">[],
  c: { source: string | null; target: string | null; sourceHandle?: string | null; targetHandle?: string | null },
): boolean {
  if (!c.source || !c.target || c.source === c.target) return false;
  const src = nodes.find((n) => n.id === c.source);
  const dst = nodes.find((n) => n.id === c.target);
  if (!src || !dst) return false;
  const out = stepOf(catalog, src.type)?.outputs.find((p) => p.name === portOf(c.sourceHandle));
  const inp = stepOf(catalog, dst.type)?.inputs.find((p) => p.name === portOf(c.targetHandle));
  return !!out && !!inp && out.type === inp.type;
}

function reaches(edges: Pick<FlowEdgeDoc, "source" | "target">[], from: string, to: string): boolean {
  const seen = new Set<string>();
  const stack = [from];
  while (stack.length) {
    const n = stack.pop()!;
    if (n === to) return true;
    if (seen.has(n)) continue;
    seen.add(n);
    for (const e of edges) if (e.source === n) stack.push(e.target);
  }
  return false;
}

/** Same as canConnect, but also refuses a wire that would close a loop (the target
 * already feeds the source). */
export function canConnectInFlow(catalog: Catalog, doc: Pick<FlowDoc, "nodes" | "edges">, c: Parameters<typeof canConnect>[2]): boolean {
  if (!canConnect(catalog, doc.nodes, c)) return false;
  return !reaches(doc.edges, c.target!, c.source!);
}

/** The edges after wiring source.port -> target.port: an input takes one wire, so any
 * wire already in that input is replaced. */
export function connect(edges: FlowEdgeDoc[], source: string, sourcePort: string, target: string, targetPort: string): FlowEdgeDoc[] {
  const kept = edges.filter((e) => !(e.target === target && e.target_port === targetPort));
  return [...kept, { id: `${source}.${sourcePort}-${target}.${targetPort}`, source, source_port: sourcePort, target, target_port: targetPort }];
}

// -- steps ---------------------------------------------------------------------------------

export function defaultOptions(step: StepSpec): Record<string, unknown> {
  return Object.fromEntries(step.options.map((o) => [o.name, o.default]));
}

export function newNodeId(type: string, existing: string[]): string {
  const base = type.replace(/_/g, "-");
  if (!existing.includes(base)) return base;
  let i = 2;
  while (existing.includes(`${base}-${i}`)) i++;
  return `${base}-${i}`;
}

export function modelAllowed(step: StepSpec, modelId: string | null, mode: Mode): boolean {
  if (!step.models.length) return true;
  const m = step.models.find((x) => x.id === (modelId ?? step.default_model));
  return !!m && m.allowed[mode];
}

export const TIER_LABEL: Record<ModelSpec["tier"], string> = {
  open: "open licence",
  conditional: "licence with conditions",
  non_commercial: "non-commercial",
  unclear: "licence unclear",
};

/** Step ids in run order (wires decide; ties keep the flow's own order). Steps caught in a
 * loop are left out. */
export function runOrder(doc: Pick<FlowDoc, "nodes" | "edges">): string[] {
  const ids = doc.nodes.map((n) => n.id);
  const done = new Set<string>();
  const order: string[] = [];
  let progress = true;
  while (progress && order.length < ids.length) {
    progress = false;
    for (const id of ids) {
      if (done.has(id)) continue;
      const deps = doc.edges.filter((e) => e.target === id && ids.includes(e.source)).map((e) => e.source);
      if (deps.every((d) => done.has(d))) {
        done.add(id);
        order.push(id);
        progress = true;
      }
    }
  }
  return order;
}

/** All steps after the given one (that rerun when it changes). */
export function downstream(doc: Pick<FlowDoc, "edges">, id: string): Set<string> {
  const out = new Set<string>();
  const stack = [id];
  while (stack.length) {
    const n = stack.pop()!;
    for (const e of doc.edges)
      if (e.source === n && !out.has(e.target)) {
        out.add(e.target);
        stack.push(e.target);
      }
  }
  return out;
}

/** Add a step and wire each of its inputs from the latest step (in run order) that has a
 * matching output. Used by the list view, where nobody draws wires. */
export function addStepAutoWired(catalog: Catalog, doc: FlowDoc, type: string): { doc: FlowDoc; id: string } {
  const step = stepOf(catalog, type);
  if (!step) throw new Error(`Unknown step ${type}`);
  const id = newNodeId(type, doc.nodes.map((n) => n.id));
  const order = runOrder(doc);
  const maxX = doc.nodes.reduce((m, n) => Math.max(m, n.position.x), -300);
  const node: FlowNodeDoc = { id, type, model: step.default_model, options: defaultOptions(step), position: { x: maxX + 300, y: 100 }, label: "" };
  let edges = doc.edges;
  for (const inp of step.inputs) {
    for (let i = order.length - 1; i >= 0; i--) {
      const src = doc.nodes.find((n) => n.id === order[i])!;
      const out = stepOf(catalog, src.type)?.outputs.find((p) => p.type === inp.type);
      if (out) {
        edges = connect(edges, src.id, out.name, id, inp.name);
        break;
      }
    }
  }
  return { doc: { ...doc, nodes: [...doc.nodes, node], edges }, id };
}

export function removeStep(doc: FlowDoc, id: string): FlowDoc {
  return { ...doc, nodes: doc.nodes.filter((n) => n.id !== id), edges: doc.edges.filter((e) => e.source !== id && e.target !== id) };
}

/** Where each input of a step gets its wire from, for the list view. */
export function inputSources(catalog: Catalog, doc: FlowDoc, id: string): { input: PortSpec; from: string | null }[] {
  const node = doc.nodes.find((n) => n.id === id);
  const step = node && stepOf(catalog, node.type);
  if (!step) return [];
  return step.inputs.map((input) => {
    const e = doc.edges.find((x) => x.target === id && x.target_port === input.name);
    const src = e && doc.nodes.find((n) => n.id === e.source);
    const srcStep = src && stepOf(catalog, src.type);
    return { input, from: src ? src.label || srcStep?.label || src.id : null };
  });
}

/** A flow without screen positions, to tell a real change from a node being dragged. */
export function contentSignature(doc: FlowDoc): string {
  return JSON.stringify({ ...doc, nodes: doc.nodes.map((n) => ({ ...n, position: null })) });
}

export function isAudio(url: string): boolean {
  return url.endsWith(".wav");
}
