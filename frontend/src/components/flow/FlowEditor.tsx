// The flow editor: the song pipeline as steps you can rewire, swap models in and tune.
// A graph view (React Flow) and a simple list view edit the same flow.

import "@xyflow/react/dist/style.css";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Background,
  Controls,
  MiniMap,
  ReactFlow,
  ReactFlowProvider,
  useEdgesState,
  useNodesState,
  useReactFlow,
  type Connection,
  type Edge,
} from "@xyflow/react";
import { api, type Mode, type ProjectInfo } from "../../api";
import {
  canConnectInFlow,
  connect,
  contentSignature,
  defaultOptions,
  newNodeId,
  portOf,
  runOrder,
  stepOf,
  type Catalog,
  type FlowDoc,
  type FlowRunState,
  type Preset,
  type Preview,
  type SavedFlow,
} from "../../flowLogic";
import { FlowInspector } from "./FlowInspector";
import { FlowList } from "./FlowList";
import { FlowCtx, nodeTypes, type FlowCtxValue, type StepData, type StepNodeT } from "./StepNode";

interface Props {
  project: ProjectInfo;
  onModeChange: (m: Mode) => void;
  onError: (m: string) => void;
}

export function FlowEditor(props: Props) {
  return (
    <ReactFlowProvider>
      <Editor {...props} />
    </ReactFlowProvider>
  );
}

// -- conversion between the saved flow and React Flow's nodes and edges ---------------------------

/** React Flow nodes for a flow, with every option filled in (a recipe may leave out
 * options that are at their defaults). */
function toNodes(doc: FlowDoc, catalog: Catalog): StepNodeT[] {
  return doc.nodes.map((n) => {
    const step = stepOf(catalog, n.type);
    return {
      id: n.id,
      type: "step",
      position: n.position ?? { x: 0, y: 0 },
      data: {
        stepType: n.type,
        model: n.model ?? step?.default_model ?? null,
        options: { ...(step ? defaultOptions(step) : {}), ...(n.options ?? {}) },
        label: n.label ?? "",
      },
    };
  });
}

function toEdges(doc: FlowDoc, catalog: Catalog): Edge[] {
  return doc.edges.map((e) => {
    const src = doc.nodes.find((n) => n.id === e.source);
    const type = src && stepOf(catalog, src.type)?.outputs.find((p) => p.name === e.source_port)?.type;
    const color = type ? catalog.port_types[type]?.color : undefined;
    return {
      id: e.id || `${e.source}.${e.source_port}-${e.target}.${e.target_port}`,
      source: e.source,
      sourceHandle: `out:${e.source_port}`,
      target: e.target,
      targetHandle: `in:${e.target_port}`,
      style: color ? { stroke: color, strokeWidth: 2 } : undefined,
    };
  });
}

function toDoc(name: string, description: string, nodes: StepNodeT[], edges: Edge[]): FlowDoc {
  return {
    version: 1,
    name,
    description,
    nodes: nodes.map((n) => ({
      id: n.id,
      type: n.data.stepType,
      model: n.data.model,
      options: n.data.options,
      position: { x: Math.round(n.position.x), y: Math.round(n.position.y) },
      label: n.data.label,
    })),
    edges: edges.map((e) => ({ id: e.id, source: e.source, source_port: portOf(e.sourceHandle), target: e.target, target_port: portOf(e.targetHandle) })),
  };
}

const lastFlowKey = (pid: string) => `faw.flow.${pid}`;

function Editor({ project, onModeChange, onError }: Props) {
  const rf = useReactFlow();
  const canvasRef = useRef<HTMLDivElement>(null);
  const [catalog, setCatalog] = useState<Catalog | null>(null);
  const [presets, setPresets] = useState<Preset[]>([]);
  const [saved, setSaved] = useState<SavedFlow[]>([]);
  const [name, setName] = useState("Untitled flow");
  const [description, setDescription] = useState("");
  const [slug, setSlug] = useState<string | null>(null);
  const [savedJson, setSavedJson] = useState("");
  const [nodes, setNodes, onNodesChange] = useNodesState<StepNodeT>([]);
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>([]);
  const [view, setView] = useState<"graph" | "list">(() => (localStorage.getItem("faw.flowView") === "list" ? "list" : "graph"));
  const [selected, setSelected] = useState<string | null>(null);
  const [preview, setPreview] = useState<Preview | null>(null);
  const [checkTick, setCheckTick] = useState(0);
  const [runJob, setRunJob] = useState<string | null>(null);
  const [run, setRun] = useState<FlowRunState | null>(null);
  const [playing, setPlaying] = useState<string | null>(null);
  const audio = useRef<HTMLAudioElement | null>(null);
  const mode = project.mode;

  const doc = useMemo(() => toDoc(name, description, nodes, edges), [name, description, nodes, edges]);
  const sig = useMemo(() => contentSignature(doc), [doc]);
  const dirty = JSON.stringify(doc) !== savedJson;

  const load = useCallback(
    (d: FlowDoc, cat: Catalog, savedSlug: string | null) => {
      setName(d.name);
      setDescription(d.description ?? "");
      setNodes(toNodes(d, cat));
      setEdges(toEdges(d, cat));
      setSlug(savedSlug);
      setSelected(null);
      setRun(null);
      // A preset or a fresh load counts as unsaved until it is saved in the project.
      setSavedJson(savedSlug ? JSON.stringify(toDoc(d.name, d.description ?? "", toNodes(d, cat), toEdges(d, cat))) : "");
      window.setTimeout(() => rf.fitView({ padding: 0.15 }), 50);
    },
    [rf, setNodes, setEdges],
  );

  // Catalogue, presets and this project's saved flows; open the last flow used here.
  useEffect(() => {
    let live = true;
    Promise.all([api.flowCatalog(), api.flowPresets(), api.flows(project.id)])
      .then(async ([cat, pre, list]) => {
        if (!live) return;
        setCatalog(cat);
        setPresets(pre);
        setSaved(list);
        const last = localStorage.getItem(lastFlowKey(project.id));
        if (last && list.some((f) => f.slug === last)) load(await api.flow(project.id, last), cat, last);
        else if (pre.length) load(pre[0].flow, cat, null);
      })
      .catch((e) => onError(`The flow editor couldn't load: ${e.message ?? e}`));
    return () => {
      live = false;
    };
  }, [project.id, load, onError]);

  // Check the flow (problems, what would rerun) shortly after each change.
  useEffect(() => {
    if (!catalog || !doc.nodes.length) {
      setPreview(null);
      return;
    }
    const t = window.setTimeout(() => {
      api.checkFlow(doc, mode).then(setPreview).catch(() => {});
    }, 350);
    return () => window.clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sig, mode, catalog, checkTick]);

  // Follow a run until its job ends.
  useEffect(() => {
    if (!runJob) return;
    const tick = () =>
      api
        .flowRun(runJob)
        .then((st) => {
          setRun(st);
          if (st.job && (st.job.status === "done" || st.job.status === "failed")) {
            setRunJob(null);
            setCheckTick((n) => n + 1);
            if (st.job.status === "failed" && st.job.error) onError(`The flow run failed: ${st.job.error}`);
          }
        })
        .catch(() => {});
    tick();
    const iv = window.setInterval(tick, 1000);
    return () => window.clearInterval(iv);
  }, [runJob, onError]);

  const updateNode = useCallback(
    (id: string, patch: Partial<StepData>) => {
      setNodes((ns) => ns.map((n) => (n.id === id ? { ...n, data: { ...n.data, ...patch } } : n)));
      setRun(null);
    },
    [setNodes],
  );

  const play = useCallback((url: string) => {
    if (!audio.current) {
      audio.current = new Audio();
      audio.current.onended = () => setPlaying(null);
    }
    const a = audio.current;
    if (playing === url) {
      a.pause();
      setPlaying(null);
      return;
    }
    a.src = api.flowResultUrl(url);
    a.play().catch(() => setPlaying(null));
    setPlaying(url);
  }, [playing]);
  useEffect(() => () => audio.current?.pause(), []);

  const ctx: FlowCtxValue | null = useMemo(
    () => (catalog ? { catalog, mode, preview, run, runActive: !!runJob, updateNode, playing, play } : null),
    [catalog, mode, preview, run, runJob, updateNode, playing, play],
  );

  const isValidConnection = useCallback(
    (c: Edge | Connection) => !!catalog && canConnectInFlow(catalog, doc, { source: c.source, target: c.target, sourceHandle: c.sourceHandle, targetHandle: c.targetHandle }),
    [catalog, doc],
  );

  const onConnect = useCallback(
    (c: Connection) => {
      if (!catalog) return;
      const next = { ...doc, edges: connect(doc.edges, c.source, portOf(c.sourceHandle), c.target, portOf(c.targetHandle)) };
      setEdges(toEdges(next, catalog));
      setRun(null);
    },
    [catalog, doc, setEdges],
  );

  const setDoc = useCallback(
    (d: FlowDoc) => {
      if (!catalog) return;
      setNodes(toNodes(d, catalog));
      setEdges(toEdges(d, catalog));
      setRun(null);
    },
    [catalog, setNodes, setEdges],
  );

  const addStep = (type: string) => {
    if (!catalog) return;
    const step = stepOf(catalog, type)!;
    const rect = canvasRef.current?.getBoundingClientRect();
    const at = rect ? rf.screenToFlowPosition({ x: rect.left + rect.width / 2 - 120, y: rect.top + rect.height / 2 - 80 }) : { x: 0, y: 0 };
    const id = newNodeId(type, nodes.map((n) => n.id));
    setNodes((ns) => [
      ...ns.map((n) => ({ ...n, selected: false })),
      { id, type: "step", position: at, selected: true, data: { stepType: type, model: step.default_model, options: defaultOptions(step), label: "" } },
    ]);
    setSelected(id);
  };

  const deleteStep = (id: string) => {
    setNodes((ns) => ns.filter((n) => n.id !== id));
    setEdges((es) => es.filter((e) => e.source !== id && e.target !== id));
    setSelected(null);
    setRun(null);
  };

  const startRun = (force: string[] = []) => {
    api
      .runFlow(project.id, doc, force)
      .then((job) => {
        setRun({ job: null, nodes: {} });
        setRunJob(job.id);
      })
      .catch((e) => onError(String(e.message ?? e)));
  };

  const save = () => {
    api
      .saveFlow(project.id, doc)
      .then((r) => {
        setSaved(r.flows);
        setSlug(r.slug);
        setSavedJson(JSON.stringify(doc));
        localStorage.setItem(lastFlowKey(project.id), r.slug);
      })
      .catch((e) => onError(String(e.message ?? e)));
  };

  const open = (value: string) => {
    if (!catalog || !value) return;
    if (dirty && !window.confirm("This flow has unsaved changes. Open another one anyway?")) return;
    const [kind, id] = value.split(":", 2);
    if (kind === "preset") {
      const p = presets.find((x) => x.id === id);
      if (p) load(p.flow, catalog, null);
    } else {
      api
        .flow(project.id, id)
        .then((d) => {
          load(d, catalog, id);
          localStorage.setItem(lastFlowKey(project.id), id);
        })
        .catch((e) => onError(String(e.message ?? e)));
    }
  };

  const remove = () => {
    if (!slug || !window.confirm(`Delete the saved flow "${name}" from this project? Results already made stay kept.`)) return;
    api
      .deleteFlow(project.id, slug)
      .then((list) => {
        setSaved(list);
        setSlug(null);
        setSavedJson("");
        localStorage.removeItem(lastFlowKey(project.id));
      })
      .catch((e) => onError(String(e.message ?? e)));
  };

  if (!catalog || !ctx) return <div className="panel empty">Loading the flow editor…</div>;

  const problems = preview?.problems ?? [];
  const order = preview?.order.length ? preview.order : runOrder(doc);
  const toRun = order.filter((id) => preview?.nodes[id] && !preview.nodes[id].cached).length;
  const groups = Array.from(new Set(catalog.steps.map((s) => s.group)));
  const selectedNode = nodes.find((n) => n.id === selected) ?? null;

  return (
    <FlowCtx.Provider value={ctx}>
      <div className="flow-editor">
        <div className="flow-toolbar">
          <select value="" onChange={(e) => open(e.target.value)} title="Open a preset or a flow saved in this project">
            <option value="">Open…</option>
            <optgroup label="Presets">
              {presets.map((p) => (
                <option key={p.id} value={`preset:${p.id}`} title={p.description}>
                  {p.experimental ? `${p.name} (experimental only)` : p.name}
                </option>
              ))}
            </optgroup>
            {saved.length > 0 && (
              <optgroup label="Saved in this project">
                {saved.map((f) => (
                  <option key={f.slug} value={`saved:${f.slug}`}>
                    {f.name}
                  </option>
                ))}
              </optgroup>
            )}
          </select>
          <input className="flow-name" value={name} onChange={(e) => setName(e.target.value)} title="The flow's name; saving uses it as the file name" />
          <button onClick={save} disabled={!name.trim()} className={dirty ? "primary" : ""}>
            {dirty ? "Save" : "Saved"}
          </button>
          {slug && (
            <button className="danger" onClick={remove} title="Delete this saved flow">
              Delete
            </button>
          )}
          <div className="seg">
            <button className={view === "graph" ? "on" : ""} onClick={() => (setView("graph"), localStorage.setItem("faw.flowView", "graph"))}>
              Graph
            </button>
            <button className={view === "list" ? "on" : ""} onClick={() => (setView("list"), localStorage.setItem("faw.flowView", "list"))}>
              List
            </button>
          </div>
          <span className="spacer" />
          <select value={mode} onChange={(e) => onModeChange(e.target.value as Mode)} title="Commercial projects only run models whose licences allow commercial use">
            <option value="commercial">Commercial</option>
            <option value="experimental">Experimental</option>
          </select>
          <span className="muted small">
            {runJob
              ? run?.job?.message || "Starting…"
              : preview
                ? `${toRun} of ${order.length} steps will run, ${order.length - toRun} kept`
                : ""}
          </span>
          <button className="primary" disabled={!!runJob || problems.length > 0 || !nodes.length} onClick={() => startRun()}>
            {runJob ? "Running…" : "Run"}
          </button>
        </div>
        {catalog.backend !== "real" && (
          <div className="flow-note muted small">Test mode: steps run with simulated models, so you can try flows without ACE-Step, Flash or a GPU.</div>
        )}
        {problems.length > 0 && (
          <ul className="flow-problems">
            {problems.slice(0, 6).map((p, i) => (
              <li key={i} onClick={() => p.node && setSelected(p.node)}>
                {p.message}
              </li>
            ))}
            {problems.length > 6 && <li>…and {problems.length - 6} more</li>}
          </ul>
        )}
        <div className="flow-main">
          {view === "graph" ? (
            <>
              <aside className="flow-palette">
                <h3>Add a step</h3>
                {groups.map((g) => (
                  <div key={g} className="palette-group">
                    <div className="muted small">{g}</div>
                    {catalog.steps
                      .filter((s) => s.group === g)
                      .map((s) => (
                        <button key={s.type} onClick={() => addStep(s.type)} title={s.description}>
                          {s.label}
                        </button>
                      ))}
                  </div>
                ))}
                <h3>Wires</h3>
                {Object.entries(catalog.port_types).map(([t, p]) => (
                  <div key={t} className="legend small" title={p.help}>
                    <span className="dot" style={{ background: p.color }} /> {p.label}
                  </div>
                ))}
                <p className="muted small">Drag from an output to an input of the same colour. Select a step and press Backspace to remove it.</p>
              </aside>
              <div className="flow-canvas" ref={canvasRef}>
                <ReactFlow<StepNodeT, Edge>
                  className="dark"
                  nodes={nodes}
                  edges={edges}
                  nodeTypes={nodeTypes}
                  onNodesChange={onNodesChange}
                  onEdgesChange={onEdgesChange}
                  onConnect={onConnect}
                  isValidConnection={isValidConnection}
                  onNodeClick={(_, n) => setSelected(n.id)}
                  onPaneClick={() => setSelected(null)}
                  minZoom={0.2}
                  fitView
                  proOptions={{ hideAttribution: false }}
                >
                  <Background gap={20} />
                  <Controls />
                  <MiniMap pannable zoomable />
                </ReactFlow>
              </div>
            </>
          ) : (
            <FlowList doc={doc} order={order} selected={selected} onSelect={setSelected} onChange={setDoc} onDelete={deleteStep} />
          )}
          <FlowInspector
            doc={doc}
            node={selectedNode}
            onName={setName}
            onDescription={setDescription}
            onDelete={deleteStep}
            onRunFrom={(id) => startRun([id])}
            running={!!runJob}
            canRun={problems.length === 0}
          />
        </div>
      </div>
    </FlowCtx.Provider>
  );
}
