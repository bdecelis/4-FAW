import { describe, expect, it } from "vitest";
import {
  addStepAutoWired,
  canConnect,
  canConnectInFlow,
  connect,
  contentSignature,
  downstream,
  inputSources,
  modelAllowed,
  newNodeId,
  removeStep,
  runOrder,
  type Catalog,
  type FlowDoc,
} from "./flowLogic";

const port = (name: string, type: string, optional = false) => ({ name, type, label: name, optional }) as never;

const catalog: Catalog = {
  version: 1,
  backend: "mock",
  port_types: {
    lyrics: { label: "Lyrics", color: "#a", help: "" },
    midi: { label: "MIDI master", color: "#b", help: "" },
    mix: { label: "Mix", color: "#c", help: "" },
    stem: { label: "Stem", color: "#d", help: "" },
    stems: { label: "Stems", color: "#e", help: "" },
  },
  steps: [
    { type: "write_song", label: "Write", group: "Write", description: "", inputs: [port("lyrics", "lyrics", true)], outputs: [port("midi", "midi")], options: [], models: [], default_model: null },
    { type: "flash_song", label: "Flash", group: "Render", description: "", inputs: [port("midi", "midi")], outputs: [port("song", "mix")], options: [], models: [], default_model: null },
    {
      type: "carve_instruments",
      label: "Carve",
      group: "Separate",
      description: "",
      inputs: [port("mix", "mix"), port("midi", "midi")],
      outputs: [port("stems", "stems")],
      options: [{ name: "seed", label: "Seed", kind: "int", default: 1, help: "", advanced: false, nullable: false }],
      models: [
        { id: "acestep-1.5-base", name: "ACE-Step", tier: "open", licence: "MIT", conditions: [], notes: "", allowed: { commercial: true, experimental: true } },
        { id: "deformer", name: "DeFormer", tier: "non_commercial", licence: "CC BY-NC", conditions: [], notes: "", allowed: { commercial: false, experimental: true } },
      ],
      default_model: "acestep-1.5-base",
    },
    { type: "mix", label: "Mix", group: "Mix", description: "", inputs: [port("stems", "stems", true), port("vocal", "stem", true)], outputs: [port("mix", "mix")], options: [], models: [], default_model: null },
  ],
};

const n = (id: string, type: string) => ({ id, type, model: null, options: {}, position: { x: 0, y: 0 }, label: "" });

const doc: FlowDoc = {
  version: 1,
  name: "t",
  description: "",
  nodes: [n("mix", "mix"), n("song", "write_song"), n("carve", "carve_instruments"), n("flash", "flash_song")],
  edges: [
    { id: "1", source: "song", source_port: "midi", target: "flash", target_port: "midi" },
    { id: "2", source: "flash", source_port: "song", target: "carve", target_port: "mix" },
    { id: "3", source: "song", source_port: "midi", target: "carve", target_port: "midi" },
    { id: "4", source: "carve", source_port: "stems", target: "mix", target_port: "stems" },
  ],
};

describe("flow wiring", () => {
  it("connects only ports of the same type", () => {
    expect(canConnect(catalog, doc.nodes, { source: "flash", sourceHandle: "out:song", target: "carve", targetHandle: "in:mix" })).toBe(true);
    expect(canConnect(catalog, doc.nodes, { source: "song", sourceHandle: "out:midi", target: "carve", targetHandle: "in:mix" })).toBe(false);
    expect(canConnect(catalog, doc.nodes, { source: "mix", sourceHandle: "out:mix", target: "mix", targetHandle: "in:stems" })).toBe(false);
  });

  it("refuses a wire that would make a loop", () => {
    // mix's output is a Mix, carve's input takes one, but carve already feeds mix.
    expect(canConnectInFlow(catalog, doc, { source: "mix", sourceHandle: "out:mix", target: "carve", targetHandle: "in:mix" })).toBe(false);
  });

  it("replaces the wire already in an input", () => {
    const edges = connect(doc.edges, "mix", "mix", "carve", "mix");
    const into = edges.filter((e) => e.target === "carve" && e.target_port === "mix");
    expect(into).toHaveLength(1);
    expect(into[0].source).toBe("mix");
  });
});

describe("flow order", () => {
  it("orders steps by their wires", () => {
    expect(runOrder(doc)).toEqual(["song", "flash", "carve", "mix"]);
  });

  it("finds the steps after a step", () => {
    expect([...downstream(doc, "flash")].sort()).toEqual(["carve", "mix"]);
    expect(downstream(doc, "mix").size).toBe(0);
  });

  it("ignores screen positions when telling whether the flow changed", () => {
    const moved = { ...doc, nodes: doc.nodes.map((x) => ({ ...x, position: { x: 5, y: 9 } })) };
    expect(contentSignature(moved)).toBe(contentSignature(doc));
    const edited = { ...doc, nodes: doc.nodes.map((x) => (x.id === "carve" ? { ...x, model: "deformer" } : x)) };
    expect(contentSignature(edited)).not.toBe(contentSignature(doc));
  });
});

describe("list view helpers", () => {
  it("wires a new step to the latest matching outputs", () => {
    const { doc: next, id } = addStepAutoWired(catalog, doc, "carve_instruments");
    expect(id).toBe("carve-instruments");
    const ins = next.edges.filter((e) => e.target === id);
    // The latest Mix in run order is the mix step's output; the MIDI master comes from song.
    expect(ins.find((e) => e.target_port === "mix")?.source).toBe("mix");
    expect(ins.find((e) => e.target_port === "midi")?.source).toBe("song");
    expect(next.nodes.find((x) => x.id === id)?.model).toBe("acestep-1.5-base");
    expect(next.nodes.find((x) => x.id === id)?.options).toEqual({ seed: 1 });
  });

  it("removes a step with its wires", () => {
    const next = removeStep(doc, "flash");
    expect(next.nodes.map((x) => x.id)).not.toContain("flash");
    expect(next.edges.some((e) => e.source === "flash" || e.target === "flash")).toBe(false);
    expect(inputSources(catalog, next, "carve").find((s) => s.input.name === "mix")?.from).toBeNull();
  });

  it("names new steps uniquely", () => {
    expect(newNodeId("mix", ["mix"])).toBe("mix-2");
    expect(newNodeId("mix", ["mix", "mix-2"])).toBe("mix-3");
  });

  it("greys out non-commercial models outside experimental mode", () => {
    const carve = catalog.steps[2];
    expect(modelAllowed(carve, "deformer", "commercial")).toBe(false);
    expect(modelAllowed(carve, "deformer", "experimental")).toBe(true);
    expect(modelAllowed(carve, null, "commercial")).toBe(true);
  });
});
