// Types and calls for the backend API.

import type { Catalog, FlowDoc, FlowRunState, Preset, Preview, SavedFlow } from "./flowLogic";

export type Mode = "commercial" | "experimental";

export const ACE_TRACKS = [
  "drums",
  "percussion",
  "bass",
  "keyboard",
  "guitar",
  "strings",
  "brass",
  "woodwinds",
  "synth",
  "fx",
  "vocals",
  "backing_vocals",
] as const;
export type TrackName = (typeof ACE_TRACKS)[number];

export interface Section {
  name: string;
  start_bar: number;
  bars: number;
}

export interface PlannedStem {
  name: string;
  track: TrackName;
  prompt: string;
  listens_to: string[];
  sections: string[];
  lyrics: string;
}

export interface ArrangementPlan {
  description: string;
  caption: string;
  bpm: number;
  key: string;
  beats_per_bar: number;
  bars: number;
  sections: Section[];
  stems: PlannedStem[];
  source: string;
  notes: string;
}

export interface ProjectInfo {
  id: string;
  name: string;
  mode: Mode;
  sample_rate: number;
  bpm: number;
  beats_per_bar: number;
  key: string;
  bars: number;
  sections: Section[];
  plan: ArrangementPlan | null;
  created_at: number;
}

export interface Recipe {
  id: string;
  task: string;
  method: string;
  model_id: string;
  prompt: string;
  instruction: string;
  lyrics: string;
  seed: number | null;
  settings: Record<string, unknown>;
  context_take_ids: string[];
  created_at: number;
}

export interface Take {
  id: string;
  track_id: string;
  audio_hash: string;
  length: number;
  recipe_id: string | null;
  parent_take_id: string | null;
  label: string;
  created_at: number;
  recipe: Recipe | null;
  stale: boolean;
}

export interface Track {
  id: string;
  name: string;
  role: string;
  position: number;
  gain: number;
  pan: number;
  mute: number;
  solo: number;
  active_take_id: string | null;
  takes: Take[];
}

export interface Snapshot {
  project: ProjectInfo;
  tracks: Track[];
  licence_audit: string[];
}

export interface ProjectSummary {
  id: string;
  name: string;
  mode: Mode;
  bpm: number;
  key: string;
  bars: number;
  created_at: number;
}

export interface Job {
  id: string;
  kind: string;
  project_id: string | null;
  title: string;
  status: "queued" | "running" | "done" | "failed";
  progress: number;
  message: string;
  result: unknown;
  error: string | null;
}

export interface Health {
  version: string;
  backend: string;
  music_model: { ok: boolean; detail?: string };
  planner: { ok: boolean; detail?: string };
}

async function call<T>(method: string, url: string, body?: unknown): Promise<T> {
  const init: RequestInit = { method };
  if (body instanceof FormData) init.body = body;
  else if (body !== undefined) {
    init.body = JSON.stringify(body);
    init.headers = { "Content-Type": "application/json" };
  }
  const r = await fetch(url, init);
  if (!r.ok) {
    let detail = r.statusText;
    try {
      const j = await r.json();
      detail =
        typeof j.detail === "string"
          ? j.detail
          : j.detail?.problems
            ? `${j.detail.message}: ${j.detail.problems.map((p: { message: string }) => p.message).join("; ")}`
            : JSON.stringify(j.detail);
    } catch {
      /* keep status text */
    }
    throw new Error(detail);
  }
  return r.json() as Promise<T>;
}

export const api = {
  health: () => call<Health>("GET", "/api/health"),
  projects: () => call<ProjectSummary[]>("GET", "/api/projects"),
  project: (id: string) => call<Snapshot>("GET", `/api/projects/${id}`),
  createProject: (p: { name: string; mode: Mode; bpm: number; key: string; bars: number; beats_per_bar: number }) =>
    call<Snapshot>("POST", "/api/projects", p),
  patchProject: (id: string, p: { name?: string; mode?: Mode }) => call<Snapshot>("PATCH", `/api/projects/${id}`, p),
  plan: (id: string, description: string, lyrics: string, letPlannerChooseGrid: boolean) =>
    call<Job>("POST", `/api/projects/${id}/plan`, {
      description,
      lyrics,
      let_planner_choose_grid: letPlannerChooseGrid,
    }),
  savePlan: (id: string, plan: ArrangementPlan) => call<Snapshot>("PUT", `/api/projects/${id}/plan`, plan),
  build: (id: string, opts: { method: "layered" | "fallback"; seed_option: string; seed: number | null }) =>
    call<Job>("POST", `/api/projects/${id}/build`, opts),
  addTrack: (id: string, name: string, role: string) => call<Snapshot>("POST", `/api/projects/${id}/tracks`, { name, role }),
  patchTrack: (id: string, tid: string, p: Partial<{ name: string; gain: number; pan: number; mute: boolean; solo: boolean; active_take_id: string }>) =>
    call<Snapshot>("PATCH", `/api/projects/${id}/tracks/${tid}`, p),
  deleteTrack: (id: string, tid: string) => call<Snapshot>("DELETE", `/api/projects/${id}/tracks/${tid}`),
  upload: (id: string, tid: string, file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return call<Snapshot>("POST", `/api/projects/${id}/tracks/${tid}/upload`, fd);
  },
  regenerate: (id: string, tid: string, prompt: string | null, seed: number | null) =>
    call<Job>("POST", `/api/projects/${id}/tracks/${tid}/regenerate`, { prompt, seed }),
  peaks: (id: string, hash: string) => call<number[]>("GET", `/api/projects/${id}/audio/${hash}/peaks`),
  audioUrl: (id: string, hash: string) => `/api/projects/${id}/audio/${hash}`,
  jobs: () => call<Job[]>("GET", "/api/jobs"),
  runM1: (opts: Record<string, unknown>) => call<Job>("POST", "/api/experiments/m1", opts),
  // Flow editor
  flowCatalog: () => call<Catalog>("GET", "/api/flows/catalog"),
  flowPresets: () => call<Preset[]>("GET", "/api/flows/presets"),
  checkFlow: (flow: FlowDoc, mode: Mode) => call<Preview>("POST", "/api/flows/check", { flow, mode }),
  flows: (id: string) => call<SavedFlow[]>("GET", `/api/projects/${id}/flows`),
  flow: (id: string, slug: string) => call<FlowDoc>("GET", `/api/projects/${id}/flows/${encodeURIComponent(slug)}`),
  saveFlow: (id: string, flow: FlowDoc) => call<{ slug: string; flows: SavedFlow[] }>("PUT", `/api/projects/${id}/flows`, flow),
  deleteFlow: (id: string, slug: string) => call<SavedFlow[]>("DELETE", `/api/projects/${id}/flows/${encodeURIComponent(slug)}`),
  runFlow: (id: string, flow: FlowDoc, force: string[] = []) => call<Job>("POST", `/api/projects/${id}/flows/run`, { flow, force }),
  flowRun: (jobId: string) => call<FlowRunState>("GET", `/api/flows/runs/${jobId}`),
  flowResultUrl: (url: string) => `/api/flows/results/${url}`,
};

/** Subscribe to job events over the WebSocket, reconnecting if it drops. */
export function subscribeJobs(onJob: (job: Job) => void, onHello: (jobs: Job[]) => void): () => void {
  let ws: WebSocket | null = null;
  let closed = false;
  let retry: number | undefined;
  const connect = () => {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.onmessage = (e) => {
      const msg = JSON.parse(e.data);
      if (msg.type === "hello") onHello(msg.jobs);
      else if (msg.type === "job") onJob(msg.job);
    };
    ws.onclose = () => {
      if (!closed) retry = window.setTimeout(connect, 1500);
    };
  };
  connect();
  return () => {
    closed = true;
    window.clearTimeout(retry);
    ws?.close();
  };
}
