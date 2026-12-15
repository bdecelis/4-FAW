// Plays every track's active take in sync with the Web Audio API.
//
// All stems are the full song length on one grid, so playback starts every source at the
// same AudioContext time with the same offset; Web Audio schedules them sample-accurately.

export interface PlayableTrack {
  id: string;
  url: string | null;
  gain: number;
  pan: number;
}

interface Channel {
  gain: GainNode;
  pan: StereoPannerNode;
}

export class AudioEngine {
  private ctx: AudioContext | null = null;
  private master: GainNode | null = null;
  private buffers = new Map<string, Promise<AudioBuffer>>();
  private channels = new Map<string, Channel>();
  private sources: AudioBufferSourceNode[] = [];
  private startedAt = 0;
  private startOffset = 0;
  private duration = 0;
  playing = false;
  loop = true;

  private context(): AudioContext {
    if (!this.ctx) {
      this.ctx = new AudioContext({ latencyHint: "interactive" });
      this.master = this.ctx.createGain();
      this.master.connect(this.ctx.destination);
    }
    return this.ctx;
  }

  load(url: string): Promise<AudioBuffer> {
    let p = this.buffers.get(url);
    if (!p) {
      const ctx = this.context();
      p = fetch(url)
        .then((r) => {
          if (!r.ok) throw new Error(`Could not load ${url}`);
          return r.arrayBuffer();
        })
        .then((b) => ctx.decodeAudioData(b));
      this.buffers.set(url, p);
      p.catch(() => this.buffers.delete(url));
    }
    return p;
  }

  private channel(id: string): Channel {
    let ch = this.channels.get(id);
    if (!ch) {
      const ctx = this.context();
      ch = { gain: ctx.createGain(), pan: ctx.createStereoPanner() };
      ch.gain.connect(ch.pan).connect(this.master!);
      this.channels.set(id, ch);
    }
    return ch;
  }

  /** Update gain and pan live. Inaudible tracks (muted, or not soloed) get gain 0. */
  setMix(tracks: PlayableTrack[], audible: Set<string>): void {
    const ctx = this.context();
    for (const t of tracks) {
      const ch = this.channel(t.id);
      ch.gain.gain.setTargetAtTime(audible.has(t.id) ? t.gain : 0, ctx.currentTime, 0.01);
      ch.pan.pan.setTargetAtTime(t.pan, ctx.currentTime, 0.01);
    }
  }

  async play(tracks: PlayableTrack[], audible: Set<string>, fromSeconds: number, songSeconds: number): Promise<void> {
    this.stop();
    const ctx = this.context();
    if (ctx.state === "suspended") await ctx.resume();
    const loaded = await Promise.all(
      tracks.filter((t) => t.url).map(async (t) => ({ t, buf: await this.load(t.url!) })),
    );
    this.setMix(tracks, audible);
    this.duration = songSeconds;
    const when = ctx.currentTime + 0.05;
    const offset = Math.min(Math.max(0, fromSeconds), songSeconds);
    for (const { t, buf } of loaded) {
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.loop = this.loop;
      src.loopStart = 0;
      src.loopEnd = Math.min(songSeconds, buf.duration);
      src.connect(this.channel(t.id).gain);
      src.start(when, offset);
      this.sources.push(src);
    }
    this.startedAt = when;
    this.startOffset = offset;
    this.playing = true;
  }

  stop(): void {
    for (const s of this.sources) {
      try {
        s.stop();
      } catch {
        /* already stopped */
      }
      s.disconnect();
    }
    this.sources = [];
    if (this.playing) this.startOffset = this.position();
    this.playing = false;
  }

  /** Current play position in seconds. */
  position(): number {
    if (!this.playing || !this.ctx) return this.startOffset;
    const t = this.startOffset + Math.max(0, this.ctx.currentTime - this.startedAt);
    if (this.duration <= 0) return t;
    return this.loop ? t % this.duration : Math.min(t, this.duration);
  }

  seek(seconds: number): void {
    this.startOffset = seconds;
  }
}

export const engine = new AudioEngine();
