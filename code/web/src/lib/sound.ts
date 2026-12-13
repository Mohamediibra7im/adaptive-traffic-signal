/** Simulator sound effects, synthesized with the Web Audio API (no audio files).
 *  - traffic bed: filtered noise whose loudness follows moving and stopped vehicles
 *  - signal tick on yellow, soft two-note chime on a new green (pitch per junction)
 *  - occasional horn when queues build up, and one when a car breaks down */
import type { Frame } from "./types";

const JUNCTION_PITCH: Record<string, number> = { "1": 0, "2": 2, "5": 4, "6": 7 }; // semitones

class SimSound {
  private ctx: AudioContext | null = null;
  private master!: GainNode;
  private flow!: GainNode;
  private rumble!: GainNode;
  private lastCue = 0;
  private lastHorn = 0;
  private prev: Frame | null = null;

  /** Call from a click: browsers only allow audio to start after a user gesture. */
  start() {
    if (!this.ctx) this.build();
    void this.ctx!.resume();
    this.master.gain.setTargetAtTime(0.9, this.ctx!.currentTime, 0.15);
  }

  stop() {
    if (!this.ctx) return;
    this.master.gain.setTargetAtTime(0, this.ctx.currentTime, 0.12);
    this.prev = null;
  }

  /** Feed the current frame (a few times a second). `speed` is the playback multiplier. */
  update(frame: Frame | undefined, speed: number) {
    const ctx = this.ctx;
    if (!ctx || !frame || ctx.state !== "running") return;
    const now = ctx.currentTime;
    let moving = 0, stopped = 0, broken = 0;
    for (const v of frame.vehicles) {
      if (v[5]) broken++;
      else if (v[4]) stopped++;
      else moving++;
    }
    this.flow.gain.setTargetAtTime(Math.min(0.22, moving / 450), now, 0.4);
    this.rumble.gain.setTargetAtTime(Math.min(0.32, stopped / 260), now, 0.6);

    const prev = this.prev;
    this.prev = frame;
    if (!prev || frame.t < prev.t || frame.t - prev.t > 30 * Math.max(1, speed / 10)) return; // seek or jump: no cues
    // signal cues, rate-limited so fast playback stays pleasant
    for (const [id, l] of Object.entries(frame.lights)) {
      const p = prev.lights[id];
      if (!p || now - this.lastCue < 0.12) continue;
      const semi = JUNCTION_PITCH[id] ?? 0;
      if (l.yellow && !p.yellow) {
        this.tick(semi);
        this.lastCue = now;
      } else if (!l.yellow && (p.yellow || l.phase !== p.phase)) {
        this.chime(semi);
        this.lastCue = now;
      }
    }
    const prevBroken = prev.vehicles.reduce((n, v) => n + v[5], 0);
    if (broken > prevBroken) this.horn(true);
    else if (stopped > 60 && now - this.lastHorn > 5 && Math.random() < stopped / 900) this.horn(false);
  }

  private build() {
    const ctx = (this.ctx = new AudioContext());
    this.master = ctx.createGain();
    this.master.gain.value = 0;
    const comp = ctx.createDynamicsCompressor();
    this.master.connect(comp).connect(ctx.destination);

    // brown noise, looped
    const len = ctx.sampleRate * 4, buf = ctx.createBuffer(1, len, ctx.sampleRate), d = buf.getChannelData(0);
    let last = 0;
    for (let i = 0; i < len; i++) d[i] = last = (last + 0.02 * (Math.random() * 2 - 1)) / 1.02;
    const layer = (type: BiquadFilterType, freq: number, q: number) => {
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.loop = true;
      src.playbackRate.value = 0.9 + Math.random() * 0.2;
      const f = ctx.createBiquadFilter();
      f.type = type;
      f.frequency.value = freq;
      f.Q.value = q;
      const g = ctx.createGain();
      g.gain.value = 0;
      src.connect(f).connect(g).connect(this.master);
      src.start();
      return g;
    };
    this.flow = layer("bandpass", 520, 0.6);   // tyres on asphalt
    this.rumble = layer("lowpass", 110, 0.9);  // idling engines
  }

  private tone(freq: number, at: number, dur: number, vol: number, type: OscillatorType = "sine") {
    const ctx = this.ctx!, o = ctx.createOscillator(), g = ctx.createGain();
    o.type = type;
    o.frequency.value = freq;
    g.gain.setValueAtTime(0, at);
    g.gain.linearRampToValueAtTime(vol, at + 0.008);
    g.gain.exponentialRampToValueAtTime(0.0001, at + dur);
    o.connect(g).connect(this.master);
    o.start(at);
    o.stop(at + dur + 0.02);
  }

  private tick(semi: number) {
    const t = this.ctx!.currentTime;
    this.tone(1400 * 2 ** (semi / 12), t, 0.05, 0.12, "square");
  }

  private chime(semi: number) {
    const t = this.ctx!.currentTime, base = 660 * 2 ** (semi / 12);
    this.tone(base, t, 0.35, 0.09);
    this.tone(base * 1.5, t + 0.07, 0.45, 0.07);
  }

  private horn(loud: boolean) {
    const ctx = this.ctx!, t = ctx.currentTime;
    this.lastHorn = t;
    const dur = loud ? 0.55 : 0.28;
    for (const f of [392, 494]) this.tone(f * (0.97 + Math.random() * 0.06), t, dur, loud ? 0.07 : 0.04, "sawtooth");
  }
}

export const simSound = new SimSound();
