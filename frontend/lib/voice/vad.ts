// Voice-activity detection: decide, from the loudness of the microphone, when the
// customer starts and stops talking. Pure logic with no browser APIs, so it can be
// tested with synthetic audio.

export type VadEvent =
  | { type: "start" }
  | { type: "end"; voicedMs: number }
  | { type: "discard" } // something loud, but too short to be speech (a cough, a click)
  | null;

export type VadOptions = {
  calibrateMs: number; // listen to the room first; never trigger during this
  startMs: number; // voice must be sustained this long before it counts as speech
  endMs: number; // this much silence ends an utterance
  minSpeechMs: number; // shorter than this is noise
  maxSpeechMs: number; // hard cap so a noisy room can't record forever
  minRms: number; // absolute floor: even a silent room needs this much energy
  ratio: number; // how far above the room's noise floor counts as voice
  hysteresis: number; // once talking, stay "in speech" until below this share of the threshold
  strictBoost: number; // extra loudness required while the assistant is talking
};

export const DEFAULT_VAD: VadOptions = {
  calibrateMs: 600,
  startMs: 160,
  endMs: 850,
  minSpeechMs: 300,
  maxSpeechMs: 20000,
  minRms: 0.012,
  ratio: 3,
  hysteresis: 0.7,
  strictBoost: 2,
};

export class Vad {
  noiseFloor = 0.004;
  private calibrated = 0;
  private calibSum = 0;
  private calibN = 0;
  private speaking = false;
  private voicedRun = 0;
  private silence = 0;
  private elapsed = 0;
  private voiced = 0;

  constructor(private o: VadOptions = DEFAULT_VAD) {}

  get inSpeech() {
    return this.speaking;
  }

  /** Forget any half-detected speech (used while the microphone is being ignored). */
  reset() {
    this.speaking = false;
    this.voicedRun = this.silence = this.elapsed = this.voiced = 0;
  }

  threshold(strict = false) {
    const base = Math.max(this.o.minRms, this.noiseFloor * this.o.ratio);
    return strict ? base * this.o.strictBoost : base;
  }

  /**
   * Feed one block of audio. `strict` is true while the assistant is speaking: its own
   * voice leaks into the microphone, so interrupting it must take a clearly louder voice.
   */
  feed(rms: number, dtMs: number, strict = false): VadEvent {
    if (this.calibrated < this.o.calibrateMs) {
      this.calibrated += dtMs;
      this.calibSum += rms;
      this.calibN += 1;
      this.noiseFloor = this.calibSum / this.calibN; // a loud room raises the bar instead of triggering forever
      return null;
    }

    const th = this.threshold(strict);

    if (!this.speaking) {
      if (rms >= th) {
        this.voicedRun += dtMs;
      } else {
        this.voicedRun = 0;
        this.noiseFloor = 0.97 * this.noiseFloor + 0.03 * rms; // follow slow changes in room noise
      }
      if (this.voicedRun >= this.o.startMs) {
        this.speaking = true;
        this.voiced = this.voicedRun;
        this.elapsed = this.voicedRun;
        this.silence = 0;
        return { type: "start" };
      }
      return null;
    }

    this.elapsed += dtMs;
    if (rms >= th * this.o.hysteresis) {
      this.silence = 0;
      this.voiced += dtMs;
    } else {
      this.silence += dtMs;
    }

    if (this.silence >= this.o.endMs || this.elapsed >= this.o.maxSpeechMs) {
      const voiced = this.voiced;
      this.speaking = false;
      this.voicedRun = this.silence = this.elapsed = this.voiced = 0;
      return voiced >= this.o.minSpeechMs ? { type: "end", voicedMs: voiced } : { type: "discard" };
    }
    return null;
  }
}
