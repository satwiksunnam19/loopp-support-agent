// The assistant's voice. Two interchangeable implementations behind one interface:
// the browser's built-in voices (free, works everywhere) and an open-weight model
// served through the backend. Both speak one sentence at a time and can be cut off.

export interface Speaker {
  speak(text: string): void; // queue a sentence
  cancel(): void; // stop now and forget the queue (the customer interrupted)
  isSpeaking(): boolean;
  whenIdle(): Promise<void>; // resolves once the queue has finished playing
}

function pickVoice(): SpeechSynthesisVoice | null {
  const english = window.speechSynthesis.getVoices().filter((v) => v.lang.toLowerCase().startsWith("en"));
  return (
    english.find((v) => /samantha|google us english|natural|premium|enhanced/i.test(v.name)) ??
    english.find((v) => v.default) ??
    english[0] ??
    null
  );
}

export class BrowserSpeaker implements Speaker {
  private pending = 0;
  private generation = 0; // bumped on cancel so late "ended" callbacks from old sentences are ignored
  private waiters: Array<() => void> = [];

  speak(text: string) {
    const u = new SpeechSynthesisUtterance(text);
    const voice = pickVoice();
    if (voice) u.voice = voice;
    u.lang = "en-US";
    u.rate = 1.05;

    const gen = this.generation;
    this.pending++;
    const done = () => {
      if (gen !== this.generation) return;
      this.pending = Math.max(0, this.pending - 1);
      if (this.pending === 0) this.release();
    };
    u.onend = done;
    u.onerror = done;
    window.speechSynthesis.speak(u);
  }

  cancel() {
    this.generation++;
    this.pending = 0;
    window.speechSynthesis.cancel();
    this.release();
  }

  isSpeaking() {
    return this.pending > 0;
  }

  whenIdle() {
    return this.pending === 0 ? Promise.resolve() : new Promise<void>((r) => this.waiters.push(r));
  }

  private release() {
    const w = this.waiters;
    this.waiters = [];
    w.forEach((f) => f());
  }
}

/**
 * Open-weight TTS through the backend. Each sentence is requested as soon as it is
 * known (so the next one is ready before the current one ends) and played in order.
 * If the service fails, that sentence is spoken by the browser instead, so a TTS
 * outage never leaves the customer in silence.
 */
export class RemoteSpeaker implements Speaker {
  private chain: Promise<void> = Promise.resolve();
  private pending = 0;
  private generation = 0;
  private audio: HTMLAudioElement | null = null;
  private controller = new AbortController();
  private waiters: Array<() => void> = [];

  constructor(private apiUrl: string, private fallback: Speaker) {}

  speak(text: string) {
    const gen = this.generation;
    this.pending++;
    const audio = fetch(`${this.apiUrl}/api/voice/speak`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
      signal: this.controller.signal,
    }).then((r) => {
      if (!r.ok) throw new Error(`tts ${r.status}`);
      return r.blob();
    });
    audio.catch(() => {}); // handled below, in order; this just prevents an unhandled-rejection warning

    this.chain = this.chain.then(async () => {
      if (gen !== this.generation) return;
      try {
        const blob = await audio;
        if (gen !== this.generation) return;
        await this.play(blob);
      } catch {
        if (gen === this.generation) {
          this.fallback.speak(text);
          await this.fallback.whenIdle();
        }
      } finally {
        if (gen === this.generation) {
          this.pending = Math.max(0, this.pending - 1);
          if (this.pending === 0) this.release();
        }
      }
    });
  }

  private play(blob: Blob) {
    const url = URL.createObjectURL(blob);
    const a = new Audio(url);
    this.audio = a;
    return new Promise<void>((resolve) => {
      const finish = () => {
        URL.revokeObjectURL(url);
        resolve();
      };
      a.onended = finish;
      a.onerror = finish;
      a.play().catch(finish);
    });
  }

  cancel() {
    this.generation++;
    this.pending = 0;
    this.controller.abort();
    this.controller = new AbortController();
    this.audio?.pause();
    this.fallback.cancel();
    this.release();
  }

  isSpeaking() {
    return this.pending > 0;
  }

  whenIdle() {
    return this.pending === 0 ? Promise.resolve() : new Promise<void>((r) => this.waiters.push(r));
  }

  private release() {
    const w = this.waiters;
    this.waiters = [];
    w.forEach((f) => f());
  }
}
