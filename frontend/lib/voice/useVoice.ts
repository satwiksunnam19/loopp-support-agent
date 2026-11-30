"use client";

import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import type { SSEData } from "../sse";
import { SentenceChunker, toSpeakable } from "./speech";
import { isEcho } from "./echo";
import { BrowserSpeaker, RemoteSpeaker, type Speaker } from "./speaker";
import { Vad } from "./vad";
import { concat, downsample, encodeWav } from "./wav";

export type VoiceState =
  | "off"
  | "starting"
  | "listening" // waiting for the customer
  | "hearing" // the customer is talking
  | "transcribing"
  | "thinking" // the agent is working
  | "speaking"; // the agent is talking; speak to interrupt

type SendFn = (
  text: string,
  opts: { source: "voice"; onEvent: (event: string, data: SSEData) => void }
) => Promise<void>;

type Options = {
  apiUrl: string;
  send: SendFn;
  stopStream: () => void;
};

const TARGET_RATE = 16000; // what speech models want; far smaller than the mic's native rate
const BLOCK_MS = 20;
const PREROLL_MS = 500; // audio kept from before the VAD fired, so the first word isn't clipped
const FILLER_AFTER_MS = 1500; // if the agent is still silent after this, say "one moment"
const HOLDOFF_MS = 700; // keep ignoring the microphone this long after the assistant stops: room echo fades slowly
const ECHO_WINDOW_MS = 30000; // how far back "what we just said" reaches when checking for echo

// Runs on the audio thread and forwards raw samples; all decisions happen on the main thread.
const WORKLET_SRC = `
class Capture extends AudioWorkletProcessor {
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (ch && ch.length) this.port.postMessage(ch.slice(0));
    return true;
  }
}
registerProcessor("capture", Capture);
`;

type Block = { samples: Float32Array; ms: number };

const noopSubscribe = () => () => {};
const detectSupport = () =>
  !!navigator.mediaDevices?.getUserMedia &&
  typeof AudioWorkletNode !== "undefined" &&
  typeof window.speechSynthesis !== "undefined";

export function useVoice({ apiUrl, send, stopStream }: Options) {
  const [state, setStateRaw] = useState<VoiceState>("off");
  const [error, setError] = useState<string | null>(null);
  const [heard, setHeard] = useState("");
  const [interruptions, setInterruptions] = useState(0);
  const [speakerKind, setSpeakerKind] = useState<"browser" | "open-source">("browser");
  // Interrupting by voice only works when the assistant's voice can't leak into the
  // microphone (headphones). Off by default: speakers would make it interrupt itself.
  const [bargeIn, setBargeInState] = useState(false);
  const bargeInRef = useRef(false);

  const stateRef = useRef<VoiceState>("off");
  const analyserRef = useRef<AnalyserNode | null>(null);
  const ctxRef = useRef<AudioContext | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const nodeRef = useRef<AudioWorkletNode | null>(null);
  const speakerRef = useRef<Speaker | null>(null);
  const vadRef = useRef(new Vad());

  // Latest versions of the page's functions, without restarting the microphone on every render.
  const sendRef = useRef(send);
  const stopStreamRef = useRef(stopStream);
  useEffect(() => {
    // Refs are updated after render, never during it.
    sendRef.current = send;
    stopStreamRef.current = stopStream;
  });

  const accum = useRef<Float32Array[]>([]);
  const accumSamples = useRef(0);
  const preroll = useRef<Block[]>([]);
  const utterance = useRef<Float32Array[]>([]);
  const capturing = useRef(false);
  const turn = useRef(0); // identifies the current reply, so a superseded one can tell and stop
  const inFlight = useRef(0); // utterances still being transcribed
  const carry = useRef(""); // words heard so far that are still waiting for the rest of the sentence
  const nextSeq = useRef(0); // numbers utterances as they end...
  const nextDone = useRef(0); // ...so their text is released in the order it was spoken
  const results = useRef(new Map<number, string>());
  const running = useRef(false);
  const holdOffUntil = useRef(0);
  const spokenLog = useRef<{ text: string; t: number }[]>([]);
  const echoRisk = useRef(false); // did the current utterance begin while the assistant was talking?

  const setBargeIn = useCallback((on: boolean) => {
    bargeInRef.current = on;
    setBargeInState(on);
  }, []);

  const setState = useCallback((s: VoiceState) => {
    stateRef.current = s;
    setStateRaw(s);
  }, []);

  // What the browser supports can't be known on the server, so the server render says "no" and
  // the browser corrects it right after hydrating, without a mismatch.
  const supported = useSyncExternalStore(noopSubscribe, detectSupport, () => false);

  // ------------------------------------------------------------------ speaking

  const respond = useCallback(
    async (text: string) => {
      const myTurn = ++turn.current;
      const speaker = speakerRef.current;
      if (!speaker) return;

      setState("thinking");
      const chunker = new SentenceChunker();
      const say = (sentence: string) => {
        if (myTurn !== turn.current) return;
        const spoken = toSpeakable(sentence);
        if (spoken) {
          spokenLog.current.push({ text: spoken, t: performance.now() });
          speaker.speak(spoken);
          setState("speaking");
        }
      };

      // Tool calls can take seconds before any words arrive. A short filler beats dead air.
      const filler = setTimeout(() => {
        if (myTurn === turn.current && stateRef.current === "thinking") {
          spokenLog.current.push({ text: "One moment.", t: performance.now() });
          speaker.speak("One moment.");
        }
      }, FILLER_AFTER_MS);

      await sendRef.current(text, {
        source: "voice",
        onEvent: (event, data) => {
          if (myTurn !== turn.current) return;
          if (event === "token") chunker.push(data.text ?? "").forEach(say);
        },
      });
      clearTimeout(filler);
      if (myTurn !== turn.current) return; // interrupted: the interrupter has taken over

      chunker.flush().forEach(say);
      if (speaker.isSpeaking()) await speaker.whenIdle();
      if (myTurn === turn.current && (stateRef.current === "speaking" || stateRef.current === "thinking")) {
        setState("listening");
      }
    },
    [setState]
  );

  // The customer talked over the agent (or Stop was pressed): stop everything at once.
  const interrupt = useCallback(() => {
    turn.current++;
    stopStreamRef.current(); // aborts the request; the server keeps what had been said
    speakerRef.current?.cancel();
    setInterruptions((n) => n + 1);
  }, []);

  // The "Stop speaking" button and the Space key: interrupting without the microphone.
  const interruptNow = useCallback(() => {
    if (stateRef.current !== "speaking" && stateRef.current !== "thinking") return;
    interrupt();
    holdOffUntil.current = performance.now() + 300;
    setState("listening");
  }, [interrupt, setState]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.code !== "Space") return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (stateRef.current === "speaking" || stateRef.current === "thinking") {
        e.preventDefault();
        interruptNow();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [interruptNow]);

  // ------------------------------------------------------------------ hearing

  const transcribe = useCallback(
    async (wav: ArrayBuffer): Promise<string> => {
      try {
        const res = await fetch(`${apiUrl}/api/voice/transcribe`, {
          method: "POST",
          headers: { "Content-Type": "audio/wav" },
          body: wav,
        });
        if (res.status === 429) {
          setError("That's faster than the speech service allows. Wait a few seconds and try again.");
          return "";
        }
        if (res.status === 503) {
          setError("Speech recognition is busy. Try again in a moment.");
          return "";
        }
        if (!res.ok) return "";
        setError(null);
        const data = await res.json();
        return (data.text as string) ?? "";
      } catch {
        setError("Couldn't reach the speech service.");
        return "";
      }
    },
    [apiUrl]
  );

  // Decide whether to answer now. Held back while the customer is still talking or another
  // piece is still being transcribed, so a pause mid-sentence never splits it into two turns.
  const settle = useCallback(() => {
    if (capturing.current || inFlight.current > 0) return;
    const text = carry.current;
    carry.current = "";
    if (!text) {
      if (stateRef.current === "transcribing" || stateRef.current === "hearing") setState("listening");
      return;
    }
    setHeard(text);
    void respond(text);
  }, [respond, setState]);

  const finishUtterance = useCallback(
    async (blocks: Float32Array[], sampleRate: number, risk: boolean) => {
      const wav = encodeWav(downsample(concat(blocks), sampleRate, TARGET_RATE), TARGET_RATE);
      const seq = nextSeq.current++;
      setState("transcribing");
      inFlight.current++;
      let text = await transcribe(wav);
      inFlight.current--;
      if (!running.current) return;

      // Speech that began while the assistant was talking may just be the assistant, heard
      // through the speakers. If it matches what we recently said, it is not the customer.
      if (text && risk) {
        const cutoff = performance.now() - ECHO_WINDOW_MS;
        const recent = spokenLog.current.filter((e) => e.t >= cutoff).map((e) => e.text);
        if (isEcho(text, recent)) text = "";
      }

      // Transcriptions can finish out of order (a longer first half takes longer than a
      // short second half). Hold each result until everything spoken before it is in.
      results.current.set(seq, text);
      while (results.current.has(nextDone.current)) {
        const t = results.current.get(nextDone.current)!;
        results.current.delete(nextDone.current);
        nextDone.current++;
        if (t) carry.current = `${carry.current} ${t}`.trim();
      }
      settle();
    },
    [settle, setState, transcribe]
  );

  const onBlock = useCallback(
    (block: Float32Array, sampleRate: number) => {
      // Gather the audio thread's tiny frames into ~20 ms blocks.
      accum.current.push(block);
      accumSamples.current += block.length;
      if ((accumSamples.current / sampleRate) * 1000 < BLOCK_MS) return;
      const samples = concat(accum.current);
      accum.current = [];
      accumSamples.current = 0;

      const ms = (samples.length / sampleRate) * 1000;
      let sum = 0;
      for (let i = 0; i < samples.length; i++) sum += samples[i] * samples[i];
      const rms = Math.sqrt(sum / samples.length);

      const s = stateRef.current;
      if (s === "off" || s === "starting") return;

      // Half-duplex: while the assistant talks (and briefly after, as the room rings down)
      // the microphone is ignored, because its voice would be heard as the customer's.
      const now = performance.now();
      const speakerBusy = speakerRef.current?.isSpeaking() ?? false;
      if (speakerBusy) holdOffUntil.current = now + HOLDOFF_MS;
      if (!bargeInRef.current && (speakerBusy || now < holdOffUntil.current)) {
        vadRef.current.reset();
        preroll.current = [];
        return;
      }

      const strict = s === "thinking" || s === "speaking";
      const event = vadRef.current.feed(rms, ms, strict);

      if (capturing.current) utterance.current.push(samples);
      else {
        preroll.current.push({ samples, ms });
        let total = preroll.current.reduce((n, b) => n + b.ms, 0);
        while (total > PREROLL_MS && preroll.current.length > 1) total -= preroll.current.shift()!.ms;
      }

      if (!event) return;

      if (event.type === "start") {
        echoRisk.current = s === "speaking" || speakerBusy || now < holdOffUntil.current;
        if (s === "thinking" || s === "speaking") interrupt();
        capturing.current = true;
        utterance.current = preroll.current.map((b) => b.samples);
        preroll.current = [];
        setState("hearing");
      } else if (event.type === "end") {
        capturing.current = false;
        const blocks = utterance.current;
        utterance.current = [];
        void finishUtterance(blocks, sampleRate, echoRisk.current);
      } else if (event.type === "discard") {
        capturing.current = false;
        utterance.current = [];
        settle(); // words held back earlier are complete now that no more speech is coming
      }
    },
    [finishUtterance, interrupt, settle, setState]
  );

  // ------------------------------------------------------------------ lifecycle

  const stop = useCallback(() => {
    running.current = false;
    turn.current++;
    stopStreamRef.current();
    speakerRef.current?.cancel();
    nodeRef.current?.disconnect();
    streamRef.current?.getTracks().forEach((t) => t.stop());
    void ctxRef.current?.close().catch(() => {});
    nodeRef.current = null;
    streamRef.current = null;
    ctxRef.current = null;
    analyserRef.current = null;
    speakerRef.current = null;
    accum.current = [];
    accumSamples.current = 0;
    preroll.current = [];
    utterance.current = [];
    capturing.current = false;
    carry.current = "";
    results.current.clear();
    nextSeq.current = nextDone.current = inFlight.current = 0;
    spokenLog.current = [];
    holdOffUntil.current = 0;
    setState("off");
  }, [setState]);

  const start = useCallback(async () => {
    if (running.current) return;
    setError(null);
    setHeard("");
    setInterruptions(0);
    setState("starting");
    running.current = true;
    vadRef.current = new Vad();
    spokenLog.current = [];
    holdOffUntil.current = 0;
    results.current.clear();
    nextSeq.current = nextDone.current = inFlight.current = 0;
    carry.current = "";

    try {
      // Echo cancellation matters most here: it keeps the agent's own voice, coming out
      // of the speakers, from being heard as the customer talking.
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
      });
      const AC = window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext!;
      const ctx: AudioContext = new AC();
      const url = URL.createObjectURL(new Blob([WORKLET_SRC], { type: "application/javascript" }));
      await ctx.audioWorklet.addModule(url);
      URL.revokeObjectURL(url);

      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 1024;
      source.connect(analyser);

      const node = new AudioWorkletNode(ctx, "capture");
      node.port.onmessage = (e) => onBlock(e.data as Float32Array, ctx.sampleRate);
      const mute = ctx.createGain(); // some browsers only run a node that reaches the output
      mute.gain.value = 0;
      source.connect(node);
      node.connect(mute).connect(ctx.destination);

      const cfg = await fetch(`${apiUrl}/api/voice/config`).then((r) => r.json()).catch(() => ({ tts: "browser" }));
      const browser = new BrowserSpeaker();
      speakerRef.current = cfg.tts === "groq" ? new RemoteSpeaker(apiUrl, browser) : browser;
      setSpeakerKind(cfg.tts === "groq" ? "open-source" : "browser");

      ctxRef.current = ctx;
      streamRef.current = stream;
      nodeRef.current = node;
      analyserRef.current = analyser;
      setState("listening");
    } catch (err: unknown) {
      running.current = false;
      setError(
        (err as { name?: string } | null)?.name === "NotAllowedError"
          ? "Microphone access was blocked. Allow it in the browser's address bar and try again."
          : "Couldn't start the microphone."
      );
      stop();
    }
  }, [apiUrl, onBlock, setState, stop]);

  useEffect(() => stop, [stop]); // release the microphone if the page goes away

  return {
    state, error, heard, interruptions, speakerKind, supported, analyserRef,
    bargeIn, setBargeIn, interruptNow, start, stop,
  };
}
