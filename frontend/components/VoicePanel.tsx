"use client";

import { useEffect, useRef, type MutableRefObject } from "react";
import type { VoiceState } from "@/lib/voice/useVoice";

type Props = {
  state: VoiceState;
  analyserRef: MutableRefObject<AnalyserNode | null>;
  error: string | null;
  heard: string;
  interruptions: number;
  speakerKind: "browser" | "open-source";
  bargeIn: boolean;
  onBargeInChange: (on: boolean) => void;
  onInterrupt: () => void;
  onStop: () => void;
};

const label = (s: VoiceState, bargeIn: boolean): string =>
  ({
    off: "Voice is off",
    starting: "Starting the microphone…",
    listening: "Listening. Speak whenever you like.",
    hearing: "Hearing you…",
    transcribing: "Transcribing…",
    thinking: "Thinking…",
    speaking: bargeIn ? "Speaking. Talk to interrupt." : "Speaking. Press Space or tap Stop to interrupt.",
  })[s];

// One colour per state so the panel is readable at a glance, including on camera.
const COLOR: Record<VoiceState, string> = {
  off: "#525252",
  starting: "#525252",
  listening: "#737373",
  hearing: "#22c55e",
  transcribing: "#a78bfa",
  thinking: "#a78bfa",
  speaking: "#38bdf8",
};

const BARS = 56;

function Waveform({ state, analyserRef }: Pick<Props, "state" | "analyserRef">) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    let raf = 0;
    const samples = new Uint8Array(1024);

    const draw = (t: number) => {
      const dpr = window.devicePixelRatio || 1;
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
        canvas.width = w * dpr;
        canvas.height = h * dpr;
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const levels = new Array<number>(BARS).fill(0.04);
      const analyser = analyserRef.current;
      if (state === "speaking") {
        // The browser gives no access to its own speech audio, so this animates while it talks.
        for (let i = 0; i < BARS; i++) {
          levels[i] = 0.18 + 0.3 * Math.abs(Math.sin(t / 150 + i * 0.55)) * Math.abs(Math.sin(t / 430 + i * 0.21));
        }
      } else if (state === "thinking" || state === "transcribing") {
        for (let i = 0; i < BARS; i++) levels[i] = 0.06 + 0.05 * Math.abs(Math.sin(t / 260 + i * 0.4));
      } else if (analyser && (state === "listening" || state === "hearing")) {
        // The real microphone signal: peak amplitude of each slice of the waveform.
        analyser.getByteTimeDomainData(samples);
        const per = Math.floor(samples.length / BARS);
        for (let i = 0; i < BARS; i++) {
          let peak = 0;
          for (let j = 0; j < per; j++) peak = Math.max(peak, Math.abs(samples[i * per + j] - 128) / 128);
          levels[i] = Math.min(0.04 + peak * 2.2, 1);
        }
      }

      ctx.fillStyle = COLOR[state];
      const gap = 3;
      const bw = w / BARS - gap;
      for (let i = 0; i < BARS; i++) {
        const bh = Math.max(levels[i] * h, 3);
        ctx.beginPath();
        ctx.roundRect(i * (bw + gap), (h - bh) / 2, bw, bh, 2);
        ctx.fill();
      }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [state, analyserRef]);

  return <canvas ref={canvasRef} className="h-16 w-full" aria-label="Audio waveform" />;
}

export default function VoicePanel({ state, analyserRef, error, heard, interruptions, speakerKind, bargeIn, onBargeInChange, onInterrupt, onStop }: Props) {
  return (
    <div className="mt-3 rounded-lg border border-neutral-700 p-3" role="region" aria-label="Voice mode">
      <Waveform state={state} analyserRef={analyserRef} />
      <div className="mt-2 flex items-center justify-between gap-3 text-xs">
        <span style={{ color: COLOR[state] }} className="font-medium" aria-live="polite">
          {label(state, bargeIn)}
        </span>
        <span className="text-neutral-500">
          {interruptions > 0 ? `Interrupted ${interruptions}×` : ""}
          {interruptions > 0 ? " · " : ""}
          {speakerKind === "open-source" ? "open-source voice" : "browser voice"}
        </span>
        <div className="flex gap-2">
          {(state === "speaking" || state === "thinking") && (
            <button onClick={onInterrupt} className="rounded border border-sky-600 px-2 py-0.5 text-sky-400">
              Stop speaking
            </button>
          )}
          <button onClick={onStop} className="rounded border border-neutral-600 px-2 py-0.5 text-neutral-300">
            End voice
          </button>
        </div>
      </div>
      <label className="mt-2 flex items-center gap-2 text-[11px] text-neutral-400">
        <input type="checkbox" checked={bargeIn} onChange={(e) => onBargeInChange(e.target.checked)} />
        Interrupt by talking (use headphones, or the speakers will interrupt themselves)
      </label>
      {heard && (
        <p className="mt-2 text-xs text-neutral-400">
          Heard: <span className="text-neutral-200">&ldquo;{heard}&rdquo;</span>
        </p>
      )}
      {error && <p className="mt-2 text-xs text-amber-400">{error}</p>}
    </div>
  );
}
