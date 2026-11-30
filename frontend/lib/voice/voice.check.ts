// Checks for the pure voice logic. No test runner needed:
//   npx tsx lib/voice/voice.check.ts
// Written without Node imports so it never interferes with the Next.js build.
import { DEFAULT_VAD, Vad, type VadEvent } from "./vad";
import { concat, downsample, encodeWav } from "./wav";
import { SentenceChunker, toSpeakable } from "./speech";
import { isEcho } from "./echo";

let failures = 0;
function check(name: string, ok: boolean, detail = "") {
  console.log(`${ok ? "ok  " : "FAIL"} ${name}${ok ? "" : "  " + detail}`);
  if (!ok) failures++;
}
const eq = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

// ---------------------------------------------------------------- VAD
const BLOCK = 20; // ms per block, like the real thing
function run(vad: Vad, plan: [number, number][], strict = false): VadEvent[] {
  const events: VadEvent[] = [];
  for (const [rms, ms] of plan) {
    for (let t = 0; t < ms; t += BLOCK) {
      const ev = vad.feed(rms, BLOCK, strict);
      if (ev) events.push(ev);
    }
  }
  return events;
}
const QUIET = 0.003;
const VOICE = 0.08;

let ev = run(new Vad(), [[QUIET, 800], [VOICE, 1200], [QUIET, 1200]]);
check("speech after a quiet room: start then end", ev.length === 2 && ev[0]?.type === "start" && ev[1]?.type === "end", JSON.stringify(ev));
check("reports how long the customer actually spoke", ev[1]?.type === "end" && Math.abs((ev[1] as { voicedMs: number }).voicedMs - 1200) < 100, JSON.stringify(ev[1]));

ev = run(new Vad(), [[QUIET, 800], [0.2, 60], [QUIET, 1500]]);
check("a 60 ms click is ignored", ev.length === 0, JSON.stringify(ev));

ev = run(new Vad(), [[QUIET, 800], [VOICE, 200], [QUIET, 1500]]);
check("a 200 ms cough starts then is discarded, not sent to the speech model", ev.length === 2 && ev[1]?.type === "discard", JSON.stringify(ev));

ev = run(new Vad(), [[QUIET, 800], [VOICE, 600], [QUIET, 400], [VOICE, 600], [QUIET, 1200]]);
check("a short mid-sentence pause does not split the utterance", ev.length === 2 && ev[0]?.type === "start" && ev[1]?.type === "end", JSON.stringify(ev));

ev = run(new Vad(), [[0.02, 800], [0.02, 1500]]);
check("a steady loud room (fan, traffic) does not count as speech", ev.length === 0, JSON.stringify(ev));
ev = run(new Vad(), [[0.02, 800], [0.2, 1000], [0.02, 1200]]);
check("...but speech over that loud room still does", ev[0]?.type === "start" && ev[ev.length - 1]?.type === "end", JSON.stringify(ev));

// The assistant's own voice leaking into the mic must not interrupt it.
ev = run(new Vad(), [[QUIET, 800]]);
const normal = run(new Vad(), [[QUIET, 800], [0.02, 600]], false);
const whileAssistantTalks = run(new Vad(), [[QUIET, 800], [0.02, 600]], true);
check("moderate sound counts as speech normally", normal[0]?.type === "start", JSON.stringify(normal));
check("the same sound does NOT interrupt while the assistant talks", whileAssistantTalks.length === 0, JSON.stringify(whileAssistantTalks));
const realBargeIn = run(new Vad(), [[QUIET, 800], [0.1, 600]], true);
check("a clearly louder voice does interrupt", realBargeIn[0]?.type === "start", JSON.stringify(realBargeIn));

ev = run(new Vad({ ...DEFAULT_VAD, maxSpeechMs: 2000 }), [[QUIET, 800], [VOICE, 4000]]);
check("endless noise is cut off at the cap", ev.some((e) => e?.type === "end"), JSON.stringify(ev));

// ---------------------------------------------------------------- WAV
const wav = new DataView(encodeWav(new Float32Array([0, 0.5, -0.5, 1, -1, 2, -2]), 16000));
const tag = (at: number) => String.fromCharCode(...[0, 1, 2, 3].map((i) => wav.getUint8(at + i)));
check("WAV has RIFF/WAVE/fmt/data markers", tag(0) === "RIFF" && tag(8) === "WAVE" && tag(12) === "fmt " && tag(36) === "data");
check("WAV declares 16 kHz mono 16-bit", wav.getUint32(24, true) === 16000 && wav.getUint16(22, true) === 1 && wav.getUint16(34, true) === 16);
check("WAV length is header + 2 bytes per sample", wav.byteLength === 44 + 14 && wav.getUint32(40, true) === 14);
check("samples above full scale are clipped, not wrapped", wav.getInt16(44 + 5 * 2, true) === 0x7fff && wav.getInt16(44 + 6 * 2, true) === -0x8000);

const ds = downsample(new Float32Array(48000).fill(0.5), 48000, 16000);
check("48 kHz -> 16 kHz gives a third of the samples", ds.length === 16000 && Math.abs(ds[100] - 0.5) < 1e-6);
check("downsampling to a higher rate is a no-op", downsample(new Float32Array(10), 16000, 48000).length === 10);
check("concat joins chunks in order", eq([...concat([new Float32Array([1, 2]), new Float32Array([3])])], [1, 2, 3]));

// ---------------------------------------------------------------- sentences
function stream(text: string, step = 4): string[] {
  const c = new SentenceChunker();
  const out: string[] = [];
  for (let i = 0; i < text.length; i += step) out.push(...c.push(text.slice(i, i + step)));
  return [...out, ...c.flush()];
}
check("splits a streamed reply into sentences", eq(stream("Sure. I can help with that. Your refund is ready!"), ["Sure.", "I can help with that.", "Your refund is ready!"]));
check("first sentence goes out immediately, however short", stream("Sure. I can help with that.")[0] === "Sure.");
check("later tiny fragments are merged forward", eq(stream("Sure. Ok. I can help with that today."), ["Sure.", "Ok. I can help with that today."]), JSON.stringify(stream("Sure. Ok. I can help with that today.")));
check("decimals are not sentence ends", eq(stream("The fee is 7.5 percent on every payment. Anything else?"), ["The fee is 7.5 percent on every payment.", "Anything else?"]));
check("abbreviations are not sentence ends", stream("Refunds apply, e.g. within seven days of purchase. Okay then.")[0] === "Refunds apply, e.g. within seven days of purchase.");
check("text arriving one character at a time gives the same result", eq(stream("Sure. I can help with that. Your refund is ready!", 1), stream("Sure. I can help with that. Your refund is ready!", 50)));
const long = "word ".repeat(80);
check("a long unpunctuated run is cut instead of stalling", stream(long, 10).length > 1);
check("flush returns the unfinished tail", eq(new SentenceChunker().flush(), []));

// ---------------------------------------------------------------- speakable text
check("reference numbers are spelled out", toSpeakable("Your reference is LP-3F9A21.") === "Your reference is L P 3 F 9 A 2 1.", toSpeakable("Your reference is LP-3F9A21."));
check("action references too", toSpeakable("Done, ACT-1B2C3D.") === "Done, A C T 1 B 2 C 3 D.");
check("markdown is stripped", toSpeakable("**Pro** costs `$149` a month") === "Pro costs 149 dollars a month", toSpeakable("**Pro** costs `$149` a month"));
check("percent is spoken", toSpeakable("an 8% fee") === "an 8 percent fee");
check("ISO dates are spoken as dates", toSpeakable("renews on 2026-12-29.") === "renews on December 29, 2026.", toSpeakable("renews on 2026-12-29."));
check("bullets and links lose their symbols", toSpeakable("- see [our policy](https://x.test/p)") === "see our policy", toSpeakable("- see [our policy](https://x.test/p)"));

// ---------------------------------------------------------------- echo
const said = ["I don't want to guess on this one, so I've passed it to a human specialist on our support team."];
check("the start of the assistant's own sentence is echo", isEcho("I don't...", said));
check("a garbled copy of it is still echo", isEcho("I don't want to guests on this one", said));
check("a different sentence is not echo", !isEcho("I want a refund on my plan", said));
check("nothing said recently means nothing to compare", !isEcho("I don't", []) && !isEcho("", said));
check('"yes" matches an earlier "say yes" (why echo is only checked for speech that began during the assistant\'s turn)', isEcho("yes", ["Say yes to confirm."]));

// the detector forgets half-heard speech when the mic is being ignored
const v = new Vad();
run(v, [[QUIET, 800], [VOICE, 100]]);
v.reset();
check("reset forgets a half-detected start", run(v, [[VOICE, 100]]).length === 0);

console.log(failures ? `\n${failures} FAILED` : "\nall passed");
if (failures) throw new Error(`${failures} voice checks failed`);
