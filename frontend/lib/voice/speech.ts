// Getting text ready to be spoken: split a streaming reply into sentences so speech can
// start before the answer is finished, and rewrite things that read badly aloud.

const ABBREVIATION = /\b(e\.g|i\.e|vs|mr|mrs|ms|dr|etc)\.$/i;
const MIN_SENTENCE = 12; // shorter fragments are merged into the next one
const MAX_BUFFER = 220; // a run with no punctuation is cut at a comma or space instead of stalling

export class SentenceChunker {
  private buf = "";
  private emitted = 0;

  /** Add streamed text; returns any sentences that are now complete. */
  push(delta: string): string[] {
    this.buf += delta;
    const out: string[] = [];
    // A sentence ends at . ! ? followed by whitespace, or at a line break. Requiring the
    // whitespace means "7.5" and a half-arrived "e.g." are never cut early.
    const boundary = /[.!?]+["')\]]*\s+|\n+/g;
    let start = 0;
    let m: RegExpExecArray | null;
    while ((m = boundary.exec(this.buf))) {
      const end = m.index + m[0].length;
      const candidate = this.buf.slice(start, end).trim();
      if (ABBREVIATION.test(candidate)) continue;
      // The very first sentence goes out at once so speech starts quickly; after that,
      // tiny fragments ("Ok.") are held back and joined to the next sentence.
      if (this.emitted > 0 && candidate.length < MIN_SENTENCE) continue;
      out.push(candidate);
      start = end;
      this.emitted++;
    }
    this.buf = this.buf.slice(start);

    if (this.buf.length > MAX_BUFFER) {
      const cut = Math.max(this.buf.lastIndexOf(", ", 200), this.buf.lastIndexOf(" ", 200));
      if (cut > 40) {
        out.push(this.buf.slice(0, cut + 1).trim());
        this.buf = this.buf.slice(cut + 1);
        this.emitted++;
      }
    }
    return out;
  }

  /** The stream ended: whatever is left is the last sentence. */
  flush(): string[] {
    const rest = this.buf.trim();
    this.buf = "";
    return rest ? [rest] : [];
  }
}

const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const spell = (s: string) => s.split("").join(" ");

/** Rewrite text for the ear: no markdown, codes spelled out, money and dates said naturally. */
export function toSpeakable(text: string): string {
  return text
    .replace(/\[([^\]]*)\]\([^)]*\)/g, "$1") // [label](url) -> label
    .replace(/[*_`#>]+/g, "") // emphasis, code, headings, quotes
    .replace(/^\s*[-•]\s+/gm, "") // bullet markers
    .replace(/\b(LP|ACT)-([A-Z0-9]{6})\b/g, (_, p, code) => `${spell(p)} ${spell(code)}`)
    .replace(/\$(\d[\d,]*(?:\.\d+)?)/g, "$1 dollars")
    .replace(/(\d)\s?%/g, "$1 percent")
    .replace(/\b(\d{4})-(\d{2})-(\d{2})\b/g, (_, y, m, d) => `${MONTHS[+m - 1] ?? m} ${+d}, ${y}`)
    .replace(/\s+/g, " ")
    .trim();
}
