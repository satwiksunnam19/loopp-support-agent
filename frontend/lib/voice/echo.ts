// Catching the assistant's own voice when it leaks back into the microphone.
//
// We know exactly what we just said, so a transcript that is mostly made of those same
// words, in the same order, is almost certainly echo rather than the customer. This is
// only applied to speech that began while the assistant was talking; "yes" said after it
// finished is a real answer even though the assistant's last sentence contained "yes".

const words = (s: string) =>
  s
    .toLowerCase()
    .replace(/[^a-z0-9' ]+/g, " ")
    .split(/\s+/)
    .filter(Boolean);

export function isEcho(heard: string, recentlySpoken: string[], minRatio = 0.6): boolean {
  const h = words(heard);
  const s = words(recentlySpoken.join(" "));
  if (!h.length || !s.length) return false;

  // Longest common subsequence of words: tolerant of words the recogniser dropped or garbled.
  const dp = Array.from({ length: h.length + 1 }, () => new Array<number>(s.length + 1).fill(0));
  for (let i = 1; i <= h.length; i++) {
    for (let j = 1; j <= s.length; j++) {
      dp[i][j] = h[i - 1] === s[j - 1] ? dp[i - 1][j - 1] + 1 : Math.max(dp[i - 1][j], dp[i][j - 1]);
    }
  }
  return dp[h.length][s.length] / h.length >= minRatio;
}
