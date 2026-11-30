// The fields the backend's events carry. Each event sets only some of them.
export interface SSEData {
  label?: string;
  text?: string;
  id?: string;
  name?: string;
  ok?: boolean;
  summary?: string;
  ms?: number;
  ticket?: string;
  kind?: string;
  reason?: string;
  step?: string;
  detail?: string;
}

export type SSEHandler = (event: string, data: SSEData) => void;

// Carries the HTTP status, so the page can tell "slow down" (429) from "server unreachable".
export class HttpError extends Error {
  constructor(public status: number) {
    super(`Request failed: HTTP ${status}`);
  }
}

export async function streamSSE(
  url: string,
  body: unknown,
  onEvent: SSEHandler,
  signal?: AbortSignal
): Promise<void> {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });

  if (!res.ok || !res.body) {
    throw new HttpError(res.status);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.split("\n\n");
    buffer = frames.pop() ?? "";

    for (const frame of frames) {
      let event = "message";
      let data = "";
      for (const line of frame.split("\n")) {
        if (line.startsWith("event:")) event = line.slice(6).trim();
        else if (line.startsWith("data:")) data += line.slice(5).trim();
      }
      if (data) onEvent(event, JSON.parse(data));
    }
  }
}
