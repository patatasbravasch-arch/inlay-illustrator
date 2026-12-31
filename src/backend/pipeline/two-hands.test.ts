import { describe, expect, test } from "bun:test";
import type { AnalyzerClientLike } from "../services/types.js";
import { TWO_HANDS, withTwoHands } from "./two-hands.js";

const system = { role: "system" as const, content: "Preset." };
const user = { role: "user" as const, content: "{}" };
const count = (v: unknown) => JSON.stringify(v).split("Hands and held objects").length - 1;

async function send(phase: string, options: Record<string, unknown> = {}, messages: unknown[] = [system, user]) {
  let seen: { messages: unknown; options: Record<string, unknown> } | undefined;
  const client = withTwoHands({ async complete(_c, m, o) {
    seen = { messages: m, options: o as never };
    return { raw: "{}", parsed: {} };
  } } as AnalyzerClientLike);
  await client.complete({}, messages as never, { ...options, diagnostic: { phase } } as never);
  return seen!;
}

describe("two-hands rule", () => {
  test("reaches every V5 scene request once and leaves the caller's messages alone", async () => {
    for (const phase of ["v5-split-initial", "v5-split-detail", "v5-interaction-led"]) {
      const { messages } = await send(phase);
      expect((messages as typeof system[])[0]!.content).toBe("Preset.\n\n" + TWO_HANDS);
      expect(count(messages)).toBe(1);
    }
    expect(system.content).toBe("Preset.");
  });

  test("goes into the cached prefix once, or the live part when the prefix has no system message", async () => {
    const cached = { cacheSegments: [{ messages: [system] }, { messages: [system] }], liveMessages: [user] };
    const a = (await send("v5-split-detail", { cachePartition: cached })).options.cachePartition as typeof cached;
    expect([count(a.cacheSegments[0]), count(a.cacheSegments[1]), count(a.liveMessages)]).toEqual([1, 0, 0]);
    expect(count(cached)).toBe(0);
    const live = { cacheSegments: [{ messages: [user] }], liveMessages: [system, user] };
    const b = (await send("v5-split-detail", { cachePartition: live })).options.cachePartition as typeof live;
    expect([count(b.cacheSegments), count(b.liveMessages)]).toEqual([0, 1]);
  });

  test("supports content parts and skips other requests", async () => {
    const parts = [{ role: "system", content: [{ type: "text", text: "Preset." }] }, user];
    expect(count((await send("v5-interaction-led", {}, parts)).messages)).toBe(1);
    expect(count((await send("character-analysis")).messages)).toBe(0);
  });
});
