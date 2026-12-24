import { describe, expect, test } from "bun:test";
import { animaCalmFraming, animaWarmColours, comfyAnimaPrompt } from "./images.js";

const KELLIN = [
  "masterpiece, best quality, soft lighting, soft shading, muted colors, painterly, 1boy, dutch angle, from below, indoors, night, backstage, black curtain",
  "Low-angle tilted camera positioned near the floor in front of the man, angled up toward his chest. Dim backstage corridor with a heavy black curtain behind.",
  "",
  "male, black hair, black leather jacket, standing",
  "Pivoting sharply on one heel, arm extended forward pointing one finger straight ahead.",
].join("\n");

describe("ComfyUI warm colours", () => {
  test("drops muted colors, adds warm wording and a warm light for a dark scene", () => {
    const out = animaWarmColours(KELLIN);
    const header = out.split("\n")[0]!;
    expect(header).not.toContain("muted colors");
    expect(header).toContain("soft shading, soft warm lighting, natural colors, warm stage lights, painterly");
    expect(out).toContain("Warm-lit backstage corridor");
  });
  test("a daytime scene gets the warm palette but no extra light source", () => {
    const out = animaWarmColours("best quality, soft shading, muted colors, 1girl, indoors, day, cafe\nQuiet cafe with afternoon light.");
    expect(out.split("\n")[0]).toBe("best quality, soft shading, soft warm lighting, natural colors, 1girl, indoors, day, cafe");
  });
});

describe("ComfyUI calm framing", () => {
  test("removes odd angles, rewrites the camera sentence and the heel pivot", () => {
    const out = animaCalmFraming(KELLIN);
    const header = out.split("\n")[0]!;
    expect(header).not.toMatch(/dutch angle|from below/);
    expect(header).toContain("eye level");
    expect(header).toContain("cowboy shot");
    expect(out.split("\n")[1]).toBe("Eye-level camera, medium shot. Dim backstage corridor with a heavy black curtain behind.");
    expect(out).toContain("Turning, arm extended forward");
  });
  test("keeps an eye-level camera sentence and an existing shot size", () => {
    const p = "best quality, from side, outdoors\nEye-level camera to the side. Rooftop.\n\nfemale, upper body, standing";
    const out = animaCalmFraming(p);
    expect(out.split("\n")[1]).toBe("Eye-level camera to the side. Rooftop.");
    expect(out).not.toContain("cowboy shot");
  });
  test("comfyAnimaPrompt chains both after the Anima prompt", () => {
    const out = comfyAnimaPrompt(KELLIN);
    expect(out).toContain("warm stage lights");
    expect(out).not.toContain("muted colors");
    expect(out).not.toContain("dutch angle");
  });
});
