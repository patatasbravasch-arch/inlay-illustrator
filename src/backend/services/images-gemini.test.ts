import { describe, expect, test } from "bun:test";
import { buildGeminiParameters, geminiPrompt, comfyPrompt, nearestGeminiAspectRatio } from "./images.js";
import { generationProviderFromLumiverse, isGeminiLumiverseProvider } from "../../shared/contract/config.js";

describe("Gemini image connections", () => {
  test("google_gemini connections use the flat-prompt (ComfyUI) path", () => {
    expect(generationProviderFromLumiverse("google_gemini")).toBe("comfy-ui");
    expect(isGeminiLumiverseProvider("google_gemini")).toBe(true);
    expect(isGeminiLumiverseProvider("comfyui")).toBe(false);
    expect(generationProviderFromLumiverse("novelai")).toBe("novelai");
    expect(generationProviderFromLumiverse("openai")).toBeNull();
  });

  test("sizes map to the closest Gemini aspect ratio", () => {
    expect(nearestGeminiAspectRatio(832, 1216)).toBe("2:3");
    expect(nearestGeminiAspectRatio(1216, 832)).toBe("3:2");
    expect(nearestGeminiAspectRatio(1024, 1024)).toBe("1:1");
    expect(nearestGeminiAspectRatio(1920, 1080)).toBe("16:9");
  });

  test("parameters carry the aspect ratio and the reference image, nothing ComfyUI-specific", () => {
    const built = buildGeminiParameters({ prompt: "x", width: 832, height: 1216, comfy: { sourceImage: { data: "data:image/png;base64,QUJD", mimeType: "image/png" } } } as never, () => 7);
    expect(built.parameters).toEqual({ aspectRatio: "2:3", resolvedSourceImages: [{ data: "QUJD", mimeType: "image/png" }] });
    expect(built.seed).toBe(7);
    const plain = buildGeminiParameters({ prompt: "x", width: 1024, height: 1024 } as never, () => 1);
    expect(plain.parameters).toEqual({ aspectRatio: "1:1" });
  });

  test("all scene references are sent, deduplicated and capped at 6", () => {
    const img = (d: string) => ({ data: d, mimeType: "image/png" });
    const built = buildGeminiParameters({ prompt: "x", width: 832, height: 1216, comfy: { sourceImage: img("A"), sourceImages: [img("A"), img("B"), img("A"), img("C"), img("D"), img("E"), img("F"), img("G")] } } as never, () => 1);
    expect((built.parameters.resolvedSourceImages as { data: string }[]).map((s) => s.data)).toEqual(["A", "B", "C", "D", "E", "F"]);
  });

  test("Anima quality, score, rating and random artist tags are dropped for Gemini", () => {
    expect(geminiPrompt("masterpiece, best quality, score_7, safe, @some artist, 1girl, aiko, red scarf, cafe")).toBe("1girl, aiko, red scarf, cafe");
    expect(geminiPrompt("1boy, smiling")).toBe("1boy, smiling");
    expect(geminiPrompt("1boy, white background, simple background, very tall \\(193 cm\\)")).toBe("1boy, softly blurred atmospheric painted background with warm light, very tall (193 cm)");
    expect(geminiPrompt("adult woman, fully grown adult, realistic adult proportions, adult facial features")).toBe("adult woman, fully grown adult, adult proportions, adult facial features");
  });
});

describe("comfyPrompt / weighted Anima artists", () => {
  test("ComfyUI: the first flat background becomes a soft indoor one, others are dropped", () => {
    expect(comfyPrompt("1girl, white background, simple background, smile")).toBe("1girl, blurry background, indoors, soft lighting, smile");
    expect(comfyPrompt("1boy, hallway")).toBe("1boy, hallway");
  });
  test("Gemini drops weighted Anima artist tags", () => {
    expect(geminiPrompt("(@ciloranko:0.7), @sy4, 1girl")).toBe("1girl");
  });
});
