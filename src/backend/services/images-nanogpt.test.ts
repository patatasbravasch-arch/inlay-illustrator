import { describe, expect, test } from "bun:test";
import { normalizeConfig } from "../../shared/contract/index.js";
import { createFakeHost } from "../testing/fake-host.js";
import { buildNanoGPTParameters, createImageService, isNanoGPTAnimaModel, nanoGPTOptions, nanoGPTReferencePrompt, stripAdultGuardWording, stripRealismWording, animaWeightedArtists, animaCharacterSentences, animaCastNegative, nanoGPTImageLabels, animaSoftStyle } from "./images.js";
import { generationProviderFromLumiverse, isNanoGPTLumiverseProvider } from "../../shared/contract/config.js";

const SEEDREAM = "bytedance/seedream-v5.0-flash/edit";
const REF = { data: "data:image/png;base64,QQ==", mimeType: "image/png" };

function conn(id: string, model: string, defaults: Record<string, unknown> = {}) {
  return { id, name: id, provider: "nanogpt", api_url: "", model, is_default: false, has_api_key: true, default_parameters: defaults, metadata: {}, created_at: 0, updated_at: 0 };
}
function setup(defaults: Record<string, unknown> = {}) {
  const fake = createFakeHost();
  fake.imageConnections.push(conn("ng", SEEDREAM, defaults));
  const config = normalizeConfig({ image: { connectionId: "ng" } });
  const images = createImageService({ host: fake.host, userId: fake.userId, loadConfig: async () => config, sleep: async () => undefined, now: () => 1, seedSource: () => 7 });
  return { fake, images };
}

describe("NanoGPT image connections", () => {
  test("nanogpt connections use the flat-prompt (ComfyUI/Anima) path", () => {
    expect(generationProviderFromLumiverse("nanogpt")).toBe("comfy-ui");
    expect(isNanoGPTLumiverseProvider("NanoGPT")).toBe(true);
    expect(isNanoGPTAnimaModel("anima/text-to-image")).toBe(true);
    expect(isNanoGPTAnimaModel(SEEDREAM)).toBe(false);
  });

  test("Anima: size tier + aspect ratio, negative prompt and seed through the raw override, never a reference", () => {
    const b = buildNanoGPTParameters({ purpose: "chat", prompt: "p", negativePrompt: "bad", width: 832, height: 1216, seed: 7, comfy: { sourceImage: REF } } as any, "anima/text-to-image");
    expect(b.model).toBe("anima/text-to-image");
    expect(b.parameters.size).toBe("1k");
    expect(JSON.parse(String(b.parameters.rawRequestOverride))).toEqual({ resolution: "1k", aspect_ratio: "2:3", seed: 7, negative_prompt: "bad, weibo username, signature, logo, watermark, text" });
    expect(b.parameters.referenceImages).toBeUndefined();
    const wide = buildNanoGPTParameters({ purpose: "chat", prompt: "p", width: 1536, height: 1024, seed: 1 } as any, "anima/text-to-image");
    expect(JSON.parse(String(wide.parameters.rawRequestOverride))).toMatchObject({ resolution: "1.5k", aspect_ratio: "3:2" });
  });

  test("Seedream connection: the reference goes to Seedream (no negative), without one Anima draws", () => {
    const withRef = buildNanoGPTParameters({ purpose: "chat", prompt: "p", negativePrompt: "bad", width: 832, height: 1216, seed: 7, comfy: { sourceImage: REF } } as any, SEEDREAM);
    expect(withRef.model).toBe(SEEDREAM);
    expect(withRef.referenceSent).toBe(true);
    expect(withRef.parameters.referenceImages).toEqual([{ data: "QQ==", mimeType: "image/png" }]);
    expect(JSON.parse(String(withRef.parameters.rawRequestOverride))).toEqual({ resolution: "1k", aspect_ratio: "2:3", seed: 7 });
    expect(withRef.restyle).toMatchObject({ model: "anima/text-to-image", strength: 0.7 });
    const noRef = buildNanoGPTParameters({ purpose: "chat", prompt: "p", negativePrompt: "bad", width: 832, height: 1216, seed: 7 } as any, SEEDREAM);
    expect(noRef.model).toBe("anima/text-to-image");
    expect(noRef.referenceSent).toBe(false);
    expect(JSON.parse(String(noRef.parameters.rawRequestOverride)).negative_prompt).toBe("bad, weibo username, signature, logo, watermark, text");
  });

  test("options from the connection defaults; reference prompt is plain language without quality/artist tags", () => {
    expect(nanoGPTOptions({})).toEqual({ noReferenceModel: "anima/text-to-image", restyle: true, restyleStrength: 0.7, restyleSceneStrength: 0.7 });
    expect(nanoGPTOptions({ inlayAnimaRestyle: false }).restyle).toBe(false);
    expect(animaWeightedArtists("a, \\(@sy4:0.9\\), \\(@ao \\(ao0 0nemu\\):0.7\\), b")).toBe("a, (@sy4:0.9), (@ao \\(ao0 0nemu\\):0.7), b");
    expect(nanoGPTOptions({ inlayAnimaRestyle: true, inlayRestyleStrength: 0.4, inlayNoReferenceModel: "anima/text-to-image-lora" })).toEqual({ noReferenceModel: "anima/text-to-image-lora", restyle: true, restyleStrength: 0.4, restyleSceneStrength: 0.7 });
    const p = nanoGPTReferencePrompt("masterpiece, best quality, score_7, safe, (@sy4:0.9), 1girl, black hair, smile");
    expect(p).toContain("Take only the identity from the reference images");
    expect(p).toContain("Not manhwa");
    const q = nanoGPTReferencePrompt("1girl, adult woman, fully grown adult, realistic adult proportions, adult facial features, natural head-to-body ratio, normal human scale, black hair");
    expect(q).toContain("adult woman");
    expect(q).toContain("black hair");
    expect(q).not.toMatch(/realistic adult proportions|natural head-to-body|normal human scale|adult facial features/);
    expect(stripRealismWording("a, realistic, b")).toBe("a, b");
    expect(stripAdultGuardWording("1girl, adult woman, realistic adult proportions, natural head-to-body ratio, normal human scale, black hair")).toBe("1girl, adult woman, black hair");
    expect(p).toContain("black hair");
    expect(p).not.toContain("@sy4");
    expect(p).not.toContain("score_7");
  });

  test("service: Seedream with the reference, then (when enabled) Anima image-to-image on its picture", async () => {
    const plain = setup({ inlayAnimaRestyle: false });
    await plain.images.generate({ purpose: "chat", prompt: "masterpiece, 1girl, black hair", negativePrompt: "bad", width: 832, height: 1216, comfy: { sourceImage: REF } } as any);
    expect(plain.fake.imageGenCalls).toHaveLength(1);
    expect(plain.fake.imageGenCalls[0]!.input).toMatchObject({ model: SEEDREAM });
    expect(String(plain.fake.imageGenCalls[0]!.input.prompt)).toContain("Take only the identity");

    const two = setup();
    const out = await two.images.generate({ purpose: "chat", prompt: "masterpiece, 1girl, black hair", negativePrompt: "bad", width: 832, height: 1216, comfy: { sourceImage: REF } } as any);
    expect(two.fake.imageGenCalls).toHaveLength(2);
    const second = two.fake.imageGenCalls[1]!.input as any;
    expect(second.model).toBe("anima/text-to-image");
    expect(second.parameters.strength).toBe(0.7);
    expect(second.parameters.referenceImages).toHaveLength(1);
    expect(String(second.prompt)).toContain("1girl");
    expect(out.imageId).toBe(String(two.fake.imageGenCalls[1]!.result!.imageId));
    expect(out.imageId).not.toBe(String(two.fake.imageGenCalls[0]!.result!.imageId));
  });

  test("service: a failed restyle keeps the Seedream picture", async () => {
    const s = setup({ inlayAnimaRestyle: true });
    let n = 0;
    const orig = s.fake.host.imageGen.generate.bind(s.fake.host.imageGen);
    (s.fake.host.imageGen as any).generate = async (input: any) => { n += 1; if (n === 2) throw new Error("boom"); return orig(input); };
    const out = await s.images.generate({ purpose: "chat", prompt: "1girl", negativePrompt: "", width: 832, height: 1216, retries: 0, comfy: { sourceImage: REF } } as any);
    expect(n).toBe(2);
    expect(out.imageId).toBe(String(s.fake.imageGenCalls[0]!.result!.imageId));
  });
});

describe("Anima multi-character prompt", () => {
  const flat = "masterpiece, 1girl, 1boy, \\(@sy4:0.9\\), night, rooftop\nCamera to the side.\n\nmale, adult male, long black hair, tattoo sleeve, tartan trousers\nLeaning down, kissing.\n\nfemale, black hair, crown braid, black cocktail dress\nPressed against the glass.";
  test("each character gets one labelled sentence and the head count", () => {
    const out = animaCharacterSentences(flat);
    expect(out).toContain("The man: adult male, long black hair, tattoo sleeve, tartan trousers. Leaning down, kissing.");
    expect(out).toContain("The woman: black hair, crown braid, black cocktail dress. Pressed against the glass.");
    expect(out).toContain("Only 1 man and 1 woman in the picture");
    expect(out.startsWith("masterpiece, 1girl, 1boy")).toBe(true);
  });
  test("a single character is left alone", () => {
    const one = "masterpiece, 1girl\n\nfemale, black hair";
    expect(animaCharacterSentences(one)).toBe(one);
  });
  test("cast negative keeps extra people out", () => {
    expect(animaCastNegative(flat)).toBe("multiple boys, multiple girls, extra person, crowd");
    expect(animaCastNegative("masterpiece, scenery")).toBe("");
  });
});

describe("NanoGPT one reference per character", () => {
  const flat = "masterpiece, 1girl, 1boy, night\n\nmale, long black hair, tattoo sleeve\nLeaning down.\n\nfemale, black hair, crown braid\nAgainst the glass.";
  const img = (label: string) => ({ data: "data:image/png;base64,QUJD", mimeType: "image/png", label });
  test("every cast image is sent, labelled, and the prompt names who is who", () => {
    const built = buildNanoGPTParameters({ prompt: flat, width: 832, height: 1216, comfy: { castImages: [img("man"), img("woman")], sourceImage: { data: "x", mimeType: "image/png" } } } as never, "bytedance/seedream-v5.0-flash/edit", () => 1, nanoGPTOptions({ inlayAnimaRestyle: false }));
    expect((built.parameters.referenceImages as unknown[]).length).toBe(2);
    expect(built.referenceLabels).toEqual(["man", "woman"]);
    const p = nanoGPTReferencePrompt(flat, built.referenceLabels);
    expect(p).toContain("Reference image 1 is the man, image 2 is the woman");
    expect(p).toContain("The man: long black hair, tattoo sleeve.");
    expect(p).toContain("The woman: black hair, crown braid.");
    expect(p).toContain("Only 1 man and 1 woman");
  });
  test("without cast images the single reference is kept (fallback)", () => {
    const built = buildNanoGPTParameters({ prompt: flat, width: 832, height: 1216, comfy: { sourceImages: [{ data: "a", mimeType: "image/png" }, { data: "b", mimeType: "image/png" }] } } as never, "bytedance/seedream-v5.0-flash/edit", () => 1, nanoGPTOptions({ inlayAnimaRestyle: false }));
    expect((built.parameters.referenceImages as unknown[]).length).toBe(1);
    expect(built.referenceLabels).toBeUndefined();
  });
  test("labels: none for one image, ordinals for two of a kind", () => {
    expect(nanoGPTImageLabels(["woman"])).toBe("");
    expect(nanoGPTImageLabels(["man", "man"])).toContain("image 2 is the second man");
  });
});

describe("NanoGPT identity-only reference (another outfit of the character)", () => {
  test("the prompt says to take face and hair only and the outfit from the text", () => {
    const built = buildNanoGPTParameters({ prompt: "1girl, 1boy\n\nmale, black hair\n\nfemale, cocktail dress", width: 832, height: 1216, comfy: { castImages: [{ data: "QUJD", mimeType: "image/png", label: "woman", identityOnly: true }] } } as never, "bytedance/seedream-v5.0-flash/edit", () => 1, nanoGPTOptions({ inlayAnimaRestyle: false }));
    expect(built.referenceIdentityOnly).toEqual([true]);
    const p = nanoGPTReferencePrompt("1girl\n\nfemale, cocktail dress", built.referenceLabels, built.referenceIdentityOnly);
    expect(p).toContain("For the woman (image 1) use the image for face, hair and identity only");
    expect(nanoGPTImageLabels(["man", "woman"], [false, false])).not.toContain("identity only;");
  });
});

describe("Anima soft style (comfy_9 look)", () => {
  test("bright/watercolor tags become muted colors, the rest is kept", () => {
    const out = animaSoftStyle("masterpiece, soft lighting, thin lineart, soft shading, bright colors, bright lighting, watercolor, painterly, 1girl\nCamera.\n\nfemale, red lips");
    expect(out.split("\n")[0]).toBe("masterpiece, soft lighting, thin lineart, soft shading, muted colors, painterly, 1girl");
    expect(out).toContain("female, red lips");
    expect(animaSoftStyle("a, muted colors")).toBe("a, muted colors");
  });
});

describe("NanoGPT scene repass strength and extra negative", () => {
  const scene = "1girl, 1boy\n\nmale, long black hair\n\nfemale, black dress";
  const ref = { comfy: { castImages: [{ data: "QUJD", mimeType: "image/png", label: "woman" }] } };
  test("two characters: repass 0.8; one character: 0.7; Anima negative gets the watermark tags", () => {
    const two = buildNanoGPTParameters({ prompt: scene, width: 1024, height: 1024, ...ref } as never, "bytedance/seedream-v5.0-flash/edit", () => 1, nanoGPTOptions({}));
    expect(two.restyle?.strength).toBe(0.7);
    expect(String(two.restyle?.parameters.rawRequestOverride)).toContain("weibo username, signature, logo");
    const one = buildNanoGPTParameters({ prompt: "1girl, black hair", width: 832, height: 1216, ...ref } as never, "bytedance/seedream-v5.0-flash/edit", () => 1, nanoGPTOptions({}));
    expect(one.restyle?.strength).toBe(0.7);
  });
});

