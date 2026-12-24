/**
 * ImageService over Lumiverse image-gen connections (`spindle.imageGen.generate`; spec/novelai.md §9, spec/lumiverse-host.md §3).
 *
 * NovelAI (host provider LV/src/image-gen/providers/novelai.ts):
 * - Host parameters: `resolution "WxH"` (width/height are ignored by the host), `sampler`, `steps`, `guidance` (-> scale),
 *   `seed` (non-negative safe integer; random uint32 when empty, AM `Ii`/`c2` @108822), `negativePrompt` (the ONLY negative the
 *   host reads), `characterTags [{tags}]`, `resolvedReferenceImages` + `referenceFidelity` (V4.5 director references, V5 uses the upstream body override).
 * - Everything the host does not expose goes through `parameters.rawRequestOverride` (a JSON string deep-merged into the OUTER body
 *   `{input, model, action, parameters}`; arrays replace): `noise_schedule`, `cfg_rescale`, `qualityToggle`, `add_original_image`,
 *   `extra_noise_seed`, `skip_cfg_above_sigma`, per-character `characterPrompts[].{center,uc}` and `v4_prompt` /
 *   `v4_negative_prompt` char captions with centers + `use_coords` / `use_order` (AM body `jut` @108897-108966), and img2img
 *   (`action:"img2img"`, `parameters.{image,strength,noise}`, AM `CSt`/`exe` @158090-158104). A connection-level
 *   `rawRequestOverride` default is kept underneath ours.
 * - V5 Medium (AM 0.9.90 `Imt` N 153476): `nai-diffusion-5-full` + effort "medium" sends the model
 *   `nai-diffusion-5-full-medium` (as the host `model`: `rawRequestOverride` cannot replace the protected `model` key), 14 steps,
 *   Euler Ancestral and empty negatives, with NovelAI's Medium request fields. The stored settings are never touched.
 * ComfyUI: host workflow mapping (`parameters.workflow_id`), img2img through `resolvedSourceImages` + `denoise` (also mirrored into
 *   `comfyui_field_values`) when the workflow maps `init_image`.
 * Other providers: prompt / negative / size / seed only.
 *
 * Queue: one serial queue per provider kind and user (AM NovelAI job queue `xAt` @166738 / provider queue `Sbe` @120002) with
 * `runtime.novelaiParallelIntervalSec` between the end of one request and the start of the next.
 * Retries: AM dispatcher `_yt.generate` @120130-120173 / `byt` @120076: `generationAutoRetryCount` (0..10) extra attempts, fixed
 * 100 ms, on transient errors; exhausted -> IMAGE_REQUEST_RETRY_EXHAUSTED. `retries: 0` when an outer dispatcher retries.
 * Port: NovelAI's "Concurrent generation is locked" (another image runs on the account) is not an attempt: the request
 * waits 2, 4, 6, 8, 10, 10, ... s, up to LOCKED_WAIT_BUDGET_MS in total, also when the caller retries itself (`retries: 0`),
 * so a busy or shared account is waited out rather than failing after a few 100 ms retries.
 * Abort: `imageGen.generate` has no signal, so an abort stops waiting (queue / retry / request) and discards a late result
 * (the persisted host image is deleted best effort). NovelAI keeps drawing an image we stopped waiting for (abort, timeout):
 * the queue stays closed until it settles (at most 60 s), so the next request does not run into the account lock.
 */
import { applyNovelAIDirectorReferences } from "../../engine/core/asset-maid-core.js";
import { formatAnimaFlatPrompt } from "../../engine/compose/provider-prompt.js";
import {
  generationProviderFromLumiverse,
  isGeminiLumiverseProvider,
  isNanoGPTLumiverseProvider,
  isNovelAIMedium,
  novelAISamplingOptions,
  isNovelAIV5Model,
  supportsV5References,
  normalizeNovelAIEffort,
  NOVELAI_V5_MEDIUM_MODEL,
  type NovelAISampling,
  normalizeConfig,
  promptCodecForProvider,
  type ImageConnectionSummary,
  type InlayConfig,
  type ModelOption,
  type RpcError,
} from "../../shared/contract/index.js";
import { fail, isAbortLike, RpcFailure, toRpcError } from "../rpc/errors.js";
import { LAYOUT_FIELD, LAYOUT_NODE, layoutPayload, readLayout, type SceneLayout } from "../../shared/scene-layout.js";
import type { ImageGenerateRequest, ImageGenerateResult, ImageService, ResolvedImageTarget, RunLog, SpindleHost } from "./types.js";
import { abortError, asArray, asRecord, errorMessage, raceAbort, sleep, str, TtlCache } from "./util.js";

export const IMAGE_RETRY_DELAY_MS = 100;
/** Retry wait after NovelAI's account lock: 2 s per attempt, at most 10 s. */
export const LOCKED_RETRY_STEP_MS = 2000;
export const LOCKED_RETRY_MAX_MS = 10_000;
/** How long one request waits in total for a busy NovelAI account before the lock counts as a failed attempt. */
export const LOCKED_WAIT_BUDGET_MS = 120_000;
/** Longest the queue waits for a NovelAI request we stopped waiting for. */
export const ABANDONED_REQUEST_HOLD_MS = 60_000;
/** AM `kmt` 138113: each NovelAI attempt times out after 120 s (retryable). */
export const NOVELAI_REQUEST_TIMEOUT_MS = 120_000;
/** 1x1 grey PNG stored for every image while `runtime.devPromptOnly` is on. */
const PROMPT_ONLY_PLACEHOLDER = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mN4+P//fwAJeAPm7ip/RgAAAABJRU5ErkJggg==";

/** Per-attempt timeout: ComfyUI from the settings, NovelAI 120 s, other providers none (0). */
export function imageRequestTimeoutMs(provider: string, config: InlayConfig): number {
  if (provider === "comfy-ui") return clampInt(config.runtime.comfyuiCompletionTimeoutMs, 1000, 3600000, 600000);
  return provider === "novelai" ? NOVELAI_REQUEST_TIMEOUT_MS : 0;
}
/** AM `skip_cfg_above_sigma` for 4.5 models with the quality toggle (jut @108897). */
export const NOVELAI_SKIP_CFG_ABOVE_SIGMA = 59.04722600415217;

/** Canonical NovelAI sampler ids the host provider accepts. */
export const NOVELAI_SAMPLER_IDS: readonly string[] = Object.freeze(["k_euler_ancestral", "k_euler", "k_dpmpp_2m", "k_dpmpp_2m_sde", "k_dpmpp_2s_ancestral", "k_dpmpp_sde", "ddim_v3"]);

/** Reads a sampler value that may be a plain string or a structured object (host profiles are not consistent). */
export function samplerCandidateFrom(value: unknown): string | undefined {
  if (typeof value === "string") return value.trim() || undefined;
  const record = asRecord(value);
  for (const key of ["id", "value", "sampler", "sampler_name", "name", "slug"]) {
    const found = record[key];
    if (typeof found === "string" && found.trim()) return found.trim();
  }
  return undefined;
}

/** Map sampler spellings (ComfyUI names, labels) onto NovelAI ids; undefined when unknown. */
export function normalizeNovelAiSampler(candidate: unknown): string | undefined {
  const raw = samplerCandidateFrom(candidate);
  if (!raw) return undefined;
  const clean = raw.trim().toLowerCase();
  if (clean === "euler") return "k_euler";
  if (clean === "euler_ancestral" || clean === "euler a" || clean === "euler_a" || clean === "euler ancestral") return "k_euler_ancestral";
  if (clean === "dpmpp_2m" || clean === "dpm_2m" || clean === "dpm++ 2m") return "k_dpmpp_2m";
  if (clean === "dpmpp_2m_sde" || clean === "dpm_2m_sde" || clean === "dpm++ 2m sde") return "k_dpmpp_2m_sde";
  if (clean === "dpmpp_2s_ancestral" || clean === "dpm_2s_ancestral" || clean === "dpm++ 2s ancestral") return "k_dpmpp_2s_ancestral";
  if (clean === "dpmpp_sde" || clean === "dpm++ sde") return "k_dpmpp_sde";
  if (clean === "ddim" || clean === "ddim_v3") return "ddim_v3";
  if (NOVELAI_SAMPLER_IDS.includes(clean)) return clean;
  if (clean.startsWith("k_")) return clean;
  return undefined;
}

/** Random uint32 (AM `c2`). */
export function randomSeed(): number {
  const buf = new Uint32Array(1);
  globalThis.crypto.getRandomValues(buf);
  return buf[0]!;
}

/** AM `Ii`: digits only, 0..4294967295; anything else -> null (= random). */
export function parseSeed(value: unknown): number | null {
  const s = typeof value === "number" ? (Number.isSafeInteger(value) ? String(value) : "") : str(value);
  if (!/^\d+$/.test(s)) return null;
  const n = Number(s);
  return Number.isSafeInteger(n) && n >= 0 && n <= 4294967295 ? n : null;
}

/* ------------------------------------------------------------------------------------------------
 * ComfyUI workflow mapping (host connection metadata)
 * ---------------------------------------------------------------------------------------------- */

export interface ComfyMapping { nodeId: string; fieldName: string; mappedAs: string }
export interface ComfyWorkflowConfig { workflow_json?: Record<string, unknown>; workflow_api_json?: Record<string, unknown>; field_mappings?: ComfyMapping[] }

/** The selected (or active) saved workflow of a ComfyUI connection. */
export function readComfyConfig(metadata: unknown, workflowId?: unknown): ComfyWorkflowConfig | null {
  const record = asRecord(metadata);
  const library = asArray<{ id?: unknown; config?: unknown }>(record.comfyui_workflows);
  const selected = str(workflowId) || str(record.comfyui_active_workflow_id);
  const comfy = (selected ? library.find((entry) => str(entry?.id) === selected)?.config : undefined) ?? record.comfyui;
  const config = asRecord(comfy) as ComfyWorkflowConfig;
  const workflow = config.workflow_api_json || config.workflow_json;
  if (!workflow || typeof workflow !== "object" || !Array.isArray(config.field_mappings)) return null;
  return config;
}

/** Id of a saved workflow of the connection that maps `init_image` (a reference-image workflow), if any. */
export function comfyReferenceWorkflowId(metadata: unknown): string {
  const library = asArray<{ id?: unknown; config?: unknown }>(asRecord(metadata).comfyui_workflows);
  for (const entry of library) {
    const id = str(entry?.id);
    if (id && readComfyConfig(metadata, id)?.field_mappings?.some((m) => m.mappedAs === "init_image")) return id;
  }
  return "";
}

/** The laptop's ComfyUI is off or not started (Tailscale answers 502, or the connection is refused / times out). */
export function isComfyUnreachable(error: unknown): boolean {
  const text = error instanceof Error ? `${error.message} ${String((error as { cause?: unknown }).cause ?? "")}` : String(error);
  return /\b50[234]\b|bad gateway|ECONNREFUSED|ECONNRESET|ETIMEDOUT|EHOSTUNREACH|fetch failed|unable to connect|connection ?refused|failed to fetch|socket|timed out/iu.test(text);
}

/** Most character references sent as one side-by-side sheet to a ComfyUI IP-Adapter workflow. */
export const COMFY_MAX_CAST_REFERENCES = 3;

/**
 * The saved workflow that takes `count` references as base64 (custom mappings on `base64_data`, stitched side by side
 * into one IP-Adapter sheet), and its slots in order; null when the connection has none for that count.
 */
export function comfyCastWorkflow(metadata: unknown, count: number): { id: string; slots: string[] } | null {
  const library = asArray<{ id?: unknown }>(asRecord(metadata).comfyui_workflows);
  for (const entry of library) {
    const id = str(entry?.id);
    const slots = (readComfyConfig(metadata, id)?.field_mappings ?? [])
      .filter((m) => m.mappedAs === "custom" && (m as { fieldName?: string }).fieldName === "base64_data")
      .map((m) => `${(m as { nodeId?: string }).nodeId}:base64_data`)
      .sort((x, y) => Number.parseInt(x, 10) - Number.parseInt(y, 10));
    if (id && slots.length === count) return { id, slots };
  }
  return null;
}

export function comfyWorkflowMaps(metadata: unknown, workflowId: unknown, field: string): boolean {
  return readComfyConfig(metadata, workflowId)?.field_mappings?.some((m) => m.mappedAs === field) === true;
}

/** Only a dedicated, mapped input opts in. Never repurpose init_image or a similarly named prompt field. */
export function sceneLayoutKey(workflow: ComfyWorkflowConfig | null) {
  const graph = workflow?.workflow_api_json ?? workflow?.workflow_json;
  const matches = workflow?.field_mappings?.filter(m => m?.mappedAs === "custom" && m.fieldName === LAYOUT_FIELD
    && asRecord(graph?.[m.nodeId]).class_type === LAYOUT_NODE
    && typeof asRecord(asRecord(graph?.[m.nodeId]).inputs)[LAYOUT_FIELD] === "string");
  return matches?.length === 1 ? matches[0]!.nodeId + ":" + LAYOUT_FIELD : undefined;
}

export function savedWorkflows(metadata: Record<string, unknown>): ImageConnectionSummary["workflows"] {
  const activeId = str(metadata.comfyui_active_workflow_id);
  return asArray(metadata.comfyui_workflows).flatMap(raw => {
    const entry = asRecord(raw);
    const id = str(entry.id);
    if (!id) return [];
    const workflow = readComfyConfig({ comfyui: entry.config });
    return workflow ? [{ id, name: str(entry.name) || id, active: id === activeId, sceneLayout: !!sceneLayoutKey(workflow) }] : [];
  });
}

/* ------------------------------------------------------------------------------------------------
 * Parameter building (pure, exported for tests)
 * ---------------------------------------------------------------------------------------------- */

function clampInt(value: unknown, min: number, max: number, fallback: number): number {
  const n = Number(value);
  return Number.isFinite(n) ? Math.min(max, Math.max(min, Math.round(n))) : fallback;
}
function clampNum(value: unknown, min: number, max: number, fallback: number): number {
  const n = Number(value);
  return Number.isFinite(n) ? Math.min(max, Math.max(min, n)) : fallback;
}

function deepMerge(target: unknown, source: unknown): unknown {
  if (source === undefined) return target;
  if (source === null || typeof source !== "object" || Array.isArray(source)) return source;
  if (!target || typeof target !== "object" || Array.isArray(target)) return source;
  const out: Record<string, unknown> = { ...(target as Record<string, unknown>) };
  for (const [key, value] of Object.entries(source as Record<string, unknown>)) {
    if (key === "__proto__" || key === "constructor" || key === "prototype") continue;
    out[key] = deepMerge(out[key], value);
  }
  return out;
}

function parseOverride(value: unknown): Record<string, unknown> {
  if (value && typeof value === "object" && !Array.isArray(value)) return value as Record<string, unknown>;
  if (typeof value !== "string" || !value.trim()) return {};
  try {
    return asRecord(JSON.parse(value));
  } catch {
    return {};
  }
}

export interface BuiltImageRequest {
  sceneLayout?: SceneLayout;
  /** Scene text when the workflow already supplies the same style prefix. */
  scenePrompt?: string;
  parameters: Record<string, unknown>;
  /** ComfyUI: parameters to retry with, without the reference, if the reference workflow fails. */
  fallbackParameters?: Record<string, unknown>;
  seed: number | null;
  width: number;
  height: number;
  notes: string[];
  /** Model to send instead of the target model (NovelAI V5 Medium). */
  model?: string;
  /** NovelAI: the sampling actually used (AM 0.9.90 `finalizedPrompt.sampling`). */
  sampling?: NovelAISampling;
}

/** AM 0.9.90 Medium request: 14 steps, Euler Ancestral (`Imt` N 153476-153497). */
export const NOVELAI_MEDIUM_STEPS = 14;
export const NOVELAI_MEDIUM_SAMPLER = "k_euler_ancestral";

/** NovelAI request parameters for the host provider (+ rawRequestOverride). */
export function buildNovelAIParameters(
  request: ImageGenerateRequest,
  config: InlayConfig,
  target: Pick<ResolvedImageTarget, "model" | "isNovelAIV5">,
  connectionDefaults: Record<string, unknown> = {},
  seedSource: () => number = randomSeed,
): BuiltImageRequest {
  const nai = config.novelai;
  const o = request.novelai ?? {};
  const notes: string[] = [];
  // AM jut: clamp(round(width), 64, 2048).
  const width = clampInt(request.width, 64, 2048, 832);
  const height = clampInt(request.height, 64, 2048, 1216);
  const seed = parseSeed(request.seed) ?? seedSource();
  const effort = normalizeNovelAIEffort(o.effort ?? nai.effort);
  // AM 0.9.90 `TC$990`: Medium only on V5 Full; steps 14 wins over the global and artist steps, the artist scale stays.
  const medium = isNovelAIMedium({ naiModel: target.model, effort });
  const steps = medium ? NOVELAI_MEDIUM_STEPS : clampInt(o.steps ?? nai.steps, 1, 50, 28);
  const scale = Number.isFinite(Number(o.scale ?? nai.scale)) ? Number(o.scale ?? nai.scale) || 6 : 6;
  const cfgRescale = clampNum(o.cfgRescale ?? nai.cfgRescale, 0, 1, 0.5);
  const samplingOptions = novelAISamplingOptions(target.model);
  const sampler = medium
    ? NOVELAI_MEDIUM_SAMPLER
    : [o.sampler, nai.sampler].map(normalizeNovelAiSampler).find((value) => samplingOptions.samplers.some((s) => s.value === value)) ?? "k_euler_ancestral";
  const noiseSchedule = [o.noiseSchedule, nai.noiseSchedule]
    .find((value) => samplingOptions.noiseSchedules.some((s) => s === value)) ?? "karras";
  const qualityToggle = (o.qualityToggle ?? nai.qualityToggle) !== false;
  const useOrder = (o.useOrder ?? nai.useOrder) !== false;
  const useCoords = o.useCoords === true;
  // Medium applies no global, artist or character negatives (AM `xmt` blanks them, `Imt` sends "").
  const negative = medium ? "" : String(request.negativePrompt ?? "").trim();
  const prompt = String(request.prompt ?? "").trim();
  const structured = /^nai-diffusion-(?:4|5)(?:-|$)/.test(target.model);
  const is45 = /^nai-diffusion-4-5/.test(target.model);
  const characters = (o.characters ?? [])
    .map((c) => ({ prompt: String(c.prompt ?? "").trim(), uc: medium ? "" : String(c.negativePrompt ?? "").trim(), center: c.center && Number.isFinite(c.center.x) && Number.isFinite(c.center.y) ? { x: c.center.x, y: c.center.y } : { x: 0, y: 0 } }))
    .filter((c) => c.prompt || c.uc);

  const parameters: Record<string, unknown> = {
    ...config.image.parameters,
    resolution: `${width}x${height}`,
    sampler,
    steps,
    guidance: scale,
    seed,
    negativePrompt: negative,
  };
  for (const key of ["workflow", "workflowFormat", "preserveImportedWorkflow", "workflow_id", "resolvedSourceImages", "denoise", "comfyui_field_values"]) delete parameters[key];
  if (characters.length) parameters.characterTags = characters.map((c) => ({ tags: c.prompt }));

  // The host reference builder targets V4.5. V5 uses the 0.9.93.2 Gft wire format.
  const refs = o.characterReferences ?? [];
  let directorRefs = false;
  const v5Refs = target.isNovelAIV5 && supportsV5References(target.model) && nai.v5ReferenceEnabled === true;
  if (refs.length && !v5Refs) {
    if (!is45 || target.isNovelAIV5) notes.push(`Character reference skipped: disabled or unavailable for ${target.model}.`);
    else {
      parameters.resolvedReferenceImages = refs.map((r) => ({ data: r.data.replace(/^data:[^;,]+;base64,/, ""), strength: clampNum(r.strength, 0, 1, 0.6), infoExtracted: 1, refType: r.type || "character" }));
      // Host: referenceFidelity is global; secondary strength = 1 - fidelity.
      parameters.referenceFidelity = clampNum(refs[0]!.fidelity, 0, 1, 1);
      directorRefs = true;
    }
  }

  const inner: Record<string, unknown> = {
    // The host replaces an empty `negativePrompt` with its own default UC; AM sends the user's negative as is (138055).
    negative_prompt: negative,
    params_version: target.isNovelAIV5 ? 4 : 3,
    qualityToggle,
    noise_schedule: noiseSchedule,
    cfg_rescale: cfgRescale,
    add_original_image: false,
    extra_noise_seed: seedSource(),
    use_coords: false,
  };
  if (v5Refs && refs.length) {
    applyNovelAIDirectorReferences(inner, refs.map(({ data, type, strength, preferSameOutfit }) => ({
      image: data.replace(/^data:[^;,]+;base64,/, ""), type, strength, preferSameOutfit,
    })), true);
  }
  if (structured) {
    const charCaptions = characters.map((c) => ({ char_caption: c.prompt, centers: [c.center] }));
    inner.characterPrompts = characters.map((c) => ({ prompt: c.prompt, uc: c.uc, center: c.center, enabled: true }));
    inner.v4_prompt = { caption: { base_caption: prompt, char_captions: charCaptions }, use_coords: useCoords && characters.length > 0, use_order: useOrder };
    inner.v4_negative_prompt = { caption: { base_caption: negative, char_captions: characters.map((c) => ({ char_caption: c.uc, centers: [c.center] })) }, legacy_uc: false };
  }
  inner.skip_cfg_above_sigma = is45 && qualityToggle && !directorRefs ? NOVELAI_SKIP_CFG_ABOVE_SIGMA : null;
  if (medium) {
    // AM `Imt` deletes cfg_rescale, qualityToggle and skip_cfg_above_sigma. The override is deep-merged into the host body,
    // which cannot delete keys, and a JSON null would be sent as null; so they are left out of `inner` and the host's own
    // defaults stay (LV providers/novelai.ts: cfg_rescale 0 = no CFG rescale, qualityToggle true, skip_cfg_above_sigma null).
    delete inner.cfg_rescale;
    delete inner.qualityToggle;
    delete inner.skip_cfg_above_sigma;
    Object.assign(inner, {
      params_version: 4,
      negative_prompt: "",
      ucPresetId: "heavy",
      qualityPresetId: "standard",
      tag_hint_qt: 1,
      tag_hint_uc_preset: 2,
      normalize_reference_strength_multiple: true,
      straight_alpha: true,
      image_format: "png",
      inpaintImg2ImgStrength: 1,
    });
  }

  let override: Record<string, unknown> = { parameters: inner };
  if (o.imageToImage) {
    override.action = "img2img";
    inner.image = o.imageToImage.data.replace(/^data:[^;,]+;base64,/, "");
    // AM aC/iC @108807: strength 0.4..1 (default 0.4), noise 0..1 (default 0).
    inner.strength = clampNum(o.imageToImage.strength, 0.4, 1, 0.4);
    inner.noise = clampNum(o.imageToImage.noise, 0, 1, 0);
  }
  if (o.rawOverride) override = deepMerge(override, o.rawOverride) as Record<string, unknown>;
  const base = deepMerge(parseOverride(connectionDefaults.rawRequestOverride), parseOverride(config.image.parameters.rawRequestOverride));
  parameters.rawRequestOverride = JSON.stringify(deepMerge(base, override));
  const sampling: NovelAISampling = { model: medium ? NOVELAI_V5_MEDIUM_MODEL : target.model, effort: medium ? "medium" : "high", steps, sampler, scale, cfgRescale, noiseSchedule };
  return { parameters, seed, width, height, notes, sampling, ...(medium ? { model: NOVELAI_V5_MEDIUM_MODEL } : {}) };
}

// Resolve the same overrides before planning placeholders and before submission.
function snapProfileSize(workflow: ReturnType<typeof readComfyConfig>, profile: Record<string, unknown>) {
  const graph = workflow?.workflow_api_json ?? workflow?.workflow_json;
  const snap = workflow?.field_mappings?.some(m => m.mappedAs === "init_image"
    && asRecord(graph?.[m.nodeId]).class_type === "InlayMix3");
  if (!snap) return undefined;
  const width = clampInt(profile.width, 64, 4096, 0);
  const height = clampInt(profile.height, 64, 4096, 0);
  return { ...(width ? { width } : {}), ...(height ? { height } : {}) };
}

/** ComfyUI parameters (host workflow mapping). Throws `unsupported` when img2img needs an unmapped `init_image`. */
export function buildComfyParameters(
  request: ImageGenerateRequest,
  config: InlayConfig,
  target: Pick<ResolvedImageTarget, "comfyuiWorkflowId">,
  connectionMetadata: Record<string, unknown>,
  seedSource: () => number = randomSeed,
  profile: Record<string, unknown> = {},
): BuiltImageRequest {
  let width = clampInt(request.width, 64, 4096, 832);
  let height = clampInt(request.height, 64, 4096, 1216);
  const seed = parseSeed(request.seed) ?? seedSource();
  const workflowId = str(request.comfy?.workflowId) || target.comfyuiWorkflowId;
  const parameters: Record<string, unknown> = { ...config.image.parameters, width, height, seed, negativePrompt: String(request.negativePrompt ?? "") };
  delete parameters.rawRequestOverride;
  if (workflowId) parameters.workflow_id = workflowId;
  // Before the scene layout is mapped: a switch to one of our reference workflows starts from these (other nodes there).
  const plainParameters = { ...parameters };
  const workflow = readComfyConfig(connectionMetadata, workflowId);
  const snap = snapProfileSize(workflow, profile);
  const scene: { scenePrompt?: string; sceneLayout?: SceneLayout } = {};
  const key = sceneLayoutKey(workflow);
  if (key) {
    const fields = asRecord(deepMerge({ ...asRecord(profile.comfyui_field_values) }, parameters.comfyui_field_values));
    const layout = readLayout(request.comfy?.sceneLayout);
    const ratio = (snap?.width ?? width) / (snap?.height ?? height);
    if (layout && Math.abs((layout.width / layout.height) / ratio - 1) < 0.02) scene.sceneLayout = layout;
    // The host gives per-node controls precedence. Clear stale overrides on EVERY pass, including plain rerolls.
    const value = scene.sceneLayout ? layoutPayload(scene.sceneLayout) : "";
    fields.custom = { ...asRecord(fields.custom), [key]: value };
    if (fields.node_fields) fields.node_fields = { ...asRecord(fields.node_fields), [key]: value };
    parameters.comfyui_field_values = fields;
  }
  if (snap) {
    // Reference conditioning must never seed the latent or reuse a previous upload.
    delete parameters.resolvedSourceImages;
    delete parameters.denoise;
    // Honor saved dimensions and custom controls when the host merges the profile into the request.
    width = snap.width ?? width;
    height = snap.height ?? height;
    Object.assign(parameters, { width, height });
    const fields = asRecord(deepMerge({ ...asRecord(profile.comfyui_field_values) }, parameters.comfyui_field_values));
    delete fields.init_image;
    delete fields.denoise;
    parameters.comfyui_field_values = fields;
    // The Anima formatter escapes weighting parentheses. Keep only the workflow's
    // weighted copy when the saved preset and its prefix match exactly.
    const graph = workflow?.workflow_api_json ?? workflow?.workflow_json;
    for (const mapping of workflow?.field_mappings ?? []) {
      if (mapping.mappedAs !== "custom" || mapping.fieldName !== "prefix") continue;
      const node = asRecord(graph?.[mapping.nodeId]);
      if (node.class_type !== "InlayMix3") continue;
      const key = mapping.nodeId + ":prefix";
      const custom = asRecord(fields.custom);
      const style = str(custom[key] ?? asRecord(node.inputs).prefix);
      if (!style) continue;
      const full = request.prompt.trim();
      // A forced chat rating precedes the escaped style. Keep the rating but peel
      // the matching style so its escaped eye emphasis cannot leak into the shot.
      const rating = full.match(/^(?:nsfw|sfw), /i)?.[0] ?? "";
      const body = full.slice(rating.length);
      for (const prefix of [style, style.replace(/(?<!\\)([()])/g, "\\$1")]) {
        const rated = scene.sceneLayout && rating && body.startsWith(prefix + ", ");
        const subject = rated ? body : full;
        if (!subject.startsWith(prefix + ", ")) continue;
        const moment = subject.slice(prefix.length + 2).trim();
        if (moment) scene.scenePrompt = (rated ? rating : "") + moment;
        break;
      }
      // Restore exact LoRA filenames and weight syntax after Anima formatting.
      let replaced = false;
      for (const entry of config.animaArtists.entries) {
        if (!entry.title?.startsWith("[Full] ") || !entry.text.trim()) continue;
        const raw = entry.text.trim();
        // Format the whole prefix together so shared tags are deduplicated the same way.
        const format = (positivePrefix: string) => formatAnimaFlatPrompt({
          positivePrefix, positivePrompt: "", negativePrompt: "", negativePrefix: "",
        }).positivePrompt;
        const formatted = format(raw);
        const both = style + ", " + raw;
        const match = [both, format(both), style + ", " + formatted, raw, formatted]
          .find(v => v && (body === v || body.startsWith(v + ", ")));
        if (!match) continue;
        fields.custom = { ...custom, [key]: raw };
        scene.scenePrompt = rating + body.slice(match.length).replace(/^,\s*/, "");
        replaced = true;
        break;
      }
      if (replaced) break;
      // The bundled portrait emphasis can turn the empty part of an SVG layout into an
      // inset face. Respect explicit custom overrides and complete [Full] artist profiles.
      if ((scene.sceneLayout || /\bno humans\b/i.test(scene.scenePrompt ?? full)) && !Object.hasOwn(custom, key)) {
        const background = style.replace("(precise eyes, defined pupils, crisp upper lashes, tiny catchlights:1.15), ", "");
        if (background !== style) fields.custom = { ...custom, [key]: background };
      }
      break;
    }
    if (scene.sceneLayout) {
      for (const m of workflow?.field_mappings ?? []) {
        if (m.mappedAs !== "custom" || m.fieldName !== "avoid") continue;
        const node = asRecord(graph?.[m.nodeId]);
        if (node.class_type !== "InlayMix3") continue;
        const key = m.nodeId + ":avoid";
        const custom = asRecord(fields.custom);
        if (Object.hasOwn(custom, key)) continue;
        const avoid = str(asRecord(node.inputs).avoid);
        const singleView = "split screen, multiple views, collage, comic panels, inset, floating face, extra eyes, double exposure, border";
        fields.custom = { ...custom, [key]: [avoid, singleView].filter(Boolean).join(", ") };
      }
    }
    if (request.comfy?.sourceImage || !config.runtime.comfyuiCharacterReferenceEnabled) {
      const custom = { ...asRecord(fields.custom) };
      for (const m of workflow?.field_mappings ?? []) {
        if (m.mappedAs === "custom" && m.fieldName === "named_refs") custom[m.nodeId + ":named_refs"] = false;
      }
      if (Object.keys(custom).length) fields.custom = custom;
    }
    if (!config.runtime.comfyuiCharacterReferenceEnabled)
      return { ...scene, parameters, seed, width, height, notes: [] };
  }
  // Several characters with references (Lunch, 2026-12-15): one side-by-side sheet to the IP-Adapter, as in the test
  // that kept Davey and Laiyah apart. The plain workflow stays the fallback.
  const seenCast = new Set<string>();
  const cast = (request.comfy?.castImages ?? [])
    .map((c) => c.data.replace(/^data:[^;,]+;base64,/, ""))
    .filter((d) => d && !seenCast.has(d) && (seenCast.add(d), true))
    .slice(0, COMFY_MAX_CAST_REFERENCES);
  const castWorkflow = !snap && cast.length >= 2 ? comfyCastWorkflow(connectionMetadata, cast.length) : null;
  if (castWorkflow) {
    const fallbackParameters = { ...parameters };
    const custom = { ...asRecord(plainParameters.comfyui_custom_fields) };
    castWorkflow.slots.forEach((slot, i) => (custom[slot] = cast[i]));
    return {
      parameters: { ...plainParameters, workflow_id: castWorkflow.id, comfyui_custom_fields: custom },
      fallbackParameters,
      seed, width, height,
      notes: [`ComfyUI: ${cast.length} character references sent as one sheet through workflow ${castWorkflow.id}.`],
    };
  }
  const source = request.comfy?.sourceImage;
  if (source) {
    if (!comfyWorkflowMaps(connectionMetadata, workflowId, "init_image")) {
      // A saved reference workflow (IP-Adapter) takes the image; the plain workflow stays the fallback.
      const referenceWorkflowId = comfyReferenceWorkflowId(connectionMetadata);
      if (referenceWorkflowId) {
        const fallbackParameters = { ...parameters };
        return {
          parameters: { ...plainParameters, workflow_id: referenceWorkflowId, resolvedSourceImages: [{ data: source.data.replace(/^data:[^;,]+;base64,/, ""), mimeType: source.mimeType }], resolvedReferenceImages: [] },
          fallbackParameters,
          seed, width, height,
          notes: [`ComfyUI: reference image sent through workflow ${referenceWorkflowId}.`],
        };
      }
      // No init_image node: generate from the prompt alone instead of failing (text-to-image workflows).
      return { ...scene, parameters, seed, width, height, notes: ["ComfyUI workflow has no init_image mapping; reference image skipped."] };
    }
    const denoise = clampNum(request.comfy?.denoise, 0, 1, 0.6);
    parameters.resolvedSourceImages = [{ data: source.data.replace(/^data:[^;,]+;base64,/, ""), mimeType: source.mimeType }];
    parameters.resolvedReferenceImages = [];
    if (snap) return { ...scene, parameters, seed, width, height, notes: [] };
    parameters.denoise = denoise;
    parameters.comfyui_field_values = { ...asRecord(parameters.comfyui_field_values), denoise };
  }
  return { ...scene, parameters, seed, width, height, notes: [] };
}

/** Gemini aspect ratios accepted by Lumiverse's google_gemini provider. */
export const GEMINI_ASPECT_RATIOS: readonly string[] = Object.freeze(["1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9"]);

/** The Gemini aspect ratio closest to width:height. */
export function nearestGeminiAspectRatio(width: number, height: number): string {
  const target = Math.log(width / height);
  let best = "1:1";
  let bestDiff = Infinity;
  for (const id of GEMINI_ASPECT_RATIOS) {
    const [w, h] = id.split(":").map(Number);
    const diff = Math.abs(Math.log(w / h) - target);
    if (diff < bestDiff) { best = id; bestDiff = diff; }
  }
  return best;
}

/** Gemini parameters (Lumiverse google_gemini provider): aspect ratio from the size, the reference image as an image input. */
export function buildGeminiParameters(request: ImageGenerateRequest, seedSource: () => number = randomSeed): BuiltImageRequest {
  const width = clampInt(request.width, 64, 4096, 832);
  const height = clampInt(request.height, 64, 4096, 1216);
  const seed = parseSeed(request.seed) ?? seedSource();
  const parameters: Record<string, unknown> = { aspectRatio: nearestGeminiAspectRatio(width, height) };
  const given = request.comfy?.sourceImages?.length ? request.comfy.sourceImages : request.comfy?.sourceImage ? [request.comfy.sourceImage] : [];
  const seen = new Set<string>();
  const sources = given
    .map((s) => ({ data: s.data.replace(/^data:[^;,]+;base64,/, ""), mimeType: s.mimeType }))
    .filter((s) => s.data && !seen.has(s.data) && (seen.add(s.data), true))
    .slice(0, GEMINI_MAX_REFERENCES);
  if (sources.length) parameters.resolvedSourceImages = sources;
  return { parameters, seed, width, height, notes: [] };
}

/** Aspect ratios NanoGPT's Anima models accept. */
export const NANOGPT_ASPECT_RATIOS: readonly string[] = Object.freeze(["1:1", "1:2", "2:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "9:21", "21:9"]);

function nearestRatio(width: number, height: number, ratios: readonly string[]): string {
  const target = Math.log(width / height);
  let best = "1:1";
  let bestDiff = Infinity;
  for (const id of ratios) {
    const [w, h] = id.split(":").map(Number);
    const diff = Math.abs(Math.log(w / h) - target);
    if (diff < bestDiff) { best = id; bestDiff = diff; }
  }
  return best;
}

/** True for NanoGPT's Anima models: image input there is img2img (it copies the picture), so references are not sent. */
export function isNanoGPTAnimaModel(model: unknown): boolean {
  return str(model).toLowerCase().startsWith("anima/");
}

function built0Model(request: ImageGenerateRequest, target: { model?: unknown }): string {
  return str(request.model) || str(target.model);
}

/**
 * NanoGPT parameters (Lumiverse nanogpt provider). That provider only sends prompt/size, so resolution, aspect ratio,
 * negative prompt and seed go through its raw request override. References go only to non-Anima (edit) models.
 */
/** NanoGPT options, read from the Lumiverse connection's default parameters (`inlay*` keys; the provider ignores them). */
export interface NanoGPTOptions {
  /** Model used when the scene has no character reference (or the connection model takes none). */
  noReferenceModel: string;
  /** Redraw the reference model's picture with Anima image-to-image (Anima look, identity from the first pass). */
  restyle: boolean;
  restyleStrength: number;
  /** Repass strength for scenes with two or more characters (connection key `inlayRestyleSceneStrength`). */
  restyleSceneStrength: number;
}
export const DEFAULT_NANOGPT_OPTIONS: NanoGPTOptions = Object.freeze({ noReferenceModel: "anima/text-to-image", restyle: true, restyleStrength: 0.7, restyleSceneStrength: 0.7 });

/** Added to the negative prompt NanoGPT's Anima gets. */
export const NANOGPT_ANIMA_EXTRA_NEGATIVE = "weibo username, signature, logo, watermark, text";

export function nanoGPTOptions(defaults: unknown): NanoGPTOptions {
  const d = asRecord(defaults);
  const strength = Number(d.inlayRestyleStrength);
  const scene = Number(d.inlayRestyleSceneStrength);
  return {
    noReferenceModel: str(d.inlayNoReferenceModel) || DEFAULT_NANOGPT_OPTIONS.noReferenceModel,
    // On by default (Lunch chose Seedream then Anima); `inlayAnimaRestyle: false` on the connection turns it off.
    restyle: d.inlayAnimaRestyle === undefined || d.inlayAnimaRestyle === null || d.inlayAnimaRestyle === "" ? DEFAULT_NANOGPT_OPTIONS.restyle : d.inlayAnimaRestyle === true || d.inlayAnimaRestyle === "true",
    restyleStrength: Number.isFinite(strength) && strength > 0 && strength <= 1 ? strength : DEFAULT_NANOGPT_OPTIONS.restyleStrength,
    restyleSceneStrength: Number.isFinite(scene) && scene > 0 && scene <= 1 ? scene : DEFAULT_NANOGPT_OPTIONS.restyleSceneStrength,
  };
}

/**
 * Prompt for a NanoGPT reference (edit) model such as Seedream: plain-language instructions to keep the character of the
 * reference and draw it in a clean anime style, then the scene tags without Anima's quality/score/artist tags.
 */
export function nanoGPTReferencePrompt(prompt: string, labels: readonly string[] = [], identityOnly: readonly boolean[] = []): string {
  const scene = stripRealismWording(geminiPrompt(animaCharacterSentences(prompt)) || prompt);
  return "Japanese anime illustration: soft cel shading, thin clean lineart, bright watercolor colors, large expressive anime eyes, simple anime faces. "
    + "Not manhwa, not webtoon, not semi-realistic, not realistic. "
    + "Take only the identity from the reference images (face, hair color, hairstyle, eye color, tattoos, outfit and accessories), not their rendering style. "
    + nanoGPTImageLabels(labels, identityOnly)
    + `Scene: ${scene}`;
}

/** "Image 1 is the man, image 2 is the woman." so an edit model keeps each identity on the right person. */
export function nanoGPTImageLabels(labels: readonly string[], identityOnly: readonly boolean[] = []): string {
  const seen: Record<string, number> = {};
  const ordinal = ["", "second ", "third ", "fourth "];
  const names = labels.map((label) => {
    const n = (seen[label] = (seen[label] ?? 0) + 1);
    return `the ${ordinal[n - 1] ?? ""}${label}`;
  });
  const parts = names.map((name, i) => `image ${i + 1} is ${name}`);
  const own = labels.length >= 2 ? `Reference ${parts.join(", ")}; each person takes their identity only from their own image, never from another's. ` : "";
  const loose = names.filter((_, i) => identityOnly[i]).map((name) => {
    const i = names.indexOf(name);
    return `For ${name} (image ${i + 1}) use the image for face, hair and identity only; ignore the clothes in it, ${name}'s outfit is the one described in the text. `;
  });
  return own + loose.join("");
}

/** Reference images Seedream (NanoGPT edit) accepts in one request. */
export const NANOGPT_MAX_REFERENCES = 10;

/** Gender of each character block of Inlay's flat prompt (blocks after the scene header, separated by blank lines). */
export function animaCharacterGenders(prompt: string): Array<"man" | "woman" | "person"> {
  return prompt.split(/\n\s*\n/u).slice(1).map((block) => {
    const first = block.trim().split(/[,\n]/u)[0]!.trim().toLowerCase();
    return /^(?:male|1boy|boy|man)$/u.test(first) ? "man" : /^(?:female|1girl|girl|woman)$/u.test(first) ? "woman" : "person";
  });
}

/**
 * Anima mixes the traits of a flat multi-character tag list (Davey's tattoos and tartan trousers ended up on Laiyah,
 * 2026-12-15). Each character block becomes one labelled sentence ("The man: ...") and a closing line fixes the head count.
 */
export function animaCharacterSentences(prompt: string): string {
  const blocks = prompt.split(/\n\s*\n/u);
  if (blocks.length < 3) return prompt; // a single character: nothing to keep apart
  const genders = animaCharacterGenders(prompt);
  const seen: Record<string, number> = {};
  const ordinal = ["", "second ", "third ", "fourth "];
  const people = blocks.slice(1).map((block, i) => {
    const g = genders[i]!;
    const n = (seen[g] = (seen[g] ?? 0) + 1);
    const label = `The ${ordinal[n - 1] ?? ""}${g}`;
    const [tagLine = "", ...rest] = block.trim().split("\n");
    const tags = tagLine.split(",").map((t) => t.trim()).filter(Boolean);
    if (tags.length && /^(?:male|female|other)$/iu.test(tags[0]!)) tags.shift();
    const action = rest.join(" ").trim();
    return `${label}: ${tags.join(", ")}.${action ? ` ${action}` : ""}`;
  });
  const men = genders.filter((g) => g === "man").length;
  const women = genders.filter((g) => g === "woman").length;
  const count = [men ? `${men} ${men > 1 ? "men" : "man"}` : "", women ? `${women} ${women > 1 ? "women" : "woman"}` : ""].filter(Boolean).join(" and ");
  return `${blocks[0]!.trim()}\n\n${people.join("\n\n")}\n\nOnly ${count || `${people.length} people`} in the picture, nobody else; each keeps only their own hair, clothes, tattoos and accessories.`;
}

/** Negative tags that keep extra people out of a scene with a known cast. */
export function animaCastNegative(prompt: string): string {
  const genders = animaCharacterGenders(prompt);
  if (!genders.length) return "";
  const men = genders.filter((g) => g === "man").length;
  const women = genders.filter((g) => g === "woman").length;
  return [men <= 1 ? "multiple boys" : "", women <= 1 ? "multiple girls" : "", "extra person", "crowd"].filter(Boolean).join(", ");
}

/**
 * Lunch's chosen look (comfy_9_wai_laiyah_soft, 2026-12-15): "soft lighting, light particles, thin lineart, soft shading,
 * muted colors, painterly". The bright/watercolor tags of the scene header are swapped for "muted colors" on Anima.
 */
export function animaSoftStyle(prompt: string): string {
  const [header = "", ...rest] = prompt.split("\n");
  const drop = /^(?:bright colors|bright lighting|watercolor|vivid colors|high contrast)$/iu;
  const tags = header.split(",").map((t) => t.trim()).filter((t) => t && !drop.test(t));
  if (!tags.some((t) => /^muted colors?$/iu.test(t))) {
    const at = tags.findIndex((t) => /^soft shading$/iu.test(t));
    tags.splice(at >= 0 ? at + 1 : tags.length, 0, "muted colors");
  }
  return [tags.join(", "), ...rest].join("\n");
}

/** The prompt NanoGPT's Anima gets: soft style, soft background, one sentence per character, real artist weights. */
export function nanoGPTAnimaPrompt(rawPrompt: string): string {
  return animaWeightedArtists(animaCharacterSentences(animaSoftStyle(comfyPrompt(rawPrompt) || rawPrompt)));
}

/**
 * Warm palette for the laptop ComfyUI (waiANIMA), test 2026-12-15 (inlay_workflow_compare.jpg): "muted colors" plus dark scene
 * words (night, backstage, black curtain, black clothes) gave near-greyscale pictures. "muted colors" goes, soft warm light and
 * natural colors come in, and a dark scene gets a warm light source so it stays readable. No pastel wording (too pink); "warm skin tones, rich colors" tanned pale characters and went orange.
 */
const ANIMA_DARK_SCENE = /\b(?:night|evening|dark|dim|dimly lit|backstage|nightclub|bar|candlelight|moonlight|midnight)\b/iu;
const ANIMA_WARM_STYLE = ["soft warm lighting", "natural colors"];
export const ANIMA_COLOUR_NEGATIVE = "monochrome, greyscale, desaturated, washed out, muted colors, pastel colors, pink tint";
export function animaWarmColours(prompt: string): string {
  const [header = "", ...rest] = prompt.split("\n");
  const tags = header.split(",").map((t) => t.trim())
    .filter((t) => t && !/^(?:muted colou?rs?|pastel colou?rs?|monochrome|greyscale|grayscale)$/iu.test(t));
  const add = ANIMA_WARM_STYLE.filter((t) => !tags.includes(t));
  if (ANIMA_DARK_SCENE.test(prompt)) {
    add.push(/\b(?:backstage|stage|concert|venue)\b/iu.test(header) ? "warm stage lights"
      : /\b(?:outdoors|rooftop|street|city)\b/iu.test(header) ? "warm string lights" : "warm lamplight");
  }
  const at = tags.findIndex((t) => /^soft shading$/iu.test(t));
  tags.splice(at >= 0 ? at + 1 : tags.length, 0, ...add);
  const body = rest.join("\n").replace(/\b([Dd])imly lit\b/gu, (_, d: string) => (d === "D" ? "Warmly lit" : "warmly lit"))
    .replace(/\b([Dd])im\b/gu, (_, d: string) => (d === "D" ? "Warm-lit" : "warm-lit"));
  return [tags.join(", "), ...(rest.length ? [body] : [])].join("\n");
}

/**
 * Calm framing for waiANIMA (same test): dutch / tilted / floor-level low angles and "pivoting on one heel" gave twisted
 * bodies. Those camera tags go, the camera sentence becomes eye level, and a shot size is added when none is given.
 */
const ANIMA_ODD_ANGLE_TAG = /^(?:dutch angle|tilted frame|from below|worm's eye view|fisheye|extreme angle)$/iu;
const ANIMA_ODD_CAMERA = /low[- ]angle|tilted|dutch|near the floor|angled up|from below|worm/iu;
const ANIMA_SHOT = /upper body|cowboy shot|portrait|full body|close-up|wide shot/iu;
export const ANIMA_ANATOMY_NEGATIVE = "extra arms, extra legs, twisted torso, distorted perspective";
export function animaCalmFraming(prompt: string): string {
  const [header = "", ...rest] = prompt.split("\n");
  let tags = header.split(",").map((t) => t.trim()).filter(Boolean);
  const hadOdd = tags.some((t) => ANIMA_ODD_ANGLE_TAG.test(t));
  tags = tags.filter((t) => !ANIMA_ODD_ANGLE_TAG.test(t));
  if ((hadOdd || !tags.some((t) => new RegExp(`^(?:${ANIMA_SHOT.source})$`, "iu").test(t))) && !tags.includes("eye level")) tags.push("eye level");
  if (!ANIMA_SHOT.test(prompt)) tags.push("cowboy shot");
  if (rest[0]?.trim()) {
    const [first = "", ...more] = rest[0].split(". ");
    if (ANIMA_ODD_CAMERA.test(first)) rest[0] = ["Eye-level camera, medium shot.", more.join(". ")].filter(Boolean).join(" ");
  }
  const body = rest.join("\n")
    .replace(/\b([Pp])ivoting (?:sharply )?on (?:one|a|his|her) heel,?\s*/gu, (_, p: string) => (p === "P" ? "Turning, " : "turning, "))
    .replace(/\boff balance\b/gu, "slightly");
  return [tags.join(", "), ...(rest.length ? [body] : [])].join("\n");
}

/** The prompt the laptop ComfyUI (waiANIMA) gets: the NanoGPT Anima prompt with a warm palette and calm framing. */
export function comfyAnimaPrompt(rawPrompt: string): string {
  return animaCalmFraming(animaWarmColours(nanoGPTAnimaPrompt(rawPrompt)));
}

/** The flat prompt escapes the weight brackets of `(@artist:1.2)`; Anima on NanoGPT gets them as real weights again. */
export function animaWeightedArtists(prompt: string): string {
  return prompt.replace(/\\\((@(?:[^\\()]|\\\([^)]*\\\))+?):(\d+(?:\.\d+)?)\\\)/g, "($1:$2)");
}

/** The adult-proportion guard phrases (any provider); the plain adult-age tags ("adult woman", ages) stay. */
const ADULT_GUARD_WORDING = /\b(?:realistic adult (?:body )?proportions|adult facial features|natural (?:adult )?head-to-body ratio|(?:normal|ordinary) human scale|semi-realistic illustration)\b\s*,?\s*/gi;
export function stripAdultGuardWording(text: string): string {
  return text.replace(ADULT_GUARD_WORDING, "").replace(/,\s*,/g, ",").replace(/[ \t]+,/g, ",").replace(/,[ \t]*$/gm, "").trim();
}

/** Wording written for Anima's adult-proportion guard that pulls reference models (Seedream) toward realism; plain "adult" tags stay. */
const REALISM_WORDING = /\b(?:realistic adult proportions|realistic proportions|adult facial features|natural head-to-body ratio|normal human scale|fully grown adult|photorealistic|semi-realistic|realistic|glowy skin)\b\s*,?\s*/gi;
export function stripRealismWording(text: string): string {
  return text.replace(REALISM_WORDING, "").replace(/,\s*,/g, ",").replace(/\s+,/g, ",").replace(/,\s*$/gm, "").trim();
}

export interface NanoGPTBuilt extends BuiltImageRequest {
  /** True when the reference goes to the (edit) model: the prompt is then written in plain language. */
  referenceSent?: boolean;
  /** Who each sent reference shows, in order ("man", "woman"...), when one reference per character is sent. */
  referenceLabels?: string[];
  /** Per sent reference: true when it shows another outfit of that character (identity only). */
  referenceIdentityOnly?: boolean[];
  /** Second pass (Anima image-to-image) on the first picture, when enabled. */
  restyle?: { model: string; parameters: Record<string, unknown>; strength: number };
}

function nanoGPTSizeParameters(model: string, width: number, height: number, seed: number, negative: string): Record<string, unknown> {
  // NanoGPT takes the size as a tier ("1k"/"1.5k") with a separate aspect ratio; a pixel size is refused (Marinara #9725).
  const tier = Math.max(width, height) > 1280 ? "1.5k" : "1k";
  const override: Record<string, unknown> = { resolution: tier, aspect_ratio: nearestRatio(width, height, NANOGPT_ASPECT_RATIOS), seed };
  // Only Anima is sent a negative prompt (edit models such as Seedream take none).
  if (negative && isNanoGPTAnimaModel(model)) override.negative_prompt = negative;
  return { size: tier, rawRequestOverride: JSON.stringify(override) };
}

/**
 * NanoGPT parameters (Lumiverse nanogpt provider). With a character reference and a reference-capable connection model
 * (e.g. bytedance/seedream-v5.0-flash/edit) the reference goes to that model; otherwise the no-reference model (Anima)
 * draws from the tags. Anima never gets the reference (its image input is img2img: it would copy the picture).
 */
export function buildNanoGPTParameters(
  request: ImageGenerateRequest,
  model: string,
  seedSource: () => number = randomSeed,
  options: NanoGPTOptions = DEFAULT_NANOGPT_OPTIONS,
): NanoGPTBuilt {
  const width = clampInt(request.width, 64, 4096, 832);
  const height = clampInt(request.height, 64, 4096, 1216);
  const seed = parseSeed(request.seed) ?? seedSource();
  const castNegative = animaCastNegative(String(request.prompt ?? ""));
  // Anima on NanoGPT sometimes paints a fake "weibo" watermark (test 2026-12-15).
  const negative = [String(request.negativePrompt ?? "").trim(), castNegative, NANOGPT_ANIMA_EXTRA_NEGATIVE].filter(Boolean).join(", ");
  const sceneCast = animaCharacterGenders(String(request.prompt ?? "")).length;
  const notes: string[] = [];
  const cast = (request.comfy?.castImages ?? []).slice(0, NANOGPT_MAX_REFERENCES);
  const given = cast.length ? cast : request.comfy?.sourceImages?.length ? request.comfy.sourceImages : request.comfy?.sourceImage ? [request.comfy.sourceImage] : [];
  const referenceSent = given.length > 0 && !!model && !isNanoGPTAnimaModel(model);
  const chosen = referenceSent || isNanoGPTAnimaModel(model) ? model : options.noReferenceModel;
  if (given.length && !referenceSent) notes.push("NanoGPT Anima: reference image not sent (it would be copied as img2img).");
  const parameters = nanoGPTSizeParameters(chosen, width, height, seed, negative);
  const sent = cast.length ? cast : given.slice(0, 1);
  if (referenceSent) parameters.referenceImages = sent.map((s) => ({ data: s.data.replace(/^data:[^;,]+;base64,/, ""), mimeType: s.mimeType }));
  const out: NanoGPTBuilt = { parameters, seed, width, height, notes, model: chosen, referenceSent };
  if (referenceSent && cast.length) {
    out.referenceLabels = cast.map((c) => c.label);
    out.referenceIdentityOnly = cast.map((c) => c.identityOnly === true);
    notes.push(`NanoGPT: ${cast.length} character reference(s) sent (${out.referenceLabels.join(", ")}).`);
  }
  if (referenceSent && options.restyle) {
    // Scenes: own strength (0.7 by default; 0.8 tested 2026-12-15 kept the comic look and added a hand).
    const strength = sceneCast >= 2 ? Math.max(options.restyleStrength, options.restyleSceneStrength) : options.restyleStrength;
    out.restyle = { model: options.noReferenceModel, parameters: nanoGPTSizeParameters(options.noReferenceModel, width, height, seed, negative), strength };
    notes.push(`NanoGPT: ${chosen} draws from the reference, then ${options.noReferenceModel} redraws it (strength ${strength}).`);
  } else if (referenceSent) {
    notes.push(`NanoGPT: reference sent to ${chosen}.`);
  }
  return out;
}

/** Inlay references sent to Gemini at most (Aperture may add its profile references after them). */
export const GEMINI_MAX_REFERENCES = 6;

/**
 * Gemini prompt: the flat (Anima) prompt without the parts meant for Anima/Stable Diffusion models — quality/score tags,
 * the rating tag and random `@artist` tags — so the style comes from the references and the Aperture profile.
 */
export function geminiPrompt(prompt: string): string {
  const drop = /^(?:score_\d+(?:_up)?|masterpiece|best quality|high quality|amazing quality|very aesthetic|absurdres|safe|sensitive|\(?@.+)$/iu;
  // Plain/white backgrounds (Inlay's portrait framing) come out flat on Gemini; ask for a painted one instead.
  const flatBackground = /^(?:white|simple|plain|grey|gray|blank|transparent) background$/iu;
  let backgroundSwapped = false;
  return prompt
    .replace(/\\([()[\]])/gu, "$1") // NovelAI-escaped brackets: \( -> (
    .split(",")
    // "realistic" pulls Gemini toward photographic renders; the adult-age wording itself is kept.
    .map((t) => t.trim().replace(/\brealistic adult proportions\b/giu, "adult proportions"))
    .map((t) => {
      if (!flatBackground.test(t)) return t;
      if (backgroundSwapped) return "";
      backgroundSwapped = true;
      return "softly blurred atmospheric painted background with warm light";
    })
    .filter((t) => t && !drop.test(t))
    .join(", ");
}

/** ComfyUI (Anima) prompt: Inlay's flat portrait backgrounds become a soft, blurred indoor one. */
export function comfyPrompt(prompt: string): string {
  const flatBackground = /^(?:white|simple|plain|grey|gray|blank|transparent) background$/iu;
  let backgroundSwapped = false;
  return prompt
    .split(",")
    .map((t) => t.trim())
    .map((t) => {
      if (!flatBackground.test(t)) return t;
      if (backgroundSwapped) return "";
      backgroundSwapped = true;
      return "blurry background, indoors, soft lighting";
    })
    .filter(Boolean)
    .join(", ");
}

/** AM `byt` @120076 (+ host transport phrasing): is this image error transient? */
export function isRetryableImageError(error: unknown): boolean {
  if (isAbortLike(error)) return false;
  const r = asRecord(error);
  if (r.retryable === false) return false;
  if (r.retryable === true) return true;
  if (error instanceof RpcFailure) return error.error.retryable === true;
  if (error instanceof TypeError) return true;
  const message = errorMessage(error);
  const status = Number(r.status) || Number(/\((\d{3})\)|\bHTTP\s*(\d{3})\b/i.exec(message)?.slice(1).find(Boolean));
  if (status === 408 || status === 425 || status === 429 || status >= 500) return true;
  return /concurrent generation is locked|timed? ?out|fetch failed|network error|econnreset|socket hang up|terminated|temporarily unavailable/i.test(message);
}

/** NovelAI 429 "Concurrent generation is locked": another image is being drawn on the same account. */
export function isConcurrentLockError(error: unknown): boolean {
  return /concurrent generation is locked/i.test(errorMessage(error));
}

function stripBase64ForRecord(value: unknown): unknown {
  if (typeof value === "string") {
    if (value.length > 2000 && /^[A-Za-z0-9+/=\s]+$/.test(value.slice(0, 200))) return `[base64 ${value.length} chars]`;
    if (value.startsWith("{") && (value.length > 2000 || value.includes("director_reference_images"))) {
      try {
        return JSON.stringify(stripBase64ForRecord(JSON.parse(value)));
      } catch {
        return value;
      }
    }
    return value;
  }
  if (Array.isArray(value)) return value.map(stripBase64ForRecord);
  if (value && typeof value === "object") return Object.fromEntries(Object.entries(value).map(([k, v]) => [k, k === "director_reference_images" && Array.isArray(v) ? v.map(() => "[reference]") : stripBase64ForRecord(v)]));
  return value;
}

function mimeOfDataUrl(dataUrl: unknown): { mimeType: string; data: string } | null {
  const m = typeof dataUrl === "string" ? /^data:([^;,]+);base64,(.*)$/s.exec(dataUrl) : null;
  return m ? { mimeType: m[1]!, data: m[2]! } : null;
}

/* ------------------------------------------------------------------------------------------------
 * Service
 * ---------------------------------------------------------------------------------------------- */

export interface ImageServiceDeps {
  host: SpindleHost;
  userId: string | undefined;
  loadConfig: () => Promise<InlayConfig>;
  log?: RunLog;
  sleep?: (ms: number, signal?: AbortSignal) => Promise<void>;
  now?: () => number;
  seedSource?: () => number;
}

interface ConnectionInfo {
  id: string;
  name: string;
  provider: string;
  model: string;
  isDefault: boolean;
  defaultParameters: Record<string, unknown>;
  defaultParametersReadable: boolean;
  metadata: Record<string, unknown>;
}

/** Serial queue with a minimum gap between the end of one task and the start of the next. */
class GapQueue {
  private tail: Promise<void> = Promise.resolve();
  private held: Promise<void> = Promise.resolve();
  private lastFinishedAt = 0;
  private depth = 0;
  constructor(
    private readonly now: () => number,
    private readonly wait: (ms: number, signal?: AbortSignal) => Promise<void>,
  ) {}
  /** Keeps the queue closed until `work` settles, at most `capMs` (a request we stopped waiting for still runs upstream). */
  holdUntil(work: Promise<unknown>, capMs: number): void {
    const settled = work.then(
      () => undefined,
      () => undefined,
    );
    const cap = this.wait(capMs).catch(() => undefined);
    this.held = Promise.all([this.held, Promise.race([settled, cap])]).then(() => {
      this.lastFinishedAt = this.now();
    });
  }
  /** Resolves when no held request is running anymore. */
  whenFree(signal?: AbortSignal): Promise<void> {
    return raceAbort(this.held, signal);
  }
  async run<T>(gapMs: () => number, task: () => Promise<T>, signal?: AbortSignal, onQueue?: (position: number, depth: number) => void): Promise<T> {
    this.depth += 1;
    const position = this.depth;
    const previous = this.tail;
    let release!: () => void;
    this.tail = new Promise<void>((resolve) => (release = resolve));
    let ran = false;
    try {
      if (position > 1) onQueue?.(position - 1, this.depth);
      await raceAbort(previous, signal);
      await this.whenFree(signal);
      const gap = Math.max(0, Math.min(30000, gapMs()) - (this.now() - this.lastFinishedAt));
      if (this.lastFinishedAt && gap > 0) await this.wait(gap, signal);
      ran = true;
      return await task();
    } finally {
      if (ran) this.lastFinishedAt = this.now();
      this.depth -= 1;
      // Release only after the previous task settled (an aborted waiter must not let the next one overtake).
      void previous.then(release, release);
    }
  }
}

export function createImageService(deps: ImageServiceDeps): ImageService {
  const { host, userId } = deps;
  const now = deps.now ?? Date.now;
  const wait = deps.sleep ?? sleep;
  const seedSource = deps.seedSource ?? randomSeed;
  const cache = new TtlCache<ConnectionInfo>(5000, 32, now);
  const queues = new Map<string, GapQueue>();
  const log = (level: "debug" | "info" | "warn" | "error", message: string, details?: unknown) => deps.log?.append(level, "image", message, details);

  function toInfo(dto: unknown): ConnectionInfo {
    const r = asRecord(dto);
    const defaults = r.default_parameters;
    return {
      id: str(r.id), name: str(r.name), provider: str(r.provider), model: str(r.model), isDefault: r.is_default === true,
      defaultParameters: asRecord(defaults), defaultParametersReadable: !!defaults && typeof defaults === "object" && !Array.isArray(defaults), metadata: asRecord(r.metadata),
    };
  }

  async function connection(connectionId: string): Promise<ConnectionInfo> {
    const key = connectionId || "\u0000default";
    const hit = cache.get(key);
    if (hit) return hit;
    let info: ConnectionInfo | null = null;
    try {
      if (connectionId) {
        const dto = await host.imageGen.getConnection(connectionId, userId);
        info = dto ? toInfo(dto) : null;
      } else {
        const list = asArray(await host.imageGen.listConnections(userId)).map(toInfo);
        info = list.find((c) => c.isDefault) ?? list[0] ?? null;
      }
    } catch (error) {
      throw new RpcFailure({ code: "provider-error", message: `Could not read the image connection: ${errorMessage(error)}`, retryable: true });
    }
    if (!info || !info.id) {
      fail("bad-request", connectionId ? "The selected image connection no longer exists. Select another one in the image model settings." : "No image generation connection is configured. Add one in Lumiverse and select it in the image model settings.", { detailCode: "IMAGE_CONNECTION_MISSING" });
    }
    return cache.set(key, info);
  }

  function targetOf(config: InlayConfig, info: ConnectionInfo, modelOverride?: string): ResolvedImageTarget {
    const generationProvider = generationProviderFromLumiverse(info.provider);
    // Only NovelAI and ComfyUI connections are supported (AM 0.9.90 providers; the port's generic providers were removed).
    if (!generationProvider)
      fail("unsupported", `The image connection "${info.name || info.id}" uses the ${info.provider || "unknown"} provider, which is not supported. Select a NovelAI or ComfyUI connection in the image model settings.`, {
        messageKo: "지원하지 않는 이미지 연결입니다. 이미지 모델 설정에서 NovelAI 또는 ComfyUI 연결을 선택하세요.",
        detailCode: "IMAGE_PROVIDER_UNSUPPORTED",
        retryable: false,
      });
    const model = str(modelOverride) || config.image.model || info.model;
    const workflow = info.provider === "comfyui" ? readComfyConfig(info.metadata, config.image.comfyuiWorkflowId) : null;
    const previewSize = snapProfileSize(workflow, info.defaultParameters);
    return {
      connectionId: info.id,
      connectionName: info.name,
      ...(previewSize ? { previewSize } : {}),
      ...(sceneLayoutKey(workflow) ? { sceneLayoutEnabled: true } : {}),
      lumiverseProvider: info.provider,
      generationProvider,
      promptCodec: promptCodecForProvider(generationProvider),
      model,
      isNovelAIV5: generationProvider === "novelai" && isNovelAIV5Model(model),
      comfyuiWorkflowId: config.image.comfyuiWorkflowId,
      connectionDefaultsReadable: info.defaultParametersReadable,
    };
  }

  function queueFor(kind: string): GapQueue {
    let q = queues.get(kind);
    if (!q) queues.set(kind, (q = new GapQueue(now, wait)));
    return q;
  }

  const service: ImageService = {
    async resolveTarget(overrides = {}) {
      const config = await deps.loadConfig();
      const info = await connection(str(overrides.connectionId) || config.image.connectionId);
      return targetOf(config, info, overrides.model);
    },

    async generate(request, options = {}) {
      const { signal, onProgress } = options;
      if (signal?.aborted) throw abortError(signal.reason);
      const config = normalizeConfig(await deps.loadConfig());
      const info = await connection(str(request.connectionId) || config.image.connectionId);
      const target = targetOf(config, info, request.model);
      // No "realistic" guard wording in any positive prompt (Lunch, 2026-12-14): it pulls every model toward realism.
      const rawPrompt = stripAdultGuardWording(String(request.prompt ?? "").trim());
      // Inlay's own InlayMix3 workflows (0.10.0) carry their style and negative in the graph: their prompt stays as Inlay wrote it.
      const mixWorkflow = info.provider === "comfyui" && !!snapProfileSize(readComfyConfig(info.metadata, str(request.comfy?.workflowId) || target.comfyuiWorkflowId), info.defaultParameters);
      let prompt = isGeminiLumiverseProvider(info.provider)
        ? geminiPrompt(rawPrompt) || rawPrompt
        // ComfyUI (waiANIMA): the NanoGPT Anima prompt (per-character sentences, real artist weights) with a warm palette and calm framing.
        : info.provider === "comfyui" ? (mixWorkflow ? rawPrompt : comfyAnimaPrompt(rawPrompt))
        : isNanoGPTLumiverseProvider(info.provider) ? comfyPrompt(rawPrompt) || rawPrompt : rawPrompt;
      if (!prompt) fail("bad-request", "The image prompt is empty.", { detailCode: "IMAGE_PROMPT_EMPTY" });

      const built =
        target.generationProvider === "novelai"
          ? buildNovelAIParameters(request, config, target, info.defaultParameters, seedSource)
          : isGeminiLumiverseProvider(info.provider)
            ? buildGeminiParameters(request, seedSource)
            : isNanoGPTLumiverseProvider(info.provider)
              ? buildNanoGPTParameters(request, built0Model(request, target), seedSource, nanoGPTOptions(info.defaultParameters))
              : buildComfyParameters(request, config, target, info.metadata, seedSource, info.defaultParameters);
      for (const note of built.notes) log("info", note);
      const nano = isNanoGPTLumiverseProvider(info.provider) ? (built as NanoGPTBuilt) : null;
      if (nano?.referenceSent) prompt = nanoGPTReferencePrompt(rawPrompt, nano.referenceLabels ?? [], nano.referenceIdentityOnly ?? []);
      else if (nano && isNanoGPTAnimaModel(str(nano.model))) prompt = nanoGPTAnimaPrompt(rawPrompt);

      const input: Record<string, unknown> = {
        connection_id: target.connectionId,
        prompt: built.scenePrompt ?? prompt,
        negativePrompt: built.sampling?.effort === "medium" ? ""
          : info.provider === "comfyui" && !mixWorkflow
            ? [String(request.negativePrompt ?? "").trim(), animaCastNegative(rawPrompt), NANOGPT_ANIMA_EXTRA_NEGATIVE, ANIMA_COLOUR_NEGATIVE, ANIMA_ANATOMY_NEGATIVE].filter(Boolean).join(", ")
            : String(request.negativePrompt ?? ""),
        model: built.model ?? target.model,
        parameters: built.parameters,
        includeDataUrl: request.includeData === true || !!nano?.restyle,
        ...(request.ownerCharacterId ? { owner_character_id: request.ownerCharacterId } : {}),
        ...(request.ownerChatId ? { owner_chat_id: request.ownerChatId } : {}),
        ...(userId ? { userId } : {}),
      };

      const retries = request.retries !== undefined ? clampInt(request.retries, 0, 10, 0) : clampInt(config.runtime.generationAutoRetryCount, 0, 10, 5);
      const gapMs = () => clampInt(config.runtime.novelaiParallelIntervalSec, 0, 30, 0) * 1000;
      const timeoutMs = imageRequestTimeoutMs(target.generationProvider, config);
      // `queue: false` skips the serial order and gap, never the hold on an abandoned NovelAI request (account lock).
      const shared = queueFor(target.generationProvider);
      const queue = request.queue === false ? null : shared;

      const callOnce = async (): Promise<Record<string, unknown>> => {
        if (config.runtime.devPromptOnly) {
          const stored = asRecord(await host.images.uploadFromDataUrl(PROMPT_ONLY_PLACEHOLDER, "inlay-prompt-only.png", userId));
          return { imageId: str(stored.id), provider: "prompt-only", model: target.model };
        }
        // A retry after a timeout must not overlap the timed-out request NovelAI is still drawing.
        await shared.whenFree(signal);
        const pending = host.imageGen.generate(input as unknown as Parameters<SpindleHost["imageGen"]["generate"]>[0]) as Promise<unknown>;
        // A result that arrives after an abort / our timeout is discarded: delete the persisted image.
        let abandoned = false;
        let settled = false;
        pending.then(
          (late) => {
            settled = true;
            const id = str(asRecord(late).imageId);
            if (abandoned && id) void host.images.delete(id, userId).catch(() => undefined);
          },
          () => {
            settled = true;
          },
        );
        try {
          let race: Promise<unknown> = raceAbort(pending, signal);
          if (timeoutMs) {
            let timer: ReturnType<typeof setTimeout> | undefined;
            race = Promise.race([
              race,
              new Promise((_, reject) => {
                timer = setTimeout(() => reject(new RpcFailure({ code: "timeout", message: `Image generation timed out after ${Math.round(timeoutMs / 1000)} s.`, retryable: true, detailCode: "REQUEST_TIMEOUT" })), timeoutMs);
              }),
            ]).finally(() => clearTimeout(timer));
          }
          return asRecord(await race);
        } catch (error) {
          abandoned = true;
          // Stopped waiting (abort, timeout): NovelAI allows one image at a time per account and keeps drawing this one, so
          // the next request waits for it.
          if (!settled && target.generationProvider === "novelai") shared.holdUntil(pending, ABANDONED_REQUEST_HOLD_MS);
          throw error;
        }
      };

      // A failing reference (IP-Adapter) workflow is retried once with the plain workflow, without the reference.
      const callWithFallback = async (): Promise<Record<string, unknown>> => {
        try {
          return await callOnce();
        } catch (error) {
          const fallback = built.fallbackParameters;
          if (!fallback || signal?.aborted) throw error;
          built.fallbackParameters = undefined;
          log("warn", `ComfyUI reference workflow failed (${errorMessage(error)}); retrying without the reference.`);
          input.parameters = fallback;
          return await callOnce();
        }
      };

      const attemptLoop = async (): Promise<{ result: Record<string, unknown>; attempts: number }> => {
        let lockWaits = 0;
        let lockWaitedMs = 0;
        for (let attempt = 1; ; attempt += 1) {
          if (signal?.aborted) throw abortError(signal.reason);
          onProgress?.({ label: attempt === 1 ? "Generating image" : `Generating image (retry ${attempt - 1}/${retries})`, labelKo: "이미지 생성 중", ...(attempt > 1 ? { retry: { attempt: attempt - 1, total: retries }, retryCount: `${attempt - 1}/${retries}` } : {}) });
          try {
            const result = await callWithFallback();
            if (!str(result.imageId) && !str(result.imageDataUrl)) throw new RpcFailure({ code: "provider-error", message: "The image provider returned no image.", retryable: true, detailCode: "IMAGE_EMPTY_RESULT" });
            return { result, attempts: attempt };
          } catch (error) {
            if (isAbortLike(error) || signal?.aborted) throw abortError(signal?.reason);
            // Another image is being drawn on the account (a shared key, another device): that is a wait, not a failed
            // attempt, so it is waited out here even when the caller does the retrying (`retries: 0`, the chat pipeline).
            if (isConcurrentLockError(error) && lockWaitedMs < LOCKED_WAIT_BUDGET_MS) {
              lockWaits += 1;
              const delay = Math.min(LOCKED_RETRY_MAX_MS, LOCKED_RETRY_STEP_MS * lockWaits, LOCKED_WAIT_BUDGET_MS - lockWaitedMs);
              lockWaitedMs += delay;
              log("warn", `NovelAI is busy with another image on this account; trying again in ${delay / 1000} s (${lockWaitedMs / 1000} of ${LOCKED_WAIT_BUDGET_MS / 1000} s).`);
              onProgress?.({ label: "NovelAI is busy with another image, waiting", labelKo: "NovelAI가 다른 이미지를 생성 중이라 대기 중" });
              await wait(delay, signal);
              attempt -= 1;
              continue;
            }
            if (attempt > retries || !isRetryableImageError(error)) {
              const base = toRpcError(error);
              const rpc: RpcError =
                retries > 0 && attempt > retries
                  ? { code: base.code === "internal" ? "provider-error" : base.code, message: `Image generation failed after ${attempt} attempts: ${base.message}`, detailCode: "IMAGE_REQUEST_RETRY_EXHAUSTED", retryable: false, details: { cause: base } }
                  : { ...base, code: base.code === "internal" ? "provider-error" : base.code, retryable: base.retryable ?? isRetryableImageError(error) };
              if (info.provider === "comfyui" && isComfyUnreachable(error)) {
                rpc.message = `ComfyUI du laptop injoignable : allume le PC et lance ComfyUI dans StabilityMatrix. (${rpc.message})`;
                rpc.detailCode = "COMFYUI_UNREACHABLE";
              }
              log("error", `Image generation failed (${target.lumiverseProvider}/${target.model}).`, rpc);
              throw new RpcFailure(rpc, { cause: error });
            }
            const locked = isConcurrentLockError(error);
            const delay = locked ? Math.min(LOCKED_RETRY_MAX_MS, LOCKED_RETRY_STEP_MS * attempt) : IMAGE_RETRY_DELAY_MS;
            log("warn", `Image generation retry ${attempt}/${retries}: ${errorMessage(error)}${locked ? ` (next try in ${delay / 1000} s)` : ""}`);
            if (locked) onProgress?.({ label: "NovelAI is busy with another image, waiting", labelKo: "NovelAI가 다른 이미지를 생성 중이라 대기 중", retry: { attempt, total: retries }, retryCount: `${attempt}/${retries}` });
            await wait(delay, signal);
          }
        }
      };

      const first = !queue
        ? await attemptLoop()
        : await queue.run(gapMs, attemptLoop, signal, (position, depth) => onProgress?.({ label: "Waiting for the image queue", labelKo: "이미지 생성 대기 중", queue: { position, depth } }));
      const { attempts } = first;
      let result = first.result;

      // NanoGPT two-pass mode: Anima redraws the reference model's picture (image-to-image). On failure the first picture stays.
      const firstPicture = nano?.restyle ? mimeOfDataUrl(result.imageDataUrl) : null;
      if (nano?.restyle && firstPicture) {
        try {
          onProgress?.({ label: "Restyling with Anima", labelKo: "Anima로 다시 그리는 중" });
          const second = asRecord(await raceAbort(host.imageGen.generate({
            ...input,
            model: nano.restyle.model,
            prompt: nanoGPTAnimaPrompt(rawPrompt),
            parameters: { ...nano.restyle.parameters, referenceImages: [{ data: firstPicture.data, mimeType: firstPicture.mimeType }], strength: nano.restyle.strength },
            includeDataUrl: request.includeData === true,
          } as unknown as Parameters<SpindleHost["imageGen"]["generate"]>[0]) as Promise<unknown>, signal));
          if (str(second.imageId) || str(second.imageDataUrl)) {
            const firstId = str(result.imageId);
            result = second;
            if (firstId) void host.images.delete(firstId, userId).catch(() => undefined);
          }
        } catch (error) {
          if (signal?.aborted) throw error;
          log("warn", `NanoGPT Anima restyle failed (${errorMessage(error)}); keeping the reference model's picture.`);
        }
      }

      const imageId = str(result.imageId);
      const data = mimeOfDataUrl(result.imageDataUrl);
      const out: ImageGenerateResult = {
        imageId,
        url: str(result.imageUrl) || (imageId ? `/api/v1/image-gen/results/${imageId}` : ""),
        width: built.width,
        height: built.height,
        seed: built.seed === null ? "" : String(built.seed),
        provider: target.generationProvider,
        lumiverseProvider: str(result.provider) || target.lumiverseProvider,
        model: str(result.model) || target.model,
        mimeType: data?.mimeType ?? "image/png",
        sentParameters: stripBase64ForRecord(built.parameters) as Record<string, unknown>,
        ...(built.sceneLayout ? { sceneLayout: built.sceneLayout } : {}),
        ...(built.sampling ? { sampling: built.sampling } : {}),
        attempts,
      };
      if (request.includeData && data) out.dataBase64 = data.data;
      return out;
    },

    async deleteImages(imageIds) {
      const out: Array<{ imageId: string; status: "removed" | "unknown" | "failed" }> = [];
      for (const imageId of imageIds) {
        if (!str(imageId)) continue;
        try {
          out.push({ imageId, status: (await host.images.delete(imageId, userId)) ? "removed" : "unknown" });
        } catch (error) {
          log("warn", `Could not delete image ${imageId}.`, errorMessage(error));
          out.push({ imageId, status: "failed" });
        }
      }
      return out;
    },

    async listConnections() {
      try {
        return asArray(await host.imageGen.listConnections(userId))
          .map(toInfo)
          .map((c): ImageConnectionSummary => {
            const generationProvider = generationProviderFromLumiverse(c.provider);
            const workflows = c.provider === "comfyui" ? savedWorkflows(c.metadata) : undefined;
            return { id: c.id, name: c.name, provider: c.provider, model: c.model, isDefault: c.isDefault, generationProvider,
              promptCodec: generationProvider ? promptCodecForProvider(generationProvider) : null, ...(workflows?.length ? { workflows } : {}) };
          });
      } catch (error) {
        throw new RpcFailure({ code: "provider-error", message: `Could not list image connections: ${errorMessage(error)}` });
      }
    },

    async listModels(connectionId) {
      const info = await connection(str(connectionId));
      try {
        const list = asArray<Record<string, unknown>>(await host.imageGen.getModels(info.id, userId));
        const models: ModelOption[] = list.map((m) => ({ id: str(m.id), label: str(m.label) || str(m.id) })).filter((m) => m.id);
        if (info.model && !models.some((m) => m.id === info.model)) models.unshift({ id: info.model, label: info.model });
        return models;
      } catch (error) {
        throw new RpcFailure({ code: "provider-error", message: `Could not list models: ${errorMessage(error)}`, retryable: true });
      }
    },

    async testConnection(connectionId) {
      const started = now();
      try {
        const config = await deps.loadConfig();
        cache.clear();
        const info = await connection(str(connectionId) || config.image.connectionId);
        await host.imageGen.getModels(info.id, userId);
        return { ok: true, latencyMs: now() - started };
      } catch (error) {
        return { ok: false, latencyMs: now() - started, error: toRpcError(error) };
      }
    },
  };
  return service;
}
