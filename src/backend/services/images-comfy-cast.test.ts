import { describe, expect, test } from "bun:test";
import { normalizeConfig } from "../../shared/contract/index.js";
import { buildComfyParameters, comfyCastWorkflow, isComfyUnreachable } from "./images.js";
import { LAYOUT_FIELD, LAYOUT_NODE } from "../../shared/scene-layout.js";

const wf = (id: string, mappings: Array<Record<string, string>>) => ({ id, config: { workflow_api_json: { "4": { class_type: "CLIPTextEncode", inputs: { text: "" } } }, field_mappings: [{ nodeId: "4", fieldName: "text", mappedAs: "positive_prompt" }, ...mappings] } });
const metadata = {
  comfyui_workflows: [
    wf("plain", []),
    wf("ip", [{ nodeId: "20", fieldName: "image", mappedAs: "init_image" }]),
    wf("cast2", [{ nodeId: "31", fieldName: "base64_data", mappedAs: "custom" }, { nodeId: "30", fieldName: "base64_data", mappedAs: "custom" }]),
    wf("cast3", ["30", "31", "32"].map((n) => ({ nodeId: n, fieldName: "base64_data", mappedAs: "custom" }))),
  ],
};
const config = normalizeConfig({});
const img = (d: string) => ({ data: d, mimeType: "image/png", label: "man" });

describe("ComfyUI cast sheet", () => {
  test("finds the workflow for the number of references, slots in node order", () => {
    expect(comfyCastWorkflow(metadata, 2)).toEqual({ id: "cast2", slots: ["30:base64_data", "31:base64_data"] });
    expect(comfyCastWorkflow(metadata, 3)?.id).toBe("cast3");
    expect(comfyCastWorkflow(metadata, 4)).toBeNull();
  });
  test("two references go to the cast workflow as base64, the plain workflow is the fallback", () => {
    const built = buildComfyParameters({ prompt: "x", comfy: { castImages: [img("data:image/png;base64,AAA"), img("BBB")], sourceImage: { data: "AAA", mimeType: "image/png" } } } as any, config, { comfyuiWorkflowId: "" }, metadata, () => 1);
    expect(built.parameters.workflow_id).toBe("cast2");
    expect(built.parameters.comfyui_custom_fields).toEqual({ "30:base64_data": "AAA", "31:base64_data": "BBB" });
    expect(built.parameters.resolvedSourceImages).toBeUndefined();
    expect(built.fallbackParameters?.workflow_id).toBeUndefined();
  });
  test("one reference (or duplicates) keeps the single IP-Adapter path", () => {
    const built = buildComfyParameters({ prompt: "x", comfy: { castImages: [img("AAA"), img("AAA")], sourceImage: { data: "AAA", mimeType: "image/png" } } } as any, config, { comfyuiWorkflowId: "" }, metadata, () => 1);
    expect(built.parameters.workflow_id).toBe("ip");
  });
  test("more than three references: the first three", () => {
    const built = buildComfyParameters({ prompt: "x", comfy: { castImages: ["A", "B", "C", "D"].map(img) } } as any, config, { comfyuiWorkflowId: "" }, metadata, () => 1);
    expect(built.parameters.workflow_id).toBe("cast3");
    expect(Object.values(built.parameters.comfyui_custom_fields as object)).toEqual(["A", "B", "C"]);
  });
  test("laptop ComfyUI off is recognised", () => {
    expect(isComfyUnreachable(new Error("ComfyUI request failed: 502 Bad Gateway"))).toBe(true);
    expect(isComfyUnreachable(new Error("Unable to connect. Is the computer able to access the url?"))).toBe(true);
    expect(isComfyUnreachable(new Error("Imported ComfyUI workflow must map at least one positive prompt field"))).toBe(false);
  });
});

describe("Inlay 0.10.0 scene layout with our reference workflows", () => {
  const layoutWorkflow = {
    id: "layout",
    config: {
      workflow_api_json: { "4": { class_type: "CLIPTextEncode", inputs: { text: "" } }, "9": { class_type: LAYOUT_NODE, inputs: { [LAYOUT_FIELD]: "" } } },
      field_mappings: [{ nodeId: "4", fieldName: "text", mappedAs: "positive_prompt" }, { nodeId: "9", fieldName: LAYOUT_FIELD, mappedAs: "custom" }],
    },
  };
  const both = { comfyui_workflows: [layoutWorkflow, ...metadata.comfyui_workflows] };
  test("a cast switch drops the layout field, the fallback keeps it", () => {
    const built = buildComfyParameters({ prompt: "x", comfy: { castImages: [img("AAA"), img("BBB")] } } as any, config, { comfyuiWorkflowId: "layout" }, both, () => 1);
    expect(built.parameters.workflow_id).toBe("cast2");
    expect(built.parameters.comfyui_field_values).toBeUndefined();
    expect(built.fallbackParameters?.workflow_id).toBe("layout");
    expect(built.fallbackParameters?.comfyui_field_values).toBeDefined();
  });
});
