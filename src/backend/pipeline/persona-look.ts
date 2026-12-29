/**
 * The look (appearance form) picked by hand for the persona in one chat's pictures. The analyzer normally chooses
 * between a persona's forms from the scene; with a pick it is offered that form and its outfits only.
 */
import type { AnalyzerContextInputs } from "../../engine/context/index.js";
import type { ChatDataDocument } from "../../shared/contract/index.js";

/** Applies the pick of the active persona. `picked` is false without one, or when its form was deleted. */
export function applyPersonaLook(inputs: AnalyzerContextInputs, personaId: string | undefined, data: Pick<ChatDataDocument, "picturePersonaForms">): { inputs: AnalyzerContextInputs; picked: boolean } {
  const formId = personaId ? data.picturePersonaForms?.[personaId] : undefined;
  const key = inputs.analyzerPersonaPromptKey;
  const form = formId ? inputs.analyzerPersonaCandidates.find((c) => c.key === key)?.appearanceForms.find((f) => f.formId === formId) : undefined;
  if (!formId || !form) return { inputs, picked: false };
  const only = (list: AnalyzerContextInputs["analyzerPersonaCandidates"]) => list.map((c) => (c.key === key ? { ...c, defaultFormId: formId, appearanceForms: [form] } : c));
  const outfits = (list: AnalyzerContextInputs["analyzerOutfitCandidates"]) => list.filter((o) => o.lorebook_prompt_key !== key || (o.form_id || "form_default") === formId);
  return {
    picked: true,
    inputs: {
      ...inputs,
      analyzerPersonaCandidates: only(inputs.analyzerPersonaCandidates),
      v5PersonaCatalogCandidates: only(inputs.v5PersonaCatalogCandidates),
      analyzerOutfitCandidates: outfits(inputs.analyzerOutfitCandidates),
      v5OutfitCatalogCandidates: outfits(inputs.v5OutfitCatalogCandidates),
      analyzerPersonaDefaultOutfitId: form.defaultOutfitId,
    },
  };
}
