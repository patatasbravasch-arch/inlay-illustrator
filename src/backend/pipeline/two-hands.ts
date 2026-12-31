/**
 * Two hands per person. A reply can leave someone with a phone, a coffee, two bags and a jacket at once. The planner used
 * to copy all of it into one actor's object tags, and the painter then drew a forearm going through a bag (Lunch, 2026-12-31).
 * The rule goes to whoever writes the pose: the analyzer (split or single), the chat model in Simultaneous, the group
 * refiner and the Anima director. It changes requests only, never a saved preset.
 */
import type { AnalyzerClientLike } from "../services/types.js";

// Simultaneous counts this toward the chat context limit: keep it short.
export const TWO_HANDS = `Hands and held objects
A person has two hands, and each holds one thing. Before writing object tags and poses, assign every held item to the left or right hand. If the text gives someone more than that, keep the one or two items this moment is about and leave the others out of every tag and sentence, or rest them on a visible surface. This overrides completeness.
An arm holding a bag, box or bundle does only that: it wraps around the outside, or the hand grips the top or handles. Never give the same arm a second object. In the pose, say which hand has which item and keep that whole forearm in view, in front of the object. Write only what is visible, never this rule or a negation.`;

/** Simultaneous: the chat model also writes the story, which may leave anyone holding anything. */
export const TWO_HANDS_CHAT = "The next rule applies only inside the hidden illustration JSON. It never changes the visible story.\n" + TWO_HANDS;

type Rec = Record<string, unknown>;
const object = (v: unknown): v is Rec => !!v && typeof v === "object" && !Array.isArray(v);
const PHASES = new Set(["v5-split-initial", "v5-split-detail", "v5-interaction-led"]);

/** Adds the rule to the first system message. Returns the same array when there is none. */
function addRule<T>(messages: T[]): T[] {
  const at = messages.findIndex((m) => object(m) && m.role === "system" && (typeof m.content === "string" || Array.isArray(m.content)));
  if (at < 0) return messages;
  const message = messages[at] as Rec;
  const content = typeof message.content === "string"
    ? message.content + "\n\n" + TWO_HANDS
    : [...(message.content as unknown[]), { type: "text", text: TWO_HANDS }];
  return messages.map((m, i) => (i === at ? { ...m, content } : m));
}

/** The client sends the cache partition instead of the messages when there is one. */
function addToPartition(partition: unknown): unknown {
  if (!object(partition) || !Array.isArray(partition.cacheSegments) || !Array.isArray(partition.liveMessages)) return partition;
  let done = false;
  const cacheSegments = partition.cacheSegments.map((segment) => {
    if (done || !object(segment) || !Array.isArray(segment.messages)) return segment;
    const messages = addRule(segment.messages);
    if (messages === segment.messages) return segment;
    done = true;
    return { ...segment, messages };
  });
  return { ...partition, cacheSegments, liveMessages: done ? partition.liveMessages : addRule(partition.liveMessages) };
}

/** The analyzer client with the two-hands rule in every V5 scene request, for any image model. */
export function withTwoHands(client: AnalyzerClientLike): AnalyzerClientLike {
  return {
    async complete(config, messages, options) {
      const phase = object(options?.diagnostic) ? options.diagnostic.phase : undefined;
      if (typeof phase !== "string" || !PHASES.has(phase)) return client.complete(config, messages, options);
      const partition = options?.cachePartition;
      return client.complete(config, addRule(messages), partition ? { ...options, cachePartition: addToPartition(partition) } : options);
    },
  };
}
