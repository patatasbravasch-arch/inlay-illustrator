/**
 * Hone rewrites the prose of a finished reply. The scenes stay, but no
 * paragraph is byte-identical and paragraphs can be split or merged.
 * Compare the two texts word by word and find the new gap of each picture.
 */
import type { IllustrationSlot } from "../../engine/text/index.js";

/** Below this share of common words, in order, the rewrite tells something else. */
const MIN_SHARED = 0.2;
/** Longer replies are compared in full up to this table size (about 4000 words each). */
const MAX_CELLS = 16_000_000;

const UNSPACED = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Thai}]/u;

/** Content words only. Short words repeat everywhere and endings change in a rewrite. */
function storyWords(text: string): string[] {
  const words: string[] = [];
  for (const [run] of text.toLowerCase().matchAll(/[\p{L}\p{M}\p{N}]+/gu)) {
    if (UNSPACED.test(run)) words.push(...run);
    else if (/\p{Script=Hangul}/u.test(run)) words.push(run.slice(0, 2));
    else if (run.length > 3) words.push(run.slice(0, 5));
  }
  return words;
}

/** The slots are the gaps after each paragraph; the last one can be the end of the message. */
function wordsWithGaps(slots: readonly IllustrationSlot[]): { words: string[]; gaps: number[] } {
  const words: string[] = [];
  const gaps = slots.map((slot) => {
    words.push(...storyWords(slot.beforeText));
    return words.length;
  });
  const last = slots.at(-1);
  if (last && !last.atEnd) words.push(...storyWords(last.afterText));
  return { words, gaps };
}

/** Longest common subsequence as pairs of word positions. */
function sharedWords(a: readonly string[], b: readonly string[]): Array<[number, number]> {
  const width = b.length + 1;
  const table = new Uint16Array((a.length + 1) * width);
  for (let i = a.length - 1; i >= 0; i--) {
    for (let j = b.length - 1; j >= 0; j--) {
      table[i * width + j] = a[i] === b[j]
        ? table[(i + 1) * width + j + 1]! + 1
        : Math.max(table[(i + 1) * width + j]!, table[i * width + j + 1]!);
    }
  }
  const pairs: Array<[number, number]> = [];
  for (let i = 0, j = 0; i < a.length && j < b.length; ) {
    if (a[i] === b[j]) pairs.push([i++, j++]);
    else if (table[(i + 1) * width + j]! >= table[i * width + j + 1]!) i++;
    else j++;
  }
  return pairs;
}

/**
 * New slot index of every illustrated slot, or null when the texts do not tell
 * the same story or cannot hold every picture in its own gap, in order.
 */
export function placeInRewrittenReply(
  before: readonly IllustrationSlot[], after: readonly IllustrationSlot[], illustrated: readonly number[],
): Map<number, number> | null {
  const wanted = [...new Set(illustrated)].sort((a, b) => a - b);
  if (!wanted.length || wanted.length > after.length || wanted.some((i) => !before[i])) return null;
  const old = wordsWithGaps(before);
  const next = wordsWithGaps(after);
  if (!old.words.length || !next.words.length || old.words.length * next.words.length > MAX_CELLS) return null;
  const pairs = sharedWords(old.words, next.words);
  if ((2 * pairs.length) / (old.words.length + next.words.length) < MIN_SHARED) return null;

  // A gap is wrong by every shared word that ends up on its other side. The
  // relative position only decides between gaps that are equally good.
  const cost = (from: number, to: number) => {
    const x = old.gaps[from]!;
    const y = next.gaps[to]!;
    const crossed = pairs.reduce((n, [a, b]) => n + ((a < x) === (b < y) ? 0 : 1), 0);
    return crossed + Math.abs(x / old.words.length - y / next.words.length);
  };
  // Cheapest strictly increasing assignment: one picture per gap, order kept.
  let row = after.map(() => ({ cost: 0, path: [] as number[] }));
  for (const [n, from] of wanted.entries()) {
    let best: { cost: number; path: number[] } | undefined;
    row = after.map((_, to) => {
      const previous = n ? best : { cost: 0, path: [] };
      const here = row[to]!;
      // Only from the next gap on, so that no two pictures share one.
      if (n && Number.isFinite(here.cost) && (!best || here.cost < best.cost)) best = here;
      return previous ? { cost: previous.cost + cost(from, to), path: [...previous.path, to] } : { cost: Infinity, path: [] };
    });
  }
  const result = row.reduce((a, b) => (b.cost < a.cost ? b : a));
  return Number.isFinite(result.cost) ? new Map(wanted.map((from, n) => [from, result.path[n]!])) : null;
}
