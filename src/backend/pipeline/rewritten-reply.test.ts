import { describe, expect, test } from "bun:test";
import { messageSlots } from "./markup.js";
import { placeInRewrittenReply } from "./rewritten-reply.js";

const gaps = (text: string) => messageSlots("illustration:m1@0", text, [], true).slots;
const place = (before: string, after: string, at: number[]) => {
  const map = placeInRewrittenReply(gaps(before), gaps(after), at);
  return map && [...map.values()];
};

const RAIN = [
  "Rain hammered the tavern roof as Mira pushed the heavy door open, water dripping from her cloak onto the floorboards.",
  "The innkeeper glanced up from his ledger. \"We're closed,\" he said, though a dozen patrons were still drinking.",
  "She dropped a purse of silver on the counter. The room went quiet, and somebody near the hearth set down his mug.",
  "\"Then open again,\" Mira answered. Her hand rested on the hilt of her sword, not quite a threat.",
  "He counted the coins twice, slid a key across the wood and pointed at the stairs without another word.",
].join("\n\n");
const RAIN_REFINED = [
  "The door was heavy. Mira shouldered it open anyway, and the rain that had been hammering the roof came in with her, dripping off the cloak.",
  "Behind the counter the innkeeper kept his eyes on the ledger.",
  "\"Closed.\" A dozen patrons went on drinking.",
  "A purse hit the counter, silver by the sound of it. Quiet spread through the room; by the hearth, a mug was set down with care.",
  "\"So open again.\" Her hand had settled on the sword's hilt. It wasn't a threat, quite.",
  "Twice he counted the coins. Then a key slid across the wood, and he pointed to the stairs.",
].join("\n\n");
const HARBOUR = [
  "Captain Oduya checked the engine gauges one last time before the freighter left orbit.",
  "Two decks below, the mechanic argued with a drone about a missing wrench.",
  "Nobody on board had noticed the second transponder signal following them.",
  "By midnight, ship time, the coffee had run out and tempers were short.",
  "The navigator plotted a course past the moon and kept her doubts to herself.",
].join("\n\n");

describe("placeInRewrittenReply", () => {
  test("a heavy rewrite with a split paragraph keeps each picture after its scene", () => {
    expect(place(RAIN, RAIN_REFINED, [0, 2, 4])).toEqual([0, 3, 5]);
    expect(place(RAIN, RAIN_REFINED, [1, 3])).toEqual([2, 4]);
  });
  test("another story is refused", () => {
    expect(place(RAIN, HARBOUR, [0, 2])).toBeNull();
  });
  test("two pictures never share a gap, and too few gaps are refused", () => {
    const merged = RAIN.replace("\n\n", " ");
    expect(place(RAIN, merged, [0, 1])).toEqual([0, 1]);
    expect(place(RAIN, RAIN.replaceAll("\n\n", " "), [0, 1])).toBeNull();
  });
  test("languages without spaces between words", () => {
    const before = "少女は雨の中で傘を開いた。\n\n猫が屋根の上から彼女を見ていた。\n\n店の灯りが静かに消えた。";
    const after = "雨の中、少女は傘を開く。\n\n屋根の上から、猫が彼女を見つめていた。\n\n静かに店の灯りが消えていった。";
    expect(place(before, after, [0, 1])).toEqual([0, 1]);
  });
});
