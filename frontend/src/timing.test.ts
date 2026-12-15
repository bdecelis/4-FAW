import { describe, expect, it } from "vitest";
import { audibleTracks, formatPosition, planProblems, secondsPerBar, snapToBar, songSeconds } from "./timing";

const g = { bpm: 120, beats_per_bar: 4, bars: 8 };

describe("timing", () => {
  it("computes bar and song lengths", () => {
    expect(secondsPerBar(g)).toBe(2);
    expect(songSeconds(g)).toBe(16);
  });
  it("formats bar.beat from 1", () => {
    expect(formatPosition(0, g)).toBe("1.1");
    expect(formatPosition(2.6, g)).toBe("2.2");
    expect(formatPosition(15.9, g)).toBe("8.4");
  });
  it("snaps to bars inside the song", () => {
    expect(snapToBar(2.9, g)).toBe(2);
    expect(snapToBar(3.1, g)).toBe(4);
    expect(snapToBar(99, g)).toBe(16);
  });
});

describe("mixer", () => {
  const t = (id: string, mute = 0, solo = 0) => ({ id, mute, solo });
  it("mutes", () => expect([...audibleTracks([t("a"), t("b", 1)])]).toEqual(["a"]));
  it("solo wins over mute", () => expect([...audibleTracks([t("a"), t("b", 1, 1)])]).toEqual(["b"]));
});

describe("plan checks", () => {
  it("accepts a valid plan", () => {
    expect(planProblems([{ name: "drums", listens_to: [], prompt: "x" }, { name: "bass", listens_to: ["drums"], prompt: "y" }])).toEqual([]);
  });
  it("flags listening to a later stem and duplicates", () => {
    const p = planProblems([
      { name: "bass", listens_to: ["drums"], prompt: "y" },
      { name: "bass", listens_to: [], prompt: "x" },
    ]);
    expect(p.length).toBe(2);
  });
});
