import { describe, expect, it } from "vitest";
import { assignBars, barAt, barRange, describeBars, initialBarTakes, matchGain } from "./takes";

describe("matched loudness", () => {
  it("turns dB into gain only when on", () => {
    expect(matchGain({ id: "a", match_db: 6 }, true)).toBeCloseTo(1.995, 3);
    expect(matchGain({ id: "a", match_db: 6 }, false)).toBe(1);
    expect(matchGain({ id: "a" }, true)).toBe(1);
    expect(matchGain(null, true)).toBe(1);
  });
});

describe("comp editor", () => {
  const takes = [
    { id: "a", recipe: null },
    { id: "b", recipe: null },
    { id: "c", recipe: { task: "comp", settings: { bar_takes: ["a", "b", "b", "a"] } } },
  ];
  it("starts from the active comp's choices", () => {
    expect(initialBarTakes(takes, "c", 4)).toEqual(["a", "b", "b", "a"]);
  });
  it("starts from the active take when it is not a comp, or the comp does not fit", () => {
    expect(initialBarTakes(takes, "b", 3)).toEqual(["b", "b", "b"]);
    expect(initialBarTakes(takes, "c", 5)).toEqual(["c", "c", "c", "c", "c"]);
    expect(initialBarTakes([], null, 4)).toEqual([]);
  });
  it("assigns a range either way round", () => {
    expect(assignBars(["a", "a", "a", "a"], 2, 1, "b")).toEqual(["a", "b", "b", "a"]);
  });
});

describe("bar selection", () => {
  it("orders and clamps", () => {
    expect(barRange(5, 2, 8)).toEqual({ start: 2, end: 6 });
    expect(barRange(-3, 20, 8)).toEqual({ start: 0, end: 8 });
  });
  it("describes from 1", () => {
    expect(describeBars({ start: 2, end: 3 })).toBe("bar 3");
    expect(describeBars({ start: 2, end: 6 })).toBe("bars 3-6");
  });
  it("finds the bar under the pointer", () => {
    expect(barAt(250, 100, 8)).toBe(2);
    expect(barAt(-5, 100, 8)).toBe(0);
    expect(barAt(5000, 100, 8)).toBe(7);
  });
});
