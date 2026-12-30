import { describe, it } from "node:test";
import assert from "node:assert/strict";
import * as THREE from "three";
import {
  createSceneRenderer,
  hasSceneRenderer,
  listRegisteredScenes,
} from "../registry.ts";
import { buildAtomixSignature } from "../atomix.ts";
import { buildRushHourSignature } from "../rush_hour.ts";
import { buildBabaBoardSignature } from "../baba_is_you.ts";
import type { Snapshot } from "../../types.ts";

const EXPECTED_22_SCENES = [
  "atomix",
  "baba_is_you",
  "blackbox",
  "bridge_lab",
  "bridges",
  "cube",
  "dominosa",
  "flip",
  "freecell",
  "guess",
  "kakuro",
  "klotski",
  "loopy",
  "marble_run",
  "minesweeper",
  "pattern",
  "pegs",
  "rush_hour",
  "sokoban",
  "sudoku",
  "tangram",
  "yinyang",
];

function countSceneMeshes(scene: THREE.Scene): number {
  let count = 0;
  scene.traverse((obj) => {
    if (obj instanceof THREE.Mesh || obj instanceof THREE.Line || obj instanceof THREE.Points) {
      count += 1;
    }
  });
  return count;
}

function makeAtomixSnap(size: number, solved = false, hintType = "idle"): Snapshot {
  const walls = Array.from({ length: size }, (_, r) =>
    Array.from({ length: size }, (_, c) =>
      r === 0 || r === size - 1 || c === 0 || c === size - 1 ? "#" : ".",
    ).join(""),
  );
  return {
    schema_version: 1,
    game_id: "atomix",
    state: {
      rows: size,
      cols: size,
      walls,
      pieces: [
        { id: "P1", kind: "A", bonds: "E", r: 1, c: solved ? 2 : 1 },
        { id: "P2", kind: "B", bonds: "W", r: 1, c: 3 },
      ],
      target: [
        { kind: "A", bonds: "E", dr: 0, dc: 0 },
        { kind: "B", bonds: "W", dr: 0, dc: 1 },
      ],
      matched_count: solved ? 2 : 0,
      total_pieces: 2,
    },
    meta: { chances_used: 0, max_chances: 3, steps_in_chance: solved ? 1 : 0, total_steps: solved ? 1 : 0, solved },
    anim_hint:
      hintType === "slide"
        ? { type: "slide", path: [{ id: "P1", from: [1, 1], to: [1, 2] }] }
        : { type: hintType },
  };
}

function makeRushHourSnap(vehicleCount: number, solved = false, hintType = "idle"): Snapshot {
  const vehicles = [
    { id: "X", r: 3, c: solved ? 6 : 1, length: 2, orient: "H" as const },
    { id: "A", r: 0, c: 0, length: 2, orient: "V" as const },
  ];
  if (vehicleCount > 2) {
    vehicles.push(
      { id: "B", r: 0, c: 4, length: 3, orient: "H" as const },
      { id: "C", r: 4, c: 2, length: 3, orient: "V" as const },
    );
  }
  return {
    schema_version: 1,
    game_id: "rush_hour",
    state: { rows: 8, cols: 8, exit_row: 3, vehicles },
    meta: { total_steps: solved ? 1 : 0, solved },
    anim_hint:
      hintType === "move"
        ? { type: "move", moves: [{ id: "X", from: [3, 1], to: [3, 6] }] }
        : { type: hintType },
  };
}

function makeBabaSnap(size: number, solved = false, hintType = "idle"): Snapshot {
  return {
    schema_version: 1,
    game_id: "baba_is_you",
    state: {
      rows: size,
      cols: size,
      objects: [
        { kind: "word", name: "AGENT", role: "noun", r: 0, c: 0 },
        { kind: "word", name: "IS", role: "is", r: 0, c: 1 },
        { kind: "word", name: "YOU", role: "prop", r: 0, c: 2 },
        { kind: "word", name: "FLAG", role: "noun", r: 1, c: 0 },
        { kind: "word", name: "IS", role: "is", r: 1, c: 1 },
        { kind: "word", name: "WIN", role: "prop", r: 1, c: 2 },
        { kind: "entity", name: "AGENT", r: 2, c: solved ? 3 : 1 },
        { kind: "entity", name: "FLAG", r: 2, c: 3 },
      ],
      active_rules: [["AGENT", "IS", "YOU"], ["FLAG", "IS", "WIN"]],
      you_count: 1,
    },
    meta: { total_steps: solved ? 2 : 0, solved },
    anim_hint: { type: hintType },
  };
}

describe("Phase 6 3D Scene Registry & Renderers (22 games)", () => {
  it("registers all 22 game scene renderers in registry.ts", () => {
    assert.deepEqual(listRegisteredScenes(), EXPECTED_22_SCENES);
    for (const id of EXPECTED_22_SCENES) {
      assert.equal(hasSceneRenderer(id), true, `Missing scene renderer for ${id}`);
    }
  });

  it("keeps structural signature functions deterministic and sensitive to layout changes", () => {
    assert.equal(
      buildAtomixSignature(makeAtomixSnap(7, false)),
      buildAtomixSignature(makeAtomixSnap(7, true)),
    );
    assert.notEqual(
      buildAtomixSignature(makeAtomixSnap(7)),
      buildAtomixSignature(makeAtomixSnap(10)),
    );

    const rhSmall = makeRushHourSnap(2, false).state as unknown as Parameters<typeof buildRushHourSignature>[0];
    const rhSolved = makeRushHourSnap(2, true).state as unknown as Parameters<typeof buildRushHourSignature>[0];
    const rhMore = makeRushHourSnap(4, false).state as unknown as Parameters<typeof buildRushHourSignature>[0];
    assert.equal(buildRushHourSignature(rhSmall), buildRushHourSignature(rhSolved));
    assert.notEqual(buildRushHourSignature(rhSmall), buildRushHourSignature(rhMore));

    const babaSmall = makeBabaSnap(7, false).state as unknown as Parameters<typeof buildBabaBoardSignature>[0];
    const babaSolved = makeBabaSnap(7, true).state as unknown as Parameters<typeof buildBabaBoardSignature>[0];
    const babaLarge = makeBabaSnap(12, false).state as unknown as Parameters<typeof buildBabaBoardSignature>[0];
    assert.equal(buildBabaBoardSignature(babaSmall), buildBabaBoardSignature(babaSolved));
    assert.notEqual(buildBabaBoardSignature(babaSmall), buildBabaBoardSignature(babaLarge));
  });

  it("runs init, camera scaling, transitions, and clean dispose for atomix, rush_hour, and baba_is_you", () => {
    const cases: Array<{ id: string; s0: Snapshot; sMid: Snapshot; sLarge: Snapshot; checkScale: boolean }> = [
      {
        id: "atomix",
        s0: makeAtomixSnap(7, false, "idle"),
        sMid: makeAtomixSnap(7, true, "slide"),
        sLarge: makeAtomixSnap(10, false, "idle"),
        checkScale: true,
      },
      {
        id: "rush_hour",
        s0: makeRushHourSnap(2, false, "idle"),
        sMid: makeRushHourSnap(2, true, "move"),
        sLarge: makeRushHourSnap(4, false, "solved"),
        checkScale: false,
      },
      {
        id: "baba_is_you",
        s0: makeBabaSnap(7, false, "idle"),
        sMid: makeBabaSnap(7, true, "move"),
        sLarge: makeBabaSnap(12, false, "idle"),
        checkScale: true,
      },
    ];

    for (const tc of cases) {
      const renderer = createSceneRenderer(tc.id);
      const scene = new THREE.Scene();
      renderer.init(scene, tc.s0);
      assert.ok(scene.children.length > 0, `${tc.id} rendered empty scene`);
      const p0 = renderer.getCameraPreset?.(tc.s0);
      assert.ok(p0 && p0.position.length === 3, `${tc.id} missing initial camera preset`);

      renderer.applySnapshot(tc.sMid, 240);
      renderer.update(0.15);
      renderer.applySnapshot(tc.sLarge, 0);
      renderer.update(0.05);
      const p1 = renderer.getCameraPreset?.(tc.sLarge);
      assert.ok(p1 && p1.position.length === 3, `${tc.id} missing large camera preset`);
      if (tc.checkScale) {
        assert.ok(
          Math.hypot(...p1.position) > Math.hypot(...p0.position),
          `${tc.id} camera distance should grow for larger boards`,
        );
      }
      renderer.dispose();
      assert.equal(countSceneMeshes(scene), 0, `${tc.id} leaked meshes after dispose()`);
    }
  });
});
