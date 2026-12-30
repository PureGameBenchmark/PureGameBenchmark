import { describe, it } from "node:test";
import assert from "node:assert/strict";
import * as THREE from "three";
import {
  createSceneRenderer,
  hasSceneRenderer,
  listRegisteredScenes,
} from "../registry.ts";
import { buildKakuroSignature } from "../kakuro.ts";
import { buildYinYangSignature } from "../yinyang.ts";
import { buildMarbleRunSignature } from "../marble_run.ts";
import type { Snapshot } from "../../types.ts";

const EXPECTED_19_SCENES = [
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
  "sokoban",
  "sudoku",
  "tangram",
  "yinyang",
];

function makeKakuroSmall(opts?: {
  grid?: number[][];
  conflicts?: [number, number][];
  solved?: boolean;
  hintType?: string;
}): Snapshot {
  const grid = opts?.grid ?? [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  const solved = opts?.solved ?? false;
  return {
    schema_version: 1,
    game_id: "kakuro",
    state: {
      rows: 3,
      cols: 3,
      cells: [
        [{}, { down: 4 }, { down: 3 }],
        [{ across: 3 }, null, null],
        [{ across: 4 }, null, null],
      ],
      grid,
      conflicts: opts?.conflicts ?? [],
      satisfied_runs: [
        { dir: "across", r: 1, c: 0, length: 2, sum: 3, satisfied: solved, conflict: (opts?.conflicts?.length ?? 0) > 0 },
        { dir: "across", r: 2, c: 0, length: 2, sum: 4, satisfied: solved, conflict: false },
        { dir: "down", r: 0, c: 1, length: 2, sum: 4, satisfied: solved, conflict: false },
        { dir: "down", r: 0, c: 2, length: 2, sum: 3, satisfied: solved, conflict: false },
      ],
    },
    meta: {
      filled_count: solved ? 4 : grid.flat().filter((v) => v > 0).length,
      total_white: 4,
      satisfied_runs: solved ? 4 : 0,
      total_runs: 4,
      conflict_count: opts?.conflicts?.length ?? 0,
      total_steps: solved ? 4 : 0,
      solved,
    },
    anim_hint:
      opts?.hintType === "set_cells"
        ? { type: "set_cells", cells: [{ r: 1, c: 1, value: grid[1][1], prev: 0 }] }
        : { type: opts?.hintType ?? "idle" },
  };
}

function makeKakuroLarge9x9(): Snapshot {
  const rows = 9;
  const cols = 9;
  const cells = Array.from({ length: rows }, (_, r) =>
    Array.from({ length: cols }, (_, c) => {
      if (r === 0 && c === 0) return {};
      if (r === 0) return { down: 36 };
      if (c === 0) return { across: 36 };
      return null;
    }),
  );
  const grid = Array.from({ length: rows }, () => Array.from({ length: cols }, () => 0));
  return {
    schema_version: 1,
    game_id: "kakuro",
    state: { rows, cols, cells, grid, conflicts: [], satisfied_runs: [] },
    meta: { filled_count: 0, total_white: 64, satisfied_runs: 0, total_runs: 16, conflict_count: 0, total_steps: 0, solved: false },
    anim_hint: { type: "idle" },
  };
}

function makeYinYangSmall(opts?: {
  grid?: string[];
  violations?: number[][];
  whiteComponents?: number;
  blackComponents?: number;
  solved?: boolean;
  hintType?: string;
}): Snapshot {
  const givens = ["W..B", "....", "....", "B..W"];
  const grid = opts?.grid ?? [...givens];
  return {
    schema_version: 1,
    game_id: "yinyang",
    state: {
      rows: 4,
      cols: 4,
      givens,
      grid,
      violations_2x2: opts?.violations ?? [],
      white_components: opts?.whiteComponents ?? 2,
      black_components: opts?.blackComponents ?? 2,
    },
    meta: {
      filled_count: grid.join("").replace(/\./g, "").length,
      total_cells: 16,
      total_steps: opts?.solved ? 12 : 1,
      solved: opts?.solved ?? false,
    },
    anim_hint:
      opts?.hintType === "set_cells"
        ? { type: "set_cells", cells: [{ r: 0, c: 1, color: "W", prev: "." }] }
        : { type: opts?.hintType ?? "idle" },
  };
}

function makeYinYangLarge10x10(): Snapshot {
  const givens = Array.from({ length: 10 }, (_, r) =>
    Array.from({ length: 10 }, (_, c) => (r === 0 && c === 0 ? "W" : r === 9 && c === 9 ? "B" : ".")).join(""),
  );
  return {
    schema_version: 1,
    game_id: "yinyang",
    state: {
      rows: 10,
      cols: 10,
      givens,
      grid: [...givens],
      violations_2x2: [],
      white_components: 1,
      black_components: 1,
    },
    meta: { filled_count: 2, total_cells: 100, total_steps: 0, solved: false },
    anim_hint: { type: "idle" },
  };
}

function makeMarbleRunEasy(opts?: {
  withBlocks?: boolean;
  withSim?: boolean;
  solved?: boolean;
}): Snapshot {
  const blocks = opts?.withBlocks
    ? [
        { r: 0, c: 1, z: 0, kind: "spacer" as const, rot: 0 },
        { r: 0, c: 1, z: 1, kind: "straight" as const, rot: 0 },
        { r: 0, c: 2, z: 0, kind: "ramp" as const, rot: 90 },
        { r: 0, c: 2, z: 1, kind: "drop" as const, rot: 0 },
        { r: 1, c: 2, z: 0, kind: "turn" as const, rot: 270 },
        { r: 1, c: 1, z: 0, kind: "cross" as const, rot: 0 },
      ]
    : [];
  const simPath = [
    { r: 0, c: 0, z: 1, entry_face: null, exit_face: "E", momentum: 3 },
    { r: 0, c: 1, z: 1, entry_face: "W", exit_face: "E", momentum: 2 },
    { r: 0, c: 2, z: 1, entry_face: "W", exit_face: "B", momentum: 1 },
    { r: 0, c: 2, z: 0, entry_face: "T", exit_face: "S", momentum: 3 },
    { r: 1, c: 2, z: 0, entry_face: "N", exit_face: "W", momentum: 2 },
    { r: 1, c: 1, z: 0, entry_face: "E", exit_face: "W", momentum: 1 },
    { r: 1, c: 0, z: 0, entry_face: "E", exit_face: null, momentum: 0 },
  ];
  const solved = opts?.solved ?? false;
  return {
    schema_version: 1,
    game_id: "marble_run",
    state: {
      rows: 3,
      cols: 3,
      layers: 2,
      max_momentum: 3,
      start: { r: 0, c: 0, z: 1, exit_face: "E" },
      goal: { r: 1, c: 0, z: 0, entry_face: "E" },
      obstacles: [{ r: 0, c: 0, z: 0 }],
      checkpoints: [{ r: 1, c: 1, z: 0 }],
      blocks,
      inventory_remaining: { straight: 1, turn: 1, drop: 1, ramp: 1, cross: 0, spacer: 1 },
      last_sim: opts?.withSim
        ? {
            ok: solved,
            reason: solved ? "solved" : "empty_cell",
            checkpoints_hit: solved ? [{ r: 1, c: 1, z: 0 }] : [],
            stop_voxel: solved ? { r: 1, c: 0, z: 0 } : { r: 0, c: 1, z: 1 },
            stop_face: solved ? "E" : "W",
            final_momentum: solved ? 0 : 2,
            path: solved ? simPath : simPath.slice(0, 2),
          }
        : null,
      ball_pos: opts?.withSim
        ? { x: 0.5, y: 1.0, z: -0.5, progress: solved ? 1.0 : 0.45 }
        : null,
    },
    meta: {
      placed_count: blocks.length,
      remaining_total: 5,
      checkpoints_total: 1,
      checkpoints_hit: solved ? 1 : 0,
      sim_count: opts?.withSim ? 1 : 0,
      total_steps: blocks.length + (opts?.withSim ? 1 : 0),
      solved,
    },
    anim_hint: opts?.withSim
      ? { type: "simulate", sim_path: solved ? simPath : simPath.slice(0, 2) }
      : opts?.withBlocks
        ? { type: "place_blocks", changed: [{ r: 0, c: 1, z: 1 }] }
        : { type: "idle" },
  };
}

function makeMarbleRunHard(): Snapshot {
  return {
    schema_version: 1,
    game_id: "marble_run",
    state: {
      rows: 6,
      cols: 6,
      layers: 5,
      max_momentum: 7,
      start: { r: 0, c: 0, z: 4, exit_face: "E" },
      goal: { r: 5, c: 5, z: 0, entry_face: "W" },
      obstacles: [{ r: 2, c: 2, z: 0 }],
      checkpoints: [{ r: 3, c: 3, z: 2 }, { r: 4, c: 4, z: 1 }],
      blocks: [],
      inventory_remaining: { straight: 6, turn: 8, drop: 4, ramp: 4, cross: 2, spacer: 10 },
      last_sim: null,
      ball_pos: null,
    },
    meta: { placed_count: 0, remaining_total: 34, checkpoints_total: 2, checkpoints_hit: 0, sim_count: 0, total_steps: 0, solved: false },
    anim_hint: { type: "idle" },
  };
}

function countSceneMeshes(scene: THREE.Scene): number {
  let count = 0;
  scene.traverse((obj) => {
    if (obj instanceof THREE.Mesh || obj instanceof THREE.Line || obj instanceof THREE.Points) {
      count += 1;
    }
  });
  return count;
}

describe("Phase 5 3D Scene Registry & Renderers (Phase 5 subset)", () => {
  it("registers all Phase 5 and earlier game scene renderers in registry.ts", () => {
    const registered = listRegisteredScenes();
    for (const id of EXPECTED_19_SCENES) {
      assert.equal(hasSceneRenderer(id), true, `Missing scene renderer for ${id}`);
      assert.ok(registered.includes(id), `Expected ${id} in listRegisteredScenes()`);
    }
  });

  it("scales camera presets across small and large dimensions for kakuro, yinyang, and marble_run", () => {
    const pairs: [string, Snapshot, Snapshot][] = [
      ["kakuro", makeKakuroSmall(), makeKakuroLarge9x9()],
      ["yinyang", makeYinYangSmall(), makeYinYangLarge10x10()],
      ["marble_run", makeMarbleRunEasy(), makeMarbleRunHard()],
    ];
    for (const [gameId, smallSnap, largeSnap] of pairs) {
      const renderer = createSceneRenderer(gameId);
      const scene = new THREE.Scene();
      renderer.init(scene, smallSnap);
      const p0 = renderer.getCameraPreset?.(smallSnap);
      assert.ok(p0 && p0.position.length === 3, `${gameId} missing small camera preset`);

      renderer.applySnapshot(largeSnap, 0);
      const p1 = renderer.getCameraPreset?.(largeSnap);
      assert.ok(p1 && p1.position.length === 3, `${gameId} missing large camera preset`);
      const dist0 = Math.hypot(...p0.position);
      const dist1 = Math.hypot(...p1.position);
      assert.ok(
        dist1 > dist0,
        `${gameId} large camera distance (${dist1}) should exceed small (${dist0})`,
      );
      renderer.dispose();
    }
  });

  it("keeps structural signature functions deterministic and sensitive to topology changes", () => {
    assert.equal(
      buildKakuroSignature(makeKakuroSmall()),
      buildKakuroSignature(makeKakuroSmall({ solved: true })),
    );
    assert.notEqual(
      buildKakuroSignature(makeKakuroSmall()),
      buildKakuroSignature(makeKakuroLarge9x9()),
    );

    assert.equal(
      buildYinYangSignature(makeYinYangSmall()),
      buildYinYangSignature(makeYinYangSmall({ solved: true })),
    );
    assert.notEqual(
      buildYinYangSignature(makeYinYangSmall()),
      buildYinYangSignature(makeYinYangLarge10x10()),
    );

    assert.equal(
      buildMarbleRunSignature(makeMarbleRunEasy({ withBlocks: false })),
      buildMarbleRunSignature(makeMarbleRunEasy({ withBlocks: true, withSim: true })),
    );
    assert.notEqual(
      buildMarbleRunSignature(makeMarbleRunEasy()),
      buildMarbleRunSignature(makeMarbleRunHard()),
    );
  });

  it("runs kakuro init, conflict/solved transitions, scrub snap, and clean dispose", () => {
    const renderer = createSceneRenderer("kakuro");
    const scene = new THREE.Scene();
    const s0 = makeKakuroSmall();
    const sConflict = makeKakuroSmall({
      grid: [
        [0, 0, 0],
        [0, 2, 2],
        [0, 0, 0],
      ],
      conflicts: [[1, 1], [1, 2]],
      hintType: "set_cells",
    });
    const sSolved = makeKakuroSmall({
      grid: [
        [0, 0, 0],
        [0, 1, 2],
        [0, 3, 1],
      ],
      solved: true,
      hintType: "set_cells",
    });

    renderer.init(scene, s0);
    assert.ok(scene.children.length > 0);
    renderer.applySnapshot(sConflict, 240);
    renderer.update(0.12);
    renderer.applySnapshot(sSolved, 240);
    renderer.update(0.5);
    renderer.applySnapshot(s0, 0);
    renderer.update(0.05);
    renderer.dispose();
    assert.equal(countSceneMeshes(scene), 0);
  });

  it("runs yinyang init, 2x2 violation highlight, clear, solved, and clean dispose", () => {
    const renderer = createSceneRenderer("yinyang");
    const scene = new THREE.Scene();
    const s0 = makeYinYangSmall();
    const sViol = makeYinYangSmall({
      grid: ["WW.B", "WW..", "....", "B..W"],
      violations: [[0, 0]],
      whiteComponents: 2,
      blackComponents: 2,
      hintType: "set_cells",
    });
    const sSolved = makeYinYangSmall({
      grid: ["WWWB", "WBBB", "WBBW", "BWWW"],
      violations: [],
      whiteComponents: 1,
      blackComponents: 1,
      solved: true,
      hintType: "set_cells",
    });

    renderer.init(scene, s0);
    assert.ok(scene.children.length > 0);
    renderer.applySnapshot(sViol, 220);
    renderer.update(0.1);
    renderer.applySnapshot(sSolved, 220);
    renderer.update(0.4);
    renderer.applySnapshot(makeYinYangSmall({ hintType: "clear_board" }), 0);
    renderer.update(0.05);
    renderer.dispose();
    assert.equal(countSceneMeshes(scene), 0);
  });

  it("runs marble_run init, all 6 block kinds, failed & solved sphere simulation, cross-level rebuild, and clean dispose", () => {
    const renderer = createSceneRenderer("marble_run");
    const scene = new THREE.Scene();
    const s0 = makeMarbleRunEasy();
    const sBuilt = makeMarbleRunEasy({ withBlocks: true });
    const sFailSim = makeMarbleRunEasy({ withBlocks: true, withSim: true, solved: false });
    const sWinSim = makeMarbleRunEasy({ withBlocks: true, withSim: true, solved: true });
    const sHard = makeMarbleRunHard();

    renderer.init(scene, s0);
    assert.ok(scene.children.length > 0);
    renderer.applySnapshot(sBuilt, 240);
    renderer.update(0.15);
    renderer.applySnapshot(sFailSim, 300);
    renderer.update(0.15);
    renderer.applySnapshot(sWinSim, 300);
    renderer.update(0.5);
    renderer.applySnapshot(s0, 0);
    renderer.update(0.05);
    renderer.applySnapshot(sHard, 0);
    renderer.update(0.05);
    renderer.dispose();
    assert.equal(countSceneMeshes(scene), 0);
  });
});
