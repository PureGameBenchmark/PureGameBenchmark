import { describe, it } from "node:test";
import assert from "node:assert/strict";
import * as THREE from "three";
import {
  createSceneRenderer,
  hasSceneRenderer,
  listRegisteredScenes,
} from "../registry.ts";
import { buildPatternSignature } from "../pattern.ts";
import { buildFlipSignature } from "../flip.ts";
import { buildPegsSignature } from "../pegs.ts";
import type { Snapshot } from "../../types.ts";

const EXPECTED_16_SCENES = [
  "blackbox",
  "bridge_lab",
  "bridges",
  "cube",
  "dominosa",
  "flip",
  "freecell",
  "guess",
  "klotski",
  "loopy",
  "minesweeper",
  "pattern",
  "pegs",
  "sokoban",
  "sudoku",
  "tangram",
];

function makePatternSmall(): Snapshot {
  return {
    schema_version: 1,
    game_id: "pattern",
    state: {
      rows: 5,
      cols: 5,
      row_clues: [[1], [0], [3], [1, 1], [5]],
      col_clues: [[1, 1], [3], [0], [3], [1, 1]],
      grid: Array.from({ length: 5 }, () =>
        Array.from({ length: 5 }, () => "clear"),
      ),
      row_satisfied: [false, true, false, false, false],
      col_satisfied: [false, false, true, false, false],
    },
    meta: {
      filled_count: 0,
      empty_count: 0,
      clear_count: 25,
      target_filled_count: 11,
      satisfied_rows: 1,
      satisfied_cols: 1,
      total_steps: 0,
      solved: false,
    },
    anim_hint: { type: "idle" },
  };
}

function makePatternStepFill(solved: boolean): Snapshot {
  const grid = Array.from({ length: 5 }, () =>
    Array.from({ length: 5 }, () => "empty"),
  );
  grid[0][0] = "fill";
  grid[2][1] = "fill";
  return {
    schema_version: 1,
    game_id: "pattern",
    state: {
      rows: 5,
      cols: 5,
      row_clues: [[1], [0], [3], [1, 1], [5]],
      col_clues: [[1, 1], [3], [0], [3], [1, 1]],
      grid,
      row_satisfied: [true, true, false, false, false],
      col_satisfied: [false, false, true, false, false],
    },
    meta: {
      filled_count: 2,
      empty_count: 23,
      clear_count: 0,
      target_filled_count: 11,
      satisfied_rows: 2,
      satisfied_cols: 1,
      total_steps: 2,
      solved,
    },
    anim_hint: {
      type: "set_cells",
      cells: [
        { r: 0, c: 0, state: "fill", prev_state: "clear" },
        { r: 2, c: 1, state: "fill", prev_state: "clear" },
      ],
    },
  };
}

function makePatternLarge15(): Snapshot {
  return {
    schema_version: 1,
    game_id: "pattern",
    state: {
      rows: 15,
      cols: 15,
      row_clues: Array.from({ length: 15 }, (_, r) =>
        r === 0 ? [0] : [2, 3, 2, 1],
      ),
      col_clues: Array.from({ length: 15 }, (_, c) =>
        c === 0 ? [0] : [1, 4, 2, 1],
      ),
      grid: Array.from({ length: 15 }, () =>
        Array.from({ length: 15 }, () => "clear"),
      ),
      row_satisfied: Array.from({ length: 15 }, () => false),
      col_satisfied: Array.from({ length: 15 }, () => false),
    },
    meta: {
      filled_count: 0,
      empty_count: 0,
      clear_count: 225,
      target_filled_count: 90,
      satisfied_rows: 0,
      satisfied_cols: 0,
      total_steps: 0,
      solved: false,
    },
    anim_hint: { type: "idle" },
  };
}

function makeFlipInitial4x4(): Snapshot {
  return {
    schema_version: 1,
    game_id: "flip",
    state: {
      rows: 4,
      cols: 4,
      grid: [
        [1, 1, 0, 0],
        [1, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
      ],
      rule_type: "cross",
      lit_count: 3,
      offsets: [
        [0, 0],
        [-1, 0],
        [1, 0],
        [0, -1],
        [0, 1],
      ],
    },
    meta: {
      lit_count: 3,
      off_count: 13,
      total_cells: 16,
      total_steps: 0,
      solved: false,
    },
    anim_hint: { type: "idle" },
  };
}

function makeFlipPress(solved: boolean): Snapshot {
  return {
    schema_version: 1,
    game_id: "flip",
    state: {
      rows: 4,
      cols: 4,
      grid: solved
        ? Array.from({ length: 4 }, () => [0, 0, 0, 0])
        : [
            [0, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
          ],
      rule_type: "cross",
      lit_count: solved ? 0 : 1,
      offsets: [
        [0, 0],
        [-1, 0],
        [1, 0],
        [0, -1],
        [0, 1],
      ],
    },
    meta: {
      lit_count: solved ? 0 : 1,
      off_count: solved ? 16 : 15,
      total_cells: 16,
      total_steps: 1,
      solved,
    },
    anim_hint: {
      type: "press",
      pressed: [[0, 0]],
      flipped: [
        [0, 0],
        [0, 1],
        [1, 0],
      ],
    },
  };
}

function makeFlipLarge6x6PerCell(): Snapshot {
  const flipMap = Array.from({ length: 6 }, (_, r) =>
    Array.from({ length: 6 }, (_, c) => [
      [r, c],
      [r, (c + 1) % 6],
    ]),
  );
  return {
    schema_version: 1,
    game_id: "flip",
    state: {
      rows: 6,
      cols: 6,
      grid: Array.from({ length: 6 }, (_, r) =>
        Array.from({ length: 6 }, (_, c) => (r + c) % 2),
      ),
      rule_type: "per_cell",
      lit_count: 18,
      flip_map: flipMap,
    },
    meta: {
      lit_count: 18,
      off_count: 18,
      total_cells: 36,
      total_steps: 0,
      solved: false,
    },
    anim_hint: { type: "idle" },
  };
}

function makePegs5x5CrossInitial(): Snapshot {
  const grid = [
    ["void", "empty", "empty", "empty", "void"],
    ["empty", "empty", "peg", "empty", "empty"],
    ["empty", "empty", "peg", "empty", "empty"],
    ["empty", "empty", "empty", "empty", "empty"],
    ["void", "empty", "empty", "empty", "void"],
  ];
  return {
    schema_version: 1,
    game_id: "pegs",
    state: {
      rows: 5,
      cols: 5,
      variant: "cross_5x5",
      grid,
      target: [3, 2],
    },
    meta: {
      peg_count: 2,
      initial_peg_count: 2,
      hole_count: 21,
      legal_move_count: 2,
      total_steps: 0,
      solved: false,
      deadlock: false,
    },
    anim_hint: { type: "idle" },
  };
}

function makePegs5x5SolvedJump(): Snapshot {
  const grid = [
    ["void", "empty", "empty", "empty", "void"],
    ["empty", "empty", "empty", "empty", "empty"],
    ["empty", "empty", "empty", "empty", "empty"],
    ["empty", "empty", "peg", "empty", "empty"],
    ["void", "empty", "empty", "empty", "void"],
  ];
  return {
    schema_version: 1,
    game_id: "pegs",
    state: {
      rows: 5,
      cols: 5,
      variant: "cross_5x5",
      grid,
      target: [3, 2],
    },
    meta: {
      peg_count: 1,
      initial_peg_count: 2,
      hole_count: 21,
      legal_move_count: 0,
      total_steps: 1,
      solved: true,
      deadlock: false,
    },
    anim_hint: {
      type: "jump",
      moves: [{ from: [1, 2], over: [2, 2], to: [3, 2], dir: "D" }],
    },
  };
}

function makePegs5x5Deadlock(): Snapshot {
  const grid = [
    ["void", "peg", "empty", "empty", "void"],
    ["empty", "empty", "empty", "empty", "empty"],
    ["empty", "empty", "empty", "empty", "empty"],
    ["empty", "empty", "empty", "empty", "peg"],
    ["void", "empty", "empty", "empty", "void"],
  ];
  return {
    schema_version: 1,
    game_id: "pegs",
    state: {
      rows: 5,
      cols: 5,
      variant: "cross_5x5",
      grid,
      target: [3, 2],
    },
    meta: {
      peg_count: 2,
      initial_peg_count: 2,
      hole_count: 21,
      legal_move_count: 0,
      total_steps: 1,
      solved: false,
      deadlock: true,
    },
    anim_hint: { type: "idle" },
  };
}

function makePegs7x7English(): Snapshot {
  const grid = Array.from({ length: 7 }, (_, r) =>
    Array.from({ length: 7 }, (_, c) => {
      if ((r < 2 || r > 4) && (c < 2 || c > 4)) return "void";
      return r === 3 && c === 3 ? "empty" : "peg";
    }),
  );
  return {
    schema_version: 1,
    game_id: "pegs",
    state: {
      rows: 7,
      cols: 7,
      variant: "english_7x7",
      grid,
      target: [3, 3],
    },
    meta: {
      peg_count: 32,
      initial_peg_count: 32,
      hole_count: 33,
      legal_move_count: 4,
      total_steps: 0,
      solved: false,
      deadlock: false,
    },
    anim_hint: { type: "idle" },
  };
}

describe("Phase 4 3D Scene Registry & Renderers (16 games)", () => {
  it("registers all 16 phase 1-4 game scene renderers in registry.ts", () => {
    const registered = listRegisteredScenes();
    for (const id of EXPECTED_16_SCENES) {
      assert.ok(registered.includes(id), `Expected ${id} in listRegisteredScenes()`);
      assert.equal(hasSceneRenderer(id), true, `Missing scene renderer for ${id}`);
    }
  });

  it("scales camera presets across easy and hard board dimensions for pattern, flip, and pegs", () => {
    const pairs: [string, Snapshot, Snapshot][] = [
      ["pattern", makePatternSmall(), makePatternLarge15()],
      ["flip", makeFlipInitial4x4(), makeFlipLarge6x6PerCell()],
      ["pegs", makePegs5x5CrossInitial(), makePegs7x7English()],
    ];
    for (const [gameId, easySnap, hardSnap] of pairs) {
      const renderer = createSceneRenderer(gameId);
      const scene = new THREE.Scene();
      renderer.init(scene, easySnap);
      const p0 = renderer.getCameraPreset?.(easySnap);
      assert.ok(p0 && p0.position.length === 3);

      renderer.applySnapshot(hardSnap, 0);
      const p1 = renderer.getCameraPreset?.(hardSnap);
      assert.ok(p1 && p1.position.length === 3);
      assert.ok(
        p1.position[1] > p0.position[1],
        `${gameId} hard camera height (${p1.position[1]}) should exceed easy (${p0.position[1]})`,
      );
      assert.ok(
        p1.position[2] > p0.position[2],
        `${gameId} hard camera depth (${p1.position[2]}) should exceed easy (${p0.position[2]})`,
      );
      renderer.dispose();
    }
  });

  it("animates pattern set_cells pop-up, snaps on animateMs<=0, and resets solved shimmer on backward scrub", () => {
    const renderer = createSceneRenderer("pattern");
    const scene = new THREE.Scene();
    const s0 = makePatternSmall();
    const sSolved = makePatternStepFill(true);
    const sInProgress = makePatternStepFill(false);

    renderer.init(scene, s0);
    const root = scene.children.find(
      (ch) => ch instanceof THREE.Group && ch.children.length === 3,
    ) as THREE.Group;
    // Child order: staticGroup(0), cluesGroup(1), cellsGroup(2)
    const cellsGroup = root.children[2] as THREE.Group;
    // cell (0, 0) has voxelMesh at index 0
    const voxel00 = cellsGroup.children[0] as THREE.Mesh;
    assert.equal(voxel00.visible, false);

    // Animated set_cells -> rising voxel pop-up
    renderer.applySnapshot(sSolved, 180);
    assert.equal(voxel00.visible, true);
    renderer.update(0.06);
    assert.ok(voxel00.scale.y < 1.0, "voxel should still be rising mid-animation");
    renderer.update(0.25);
    assert.equal(voxel00.scale.y, 1);

    // Solved shimmer changes emissive toward emerald/gold
    renderer.update(0.1);
    const solvedMat = voxel00.material as THREE.MeshStandardMaterial;
    assert.ok(solvedMat.emissiveIntensity > 0.2);

    // Backward scrub from solved -> in-progress with animateMs <= 0 resets solved shimmer cleanly
    renderer.applySnapshot(sInProgress, 0);
    assert.equal(voxel00.scale.y, 1);
    assert.equal(solvedMat.color.getHex(), 0x1e293b);
    assert.equal(solvedMat.emissive.getHex(), 0x0f172a);
    assert.equal(solvedMat.emissiveIntensity, 0.08);

    renderer.dispose();
  });

  it("executes simultaneous 180° flip animations in flip, snaps on animateMs<=0, and resets solved glow on backward scrub", () => {
    const renderer = createSceneRenderer("flip");
    const scene = new THREE.Scene();
    const s0 = makeFlipInitial4x4();
    const sSolved = makeFlipPress(true);

    renderer.init(scene, s0);
    const root = scene.children.find(
      (ch) => ch instanceof THREE.Group && ch.children.length === 2,
    ) as THREE.Group;
    // Child order: staticGroup(0), tilesGroup(1)
    const staticGroup = root.children[0] as THREE.Group;
    const tilesGroup = root.children[1] as THREE.Group;
    // For each cell in tilesGroup: pressedRing, pivotGroup
    const ring00 = tilesGroup.children[0] as THREE.Mesh;
    const pivot00 = tilesGroup.children[1] as THREE.Group;
    const pivot01 = tilesGroup.children[3] as THREE.Group;
    const pivot10 = tilesGroup.children[9] as THREE.Group;
    const pivot11 = tilesGroup.children[11] as THREE.Group;

    // Initial state: (0,0) is ON -> Math.PI, (1,1) is OFF -> 0
    assert.ok(Math.abs(pivot00.rotation.x - Math.PI) < 1e-5);
    assert.equal(pivot11.rotation.x, 0);
    assert.equal(ring00.visible, false);

    // Animated press (0,0) flipping (0,0), (0,1), (1,0) simultaneously from 1 -> 0
    renderer.applySnapshot(sSolved, 200);
    assert.equal(ring00.visible, true, "pressed indicator ring should illuminate");
    renderer.update(0.1);
    assert.ok(
      pivot00.rotation.x > Math.PI + 0.05 && pivot00.rotation.x < Math.PI * 2 - 0.05,
      "pressed tile (0,0) should be mid-180° flip",
    );
    assert.ok(
      pivot01.rotation.x > Math.PI + 0.05 && pivot01.rotation.x < Math.PI * 2 - 0.05,
      "flipped neighbor (0,1) should flip simultaneously",
    );
    assert.ok(
      pivot10.rotation.x > Math.PI + 0.05 && pivot10.rotation.x < Math.PI * 2 - 0.05,
      "flipped neighbor (1,0) should flip simultaneously",
    );
    assert.equal(pivot11.rotation.x, 0, "unflipped tile (1,1) stays stationary");

    renderer.update(0.2);
    assert.equal(pivot00.rotation.x, 0, "flipped tile settles on OFF face (0 rad)");

    // Check solved emerald rim is visible when solved === true
    const solvedRim = staticGroup.children[2] as THREE.Mesh;
    assert.equal(solvedRim.visible, true);

    // Scrub backward with animateMs <= 0 resets solved rim & tile emissive and snaps cleanly
    renderer.applySnapshot(s0, 0);
    assert.equal(solvedRim.visible, false);
    assert.equal(ring00.visible, false);
    assert.ok(Math.abs(pivot00.rotation.x - Math.PI) < 1e-5);
    const offPlate00 = pivot00.children[1] as THREE.Mesh;
    assert.equal((offPlate00.material as THREE.MeshStandardMaterial).emissiveIntensity, 0);

    renderer.dispose();
  });

  it("animates parabolic jump arcs and capture fade in pegs, and resets solved/deadlock on backward scrub", () => {
    const renderer = createSceneRenderer("pegs");
    const scene = new THREE.Scene();
    const sInit = makePegs5x5CrossInitial();
    const sSolved = makePegs5x5SolvedJump();
    const sDeadlock = makePegs5x5Deadlock();

    renderer.init(scene, sInit);
    const root = scene.children.find(
      (ch) => ch instanceof THREE.Group && ch.children.length === 2,
    ) as THREE.Group;
    const staticGroup = root.children[0] as THREE.Group;
    const marblesGroup = root.children[1] as THREE.Group;

    // Cross 5x5 has 21 playable cells (4 corners are void), so staticGroup must NOT include 25 full cells.
    // Victory halo is the last child of staticGroup.
    const victoryHalo = staticGroup.children[staticGroup.children.length - 1] as THREE.Mesh;
    assert.equal(victoryHalo.visible, false);
    assert.equal(marblesGroup.children.length, 2);

    // Animated jump from [1,2] over [2,2] to [3,2] (reaching solved!)
    renderer.applySnapshot(sSolved, 200);
    assert.equal(marblesGroup.children.length, 2); // jumper + transient captured marble
    const jumper = marblesGroup.children[0] as THREE.Mesh;
    const captured = marblesGroup.children[1] as THREE.Mesh;
    const restY = jumper.position.y;

    renderer.update(0.1);
    assert.ok(jumper.position.y > restY + 0.5, "jumping marble should follow parabolic arc above board");
    assert.ok(captured.scale.x < 1.0, "captured marble should shrink during jump");
    assert.ok(
      (captured.material as THREE.MeshPhysicalMaterial).opacity < 1.0,
      "captured marble should fade during jump",
    );

    renderer.update(0.2);
    assert.ok(Math.abs(jumper.position.y - restY) < 1e-5, "jumper should rest in hole after arc");
    assert.equal(captured.visible, false, "captured marble should vanish after jump");
    assert.equal(victoryHalo.visible, true, "victory halo should appear on solved target marble");

    // Pulse victory halo in XZ plane uniformly (scale.x === scale.z, scale.y === 1)
    renderer.update(0.15);
    assert.equal(victoryHalo.scale.x, victoryHalo.scale.z, "victory halo must scale uniformly in XZ");
    assert.equal(victoryHalo.scale.y, 1, "victory halo must keep Y thickness unstretched");

    // Transition to deadlock -> verify crimson rim highlight and halo scale reset
    renderer.applySnapshot(sDeadlock, 0);
    assert.equal(victoryHalo.visible, false);
    assert.deepEqual(
      [victoryHalo.scale.x, victoryHalo.scale.y, victoryHalo.scale.z],
      [1, 1, 1],
      "hiding victory halo must reset scale to (1, 1, 1)",
    );
    const rimMesh = staticGroup.children.find(
      (ch) =>
        ch instanceof THREE.Mesh &&
        ch !== victoryHalo &&
        (ch.material as THREE.MeshStandardMaterial).emissive?.getHex() === 0xdc2626,
    ) as THREE.Mesh | undefined;
    assert.ok(rimMesh, "deadlock should highlight perimeter rim in crimson");

    // Backward scrub from deadlock back to initial active snapshot resets crimson rim & halo scale completely
    renderer.applySnapshot(sInit, 0);
    assert.equal(victoryHalo.visible, false);
    assert.deepEqual(
      [victoryHalo.scale.x, victoryHalo.scale.y, victoryHalo.scale.z],
      [1, 1, 1],
    );
    assert.equal(
      (rimMesh.material as THREE.MeshStandardMaterial).emissiveIntensity,
      0,
      "backward scrub from deadlock must reset rim emissiveIntensity to 0",
    );
    assert.equal((rimMesh.material as THREE.MeshStandardMaterial).emissive.getHex(), 0x000000);

    renderer.dispose();
  });

  it("computes distinct cross-level layout signatures across clues, rules, variants, and targets", () => {
    const pSmall = makePatternSmall();
    const pDiffClue = makePatternSmall();
    (pDiffClue.state.row_clues as number[][])[0] = [2];
    assert.notEqual(
      buildPatternSignature(pSmall.state as never),
      buildPatternSignature(pDiffClue.state as never),
    );
    assert.notEqual(
      buildPatternSignature(pSmall.state as never),
      buildPatternSignature(makePatternLarge15().state as never),
    );

    const f4 = makeFlipInitial4x4();
    const f4Custom = makeFlipInitial4x4();
    f4Custom.state.rule_type = "neighborhood";
    f4Custom.state.offsets = [[0, 0], [1, 1]];
    assert.notEqual(
      buildFlipSignature(f4.state as never),
      buildFlipSignature(f4Custom.state as never),
    );
    assert.notEqual(
      buildFlipSignature(f4.state as never),
      buildFlipSignature(makeFlipLarge6x6PerCell().state as never),
    );

    const g5 = makePegs5x5CrossInitial();
    const g5OtherTarget = makePegs5x5CrossInitial();
    g5OtherTarget.state.target = [2, 2];
    assert.notEqual(
      buildPegsSignature(g5.state as never),
      buildPegsSignature(g5OtherTarget.state as never),
    );
    assert.notEqual(
      buildPegsSignature(g5.state as never),
      buildPegsSignature(makePegs7x7English().state as never),
    );
  });

  it("handles animateMs<=0 instant step snaps, multi-move pegs jumps, and cross-level rebuilds cleanly", () => {
    // 1. pattern: animateMs=0 instant snap + cross-level 5x5 -> 15x15 rebuild
    const pRenderer = createSceneRenderer("pattern");
    const pScene = new THREE.Scene();
    pRenderer.init(pScene, makePatternSmall());
    pRenderer.applySnapshot(makePatternStepFill(false), 0);
    const pRoot = pScene.children.find(
      (ch) => ch instanceof THREE.Group && ch.children.length === 3,
    ) as THREE.Group;
    const pCells = pRoot.children[2] as THREE.Group;
    const pVoxel00 = pCells.children[0] as THREE.Mesh;
    assert.equal(pVoxel00.visible, true);
    assert.equal(pVoxel00.scale.y, 1);
    pRenderer.applySnapshot(makePatternLarge15(), 180);
    pRenderer.update(0.1);
    pRenderer.dispose();

    // 2. flip: animateMs=0 instant press snap + cross-level 4x4 cross -> 6x6 per_cell rebuild
    const fRenderer = createSceneRenderer("flip");
    const fScene = new THREE.Scene();
    fRenderer.init(fScene, makeFlipInitial4x4());
    fRenderer.applySnapshot(makeFlipPress(false), 0);
    const fRoot = fScene.children.find(
      (ch) => ch instanceof THREE.Group && ch.children.length === 2,
    ) as THREE.Group;
    const fTiles = fRoot.children[1] as THREE.Group;
    const fPivot00 = fTiles.children[1] as THREE.Group;
    assert.equal(fPivot00.rotation.x, 0, "animateMs<=0 should snap flip rotation immediately");
    fRenderer.applySnapshot(makeFlipLarge6x6PerCell(), 180);
    fRenderer.update(0.1);
    fRenderer.dispose();

    // 3. pegs: multi-move anim_hint.moves (2 sequential jumps) + animateMs<=0 instant snap + cross-level 5x5 -> 7x7 rebuild
    const gRenderer = createSceneRenderer("pegs");
    const gScene = new THREE.Scene();
    const gStart: Snapshot = {
      schema_version: 1,
      game_id: "pegs",
      state: {
        rows: 5,
        cols: 5,
        variant: "cross_5x5",
        grid: [
          ["void", "empty", "empty", "empty", "void"],
          ["empty", "peg", "peg", "empty", "empty"],
          ["empty", "empty", "empty", "empty", "empty"],
          ["empty", "empty", "peg", "empty", "empty"],
          ["void", "empty", "empty", "empty", "void"],
        ],
        target: [3, 3],
      },
      meta: { peg_count: 3, initial_peg_count: 3, hole_count: 21, legal_move_count: 2, total_steps: 0, solved: false, deadlock: false },
      anim_hint: { type: "idle" },
    };
    const gMultiJump: Snapshot = {
      schema_version: 1,
      game_id: "pegs",
      state: {
        rows: 5,
        cols: 5,
        variant: "cross_5x5",
        grid: [
          ["void", "empty", "empty", "empty", "void"],
          ["empty", "empty", "empty", "empty", "empty"],
          ["empty", "empty", "empty", "empty", "empty"],
          ["empty", "empty", "empty", "peg", "empty"],
          ["void", "empty", "empty", "empty", "void"],
        ],
        target: [3, 3],
      },
      meta: { peg_count: 1, initial_peg_count: 3, hole_count: 21, legal_move_count: 0, total_steps: 2, solved: true, deadlock: false },
      anim_hint: {
        type: "jump",
        moves: [
          { from: [1, 1], over: [1, 2], to: [1, 3], dir: "R" },
          { from: [1, 3], over: [2, 3], to: [3, 3], dir: "D" },
        ],
      },
    };
    // Make gStart have peg at [2,3] instead of [3,2] so 2-jump chain [1,1]->[1,3]->[3,3] is valid!
    (gStart.state.grid as string[][])[2][3] = "peg";
    (gStart.state.grid as string[][])[3][2] = "empty";

    gRenderer.init(gScene, gStart);
    gRenderer.applySnapshot(gMultiJump, 200);
    gRenderer.update(0.05); // in first sub-jump [1,1]->[1,3]
    gRenderer.update(0.10); // in second sub-jump [1,3]->[3,3]
    gRenderer.update(0.10); // settled at [3,3]
    gRenderer.applySnapshot(gMultiJump, 0); // instant snap
    gRenderer.applySnapshot(makePegs7x7English(), 180); // cross-level rebuild
    gRenderer.update(0.1);
    gRenderer.dispose();
  });
});
