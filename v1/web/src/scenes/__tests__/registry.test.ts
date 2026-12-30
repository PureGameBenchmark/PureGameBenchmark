import { describe, it } from "node:test";
import assert from "node:assert/strict";
import * as THREE from "three";
import {
  createSceneRenderer,
  hasSceneRenderer,
  listRegisteredScenes,
} from "../registry.ts";
import { buildSudokuBoardSignature } from "../sudoku.ts";
import { buildMinesweeperBoardSignature } from "../minesweeper.ts";
import { buildFreeCellSignature } from "../freecell.ts";
import { buildKlotskiSignature } from "../klotski.ts";
import { buildTangramSignature } from "../tangram.ts";
import type { Snapshot } from "../../types.ts";

const EXPECTED_8_SCENES = [
  "bridge_lab",
  "cube",
  "freecell",
  "klotski",
  "minesweeper",
  "sokoban",
  "sudoku",
  "tangram",
];

function makeSampleSnapshots(): Record<string, Snapshot[]> {
  const emptyRow = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  const givens = Array.from({ length: 9 }, (_, r) =>
    r === 0 ? [5, 3, 0, 0, 7, 0, 0, 0, 0] : [...emptyRow],
  );
  const board = givens.map((row) => [...row]);
  board[0][2] = 4;

  return {
    sudoku: [
      {
        schema_version: 1,
        game_id: "sudoku",
        state: { givens, board: givens, conflicts: [] },
        meta: { filled: 3, empty: 78, total_steps: 0, solved: false },
        anim_hint: { type: "idle" },
      },
      {
        schema_version: 1,
        game_id: "sudoku",
        state: { givens, board, conflicts: [[0, 0], [0, 2]] },
        meta: { filled: 4, empty: 77, total_steps: 1, solved: false },
        anim_hint: { type: "set_cells", cells: [{ r: 0, c: 2, v: 4, prev: 0 }] },
      },
    ],
    minesweeper: [
      {
        schema_version: 1,
        game_id: "minesweeper",
        state: {
          rows: 8,
          cols: 8,
          mine_count: 10,
          visible: Array.from({ length: 8 }, (_, r) =>
            Array.from({ length: 8 }, (_, c) => (r === 0 && c === 0 ? 0 : null)),
          ),
          flags: [[0, 2]],
          hit_mine: null,
        },
        meta: { revealed_count: 1, safe_total: 54, flags_count: 1, total_steps: 1, solved: false, failed: false },
        anim_hint: { type: "flag", cells: [[0, 2]] },
      },
      {
        schema_version: 1,
        game_id: "minesweeper",
        state: {
          rows: 16,
          cols: 16,
          mine_count: 45,
          visible: Array.from({ length: 16 }, () => Array.from({ length: 16 }, () => null)),
          flags: [],
          hit_mine: [2, 3],
          mines: [[2, 3], [4, 5]],
        },
        meta: { revealed_count: 0, safe_total: 211, flags_count: 0, total_steps: 1, solved: false, failed: true },
        anim_hint: { type: "explode", hit_mine: [2, 3], revealed: [] },
      },
    ],
    freecell: [
      {
        schema_version: 1,
        game_id: "freecell",
        state: {
          max_rank: 6,
          freecells: [null, null, null, null],
          foundations: [[], [], [], []],
          columns: [["AS", "2H"], ["3C"], [], [], [], [], [], []],
        },
        meta: { foundation_count: 0, total_cards: 24, total_steps: 0, solved: false },
        anim_hint: { type: "idle" },
      },
      {
        schema_version: 1,
        game_id: "freecell",
        state: {
          max_rank: 6,
          freecells: ["2H", null, null, null],
          foundations: [["AS"], [], [], []],
          columns: [[], ["3C"], [], [], [], [], [], []],
        },
        meta: { foundation_count: 1, total_cards: 24, total_steps: 2, solved: false },
        anim_hint: { type: "move_cards", cards: ["AS"], src: "C0", dst: "H0" },
      },
    ],
    klotski: [
      {
        schema_version: 1,
        game_id: "klotski",
        state: {
          rows: 5,
          cols: 4,
          exit: [3, 1],
          pieces: [
            { id: "C", r: 0, c: 1, h: 2, w: 2, kind: "caocao" },
            { id: "I", r: 4, c: 0, h: 1, w: 1, kind: "soldier" },
          ],
        },
        meta: { total_steps: 0, solved: false },
        anim_hint: { type: "idle" },
      },
      {
        schema_version: 1,
        game_id: "klotski",
        state: {
          rows: 5,
          cols: 4,
          exit: [3, 1],
          pieces: [
            { id: "C", r: 3, c: 1, h: 2, w: 2, kind: "caocao" },
            { id: "I", r: 4, c: 0, h: 1, w: 1, kind: "soldier" },
          ],
        },
        meta: { total_steps: 1, solved: true },
        anim_hint: { type: "slide", piece: "C", dir: "D", from: [2, 1], to: [3, 1] },
      },
    ],
    tangram: [
      {
        schema_version: 1,
        game_id: "tangram",
        state: {
          target_xy: [[0, 0], [4, 0], [4, 4], [0, 4]],
          required_pieces: ["LT1", "SQ"],
          placed: [
            {
              id: "SQ",
              angle: 0,
              flipped: false,
              vertices_xy: [[0, 0], [2, 0], [2, 2], [0, 2]],
              overlaps: false,
              out_of_bounds: false,
            },
          ],
        },
        meta: { placed_count: 1, required_count: 2, total_steps: 1, solved: false, failed: false },
        anim_hint: { type: "place", pieces: ["SQ"] },
      },
      {
        schema_version: 1,
        game_id: "tangram",
        state: {
          target_xy: [[0, 0], [6, 0], [6, 6], [0, 6]],
          required_pieces: ["LT1", "SQ", "PL"],
          placed: [
            {
              id: "SQ",
              angle: 45,
              flipped: false,
              vertices_xy: [[0, 0], [2, 0], [2, 2], [0, 2]],
              overlaps: true,
              out_of_bounds: true,
            },
          ],
        },
        meta: { placed_count: 1, required_count: 3, total_steps: 2, solved: false, failed: false },
        anim_hint: { type: "submit_fail", submits_used: 1 },
      },
    ],
  };
}

describe("3D Scene Registry (v0.2 8 games)", () => {
  it("registers all 8 v0.2 game scene renderers in registry.ts", () => {
    const registered = listRegisteredScenes();
    for (const id of EXPECTED_8_SCENES) {
      assert.equal(hasSceneRenderer(id), true, `Missing scene renderer for ${id}`);
      assert.ok(registered.includes(id), `Expected ${id} in listRegisteredScenes()`);
    }
  });

  it("initializes, applies snapshots, scales dynamic camera presets, updates, and disposes cleanly", () => {
    const samples = makeSampleSnapshots();
    for (const [gameId, snaps] of Object.entries(samples)) {
      const renderer = createSceneRenderer(gameId);
      const scene = new THREE.Scene();

      renderer.init(scene, snaps[0]);
      const p0 = renderer.getCameraPreset?.(snaps[0]);
      assert.ok(p0 && p0.position.length === 3);

      renderer.applySnapshot(snaps[1], 160);
      const p1 = renderer.getCameraPreset?.(snaps[1]);
      assert.ok(p1 && p1.position.length === 3);

      if (gameId === "minesweeper" || gameId === "tangram") {
        assert.ok(
          p1.position[1] > p0.position[1],
          `${gameId} camera height should scale up for larger boards`,
        );
      }

      renderer.update(0.05);
      renderer.update(0.2);
      renderer.dispose();
    }
  });

  it("computes distinct cross-level layout signatures for all 5 new scenes", () => {
    const snaps = makeSampleSnapshots();
    assert.notEqual(
      buildSudokuBoardSignature(snaps.sudoku[0].state as never),
      buildSudokuBoardSignature({
        givens: Array.from({ length: 9 }, () => [1, 0, 0, 0, 0, 0, 0, 0, 0]),
      } as never),
    );
    assert.notEqual(
      buildMinesweeperBoardSignature(snaps.minesweeper[0].state as never),
      buildMinesweeperBoardSignature(snaps.minesweeper[1].state as never),
    );
    assert.notEqual(
      buildFreeCellSignature(snaps.freecell[0].state as never),
      buildFreeCellSignature({ max_rank: 13, columns: [] } as never),
    );
    assert.notEqual(
      buildKlotskiSignature(snaps.klotski[0].state as never),
      buildKlotskiSignature({
        rows: 5,
        cols: 4,
        pieces: [{ id: "C", h: 2, w: 2, kind: "caocao" }],
      } as never),
    );
    assert.notEqual(
      buildTangramSignature(snaps.tangram[0].state as never),
      buildTangramSignature(snaps.tangram[1].state as never),
    );
  });
});
