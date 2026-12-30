import { describe, it } from "node:test";
import assert from "node:assert/strict";
import * as THREE from "three";
import {
  createSceneRenderer,
  hasSceneRenderer,
  listRegisteredScenes,
} from "../registry.ts";
import { buildBlackBoxSignature } from "../blackbox.ts";
import { buildBridgesSignature } from "../bridges.ts";
import { buildLoopySignature } from "../loopy.ts";
import { buildDominosaSignature } from "../dominosa.ts";
import { buildGuessSignature } from "../guess.ts";
import { withTruthOverlay } from "../../pages/ParallelReplayPage.ts";
import type { Snapshot } from "../../types.ts";

const EXPECTED_13_SCENES = [
  "blackbox",
  "bridge_lab",
  "bridges",
  "cube",
  "dominosa",
  "freecell",
  "guess",
  "klotski",
  "loopy",
  "minesweeper",
  "sokoban",
  "sudoku",
  "tangram",
];

function makePhase3Samples(): Record<string, [Snapshot, Snapshot]> {
  return {
    blackbox: [
      {
        schema_version: 1,
        game_id: "blackbox",
        state: {
          rows: 5,
          cols: 5,
          atom_count: 3,
          max_rays: 20,
          rays_used: 2,
          guesses: [[1, 2]],
          submitted_atoms: null,
          rays: [
            { port: "T0", result: "EXIT:B0", exit_port: "B0", detour_id: 1 },
            { port: "L1", result: "HIT", exit_port: null, detour_id: null },
          ],
          ports: {
            T0: { outcome: "EXIT:B0", label: "1", detour_id: 1, exit_port: "B0" },
            B0: { outcome: "EXIT:T0", label: "1", detour_id: 1, exit_port: "T0" },
            L1: { outcome: "HIT", label: "H", detour_id: null, exit_port: null },
          },
        },
        meta: { rays_used: 2, max_rays: 20, guesses_count: 1, total_steps: 3, solved: false, failed: false, exact_match: null },
        anim_hint: { type: "fire", port: "L1", result: "HIT" },
      },
      {
        schema_version: 1,
        game_id: "blackbox",
        state: {
          rows: 8,
          cols: 8,
          atom_count: 5,
          max_rays: 24,
          rays_used: 3,
          guesses: [[1, 2], [4, 3]],
          submitted_atoms: [[1, 2], [1, 3], [4, 3], [5, 5], [6, 1]],
          rays: [
            { port: "T0", result: "EXIT:B0", exit_port: "B0", detour_id: 1 },
            { port: "B2", result: "REFLECT", exit_port: null, detour_id: null },
            { port: "L1", result: "HIT", exit_port: null, detour_id: null },
          ],
          ports: {
            T0: { outcome: "EXIT:B0", label: "1", detour_id: 1, exit_port: "B0" },
            B0: { outcome: "EXIT:T0", label: "1", detour_id: 1, exit_port: "T0" },
            B2: { outcome: "REFLECT", label: "R", detour_id: null, exit_port: null },
            L1: { outcome: "HIT", label: "H", detour_id: null, exit_port: null },
          },
          atoms: [[1, 2], [1, 3], [4, 3], [5, 5], [6, 1]],
          ray_paths: [
            {
              port: "T0",
              result: "EXIT:B0",
              exit_port: "B0",
              detour_id: 1,
              path: [[-1, 0], [0, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0], [6, 0], [7, 0], [8, 0]],
            },
            {
              port: "B2",
              result: "REFLECT",
              exit_port: null,
              detour_id: null,
              path: [[8, 2]],
            },
            {
              port: "L1",
              result: "HIT",
              exit_port: null,
              detour_id: null,
              path: [[1, -1], [1, 0], [1, 1], [1, 2]],
            },
          ],
        },
        meta: { rays_used: 3, max_rays: 24, guesses_count: 2, total_steps: 4, solved: true, failed: false, exact_match: true },
        anim_hint: { type: "submit_pass", exact_match: true },
      },
    ],
    bridges: [
      {
        schema_version: 1,
        game_id: "bridges",
        state: {
          rows: 7,
          cols: 7,
          islands: [
            { id: 0, r: 1, c: 0, target: 3, current: 2, component: 0 },
            { id: 1, r: 1, c: 3, target: 2, current: 2, component: 0 },
            { id: 2, r: 4, c: 0, target: 1, current: 0, component: 1 },
          ],
          bridges: [{ r1: 1, c1: 0, r2: 1, c2: 3, count: 2 }],
        },
        meta: { satisfied: 1, total_islands: 3, components: 2, total_steps: 1, solved: false },
        anim_hint: { type: "set_bridge", r1: 1, c1: 0, r2: 1, c2: 3, count: 2, prev_count: 0 },
      },
      {
        schema_version: 1,
        game_id: "bridges",
        state: {
          rows: 11,
          cols: 11,
          islands: [
            { id: 0, r: 1, c: 0, target: 3, current: 3, component: 0 },
            { id: 1, r: 1, c: 3, target: 2, current: 2, component: 0 },
            { id: 2, r: 4, c: 0, target: 1, current: 1, component: 0 },
          ],
          bridges: [
            { r1: 1, c1: 0, r2: 1, c2: 3, count: 2 },
            { r1: 1, c1: 0, r2: 4, c2: 0, count: 1 },
          ],
        },
        meta: { satisfied: 3, total_islands: 3, components: 1, total_steps: 2, solved: true },
        anim_hint: { type: "set_bridge", r1: 1, c1: 0, r2: 4, c2: 0, count: 1, prev_count: 0 },
      },
    ],
    loopy: [
      {
        schema_version: 1,
        game_id: "loopy",
        state: {
          rows: 5,
          cols: 5,
          clues: [
            [3, 1, null, 2, 1],
            [null, 2, null, null, 3],
            [2, null, 1, null, null],
            [null, null, null, 2, null],
            [3, null, 2, null, 3],
          ],
          h_edges: Array.from({ length: 6 }, (_, r) =>
            Array.from({ length: 5 }, (_, c) => (r === 0 && c === 0 ? "on" : "clear")),
          ),
          v_edges: Array.from({ length: 5 }, (_, r) =>
            Array.from({ length: 6 }, (_, c) => (r === 0 && c === 0 ? "off" : "clear")),
          ),
          invalid_vertices: [[0, 0]],
          invalid_cells: [[0, 1]],
        },
        meta: { on_count: 1, clued_satisfied: 0, clued_total: 10, total_steps: 2, solved: false },
        anim_hint: { type: "set_edge", edge_type: "h", r: 0, c: 0, state: "on", prev_state: "clear" },
      },
      {
        schema_version: 1,
        game_id: "loopy",
        state: {
          rows: 9,
          cols: 9,
          clues: Array.from({ length: 9 }, () => Array.from({ length: 9 }, () => null)),
          h_edges: Array.from({ length: 10 }, (_, r) =>
            Array.from({ length: 9 }, () => (r === 0 || r === 9 ? "on" : "clear")),
          ),
          v_edges: Array.from({ length: 9 }, () =>
            Array.from({ length: 10 }, (_, c) => (c === 0 || c === 9 ? "on" : "clear")),
          ),
          invalid_vertices: [],
          invalid_cells: [],
        },
        meta: { on_count: 36, clued_satisfied: 0, clued_total: 0, total_steps: 10, solved: true },
        anim_hint: { type: "set_edge", edge_type: "v", r: 8, c: 9, state: "on", prev_state: "clear" },
      },
    ],
    dominosa: [
      {
        schema_version: 1,
        game_id: "dominosa",
        state: {
          rows: 4,
          cols: 5,
          max_pip: 3,
          grid: [
            [1, 2, 0, 0, 3],
            [2, 1, 1, 3, 3],
            [0, 2, 2, 1, 0],
            [0, 3, 2, 3, 1],
          ],
          dominoes: [
            { r1: 0, c1: 0, r2: 0, c2: 1, pair: [1, 2], duplicate: true },
            { r1: 1, c1: 0, r2: 1, c2: 1, pair: [1, 2], duplicate: true },
          ],
          duplicate_pairs: [[1, 2]],
        },
        meta: { placed_count: 2, total_dominoes: 10, total_steps: 2, solved: false },
        anim_hint: { type: "place_domino", r1: 1, c1: 0, r2: 1, c2: 1, pair: [1, 2], duplicate: true },
      },
      {
        schema_version: 1,
        game_id: "dominosa",
        state: {
          rows: 7,
          cols: 8,
          max_pip: 6,
          grid: Array.from({ length: 7 }, (_, r) =>
            Array.from({ length: 8 }, (_, c) => (r + c) % 7),
          ),
          dominoes: [
            { r1: 0, c1: 0, r2: 0, c2: 1, pair: [0, 1], duplicate: false },
            { r1: 1, c1: 0, r2: 2, c2: 0, pair: [1, 2], duplicate: false },
          ],
          duplicate_pairs: [],
        },
        meta: { placed_count: 2, total_dominoes: 28, total_steps: 2, solved: false },
        anim_hint: { type: "place_domino", r1: 1, c1: 0, r2: 2, c2: 0, pair: [1, 2], duplicate: false },
      },
    ],
    guess: [
      {
        schema_version: 1,
        game_id: "guess",
        state: {
          length: 4,
          colors: ["R", "G", "B", "Y", "O", "P"],
          allow_duplicates: false,
          max_guesses: 10,
          history: [{ row: 1, code: ["R", "G", "B", "Y"], black: 1, white: 2 }],
        },
        meta: { guesses_used: 1, remaining_guesses: 9, total_steps: 1, solved: false, failed: false },
        anim_hint: { type: "guess", row: 1, code: ["R", "G", "B", "Y"], black: 1, white: 2, solved: false, failed: false },
      },
      {
        schema_version: 1,
        game_id: "guess",
        state: {
          length: 6,
          colors: ["R", "G", "B", "Y", "O", "P", "C", "W"],
          allow_duplicates: true,
          max_guesses: 10,
          history: [
            { row: 1, code: ["R", "G", "B", "Y", "C", "W"], black: 2, white: 1 },
            { row: 2, code: ["Y", "B", "R", "G", "O", "P"], black: 6, white: 0 },
          ],
          secret_code: ["Y", "B", "R", "G", "O", "P"],
        },
        meta: { guesses_used: 2, remaining_guesses: 8, total_steps: 2, solved: true, failed: false },
        anim_hint: { type: "guess", row: 2, code: ["Y", "B", "R", "G", "O", "P"], black: 6, white: 0, solved: true, failed: false },
      },
    ],
  };
}

describe("Phase 3 3D Scene Registry (13 games)", () => {
  it("registers all 13 game scene renderers in registry.ts", () => {
    const registered = listRegisteredScenes();
    for (const id of EXPECTED_13_SCENES) {
      assert.equal(hasSceneRenderer(id), true, `Missing scene renderer for ${id}`);
      assert.ok(registered.includes(id), `Expected ${id} in listRegisteredScenes()`);
    }
  });

  it("initializes, scales cameras, animates, resets on animateMs<=0, and disposes cleanly for all 5 Phase 3 scenes", () => {
    const samples = makePhase3Samples();
    for (const [gameId, [s0, s1]] of Object.entries(samples)) {
      const renderer = createSceneRenderer(gameId);
      const scene = new THREE.Scene();

      renderer.init(scene, s0);
      const p0 = renderer.getCameraPreset?.(s0);
      assert.ok(p0 && p0.position.length === 3);

      renderer.applySnapshot(s1, 180);
      const p1 = renderer.getCameraPreset?.(s1);
      assert.ok(p1 && p1.position.length === 3);

      // Larger hard-tier boards should pull camera back/up compared to easy-tier boards
      if (gameId !== "guess") {
        assert.ok(
          p1.position[1] > p0.position[1],
          `${gameId} camera height should scale up for larger boards`,
        );
      } else {
        assert.ok(p1.position[1] >= p0.position[1]);
      }

      renderer.update(0.05);
      renderer.update(0.25);

      // Cross-level instant reset when switching back with animateMs=0
      renderer.applySnapshot(s0, 0);
      renderer.update(0.05);
      renderer.dispose();
    }
  });

  it("never renders secret atoms or internal ray paths on unrevealed blackbox, and renders truth selectively when revealed", () => {
    const [unrevealed, revealed] = makePhase3Samples().blackbox;
    const renderer = createSceneRenderer("blackbox");
    const scene = new THREE.Scene();

    renderer.init(scene, unrevealed);
    const root = scene.children.find((ch) => ch instanceof THREE.Group && ch.children.length === 5) as THREE.Group;
    assert.ok(root, "expected BlackBox root group");
    // Child order in blackbox.ts: staticGroup(0), portsGroup(1), guessesGroup(2), secretGroup(3), raysGroup(4)
    const secretGroup = root.children[3];
    const raysGroup = root.children[4];
    assert.equal(secretGroup.children.length, 0, "unrevealed blackbox must have 0 secret atoms");
    assert.equal(raysGroup.children.length, 0, "unrevealed blackbox must draw 0 internal ray paths");

    // Truth overlay with atoms ONLY (no ray_paths) must show atoms and STILL draw 0 fake internal ray paths
    const atomsOnly = withTruthOverlay(unrevealed, { atoms: [[1, 2], [2, 3]] }, true);
    renderer.applySnapshot(atomsOnly, 0);
    assert.equal(secretGroup.children.length, 2, "atoms-only overlay should render 2 secret atoms");
    assert.equal(raysGroup.children.length, 0, "atoms-only overlay must NOT invent fake internal ray paths");

    // Full revealed snapshot (with atoms + ray_paths) renders both atoms and laser tubes
    renderer.applySnapshot(revealed, 160);
    assert.equal(secretGroup.children.length, 5);
    assert.equal(raysGroup.children.length, 3);
    renderer.update(0.2);
    renderer.dispose();
  });

  it("keeps guess secret chamber veiled until secret_code is revealed", () => {
    const [unrevealed, revealed] = makePhase3Samples().guess;
    const renderer = createSceneRenderer("guess");
    const scene = new THREE.Scene();

    renderer.init(scene, unrevealed);
    const root = scene.children.find((ch) => ch instanceof THREE.Group && ch.children.length === 1) as THREE.Group;
    const rackPivot = root.children[0] as THREE.Group;
    // Child order in guess.ts: staticGroup(0), rowsGroup(1), secretPegsGroup(2)
    const secretPegsGroup = rackPivot.children[2];
    assert.equal(secretPegsGroup.children.length, 0, "unrevealed guess must render 0 secret pegs");

    renderer.applySnapshot(revealed, 0);
    assert.equal(secretPegsGroup.children.length, 6, "revealed guess must render all 6 secret pegs");
    renderer.update(0.1);
    renderer.dispose();
  });

  it("computes distinct cross-level layout signatures for all 5 Phase 3 scenes", () => {
    const snaps = makePhase3Samples();
    assert.notEqual(
      buildBlackBoxSignature(snaps.blackbox[0].state as never),
      buildBlackBoxSignature(snaps.blackbox[1].state as never),
    );
    assert.notEqual(
      buildBridgesSignature(snaps.bridges[0].state as never),
      buildBridgesSignature(snaps.bridges[1].state as never),
    );
    assert.notEqual(
      buildLoopySignature(snaps.loopy[0].state as never),
      buildLoopySignature(snaps.loopy[1].state as never),
    );
    assert.notEqual(
      buildDominosaSignature(snaps.dominosa[0].state as never),
      buildDominosaSignature(snaps.dominosa[1].state as never),
    );
    assert.notEqual(
      buildGuessSignature(snaps.guess[0].state as never),
      buildGuessSignature(snaps.guess[1].state as never),
    );
  });

  it("extends withTruthOverlay cleanly for blackbox, guess, and minesweeper", () => {
    const samples = makePhase3Samples();

    // 1. blackbox: revealTruth=false keeps state untouched
    const bbRaw = samples.blackbox[0];
    assert.equal(
      withTruthOverlay(bbRaw, { atoms: [[0, 0]] }, false),
      bbRaw,
    );

    // 2. blackbox: atoms only -> adds atoms, omits ray_paths
    const bbAtomsOnly = withTruthOverlay(bbRaw, { atoms: [[1, 2], [3, 4]] }, true);
    assert.deepEqual(bbAtomsOnly.state.atoms, [[1, 2], [3, 4]]);
    assert.equal(bbAtomsOnly.state.ray_paths, undefined);
    assert.equal(bbRaw.state.atoms, undefined);

    // 3. blackbox: atoms + ray_paths -> overlays both
    const fakePaths = [{ port: "T0", result: "HIT", exit_port: null, detour_id: null, path: [[-1, 0], [0, 0]] }];
    const bbBoth = withTruthOverlay(bbRaw, { atoms: [[0, 0]], ray_paths: fakePaths }, true);
    assert.deepEqual(bbBoth.state.atoms, [[0, 0]]);
    assert.deepEqual(bbBoth.state.ray_paths, fakePaths);

    // 4. guess: secret_code overlay only when revealTruth=true
    const guessRaw = samples.guess[0];
    assert.equal(
      withTruthOverlay(guessRaw, { secret_code: ["R", "G", "B", "Y"] }, false),
      guessRaw,
    );
    const guessShown = withTruthOverlay(guessRaw, { secret_code: ["P", "O", "Y", "B"] }, true);
    assert.deepEqual(guessShown.state.secret_code, ["P", "O", "Y", "B"]);
    assert.equal(guessRaw.state.secret_code, undefined);

    // 5. minesweeper: keeps working verbatim
    const msRaw: Snapshot = {
      schema_version: 1,
      game_id: "minesweeper",
      state: { rows: 8, cols: 8, mine_count: 10, visible: [], flags: [], hit_mine: null },
    };
    const msShown = withTruthOverlay(msRaw, { mines: [[1, 1], [2, 2]] }, true);
    assert.deepEqual(msShown.state.mines, [[1, 1], [2, 2]]);
  });

  it("scales loopy errRing uniformly in XZ and resets loopy/guess materials on backward scrub", () => {
    const samples = makePhase3Samples();

    // 1. Loopy: errRing XZ scale + hide scale reset + tubeMat.emissiveIntensity reset
    const loopyInvalid = samples.loopy[0];
    const loopyRenderer = createSceneRenderer("loopy");
    const loopyScene = new THREE.Scene();
    loopyRenderer.init(loopyScene, loopyInvalid);

    const loopyRoot = loopyScene.children.find(
      (ch) =>
        ch instanceof THREE.Group &&
        ch.name !== "studio-lighting-rig" &&
        ch.children.length === 4,
    ) as THREE.Group;
    const edgesGroup = loopyRoot.children[2] as THREE.Group;
    const verticesGroup = loopyRoot.children[3] as THREE.Group;

    loopyRenderer.update(0.15);
    const errRings = verticesGroup.children.filter(
      (ch): ch is THREE.Mesh =>
        ch instanceof THREE.Mesh && ch.geometry instanceof THREE.TorusGeometry,
    );
    const visibleRing = errRings.find((r) => r.visible);
    assert.ok(visibleRing, "expected visible loopy errRing for invalid vertex");
    assert.equal(visibleRing.scale.x, visibleRing.scale.z);
    assert.equal(visibleRing.scale.y, 1);

    const loopySolved: Snapshot = {
      ...loopyInvalid,
      state: { ...loopyInvalid.state, invalid_vertices: [], invalid_cells: [] },
      meta: { ...loopyInvalid.meta, solved: true },
    };
    loopyRenderer.applySnapshot(loopySolved, 0);
    for (const ring of errRings) {
      assert.equal(ring.visible, false);
      assert.deepEqual([ring.scale.x, ring.scale.y, ring.scale.z], [1, 1, 1]);
    }
    loopyRenderer.update(0.37);

    const loopyActive: Snapshot = {
      ...loopySolved,
      meta: { ...loopyInvalid.meta, solved: false },
    };
    loopyRenderer.applySnapshot(loopyActive, 0);
    const edgeTubes = edgesGroup.children.filter(
      (ch): ch is THREE.Mesh => ch instanceof THREE.Mesh,
    );
    assert.ok(edgeTubes.length > 0);
    for (const tube of edgeTubes) {
      assert.equal(
        (tube.material as THREE.MeshStandardMaterial).emissiveIntensity,
        0.85,
      );
    }
    loopyRenderer.dispose();

    // 2. Guess: backward scrub from failed === true resets shieldMat crimson emissive
    const guessActive = samples.guess[0];
    const guessFailed: Snapshot = {
      ...guessActive,
      meta: { ...guessActive.meta, failed: true },
    };
    const guessRenderer = createSceneRenderer("guess");
    const guessScene = new THREE.Scene();
    guessRenderer.init(guessScene, guessActive);

    const guessRoot = guessScene.children.find(
      (ch) =>
        ch instanceof THREE.Group &&
        ch.name !== "studio-lighting-rig" &&
        ch.children.length === 1,
    ) as THREE.Group;
    const rackPivot = guessRoot.children[0] as THREE.Group;
    const staticGroup = rackPivot.children[0] as THREE.Group;
    const shieldGroup = staticGroup.children.find(
      (ch): ch is THREE.Group => ch instanceof THREE.Group,
    );
    assert.ok(shieldGroup, "expected Guess shieldGroup");
    const hoodMesh = shieldGroup.children[0] as THREE.Mesh;
    const shieldMat = hoodMesh.material as THREE.MeshStandardMaterial;

    guessRenderer.applySnapshot(guessFailed, 0);
    guessRenderer.update(0.25);
    assert.equal(shieldMat.emissive.getHex(), 0x991b1b);
    assert.ok(shieldMat.emissiveIntensity > 0);

    guessRenderer.applySnapshot(guessActive, 0);
    assert.equal(shieldMat.emissive.getHex(), 0x000000);
    assert.equal(shieldMat.emissiveIntensity, 0);
    guessRenderer.dispose();
  });
});
