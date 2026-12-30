import { describe, it } from "node:test";
import assert from "node:assert/strict";
import * as THREE from "three";
import "../baba_is_you.ts";
import { createSceneRenderer, hasSceneRenderer } from "../registryBase.ts";
import type { Snapshot } from "../../types.ts";

function makeBabaSnapshot(opts?: {
  rows?: number;
  cols?: number;
  stacked?: boolean;
  hint?: Record<string, unknown>;
  solved?: boolean;
}): Snapshot {
  const rows = opts?.rows ?? 7;
  const cols = opts?.cols ?? 9;
  const objects: Array<Record<string, unknown>> = [
    { kind: "word", role: "noun", name: "AGENT", r: 0, c: 0 },
    { kind: "word", role: "is", name: "IS", r: 0, c: 1 },
    { kind: "word", role: "prop", name: "YOU", r: 0, c: 2 },
    { kind: "word", role: "noun", name: "FLAG", r: 0, c: 4 },
    { kind: "word", role: "is", name: "IS", r: 0, c: 5 },
    { kind: "word", role: "prop", name: "WIN", r: 0, c: 6 },
    { kind: "entity", name: "AGENT", r: 2, c: 2 },
    { kind: "entity", name: "WALL", r: 1, c: 0 },
    { kind: "entity", name: "ROCK", r: 3, c: 3 },
    { kind: "entity", name: "KEY", r: 3, c: 4 },
    { kind: "entity", name: "DOOR", r: 3, c: 5 },
    { kind: "entity", name: "FLAG", r: 4, c: 6 },
    { kind: "entity", name: "LAVA", r: 5, c: 2 },
  ];
  if (opts?.stacked) {
    objects.push({ kind: "entity", name: "ROCK", r: 2, c: 2 });
    objects.push({ kind: "word", role: "prop", name: "PUSH", r: 2, c: 2 });
  }
  return {
    schema_version: 1,
    game_id: "baba_is_you",
    state: {
      rows,
      cols,
      objects,
      active_rules: [
        ["AGENT", "IS", "YOU"],
        ["FLAG", "IS", "WIN"],
      ],
      you_count: 1,
    },
    meta: {
      chances_used: 1,
      max_chances: 3,
      steps_in_chance: 0,
      total_steps: 0,
      solved: opts?.solved ?? false,
    },
    anim_hint: opts?.hint ?? { type: "idle" },
  };
}

function assertFiniteTree(obj: THREE.Object3D): number {
  let meshCount = 0;
  obj.traverse((node) => {
    for (const v of [node.position.x, node.position.y, node.position.z]) {
      assert.ok(Number.isFinite(v), `Non-finite position ${v} on ${node.type}`);
    }
    for (const v of [node.rotation.x, node.rotation.y, node.rotation.z]) {
      assert.ok(Number.isFinite(v), `Non-finite rotation ${v} on ${node.type}`);
    }
    for (const v of [node.scale.x, node.scale.y, node.scale.z]) {
      assert.ok(Number.isFinite(v), `Non-finite scale ${v} on ${node.type}`);
    }
    if ((node as THREE.Mesh).isMesh) meshCount += 1;
  });
  return meshCount;
}

describe("baba_is_you isolated 3D scene", () => {
  it("registers baba_is_you via registryBase without touching registry.ts", () => {
    assert.equal(hasSceneRenderer("baba_is_you"), true);
  });

  it("handles lifecycle across min/max boards, stacked cells, all anim_hint types, and leak-free dispose", () => {
    const scene = new THREE.Scene();
    const renderer = createSceneRenderer("baba_is_you");
    const minSnap = makeBabaSnapshot({ rows: 7, cols: 9, stacked: true });
    const maxSnap = makeBabaSnapshot({ rows: 12, cols: 13 });

    renderer.init(scene, minSnap);
    assert.ok(assertFiniteTree(scene) > 10);

    const camMin = renderer.getCameraPreset?.(minSnap);
    const camMax = renderer.getCameraPreset?.(maxSnap);
    assert.ok(camMin && camMax);
    assert.ok(camMax.position[1] > camMin.position[1], "Camera should scale up from 7x9 to 12x13");

    const hints: Array<{ hint: Record<string, unknown>; solved?: boolean }> = [
      { hint: { type: "idle" } },
      { hint: { type: "move", direction: "R", blocked: false } },
      { hint: { type: "move", direction: "L", blocked: true } },
      { hint: { type: "move", transformed: [{ r: 3, c: 3, from: "ROCK", to: "FLAG" }] } },
      { hint: { type: "move", consumed: [{ r: 3, c: 5, a: "KEY", b: "DOOR" }] } },
      { hint: { type: "soft_lock", reason: "no_you", defeated: [{ r: 5, c: 2, name: "AGENT" }] } },
      { hint: { type: "restart", reason: "restart" } },
      { hint: { type: "solved" }, solved: true },
    ];

    for (const { hint, solved } of hints) {
      renderer.applySnapshot(makeBabaSnapshot({ rows: 12, cols: 13, stacked: true, hint, solved }), 180);
      renderer.update(0.05);
      renderer.update(0.16);
      assert.ok(assertFiniteTree(scene) > 10);
    }

    // Verify NaN/zero dt safety
    renderer.update(Number.NaN);
    renderer.update(0);
    assert.ok(assertFiniteTree(scene) > 10);

    // Dispose removes all meshes from scene
    renderer.dispose();
    let remainingMeshes = 0;
    scene.traverse((node) => {
      if ((node as THREE.Mesh).isMesh) remainingMeshes += 1;
    });
    assert.equal(remainingMeshes, 0);
  });

  it("animates blocked bump for active YOU nouns and solved bounce for active WIN nouns (not hardcoded AGENT/FLAG)", () => {
    const scene = new THREE.Scene();
    const renderer = createSceneRenderer("baba_is_you");
    const snap: Snapshot = {
      schema_version: 1,
      game_id: "baba_is_you",
      state: {
        rows: 7,
        cols: 9,
        objects: [
          { kind: "word", role: "noun", name: "ROCK", r: 0, c: 0 },
          { kind: "word", role: "is", name: "IS", r: 0, c: 1 },
          { kind: "word", role: "prop", name: "YOU", r: 0, c: 2 },
          { kind: "word", role: "noun", name: "KEY", r: 0, c: 4 },
          { kind: "word", role: "is", name: "IS", r: 0, c: 5 },
          { kind: "word", role: "prop", name: "WIN", r: 0, c: 6 },
          { kind: "entity", name: "AGENT", r: 2, c: 1 },
          { kind: "entity", name: "ROCK", r: 3, c: 2 },
          { kind: "entity", name: "FLAG", r: 4, c: 3 },
          { kind: "entity", name: "KEY", r: 5, c: 4 },
        ],
        active_rules: [
          ["ROCK", "IS", "YOU"],
          ["KEY", "IS", "WIN"],
        ],
        you_count: 1,
      },
      meta: { chances_used: 1, max_chances: 3, steps_in_chance: 1, total_steps: 1, solved: false },
      anim_hint: { type: "move", direction: "R", blocked: true },
    };

    renderer.init(scene, snap);
    const dynamicGroup = scene.children[1]?.children[1] as THREE.Group;
    assert.ok(dynamicGroup);
    // Find entity visuals by their exact grid (row, col) world XZ coordinates
    const byRC = (row: number, col: number): THREE.Object3D => {
      const targetX = col - 4;
      const targetZ = row - 3;
      const found = dynamicGroup.children.find(
        (ch) => Math.abs(ch.position.x - targetX) < 0.25 && Math.abs(ch.position.z - targetZ) < 0.25,
      );
      assert.ok(found, `Missing visual at (${row}, ${col})`);
      return found;
    };

    const rockBeforeX = byRC(3, 2).position.x;
    const agentBeforeX = byRC(2, 1).position.x;
    renderer.applySnapshot(snap, 200);
    renderer.update(0.1); // mid-bump
    assert.ok(byRC(3, 2).position.x > rockBeforeX + 0.05, "Active YOU (ROCK) must bump right on blocked R");
    assert.equal(byRC(2, 1).position.x, agentBeforeX, "Non-YOU AGENT must not bump");

    const solvedSnap: Snapshot = {
      ...snap,
      meta: { chances_used: 1, max_chances: 3, steps_in_chance: 2, total_steps: 2, solved: true },
      anim_hint: { type: "solved" },
    };
    renderer.applySnapshot(solvedSnap, 0);
    renderer.update(0.25);
    assert.ok(byRC(5, 4).position.y > 0.01, "Active WIN (KEY) must bounce on solved");
    assert.equal(byRC(4, 3).position.y, 0, "Non-WIN FLAG must not bounce");

    renderer.dispose();
  });

  it("keeps all 12x13 perimeter Word Blocks inside the 342x390 parallel replay frustum", () => {
    const scene = new THREE.Scene();
    const renderer = createSceneRenderer("baba_is_you");
    const snap = makeBabaSnapshot({ rows: 12, cols: 13 });
    renderer.init(scene, snap);
    const preset = renderer.getCameraPreset?.(snap);
    assert.ok(preset);

    const cam = new THREE.PerspectiveCamera(preset.fov ?? 42, 342 / 390, 0.1, 100);
    cam.position.set(...preset.position);
    cam.lookAt(...preset.target);
    cam.updateMatrixWorld(true);
    cam.updateProjectionMatrix();

    // Check outer perimeter Word Block cell corners including front-left (11, 0) and back-right (0, 12)
    const halfW = 13 / 2;
    const halfH = 12 / 2;
    const corners: [number, number, number][] = [
      [-halfW, 0.3, -halfH],
      [halfW, 0.3, -halfH],
      [-halfW, 0.3, halfH],
      [halfW, 0.3, halfH],
    ];
    for (const [x, y, z] of corners) {
      const p = new THREE.Vector3(x, y, z).project(cam);
      assert.ok(
        Math.abs(p.x) < 1 && Math.abs(p.y) < 1,
        `Corner (${x}, ${y}, ${z}) clipped at NDC (${p.x.toFixed(3)}, ${p.y.toFixed(3)})`,
      );
    }

    renderer.dispose();
  });
});
