import { describe, it } from "node:test";
import assert from "node:assert/strict";
import * as THREE from "three";
import "../atomix.ts";
import {
  createSceneRenderer,
  hasSceneRenderer,
} from "../registryBase.ts";
import { buildAtomixSignature } from "../atomix.ts";
import type { Snapshot } from "../../types.ts";

function makeAtomix7x7(opts?: {
  pieces?: { id: string; kind: string; bonds: string; r: number; c: number }[];
  matchedCount?: number;
  solved?: boolean;
  animHint?: Record<string, unknown>;
}): Snapshot {
  const pieces = opts?.pieces ?? [
    { id: "P1", kind: "B", bonds: "E", r: 1, c: 1 },
    { id: "P2", kind: "A", bonds: "EW", r: 2, c: 3 },
    { id: "P3", kind: "C", bonds: "SW", r: 4, c: 4 },
    { id: "P4", kind: "D", bonds: "N", r: 5, c: 4 },
  ];
  return {
    schema_version: 1,
    game_id: "atomix",
    state: {
      rows: 7,
      cols: 7,
      walls: [
        "#######",
        "#.....#",
        "#.#.#.#",
        "#.....#",
        "#.#...#",
        "#.....#",
        "#######",
      ],
      pieces,
      target: [
        { kind: "B", bonds: "E", dr: 0, dc: 0 },
        { kind: "A", bonds: "EW", dr: 0, dc: 1 },
        { kind: "C", bonds: "SW", dr: 0, dc: 2 },
        { kind: "D", bonds: "N", dr: 1, dc: 2 },
      ],
      matched_count: opts?.matchedCount ?? 0,
      total_pieces: pieces.length,
    },
    meta: {
      chances_used: 1,
      max_chances: 3,
      steps_in_chance: 0,
      total_steps: 0,
      solved: opts?.solved ?? false,
    },
    anim_hint: opts?.animHint ?? { type: "idle" },
  };
}

function makeAtomix10x10(): Snapshot {
  const walls = Array.from({ length: 10 }, (_, r) => {
    if (r === 0 || r === 9) return "##########";
    if (r === 1 || r === 8) return "#........#";
    if (r === 4) return "#..##.#..#";
    return "#..#..#..#";
  });
  const pieces = [
    { id: "P1", kind: "A", bonds: "ES", r: 2, c: 1 },
    { id: "P2", kind: "B", bonds: "EW", r: 2, c: 2 },
    { id: "P3", kind: "C", bonds: "SW", r: 3, c: 7 },
    { id: "P4", kind: "D", bonds: "NS", r: 5, c: 1 },
    { id: "P5", kind: "D", bonds: "NS", r: 5, c: 8 },
    { id: "P6", kind: "A", bonds: "NE", r: 6, c: 2 },
    { id: "P7", kind: "B", bonds: "EW", r: 6, c: 4 },
    { id: "P8", kind: "C", bonds: "NW", r: 7, c: 7 },
  ];
  return {
    schema_version: 1,
    game_id: "atomix",
    state: {
      rows: 10,
      cols: 10,
      walls,
      pieces,
      target: [
        { kind: "A", bonds: "ES", dr: 0, dc: 0 },
        { kind: "B", bonds: "EW", dr: 0, dc: 1 },
        { kind: "C", bonds: "SW", dr: 0, dc: 2 },
        { kind: "D", bonds: "NS", dr: 1, dc: 0 },
        { kind: "D", bonds: "NS", dr: 1, dc: 2 },
        { kind: "A", bonds: "NE", dr: 2, dc: 0 },
        { kind: "B", bonds: "EW", dr: 2, dc: 1 },
        { kind: "C", bonds: "NW", dr: 2, dc: 2 },
      ],
      matched_count: 0,
      total_pieces: 8,
    },
    meta: {
      chances_used: 1,
      max_chances: 3,
      steps_in_chance: 0,
      total_steps: 0,
      solved: false,
    },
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

function assertFiniteTransforms(scene: THREE.Scene, label: string): void {
  scene.updateMatrixWorld(true);
  scene.traverse((obj) => {
    for (const v of [obj.position.x, obj.position.y, obj.position.z]) {
      assert.ok(Number.isFinite(v), `${label}: non-finite position on ${obj.name || obj.type}`);
    }
    for (const v of [obj.rotation.x, obj.rotation.y, obj.rotation.z]) {
      assert.ok(Number.isFinite(v), `${label}: non-finite rotation on ${obj.name || obj.type}`);
    }
    for (const v of [obj.scale.x, obj.scale.y, obj.scale.z]) {
      assert.ok(Number.isFinite(v), `${label}: non-finite scale on ${obj.name || obj.type}`);
    }
    for (const el of obj.matrixWorld.elements) {
      assert.ok(Number.isFinite(el), `${label}: non-finite matrixWorld element on ${obj.name || obj.type}`);
    }
  });
}

describe("Atomix (game20) isolated 3D scene renderer", () => {
  it("self-registers 'atomix' via registryBase without touching registry.ts", () => {
    assert.equal(hasSceneRenderer("atomix"), true);
    const renderer = createSceneRenderer("atomix");
    assert.ok(typeof renderer.init === "function");
    assert.ok(typeof renderer.applySnapshot === "function");
    assert.ok(typeof renderer.update === "function");
    assert.ok(typeof renderer.dispose === "function");
  });

  it("scales camera presets dynamically from 7x7 to 10x10 and keeps signatures topology-sensitive", () => {
    const small = makeAtomix7x7();
    const large = makeAtomix10x10();
    assert.equal(
      buildAtomixSignature(small),
      buildAtomixSignature(makeAtomix7x7({ solved: true })),
    );
    assert.notEqual(buildAtomixSignature(small), buildAtomixSignature(large));

    const renderer = createSceneRenderer("atomix");
    const scene = new THREE.Scene();
    renderer.init(scene, small);
    const pSmall = renderer.getCameraPreset?.(small);
    assert.ok(pSmall && pSmall.position.every(Number.isFinite));

    renderer.applySnapshot(large, 0);
    const pLarge = renderer.getCameraPreset?.(large);
    assert.ok(pLarge && pLarge.position.every(Number.isFinite));

    assert.ok(
      Math.hypot(...pLarge.position) > Math.hypot(...pSmall.position),
      "10x10 camera distance must exceed 7x7 camera distance",
    );
    renderer.dispose();
    assert.equal(countSceneMeshes(scene), 0);
  });

  it("handles idle, slide, restart, and solved anim_hint values NaN-free across 7x7 and 10x10 and disposes cleanly", () => {
    const renderer = createSceneRenderer("atomix");
    const scene = new THREE.Scene();
    const sIdle = makeAtomix7x7({ animHint: { type: "idle" } });
    const sSlide = makeAtomix7x7({
      pieces: [
        { id: "P1", kind: "B", bonds: "E", r: 1, c: 5 },
        { id: "P2", kind: "A", bonds: "EW", r: 2, c: 3 },
        { id: "P3", kind: "C", bonds: "SW", r: 4, c: 4 },
        { id: "P4", kind: "D", bonds: "N", r: 5, c: 4 },
      ],
      animHint: {
        type: "slide",
        path: [{ id: "P1", from: [1, 1], to: [1, 5] }],
      },
    });
    const sRestart = makeAtomix7x7({
      animHint: { type: "restart", reason: "restart" },
    });
    const sSolved = makeAtomix7x7({
      pieces: [
        { id: "P1", kind: "B", bonds: "E", r: 1, c: 1 },
        { id: "P2", kind: "A", bonds: "EW", r: 1, c: 2 },
        { id: "P3", kind: "C", bonds: "SW", r: 1, c: 3 },
        { id: "P4", kind: "D", bonds: "N", r: 2, c: 3 },
      ],
      matchedCount: 4,
      solved: true,
      animHint: {
        type: "solved",
        path: [{ id: "P4", from: [5, 4], to: [2, 3] }],
      },
    });

    renderer.init(scene, sIdle);
    assert.ok(countSceneMeshes(scene) > 0);
    assertFiniteTransforms(scene, "7x7 idle");

    renderer.applySnapshot(sSlide, 260);
    renderer.update(0.1);
    assertFiniteTransforms(scene, "7x7 slide mid");
    renderer.update(0.3);
    assertFiniteTransforms(scene, "7x7 slide end");

    renderer.applySnapshot(sRestart, 0);
    renderer.update(0.05);
    assertFiniteTransforms(scene, "7x7 restart");

    renderer.applySnapshot(sSolved, 260);
    renderer.update(0.15);
    assertFiniteTransforms(scene, "7x7 solved mid");
    renderer.update(0.5);
    assertFiniteTransforms(scene, "7x7 solved end");

    renderer.applySnapshot(makeAtomix10x10(), 0);
    renderer.update(0.05);
    assertFiniteTransforms(scene, "10x10 idle");

    renderer.dispose();
    assert.equal(countSceneMeshes(scene), 0);
  });

  it("keeps DirectionalLight attached on scene after dispose so ScissorSceneManager can dispose shadow maps", () => {
    const renderer = createSceneRenderer("atomix");
    const scene = new THREE.Scene();
    renderer.init(scene, makeAtomix7x7());
    renderer.dispose();
    assert.equal(countSceneMeshes(scene), 0);

    let directionalLights = 0;
    scene.traverse((obj) => {
      if (obj instanceof THREE.DirectionalLight && obj.castShadow) {
        directionalLights += 1;
      }
    });
    assert.ok(directionalLights >= 1, "shadow-casting DirectionalLight must remain for disposeSceneLights()");
  });

  it("frames both board plinth and target assembly plaque inside the frustum at 342x390 and 1:1", () => {
    for (const [label, snap] of [
      ["7x7", makeAtomix7x7()],
      ["10x10", makeAtomix10x10()],
    ] as const) {
      const renderer = createSceneRenderer("atomix");
      const scene = new THREE.Scene();
      renderer.init(scene, snap);
      scene.updateMatrixWorld(true);
      const preset = renderer.getCameraPreset?.(snap);
      assert.ok(preset, `${label}: missing camera preset`);

      const bounds = new THREE.Box3().setFromObject(scene);
      const corners = [
        new THREE.Vector3(bounds.min.x, bounds.min.y, bounds.min.z),
        new THREE.Vector3(bounds.min.x, bounds.min.y, bounds.max.z),
        new THREE.Vector3(bounds.min.x, bounds.max.y, bounds.min.z),
        new THREE.Vector3(bounds.min.x, bounds.max.y, bounds.max.z),
        new THREE.Vector3(bounds.max.x, bounds.min.y, bounds.min.z),
        new THREE.Vector3(bounds.max.x, bounds.min.y, bounds.max.z),
        new THREE.Vector3(bounds.max.x, bounds.max.y, bounds.min.z),
        new THREE.Vector3(bounds.max.x, bounds.max.y, bounds.max.z),
      ];

      for (const aspect of [342 / 390, 1.0]) {
        const camera = new THREE.PerspectiveCamera(preset.fov ?? 42, aspect, 0.1, 200);
        camera.position.set(...preset.position);
        camera.lookAt(...preset.target);
        camera.updateMatrixWorld(true);
        camera.updateProjectionMatrix();

        for (const corner of corners) {
          const ndc = corner.clone().project(camera);
          assert.ok(
            Math.abs(ndc.x) < 1 && Math.abs(ndc.y) < 1,
            `${label} aspect=${aspect.toFixed(3)} clipped corner ${corner.toArray().map((v) => v.toFixed(2))} -> NDC (${ndc.x.toFixed(3)}, ${ndc.y.toFixed(3)})`,
          );
        }
      }
      renderer.dispose();
    }
  });
});
