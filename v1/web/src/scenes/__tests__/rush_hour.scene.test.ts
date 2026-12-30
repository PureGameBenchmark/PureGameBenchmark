import { describe, it } from "node:test";
import assert from "node:assert/strict";
import * as THREE from "three";
import {
  createSceneRenderer,
  hasSceneRenderer,
} from "../registryBase.ts";
import { buildRushHourSignature } from "../rush_hour.ts";
import type { Snapshot } from "../../types.ts";

function makeRushHourSnapshot(opts?: {
  vehicles?: { id: string; r: number; c: number; length: number; orient: "H" | "V" }[];
  solved?: boolean;
  totalSteps?: number;
  animHint?: Record<string, unknown>;
}): Snapshot {
  const vehicles = opts?.vehicles ?? [
    { id: "X", r: 3, c: 1, length: 2, orient: "H" },
    { id: "A", r: 0, c: 3, length: 3, orient: "V" },
    { id: "B", r: 2, c: 4, length: 2, orient: "V" },
    { id: "C", r: 0, c: 7, length: 3, orient: "V" },
    { id: "D", r: 0, c: 0, length: 2, orient: "H" },
    { id: "E", r: 1, c: 0, length: 2, orient: "V" },
    { id: "F", r: 5, c: 0, length: 3, orient: "H" },
    { id: "G", r: 6, c: 2, length: 2, orient: "V" },
    { id: "H", r: 6, c: 5, length: 3, orient: "H" },
    { id: "I", r: 4, c: 6, length: 2, orient: "V" },
  ];
  return {
    schema_version: 1,
    game_id: "rush_hour",
    state: {
      rows: 8,
      cols: 8,
      exit_row: 3,
      vehicles,
    },
    meta: {
      total_steps: opts?.totalSteps ?? 0,
      solved: opts?.solved ?? false,
    },
    anim_hint: opts?.animHint ?? { type: "idle" },
  };
}

function makeDense19Snapshot(): Snapshot {
  return makeRushHourSnapshot({
    vehicles: [
      { id: "X", r: 3, c: 0, length: 2, orient: "H" },
      { id: "A", r: 0, c: 0, length: 2, orient: "H" },
      { id: "B", r: 0, c: 2, length: 2, orient: "H" },
      { id: "C", r: 0, c: 4, length: 2, orient: "H" },
      { id: "D", r: 0, c: 6, length: 2, orient: "H" },
      { id: "E", r: 1, c: 0, length: 2, orient: "H" },
      { id: "F", r: 1, c: 2, length: 3, orient: "V" },
      { id: "G", r: 1, c: 3, length: 3, orient: "V" },
      { id: "H", r: 1, c: 4, length: 3, orient: "V" },
      { id: "I", r: 1, c: 5, length: 3, orient: "V" },
      { id: "J", r: 1, c: 6, length: 2, orient: "V" },
      { id: "K", r: 1, c: 7, length: 2, orient: "V" },
      { id: "L", r: 4, c: 0, length: 2, orient: "H" },
      { id: "M", r: 4, c: 2, length: 2, orient: "H" },
      { id: "N", r: 4, c: 4, length: 2, orient: "H" },
      { id: "O", r: 4, c: 6, length: 2, orient: "H" },
      { id: "P", r: 5, c: 0, length: 3, orient: "H" },
      { id: "Q", r: 5, c: 3, length: 3, orient: "H" },
      { id: "R", r: 6, c: 0, length: 2, orient: "V" },
    ],
  });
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

function assertNoNaNTransforms(scene: THREE.Scene): void {
  scene.traverse((obj) => {
    for (const v of [
      obj.position.x,
      obj.position.y,
      obj.position.z,
      obj.rotation.x,
      obj.rotation.y,
      obj.rotation.z,
      obj.scale.x,
      obj.scale.y,
      obj.scale.z,
    ]) {
      assert.ok(Number.isFinite(v), `Non-finite transform on ${obj.name || obj.type}: ${v}`);
    }
  });
}

describe("rush_hour (game21) isolated 3D scene renderer", () => {
  it("registers rush_hour on registryBase", () => {
    assert.equal(hasSceneRenderer("rush_hour"), true);
  });

  it("keeps structural signature stable across moves and sensitive to vehicle roster", () => {
    const s0 = makeRushHourSnapshot();
    const sMoved = makeRushHourSnapshot({
      vehicles: [
        { id: "X", r: 3, c: 6, length: 2, orient: "H" },
        ...(s0.state.vehicles as { id: string; r: number; c: number; length: number; orient: "H" | "V" }[]).slice(1),
      ],
      solved: true,
    });
    assert.equal(
      buildRushHourSignature(s0.state as never),
      buildRushHourSignature(sMoved.state as never),
    );
    assert.notEqual(
      buildRushHourSignature(s0.state as never),
      buildRushHourSignature(makeDense19Snapshot().state as never),
    );
  });

  it("renders sparse 10-vehicle and dense 19-vehicle 8x8 boards with NaN-free idle/move/solved animations and clean dispose", () => {
    const renderer = createSceneRenderer("rush_hour");
    const scene = new THREE.Scene();

    const sIdle = makeRushHourSnapshot({ animHint: { type: "idle" } });
    renderer.init(scene, sIdle);
    assert.ok(countSceneMeshes(scene) > 0);
    assertNoNaNTransforms(scene);

    const preset = renderer.getCameraPreset?.(sIdle);
    assert.ok(preset && preset.position.length === 3 && preset.position.every(Number.isFinite));
    assert.ok(preset && preset.target.length === 3 && preset.target.every(Number.isFinite));

    // Move animation hint
    const sMove = makeRushHourSnapshot({
      vehicles: [
        { id: "X", r: 3, c: 1, length: 2, orient: "H" },
        { id: "A", r: 0, c: 3, length: 3, orient: "V" },
        { id: "B", r: 4, c: 4, length: 2, orient: "V" },
        { id: "C", r: 0, c: 7, length: 3, orient: "V" },
        { id: "D", r: 0, c: 0, length: 2, orient: "H" },
        { id: "E", r: 1, c: 0, length: 2, orient: "V" },
        { id: "F", r: 5, c: 0, length: 3, orient: "H" },
        { id: "G", r: 6, c: 2, length: 2, orient: "V" },
        { id: "H", r: 6, c: 5, length: 3, orient: "H" },
        { id: "I", r: 4, c: 6, length: 2, orient: "V" },
      ],
      totalSteps: 1,
      animHint: { type: "move", moves: [{ id: "B", from: [2, 4], to: [4, 4] }] },
    });
    renderer.applySnapshot(sMove, 260);
    renderer.update(0.13);
    assertNoNaNTransforms(scene);
    renderer.update(0.2);
    assertNoNaNTransforms(scene);

    // Solved animation hint
    const sSolved = makeRushHourSnapshot({
      vehicles: [
        { id: "X", r: 3, c: 6, length: 2, orient: "H" },
        { id: "A", r: 0, c: 3, length: 3, orient: "V" },
        { id: "B", r: 4, c: 4, length: 2, orient: "V" },
        { id: "C", r: 0, c: 7, length: 3, orient: "V" },
        { id: "D", r: 0, c: 0, length: 2, orient: "H" },
        { id: "E", r: 1, c: 0, length: 2, orient: "V" },
        { id: "F", r: 5, c: 0, length: 3, orient: "H" },
        { id: "G", r: 6, c: 2, length: 2, orient: "V" },
        { id: "H", r: 6, c: 5, length: 3, orient: "H" },
        { id: "I", r: 4, c: 6, length: 2, orient: "V" },
      ],
      solved: true,
      totalSteps: 2,
      animHint: { type: "solved", moves: [{ id: "X", from: [3, 1], to: [3, 6] }] },
    });
    renderer.applySnapshot(sSolved, 260);
    renderer.update(0.0);
    renderer.update(0.15);
    renderer.update(1.0);
    assertNoNaNTransforms(scene);

    // Switch to dense 19-vehicle board + edge dt values
    renderer.applySnapshot(makeDense19Snapshot(), 0);
    renderer.update(0.016);
    renderer.update(Number.NaN);
    assertNoNaNTransforms(scene);

    renderer.dispose();
    assert.equal(countSceneMeshes(scene), 0);
  });
});
