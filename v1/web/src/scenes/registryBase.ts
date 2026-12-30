import * as THREE from "three";
import { disposeObject3D, setupStudioLighting } from "../engine3d/primitives.ts";
import type { Snapshot } from "../types.ts";

export interface CameraPreset {
  position: [number, number, number];
  target: [number, number, number];
  fov?: number;
  maxPolarAngle?: number;
}

export interface GameSceneRenderer {
  init(scene: THREE.Scene, snapshot: Snapshot): void;
  applySnapshot(snapshot: Snapshot, animateMs: number): void;
  update(dt: number): void;
  dispose(): void;
  getCameraPreset?(snapshot: Snapshot): CameraPreset;
}

export type SceneRendererFactory = () => GameSceneRenderer;

const _REGISTRY = new Map<string, SceneRendererFactory>();

/**
 * Register a 3D scene renderer factory for a game id (e.g. "sokoban", "sudoku").
 */
export function registerScene(gameId: string, factory: SceneRendererFactory): void {
  _REGISTRY.set(gameId, factory);
}

export function hasSceneRenderer(gameId: string): boolean {
  return _REGISTRY.has(gameId);
}

export function listRegisteredScenes(): string[] {
  return Array.from(_REGISTRY.keys()).sort();
}

export function createSceneRenderer(gameId: string): GameSceneRenderer {
  const factory = _REGISTRY.get(gameId);
  if (factory) {
    return factory();
  }
  return new GenericFallbackSceneRenderer();
}

class GenericFallbackSceneRenderer implements GameSceneRenderer {
  private root = new THREE.Group();
  private mesh: THREE.Mesh | null = null;

  init(scene: THREE.Scene, _snapshot: Snapshot): void {
    setupStudioLighting(scene);
    const geom = new THREE.OctahedronGeometry(1.4, 1);
    const mat = new THREE.MeshStandardMaterial({
      color: 0x38bdf8,
      roughness: 0.3,
      metalness: 0.45,
      wireframe: true,
    });
    this.mesh = new THREE.Mesh(geom, mat);
    this.root.add(this.mesh);
    scene.add(this.root);
  }

  applySnapshot(_snapshot: Snapshot, _animateMs: number): void {
    // Fallback renders a subtle geometric placeholder until a dedicated scene is registered.
  }

  update(dt: number): void {
    if (this.mesh) {
      this.mesh.rotation.y += dt * 0.65;
      this.mesh.rotation.x += dt * 0.25;
    }
  }

  dispose(): void {
    disposeObject3D(this.root);
    this.root.clear();
    this.mesh = null;
  }

  getCameraPreset(): CameraPreset {
    return { position: [0, 2.2, 5.2], target: [0, 0, 0] };
  }
}
